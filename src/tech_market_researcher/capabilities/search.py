"""Web search tool backed by Tavily, a local SearXNG instance, or AWS Bedrock AgentCore, depending on the config.

The tool and its RETRIEVER span are always named ``web_search`` regardless of the
configured provider (recorded as a span attribute). These tools only return search
results (title, URL, snippet). Fetching full page content is a separate capability
(see capabilities/webpage.py)."""

import logging
import threading
import time
from collections.abc import Callable
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Annotated, Literal

import boto3
import httpx
import mlflow
from langchain.tools import InjectedToolArg
from langchain_core.tools import BaseTool, StructuredTool
from tavily import TavilyClient

from tech_market_researcher.core.configuration import SearchProvider, SearchToolConfig
from tech_market_researcher.core.environment import SEARXNG_URL, get_required_environment_variable
from tech_market_researcher.core.errors import ConfigurationError

if TYPE_CHECKING:
    # Type-only stubs; the runtime client comes from plain boto3.
    from mypy_boto3_bedrock_agentcore import BedrockAgentCoreClient

SEARCH_TOOL_NAME = "web_search"
SEARCH_MAX_RESULT_COUNT_DEFAULT = 5
SEARCH_MAX_RESULT_COUNT_MAX = 25
SEARXNG_TIMEOUT_SECONDS = 60.0
# Identifier of the AWS managed web search tool called through the AgentCore Web Search API.
AGENTCORE_WEB_SEARCH_TOOL_ID = "web-search.v1"
# boto3 service name of the AgentCore data plane that exposes the Web Search API.
AGENTCORE_SERVICE_NAME: Literal["bedrock-agentcore"] = "bedrock-agentcore"

logger = logging.getLogger(__name__)


class _SearxngRequestThrottle:  # pylint: disable=too-few-public-methods
    """Blocks callers until the next SearXNG query is allowed, spacing requests across threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # -inf so the first request never waits, regardless of the clock's origin.
        self._last_request_monotonic = float("-inf")

    def wait(self, min_request_interval_seconds: float) -> None:
        """Block until a request is allowed, then record the request time."""
        with self._lock:
            wait_seconds = min_request_interval_seconds - (time.monotonic() - self._last_request_monotonic)
            if wait_seconds > 0:
                logger.info("Throttling SearXNG request (waiting %.2f s)", wait_seconds)
                time.sleep(wait_seconds)
            self._last_request_monotonic = time.monotonic()


_searxng_request_throttle = _SearxngRequestThrottle()


def _get_tavily_client() -> TavilyClient:
    """Lazily build the Tavily client so import does not require the API key."""
    return TavilyClient(api_key=get_required_environment_variable("TAVILY_API_KEY"))


def _fetch_tavily(query: str, max_results: int, topic: str) -> list[dict]:
    """Fetch raw search results from the Tavily API."""
    search_results = _get_tavily_client().search(
        query,
        max_results=max_results,
        topic=topic,
    )
    return search_results.get("results", [])


def _fetch_searxng(
    query: str,
    max_results: int,
    _topic: str,
    min_request_interval_seconds: float,
) -> list[dict]:
    """Fetch raw search results from the local SearXNG metasearch instance.

    _topic is not supported by SearXNG; it is accepted only for a uniform provider API."""
    _searxng_request_throttle.wait(min_request_interval_seconds)
    response = httpx.get(
        f"{SEARXNG_URL}/search",
        params={"q": query, "format": "json"},
        timeout=SEARXNG_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json().get("results", [])[:max_results]


@lru_cache(maxsize=None)
def _get_agentcore_client(region_name: str) -> "BedrockAgentCoreClient":
    """Cache the AgentCore client per region so searches do not rebuild it every call."""
    return boto3.client(AGENTCORE_SERVICE_NAME, region_name=region_name)


def _fetch_agentcore(query: str, max_results: int, _topic: str, region_name: str) -> list[dict]:
    """Fetch raw search results from the AgentCore Web Search API.

    _topic is not supported by AgentCore; it is accepted only for a uniform provider API.
    """
    client = _get_agentcore_client(region_name)
    response = client.invoke_web_search(
        webSearchId=AGENTCORE_WEB_SEARCH_TOOL_ID,
        searchQuery=query,
        maxResults=max_results,
    )
    # Map the API's fields onto the title/url/content shape the other providers return.
    return [
        {
            "title": result.get("title") or result.get("url", ""),
            "url": result.get("url", ""),
            "content": result.get("text", ""),
        }
        for result in response.get("results", [])
    ]


def _to_retriever_chunks(results: list[dict]) -> list[dict]:
    """Shape raw search results into the document chunks a RETRIEVER span reports."""
    return [
        {
            "content": f"{result['title']}\n{result.get('content') or ''}".strip(),
            "metadata": {"doc_uri": result["url"], "title": result["title"]},
        }
        for result in results
    ]


def _format_results(query: str, results: list[dict]) -> str:
    """Format search results (title, URL, snippet) for the model."""
    result_texts = [
        f"{index}. **{result['title']}**\n   URL: {result['url']}\n   {result.get('content') or ''}".rstrip()
        for index, result in enumerate(results, start=1)
    ]
    return f"Found {len(results)} result(s) for '{query}':\n\n" + "\n\n".join(result_texts)


def get_search_tool(search: SearchToolConfig) -> BaseTool:
    """Return the web_search tool backed by the configured provider (validated by the config model)."""
    fetch: Callable[[str, int, str], list[dict]]
    if search.provider is SearchProvider.SEARXNG:
        fetch = partial(
            _fetch_searxng,
            min_request_interval_seconds=search.searxng_min_request_interval_seconds,
        )
    elif search.provider is SearchProvider.TAVILY:
        fetch = _fetch_tavily
    elif search.provider is SearchProvider.AGENTCORE:
        assert search.region_name is not None  # Validated by the config model
        fetch = partial(_fetch_agentcore, region_name=search.region_name)
    else:
        raise ConfigurationError(f"Unknown search provider: {search.provider}")

    def web_search(
        query: str,
        max_results: int = SEARCH_MAX_RESULT_COUNT_DEFAULT,
        topic: Annotated[Literal["general", "news", "finance"], InjectedToolArg] = "general",
    ) -> str:
        """Search the web for information on a given query.

        Returns the result titles, URLs and snippets.

        Args:
            query: Search query to execute
            max_results: Maximum number of results to return (max {max_results_max}, default: {max_results_default})

        Returns:
            Numbered search results with title, URL and snippet
        """
        effective_max_results = min(max_results, SEARCH_MAX_RESULT_COUNT_MAX)
        logger.info("Searching the web (provider=%s, max_results=%d)", search.provider.value, effective_max_results)
        with mlflow.start_span(name=SEARCH_TOOL_NAME, span_type="RETRIEVER") as span:
            span.set_inputs({"query": query, "max_results": effective_max_results, "topic": topic})
            span.set_attributes({"provider": search.provider.value})
            results = fetch(query, effective_max_results, topic)
            span.set_outputs(_to_retriever_chunks(results))
        return _format_results(query, results)

    return StructuredTool.from_function(
        func=web_search,
        name=SEARCH_TOOL_NAME,
        description=(web_search.__doc__ or "").format(
            max_results_max=SEARCH_MAX_RESULT_COUNT_MAX, max_results_default=SEARCH_MAX_RESULT_COUNT_DEFAULT
        ),
    )
