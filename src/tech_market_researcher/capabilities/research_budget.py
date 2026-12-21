"""Per-response research budget that caps web searches and distinct site fetches."""

import logging
import threading
from typing import Any, cast

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from tech_market_researcher.capabilities.search import SEARCH_TOOL_NAME
from tech_market_researcher.capabilities.webpage import FETCH_PAGE_TOOL_NAME
from tech_market_researcher.core.common import AgentRuntimeContext
from tech_market_researcher.core.webpage import domain_from_url

logger = logging.getLogger(__name__)


SEARCH_BUDGET_EXHAUSTED_MESSAGE = (
    "Research budget exhausted: the maximum number of web searches for this response has been "
    "reached. Do not search further; write the final answer from the sources already gathered."
)
SITE_BUDGET_EXHAUSTED_MESSAGE = (
    "Research budget exhausted: the maximum number of distinct sites fetched for this response "
    "has been reached. Do not fetch more pages; write the final answer from the pages already read."
)


class ResearchBudgetMiddleware(AgentMiddleware[Any, Any, Any]):
    """Rejects web_search and fetch_page calls once the per-response budget is spent.

    The budget is per agent turn (one user message): counters reset in before_agent, so rubric
    revision iterations share the same budget as the initial research run. Refusing a call
    returns a tool message telling the agent to finish with what it has, rather than raising.
    """

    def __init__(self, max_searches: int | None, max_sites: int | None) -> None:
        self._max_searches = max_searches
        self._max_sites = max_sites
        # Counters are keyed by thread id and guarded by a lock, so concurrent runs (e.g. parallel
        # evals) never see each other's budget.
        self._lock = threading.Lock()
        self._searches_used: dict[str, int] = {}
        self._sites_fetched: dict[str, set[str]] = {}

    def before_agent(self, state: Any, runtime: Any) -> None:
        """Reset the budget for the thread starting this turn."""
        thread_id: str = runtime.context.thread_id
        with self._lock:
            self._searches_used[thread_id] = 0
            self._sites_fetched[thread_id] = set()
        logger.debug("Research budget reset for thread=%s", thread_id)

    def after_agent(self, state: Any, runtime: Any) -> None:
        """Drop the thread's counters so they do not accumulate in long-running processes."""
        thread_id: str = runtime.context.thread_id
        with self._lock:
            self._searches_used.pop(thread_id, None)
            self._sites_fetched.pop(thread_id, None)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Any,
    ) -> Any:
        refusal = self._check_budget(request)
        if refusal is not None:
            return refusal
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Any,
    ) -> Any:
        refusal = self._check_budget(request)
        if refusal is not None:
            return refusal
        return await handler(request)

    def _check_budget(self, request: ToolCallRequest) -> ToolMessage | None:
        """Return a refusal tool message when the call exceeds the budget, else None."""
        tool_name = request.tool_call["name"]
        # ToolCallRequest types the runtime as the bare ToolRuntime, whose context defaults to
        # None; the agent runs with AgentRuntimeContext, so cast it back.
        context = cast(AgentRuntimeContext, request.runtime.context)
        thread_id: str = context.thread_id
        if tool_name == SEARCH_TOOL_NAME:
            return self._check_search(request, thread_id)
        if tool_name == FETCH_PAGE_TOOL_NAME:
            return self._check_site(request, thread_id)
        return None

    def _check_search(self, request: ToolCallRequest, thread_id: str) -> ToolMessage | None:
        if self._max_searches is None:
            return None
        with self._lock:
            used = self._searches_used.get(thread_id, 0)
            if used >= self._max_searches:
                logger.info("Research budget: rejecting a web_search call, search budget exhausted")
                return self._refusal(request, SEARCH_BUDGET_EXHAUSTED_MESSAGE)
            self._searches_used[thread_id] = used + 1
        return None

    def _check_site(self, request: ToolCallRequest, thread_id: str) -> ToolMessage | None:
        if self._max_sites is None:
            return None
        url = request.tool_call["args"].get("url", "")
        domain = domain_from_url(url) if isinstance(url, str) else None
        # A URL without a host is left to the tool itself to fail on; refetching a site already
        # counted does not consume additional budget.
        if domain is None:
            return None
        with self._lock:
            sites = self._sites_fetched.setdefault(thread_id, set())
            if domain in sites:
                return None
            if len(sites) >= self._max_sites:
                logger.info("Research budget: rejecting a fetch_page call, site budget exhausted")
                return self._refusal(request, SITE_BUDGET_EXHAUSTED_MESSAGE)
            sites.add(domain)
        return None

    @staticmethod
    def _refusal(request: ToolCallRequest, message: str) -> ToolMessage:
        return ToolMessage(
            content=message,
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status="error",
        )
