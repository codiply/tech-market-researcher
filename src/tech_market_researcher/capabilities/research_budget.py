"""Per-response research budget that caps web searches and distinct site fetches."""

import logging
import threading
from typing import Any, cast

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from tech_market_researcher.capabilities.browser import BROWSER_VISIT_TOOL_NAME
from tech_market_researcher.capabilities.search import SEARCH_TOOL_NAME
from tech_market_researcher.capabilities.verification import VERIFY_SOURCE_TOOL_NAME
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
    "has been reached. Do not fetch, browse or verify more pages; write the final answer from "
    "the pages already read."
)
# Tools whose calls open a site and therefore consume the distinct-sites budget: plain fetches,
# browser visits and source verifications all load a page from a domain.
_SITE_OPENING_TOOL_NAMES = frozenset({FETCH_PAGE_TOOL_NAME, BROWSER_VISIT_TOOL_NAME, VERIFY_SOURCE_TOOL_NAME})


class ResearchBudgetCounters:
    """Per-thread search and site counters, shared by the supervisor's and its subagents'
    budget middlewares so one response's budget covers delegated research as well.

    Counters are keyed by thread id and guarded by a lock, so concurrent runs (e.g. parallel
    evals) never see each other's budget.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._searches_used: dict[str, int] = {}
        self._sites_fetched: dict[str, set[str]] = {}

    def reset(self, thread_id: str) -> None:
        """Zero the thread's counters at the start of a turn."""
        with self._lock:
            self._searches_used[thread_id] = 0
            self._sites_fetched[thread_id] = set()

    def discard(self, thread_id: str) -> None:
        """Drop the thread's counters so they do not accumulate in long-running processes."""
        with self._lock:
            self._searches_used.pop(thread_id, None)
            self._sites_fetched.pop(thread_id, None)

    def try_search(self, thread_id: str, max_searches: int | None) -> bool:
        """Consume one search from the budget; False when the budget is exhausted."""
        if max_searches is None:
            return True
        with self._lock:
            used = self._searches_used.get(thread_id, 0)
            if used >= max_searches:
                return False
            self._searches_used[thread_id] = used + 1
        return True

    def try_site(self, thread_id: str, domain: str | None, max_sites: int | None) -> bool:
        """Consume one distinct site from the budget; False when it is exhausted.

        Refetching a site already counted does not consume additional budget; a URL without a
        host is left to the tool itself to fail on.
        """
        if max_sites is None or domain is None:
            return True
        with self._lock:
            sites = self._sites_fetched.setdefault(thread_id, set())
            if domain in sites:
                return True
            if len(sites) >= max_sites:
                return False
            sites.add(domain)
        return True


class ResearchBudgetMiddleware(AgentMiddleware[Any, Any, Any]):
    """Rejects web_search, fetch_page, browser_visit and verify_source calls once the budget is spent.

    The budget is per agent turn (one user message): counters reset in before_agent, so rubric
    revision iterations share the same budget as the initial research run. Refusing a call
    returns a tool message telling the agent to finish with what it has, rather than raising.
    """

    def __init__(
        self,
        max_searches: int | None,
        max_sites: int | None,
        counters: ResearchBudgetCounters | None = None,
        owns_lifecycle: bool = True,
    ) -> None:
        self._max_searches = max_searches
        self._max_sites = max_sites
        self._counters = counters if counters is not None else ResearchBudgetCounters()
        # Only the supervisor's middleware resets and discards the counters; the subagent
        # variants share them without touching their lifecycle.
        self._owns_lifecycle = owns_lifecycle

    def as_subagent_middleware(self) -> ResearchBudgetMiddleware:
        """A middleware sharing these counters for a subagent's stack.

        It enforces the same per-response budget on the subagent's web tool calls, but leaves
        the reset and cleanup to the supervisor's middleware, whose before_agent and after_agent
        would otherwise wipe the counters mid-turn.
        """
        return ResearchBudgetMiddleware(
            self._max_searches,
            self._max_sites,
            counters=self._counters,
            owns_lifecycle=False,
        )

    def before_agent(self, state: Any, runtime: Any) -> None:
        """Reset the budget for the thread starting this turn."""
        if not self._owns_lifecycle:
            return
        thread_id: str = runtime.context.thread_id
        self._counters.reset(thread_id)
        logger.debug("Research budget reset for thread=%s", thread_id)

    def after_agent(self, state: Any, runtime: Any) -> None:
        """Drop the thread's counters so they do not accumulate in long-running processes."""
        if not self._owns_lifecycle:
            return
        thread_id: str = runtime.context.thread_id
        self._counters.discard(thread_id)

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
        if tool_name in _SITE_OPENING_TOOL_NAMES:
            return self._check_site(request, thread_id)
        return None

    def _check_search(self, request: ToolCallRequest, thread_id: str) -> ToolMessage | None:
        if self._counters.try_search(thread_id, self._max_searches):
            return None
        logger.info("Research budget: rejecting a web_search call, search budget exhausted")
        return self._refusal(request, SEARCH_BUDGET_EXHAUSTED_MESSAGE)

    def _check_site(self, request: ToolCallRequest, thread_id: str) -> ToolMessage | None:
        url = request.tool_call["args"].get("url", "")
        domain = domain_from_url(url) if isinstance(url, str) else None
        if self._counters.try_site(thread_id, domain, self._max_sites):
            return None
        logger.info("Research budget: rejecting a %s call, site budget exhausted", request.tool_call["name"])
        return self._refusal(request, SITE_BUDGET_EXHAUSTED_MESSAGE)

    @staticmethod
    def _refusal(request: ToolCallRequest, message: str) -> ToolMessage:
        return ToolMessage(
            content=message,
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status="error",
        )
