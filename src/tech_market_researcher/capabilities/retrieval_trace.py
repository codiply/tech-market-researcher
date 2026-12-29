"""Aggregate a response's retrieval into a single top-level RETRIEVER span.

MLflow's built-in retrieval scorers judge the response against every top-level RETRIEVER span
separately, which scores a response synthesized from many sources as ungrounded. This module
collects everything a response retrieved -- web searches, fetched pages and index queries -- and
emits it as one top-level RETRIEVER span, so those scorers judge against the full context.

Capture happens inside the retrieval tools themselves (see ``wrap_retrieval_tools``), so it fires
on every call path: the agent's tool loop and the code interpreter's programmatic tool calls,
which bypass the middleware's tool hooks. The accumulator is keyed by thread id (like the research
budget counters) so concurrent runs stay separate. The supervisor's middleware owns the
reset/emit lifecycle; subagent variants share the accumulator without touching it.
"""

import functools
import logging
import threading
from collections.abc import Iterable
from typing import Any

import mlflow
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.tools import BaseTool, StructuredTool

from tech_market_researcher.capabilities.browser import BROWSER_ACT_TOOL_NAME, BROWSER_VISIT_TOOL_NAME
from tech_market_researcher.capabilities.indexing import INDEXING_TOOL_NAME_QUERY_SUFFIX
from tech_market_researcher.capabilities.search import SEARCH_TOOL_NAME
from tech_market_researcher.capabilities.webpage import FETCH_PAGE_TOOL_NAME

logger = logging.getLogger(__name__)

RETRIEVAL_SPAN_NAME = "retrieval context"
# Cap each source so one very large page cannot bloat the span beyond usefulness.
MAX_SOURCE_CHARS = 40_000
# Marks a tool function that already records into an accumulator, so re-wrapping is a no-op.
_CAPTURE_MARKER = "_retrieval_capture_wrapped"


# Browser visits and interactions both return rendered page content.
_RETRIEVAL_TOOL_NAMES = (SEARCH_TOOL_NAME, FETCH_PAGE_TOOL_NAME, BROWSER_VISIT_TOOL_NAME, BROWSER_ACT_TOOL_NAME)


def _is_retrieval_tool(tool_name: str) -> bool:
    """Whether the tool contributes retrieval content to the aggregate span."""
    return tool_name in _RETRIEVAL_TOOL_NAMES or tool_name.endswith(INDEXING_TOOL_NAME_QUERY_SUFFIX)


class RetrievalAccumulator:
    """Per-thread collection of the retrieval content a response gathered."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._texts: dict[str, list[str]] = {}

    def reset(self, thread_id: str) -> None:
        """Start a fresh collection for the thread starting a turn."""
        with self._lock:
            self._texts[thread_id] = []

    def discard(self, thread_id: str) -> None:
        """Drop the thread's collection so it does not accumulate in long-running processes."""
        with self._lock:
            self._texts.pop(thread_id, None)

    def add(self, thread_id: str, text: str) -> None:
        """Append retrieval content to the thread's collection."""
        with self._lock:
            self._texts.setdefault(thread_id, []).append(text)

    def texts(self, thread_id: str) -> list[str]:
        """The thread's collected texts, as a snapshot copy."""
        with self._lock:
            return list(self._texts.get(thread_id, []))


def wrap_retrieval_tools(tools: Iterable[BaseTool], accumulator: RetrievalAccumulator) -> None:
    """Record the retrieval tools' output into the accumulator on every invocation.

    Capture lives inside each tool's own function, so it fires on every call path: the agent's
    tool loop and the code interpreter's programmatic tool calls, which bypass the middleware's
    tool hooks. Non-retrieval tools, and tools that are already wrapped, are left untouched.
    """
    for tool in tools:
        if _is_retrieval_tool(tool.name) and isinstance(tool, StructuredTool):
            _wrap_tool_for_capture(tool, accumulator)


def _wrap_tool_for_capture(tool: StructuredTool, accumulator: RetrievalAccumulator) -> None:
    """Swap a tool's function/coroutine for one that records its output into the accumulator."""
    original_func, original_coroutine = tool.func, tool.coroutine
    if any(getattr(fn, _CAPTURE_MARKER, False) for fn in (original_func, original_coroutine)):
        return

    if original_func is not None:

        @functools.wraps(original_func)
        def func(*args: Any, **kwargs: Any) -> Any:
            result = original_func(*args, **kwargs)
            _record(accumulator, kwargs, result)
            return result

        setattr(func, _CAPTURE_MARKER, True)
        tool.func = func

    if original_coroutine is not None:

        @functools.wraps(original_coroutine)
        async def coroutine(*args: Any, **kwargs: Any) -> Any:
            result = await original_coroutine(*args, **kwargs)
            _record(accumulator, kwargs, result)
            return result

        setattr(coroutine, _CAPTURE_MARKER, True)
        tool.coroutine = coroutine


def _record(accumulator: RetrievalAccumulator, kwargs: dict[str, Any], result: Any) -> None:
    """Add the tool's text output to the accumulator when it ran for a known thread.

    The thread id comes from the tool runtime injected into the call; a call without one (or a
    non-textual result) is skipped rather than guessed at.
    """
    if not isinstance(result, str) or not result:
        return
    context = getattr(kwargs.get("runtime"), "context", None)
    thread_id = getattr(context, "thread_id", None)
    if thread_id is None:
        return
    accumulator.add(thread_id, result)
    logger.debug("Accumulated retrieval content for thread=%s", thread_id)


class RetrievalTraceMiddleware(AgentMiddleware[Any, Any, Any]):
    """Collect a response's retrieval and emit it as one top-level RETRIEVER span.

    The span is emitted after the agent finishes, and only when something was retrieved, so a
    record with no retrieval leaves no RETRIEVER span for the retrieval scorers to judge.
    """

    def __init__(self, accumulator: RetrievalAccumulator, owns_lifecycle: bool = True) -> None:
        self._accumulator = accumulator
        # Only the supervisor's middleware resets and emits the span; the subagent variants share
        # the accumulator without touching its lifecycle.
        self._owns_lifecycle = owns_lifecycle

    def as_subagent_middleware(self) -> RetrievalTraceMiddleware:
        """A middleware sharing this accumulator for a subagent's stack, without the lifecycle."""
        return RetrievalTraceMiddleware(accumulator=self._accumulator, owns_lifecycle=False)

    def before_agent(self, state: Any, runtime: Any) -> None:
        if not self._owns_lifecycle:
            return
        thread_id: str = runtime.context.thread_id
        self._accumulator.reset(thread_id)
        logger.debug("Retrieval accumulator reset for thread=%s", thread_id)

    def after_agent(self, state: Any, runtime: Any) -> None:
        if not self._owns_lifecycle:
            return
        thread_id: str = runtime.context.thread_id
        texts = self._accumulator.texts(thread_id)
        self._accumulator.discard(thread_id)
        if not texts:
            return
        self._emit_span(texts)

    @staticmethod
    def _emit_span(texts: list[str]) -> None:
        chunks = [{"content": text[:MAX_SOURCE_CHARS]} for text in texts]
        with mlflow.start_span(name=RETRIEVAL_SPAN_NAME, span_type="RETRIEVER") as span:
            span.set_outputs(chunks)
        logger.info("Emitted the consolidated retrieval span with %d source(s)", len(chunks))
