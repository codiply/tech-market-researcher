"""The agent's background processes: their registry, runner and builder."""

import asyncio
import logging
from collections.abc import Callable, Coroutine, Mapping
from functools import partial
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

from tech_market_researcher.agents.consolidation import MemoryConsolidationProcess
from tech_market_researcher.core.configuration import ApplicationConfig
from tech_market_researcher.core.constants import (
    BACKGROUND_PROCESS_MEMORY_CONSOLIDATION,
    BACKGROUND_PROCESS_MEMORY_CONSOLIDATION_ALL_USERS,
    BACKGROUND_PROCESS_SHUTDOWN_TIMEOUT_SECONDS,
)
from tech_market_researcher.core.errors import BackgroundProcessError
from tech_market_researcher.core.models import build_chat_model

logger = logging.getLogger(__name__)

# A background process's entry point: takes its parameters, returns its result.
BackgroundProcessHandler = Callable[[Mapping[str, Any]], Coroutine[Any, Any, Any]]


class BackgroundProcessManager:
    """Runs the registered background processes off the conversation hot path.

    The manager owns the process registry and the in-flight tasks, so the agent wrapper only has
    to delegate to it and await its pending processes at shutdown.
    """

    def __init__(self, processes: Mapping[str, BackgroundProcessHandler]) -> None:
        self._processes: dict[str, BackgroundProcessHandler] = dict(processes)
        # The in-flight background process tasks, awaited (then cancelled) at await_pending().
        self._tasks: set[asyncio.Task[Any]] = set()

    async def run(
        self,
        process_name: str,
        params: Mapping[str, Any] | None = None,
        wait: bool = True,
    ) -> Any:
        """Run a registered background process off the conversation hot path.

        Args:
            process_name: The registered process name.
            params: The process's parameters. ``memory_consolidation`` requires a ``user_id``;
                the separate ``memory_consolidation_all_users`` process sweeps every user and
                takes none.
            wait: When True, wait for the process and return its result, propagating failures;
                when False, return immediately and the process runs in the background, logging
                any failure. In-flight processes are awaited at await_pending().

        Returns:
            The process's result when waiting, otherwise None.
        """
        handler = self._processes.get(process_name)
        if handler is None:
            available = ", ".join(sorted(self._processes)) or "(none)"
            msg = f"Unknown background process '{process_name}'; available: {available}."
            raise BackgroundProcessError(msg)
        task: asyncio.Task[Any] = asyncio.create_task(
            handler(dict(params or {})), name=f"background-process-{process_name}"
        )
        self._tasks.add(task)
        task.add_done_callback(partial(self._on_task_done, process_name))
        logger.info("Started background process '%s' (wait=%s)", process_name, wait)
        if not wait:
            return None
        return await task

    def _on_task_done(self, process_name: str, task: asyncio.Task[Any]) -> None:
        """Drop a finished task from the in-flight set and log its failure, if any."""
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error("Background process '%s' failed", process_name, exc_info=task.exception())

    async def await_pending(self) -> None:
        """Await the in-flight background processes, cancelling any that outlive the shutdown wait."""
        tasks = set(self._tasks)
        if not tasks:
            return
        logger.info("Waiting for %d in-flight background process(es)", len(tasks))
        _, pending = await asyncio.wait(tasks, timeout=BACKGROUND_PROCESS_SHUTDOWN_TIMEOUT_SECONDS)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            logger.warning("Cancelled %d background process(es) that did not finish in time", len(pending))


def build_background_processes(
    config: ApplicationConfig,
    memory_store: AsyncPostgresStore | None,
    checkpointer: BaseCheckpointSaver[Any],
) -> dict[str, BackgroundProcessHandler]:
    """Build the agent's background processes, keyed by process name.

    The memory consolidation processes merge the users' recent conversations into the store's
    semantic memory document; they need the store, which config validation requires when
    consolidation is enabled.
    """
    processes: dict[str, BackgroundProcessHandler] = {}
    consolidation_config = config.supervisor.memory.consolidation
    if consolidation_config.enabled:
        assert memory_store is not None
        consolidation_model_config = consolidation_config.model or config.supervisor.model
        consolidation_connection = config.get_model_connection_details(consolidation_model_config)
        consolidation_process = MemoryConsolidationProcess(
            checkpointer=checkpointer,
            model=build_chat_model(consolidation_connection),
            store=memory_store,
            config=consolidation_config,
        )
        processes[BACKGROUND_PROCESS_MEMORY_CONSOLIDATION] = consolidation_process.run
        processes[BACKGROUND_PROCESS_MEMORY_CONSOLIDATION_ALL_USERS] = consolidation_process.run_all_users
        logger.info(
            "Registered the memory consolidation background processes, model: %s",
            consolidation_connection.qualified_model_name,
        )
    return processes
