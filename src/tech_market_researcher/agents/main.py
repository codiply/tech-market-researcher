"""Supervisor agent backed by the MLflow AI Gateway."""

import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import BackendProtocol
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.postgres.aio import AsyncPostgresStore
from pydantic import ConfigDict

from tech_market_researcher.agents.background_processes import (
    BackgroundProcessHandler,
    BackgroundProcessManager,
    build_background_processes,
)
from tech_market_researcher.capabilities.browser import BrowserSessionPool
from tech_market_researcher.capabilities.builders import (
    build_agent_middlewares,
    build_agent_tools,
    build_subagents,
    render_available_tools,
)
from tech_market_researcher.core.agent_backend import build_agent_backend
from tech_market_researcher.core.arguments import AgentCommandLineArguments
from tech_market_researcher.core.checkpointing import get_checkpointer
from tech_market_researcher.core.common import (
    AgentRuntimeContext,
    AsyncReleasableResource,
    BasePydanticModel,
    SessionId,
    UserSession,
)
from tech_market_researcher.core.configuration import ApplicationConfig, load_config
from tech_market_researcher.core.constants import (
    AGENT_CHECKPOINT_THREAD_ID_KEY,
    AGENT_CHECKPOINT_USER_ID_METADATA_KEY,
)
from tech_market_researcher.core.debug_dumps import write_debug_dumps
from tech_market_researcher.core.logging_setup import setup_agent_logging
from tech_market_researcher.core.memory import (
    build_memory_permissions,
    build_memory_routes,
    create_memory_store,
    read_memory_document,
)
from tech_market_researcher.core.models import build_chat_model
from tech_market_researcher.core.observability import agent_trace_context, setup_observability
from tech_market_researcher.core.skills import materialize_skill_bundles
from tech_market_researcher.core.tool_definitions_dump import agent_bound_tools

logger = logging.getLogger(__name__)


class TechMarketResearcherAgent:
    """The agent, wrapping each invocation in MLflow tracing with session and agent metadata."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        agent: CompiledStateGraph[Any, Any],
        environment: str,
        async_releasable_resources: Sequence[AsyncReleasableResource] = (),
        rubric: str | None = None,
        available_tools: str | None = None,
        background_processes: Mapping[str, BackgroundProcessHandler] | None = None,
        memory_store: AsyncPostgresStore | None = None,
    ) -> None:
        self._agent = agent
        self._environment = environment
        self._async_releasable_resources = tuple(async_releasable_resources)
        # The rubric the grader judges each response against; None when the rubric gate is off.
        self._rubric = rubric
        # A readable description of the tools the agent can call; None when not provided.
        self._available_tools = available_tools
        # The background processes runnable off the conversation hot path.
        self._background_manager = BackgroundProcessManager(background_processes or {})
        # The semantic memory store, for reading a user's memory document off the hot path;
        # None when the memory store is off.
        self._memory_store = memory_store

    @property
    def checkpointer(self) -> Any:
        """The wrapped graph's conversation checkpointer (None if the graph has none)."""
        return self._agent.checkpointer

    @property
    def available_tools(self) -> str | None:
        """A readable description of the tools the agent can call; None when not provided."""
        return self._available_tools

    async def read_user_memory_document(self, user_id: str) -> str:
        """The user's semantic memory document; "" when the store is off or holds none yet.

        Reads the same `AGENTS.md` document the agent reads at session start, so callers judge
        exactly what the agent saw, including any background process's updates written before.
        """
        if self._memory_store is None:
            return ""
        return await read_memory_document(self._memory_store, user_id)

    async def ainvoke(
        self,
        messages: list[dict[str, str]],
        context: AgentRuntimeContext,
    ) -> dict[str, Any]:
        """Run one turn, tracing it under the session id and agent metadata.

        Prior conversation is resumed from the checkpointer under the context's thread id,
        so messages should only contain the new turns.
        """
        # The user id is stored in the checkpoint metadata so sessions can later be listed per user.
        config: RunnableConfig = {
            "configurable": {AGENT_CHECKPOINT_THREAD_ID_KEY: context.thread_id},
            "metadata": {AGENT_CHECKPOINT_USER_ID_METADATA_KEY: context.user_id},
        }
        # The AgentRuntimeContext constructor always generates a session id, so it is never None here.
        assert context.session_id is not None
        # The rubric is passed on every invocation so the rubric middleware activates and keeps
        # its grading run sticky across turns; with no rubric the middleware is a no-op.
        agent_input: dict[str, Any] = {"messages": messages}
        if self._rubric is not None:
            agent_input["rubric"] = self._rubric
        with agent_trace_context(context.session_id, self._environment):
            result = await self._agent.ainvoke(agent_input, config=config, context=context, version="v1")
        logger.debug("Agent turn completed: session=%s, thread=%s", context.session_id, context.thread_id)
        return result

    async def __aenter__(self) -> "TechMarketResearcherAgent":
        """Enter the agent as an async context manager."""
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Exit the context, releasing the agent's async resources."""
        await self.close()

    async def close(self) -> None:
        """Release the agent's async resources, in the order they were provided.

        In-flight background processes are awaited first (and cancelled if they outlive the
        shutdown wait), so no task is left pending when the event loop stops.
        """
        await self._background_manager.await_pending()
        for resource in self._async_releasable_resources:
            await resource.close()

    async def get_messages(self, context: AgentRuntimeContext) -> list[BaseMessage]:
        """Return the stored messages for the conversation under the context's thread id, if any."""
        config: RunnableConfig = {"configurable": {AGENT_CHECKPOINT_THREAD_ID_KEY: context.thread_id}}
        state = await self._agent.aget_state(config)
        messages = state.values.get("messages", [])
        logger.debug("Replaying %d stored message(s) for thread=%s", len(messages), context.thread_id)
        return messages

    async def alist_user_sessions(self, context: AgentRuntimeContext) -> list[UserSession]:
        """Return the sessions stored for the context's user.

        Sessions are matched on the user id tagged into the checkpoint metadata by ainvoke, so
        other users' sessions are never visible.
        """
        # create_agent always builds the agent with a checkpointer, and get_messages relies on it.
        assert isinstance(self._agent.checkpointer, BaseCheckpointSaver)
        prefix = f"{context.user_id}:"
        first_unseen = datetime.min.replace(tzinfo=timezone.utc)
        last_activity: dict[SessionId, datetime] = {}
        metadata_filter: dict[str, Any] = {AGENT_CHECKPOINT_USER_ID_METADATA_KEY: context.user_id}
        async for checkpoint_tuple in self._agent.checkpointer.alist(None, filter=metadata_filter):
            thread_id = checkpoint_tuple.config["configurable"][AGENT_CHECKPOINT_THREAD_ID_KEY]
            if not thread_id.startswith(prefix):
                # Thread ids are always "{user_id}:{session_id}"; a checkpoint without the
                # prefix is not a session of this user and would yield a bogus session id.
                logger.debug("Skipping checkpoint with unexpected thread id format for user=%s", context.user_id)
                continue
            session_id: SessionId = thread_id[len(prefix) :]
            created_at = datetime.fromisoformat(checkpoint_tuple.checkpoint["ts"])
            if created_at > last_activity.get(session_id, first_unseen):
                last_activity[session_id] = created_at
        sessions = [
            UserSession(session_id=session_id, last_activity_at=ts) for session_id, ts in sorted(last_activity.items())
        ]
        logger.debug("Listed %d session(s) for user=%s", len(sessions), context.user_id)
        return sessions

    async def run_background_process(
        self,
        process_name: str,
        params: Mapping[str, Any] | None = None,
        wait: bool = True,
    ) -> Any:
        """Run a registered background process off the conversation hot path.

        See BackgroundProcessManager.run for the behavior and parameters.
        """
        return await self._background_manager.run(process_name, params, wait)


def _apply_config_mutations(
    config: ApplicationConfig,
    hooks: list[Callable[[ApplicationConfig], None]] | None,
) -> ApplicationConfig:
    """Apply the config mutation hooks in place, then re-validate the mutated config."""
    for hook in hooks or ():
        hook(config)
    return ApplicationConfig.model_validate(config)


class BuildDeepAgentResponse(BasePydanticModel):
    """The compiled agent, the rubric text it grades each response against (None when the
    rubric gate is off), a readable description of the tools the agent can call and the browser
    session pool the agent owns (None when the browser capability is off)."""

    # CompiledStateGraph is not a pydantic-compatible type, so skip schema generation for it.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent: CompiledStateGraph[Any, Any]
    rubric: str | None = None
    available_tools: str
    browser_pool: BrowserSessionPool | None = None


async def _build_deep_agent(
    config: ApplicationConfig,
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver[Any],
    backend: BackendProtocol,
    skills: list[str],
) -> BuildDeepAgentResponse:
    """Build the capability toolset, the middleware stack and the deep agent."""
    built_tools = await build_agent_tools(config, checkpointer, model, backend)
    middleware_container = build_agent_middlewares(config, built_tools.toolset, backend)
    memory_permissions = build_memory_permissions(config.supervisor.memory)
    agent = create_deep_agent(
        model=model,
        system_prompt=config.supervisor.system_prompt,
        tools=built_tools.tools,
        middleware=middleware_container.middleware_list,
        subagents=build_subagents(config, config.supervisor.subagents, built_tools.toolset, model, middleware_container)
        or None,
        context_schema=AgentRuntimeContext,
        checkpointer=checkpointer,
        skills=skills or None,
        backend=backend,
        permissions=memory_permissions or None,
    )
    return BuildDeepAgentResponse(
        agent=agent,
        rubric=middleware_container.rubric,
        available_tools=render_available_tools(agent_bound_tools(agent)),
        browser_pool=built_tools.browser_pool,
    )


async def _build_memory_store_and_routes(
    config: ApplicationConfig,
) -> tuple[AsyncPostgresStore | None, dict[str, BackendProtocol], list[AsyncReleasableResource]]:
    """Create the memory store (when enabled), the composite backend's memory routes and the store.

    The store reuses the checkpointer's postgres connection (validated to be postgres whenever memory
    needs it), keeping its own schema.
    """
    memory = config.supervisor.memory
    resources: list[AsyncReleasableResource] = []
    store: AsyncPostgresStore | None = None
    if memory.store.enabled:
        assert config.supervisor.checkpointer.postgres is not None
        store, store_resource = await create_memory_store(config.supervisor.checkpointer.postgres, memory.store)
        resources.append(store_resource)
    return store, build_memory_routes(memory, store), resources


async def create_agent(  # pylint: disable=too-many-locals
    args: AgentCommandLineArguments,
    config_mutations_hooks: list[Callable[[ApplicationConfig], None]] | None = None,
) -> TechMarketResearcherAgent:
    """Create the supervisor agent from the loaded config named by args.

    If given, the hooks in config_mutations_hooks mutate the loaded config in place before the
    agent is built. The returned agent is an async context manager: entering it binds the agent
    to the current event loop, and exiting it releases the agent's async resources (e.g. the
    connection pool).
    """
    config = load_config(args.config_name, args.extra_mixins)
    config = _apply_config_mutations(config, config_mutations_hooks)
    setup_agent_logging(config.logging)
    setup_observability(config.observability, config.environment)
    model_connection = config.get_model_connection_details(config.supervisor.model)
    logger.info(
        "Creating agent: config=%s, extra_mixins=%s, environment=%s, model=%s",
        args.config_name,
        args.extra_mixins,
        config.environment,
        model_connection.model_name,
    )
    model = build_chat_model(model_connection)
    # Accumulate releasable resources as they are constructed, so that if construction
    # fails, the caller never receives the agent and whatever was built is released here
    # (e.g. the sandbox pod) instead of leaking.
    async_releasable_resources: list[AsyncReleasableResource] = []
    try:
        checkpointer_wrapper = await get_checkpointer(config.supervisor.checkpointer)
        async_releasable_resources.append(checkpointer_wrapper)
        memory_store, memory_routes, memory_resources = await _build_memory_store_and_routes(config)
        async_releasable_resources.extend(memory_resources)
        backend, backend_resources = build_agent_backend(config.supervisor.backend, memory_routes)
        async_releasable_resources.extend(backend_resources)
        skills = materialize_skill_bundles(backend, config.supervisor.skill_bundles)
        built_agent = await _build_deep_agent(config, model, checkpointer_wrapper.checkpointer, backend, skills)
        if built_agent.browser_pool is not None:
            # The browser pool holds the agent's browser processes; release it with the rest.
            async_releasable_resources.append(built_agent.browser_pool)
        write_debug_dumps(config.debug, built_agent.agent)
        background_processes = build_background_processes(config, memory_store, checkpointer_wrapper.checkpointer)
    except BaseException:
        # The caller never receives the agent, so it cannot release the resources itself.
        for resource in async_releasable_resources:
            await resource.close()
        raise
    return TechMarketResearcherAgent(
        built_agent.agent,
        config.environment,
        async_releasable_resources=tuple(async_releasable_resources),
        rubric=built_agent.rubric,
        available_tools=built_agent.available_tools,
        background_processes=background_processes,
        memory_store=memory_store,
    )
