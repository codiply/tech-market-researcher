"""Persistent memory: the Postgres store, composite-backend routes, memory middleware, permissions.

Memory is split into independently switchable pieces (see MemoryConfig):

- **store**: semantic memory loaded by deepagents' `MemoryMiddleware` from `AGENTS.md` files kept in
  a Postgres `StoreBackend`. User memory is scoped per user; agent memory (learned heuristics) is
  shared across the deployment. The store reuses the postgres checkpointer's connection but keeps
  its own schema.
- **files**: per-user memory files (interests, portfolio context, preferences) on disk, plus an
  org-level read-only policy directory. Both are routed through the composite backend under
  `/memories/`, so the agent reads and updates them with the ordinary file tools. Writes below the
  policy route are denied by a filesystem permission.
- **episodic_recall**: a `search_past_conversations` tool over the checkpointer's thread store
  (built in capabilities/memory.py), letting the agent recall earlier sessions with the same user.
"""

import logging
import re
from typing import Any, cast

from deepagents import FilesystemPermission, MemoryMiddleware
from deepagents.backends import BackendProtocol, FilesystemBackend, StoreBackend
from deepagents.middleware.memory import MEMORY_SYSTEM_PROMPT, MemoryState, MemoryStateUpdate
from langchain.agents.middleware.types import AgentMiddleware
from langgraph.runtime import Runtime
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from tech_market_researcher.core.checkpointing import _build_postgres_connection_info
from tech_market_researcher.core.common import AsyncReleasableResource
from tech_market_researcher.core.configuration import (
    MemoryConfig,
    MemoryStoreConfig,
    PostgresCheckpointerConfig,
)
from tech_market_researcher.core.constants import (
    AGENT_BACKEND_MAX_FILE_SIZE_MB,
    AGENT_MEMORY_POLICY_ROUTE,
    AGENT_MEMORY_POLICY_SOURCE,
    AGENT_MEMORY_POLICY_WRITE_DENY_PATTERN,
    AGENT_MEMORY_STORE_AGENT_ROUTE,
    AGENT_MEMORY_STORE_AGENT_SOURCE,
    AGENT_MEMORY_STORE_AGENTS_NAMESPACE,
    AGENT_MEMORY_STORE_FILE_NAME,
    AGENT_MEMORY_STORE_USER_ROUTE,
    AGENT_MEMORY_STORE_USER_SOURCE,
    AGENT_MEMORY_STORE_USERS_NAMESPACE,
    AGENT_MEMORY_USER_FILE_NAMES,
    AGENT_MEMORY_USER_ID_PLACEHOLDER,
    AGENT_MEMORY_USERS_ROUTE,
)
from tech_market_researcher.core.errors import ConfigurationError, MemoryError  # pylint: disable=redefined-builtin

logger = logging.getLogger(__name__)

# HTML comments are stripped from memory content before it is injected into the prompt, matching
# deepagents' MemoryMiddleware behaviour (memory files may carry comments meant for humans).
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


class UserScopedMemoryMiddleware(MemoryMiddleware):
    """`MemoryMiddleware` whose sources may carry a `{user_id}` placeholder.

    The placeholder is resolved per invocation from the runtime context's user_id, so one middleware
    instance serves every user: each user's memory files live under their own path on the backend,
    and only that user's files are injected into the prompt. Sources without the placeholder (store
    and policy memory) are loaded unchanged.
    """

    def _resolve_sources(self, runtime: Runtime) -> list[str]:
        if not any(AGENT_MEMORY_USER_ID_PLACEHOLDER in source for source in self.sources):
            return list(self.sources)
        user_id = getattr(getattr(runtime, "context", None), "user_id", None)
        if not user_id:
            msg = (
                "memory sources contain the '{user_id}' placeholder, but the runtime context has no "
                "user_id; the agent must be invoked with an AgentRuntimeContext"
            )
            raise MemoryError(msg)
        return [source.replace(AGENT_MEMORY_USER_ID_PLACEHOLDER, user_id) for source in self.sources]

    # The override drops deepagents' unused `config` argument (the framework only injects arguments
    # a hook declares); the resulting signature mismatch is suppressed for pylint and mypy alike.
    # pylint: disable-next=arguments-differ
    def before_agent(self, state: MemoryState, runtime: Runtime) -> MemoryStateUpdate | None:  # type: ignore[override]
        """Load memory synchronously, resolving any `{user_id}` placeholder in the sources."""
        if "memory_contents" in state:
            return None
        sources = self._resolve_sources(runtime)
        return MemoryStateUpdate(memory_contents=self._load_contents(self._backend.download_files(sources), sources))

    # pylint: disable-next=arguments-differ
    async def abefore_agent(  # type: ignore[override]
        self, state: MemoryState, runtime: Runtime
    ) -> MemoryStateUpdate | None:
        """Load memory asynchronously, resolving any `{user_id}` placeholder in the sources."""
        if "memory_contents" in state:
            return None
        sources = self._resolve_sources(runtime)
        results = await self._backend.adownload_files(sources)
        return MemoryStateUpdate(memory_contents=self._load_contents(results, sources))

    def _load_contents(self, results: list[Any], sources: list[str]) -> dict[str, str]:
        contents: dict[str, str] = {}
        for path, response in zip(sources, results, strict=True):
            if response.error is not None:
                if response.error == "file_not_found":
                    continue
                msg = f"failed to load memory source {path}: {response.error}"
                raise MemoryError(msg)
            if response.content is not None:
                contents[path] = response.content.decode("utf-8")
                logger.debug("Loaded memory from %s", path)
        return contents

    def _format_agent_memory(self, contents: dict[str, str], template: str = MEMORY_SYSTEM_PROMPT) -> str:
        """Format memory into the prompt, iterating the loaded (resolved) paths in load order."""
        sections = []
        for path, raw in contents.items():
            stripped = _HTML_COMMENT_RE.sub("", raw).rstrip()
            if not stripped:
                continue
            sections.append(f"{path}\n\n{stripped}")
        if not sections:
            return template.format(agent_memory="(No memory loaded)")
        return template.format(agent_memory="\n\n".join(sections))


class MemoryStoreReleasableResource:  # pylint: disable=too-few-public-methods
    """Releases the memory store's connection pool when the agent shuts down."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def close(self) -> None:
        """Close the connection pool."""
        await self._pool.close()
        logger.info("Closed the memory store connection pool")


async def create_memory_store(
    checkpointer_config: PostgresCheckpointerConfig,
    store_config: MemoryStoreConfig,
) -> tuple[AsyncPostgresStore, AsyncReleasableResource]:
    """Create the Postgres store for semantic memory, reusing the checkpointer's connection.

    The store tables live in their own schema (`store_config.schema_name`), so memory rows never mix
    with checkpoint rows. Must be awaited on the event loop the agent runs on: the store binds to
    the loop it is created on.
    """
    schema = store_config.schema_name
    connection_info = _build_postgres_connection_info(checkpointer_config)
    async with await AsyncConnection.connect(connection_info) as conn:
        await conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
    pool = AsyncConnectionPool(
        conninfo=connection_info,
        open=False,
        kwargs={
            # Point the search_path at the memory schema so the store's unqualified table names
            # resolve there rather than in the checkpoint schema.
            "options": f"-c search_path={schema}",
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )
    await pool.open()
    store = AsyncPostgresStore(cast(AsyncConnectionPool[AsyncConnection[dict[str, Any]]], pool))
    await store.setup()
    logger.info("Memory store ready in schema %s", schema)
    return store, MemoryStoreReleasableResource(pool)


async def read_memory_document(store: AsyncPostgresStore, user_id: str) -> str:
    """The user's semantic memory document content; "" when the store holds none yet.

    This is the same `AGENTS.md` document the agent reads at session start, so callers see exactly
    what the agent saw (including any background process's updates written before the call).
    """
    item = await store.aget(AGENT_MEMORY_STORE_USERS_NAMESPACE + (user_id,), AGENT_MEMORY_STORE_FILE_NAME)
    if item is None:
        return ""
    content = item.value.get("content")
    if isinstance(content, list):  # Legacy list[str] content, as deepagents' StoreBackend joins it.
        content = "\n".join(str(line) for line in content)
    return str(content or "")


def _user_store_namespace(runtime: Runtime) -> tuple[str, ...]:
    """Store namespace for the current user's semantic memory."""
    user_id = getattr(getattr(runtime, "context", None), "user_id", None)
    if not user_id:
        msg = "the memory store namespace requires user_id in the runtime context"
        raise MemoryError(msg)
    return AGENT_MEMORY_STORE_USERS_NAMESPACE + (user_id,)


def _agent_store_namespace(_runtime: Runtime) -> tuple[str, ...]:
    """Store namespace for the agent's shared semantic memory (learned heuristics)."""
    return AGENT_MEMORY_STORE_AGENTS_NAMESPACE


def _user_scoped_agent_store_namespace(runtime: Runtime) -> tuple[str, ...]:
    """Store namespace for the agent's semantic memory, scoped to the current user.

    Used during evals, where the shared deployment-wide agent memory would let one record's
    writes leak into every later record and run. The discriminator is the runtime user_id, the
    same identity that already scopes user store memory and user files.
    """
    user_id = getattr(getattr(runtime, "context", None), "user_id", None)
    if not user_id:
        msg = "the agent memory store namespace requires user_id in the runtime context"
        raise MemoryError(msg)
    return AGENT_MEMORY_STORE_AGENTS_NAMESPACE + (user_id,)


def build_memory_routes(
    memory_config: MemoryConfig,
    memory_store: AsyncPostgresStore | None,
) -> dict[str, BackendProtocol]:
    """Build the composite-backend routes that mount memory under `/memories/`.

    Returns an empty dict when memory is disabled, leaving the backend untouched. The composite
    backend matches routes by longest prefix, so the store routes and the per-user files route never
    collide.
    """
    routes: dict[str, BackendProtocol] = {}
    files = memory_config.files
    if files.enabled:
        logger.info("Mounting per-user memory files from %s", files.root_dir)
        routes[AGENT_MEMORY_USERS_ROUTE] = FilesystemBackend(
            root_dir=files.root_dir,
            virtual_mode=True,
            max_file_size_mb=AGENT_BACKEND_MAX_FILE_SIZE_MB,
        )
        if not files.policy_dir.is_dir():
            msg = (
                f"memory.files.policy_dir '{files.policy_dir}' does not exist; create it with an "
                "AGENTS.md policy file, or disable memory.files"
            )
            raise ConfigurationError(msg)
        logger.info("Mounting read-only org policy memory from %s", files.policy_dir)
        routes[AGENT_MEMORY_POLICY_ROUTE] = FilesystemBackend(
            root_dir=files.policy_dir,
            virtual_mode=True,
            max_file_size_mb=AGENT_BACKEND_MAX_FILE_SIZE_MB,
        )
    store = memory_config.store
    if store.enabled:
        if memory_store is None:
            msg = "memory.store is enabled but no memory store was created"
            raise MemoryError(msg)
        logger.info("Mounting user-scoped semantic memory in the store")
        routes[AGENT_MEMORY_STORE_USER_ROUTE] = StoreBackend(store=memory_store, namespace=_user_store_namespace)
        if store.user_scoped_agent_memory:
            logger.info("Mounting user-scoped agent semantic memory in the store")
            routes[AGENT_MEMORY_STORE_AGENT_ROUTE] = StoreBackend(
                store=memory_store, namespace=_user_scoped_agent_store_namespace
            )
        else:
            logger.info("Mounting agent-scoped semantic memory in the store")
            routes[AGENT_MEMORY_STORE_AGENT_ROUTE] = StoreBackend(store=memory_store, namespace=_agent_store_namespace)
    return routes


def build_memory_sources(memory_config: MemoryConfig) -> list[str]:
    """List the memory sources the memory middleware injects into the system prompt.

    Per-user file sources carry the `{user_id}` placeholder, resolved per invocation. Returns an
    empty list when no memory source is enabled.
    """
    sources: list[str] = []
    if memory_config.files.enabled:
        for file_name in AGENT_MEMORY_USER_FILE_NAMES:
            sources.append(f"{AGENT_MEMORY_USERS_ROUTE}{AGENT_MEMORY_USER_ID_PLACEHOLDER}/{file_name}")
        sources.append(AGENT_MEMORY_POLICY_SOURCE)
    if memory_config.store.enabled:
        sources.append(AGENT_MEMORY_STORE_USER_SOURCE)
        sources.append(AGENT_MEMORY_STORE_AGENT_SOURCE)
    return sources


def build_memory_middleware(
    memory_config: MemoryConfig,
    backend: BackendProtocol,
) -> AgentMiddleware[Any, Any, Any] | None:
    """Build the memory middleware that injects memory sources into the system prompt.

    Returns None when no memory source is enabled, so the agent runs without memory injection.
    """
    sources = build_memory_sources(memory_config)
    if not sources:
        return None
    logger.info("Memory middleware will inject %d source(s)", len(sources))
    return UserScopedMemoryMiddleware(backend=backend, sources=sources)


def build_memory_permissions(memory_config: MemoryConfig) -> list[FilesystemPermission]:
    """Build the filesystem permissions enforcing the read-only/writable memory distinction.

    The org-level policy memory is read-only: every write operation below its route is denied, while
    reads remain allowed. Returns an empty list when the files memory (and thus the policy) is
    disabled.
    """
    if not memory_config.files.enabled:
        return []
    return [
        FilesystemPermission(
            operations=["write"],
            paths=[AGENT_MEMORY_POLICY_WRITE_DENY_PATTERN],
            mode="deny",
        )
    ]
