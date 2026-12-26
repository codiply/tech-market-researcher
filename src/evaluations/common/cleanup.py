"""Post-evaluation cleanup of the evals vector store and accumulated eval memory."""

import asyncio
import logging
import shutil
from pathlib import Path

from psycopg import AsyncConnection

from evaluations.common.constants import EVALS_USER_ID_PREFIX
from tech_market_researcher.core.arguments import AgentCommandLineArguments
from tech_market_researcher.core.configuration import ApplicationConfig, CheckpointerBackend, load_config
from tech_market_researcher.core.constants import (
    AGENT_MEMORY_STORE_AGENTS_NAMESPACE,
    AGENT_MEMORY_STORE_USERS_NAMESPACE,
)
from tech_market_researcher.integrations.chroma.collection import delete_collections_with_metadata
from tech_market_researcher.integrations.chroma.common import get_client

logger = logging.getLogger(__name__)


# The metadata key the evals agent config (evals mixin) uses to tag every collection the agent
# creates; the value names the evaluation platform, so the cleanup deletes exactly this
# platform's collections and leaves a concurrent run on the other platform alone.
EVALS_COLLECTION_TAG_KEY = "created_during_evals"

# The tables a checkpoint thread's rows live in; deleting a thread removes its rows from all three,
# mirroring langgraph's AsyncPostgresSaver.adelete_thread (which cleanup does not call, to avoid
# standing up a checkpointer just to tear one down).
_CHECKPOINT_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


def cleanup_evals_collections(agent_args: AgentCommandLineArguments, run_id: str) -> None:
    """Delete this platform's evals collections and this run's accumulated eval memory.

    Vector store: only collections tagged for this platform (EVALS_COLLECTION_TAG_KEY) are removed,
    so a normal run's untagged collections are never touched. Eval memory: the store namespaces,
    per-user memory files, and checkpoint threads of the eval users carrying this run's id are
    removed, so a concurrent run on the same platform is untouched. The memory cleanup only
    reclaims storage; correctness never depends on it, because the run id already makes previous
    runs' memory invisible to the agent.

    Failures are logged, never raised: the cleanup runs after the evaluation, so it must not mask
    the evaluation's own outcome.
    """
    try:
        config = load_config(agent_args.config_name, agent_args.extra_mixins)
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Failed to load the agent config for cleanup; nothing was cleaned up")
        return
    _delete_tagged_collections(config)
    _delete_eval_memory(config, run_id)


def _delete_tagged_collections(config: ApplicationConfig) -> None:
    tag_value = config.indexing.additional_collection_metadata.get(EVALS_COLLECTION_TAG_KEY)
    if tag_value is None:
        logger.warning("No %s tag in the agent config; nothing to clean up", EVALS_COLLECTION_TAG_KEY)
        return
    try:
        asyncio.run(_adelete_tagged_collections(config, tag_value))
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Failed to clean up the evals vector store; the tagged collections may need manual deletion")


async def _adelete_tagged_collections(config: ApplicationConfig, tag_value: str) -> None:
    client = await get_client(config.indexing.chroma_url_env_var)
    tag = {EVALS_COLLECTION_TAG_KEY: tag_value}
    deleted = await delete_collections_with_metadata(client, tag)
    logger.info("Deleted %d evals collection(s) tagged with %s", deleted, tag)


def _delete_eval_memory(config: ApplicationConfig, run_id: str) -> None:
    try:
        asyncio.run(_adelete_eval_memory(config, run_id))
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Failed to clean up the evals memory; stale eval users may need manual removal")


async def _adelete_eval_memory(config: ApplicationConfig, run_id: str) -> None:
    memory = config.supervisor.memory

    deleted_file_dirs = _delete_user_file_dirs(memory.files.root_dir, run_id) if memory.files.enabled else 0

    postgres = config.supervisor.checkpointer.postgres
    if postgres is None:
        logger.warning("Agent checkpointer has no postgres settings; skipping eval checkpoint and store cleanup")
        return

    deleted_threads = 0
    deleted_store_records = 0
    conn = await AsyncConnection.connect(
        host=postgres.host,
        port=postgres.port,
        dbname=postgres.db_name,
        user=postgres.db_user,
        password=postgres.db_password.get_secret_value(),
    )
    try:
        if config.supervisor.checkpointer.backend == CheckpointerBackend.POSTGRES:
            deleted_threads = await _delete_eval_threads(conn, postgres.schema_name, run_id)
        if memory.store.enabled:
            deleted_store_records = await _delete_eval_store_records(conn, memory.store.schema_name, run_id)
    finally:
        await conn.close()

    logger.info(
        "Cleaned eval memory for run id %s: %d user file director(ies), %d checkpoint thread(s), %d store record(s)",
        run_id,
        deleted_file_dirs,
        deleted_threads,
        deleted_store_records,
    )


def _delete_user_file_dirs(root_dir: Path, run_id: str) -> int:
    """Remove this run's eval users' memory-file directories under the platform memory root."""
    if not root_dir.is_dir():
        return 0
    prefix = f"{EVALS_USER_ID_PREFIX}-"
    suffix = f"-{run_id}"
    deleted = 0
    for entry in root_dir.iterdir():
        if not (entry.name.startswith(prefix) and entry.name.endswith(suffix)):
            continue
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        deleted += 1
    return deleted


async def _delete_eval_threads(conn: AsyncConnection, schema: str, run_id: str) -> int:
    """Delete this run's eval users' checkpoint threads, mirroring AsyncPostgresSaver.adelete_thread."""
    pattern = f"{EVALS_USER_ID_PREFIX}-%-{run_id}:%"
    cursor = await conn.execute(
        f'SELECT DISTINCT thread_id FROM "{schema}".checkpoints WHERE thread_id LIKE %s',
        (pattern,),
    )
    thread_count = len(await cursor.fetchall())
    for table in _CHECKPOINT_TABLES:
        await conn.execute(f'DELETE FROM "{schema}".{table} WHERE thread_id LIKE %s', (pattern,))
    await conn.commit()
    return thread_count


async def _delete_eval_store_records(conn: AsyncConnection, schema: str, run_id: str) -> int:
    """Delete this run's eval users' store namespaces: per-user memory and per-user agent memory."""
    user_namespace = ".".join(AGENT_MEMORY_STORE_USERS_NAMESPACE)
    agent_namespace = ".".join(AGENT_MEMORY_STORE_AGENTS_NAMESPACE)
    user_pattern = f"{user_namespace}.{EVALS_USER_ID_PREFIX}-%-{run_id}"
    agent_pattern = f"{agent_namespace}.{EVALS_USER_ID_PREFIX}-%-{run_id}"
    cursor = await conn.execute(
        f'SELECT count(*) FROM "{schema}".store WHERE prefix LIKE %s OR prefix LIKE %s',
        (user_pattern, agent_pattern),
    )
    row = await cursor.fetchone()
    record_count = row[0] if row is not None else 0
    await conn.execute(
        f'DELETE FROM "{schema}".store WHERE prefix LIKE %s OR prefix LIKE %s',
        (user_pattern, agent_pattern),
    )
    await conn.commit()
    return record_count
