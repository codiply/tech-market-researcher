"""Reading conversation threads off the checkpointer, shared by episodic recall and consolidation.

Thread ids are ``"{user_id}:{session_id}"``, and the user id is also tagged into the checkpoint
metadata, so a user's threads are matched on the metadata and scoped by the id prefix; other
users' conversations are never seen.
"""

import logging
from typing import Any, cast

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.base import BaseCheckpointSaver, Checkpoint
from langgraph.checkpoint.serde.types import _DeltaSnapshot
from langgraph.graph.message import add_messages

from tech_market_researcher.core.constants import (
    AGENT_CHECKPOINT_THREAD_ID_KEY,
    AGENT_CHECKPOINT_USER_ID_METADATA_KEY,
)

logger = logging.getLogger(__name__)

# Threads are "{user_id}:{session_id}"; the separator splits the two.
THREAD_ID_SEPARATOR = ":"


def message_role(message: Any) -> str | None:
    """Return a message's role ("human"/"ai"/...), tolerating dict-shaped messages."""
    if isinstance(message, BaseMessage):
        return message.type
    if isinstance(message, dict):
        role = message.get("type") or message.get("role")
        return str(role) if role is not None else None
    return None


def message_text(message: Any) -> str:
    """Return a message's text content, flattening content-block lists to plain text."""
    content = message.content if isinstance(message, BaseMessage) else message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return " ".join(part for part in parts if part)
    return str(content)


def session_id(thread_id: str) -> str:
    """Extract the session id from a "{user_id}:{session_id}" thread id."""
    _, _, session = thread_id.partition(THREAD_ID_SEPARATOR)
    return session or thread_id


async def thread_messages(checkpointer: BaseCheckpointSaver[Any], thread_id: str, checkpoint: Checkpoint) -> list[Any]:
    """Return a thread's messages, reconstructing them from the delta-channel history when needed.

    Postgres checkpointers offload large channels like ``messages`` into delta snapshots, so
    the latest checkpoint no longer carries them inline; the delta history then holds the seed
    plus every on-path write, which ``add_messages`` folds back into the full message list. A
    seed offloaded as a ``_DeltaSnapshot`` carries the accumulated state in its ``value``.
    """
    inline = (checkpoint.get("channel_values") or {}).get("messages") or []
    if inline:
        return inline
    try:
        history = await checkpointer.aget_delta_channel_history(
            config={"configurable": {AGENT_CHECKPOINT_THREAD_ID_KEY: thread_id}}, channels=["messages"]
        )
    except Exception:  # pylint: disable=broad-exception-caught
        logger.warning("Delta history lookup failed for thread %s", thread_id, exc_info=True)
        return []
    entry = history.get("messages")
    messages: list[Any] = []
    if entry is not None:
        seed = entry.get("seed")
        if isinstance(seed, _DeltaSnapshot):
            seed = seed.value
        messages = list(seed or [])
        for write in entry.get("writes") or []:
            messages = cast("list[Any]", add_messages(messages, write[2]))
    if messages:
        logger.debug("Reconstructed %d message(s) for thread %s from the delta history", len(messages), thread_id)
    return messages


async def latest_thread_checkpoints(
    checkpointer: BaseCheckpointSaver[Any],
    user_id: str,
) -> list[tuple[str, Checkpoint]]:
    """The latest checkpoint of each of the user's threads, newest first.

    Threads are matched on the user id tagged into the checkpoint metadata, so other users'
    conversations are never seen. A checkpoint whose thread id lacks the user's prefix is not
    one of the user's conversations and is skipped.
    """
    metadata_filter: dict[str, Any] = {AGENT_CHECKPOINT_USER_ID_METADATA_KEY: user_id}
    latest_by_thread: dict[str, Checkpoint] = {}
    async for checkpoint_tuple in checkpointer.alist(None, filter=metadata_filter):
        thread_id = checkpoint_tuple.config.get("configurable", {}).get(AGENT_CHECKPOINT_THREAD_ID_KEY)
        if not thread_id or not thread_id.startswith(f"{user_id}{THREAD_ID_SEPARATOR}"):
            continue
        checkpoint = checkpoint_tuple.checkpoint
        current = latest_by_thread.get(thread_id)
        if current is None or str(checkpoint.get("ts", "")) > str(current.get("ts", "")):
            latest_by_thread[thread_id] = checkpoint
    checkpoints = sorted(latest_by_thread.items(), key=lambda item: str(item[1].get("ts", "")), reverse=True)
    logger.debug("Found %d thread checkpoint(s) for user=%s", len(checkpoints), user_id)
    return checkpoints
