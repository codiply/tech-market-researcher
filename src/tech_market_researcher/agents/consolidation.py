"""Background memory consolidation ("sleep-time compute").

The agent's memory consolidation background processes read users' recent conversations from the
checkpointer, ask a model to merge the durable facts into the user's semantic memory document (the
store's per-user AGENTS.md), and write the updated documents back, so later sessions start with
the consolidated memory. `memory_consolidation` consolidates one user; the separate
`memory_consolidation_all_users` process sweeps every user. They run off the conversation hot path
— triggered manually from the UIs, and by the evals after a record's previous conversations are
replayed — so consolidation never adds latency to a turn.
"""

import logging
from collections.abc import Mapping
from typing import Any, NamedTuple

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

from tech_market_researcher.core.common import truncate_text
from tech_market_researcher.core.configuration import MemoryConsolidationConfig
from tech_market_researcher.core.constants import (
    AGENT_CHECKPOINT_THREAD_ID_KEY,
    AGENT_MEMORY_CONSOLIDATION_MESSAGE_MAX_CHARS,
    AGENT_MEMORY_CONSOLIDATION_TRANSCRIPT_MAX_CHARS,
    AGENT_MEMORY_STORE_FILE_NAME,
    AGENT_MEMORY_STORE_USERS_NAMESPACE,
)
from tech_market_researcher.core.errors import BackgroundProcessError, MemoryError  # pylint: disable=redefined-builtin
from tech_market_researcher.core.memory import read_memory_document
from tech_market_researcher.core.threads import (
    THREAD_ID_SEPARATOR,
    latest_thread_checkpoints,
    message_role,
    message_text,
    session_id,
    thread_messages,
)

logger = logging.getLogger(__name__)

# Message roles whose turns feed the consolidation transcript; tool traffic is skipped.
_ROLE_LABELS = {"human": "user", "user": "user", "ai": "agent", "assistant": "agent"}

_CONSOLIDATION_PROMPT = """You maintain the memory document of one user of a tech market research assistant.

The document below is the user's current semantic memory: durable facts about the user and their work that the assistant should remember across sessions. The conversations after it are the user's most recent sessions with the assistant.

Merge the durable facts from the conversations into the document:

- Keep everything already in the document unless a conversation contradicts or supersedes it.
- Add only durable facts: stable interests, the companies and markets the user follows or covers, portfolio context, standing preferences and instructions, and conclusions the user asked to remember.
- Do not add one-off questions, ephemeral state, or details of a single session that do not outlive it.
- Prefer updating or merging existing entries over appending near-duplicates.
- Keep the document's existing structure, headings and style. If there is no document yet, write a concise one from scratch.
- Return only the updated document, with no commentary and no code fences.

Current memory document:
{current_document}

Recent conversations:
{transcript}"""

# One conversation's block in the rendered transcript.
_CONVERSATION_TEMPLATE = """[conversation {index}] session {session_id} (last activity {last_activity})
{turns}"""


class _Conversation(NamedTuple):
    """One of the user's recent conversations: its session id, last activity and user/agent turns."""

    session_id: str
    last_activity: str
    turns: list[tuple[str, str]]


def _strip_code_fences(document: str) -> str:
    """Strip wrapping code fences a model may add around the document, despite the prompt."""
    stripped = document.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        # Drop the opening fence (possibly with an info string) and the closing one.
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return stripped


class MemoryConsolidationProcess:  # pylint: disable=too-few-public-methods
    """The memory consolidation background processes over the checkpointer and the memory store."""

    def __init__(
        self,
        checkpointer: BaseCheckpointSaver[Any],
        model: BaseChatModel,
        store: AsyncPostgresStore,
        config: MemoryConsolidationConfig,
    ) -> None:
        self._checkpointer = checkpointer
        self._model = model
        self._store = store
        self._config = config

    async def run(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Consolidate one user's (params' ``user_id``) recent conversations.

        The user id is required: the all-users sweep is the separate memory_consolidation_all_users
        process, so this one can never sweep by accident. Returns per-user counts; the user is
        consolidated strictly, its failure raises.
        """
        user_id = params.get("user_id")
        if not user_id:
            msg = (
                "memory_consolidation requires a user_id; use the memory_consolidation_all_users "
                "process to consolidate every user."
            )
            raise BackgroundProcessError(msg)
        consolidated = await self._consolidate_user(str(user_id))
        return {"consolidated": int(consolidated), "skipped": int(not consolidated), "failed": 0}

    async def run_all_users(self, _params: Mapping[str, Any]) -> dict[str, Any]:
        """Consolidate every user's recent conversations (the memory_consolidation_all_users process).

        Best-effort sweep: one user's failure is logged and counted, never sinks the sweep. Takes
        no parameters; any are ignored.
        """
        user_ids = await self._discover_user_ids()
        counts = {"consolidated": 0, "skipped": 0, "failed": 0}
        for sweep_user_id in user_ids:
            try:
                consolidated = await self._consolidate_user(sweep_user_id)
            except Exception:  # pylint: disable=broad-exception-caught
                logger.warning("Memory consolidation failed for user=%s", sweep_user_id, exc_info=True)
                counts["failed"] += 1
                continue
            counts["consolidated" if consolidated else "skipped"] += 1
        logger.info(
            "Memory consolidation sweep finished: %d consolidated, %d skipped, %d failed of %d user(s)",
            counts["consolidated"],
            counts["skipped"],
            counts["failed"],
            len(user_ids),
        )
        return counts

    async def _discover_user_ids(self) -> list[str]:
        """Every user id seen in the checkpointer's threads, sorted."""
        user_ids: set[str] = set()
        async for checkpoint_tuple in self._checkpointer.alist(None):
            thread_id = checkpoint_tuple.config.get("configurable", {}).get(AGENT_CHECKPOINT_THREAD_ID_KEY)
            if not thread_id:
                continue
            user_id, separator, _ = thread_id.partition(THREAD_ID_SEPARATOR)
            if separator and user_id:
                user_ids.add(user_id)
        return sorted(user_ids)

    async def _consolidate_user(self, user_id: str) -> bool:
        """Consolidate one user's recent conversations; True when the memory document was updated."""
        conversations = await self._recent_conversations(user_id)
        if not conversations:
            logger.info("Memory consolidation: no conversations to consolidate for user=%s", user_id)
            return False
        current_document = await self._read_memory_document(user_id)
        updated_document = _strip_code_fences(
            await self._merge_document(current_document, self._render_transcript(conversations))
        )
        if not updated_document:
            msg = f"the consolidation model returned an empty memory document for user {user_id}"
            raise MemoryError(msg)
        await self._write_memory_document(user_id, updated_document)
        logger.info("Memory consolidation updated the memory document of user=%s", user_id)
        return True

    async def _recent_conversations(self, user_id: str) -> list[_Conversation]:
        """The user's most recent conversations, newest first, capped at max_conversations."""
        conversations: list[_Conversation] = []
        threads = await latest_thread_checkpoints(self._checkpointer, user_id)
        for thread_id, checkpoint in threads[: self._config.max_conversations]:
            messages = await thread_messages(self._checkpointer, thread_id, checkpoint)
            turns = [
                (_ROLE_LABELS[role], message_text(message))
                for message in messages
                if (role := message_role(message)) in _ROLE_LABELS
            ]
            if not turns:
                continue
            conversations.append(
                _Conversation(
                    session_id=session_id(thread_id),
                    last_activity=str(checkpoint.get("ts", "")),
                    turns=turns,
                )
            )
        return conversations

    def _render_transcript(self, conversations: list[_Conversation]) -> str:
        """Render the conversations newest-first, dropping older ones once the transcript cap is reached."""
        rendered: list[str] = []
        total_chars = 0
        for index, conversation in enumerate(conversations):
            turns = "\n".join(
                f"{label}: {truncate_text(message, AGENT_MEMORY_CONSOLIDATION_MESSAGE_MAX_CHARS)}"
                for label, message in conversation.turns
            )
            block = _CONVERSATION_TEMPLATE.format(
                index=index + 1,
                session_id=conversation.session_id,
                last_activity=conversation.last_activity,
                turns=turns,
            )
            if total_chars + len(block) > AGENT_MEMORY_CONSOLIDATION_TRANSCRIPT_MAX_CHARS:
                logger.debug(
                    "Memory consolidation: transcript cap reached; dropping %d older conversation(s)",
                    len(conversations) - index,
                )
                break
            rendered.append(block)
            total_chars += len(block)
        return "\n\n".join(rendered)

    async def _read_memory_document(self, user_id: str) -> str:
        """The user's current memory document ("" when the store holds none yet)."""
        return await read_memory_document(self._store, user_id)

    async def _merge_document(self, current_document: str, transcript: str) -> str:
        """Ask the model to merge the conversations' durable facts into the memory document."""
        prompt = _CONSOLIDATION_PROMPT.format(
            current_document=current_document or "(No memory document yet.)",
            transcript=transcript,
        )
        response = await self._model.ainvoke([HumanMessage(content=prompt)])
        return message_text(response).strip()

    async def _write_memory_document(self, user_id: str, document: str) -> None:
        """Write the consolidated document to the user's store namespace, in the agent's read format."""
        namespace = self._user_namespace(user_id)
        await self._store.aput(
            namespace,
            AGENT_MEMORY_STORE_FILE_NAME,
            {"content": document, "encoding": "utf-8"},
        )
        logger.debug(
            "Memory consolidation wrote %d character(s) to the memory document of user=%s", len(document), user_id
        )

    @staticmethod
    def _user_namespace(user_id: str) -> tuple[str, ...]:
        """The store namespace of the user's semantic memory (the one the agent reads at session start)."""
        return AGENT_MEMORY_STORE_USERS_NAMESPACE + (user_id,)
