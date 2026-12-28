"""Episodic recall: a tool that searches the user's past conversations over the checkpointer."""

import json
import logging
import re
from typing import Any

from langchain.tools import ToolRuntime, tool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

from tech_market_researcher.core.common import AgentRuntimeContext, truncate_text
from tech_market_researcher.core.configuration import MemoryEpisodicRecallConfig
from tech_market_researcher.core.constants import (
    AGENT_EPISODIC_RECALL_DIGEST_MAX_CHARS,
    AGENT_EPISODIC_RECALL_RESULT_MAX_CHARS,
)
from tech_market_researcher.core.threads import (
    latest_thread_checkpoints,
    message_role,
    message_text,
    session_id,
    thread_messages,
)

logger = logging.getLogger(__name__)

# A JSON object in the ranking model's reply; braces are matched so nested objects survive.
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_RANKING_PROMPT = """You rank past conversations by how well they answer a user's query.

Query: {query}

Past conversations (0-indexed):
{threads}

Return only a JSON object of the form:
{{"relevant": [{{"index": <int>, "reason": "<one short sentence>"}}]}}
List the conversations that genuinely address the query, most relevant first, at most {max_results}.
Only include conversations that actually help answer the query; if none do, return {{"relevant": []}}.
Do not include any text outside the JSON object."""

_THREAD_DIGEST = """[{index}] session {session_id} (last activity {last_activity})
    user: {first_user_message}
    agent: {last_agent_message}"""


class _ThreadDigest:  # pylint: disable=too-few-public-methods
    """A compact summary of one past conversation, used for ranking and for the tool's result."""

    def __init__(self, thread_id: str, last_activity: str, first_user_message: str, last_agent_message: str) -> None:
        self.thread_id = thread_id
        self.session_id = session_id(thread_id)
        self.last_activity = last_activity
        self.first_user_message = first_user_message
        self.last_agent_message = last_agent_message

    def render(self, index: int) -> str:
        """Render the digest as a numbered block for the ranking prompt."""
        return _THREAD_DIGEST.format(
            index=index,
            session_id=self.session_id,
            last_activity=self.last_activity,
            first_user_message=truncate_text(self.first_user_message, AGENT_EPISODIC_RECALL_DIGEST_MAX_CHARS),
            last_agent_message=truncate_text(self.last_agent_message, AGENT_EPISODIC_RECALL_DIGEST_MAX_CHARS),
        )


def _build_digest(thread_id: str, messages: list[Any], last_activity: str) -> _ThreadDigest | None:
    """Build a conversation digest from a thread's messages, or None when it holds no usable ones."""
    first_user_message = next((message_text(m) for m in messages if message_role(m) in ("human", "user")), "")
    last_agent_message = next(
        (message_text(m) for m in reversed(messages) if message_role(m) in ("ai", "assistant")), ""
    )
    if not first_user_message and not last_agent_message:
        return None
    return _ThreadDigest(
        thread_id=thread_id,
        last_activity=last_activity,
        first_user_message=first_user_message,
        last_agent_message=last_agent_message,
    )


async def _collect_thread_digests(
    checkpointer: BaseCheckpointSaver[Any],
    user_id: str,
    max_threads_scanned: int,
) -> list[_ThreadDigest]:
    """Collect one digest per past conversation of the user, newest first, capped at the scan limit.

    The latest checkpoint of each thread contributes its digest; its messages come from the
    checkpoint itself, or from the delta-channel history when the checkpointer offloads them
    out of the checkpoint.
    """
    digests: list[_ThreadDigest] = []
    for thread_id, checkpoint in await latest_thread_checkpoints(checkpointer, user_id):
        messages = await thread_messages(checkpointer, thread_id, checkpoint)
        digest = _build_digest(thread_id, messages, str(checkpoint.get("ts", "")))
        if digest is not None:
            digests.append(digest)
    digests.sort(key=lambda digest: digest.last_activity, reverse=True)
    return digests[:max_threads_scanned]


def _parse_ranking(reply: str, max_results: int) -> list[tuple[int, str]]:
    """Parse the ranking model's reply into (thread index, reason) pairs, most relevant first.

    Falls back to an empty list when the reply holds no usable JSON, so the caller can fall back to
    recency. Indices outside the valid range are dropped.
    """
    match = _JSON_OBJECT_RE.search(reply)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        logger.debug("Episodic recall ranking reply was not valid JSON; falling back to recency")
        return []
    relevant = parsed.get("relevant") if isinstance(parsed, dict) else None
    if not isinstance(relevant, list):
        return []
    pairs: list[tuple[int, str]] = []
    for entry in relevant:
        if not isinstance(entry, dict):
            continue
        index = entry.get("index")
        if not isinstance(index, int) or index < 0:
            continue
        reason = entry.get("reason")
        pairs.append((index, str(reason) if reason else ""))
        if len(pairs) >= max_results:
            break
    return pairs


async def _rank_threads(
    model: BaseChatModel,
    query: str,
    digests: list[_ThreadDigest],
    max_results: int,
) -> list[tuple[_ThreadDigest, str]]:
    """Rank the conversation digests against the query with the model, most relevant first.

    Falls back to the most recent digests when the model's reply cannot be parsed.
    """
    if not digests:
        return []
    threads_text = "\n".join(digest.render(index) for index, digest in enumerate(digests))
    prompt = _RANKING_PROMPT.format(query=query, threads=threads_text, max_results=max_results)
    try:
        response = await model.ainvoke([HumanMessage(content=prompt)])
    except Exception:  # pylint: disable=broad-exception-caught
        logger.warning("Episodic recall ranking model call failed; falling back to recency", exc_info=True)
        return [(digest, "") for digest in digests[:max_results]]
    reply = message_text(response)
    pairs = _parse_ranking(reply, max_results)
    ranked: list[tuple[_ThreadDigest, str]] = []
    seen: set[int] = set()
    for index, reason in pairs:
        if index < len(digests) and index not in seen:
            seen.add(index)
            ranked.append((digests[index], reason))
    if not ranked:  # Unparseable reply; fall back to the most recent conversations.
        ranked = [(digest, "") for digest in digests[:max_results]]
    return ranked


def _format_results(ranked: list[tuple[_ThreadDigest, str]]) -> str:
    """Format the ranked conversations into the tool's result; each message is length-capped."""
    if not ranked:
        return "No past conversations relevant to the query were found for this user."
    lines = [f"Found {len(ranked)} relevant past conversation(s):", ""]
    for digest, reason in ranked:
        lines.append(f"session {digest.session_id} (last activity {digest.last_activity}):")
        lines.append(f"  user: {truncate_text(digest.first_user_message, AGENT_EPISODIC_RECALL_RESULT_MAX_CHARS)}")
        lines.append(f"  agent: {truncate_text(digest.last_agent_message, AGENT_EPISODIC_RECALL_RESULT_MAX_CHARS)}")
        if reason:
            lines.append(f"  why relevant: {reason}")
        lines.append("")
    return "\n".join(lines).rstrip()


def build_search_past_conversations_tool(
    checkpointer: BaseCheckpointSaver[Any],
    model: BaseChatModel,
    config: MemoryEpisodicRecallConfig,
):
    """Build the `search_past_conversations` tool over the checkpointer's thread store.

    The tool is scoped to the checkpointer, the ranking model and the recall config captured here;
    the user is taken from the runtime context on each call, so it only ever sees that user's
    conversations.
    """

    @tool
    async def search_past_conversations(query: str, runtime: ToolRuntime[AgentRuntimeContext]) -> str:
        """Search this user's past conversations for topics relevant to the query.

        Use this to recall what was discussed or concluded in earlier sessions with the same user,
        for example when they refer to previous work ("last time", "as we discussed", "what did we
        find about X"). Returns the most relevant past conversations, newest context first.
        """
        user_id = runtime.context.user_id
        digests = await _collect_thread_digests(checkpointer, user_id, config.max_threads_scanned)
        logger.debug("Episodic recall: collected %d thread digest(s) for ranking", len(digests))
        if not digests:
            return "No past conversations were found for this user."
        ranked = await _rank_threads(model, query, digests, config.max_results)
        logger.info("Episodic recall: ranked %d thread(s), returning %d", len(digests), len(ranked))
        return _format_results(ranked)

    return search_past_conversations
