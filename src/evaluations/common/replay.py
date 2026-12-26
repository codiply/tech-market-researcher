"""Replay a record's previous conversations for its eval user before the evaluated conversation.

A record may carry ``previous_conversations``: conversations replayed for the record's user so
the agent has real past threads (and the memory it learned from them) when the evaluated
conversation runs. Replay runs the agent for real over the conversations' user turns, so the
episodic digests and learned memory are genuine rather than scripted.
"""

import logging
from collections.abc import Mapping, Sequence
from uuid import uuid4

from evaluations.common.constants import EVALS_REPLAY_SESSION_ID_PREFIX
from evaluations.common.conversation import ensure_checkpointer
from evaluations.common.runtime_context import build_runtime_context
from tech_market_researcher.agents.main import TechMarketResearcherAgent

logger = logging.getLogger(__name__)


async def replay_previous_conversations(
    agent: TechMarketResearcherAgent,
    previous_conversations: Sequence[Mapping[str, object]],
    eval_user_id: str,
) -> None:
    """Replay the record's previous conversations for its eval user, in order.

    Each conversation runs as its own session (``replay-...``), distinct from the evaluated
    conversation's session, so the replay invocations are tagged apart in the traces while
    sharing the user's memory. Only user-role messages are carried; the agent replies for real.
    """
    ensure_checkpointer(agent)
    for index, conversation in enumerate(previous_conversations):
        raw_messages = conversation.get("messages")
        messages = [dict(message) for message in raw_messages] if isinstance(raw_messages, list) else []
        session_id = f"{EVALS_REPLAY_SESSION_ID_PREFIX}{uuid4().hex[:8]}"
        runtime_context = build_runtime_context({"user_id": eval_user_id, "session_id": session_id})
        logger.info(
            "Replaying previous conversation %d of %d for user %s in session %s (%d turn(s)).",
            index + 1,
            len(previous_conversations),
            eval_user_id,
            session_id,
            len(messages),
        )
        # The messages replay in order on one session: the checkpointer carries the
        # conversation, so each user message sees the agent's replies to the earlier ones.
        for message in messages:
            result = await agent.ainvoke([dict(message)], runtime_context)
            content = result["messages"][-1].content
            reply = content if isinstance(content, str) else str(content)
            logger.info("Replay session %s replied to a turn (%d character(s)).", session_id, len(reply))
