"""Multi-turn conversation orchestration shared by the evaluation platforms.

A dataset record holds a conversation in ``input.messages``. The agent replies to every
*trailing* user message (consecutive user turns at the end with no assistant reply yet);
everything before them is seeded history, loaded into the conversation thread first. A
record with one user turn is the existing single-turn case; a record with several user
turns and no assistant turns is a scripted conversation.

Each turn is sent to the agent in turn, and the agent's checkpointer resumes the
conversation under the same thread id, so each turn sees the agent's own previous
replies.

``run_conversation`` returns ``{"response": <final reply>, "conversation": [<role, content> ...],
"tool_calls": [{"name", "arguments"} ...], "tool_results": [{"name", "result"} ...]}``: the agent's
final reply, the full transcript (seeded history plus every user turn and the agent's reply to it,
in order), the tool calls the agent made across the turns, in order, and the results those calls
returned, in order.

The transcript keeps the seeded history, but ``render_conversation`` annotates the planted turns
(``SEED_HISTORY_MARKER`` prefix plus a note line) so evaluators judge them as context, not as the
agent's own replies.
"""

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from evaluations.common.constants import GOAL_INPUT_KEY
from evaluations.common.runtime_context import build_runtime_context
from tech_market_researcher.agents.main import TechMarketResearcherAgent
from tech_market_researcher.core.common import BasePydanticModel
from tech_market_researcher.core.constants import ASSISTANT_ROLE, ROLE_KEY, USER_ROLE

logger = logging.getLogger(__name__)

# Marker and note used when rendering a transcript that contains seeded history, so judges can
# tell the turns planted by the record apart from the agent's own replies.
SEED_HISTORY_MARKER = "[history]"
SEED_HISTORY_NOTE = (
    f"Note: lines prefixed with {SEED_HISTORY_MARKER} are seeded conversation history planted "
    "before the agent run; they are context, not the agent's own replies."
)


class MessageSplit(BasePydanticModel):
    """A record's messages split into the seeded history and the trailing user turns to run."""

    history: list[dict[str, str]]
    turns: list[dict[str, str]]


def split_record(messages: Sequence[dict[str, str]]) -> MessageSplit:
    """Split a record's messages into seeded history and the trailing user turns to run.

    The history is every message before the last block of consecutive user turns; the
    turns are that block. Raises ValueError for empty records, unknown roles, or records
    whose last message is an assistant turn (nothing left to answer).
    """
    if not messages:
        raise ValueError("A record must contain at least one message.")
    for message in messages:
        if message.get(ROLE_KEY) not in (USER_ROLE, ASSISTANT_ROLE):
            raise ValueError(f"Unknown message role: {message.get(ROLE_KEY)!r}.")
    if messages[-1].get(ROLE_KEY) != USER_ROLE:
        raise ValueError("A record must end with a user turn; an assistant turn has nothing to answer.")
    first_turn_index = seed_message_count(messages)
    return MessageSplit(history=list(messages[:first_turn_index]), turns=list(messages[first_turn_index:]))


def seed_message_count(messages: Sequence[dict[str, str]]) -> int:
    """Count the messages that make up the record's seeded history.

    I.e. every message before the last block of consecutive user turns, where the turns to
    actually run start; an empty or all-user record has no seeded history.
    """
    seed_count = len(messages)
    while seed_count > 0 and messages[seed_count - 1].get(ROLE_KEY) == USER_ROLE:
        seed_count -= 1
    return seed_count


def ensure_checkpointer(agent: TechMarketResearcherAgent) -> None:
    """Fail fast when the agent has no checkpointer, since multi-turn conversations need it.

    Without a checkpointer the agent cannot resume its prior turns, so every turn would be
    answered statelessly; raise instead of silently producing broken conversations.
    """
    if agent.checkpointer is None:
        raise ValueError(
            "The agent has no checkpointer, so multi-turn conversations cannot resume their "
            "prior turns; enable a checkpointer backend (supervisor.checkpointer) before running "
            "evaluations."
        )


class ConversationState:
    """Accumulates one conversation run: the transcript, the final reply and the tool activity.

    Both the scripted runner (:func:`run_conversation`) and the simulated runner
    (``evaluations.phoenix.simulator``) drive the agent turn by turn and collect the same
    envelope, so they share this state. Each agent call returns the thread's full message
    state (the checkpointer resumes the same thread across turns), so tool calls and results are
    deduplicated by id across turns.
    """

    def __init__(self, history: Sequence[dict[str, str]] = ()) -> None:
        self.conversation: list[dict[str, str]] = [dict(message) for message in history]
        self.response = ""
        self.tool_calls: list[dict[str, Any]] = []
        self.tool_results: list[dict[str, Any]] = []
        self._seen_tool_call_ids: set[str] = set()
        self._seen_tool_result_ids: set[str] = set()

    def append_turn(self, role: str, content: str) -> None:
        """Append one turn to the transcript."""
        self.conversation.append({ROLE_KEY: role, "content": content})

    def add_turn(self, messages: Sequence[Any]) -> None:
        """Collect the tool calls and results the agent made during a turn."""
        self.tool_calls.extend(new_tool_calls(messages, self._seen_tool_call_ids))
        self.tool_results.extend(new_tool_results(messages, self._seen_tool_result_ids))

    def result(self) -> dict[str, Any]:
        """Return the run's envelope: the final reply, the transcript, the tool calls and their results."""
        return {
            "response": self.response,
            "conversation": self.conversation,
            "tool_calls": self.tool_calls,
            "tool_results": self.tool_results,
        }


async def run_conversation(agent: TechMarketResearcherAgent, conversation_input: Mapping[str, Any]) -> dict[str, Any]:
    """Run the record's conversation and return the result.

    The seeded history and every trailing user turn share one runtime context, so the
    checkpointer keeps the conversation in a single thread: the first agent call receives
    history plus the first turn, and later calls receive one turn each. Multi-turn
    correctness depends on the checkpointer, so an agent without one fails fast here
    instead of silently answering every turn statelessly.
    """
    ensure_checkpointer(agent)
    split = split_record(conversation_input.get("messages", []))
    logger.info("Running a conversation of %d turn(s) with %d seeded message(s).", len(split.turns), len(split.history))
    runtime_context = build_runtime_context(conversation_input.get("context", {}))
    state = ConversationState(split.history)
    for position, turn in enumerate(split.turns):
        prefix = split.history if position == 0 else []
        result = await agent.ainvoke([*prefix, turn], runtime_context)
        content = result["messages"][-1].content
        state.response = content if isinstance(content, str) else str(content)
        state.append_turn(USER_ROLE, turn["content"])
        state.append_turn(ASSISTANT_ROLE, state.response)
        state.add_turn(result["messages"])
    return state.result()


def is_conversation_record(messages: Sequence[dict[str, str]]) -> bool:
    """True when the record needs conversation-level evaluation.

    I.e. it exercises the ``has_multiple_user_turns`` or ``has_seeded_history`` record
    shape dimensions: more than one user turn, or a scripted assistant turn in the history.
    """
    roles = [message.get(ROLE_KEY) for message in messages]
    return sum(role == USER_ROLE for role in roles) > 1 or any(role == ASSISTANT_ROLE for role in roles)


def is_goal_record(conversation_input: Any) -> bool:
    """True when the record's input is a goal-based conversation input (has a ``goal``).

    Such records have no scripted ``messages``: the simulated user drives the conversation.
    """
    return isinstance(conversation_input, Mapping) and bool(conversation_input.get(GOAL_INPUT_KEY))


def final_response(output: Any) -> str:
    """Return the agent's final reply from a predict output (dict) or a plain string."""
    if isinstance(output, Mapping):
        return str(output.get("response") or "")
    return str(output or "")


def conversation_messages(output: Any) -> list[dict[str, str]]:
    """Return the live transcript stored in a dict predict output; empty for plain strings."""
    if isinstance(output, Mapping):
        return output.get("conversation") or []
    return []


def output_tool_calls(output: Any) -> list[dict[str, Any]]:
    """Return the tool calls the agent made, stored in a dict predict output; empty otherwise."""
    if isinstance(output, Mapping):
        return output.get("tool_calls") or []
    return []


def output_tool_results(output: Any) -> list[dict[str, Any]]:
    """Return the results the agent's tool calls returned, stored in a dict predict output; empty otherwise."""
    if isinstance(output, Mapping):
        return output.get("tool_results") or []
    return []


def render_conversation(messages: list[dict[str, str]], seed_count: int = 0) -> str:
    """Render a transcript as a plain-text ``role: content`` exchange, one message per line.

    The first ``seed_count`` messages are seeded history: each is prefixed with
    ``SEED_HISTORY_MARKER`` and a ``SEED_HISTORY_NOTE`` line is prepended, so the judge treats
    the planted turns as context rather than the agent's own replies.
    """
    lines = [SEED_HISTORY_NOTE] if seed_count else []
    lines.extend(
        f"{SEED_HISTORY_MARKER + ' ' if index < seed_count else ''}{message[ROLE_KEY]}: {message['content']}"
        for index, message in enumerate(messages)
    )
    return "\n".join(lines)


def new_tool_calls(messages: Sequence[Any], seen_tool_call_ids: set[str]) -> list[dict[str, Any]]:
    """Return the tool calls made during a turn, as ``{name, arguments}`` objects.

    Each agent call returns the thread's full message state (the checkpointer resumes the same
    thread across turns), so tool calls already collected for an earlier turn are skipped; the
    call id dedupes within a turn, falling back to name and arguments for calls without one.
    Callers driving a multi-turn thread share one ``seen_tool_call_ids`` set across turns.
    """
    calls: list[dict[str, Any]] = []
    for message in messages:
        for tool_call in getattr(message, "tool_calls", None) or []:
            call_id = tool_call.get("id") or f"{tool_call.get('name')}:{tool_call.get('args')!r}"
            if call_id in seen_tool_call_ids:
                continue
            seen_tool_call_ids.add(call_id)
            calls.append({"name": tool_call["name"], "arguments": tool_call.get("args") or {}})
    return calls


def new_tool_results(messages: Sequence[Any], seen_tool_result_ids: set[str]) -> list[dict[str, Any]]:
    """Return the tool results received during a turn, as ``{name, result}`` objects.

    Mirrors :func:`new_tool_calls`: each agent call returns the thread's full message state, so
    results already collected for an earlier turn are skipped; the tool call id dedupes (falling
    back to name and content for results without one). Callers driving a multi-turn thread share
    one ``seen_tool_result_ids`` set across turns.
    """
    results: list[dict[str, Any]] = []
    for message in messages:
        if getattr(message, "type", None) != "tool":
            continue
        tool_call_id = getattr(message, "tool_call_id", None) or f"{getattr(message, 'name', '')}:{message.content!r}"
        if tool_call_id in seen_tool_result_ids:
            continue
        seen_tool_result_ids.add(tool_call_id)
        content = getattr(message, "content", "")
        results.append(
            {
                "name": getattr(message, "name", None) or "",
                "result": content if isinstance(content, str) else str(content),
            }
        )
    return results
