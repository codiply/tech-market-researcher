"""The simulated-conversation runner for goal-based examples.

Phoenix ships no conversation simulator (MLflow's ``ConversationSimulator`` is MLflow-only), so
the simulated user is implemented here: an LLM plays the user described by the example's goal,
persona and simulation guidelines, and pursues the goal against the agent until the goal is
achieved or the example's turn cap is reached. The user-model prompts mirror MLflow's simulator
prompts (``mlflow.genai.simulators.prompts``) so the same benchmark record produces an
equivalent simulated conversation on both platforms: the simulated user writes like a human,
never states the goal in its first message, and steers the conversation gradually toward it.

Each simulated conversation is one agent session: every turn runs on one runtime context, so
the checkpointer keeps the conversation alive across turns (as for scripted records). The
result is the same envelope ``run_conversation`` returns, so the same evaluators and extractors
read simulated conversations.
"""

import logging
from collections.abc import Mapping
from typing import Any

from phoenix.evals.llm import LLM

from evaluations.common.constants import GOAL_INPUT_KEY
from evaluations.common.conversation import ensure_checkpointer, new_tool_calls, render_conversation
from evaluations.common.prompts import bullets
from evaluations.common.runtime_context import build_runtime_context
from evaluations.phoenix.evaluators.judge_llm import gateway_llm
from tech_market_researcher.agents.main import TechMarketResearcherAgent
from tech_market_researcher.core.constants import ASSISTANT_ROLE, ROLE_KEY, USER_ROLE

logger = logging.getLogger(__name__)

# Fallback persona when the example does not define one; mirrors MLflow's simulator default.
DEFAULT_PERSONA = "You are an inquisitive user having a natural conversation."

INITIAL_USER_PROMPT = """Instructions:
You are role-playing as a real user interacting with an AI assistant.
- Write like a human user, not like an assistant or expert. Do not act as the helper or expert:
  NEVER answer the goal yourself, explain or teach concepts, give recommendations or solutions,
  correct the assistant, or otherwise sound like an authority rather than a user seeking help.
- Adhere to the given persona and continuously steer the conversation toward achieving the
  underlying goal. Do NOT discuss topics that are not relevant to the goal.
- Do not reveal understanding or expertise the persona would not plausibly have.
- Be concise (within 1-3 sentences), conversational, straightforward and not overly formal
  or verbose. Avoid structured explanations, lists, or polished phrasing.
- Do NOT reveal all persona details upfront.
- **CRITICAL**: Your first message must NOT directly state, ask about, or summarize your goal.
  Real users never open with "I want to [exact goal]." Instead, start with a specific,
  concrete question or request that is a natural *first step* toward the goal. If the goal
  has multiple components, pursue them gradually across turns — never request everything at
  once. The full goal should only become apparent over multiple turns.
- If simulation guidelines are provided, strictly follow them as requirements for how to
  conduct the conversation. They take precedence over default behavior. The guidelines
  describe how YOU (the user) should behave, not how the assistant should respond.

<persona>
Your role's persona is:
{persona}
</persona>

<goal>
Your underlying goal in this conversation is:
{goal}
</goal>
{guidelines_section}
Begin the conversation with a concise, natural opening message. Remember: do NOT state your
goal directly — start with a concrete, narrow question that naturally leads toward it."""

FOLLOWUP_USER_PROMPT = """
You are continuing to role-play as a real user interacting with an AI assistant.

Inputs:
<conversation>
Conversation so far:
{conversation_history}
</conversation>

<last_response>
The assistant just said:
{last_response}
</last_response>

<persona>
Your role's persona is:
{persona}
</persona>

<goal>
Your underlying goal in this conversation is:
{goal}
</goal>
{guidelines_section}
Instructions:
- Write a natural follow-up like a human user, not like an assistant or expert.
  Do not act as the helper or expert:
  NEVER answer the goal yourself, explain or teach concepts, give recommendations or solutions,
  correct the assistant, or otherwise sound like an authority rather than a user seeking help.
- Stay in character based on the persona and naturally react to what the assistant just said.
- Continue steering the conversation toward the underlying goal. Do NOT introduce topics
  unrelated to the goal.
- Do not reveal understanding or expertise the persona would not plausibly have.
- Be concise (within 1-3 sentences), conversational, and natural. Avoid structured
  explanations, lists, or polished phrasing.
- Do NOT reveal all persona details at once. Reveal information incrementally as the
  conversation progresses.
- If some parts of the goal have not yet been addressed, naturally steer future
  follow-ups toward those uncovered subtasks over time, without explicitly listing
  or enumerating them.
- If simulation guidelines are provided, strictly follow them as requirements for how to
  conduct the conversation. They take precedence over default behavior. The guidelines
  describe how YOU (the user) should behave, not how the assistant should respond."""

CHECK_GOAL_PROMPT = """A user has the following goal: {goal}

Conversation so far:
{conversation_history}

The assistant just responded with: {last_response}

Has the user's goal been FULLY and COMPLETELY achieved? The goal should only be considered \
achieved if the assistant has provided comprehensive, actionable information that fully \
addresses what the user wanted to learn or accomplish. Simply mentioning the topic or \
providing partial information is NOT enough.

You must output your response as a valid JSON object with the following format:
{{
  "rationale": "Reason for the assessment. Explain whether the goal has been achieved and why.
  Start each rationale with `Let's think step by step`",
  "result": "yes|no"
}}"""

# The goal-achievement check's structured output: a rationale (chain of thought, mirroring
# MLflow's) and a yes/no result. The gateway LLM generates it via tool calling.
_GOAL_CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {
            "type": "string",
            "description": "Reason for the assessment, explaining whether the goal has been achieved and why.",
        },
        "result": {
            "type": "string",
            "enum": ["yes", "no"],
            "description": "'yes' if the goal is achieved, 'no' otherwise.",
        },
    },
    "required": ["rationale", "result"],
}


def resolve_max_turns(metadata: Mapping[str, Any] | None, cap: int) -> int:
    """Return the example's conversation-turn cap: its own max_turns metadata, or the cap.

    Mirrors the MLflow harness reading the record's max_turns tag: the example's own cap may
    lower the configured cap, never raise it. A missing or malformed value falls back to the cap.
    """
    raw = (metadata or {}).get("max_turns")
    if raw is None:
        return cap
    try:
        return min(int(raw), cap)
    except TypeError, ValueError:
        logger.warning(
            "A goal-based example has a non-integer max_turns metadata value %r; using the cap.",
            raw,
        )
        return cap


def _guidelines_section(simulation_guidelines: str | list[str] | None) -> str:
    """Return the simulation-guidelines prompt section, or an empty string when none are given."""
    if not simulation_guidelines:
        return ""
    formatted = bullets(simulation_guidelines) if isinstance(simulation_guidelines, list) else simulation_guidelines
    return (
        "\n<simulation_guidelines>\n"
        "Follow these requirements for how YOU (the user) should conduct the "
        "conversation. Remember, you are the USER seeking help, not the assistant "
        "providing answers:\n"
        f"{formatted}\n"
        "</simulation_guidelines>"
    )


async def _generate_user_message(
    llm: LLM,
    goal_input: Mapping[str, Any],
    conversation: list[dict[str, str]],
    last_response: str,
) -> str:
    """Return the simulated user's next message, opening the conversation on the first turn.

    On later turns the conversation so far (minus the last assistant reply) is the history and
    the last assistant reply is quoted separately, mirroring MLflow's follow-up prompt.
    """
    goal = str(goal_input.get(GOAL_INPUT_KEY) or "")
    persona = str(goal_input.get("persona") or DEFAULT_PERSONA)
    guidelines_section = _guidelines_section(goal_input.get("simulation_guidelines"))
    if not conversation:
        prompt = INITIAL_USER_PROMPT.format(persona=persona, goal=goal, guidelines_section=guidelines_section)
    else:
        prompt = FOLLOWUP_USER_PROMPT.format(
            conversation_history=render_conversation(conversation[:-1]),
            last_response=last_response,
            persona=persona,
            goal=goal,
            guidelines_section=guidelines_section,
        )
    return str(await llm.async_generate_text(prompt)).strip()


async def _goal_achieved(llm: LLM, goal: str, conversation: list[dict[str, str]], last_response: str) -> bool:
    """Return whether the simulated user's goal has been fully achieved.

    A failed check continues the conversation (as MLflow's simulator does), so a flaky judge
    cannot end a simulated conversation early.
    """
    prompt = CHECK_GOAL_PROMPT.format(
        goal=goal, conversation_history=render_conversation(conversation), last_response=last_response
    )
    try:
        result = await llm.async_generate_object(prompt, _GOAL_CHECK_SCHEMA)
    except Exception:  # pylint: disable=broad-exception-caught
        logger.warning("Goal achievement check failed; continuing the simulated conversation.")
        return False
    return str(result.get("result", "")).strip().lower() == "yes"


async def simulate_conversation(
    agent: TechMarketResearcherAgent,
    goal_input: Mapping[str, Any],
    max_turns: int,
    user_model_name: str,
) -> dict[str, Any]:
    """Run a goal-based example as a simulated conversation and return its transcript result.

    Each turn the simulated user sends a message, the agent replies on its checkpointer
    session, and the conversation stops when the goal is achieved, the agent replies with an
    empty message, or the turn cap is reached.

    Returns the same envelope as ``run_conversation``: ``{"response": <final reply>,
    "conversation": [<role, content> ...], "tool_calls": [{"name", "arguments"} ...]}``.
    """
    ensure_checkpointer(agent)
    llm = gateway_llm(user_model_name)
    goal = str(goal_input.get(GOAL_INPUT_KEY) or "")
    # One runtime context for the whole conversation, so the checkpointer keeps it in a single
    # thread: every agent call resumes the conversation the simulated user is building.
    runtime_context = build_runtime_context(goal_input.get("context") or {})
    conversation: list[dict[str, str]] = []
    tool_calls: list[dict[str, Any]] = []
    seen_tool_call_ids: set[str] = set()
    response = ""
    for turn_number in range(1, max_turns + 1):
        user_message = await _generate_user_message(llm, goal_input, conversation, response)
        conversation.append({ROLE_KEY: USER_ROLE, "content": user_message})
        result = await agent.ainvoke([{ROLE_KEY: USER_ROLE, "content": user_message}], runtime_context)
        content = result["messages"][-1].content
        response = content if isinstance(content, str) else str(content)
        if not response.strip():
            # Mirror MLflow: an empty assistant reply stops the conversation and is not recorded.
            logger.info(
                "Simulated session %s stopped early: empty agent reply at turn %d of %d.",
                runtime_context.session_id,
                turn_number,
                max_turns,
            )
            break
        conversation.append({ROLE_KEY: ASSISTANT_ROLE, "content": response})
        tool_calls.extend(new_tool_calls(result["messages"], seen_tool_call_ids))
        logger.info(
            "Simulated session %s replied to turn %d of %d.",
            runtime_context.session_id,
            turn_number,
            max_turns,
        )
        if await _goal_achieved(llm, goal, conversation, response):
            logger.info(
                "Simulated session %s achieved its goal on turn %d of %d.",
                runtime_context.session_id,
                turn_number,
                max_turns,
            )
            break
    else:
        logger.info(
            "Simulated session %s reached its turn cap (%d) without achieving its goal.",
            runtime_context.session_id,
            max_turns,
        )
    return {"response": response, "conversation": conversation, "tool_calls": tool_calls}
