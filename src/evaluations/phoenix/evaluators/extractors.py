"""The Phoenix input-mapping functions that bind the evaluators' prompt fields to example values."""

import json
from collections.abc import Mapping
from typing import Any

from evaluations.common.conversation import (
    conversation_messages,
    final_response,
    output_tool_calls,
    output_tool_results,
    render_conversation,
    seed_message_count,
)
from evaluations.common.fields import get_field, get_field_list
from evaluations.common.prompts import bullets
from tech_market_researcher.capabilities.verification import VERIFY_SOURCE_TOOL_NAME

# The dataset example fields the evaluators and the harness read from, kept in sync with
# to_phoenix_example in bootstrapping/datasets/phoenix.py (which uploads the full record as the
# example; fields no evaluator or the harness reads are inert on this platform):
#   example output:   expected_response, expected_facts, expected_memory, expected_tool_calls
#   example metadata: guidelines, tags, source_documents, max_turns, previous_conversations,
#                     background_processes, unique_id
# The benchmark dataset populates all of these; examples without a field simply make the
# evaluators that need it inapplicable. The max_turns metadata is read by the harness (the
# conversation simulator, see evaluations/phoenix/simulator.py), not by an evaluator.


# The input/metadata extractors below are Phoenix input-mapping functions: their parameters
# are bound by name to the experiment's per-example values (input, output, expected, metadata).


def user_message(input: Mapping[str, Any]) -> str:  # pylint: disable=redefined-builtin
    """Return the last user message of the example's conversation as a plain query string."""
    messages = input.get("messages", [])
    user_messages = [message["content"] for message in messages if message.get("role") == "user"]
    return user_messages[-1] if user_messages else ""


def example_transcript(input: Mapping[str, Any]) -> str:  # pylint: disable=redefined-builtin
    """Render the example's messages as a plain-text transcript (without the answer)."""
    messages = input.get("messages", [])
    return render_conversation([dict(message) for message in messages], seed_message_count(messages))


def conversation(
    input: Mapping[str, Any] | None = None,  # pylint: disable=redefined-builtin
    output: Any = "",
    task_output: Any = "",
) -> str:
    """Render the full conversation as a plain-text transcript.

    Uses the live transcript (the example's user turns plus the agent's own replies, in order)
    stored in the task output when present; falls back to the example's scripted turns plus
    the final reply for plain-string outputs. The record's seeded turns are annotated as
    history, so the judge treats them as context rather than the agent's own replies.
    """
    record_messages = (input or {}).get("messages", [])
    messages = conversation_messages(task_output)
    if not messages:
        messages = [dict(message) for message in record_messages]
        if output:
            messages.append({"role": "assistant", "content": final_response(output)})
    return render_conversation(messages, seed_message_count(record_messages))


def source_documents(metadata: Mapping[str, Any] | None = None) -> str:
    """Join the example's source documents (retrieved/search content) for grounding evaluators."""
    return "\n\n".join(str(document) for document in get_field_list(metadata, "source_documents"))


def verification_results(task_output: Any = "") -> str:
    """Render the agent's verify_source calls paired with their results as plain text.

    Each verification call is paired with the result returned for it (both lists keep call
    order), so the judges see which claims the agent checked against which sources and what
    verdict the check reached. Empty when the agent verified nothing.
    """
    calls = [call for call in output_tool_calls(task_output) if call.get("name") == VERIFY_SOURCE_TOOL_NAME]
    if not calls:
        return ""
    results = [result for result in output_tool_results(task_output) if result.get("name") == VERIFY_SOURCE_TOOL_NAME]
    entries = []
    for index, call in enumerate(calls):
        arguments = call.get("arguments") or {}
        result_text = results[index]["result"] if index < len(results) else "(no result returned)"
        entries.append(
            f"- claim: {arguments.get('claim', '')}\n"
            f"  source: {arguments.get('url', '')}\n"
            f"  result: {result_text}"
        )
    return "\n".join(entries)


def faithfulness_context(metadata: Mapping[str, Any] | None = None, task_output: Any = "") -> str:
    """The record's source documents followed by the agent's source-verification results.

    The verification results carry the verdicts and evidence excerpts the agent gathered while
    checking its claims against the cited sources, giving the faithfulness judge the live source
    content on top of the record's documents. Identical to `source_documents` when the agent
    verified nothing.
    """
    documents = source_documents(metadata)
    verification = verification_results(task_output)
    if not verification:
        return documents
    section = f"<source_verification_results>\n{verification}\n</source_verification_results>"
    return f"{documents}\n\n{section}" if documents else section


def guidelines(metadata: Mapping[str, Any] | None = None) -> str:
    """Return the example's guidelines as a bullet list."""
    return bullets(get_field_list(metadata, "guidelines"))


def conversation_before_last_user(input: Mapping[str, Any] | None = None) -> str:  # pylint: disable=redefined-builtin
    """Render the example's messages before the last user turn as a plain-text transcript."""
    messages = (input or {}).get("messages", [])
    last_user_index = -1
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            last_user_index = index
    if last_user_index < 0:
        return ""
    return render_conversation([dict(message) for message in messages[:last_user_index]], seed_message_count(messages))


def expected_response(expected: Mapping[str, Any] | None = None) -> str:
    """Return the example's expected response as a string."""
    return str(get_field(expected, "expected_response") or "")


def expected_facts(expected: Mapping[str, Any] | None = None) -> str:
    """Return the example's expected facts as a bullet list."""
    return bullets(get_field_list(expected, "expected_facts"))


def expected_memory(expected: Mapping[str, Any] | None = None) -> str:
    """Return the example's expected memory as a bullet list."""
    return bullets(get_field_list(expected, "expected_memory"))


def expected_tool_calls(expected: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return the example's expected tool calls as ``{name, arguments}`` objects."""
    return [dict(call) for call in get_field_list(expected, "expected_tool_calls")]


def agent_tool_calls(task_output: Any = "") -> list[dict[str, Any]]:
    """Return the tool calls the agent made, as ``{name, arguments}`` objects from the task output."""
    return [dict(call) for call in output_tool_calls(task_output)]


def available_tools(task_output: Any = "") -> str:
    """Return the description of the tools the agent could call, from the task output."""
    if isinstance(task_output, Mapping):
        return str(task_output.get("available_tools") or "")
    return ""


def memory_document(task_output: Any = "") -> str:
    """Return the user's memory document, from the task output ("" when the store is off)."""
    if isinstance(task_output, Mapping):
        return str(task_output.get("memory_document") or "")
    return ""


def agent_tool_calls_text(task_output: Any = "") -> str:
    """Render the tool calls the agent made as a plain-text list of ``name(arguments)`` calls."""
    calls = output_tool_calls(task_output)
    return "\n".join(f"- {call['name']}({json.dumps(call.get('arguments') or {}, default=str)})" for call in calls)


def agent_tool_results_text(task_output: Any = "") -> str:
    """Render the results the agent's tool calls returned as a plain-text list."""
    return "\n".join(f"- {result['name']}: {result['result']}" for result in output_tool_results(task_output))
