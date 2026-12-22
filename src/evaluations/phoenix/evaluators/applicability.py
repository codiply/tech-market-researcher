"""The per-example applicability gates for the Phoenix evaluators."""

from collections.abc import Callable
from typing import Any

from evaluations.common.conversation import (
    is_conversation_record,
    is_goal_record,
    output_tool_calls,
    output_tool_results,
)
from evaluations.common.fields import get_field

# Evaluator applicability (the Phoenix mirror of the MLflow scorer applicability): a built-in
# evaluator is not always meaningful for every example (e.g. exact_match with no expected
# response, or a retrieval evaluator for an example that carries no source documents). Each
# evaluator has an applicability criterion, evaluated per example against the fields the
# evaluators read; a non-applicable example logs no evaluation at all, so the experiment
# mean covers applicable examples only instead of being diluted by vacuous scores.
ApplicabilityFunction = Callable[..., bool]  # (input=..., output=..., expected=..., metadata=...) -> bool


def always_applicable(**_kwargs: Any) -> bool:
    """Return True unconditionally: the evaluator has no applicability gate."""
    return True


def has_output() -> ApplicabilityFunction:
    """Return an applicability function that is true when the task run produced an output.

    Failed task runs carry ``output=None``; judging a missing response would record a vacuous
    failure, so evaluators gated this way log no evaluation for failed runs.
    """

    def applicable(output=None, **_kwargs: Any) -> bool:
        return output is not None

    return applicable


def has_tool_calls() -> ApplicabilityFunction:
    """Return an applicability function that is true when the agent made at least one tool call.

    The tool evaluators judge the agent's tool use; an example the agent answered without calling
    any tool is not applicable for them.
    """

    def applicable(output=None, **_kwargs: Any) -> bool:
        return bool(output_tool_calls(output))

    return applicable


def has_tool_results() -> ApplicabilityFunction:
    """Return an applicability function that is true when the agent's tool calls returned a result.

    Tool-response-handling evaluators judge how the agent used the results it got back; an example
    with no tool results (e.g. the calls failed or were never made) is not applicable.
    """

    def applicable(output=None, **_kwargs: Any) -> bool:
        return bool(output_tool_results(output))

    return applicable


def is_scripted_record() -> ApplicabilityFunction:
    """Return an applicability function that is true for scripted examples only.

    I.e. examples whose input holds the conversation in ``messages``; goal-based examples (an
    input ``goal`` for a simulated user to pursue) are judged by the session-level evaluators
    instead, so the record-level evaluators never fire on them.
    """

    def applicable(input=None, **_kwargs: Any) -> bool:  # pylint: disable=redefined-builtin
        return not is_goal_record(input)

    return applicable


def is_goal_example() -> ApplicabilityFunction:
    """Return an applicability function that is true for goal-based examples only.

    I.e. examples whose input holds a ``goal`` for the simulated user to pursue rather than a
    scripted ``messages`` conversation; only the session-level evaluators judge them.
    """

    def applicable(input=None, **_kwargs: Any) -> bool:  # pylint: disable=redefined-builtin
        return is_goal_record(input)

    return applicable


def any_expected_field(*fields: str) -> ApplicabilityFunction:
    """Return an applicability function that is true when any of the given expected-output fields is present."""

    def applicable(expected=None, **_kwargs: Any) -> bool:
        return any(bool(get_field(expected, field)) for field in fields)

    return applicable


def any_metadata_field(*fields: str) -> ApplicabilityFunction:
    """Return an applicability function that is true when any of the given metadata fields is present."""

    def applicable(metadata=None, **_kwargs: Any) -> bool:
        return any(bool(get_field(metadata, field)) for field in fields)

    return applicable


def multi_user_turns() -> ApplicabilityFunction:
    """Return an applicability function that is true when the example has more than one user turn."""

    def applicable(input=None, **_kwargs: Any) -> bool:  # pylint: disable=redefined-builtin
        messages = (input or {}).get("messages", [])
        return sum(1 for message in messages if message.get("role") == "user") >= 2

    return applicable


def conversation_record() -> ApplicabilityFunction:
    """Return an applicability function that is true when the example is a conversation record.

    I.e. it exercises the ``has_multiple_user_turns`` or ``has_seeded_history`` record shape
    dimensions; single-turn records without seeded history are not conversation records.
    """

    def applicable(input=None, **_kwargs: Any) -> bool:  # pylint: disable=redefined-builtin
        return is_conversation_record((input or {}).get("messages", []))

    return applicable


def all_applicable(*applicables: ApplicabilityFunction) -> ApplicabilityFunction:
    """Return an applicability function that is true when every given applicability function is true."""

    def applicable(**kwargs: Any) -> bool:
        return all(fn(**kwargs) for fn in applicables)

    return applicable
