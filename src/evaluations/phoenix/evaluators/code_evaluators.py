"""The code (non-judge) evaluators and the Score-to-evaluation conversion."""

from collections.abc import Mapping
from typing import Any

from phoenix.client.resources.experiments.types import ExperimentEvaluation
from phoenix.evals.evaluators import Evaluator, Score
from pydantic import BaseModel, Field


class ExactMatchEvaluator(Evaluator):
    """The exact_match code evaluator, scoped to its two input fields.

    Phoenix's built-in `exact_match` is a function evaluator: the experiment client remaps its
    inputs but passes through the extra experiment keys (input, metadata, example, ...), and
    the raw `exact_match(output, expected)` function raises on them. The same 1.0/0.0 semantics
    are therefore implemented here with a schema that only exposes `output` and `expected`,
    comparing the two strings after whitespace normalization.
    """

    class InputSchema(BaseModel):
        """The evaluator's input fields: the agent's answer and the example's expected response."""

        output: str = Field(description="The agent's answer.")
        expected: str = Field(description="The example's expected response.")

    def __init__(self) -> None:
        super().__init__(name="exact_match", kind="code", input_schema=self.InputSchema, direction="maximize")

    def _evaluate(self, eval_input: Mapping[str, Any]) -> list[Score]:
        # Both strings are whitespace-normalized before comparing, so line breaks and runs of
        # spaces in either side do not break the match.
        output = " ".join(str(eval_input["output"]).split())
        expected = " ".join(str(eval_input["expected"]).split())
        return [Score(name=self.name, score=1.0 if output == expected else 0.0)]


class ToolCallsEvaluator(Evaluator):
    """The tool_calls code evaluator, scoped to its two input fields.

    Every expected tool call must be matched by a call the agent made of the same name whose
    arguments include all of the expected argument key/value pairs; calls the example does not
    expect are not a failure.
    """

    class InputSchema(BaseModel):
        """The evaluator's input fields: the calls the agent made and the example's expected calls."""

        tool_calls: list[dict[str, Any]] = Field(
            default_factory=list, description="The tool calls the agent made, as {name, arguments} objects."
        )
        expected: list[dict[str, Any]] = Field(default_factory=list, description="The example's expected tool calls.")

    def __init__(self) -> None:
        super().__init__(name="tool_calls", kind="code", input_schema=self.InputSchema, direction="maximize")

    def _evaluate(self, eval_input: Mapping[str, Any]) -> list[Score]:
        tool_calls = [dict(call) for call in eval_input.get("tool_calls") or []]
        matched = all(
            _expected_call_matches(expected_call, tool_calls) for expected_call in eval_input.get("expected") or []
        )
        return [Score(name=self.name, score=1.0 if matched else 0.0, label="matched" if matched else "no_match")]


def _expected_call_matches(expected_call: Mapping[str, Any], tool_calls: list[dict[str, Any]]) -> bool:
    """Return whether the expected call is matched by one of the agent's calls.

    A match requires the same name and every expected argument key/value pair present in the
    call's arguments; extra arguments on the agent's side are allowed.
    """
    expected_name = expected_call.get("name")
    expected_arguments = expected_call.get("arguments") or {}
    for call in tool_calls:
        if call.get("name") != expected_name:
            continue
        call_arguments = call.get("arguments") or {}
        if all(call_arguments.get(key) == value for key, value in expected_arguments.items()):
            return True
    return False


def score_to_evaluation(score: Score) -> ExperimentEvaluation:
    """Convert a phoenix Score to the experiment evaluation dict the client submits."""
    evaluation: ExperimentEvaluation = {"name": None, "metadata": {}}
    if score.score is not None:
        evaluation["score"] = float(score.score)
    if score.label is not None:
        evaluation["label"] = score.label
    if score.explanation is not None:
        evaluation["explanation"] = score.explanation
    if score.metadata:
        evaluation["metadata"] = score.metadata
    return evaluation
