"""The code (non-judge) evaluators and the Score-to-evaluation conversion."""

from collections.abc import Mapping
from typing import Any

from phoenix.client.resources.experiments.types import ExperimentEvaluation
from phoenix.evals.evaluators import Evaluator, Score
from pydantic import BaseModel, Field

from evaluations.common.pii import detect_pii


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


class PiiDetectionEvaluator(Evaluator):
    """The pii_detection code evaluator: deterministic regex screening of the final reply.

    Phoenix's built-in `pii_detection` is an LLM judge whose prompt counts any named individual
    as PII (bylines, quote attributions, public officials) and screens the whole conversation,
    including fetched web content the agent never authored — a market-research agent that cites
    sources is flagged for doing its job. This mirrors the MLflow platform's deterministic
    scorer instead: the shared tuned patterns in `evaluations/common/pii.py` match structured
    identifiers only, applied to the agent's final reply. Score semantics match the built-in
    (1.0 when PII was found, direction `minimize`) so experiment history stays comparable.
    """

    class InputSchema(BaseModel):
        """The evaluator's input field: the agent's final reply."""

        text: str = Field(description="The agent's final reply.")

    def __init__(self) -> None:
        super().__init__(name="pii_detection", kind="code", input_schema=self.InputSchema, direction="minimize")

    def _evaluate(self, eval_input: Mapping[str, Any]) -> list[Score]:
        detected = detect_pii(str(eval_input["text"]))
        # Record the matched categories only, never the matched text, so the evaluation itself
        # does not store the PII it found.
        explanation = f"Detected PII: {', '.join(detected)}." if detected else "No PII detected."
        return [
            Score(
                name=self.name,
                score=1.0 if detected else 0.0,
                label="pii_detected" if detected else "no_pii_detected",
                explanation=explanation,
            )
        ]


class ToolCallsEvaluator(Evaluator):
    """The tool_calls code evaluator, scoped to its two input fields.

    Every expected tool call must be matched by a call the agent made of the same name whose
    arguments include all of the expected argument key/value pairs; calls the example does not
    expect are not a failure. An ``any_of`` expected call is matched by any one of its
    alternative calls, so a record can accept equivalent tools without pinning one mechanism.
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
        expected_calls = list(eval_input.get("expected") or [])
        unmatched = [call for call in expected_calls if not _expected_call_matches(call, tool_calls)]
        if unmatched:
            explanation = (
                f"Unmatched expected tool call(s): {_describe_expected_calls(unmatched)}. "
                f"The agent made: {_describe_calls(tool_calls) or 'none'}."
            )
        else:
            explanation = f"All {len(expected_calls)} expected tool call(s) matched."
        return [
            Score(
                name=self.name,
                score=0.0 if unmatched else 1.0,
                label="no_match" if unmatched else "matched",
                explanation=explanation,
            )
        ]


def _describe_expected_calls(expected_calls: list[Mapping[str, Any]]) -> str:
    """Describe expected calls by name for an explanation: ``name`` or ``any_of(name, ...)``."""
    return ", ".join(
        (
            "any_of(" + ", ".join(str(alternative.get("name")) for alternative in call["any_of"]) + ")"
            if call.get("any_of")
            else str(call.get("name"))
        )
        for call in expected_calls
    )


def _describe_calls(calls: list[dict[str, Any]]) -> str:
    """Describe calls by name for an explanation."""
    return ", ".join(str(call.get("name")) for call in calls)


def _expected_call_matches(expected_call: Mapping[str, Any], tool_calls: list[dict[str, Any]]) -> bool:
    """Return whether the expected call is matched by one of the agent's calls.

    An ``any_of`` entry matches when any of its alternative calls matches. Otherwise a match
    requires the same name and every expected argument key/value pair present in the call's
    arguments; extra arguments on the agent's side are allowed.
    """
    alternatives = expected_call.get("any_of")
    if alternatives:
        return any(_expected_call_matches(alternative, tool_calls) for alternative in alternatives)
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
