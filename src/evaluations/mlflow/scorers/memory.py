"""The memory scorer, which judges the user's memory document after the evaluated conversation."""

from mlflow.genai.judges import meets_guidelines
from mlflow.genai.scorers import scorer

from evaluations.common.fields import get_field_list
from evaluations.common.prompts import bullets
from evaluations.mlflow.configuration import MlflowEvaluationConfig
from evaluations.mlflow.scorers.applicability import has_expectation
from evaluations.mlflow.scorers.binding import NOT_APPLICABLE, SCORER_TIMEOUT_SECONDS, WrappedScorer
from evaluations.mlflow.scorers.judge_llm import judge_model


def build_expected_memory_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `expected_memory` scorer(s), if enabled.

    Judges the user's memory document — the one the record's after-conversation background
    processes (e.g. memory consolidation) have just updated — against the record's expected
    memory. The harness attaches the document to the prediction output, so records without
    memory expectations are gated out in the scorer body before any judge call.
    """
    scorer_config = config.scorers.expected_memory
    if not scorer_config.enabled:
        return []
    question = (
        "Does the user's memory document satisfy every provided memory expectation?\n"
        "<memory_document>\n{{memory}}\n</memory_document>\n"
        "<memory_expectations>\n{{expected_memory}}\n</memory_expectations>\n"
        "Answer no if any memory expectation is missing from the memory document or contradicted by it."
    )

    @scorer(
        name="expected_memory",
        description="Scores whether the user's memory document satisfies the record's memory expectations.",
        timeout=SCORER_TIMEOUT_SECONDS,
    )
    def expected_memory(_inputs=None, outputs=None, expectations=None, _trace=None):
        if outputs is None:
            return NOT_APPLICABLE
        if not has_expectation(expectations, "expected_memory"):
            return NOT_APPLICABLE
        memory = (outputs.get("memory_document") or "") if isinstance(outputs, dict) else ""
        feedback = meets_guidelines(
            guidelines=[question],
            context={
                "memory": memory,
                "expected_memory": bullets(get_field_list(expectations, "expected_memory")),
            },
            name="expected_memory",
            model=judge_model(config, scorer_config),
        )
        # Return the Feedback so the rationale is recorded (see judge_llm.custom_judge_scorer).
        return feedback

    # Gates inline in the scorer body (the document rides on the prediction output), so it
    # carries no separate applicability gate.
    return [WrappedScorer(scorer=expected_memory, applicability_gate_representation=None)]
