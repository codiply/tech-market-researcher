"""Binds the MLflow scorers to their applicability gates."""

from typing import Any, Callable

from mlflow.genai.scorers import Scorer, scorer

from evaluations.mlflow.scorers.applicability import (
    ApplicabilityFunction,
    SessionApplicabilityFunction,
)

# Logged per record for scorers a dataset record cannot satisfy; MLflow excludes any
# non-yes/no string from the aggregated run metrics, so the mean covers applicable
# records only.
NOT_APPLICABLE = "not_applicable"

# Per-invocation client-side timeout in seconds for all scorers, enforced by the MLflow client.
# 0 disables it (the gateway timeout is then the backstop).
SCORER_TIMEOUT_SECONDS = 0


def wrap_scorer(
    inner: Scorer,
    applicable: ApplicabilityFunction,
    transform_outputs: Callable[[Any], Any] | None = None,
) -> Scorer:
    """Delegate to ``inner`` unless the record is not applicable.

    A non-applicable record gets a ``NOT_APPLICABLE`` assessment, which MLflow logs
    per record but excludes from the aggregated run metrics; the wrapper keeps the
    inner scorer's name, description, aggregations and timeout so metric keys are
    unchanged. A record whose evaluation task (the agent run) failed has no outputs;
    it is not applicable for every quality scorer, so its failures show up in the
    `task_success` metric instead of diluting these scorers' means.

    ``transform_outputs``, when given, rewrites the predict output before delegating
    (e.g. unwrapping the conversation envelope to the final reply for scorers that
    compare a single response rather than a transcript).
    """

    @scorer(
        name=inner.name,
        description=inner.description,
        aggregations=inner.aggregations,
        timeout=inner.timeout,
    )
    def conditional_scorer(inputs=None, outputs=None, expectations=None, trace=None):
        if outputs is None or not applicable(inputs=inputs, outputs=outputs, expectations=expectations, trace=trace):
            return NOT_APPLICABLE
        return inner.run(
            inputs=inputs,
            outputs=transform_outputs(outputs) if transform_outputs is not None else outputs,
            expectations=expectations,
            trace=trace,
        )

    return conditional_scorer


def wrap_session_scorer(
    inner: Scorer,
    applicable: SessionApplicabilityFunction,
) -> Scorer:
    """Delegate to ``inner`` unless the session is not applicable.

    A non-applicable session gets a ``NOT_APPLICABLE`` assessment, which MLflow logs
    per session but excludes from the aggregated run metrics; the wrapper keeps the
    inner scorer's name, description, aggregations and timeout so metric keys are
    unchanged. A session whose evaluation task failed has no usable turn traces; it is
    not applicable for every quality scorer, so its failures show up in the
    `task_success` metric instead of diluting these scorers' means.
    """

    @scorer(
        name=inner.name,
        description=inner.description,
        aggregations=inner.aggregations,
        timeout=inner.timeout,
    )
    def conditional_scorer(session=None):
        if session is None or not applicable(session=session):
            return NOT_APPLICABLE
        return inner.run(session=session)

    return conditional_scorer
