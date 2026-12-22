"""Binds the MLflow scorers to their applicability gates."""

import hashlib
import json
from typing import Any, Callable

from mlflow.genai.scorers import Scorer, scorer

from evaluations.mlflow.scorers.applicability import ApplicabilityGate
from tech_market_researcher.core.common import BasePydanticModel

# Logged per record for scorers a dataset record cannot satisfy; MLflow excludes any
# non-yes/no string from the aggregated run metrics, so the mean covers applicable
# records only.
NOT_APPLICABLE = "not_applicable"

# Per-invocation client-side timeout in seconds for all scorers, enforced by the MLflow client.
# 0 disables it (the gateway timeout is then the backstop).
SCORER_TIMEOUT_SECONDS = 0


class WrappedScorer(BasePydanticModel):
    """An MLflow scorer paired with the string representation of its applicability gate.

    ``applicability_gate_representation`` is ``None`` for scorers that gate inline in their body (and so
    carry no separate applicability gate) instead of being wrapped by ``wrap_scorer``.
    """

    scorer: Scorer
    applicability_gate_representation: str | None


def wrap_scorer(
    inner: Scorer,
    applicable: ApplicabilityGate,
    transform_outputs: Callable[[Any], Any] | None = None,
) -> WrappedScorer:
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
    applicability_function = applicable.applicability_function

    @scorer(
        name=inner.name,
        description=inner.description,
        aggregations=inner.aggregations,
        timeout=inner.timeout,
    )
    def conditional_scorer(inputs=None, outputs=None, expectations=None, trace=None):
        if outputs is None or not applicability_function(
            inputs=inputs, outputs=outputs, expectations=expectations, trace=trace
        ):
            return NOT_APPLICABLE
        return inner.run(
            inputs=inputs,
            outputs=transform_outputs(outputs) if transform_outputs is not None else outputs,
            expectations=expectations,
            trace=trace,
        )

    return WrappedScorer(scorer=conditional_scorer, applicability_gate_representation=applicable.gate_name)


def wrap_session_scorer(
    inner: Scorer,
    applicable: ApplicabilityGate,
) -> WrappedScorer:
    """Delegate to ``inner`` unless the session is not applicable.

    A non-applicable session gets a ``NOT_APPLICABLE`` assessment, which MLflow logs
    per session but excludes from the aggregated run metrics; the wrapper keeps the
    inner scorer's name, description, aggregations and timeout so metric keys are
    unchanged. A session whose evaluation task failed has no usable turn traces; it is
    not applicable for every quality scorer, so its failures show up in the
    `task_success` metric instead of diluting these scorers' means.
    """
    applicability_function = applicable.applicability_function

    @scorer(
        name=inner.name,
        description=inner.description,
        aggregations=inner.aggregations,
        timeout=inner.timeout,
    )
    def conditional_scorer(session=None):
        if session is None or not applicability_function(session=session):
            return NOT_APPLICABLE
        return inner.run(session=session)

    return WrappedScorer(scorer=conditional_scorer, applicability_gate_representation=applicable.gate_name)


def _record_sample(inputs: Any, sample_rate: float) -> bool:
    """Deterministic per-record sampling decision, stable across runs for the same inputs."""
    if sample_rate >= 1.0:
        return True
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).digest()
    return int.from_bytes(digest[:8], "big") < int(sample_rate * 2**64)


def sample_scorer(inner: Scorer, sample_rate: float) -> Scorer:
    """Run ``inner`` on a ``sample_rate`` fraction of records to control the eval cost.

    Records outside the sample get a ``NOT_APPLICABLE`` assessment, which MLflow logs per record
    but excludes from the aggregated run metrics, so the judge is not invoked for them. Which
    records are sampled is a stable hash of the record's inputs, so a rerun samples the same
    records. The wrapper keeps the inner scorer's name, description, aggregations and timeout so
    the metric keys are unchanged.
    """

    @scorer(
        name=inner.name,
        description=inner.description,
        aggregations=inner.aggregations,
        timeout=inner.timeout,
    )
    def sampled_scorer(inputs=None, outputs=None, expectations=None, trace=None):
        if not _record_sample(inputs, sample_rate):
            return NOT_APPLICABLE
        return inner.run(inputs=inputs, outputs=outputs, expectations=expectations, trace=trace)

    return sampled_scorer
