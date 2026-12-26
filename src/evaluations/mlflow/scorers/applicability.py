"""The applicability gates for the MLflow scorers."""

from collections.abc import Callable
from typing import Any

from mlflow.genai.judges import meets_guidelines
from mlflow.genai.utils.trace_utils import parse_inputs_to_str, parse_outputs_to_str

from evaluations.common.fields import get_field
from tech_market_researcher.core.common import BasePydanticModel

# An applicability function decides whether a scorer applies. Record gates are called with the
# record's inputs, outputs, expectations and trace; session gates with the session's turn traces.
ApplicabilityFunction = Callable[..., bool]


class ApplicabilityGate(BasePydanticModel):
    """An applicability function paired with a string representation of the gate it applies.

    ``gate_name`` is a short, stable descriptor of the applicability condition (e.g. ``"always"``,
    ``"any:expected_response"``). Ensemble scorers compare their members' gates to verify the
    members apply to the same records, without having to call the applicability function.
    """

    gate_name: str
    applicability_function: ApplicabilityFunction


def _always_applicable(**_kwargs: Any) -> bool:
    """Applicable to every record."""
    return True


always_applicable = ApplicabilityGate(gate_name="always", applicability_function=_always_applicable)


def has_expectation(expectations: dict[str, Any] | None, field: str) -> bool:
    """Whether the record's expectations carry a non-empty value for the given field."""
    return bool(get_field(expectations, field))


def any_expectation(*fields: str) -> ApplicabilityGate:
    """Return an applicability gate that is true when any of the given expectation fields is present."""

    def applicable(expectations=None, **_kwargs: Any) -> bool:
        return any(has_expectation(expectations, field) for field in fields)

    return ApplicabilityGate(gate_name="any:" + ",".join(sorted(fields)), applicability_function=applicable)


def all_expectations(*fields: str) -> ApplicabilityGate:
    """Return an applicability gate that is true when all of the given expectation fields are present."""

    def applicable(expectations=None, **_kwargs: Any) -> bool:
        return all(has_expectation(expectations, field) for field in fields)

    return ApplicabilityGate(gate_name="all:" + ",".join(sorted(fields)), applicability_function=applicable)


def _requires_retriever(trace=None, **_kwargs: Any) -> bool:
    """Applicable only when the trace contains at least one RETRIEVER span."""
    if trace is None:
        return False
    return any(s.attributes.get("mlflow.spanType") == "RETRIEVER" for s in trace.search_spans())


requires_retriever = ApplicabilityGate(gate_name="retriever", applicability_function=_requires_retriever)


def requires_retriever_and_any_expectation(*fields: str) -> ApplicabilityGate:
    """Return a gate that is true only when the trace has a RETRIEVER span and any expectation field is present.

    Retrieval scorers that judge the retrieved context against the record's expectations need
    both; without an expectation field they would judge against an empty reference and fail.
    """

    def applicable(trace=None, expectations=None, **_kwargs: Any) -> bool:
        return _requires_retriever(trace=trace) and any(has_expectation(expectations, field) for field in fields)

    return ApplicabilityGate(
        gate_name="retriever+any:" + ",".join(sorted(fields)),
        applicability_function=applicable,
    )


def judge_applicable(question: str, model: str, include_response: bool = True) -> ApplicabilityGate:
    """Return an applicability gate that asks the judge model whether the record is applicable.

    The judge is asked a yes/no question about the record's request and, unless
    ``include_response`` is false, its response, via the same built-in guidelines judge the
    other scorers use; a record the judge deems inapplicable is scored ``not_applicable``.
    Gates that judge the request alone (e.g. whether the request asks for a summarization)
    should set ``include_response`` false: a long or summary-shaped response can otherwise
    bias the verdict towards "applicable".
    """

    def applicable(inputs=None, outputs=None, **_kwargs: Any) -> bool:
        context: dict[str, Any] = {"request": parse_inputs_to_str(inputs)}
        if include_response:
            context["response"] = parse_outputs_to_str(outputs)
        feedback = meets_guidelines(
            guidelines=[question],
            context=context,
            name="applicability",
            model=model,
        )
        return str(feedback.value).strip().lower().startswith("yes")

    return ApplicabilityGate(gate_name="judge:" + question, applicability_function=applicable)
