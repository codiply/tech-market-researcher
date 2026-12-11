"""The applicability gates for the MLflow scorers."""

from collections.abc import Callable
from typing import Any

from mlflow.genai.judges import meets_guidelines
from mlflow.genai.utils.trace_utils import parse_inputs_to_str, parse_outputs_to_str

from evaluations.common.fields import get_field

ApplicabilityFunction = Callable[..., bool]  # (inputs=..., outputs=..., expectations=..., trace=...) -> bool

# A session applicability function checks a whole simulated conversation: MLflow hands
# session scorers the session's turn traces instead of a record's inputs, outputs and trace.
SessionApplicabilityFunction = Callable[..., bool]  # (session=...) -> bool


def always_applicable(**_kwargs: Any) -> bool:
    """Applicable to every record."""
    return True


def has_expectation(expectations: dict[str, Any] | None, field: str) -> bool:
    """Whether the record's expectations carry a non-empty value for the given field."""
    return bool(get_field(expectations, field))


def any_expectation(*fields: str) -> ApplicabilityFunction:
    """Return an applicability function that is true when any of the given expectation fields is present."""

    def applicable(expectations=None, **_kwargs: Any) -> bool:
        return any(has_expectation(expectations, field) for field in fields)

    return applicable


def all_expectations(*fields: str) -> ApplicabilityFunction:
    """Return an applicability function that is true when all of the given expectation fields are present."""

    def applicable(expectations=None, **_kwargs: Any) -> bool:
        return all(has_expectation(expectations, field) for field in fields)

    return applicable


def requires_retriever(trace=None, **_kwargs: Any) -> bool:
    """Applicable only when the trace contains at least one RETRIEVER span."""
    if trace is None:
        return False
    return any(s.attributes.get("mlflow.spanType") == "RETRIEVER" for s in trace.search_spans())


def judge_applicable(question: str, model: str) -> ApplicabilityFunction:
    """Return an applicability function that asks the judge model whether the record is applicable.

    The judge is asked a yes/no question about the record's request and response via the same
    built-in guidelines judge the other scorers use; a record the judge deems inapplicable is
    scored ``not_applicable``.
    """

    def applicable(inputs=None, outputs=None, **_kwargs: Any) -> bool:
        feedback = meets_guidelines(
            guidelines=[question],
            context={
                "request": parse_inputs_to_str(inputs),
                "response": parse_outputs_to_str(outputs),
            },
            name="applicability",
            model=model,
        )
        return str(feedback.value).strip().lower().startswith("yes")

    return applicable
