"""The judge model names, the judge context, and the custom judge scorer."""

import logging
from typing import Any, Callable

from mlflow.genai.judges import meets_guidelines
from mlflow.genai.scorers import Scorer, scorer
from mlflow.genai.utils.trace_utils import parse_outputs_to_str
from pydantic import BaseModel, Field, create_model

from evaluations.mlflow.configuration import BaseScorerConfig, MlflowEvaluationConfig
from evaluations.mlflow.scorers.binding import SCORER_TIMEOUT_SECONDS
from tech_market_researcher.core.common import BasePydanticModel

logger = logging.getLogger(__name__)


def default_judge_model(config: MlflowEvaluationConfig) -> str:
    """Return the config's default judge model, as the AI Gateway model name."""
    return f"gateway:/{config.judge_model_name}"


def judge_model(config: MlflowEvaluationConfig, scorer_config: BaseScorerConfig) -> str:
    """Return the judge model for a scorer, honoring any per-scorer override."""
    return f"gateway:/{scorer_config.model_name_override or config.judge_model_name}"


class JudgeContext(BasePydanticModel):
    """The record fields a context builder maps to the judge question's variables."""

    expectations: dict[str, Any] | None
    response: str


JudgeContextBuilder = Callable[[JudgeContext], dict[str, str]]


def custom_judge_scorer(
    name: str,
    description: str,
    question: str,
    context_builder: JudgeContextBuilder,
    model: str,
) -> Scorer:
    """Build a yes/no LLM-judge scorer over the record's fields, like the built-in guidelines judges.

    ``context_builder`` maps the record's expectations and response to the named variables the
    judge question refers to; the scorer returns the judge's yes/no answer.
    """

    @scorer(name=name, description=description, timeout=SCORER_TIMEOUT_SECONDS)
    def judge(_inputs=None, outputs=None, expectations=None, _trace=None):
        # The judge scores only the expectations and the response, so the inputs and the
        # trace are unused by design (the underscore prefix keeps pylint happy).
        context = context_builder(JudgeContext(expectations=expectations, response=parse_outputs_to_str(outputs)))
        feedback = meets_guidelines(guidelines=[question], context=context, name=name, model=model)
        # Return the judge's Feedback (not just its value) so the rationale is recorded and the
        # verdict is explainable; MLflow aggregates the CategoricalRating value identically.
        return feedback

    return judge


def constrain_judge_response_schema() -> None:
    """Constrain MLflow's judge response schema so that no verdict field can be blank.

    MLflow's gateway judge adapter sends a JSON ``response_format`` schema whose ``result``
    and ``rationale`` fields are unconstrained strings. Under vLLM guided decoding the EC2
    Qwen4 model satisfies that schema with ``"result": ""`` and hides the verdict in the
    ``rationale``, surfacing as an empty assessment value with no error; the same loophole can
    also yield an empty ``rationale``. ``min_length=1`` on both fields closes it while keeping
    structured output:
    the judge prompt states the verdict vocabulary itself, so the constrained decoding fills
    ``result`` with it. The schema builder is an MLflow internal; if a future MLflow version
    removes it, the workaround degrades to a warning so evaluation runs keep working.
    """
    try:
        # pylint: disable=import-outside-toplevel
        from mlflow.genai.judges.adapters import gateway_adapter
    except ImportError:
        logger.warning(
            "MLflow no longer exposes the gateway judge adapter; verdicts may come back empty "
            "under structured output."
        )
        return

    builder = getattr(gateway_adapter, "_get_default_judge_response_schema", None)
    if builder is None:
        logger.warning(
            "MLflow no longer exposes the judge response schema builder; verdicts may come "
            "back empty under structured output."
        )
        return
    if getattr(builder, "_min_length_applied", False):
        return

    def constrained_builder() -> type[BaseModel]:
        model = builder()
        fields: dict[str, Any] = {}
        for name, field in model.model_fields.items():
            if name in ("result", "rationale"):
                fields[name] = (str, Field(description=field.description, min_length=1))
            else:
                fields[name] = (str, Field(description=field.description))
        return create_model(model.__name__, **fields)

    setattr(constrained_builder, "_min_length_applied", True)
    setattr(gateway_adapter, "_get_default_judge_response_schema", constrained_builder)
    logger.info("Constrained the judge response schema: result and rationale cannot be empty.")
