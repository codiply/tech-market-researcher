"""The judge model names, the judge context, and the custom judge scorer."""

from typing import Any, Callable

from mlflow.genai.judges import meets_guidelines
from mlflow.genai.scorers import Scorer, scorer
from mlflow.genai.utils.trace_utils import parse_outputs_to_str

from evaluations.mlflow.configuration import BaseScorerConfig, MlflowEvaluationConfig
from evaluations.mlflow.scorers.binding import SCORER_TIMEOUT_SECONDS
from tech_market_researcher.core.common import BasePydanticModel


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
        return str(feedback.value)

    return judge
