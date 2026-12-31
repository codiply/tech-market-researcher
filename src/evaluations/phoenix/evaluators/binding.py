"""Binds the Phoenix evaluators to the example extractors and their applicability gates."""

import logging
import re
from collections.abc import Callable
from typing import Any

from phoenix.client.resources.experiments.evaluators import create_evaluator
from phoenix.client.resources.experiments.types import Evaluator as ClientEvaluator
from phoenix.client.resources.experiments.types import ExperimentEvaluation
from phoenix.evals.evaluators import ClassificationEvaluator, Evaluator, Score

from evaluations.common.conversation import final_response
from evaluations.phoenix.configuration import BaseEvaluatorConfig, PhoenixEvaluationConfig
from evaluations.phoenix.evaluators.applicability import ApplicabilityFunction, always_applicable
from evaluations.phoenix.evaluators.code_evaluators import score_to_evaluation
from evaluations.phoenix.evaluators.judge_llm import judge_llm

logger = logging.getLogger(__name__)


def custom_evaluator(
    config: PhoenixEvaluationConfig,
    name: str,
    prompt: str,
    choices: dict,
    evaluator_config: BaseEvaluatorConfig,
) -> ClassificationEvaluator:
    """Build a custom judge evaluator with the given prompt, fed through the AI Gateway."""
    return ClassificationEvaluator(
        name=name,
        llm=judge_llm(config, evaluator_config),
        prompt_template=prompt,
        choices=choices,
        direction="maximize",
    )


EvaluatorBuilder = Callable[[PhoenixEvaluationConfig], list[ClientEvaluator]]

_PLACEHOLDER_EXPLANATIONS = frozenset({"", "n/a", "na", "none", "null", "nan", "-"})


def _is_unsubstantiated_explanation(explanation: str | None) -> bool:
    """Return whether a score's explanation is empty or a placeholder rather than a judgment.

    The judge model sometimes emits a label whose explanation is empty, ``n/a``, or dots instead
    of reasoning; the label cannot be trusted on its own. Comparison ignores case, whitespace
    and dots (so ``n.a.``, ``...`` and ``N/A`` all count). ``None`` means the evaluator emits no
    explanation at all (the code evaluators), which is not a judgment to substantiate. Meta-
    commentary and truncated answers are not detected here — they need judgment to spot.
    """
    if explanation is None:
        return False
    return re.sub(r"[\s.]", "", explanation).lower() in _PLACEHOLDER_EXPLANATIONS


def _has_unsubstantiated_explanation(scores: list[Score]) -> bool:
    """Return whether any score carries an unsubstantiated explanation."""
    return any(_is_unsubstantiated_explanation(score.explanation) for score in scores)


def bind_evaluator(
    evaluator: Evaluator,
    mapping: dict,
    applicable: ApplicabilityFunction = always_applicable,
) -> ClientEvaluator:
    """Bind an evaluator's prompt fields to example extractors and apply its applicability gate.

    A non-applicable example produces no evaluation, so the experiment mean covers applicable
    examples only. The gate additionally requires the task to have produced an output: Phoenix
    runs the evaluators on a failed task run (whose output is None) as well, and judging a
    missing response would record a vacuous failure toward the experiment mean. The returned
    client evaluator delegates to the inner evaluator's dict-style ``async_evaluate``, which
    keeps its bound input mapping and tracing.
    """
    evaluator.bind(mapping)
    kind = "LLM" if evaluator.kind == "llm" else "CODE"

    def should_evaluate(  # pylint: disable-next=redefined-builtin
        input=None,
        output=None,
        expected=None,
        metadata=None,
        **_kwargs: Any,
    ) -> bool:
        """Return whether the example gets an evaluation: the task must have produced an output, and
        it must pass the evaluator's applicability gate. Failed task runs (output is None) are
        never judged, so a missing response does not record a vacuous failure.
        """
        return output is not None and applicable(input=input, output=output, expected=expected, metadata=metadata)

    async def eval_example(
        output=None,
        expected=None,
        metadata=None,
        # pylint: disable-next=redefined-builtin
        input=None,
        **_kwargs,
    ) -> list[ExperimentEvaluation]:
        if not should_evaluate(input=input, output=output, expected=expected, metadata=metadata):
            return []
        # `output` carries the agent's final reply (the task output is a conversation dict);
        # `task_output` keeps the raw task output so extractors can read the live transcript.
        eval_input: dict[str, Any] = {
            "output": final_response(output),
            "task_output": output,
            "expected": expected,
            "metadata": metadata,
            "input": input,
            **_kwargs,
        }
        try:
            scores = await evaluator.async_evaluate(eval_input)
        except Exception:
            # The client records the exception as the evaluation's error; log it here too so the
            # failure is diagnosable from the evaluation log, not only the experiment record.
            logger.error("Evaluator %s failed on an example; the experiment records the error.", evaluator.name)
            raise
        if _has_unsubstantiated_explanation(scores):
            # A label whose explanation is empty or a placeholder is not a usable judgment: the
            # judge model produced no substance, not the evidence being bad. Retry once; a second
            # unsubstantiated result fails the evaluation, so the experiment records an error
            # instead of silently recording an unusable verdict.
            logger.warning("Evaluator %s returned an unsubstantiated explanation; retrying once.", evaluator.name)
            try:
                scores = await evaluator.async_evaluate(eval_input)
            except Exception:
                logger.error("Evaluator %s failed on an example; the experiment records the error.", evaluator.name)
                raise
            if _has_unsubstantiated_explanation(scores):
                raise RuntimeError(f"Evaluator {evaluator.name} returned an unsubstantiated explanation twice.")
        return [score_to_evaluation(score) for score in scores]

    wrapped = create_evaluator(kind=kind, name=evaluator.name)(eval_example)
    # Carry the applicability gate on the client evaluator so the post-run result check can
    # re-derive which evaluations each example was supposed to get.
    setattr(wrapped, "applicable", should_evaluate)
    return wrapped
