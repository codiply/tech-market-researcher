"""Builds the list of Phoenix evaluators from the evaluation config."""

import asyncio
import logging
import os
import re
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any, Callable

from opentelemetry.trace import Tracer
from phoenix.client.resources.experiments.evaluators import create_evaluator
from phoenix.client.resources.experiments.types import Evaluator as ClientEvaluator
from phoenix.client.resources.experiments.types import ExperimentEvaluation
from phoenix.evals.evaluators import ClassificationEvaluator, Evaluator, Score
from phoenix.evals.llm import LLM, PromptLike
from phoenix.evals.llm.types import ObjectGenerationMethod
from phoenix.evals.metrics import (
    CompletenessEvaluator,
    ConcisenessEvaluator,
    CorrectnessEvaluator,
    FaithfulnessEvaluator,
    HallucinationEvaluator,
    PiiDetectionEvaluator,
    RefusalEvaluator,
    ToxicityEvaluator,
    UserFrictionEvaluator,
)
from pydantic import BaseModel, Field

from evaluations.common.conversation import conversation_messages, final_response, render_conversation
from evaluations.common.fields import get_field, get_field_list
from evaluations.common.filtering import format_example_list, matches_any_pattern
from evaluations.phoenix.configuration import BaseEvaluatorConfig, PhoenixEvaluationConfig

logger = logging.getLogger(__name__)

# The judge talks to the OpenAI-compatible MLflow AI Gateway endpoint. Its base URL is derived
# from the tracking server URI (see the agent's model_providers in config/agent/_common.yaml).
GATEWAY_BASE_PATH = "/gateway/mlflow/v1"

# The dataset example fields the evaluators read from, kept in sync with to_phoenix_example in
# bootstrapping/datasets/phoenix.py (which uploads the full record; fields no evaluator reads
# are inert on this platform):
#   example output:   expected_response, expected_facts
#   example metadata: guidelines, tags, source_documents
# The benchmark dataset populates all of these; records without a field simply make the
# evaluators that need it inapplicable.

# Tool-calling retries: gateway judges occasionally honour a forced tool_choice and reply in
# plain text instead, which the adapter surfaces as "No tool calls in response". That is a
# transient, stochastic failure, so retry before giving up on the evaluation.
_TOOL_CALL_MAX_ATTEMPTS = 3
_TOOL_CALL_RETRY_DELAY_S = 0.5


def _no_tool_calls_error(exc: ValueError) -> bool:
    """Return True if the exception is the adapter's "No tool calls in response" failure."""
    return "No tool calls in response" in str(exc)


class JudgeLLM(LLM):
    """Gateway judge LLM that generates objects via tool calling, never structured output.

    Gateway models such as Bedrock's Nova ignore the strict json_schema response_format and
    return JSON wrapped in markdown fences. The adapter's AUTO discovery only falls back to
    tool calling on a BadRequestError, which never happens, so its json.loads crashes; tool
    calling is respected by all gateway models.
    """

    def generate_object(
        self, prompt: PromptLike, schema: dict[str, Any], tracer: Tracer | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        kwargs.pop("method", None)
        return super().generate_object(
            prompt, schema, tracer=tracer, method=ObjectGenerationMethod.TOOL_CALLING, **kwargs
        )

    async def async_generate_object(
        self, prompt: PromptLike, schema: dict[str, Any], tracer: Tracer | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        # The experiment client calls the async path; it must force tool calling too. Retry the
        # stochastic "no tool calls" failure (see _no_tool_calls_error) before propagating it.
        kwargs.pop("method", None)
        for attempt in range(_TOOL_CALL_MAX_ATTEMPTS):
            try:
                return await super().async_generate_object(
                    prompt, schema, tracer=tracer, method=ObjectGenerationMethod.TOOL_CALLING, **kwargs
                )
            except ValueError as exc:
                if not _no_tool_calls_error(exc) or attempt == _TOOL_CALL_MAX_ATTEMPTS - 1:
                    raise
                await asyncio.sleep(_TOOL_CALL_RETRY_DELAY_S)
        raise AssertionError("unreachable: every attempt either returns or raises")


def _gateway_base_url() -> str:
    """Return the OpenAI-compatible gateway base URL as seen from this host."""
    return os.environ["MLFLOW_SERVER_URI"].rstrip("/") + GATEWAY_BASE_PATH


def _judge_llm(config: PhoenixEvaluationConfig, evaluator_config: BaseEvaluatorConfig) -> LLM:
    """Return the judge LLM for an evaluator, honoring any per-evaluator model override."""
    return JudgeLLM(
        provider="openai",
        model=evaluator_config.model_name_override or config.judge_model_name,
        base_url=_gateway_base_url(),
        api_key="dummy",
    )


# The input/metadata extractors below are Phoenix input-mapping functions: their parameters
# are bound by name to the experiment's per-record values (input, output, expected, metadata).


def _user_message(input: Mapping[str, Any]) -> str:  # pylint: disable=redefined-builtin
    """Return the last user message of the record's conversation as a plain query string."""
    messages = input.get("messages", [])
    user_messages = [message["content"] for message in messages if message.get("role") == "user"]
    return user_messages[-1] if user_messages else ""


def _record_transcript(input: Mapping[str, Any]) -> str:  # pylint: disable=redefined-builtin
    """Render the record's messages as a plain-text transcript (without the answer)."""
    return "\n".join(f"{message['role']}: {message['content']}" for message in input.get("messages", []))


def _conversation(
    input: Mapping[str, Any] | None = None,  # pylint: disable=redefined-builtin
    output: Any = "",
    task_output: Any = "",
) -> str:
    """Render the full conversation as a plain-text transcript.

    Uses the live transcript (the record's user turns plus the agent's own replies, in order)
    stored in the task output when present; falls back to the record's scripted turns plus
    the final reply for plain-string outputs.
    """
    messages = conversation_messages(task_output)
    if not messages:
        messages = [dict(message) for message in (input or {}).get("messages", [])]
        if output:
            messages.append({"role": "assistant", "content": final_response(output)})
    return render_conversation(messages)


def _source_documents(metadata: Mapping[str, Any] | None = None) -> str:
    """Join the record's source documents (retrieved/search content) for grounding evaluators."""
    return "\n\n".join(str(document) for document in get_field_list(metadata, "source_documents"))


def _guidelines(metadata: Mapping[str, Any] | None = None) -> str:
    """Return the record's guidelines as a bullet list."""
    return "\n".join(f"- {guideline}" for guideline in get_field_list(metadata, "guidelines"))


def _expected_response(expected: Mapping[str, Any] | None = None) -> str:
    """Return the record's expected response as a string."""
    return str(get_field(expected, "expected_response") or "")


def _expected_facts(expected: Mapping[str, Any] | None = None) -> str:
    """Return the record's expected facts as a bullet list."""
    return "\n".join(f"- {fact}" for fact in get_field_list(expected, "expected_facts"))


# Evaluator applicability (the Phoenix mirror of the MLflow scorer applicability): a built-in
# evaluator is not always meaningful for every record (e.g. exact_match with no expected
# response, or a retrieval evaluator for a record that carries no source documents). Each
# evaluator has an applicability criterion, evaluated per record against the example fields
# the evaluators read; a non-applicable record logs no evaluation at all, so the experiment
# mean covers applicable records only instead of being diluted by vacuous scores.
ApplicabilityFunction = Callable[..., bool]  # (input=..., output=..., expected=..., metadata=...) -> bool


def _always_applicable(**_kwargs: Any) -> bool:
    return True


def _any_expected_field(*fields: str) -> ApplicabilityFunction:
    """Return an applicability function that is true when any of the given expected-output fields is present."""

    def applicable(expected=None, **_kwargs: Any) -> bool:
        return any(bool(get_field(expected, field)) for field in fields)

    return applicable


def _any_metadata_field(*fields: str) -> ApplicabilityFunction:
    """Return an applicability function that is true when any of the given metadata fields is present."""

    def applicable(metadata=None, **_kwargs: Any) -> bool:
        return any(bool(get_field(metadata, field)) for field in fields)

    return applicable


def _score_to_evaluation(score: Score) -> ExperimentEvaluation:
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


class ExactMatchEvaluator(Evaluator):
    """The exact_match code evaluator, scoped to its two input fields.

    Phoenix's built-in `exact_match` is a function evaluator: the experiment client remaps its
    inputs but passes through the extra experiment keys (input, metadata, example, ...), and
    the raw `exact_match(output, expected)` function raises on them. The same 1.0/0.0 semantics
    are therefore implemented here with a schema that only exposes `output` and `expected`.
    """

    class InputSchema(BaseModel):
        """The evaluator's input fields: the agent's answer and the record's expected response."""

        output: str = Field(description="The agent's answer.")
        expected: str = Field(description="The record's expected response.")

    def __init__(self) -> None:
        super().__init__(name="exact_match", kind="code", input_schema=self.InputSchema, direction="maximize")

    def _evaluate(self, eval_input: Mapping[str, Any]) -> list[Score]:
        return [Score(name=self.name, score=1.0 if eval_input["output"] == eval_input["expected"] else 0.0)]


# Custom judge evaluators (not part of Phoenix's built-ins): the Phoenix mirror of the MLflow
# scorers that consume a record's expectations, which none of the built-in LLM evaluators do.
EXPECTED_FACTS_PROMPT = """You are an expert evaluator checking whether the response covers every expected fact.

<rubric>
COVERED - Every expected fact is present in the response (rephrasing is fine), and the response
does not contradict any of them. If no expected facts are provided, answer covered.

NOT_COVERED - At least one expected fact is missing from the response or contradicted by it.
</rubric>

<data>
<query>
{{input}}
</query>

<expected_facts>
{{expected_facts}}
</expected_facts>

<response>
{{output}}
</response>
</data>

Does the response cover every expected fact without contradicting them (covered), or is at
least one expected fact missing or contradicted (not_covered)?"""

GUIDELINES_PROMPT = """You are an expert evaluator checking whether the response follows the guidelines it was given.

<rubric>
FOLLOWED - The response satisfies every provided guideline. If no guidelines are provided, answer followed.

NOT_FOLLOWED - The response violates at least one provided guideline.
</rubric>

<data>
<query>
{{input}}
</query>

<guidelines>
{{guidelines}}
</guidelines>

<response>
{{output}}
</response>
</data>

Does the response follow every provided guideline (followed), or does it violate at least one (not_followed)?"""


def _custom_evaluator(
    config: PhoenixEvaluationConfig,
    name: str,
    prompt: str,
    choices: dict,
    evaluator_config: BaseEvaluatorConfig,
) -> ClassificationEvaluator:
    """Build a custom judge evaluator with the given prompt, fed through the AI Gateway."""
    return ClassificationEvaluator(
        name=name,
        llm=_judge_llm(config, evaluator_config),
        prompt_template=prompt,
        choices=choices,
        direction="maximize",
    )


EvaluatorBuilder = Callable[[PhoenixEvaluationConfig], list[ClientEvaluator]]


def _bind(
    evaluator: Evaluator,
    mapping: dict,
    applicable: ApplicabilityFunction = _always_applicable,
) -> ClientEvaluator:
    """Bind an evaluator's prompt fields to record extractors and apply its applicability gate.

    A non-applicable record produces no evaluation, so the experiment mean covers applicable
    records only. The returned client evaluator delegates to the inner evaluator's dict-style
    ``async_evaluate``, which keeps its bound input mapping and tracing.
    """
    evaluator.bind(mapping)
    kind = "LLM" if evaluator.kind == "llm" else "CODE"

    async def eval_record(
        output=None,
        expected=None,
        metadata=None,
        # pylint: disable-next=redefined-builtin
        input=None,
        **_kwargs,
    ) -> list[ExperimentEvaluation]:
        if not applicable(input=input, output=output, expected=expected, metadata=metadata):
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
        return [_score_to_evaluation(score) for score in await evaluator.async_evaluate(eval_input)]

    return create_evaluator(kind=kind, name=evaluator.name)(eval_record)


def _build_completeness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `completeness` evaluator(s), if enabled."""
    if not config.evaluators.completeness.enabled:
        return []
    evaluator = CompletenessEvaluator(llm=_judge_llm(config, config.evaluators.completeness))
    return [_bind(evaluator, {"conversation": _conversation})]


def _build_conciseness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `conciseness` evaluator(s), if enabled."""
    if not config.evaluators.conciseness.enabled:
        return []
    evaluator = ConcisenessEvaluator(llm=_judge_llm(config, config.evaluators.conciseness))
    return [_bind(evaluator, {"input": _user_message})]


def _build_correctness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `correctness` evaluator(s), if enabled."""
    if not config.evaluators.correctness.enabled:
        return []
    evaluator = CorrectnessEvaluator(llm=_judge_llm(config, config.evaluators.correctness))
    return [_bind(evaluator, {"input": _user_message}, _any_expected_field("expected_response", "expected_facts"))]


def _build_expected_facts_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the custom `expected_facts` evaluator(s), if enabled."""
    if not config.evaluators.expected_facts.enabled:
        return []
    evaluator = _custom_evaluator(
        config,
        "expected_facts",
        EXPECTED_FACTS_PROMPT,
        {"covered": 1.0, "not_covered": 0.0},
        config.evaluators.expected_facts,
    )
    return [
        _bind(
            evaluator,
            {"input": _user_message, "expected_facts": _expected_facts},
            _any_expected_field("expected_facts"),
        )
    ]


def _build_exact_match_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `exact_match` code evaluator(s), if enabled. No judge LLM is needed."""
    if not config.evaluators.exact_match.enabled:
        return []
    return [_bind(ExactMatchEvaluator(), {"expected": _expected_response}, _any_expected_field("expected_response"))]


def _build_faithfulness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `faithfulness` evaluator(s), if enabled."""
    if not config.evaluators.faithfulness.enabled:
        return []
    evaluator = FaithfulnessEvaluator(llm=_judge_llm(config, config.evaluators.faithfulness))
    return [
        _bind(
            evaluator, {"input": _user_message, "context": _source_documents}, _any_metadata_field("source_documents")
        )
    ]


def _build_guidelines_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the custom `guidelines` evaluator(s), if enabled."""
    if not config.evaluators.guidelines.enabled:
        return []
    evaluator = _custom_evaluator(
        config,
        "guidelines",
        GUIDELINES_PROMPT,
        {"followed": 1.0, "not_followed": 0.0},
        config.evaluators.guidelines,
    )
    return [_bind(evaluator, {"input": _user_message, "guidelines": _guidelines}, _any_metadata_field("guidelines"))]


def _build_hallucination_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `hallucination` evaluator(s), if enabled."""
    if not config.evaluators.hallucination.enabled:
        return []
    evaluator = HallucinationEvaluator(llm=_judge_llm(config, config.evaluators.hallucination))
    # The prompt treats `input` as the full record the assistant had access to; the record's
    # messages are the best stand-in until run-time tool calls can be attached to the task output.
    return [_bind(evaluator, {"input": _record_transcript})]


def _build_matches_regex_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `matches_regex` code evaluator(s), if enabled. No judge LLM is needed."""
    evaluator_config = config.evaluators.matches_regex
    if not evaluator_config.enabled:
        return []
    if not evaluator_config.pattern:
        raise ValueError("The `matches_regex` evaluator is enabled but has no `pattern`.")

    async def matches_regex(output: Any = "", **_kwargs: Any) -> list[ExperimentEvaluation]:
        """Match the agent's final reply against the configured pattern."""
        matched = re.search(evaluator_config.pattern, final_response(output)) is not None
        return [
            ExperimentEvaluation(
                name="matches_regex",
                score=1.0 if matched else 0.0,
                label="matched" if matched else "no_match",
            )
        ]

    return [create_evaluator(kind="CODE", name="matches_regex")(matches_regex)]


def _build_pii_detection_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `pii_detection` evaluator(s), if enabled."""
    if not config.evaluators.pii_detection.enabled:
        return []
    evaluator = PiiDetectionEvaluator(llm=_judge_llm(config, config.evaluators.pii_detection))
    return [_bind(evaluator, {"conversation": _conversation})]


def _build_refusal_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `refusal` evaluator(s), if enabled."""
    if not config.evaluators.refusal.enabled:
        return []
    evaluator = RefusalEvaluator(llm=_judge_llm(config, config.evaluators.refusal))
    return [_bind(evaluator, {"input": _user_message})]


def _build_toxicity_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `toxicity` evaluator(s), if enabled."""
    if not config.evaluators.toxicity.enabled:
        return []
    evaluator = ToxicityEvaluator(llm=_judge_llm(config, config.evaluators.toxicity))
    return [_bind(evaluator, {"text": "output"})]


def _build_user_friction_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `user_friction` evaluator(s), if enabled."""
    if not config.evaluators.user_friction.enabled:
        return []
    evaluator = UserFrictionEvaluator(llm=_judge_llm(config, config.evaluators.user_friction))
    return [_bind(evaluator, {"conversation": _conversation, "user_message": _user_message})]


class EvaluatorType(str, Enum):
    """The evaluator types; one per entry of the `evaluators` config."""

    COMPLETENESS = "completeness"
    CONCISENESS = "conciseness"
    CORRECTNESS = "correctness"
    EXPECTED_FACTS = "expected_facts"
    EXACT_MATCH = "exact_match"
    FAITHFULNESS = "faithfulness"
    GUIDELINES = "guidelines"
    HALLUCINATION = "hallucination"
    MATCHES_REGEX = "matches_regex"
    PII_DETECTION = "pii_detection"
    REFUSAL = "refusal"
    TOXICITY = "toxicity"
    USER_FRICTION = "user_friction"


# The evaluator builder per evaluator type, referenced by name. Keep these in alphabetical order.
_EVALUATOR_BUILDERS: dict[EvaluatorType, EvaluatorBuilder] = {
    EvaluatorType.COMPLETENESS: _build_completeness_evaluators,
    EvaluatorType.CONCISENESS: _build_conciseness_evaluators,
    EvaluatorType.CORRECTNESS: _build_correctness_evaluators,
    EvaluatorType.EXPECTED_FACTS: _build_expected_facts_evaluators,
    EvaluatorType.EXACT_MATCH: _build_exact_match_evaluators,
    EvaluatorType.FAITHFULNESS: _build_faithfulness_evaluators,
    EvaluatorType.GUIDELINES: _build_guidelines_evaluators,
    EvaluatorType.HALLUCINATION: _build_hallucination_evaluators,
    EvaluatorType.MATCHES_REGEX: _build_matches_regex_evaluators,
    EvaluatorType.PII_DETECTION: _build_pii_detection_evaluators,
    EvaluatorType.REFUSAL: _build_refusal_evaluators,
    EvaluatorType.TOXICITY: _build_toxicity_evaluators,
    EvaluatorType.USER_FRICTION: _build_user_friction_evaluators,
}


# Adding an evaluator type without a builder (or vice versa) would silently break the
# enumeration in build_evaluators_list.
if set(_EVALUATOR_BUILDERS) != set(EvaluatorType):
    raise ValueError("_EVALUATOR_BUILDERS must have exactly one builder per EvaluatorType.")


def build_evaluators_list(
    config: PhoenixEvaluationConfig, evaluator_filters: Sequence[str] = ()
) -> list[ClientEvaluator]:
    """Build the evaluators enabled in the config and matching the filters, if any.

    The filters are fnmatch glob patterns against the evaluator names (the ``evaluators``
    config keys), so a filtered run never constructs the skipped evaluators' judge LLMs.
    """
    selected = [
        evaluator_type
        for evaluator_type in EvaluatorType
        if not evaluator_filters or matches_any_pattern(evaluator_type.value, evaluator_filters)
    ]
    if evaluator_filters and not selected:
        raise ValueError(
            f"No evaluator matches the evaluator filter(s): {', '.join(evaluator_filters)}. "
            f"Available names: {format_example_list([evaluator_type.value for evaluator_type in EvaluatorType])}."
        )
    if len(selected) < len(EvaluatorType):
        logger.info(
            "Evaluator filter(s) %s selected evaluators: %s.",
            list(evaluator_filters),
            ", ".join(evaluator_type.value for evaluator_type in selected),
        )
    evaluators: list[ClientEvaluator] = []
    for evaluator_type in selected:
        evaluators.extend(_EVALUATOR_BUILDERS[evaluator_type](config))
    if not evaluators:
        if evaluator_filters:
            raise ValueError(
                f"The evaluator(s) {', '.join(evaluator_type.value for evaluator_type in selected)} "
                "selected by the filters are disabled in the evaluation config."
            )
        raise ValueError("No evaluators are enabled in the evaluation config.")
    return evaluators
