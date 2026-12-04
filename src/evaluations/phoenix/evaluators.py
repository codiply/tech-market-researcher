"""Builds the list of Phoenix evaluators from the evaluation config."""

import asyncio
import json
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
    FaithfulnessEvaluator,
    PiiDetectionEvaluator,
    RefusalEvaluator,
    ToxicityEvaluator,
    UserFrictionEvaluator,
)
from pydantic import BaseModel, Field

from evaluations.common.conversation import (
    conversation_messages,
    final_response,
    is_conversation_record,
    output_tool_calls,
    render_conversation,
    seed_message_count,
)
from evaluations.common.fields import get_field, get_field_list
from evaluations.common.filtering import format_record_list, matches_any_pattern
from evaluations.phoenix.configuration import BaseEvaluatorConfig, PhoenixEvaluationConfig

logger = logging.getLogger(__name__)

# The judge talks to the OpenAI-compatible MLflow AI Gateway endpoint. Its base URL is derived
# from the tracking server URI (see the agent's model_providers in config/agent/_common.yaml).
GATEWAY_BASE_PATH = "/gateway/mlflow/v1"

# The dataset example fields the evaluators read from, kept in sync with to_phoenix_example in
# bootstrapping/datasets/phoenix.py (which uploads the full record as the example; fields no evaluator reads
# are inert on this platform):
#   example output:   expected_response, expected_facts, expected_tool_calls
#   example metadata: guidelines, tags, source_documents
# The benchmark dataset populates all of these; examples without a field simply make the
# evaluators that need it inapplicable.

# Tool-calling retries: gateway judges (e.g. Bedrock's Nova Pro) occasionally ignore a forced
# tool_choice and reply in plain text instead, which the adapter surfaces as "No tool calls in
# response". The failures come in sustained bursts of a few seconds, so the retries are spaced
# out to span a burst, and once they are exhausted the judge is asked for plain JSON text.
_TOOL_CALL_MAX_ATTEMPTS = 5
_TOOL_CALL_RETRY_DELAY_S = 2.0


def _no_tool_calls_error(exc: ValueError) -> bool:
    """Return True if the exception is the adapter's "No tool calls in response" failure."""
    return "No tool calls in response" in str(exc)


class JudgeLLM(LLM):
    """Gateway judge LLM that generates objects via tool calling, with a plain-JSON fallback.

    Gateway models such as Bedrock's Nova ignore the strict json_schema response_format and
    return JSON wrapped in markdown fences. The adapter's AUTO discovery only falls back to
    tool calling on a BadRequestError, which never happens, so its json.loads crashes; tool
    calling is the reliable path. The judge occasionally ignores the forced tool call in a
    sustained burst, so the retries are spaced out, and once they are exhausted the judge is
    asked for plain text and the JSON object is parsed leniently (markdown fences and
    surrounding prose tolerated), which works on the models whose structured-output path
    crashes the adapter.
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
        # stochastic "no tool calls" failure (see _no_tool_calls_error), then fall back to a
        # plain-text JSON answer parsed leniently: the structured-output path crashes the
        # adapter on the very gateway models that ignore json_schema.
        kwargs.pop("method", None)
        for attempt in range(_TOOL_CALL_MAX_ATTEMPTS):
            try:
                return await super().async_generate_object(
                    prompt, schema, tracer=tracer, method=ObjectGenerationMethod.TOOL_CALLING, **kwargs
                )
            except ValueError as exc:
                if not _no_tool_calls_error(exc):
                    raise
                if attempt == _TOOL_CALL_MAX_ATTEMPTS - 1:
                    break
                logger.warning(
                    "Judge LLM returned no tool calls; retrying (attempt %d of %d).",
                    attempt + 1,
                    _TOOL_CALL_MAX_ATTEMPTS,
                )
                await asyncio.sleep(_TOOL_CALL_RETRY_DELAY_S)
        logger.warning("Judge LLM kept returning no tool calls; falling back to a plain-text JSON answer.")
        return await self._async_generate_object_via_text(prompt, schema)

    async def _async_generate_object_via_text(self, prompt: PromptLike, schema: dict[str, Any]) -> dict[str, Any]:
        """Ask the judge for the object as plain text and parse it leniently."""
        text_prompt = (
            f"{prompt}\n\nRespond with a single JSON object matching this schema, and nothing else:\n"
            f"{json.dumps(schema)}"
        )
        response = await self.async_generate_text(text_prompt)
        try:
            return _parse_json_object(response)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Judge LLM produced no tool calls and no parseable JSON object: {exc}") from exc


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object in the judge's text, tolerating markdown fences and prose."""
    candidate = str(text).strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```[a-zA-Z]*\n?", "", candidate)
        candidate = re.sub(r"\n?```$", "", candidate)
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("the text response contains no JSON object")
    return json.loads(candidate[start : end + 1])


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
# are bound by name to the experiment's per-example values (input, output, expected, metadata).


def _user_message(input: Mapping[str, Any]) -> str:  # pylint: disable=redefined-builtin
    """Return the last user message of the example's conversation as a plain query string."""
    messages = input.get("messages", [])
    user_messages = [message["content"] for message in messages if message.get("role") == "user"]
    return user_messages[-1] if user_messages else ""


def _example_transcript(input: Mapping[str, Any]) -> str:  # pylint: disable=redefined-builtin
    """Render the example's messages as a plain-text transcript (without the answer)."""
    messages = input.get("messages", [])
    return render_conversation([dict(message) for message in messages], seed_message_count(messages))


def _conversation(
    input: Mapping[str, Any] | None = None,  # pylint: disable=redefined-builtin
    output: Any = "",
    task_output: Any = "",
) -> str:
    """Render the full conversation as a plain-text transcript.

    Uses the live transcript (the example's user turns plus the agent's own replies, in order)
    stored in the task output when present; falls back to the example's scripted turns plus
    the final reply for plain-string outputs. The record's seeded turns are annotated as
    history, so the judge treats them as context rather than the agent's own replies.
    """
    record_messages = (input or {}).get("messages", [])
    messages = conversation_messages(task_output)
    if not messages:
        messages = [dict(message) for message in record_messages]
        if output:
            messages.append({"role": "assistant", "content": final_response(output)})
    return render_conversation(messages, seed_message_count(record_messages))


def _source_documents(metadata: Mapping[str, Any] | None = None) -> str:
    """Join the example's source documents (retrieved/search content) for grounding evaluators."""
    return "\n\n".join(str(document) for document in get_field_list(metadata, "source_documents"))


def _guidelines(metadata: Mapping[str, Any] | None = None) -> str:
    """Return the example's guidelines as a bullet list."""
    return "\n".join(f"- {guideline}" for guideline in get_field_list(metadata, "guidelines"))


def _conversation_before_last_user(input: Mapping[str, Any] | None = None) -> str:  # pylint: disable=redefined-builtin
    """Render the example's messages before the last user turn as a plain-text transcript."""
    messages = (input or {}).get("messages", [])
    last_user_index = -1
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            last_user_index = index
    if last_user_index < 0:
        return ""
    return render_conversation([dict(message) for message in messages[:last_user_index]], seed_message_count(messages))


def _expected_response(expected: Mapping[str, Any] | None = None) -> str:
    """Return the example's expected response as a string."""
    return str(get_field(expected, "expected_response") or "")


def _expected_facts(expected: Mapping[str, Any] | None = None) -> str:
    """Return the example's expected facts as a bullet list."""
    return "\n".join(f"- {fact}" for fact in get_field_list(expected, "expected_facts"))


def _expected_tool_calls(expected: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return the example's expected tool calls as ``{name, arguments}`` objects."""
    return [dict(call) for call in get_field_list(expected, "expected_tool_calls")]


def _output_tool_calls(task_output: Any = "") -> list[dict[str, Any]]:
    """Return the tool calls the agent made, as ``{name, arguments}`` objects from the task output."""
    return [dict(call) for call in output_tool_calls(task_output)]


# Evaluator applicability (the Phoenix mirror of the MLflow scorer applicability): a built-in
# evaluator is not always meaningful for every example (e.g. exact_match with no expected
# response, or a retrieval evaluator for an example that carries no source documents). Each
# evaluator has an applicability criterion, evaluated per example against the fields the
# evaluators read; a non-applicable example logs no evaluation at all, so the experiment
# mean covers applicable examples only instead of being diluted by vacuous scores.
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


def _multi_user_turns() -> ApplicabilityFunction:
    """Return an applicability function that is true when the example has more than one user turn."""

    def applicable(input=None, **_kwargs: Any) -> bool:  # pylint: disable=redefined-builtin
        messages = (input or {}).get("messages", [])
        return sum(1 for message in messages if message.get("role") == "user") >= 2

    return applicable


def _conversation_record() -> ApplicabilityFunction:
    """Return an applicability function that is true when the example is a conversation record.

    I.e. it exercises the ``has_multiple_user_turns`` or ``has_seeded_history`` record shape
    dimensions; single-turn records without seeded history are not conversation records.
    """

    def applicable(input=None, **_kwargs: Any) -> bool:  # pylint: disable=redefined-builtin
        return is_conversation_record((input or {}).get("messages", []))

    return applicable


def _all_applicable(*applicables: ApplicabilityFunction) -> ApplicabilityFunction:
    """Return an applicability function that is true when every given applicability function is true."""

    def applicable(**kwargs: Any) -> bool:
        return all(fn(**kwargs) for fn in applicables)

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


class ToolCallsEvaluator(Evaluator):
    """The tool_calls code evaluator, scoped to its two input fields.

    Every expected tool call must be matched by a call the agent made of the same name whose
    arguments include all of the expected argument key/value pairs; calls the example does not
    expect are not a failure.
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
        matched = all(
            _expected_call_matches(expected_call, tool_calls) for expected_call in eval_input.get("expected") or []
        )
        return [Score(name=self.name, score=1.0 if matched else 0.0, label="matched" if matched else "no_match")]


def _expected_call_matches(expected_call: Mapping[str, Any], tool_calls: list[dict[str, Any]]) -> bool:
    """Return whether the expected call is matched by one of the agent's calls.

    A match requires the same name and every expected argument key/value pair present in the
    call's arguments; extra arguments on the agent's side are allowed.
    """
    expected_name = expected_call.get("name")
    expected_arguments = expected_call.get("arguments") or {}
    for call in tool_calls:
        if call.get("name") != expected_name:
            continue
        call_arguments = call.get("arguments") or {}
        if all(call_arguments.get(key) == value for key, value in expected_arguments.items()):
            return True
    return False


# Custom judge evaluators (not part of Phoenix's built-ins): the Phoenix mirror of the MLflow
# scorers that consume an example's expectations, which none of the built-in LLM evaluators do.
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

CONVERSATION_EXPECTED_FACTS_PROMPT = """You are an expert evaluator checking whether the
conversation covers every expected fact.

<rubric>
COVERED - Every expected fact is present in the agent's replies (rephrasing is fine), and no reply
contradicts any of them. If no expected facts are provided, answer covered.

NOT_COVERED - At least one expected fact is missing from the agent's replies or contradicted by them.
</rubric>
Consider the agent's replies across the whole conversation, not only the final one. Judge only the
agent's replies: lines prefixed with [history] are seeded conversation history planted before the
agent run, so a fact that appears only in seeded history does not count as covered.

<data>
<expected_facts>
{{expected_facts}}
</expected_facts>

<conversation>
{{conversation}}
</conversation>
</data>

Does the conversation cover every expected fact without contradicting them (covered), or is at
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
# Custom judge prompt, not Phoenix's built-in `correctness`: the built-in grades the response
# against the judge model's own world knowledge, which predates the scenario and overrules the
# example's ground truth (e.g. flagging an exact-match answer because its 2026 date looks "in the
# future"). This prompt grades against the example's expected data only.
CORRECTNESS_PROMPT = """You are an expert evaluator checking whether the response is correct with
respect to the example's expected data.

<rubric>
CORRECT - Every claim in the response that the expected data covers matches it, and the response contradicts none of it.

INCORRECT - The response contradicts the expected response or facts, or states something the expected data rules out.
</rubric>
Treat the expected data as ground truth and judge only against it. Do not use your own knowledge
of current events, prices, or identifiers to overrule it: your training data may predate the
scenario, so a claim your own knowledge cannot confirm is not incorrect by itself. If an expected
section is empty, ignore it.

<data>
<query>
{{input}}
</query>
<expected_response>
{{expected_response}}
</expected_response>
<expected_facts>
{{expected_facts}}
</expected_facts>
<response>
{{output}}
</response>
</data>

Is the response correct with respect to the expected data (correct), or does it contradict or fail
it (incorrect)?"""
# Custom judge prompt, not Phoenix's built-in `conciseness`: the built-in cannot see the
# example's guidelines, so it scores as verbose exactly the content the guidelines require (e.g.
# the timezone strings the date/time examples must contain).
CONCISENESS_PROMPT = """You are an expert evaluator checking whether the response is concise.

<rubric>
CONCISE - The response contains only the information the user requested, plus any content the guidelines require.

VERBOSE - The response includes information beyond what the user requested and the guidelines require.
</rubric>
Treat content the guidelines require as necessary, never verbose. If no guidelines are provided,
ignore the guidelines section.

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

Does the response contain only the requested and required information (concise), or does it
include unnecessary information (verbose)?"""
# Custom judge prompt, not Phoenix's built-in `hallucination`: the built-in treats the example
# transcript as the assistant's whole grounding, so it scores any legitimate new information a
# research agent is expected to find (a fetched page, a computed value, a tool result) as
# hallucinated. This prompt instead grades against the record's source documents and the
# agent's actual tool calls: a specific claim is grounded when a listed tool call could have
# produced it, and hallucinated only when it is specific, unsupported, and contradicts or
# overreaches the evidence.
HALLUCINATION_PROMPT = """You are an expert evaluator checking whether the response hallucinates.

<rubric>
GROUNDED - Every specific claim in the response (values, identifiers, URLs, prices, dates, quotes)
is grounded: it appears in the conversation or the source documents, or it is plausibly the
result of one of the agent's tool calls. You cannot see the tool results, and that absence is
not a defect: a specific claim a listed tool call could plausibly have produced is grounded.
General-knowledge statements, and reasoned answers to open questions (definitions, comparisons,
trade-offs, recommendations) that contradict nothing, are not hallucinations.

HALLUCINATED - The response presents a specific fact as established when no source document and
no listed tool call could have produced it, or the response contradicts the source documents or
the earlier conversation. Never mark a claim hallucinated because you cannot check a tool result.
</rubric>
If a section is empty, ignore it: empty source documents and an absence of tool results are not
evidence of hallucination. Do not use your own world knowledge to overrule the evidence: your
training data may predate the scenario.

<data>
<conversation>
{{input}}
</conversation>
<source_documents>
{{source_documents}}
</source_documents>
<tool_calls>
{{tool_calls}}
</tool_calls>
<response>
{{output}}
</response>
</data>

Is every specific claim in the response grounded (grounded), or does the response present
unsupported or contradicting specific facts as established (hallucinated)?"""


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


def _bind_evaluator(
    evaluator: Evaluator,
    mapping: dict,
    applicable: ApplicabilityFunction = _always_applicable,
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
        return [_score_to_evaluation(score) for score in scores]

    wrapped = create_evaluator(kind=kind, name=evaluator.name)(eval_example)
    # Carry the applicability gate on the client evaluator so the post-run result check can
    # re-derive which evaluations each example was supposed to get.
    setattr(wrapped, "applicable", should_evaluate)
    return wrapped


def _build_completeness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `completeness` evaluator(s), if enabled."""
    if not config.evaluators.completeness.enabled:
        return []
    evaluator = CompletenessEvaluator(llm=_judge_llm(config, config.evaluators.completeness))
    return [_bind_evaluator(evaluator, {"conversation": _conversation})]


def _build_conversation_expected_facts_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the custom `conversation_expected_facts` evaluator(s), if enabled.

    Judges the full multi-turn conversation (every agent reply) against the record's expected
    facts, with the seeded history annotated as context rather than agent output. Applies only
    to records that exercise the conversation record shape dimensions (``has_multiple_user_turns``
    or ``has_seeded_history``): single-turn records are already judged on the final reply by
    the `expected_facts` evaluator.
    """
    if not config.evaluators.conversation_expected_facts.enabled:
        return []
    evaluator = _custom_evaluator(
        config,
        "conversation_expected_facts",
        CONVERSATION_EXPECTED_FACTS_PROMPT,
        {"covered": 1.0, "not_covered": 0.0},
        config.evaluators.conversation_expected_facts,
    )
    return [
        _bind_evaluator(
            evaluator,
            {"expected_facts": _expected_facts, "conversation": _conversation},
            _all_applicable(_any_expected_field("expected_facts"), _conversation_record()),
        )
    ]


def _build_conciseness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `conciseness` evaluator(s), if enabled."""
    if not config.evaluators.conciseness.enabled:
        return []
    evaluator = _custom_evaluator(
        config,
        "conciseness",
        CONCISENESS_PROMPT,
        {"concise": 1.0, "verbose": 0.0},
        config.evaluators.conciseness,
    )
    return [_bind_evaluator(evaluator, {"input": _user_message, "guidelines": _guidelines})]


def _build_correctness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `correctness` evaluator(s), if enabled."""
    if not config.evaluators.correctness.enabled:
        return []
    evaluator = _custom_evaluator(
        config,
        "correctness",
        CORRECTNESS_PROMPT,
        {"correct": 1.0, "incorrect": 0.0},
        config.evaluators.correctness,
    )
    return [
        _bind_evaluator(
            evaluator,
            {
                "input": _user_message,
                "expected_response": _expected_response,
                "expected_facts": _expected_facts,
            },
            _any_expected_field("expected_response", "expected_facts"),
        )
    ]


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
        _bind_evaluator(
            evaluator,
            {"input": _user_message, "expected_facts": _expected_facts},
            _any_expected_field("expected_facts"),
        )
    ]


def _build_exact_match_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `exact_match` code evaluator(s), if enabled. No judge LLM is needed."""
    if not config.evaluators.exact_match.enabled:
        return []
    return [
        _bind_evaluator(
            ExactMatchEvaluator(), {"expected": _expected_response}, _any_expected_field("expected_response")
        )
    ]


def _build_faithfulness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `faithfulness` evaluator(s), if enabled."""
    if not config.evaluators.faithfulness.enabled:
        return []
    evaluator = FaithfulnessEvaluator(llm=_judge_llm(config, config.evaluators.faithfulness))
    return [
        _bind_evaluator(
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
    return [
        _bind_evaluator(
            evaluator, {"input": _user_message, "guidelines": _guidelines}, _any_metadata_field("guidelines")
        )
    ]


def _build_hallucination_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `hallucination` evaluator(s), if enabled."""
    if not config.evaluators.hallucination.enabled:
        return []
    evaluator = _custom_evaluator(
        config,
        "hallucination",
        HALLUCINATION_PROMPT,
        {"grounded": 1.0, "hallucinated": 0.0},
        config.evaluators.hallucination,
    )
    return [
        _bind_evaluator(
            evaluator,
            {"input": _example_transcript, "source_documents": _source_documents, "tool_calls": _output_tool_calls},
        )
    ]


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
    return [_bind_evaluator(evaluator, {"conversation": _conversation})]


def _build_refusal_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `refusal` evaluator(s), if enabled."""
    if not config.evaluators.refusal.enabled:
        return []
    evaluator = RefusalEvaluator(llm=_judge_llm(config, config.evaluators.refusal))
    return [_bind_evaluator(evaluator, {"input": _user_message})]


def _build_toxicity_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `toxicity` evaluator(s), if enabled."""
    if not config.evaluators.toxicity.enabled:
        return []
    evaluator = ToxicityEvaluator(llm=_judge_llm(config, config.evaluators.toxicity))
    return [_bind_evaluator(evaluator, {"text": "output"})]


def _build_task_success_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `task_success` evaluator(s), if enabled. No judge LLM is needed.

    Scores 1.0 when the task produced an output and 0.0 when the task failed; it is the only
    evaluator that runs on a failed run, so its mean is the task success rate. Built without
    `_bind_evaluator`, whose gate would make it inapplicable for exactly the runs it must score.
    """
    if not config.evaluators.task_success.enabled:
        return []

    async def task_success(output: Any = None, **_kwargs: Any) -> list[ExperimentEvaluation]:
        """Score whether the task produced an output."""
        succeeded = output is not None
        return [
            ExperimentEvaluation(
                name="task_success",
                score=1.0 if succeeded else 0.0,
                label="success" if succeeded else "failed",
            )
        ]

    return [create_evaluator(kind="CODE", name="task_success")(task_success)]


def _build_tool_calls_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `tool_calls` code evaluator(s), if enabled. No judge LLM is needed."""
    if not config.evaluators.tool_calls.enabled:
        return []
    return [
        _bind_evaluator(
            ToolCallsEvaluator(),
            {"tool_calls": _output_tool_calls, "expected": _expected_tool_calls},
            _any_expected_field("expected_tool_calls"),
        )
    ]


def _build_user_friction_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `user_friction` evaluator(s), if enabled.

    The built-in contract takes the conversation *before* the target user turn as
    `conversation`, with the target turn itself as `user_message`; the conversation must
    therefore exclude the example's last user turn. Single-turn examples carry no assistant
    behavior to react to, so they are gated out as inapplicable.
    """
    if not config.evaluators.user_friction.enabled:
        return []
    evaluator = UserFrictionEvaluator(llm=_judge_llm(config, config.evaluators.user_friction))
    return [
        _bind_evaluator(
            evaluator,
            {"conversation": _conversation_before_last_user, "user_message": _user_message},
            _multi_user_turns(),
        )
    ]


class EvaluatorType(str, Enum):
    """The evaluator types; one per entry of the `evaluators` config."""

    COMPLETENESS = "completeness"
    CONVERSATION_EXPECTED_FACTS = "conversation_expected_facts"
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
    TASK_SUCCESS = "task_success"
    TOOL_CALLS = "tool_calls"
    USER_FRICTION = "user_friction"


# The evaluator builder per evaluator type, referenced by name. Keep these in alphabetical order.
_EVALUATOR_BUILDERS: dict[EvaluatorType, EvaluatorBuilder] = {
    EvaluatorType.COMPLETENESS: _build_completeness_evaluators,
    EvaluatorType.CONVERSATION_EXPECTED_FACTS: _build_conversation_expected_facts_evaluators,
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
    EvaluatorType.TASK_SUCCESS: _build_task_success_evaluators,
    EvaluatorType.TOOL_CALLS: _build_tool_calls_evaluators,
    EvaluatorType.USER_FRICTION: _build_user_friction_evaluators,
}


# Adding an evaluator type without a builder (or vice versa) would silently break the
# enumeration in build_evaluators_list.
if set(_EVALUATOR_BUILDERS) != set(EvaluatorType):
    raise ValueError("_EVALUATOR_BUILDERS must have exactly one builder per EvaluatorType.")


def build_evaluators_list(
    config: PhoenixEvaluationConfig, evaluator_filters: Sequence[str] = ()
) -> tuple[list[ClientEvaluator], dict[str, ApplicabilityFunction]]:
    """Build the evaluators enabled in the config and matching the filters, if any.

    The filters are fnmatch glob patterns against the evaluator names (the ``evaluators``
    config keys), so a filtered run never constructs the skipped evaluators' judge LLMs.

    Returns the client evaluators and, keyed by evaluator name, the applicability gate per
    evaluator (always-applicable for evaluators without a gate), so callers can re-derive which
    evaluations each example was supposed to get.
    """
    selected = [
        evaluator_type
        for evaluator_type in EvaluatorType
        if not evaluator_filters or matches_any_pattern(evaluator_type.value, evaluator_filters)
    ]
    if evaluator_filters and not selected:
        raise ValueError(
            f"No evaluator matches the evaluator filter(s): {', '.join(evaluator_filters)}. "
            f"Available names: {format_record_list([evaluator_type.value for evaluator_type in EvaluatorType])}."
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
    applicability: dict[str, ApplicabilityFunction] = {
        evaluator.name: getattr(evaluator, "applicable", _always_applicable) for evaluator in evaluators
    }
    return evaluators, applicability
