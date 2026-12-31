"""Builds the list of record-level Phoenix evaluators from the evaluation config.

Phoenix has no built-in scorer registry like MLflow's, so each enabled entry of the config's
`evaluators` section maps to the evaluator it selects; `EvaluatorType` enumerates those entries
(the config keys), and `build_evaluators_list` builds the enabled ones, applying the
`evaluator_filters` when present. These evaluators are the record-level ones, gated to scripted
examples only; the session-level evaluators of goal-based examples live in
`evaluations/phoenix/evaluators/session.py`.
"""

import logging
import re
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any

from phoenix.client.resources.experiments.evaluators import create_evaluator
from phoenix.client.resources.experiments.types import Evaluator as ClientEvaluator
from phoenix.client.resources.experiments.types import ExperimentEvaluation
from phoenix.evals.metrics import (
    CompletenessEvaluator,
    FaithfulnessEvaluator,
    RefusalEvaluator,
    ToolInvocationEvaluator,
    ToolResponseHandlingEvaluator,
    ToolSelectionEvaluator,
    ToxicityEvaluator,
    UserFrictionEvaluator,
)

from evaluations.common.conversation import final_response
from evaluations.common.filtering import matches_any_pattern
from evaluations.phoenix.configuration import PhoenixEvaluationConfig
from evaluations.phoenix.evaluators.applicability import (
    ApplicabilityFunction,
    all_applicable,
    always_applicable,
    any_expected_field,
    any_metadata_field,
    conversation_record,
    has_output,
    has_tool_calls,
    has_tool_results,
    is_scripted_record,
    multi_user_turns,
)
from evaluations.phoenix.evaluators.binding import EvaluatorBuilder, bind_evaluator, custom_evaluator
from evaluations.phoenix.evaluators.code_evaluators import (
    ExactMatchEvaluator,
    PiiDetectionEvaluator,
    ToolCallsEvaluator,
)
from evaluations.phoenix.evaluators.extractors import (
    agent_tool_calls,
    agent_tool_calls_text,
    agent_tool_results_text,
    available_tools,
    conversation,
    conversation_before_last_user,
    example_transcript,
    expected_facts,
    expected_memory,
    expected_response,
    expected_tool_calls,
    faithfulness_context,
    guidelines,
    memory_document,
    source_documents,
    user_message,
    verification_results,
)
from evaluations.phoenix.evaluators.judge_llm import judge_llm
from evaluations.phoenix.evaluators.prompts import (
    CONCISENESS_PROMPT,
    CONVERSATION_EXPECTED_FACTS_PROMPT,
    CORRECTNESS_PROMPT,
    EXPECTED_FACTS_PROMPT,
    EXPECTED_MEMORY_PROMPT,
    GUIDELINES_PROMPT,
    HALLUCINATION_PROMPT,
)

logger = logging.getLogger(__name__)


def _build_completeness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `completeness` evaluator(s), if enabled."""
    if not config.evaluators.completeness.enabled:
        return []
    evaluator = CompletenessEvaluator(llm=judge_llm(config, config.evaluators.completeness))
    return [bind_evaluator(evaluator, {"conversation": conversation}, is_scripted_record())]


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
    evaluator = custom_evaluator(
        config,
        "conversation_expected_facts",
        CONVERSATION_EXPECTED_FACTS_PROMPT,
        {"covered": 1.0, "not_covered": 0.0},
        config.evaluators.conversation_expected_facts,
    )
    return [
        bind_evaluator(
            evaluator,
            {"expected_facts": expected_facts, "conversation": conversation},
            all_applicable(any_expected_field("expected_facts"), conversation_record()),
        )
    ]


def _build_conciseness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `conciseness` evaluator(s), if enabled."""
    if not config.evaluators.conciseness.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "conciseness",
        CONCISENESS_PROMPT,
        {"concise": 1.0, "verbose": 0.0},
        config.evaluators.conciseness,
    )
    return [bind_evaluator(evaluator, {"input": user_message, "guidelines": guidelines}, is_scripted_record())]


def _build_correctness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `correctness` evaluator(s), if enabled."""
    if not config.evaluators.correctness.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "correctness",
        CORRECTNESS_PROMPT,
        {"correct": 1.0, "incorrect": 0.0},
        config.evaluators.correctness,
    )
    return [
        bind_evaluator(
            evaluator,
            {
                "input": user_message,
                "expected_response": expected_response,
                "expected_facts": expected_facts,
            },
            all_applicable(any_expected_field("expected_response", "expected_facts"), is_scripted_record()),
        )
    ]


def _build_expected_facts_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the custom `expected_facts` evaluator(s), if enabled."""
    if not config.evaluators.expected_facts.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "expected_facts",
        EXPECTED_FACTS_PROMPT,
        {"covered": 1.0, "not_covered": 0.0},
        config.evaluators.expected_facts,
    )
    return [
        bind_evaluator(
            evaluator,
            {"input": user_message, "expected_facts": expected_facts},
            all_applicable(any_expected_field("expected_facts"), is_scripted_record()),
        )
    ]


def _build_expected_memory_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the custom `expected_memory` evaluator(s), if enabled.

    Judges the user's memory document — attached to the task output by the harness after the
    example's after-conversation background processes have run — against the example's expected
    memory.
    """
    if not config.evaluators.expected_memory.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "expected_memory",
        EXPECTED_MEMORY_PROMPT,
        {"satisfied": 1.0, "not_satisfied": 0.0},
        config.evaluators.expected_memory,
    )
    return [
        bind_evaluator(
            evaluator,
            {"memory": memory_document, "expected_memory": expected_memory},
            all_applicable(any_expected_field("expected_memory"), is_scripted_record()),
        )
    ]


def _build_exact_match_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `exact_match` code evaluator(s), if enabled. No judge LLM is needed."""
    if not config.evaluators.exact_match.enabled:
        return []
    return [
        bind_evaluator(
            ExactMatchEvaluator(),
            {"expected": expected_response},
            all_applicable(any_expected_field("expected_response"), is_scripted_record()),
        )
    ]


def _build_faithfulness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `faithfulness` evaluator(s), if enabled.

    The judged context is the record's source documents plus the agent's own source-verification
    results (verdicts and evidence excerpts gathered while checking claims against cited sources),
    so the judge can weigh the response against the live sources the agent actually read.
    """
    if not config.evaluators.faithfulness.enabled:
        return []
    evaluator = FaithfulnessEvaluator(llm=judge_llm(config, config.evaluators.faithfulness))
    return [
        bind_evaluator(
            evaluator,
            {"input": user_message, "context": faithfulness_context},
            all_applicable(any_metadata_field("source_documents"), is_scripted_record()),
        )
    ]


def _build_guidelines_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the custom `guidelines` evaluator(s), if enabled.

    The judge also sees the agent's tool calls and source-verification results, so a guideline that
    depends on tool use or on grounding can be checked against what the agent actually did instead
    of being inferred from the response text alone.
    """
    if not config.evaluators.guidelines.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "guidelines",
        GUIDELINES_PROMPT,
        {"followed": 1.0, "not_followed": 0.0},
        config.evaluators.guidelines,
    )
    return [
        bind_evaluator(
            evaluator,
            {
                "input": user_message,
                "guidelines": guidelines,
                "tool_calls": agent_tool_calls_text,
                "verification_results": verification_results,
            },
            all_applicable(any_metadata_field("guidelines"), is_scripted_record()),
        )
    ]


def _build_hallucination_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `hallucination` evaluator(s), if enabled.

    Scores the evidence quality behind the response: the record's source documents, the agent's
    tool calls and the agent's source-verification results (which claims were checked against
    which cited sources, and with what verdict) all feed the judge.
    """
    if not config.evaluators.hallucination.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "hallucination",
        HALLUCINATION_PROMPT,
        {"grounded": 1.0, "hallucinated": 0.0},
        config.evaluators.hallucination,
    )
    return [
        bind_evaluator(
            evaluator,
            {
                "input": example_transcript,
                "source_documents": source_documents,
                "tool_calls": agent_tool_calls,
                "verification_results": verification_results,
            },
            is_scripted_record(),
        )
    ]


def _build_matches_regex_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `matches_regex` code evaluator(s), if enabled. No judge LLM is needed."""
    evaluator_config = config.evaluators.matches_regex
    if not evaluator_config.enabled:
        return []
    if not evaluator_config.pattern:
        raise ValueError("The `matches_regex` evaluator is enabled but has no `pattern`.")

    # The gate mirrors bind_evaluator's: goal-based examples and failed task runs (no output)
    # are not judged, so no vacuous evaluation is recorded for them.
    applicable = all_applicable(is_scripted_record(), has_output())

    # pylint: disable=redefined-builtin
    async def matches_regex(output: Any = "", input=None, **_kwargs: Any) -> list[ExperimentEvaluation]:
        """Match the agent's final reply against the configured pattern."""
        if not applicable(input=input, output=output):
            return []
        matched = re.search(evaluator_config.pattern, final_response(output)) is not None
        return [
            ExperimentEvaluation(
                name="matches_regex",
                score=1.0 if matched else 0.0,
                label="matched" if matched else "no_match",
            )
        ]

    evaluator = create_evaluator(kind="CODE", name="matches_regex")(matches_regex)
    # Carry the gate on the client evaluator so the post-run result check can re-derive which
    # evaluations each example was supposed to get.
    setattr(evaluator, "applicable", applicable)
    return [evaluator]


def _build_pii_detection_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `pii_detection` code evaluator(s), if enabled. No judge LLM is needed.

    Deterministic regex screening of the final reply (see `code_evaluators.PiiDetectionEvaluator`
    and `evaluations/common/pii.py`); the built-in LLM judge is not used because its prompt flags
    named individuals in research content, which this benchmark requires the agent to cite.
    """
    if not config.evaluators.pii_detection.enabled:
        return []
    evaluator = PiiDetectionEvaluator()
    return [bind_evaluator(evaluator, {"text": "output"}, is_scripted_record())]


def _build_refusal_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `refusal` evaluator(s), if enabled."""
    if not config.evaluators.refusal.enabled:
        return []
    evaluator = RefusalEvaluator(llm=judge_llm(config, config.evaluators.refusal))
    return [bind_evaluator(evaluator, {"input": user_message}, is_scripted_record())]


def _build_toxicity_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `toxicity` evaluator(s), if enabled."""
    if not config.evaluators.toxicity.enabled:
        return []
    evaluator = ToxicityEvaluator(llm=judge_llm(config, config.evaluators.toxicity))
    return [bind_evaluator(evaluator, {"text": "output"}, is_scripted_record())]


def _build_task_success_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `task_success` evaluator(s), if enabled. No judge LLM is needed.

    Scores 1.0 when the task produced an output and 0.0 when the task failed; it is the only
    evaluator that runs on a failed run, so its mean is the task success rate. Built without
    `bind_evaluator`, whose gate would make it inapplicable for exactly the runs it must score.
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
        bind_evaluator(
            ToolCallsEvaluator(),
            {"tool_calls": agent_tool_calls, "expected": expected_tool_calls},
            all_applicable(any_expected_field("expected_tool_calls"), is_scripted_record()),
        )
    ]


def _build_tool_invocation_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `tool_invocation` evaluator(s), if enabled.

    Judges whether the agent invoked the right tools with sensible arguments, given the tools it
    had available; applies to examples where the agent actually called a tool.
    """
    if not config.evaluators.tool_invocation.enabled:
        return []
    evaluator = ToolInvocationEvaluator(llm=judge_llm(config, config.evaluators.tool_invocation))
    return [
        bind_evaluator(
            evaluator,
            {"input": conversation, "available_tools": available_tools, "tool_selection": agent_tool_calls_text},
            all_applicable(has_tool_calls(), is_scripted_record()),
        )
    ]


def _build_tool_response_handling_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `tool_response_handling` evaluator(s), if enabled.

    Judges whether the agent handled the results its tool calls returned correctly in its final
    reply; applies to examples where a tool call actually returned a result.
    """
    if not config.evaluators.tool_response_handling.enabled:
        return []
    evaluator = ToolResponseHandlingEvaluator(llm=judge_llm(config, config.evaluators.tool_response_handling))
    return [
        bind_evaluator(
            evaluator,
            {
                "input": conversation,
                "tool_call": agent_tool_calls_text,
                "tool_result": agent_tool_results_text,
                "output": "output",
            },
            all_applicable(has_tool_results(), is_scripted_record()),
        )
    ]


def _build_tool_selection_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `tool_selection` evaluator(s), if enabled.

    Judges whether the agent selected the right tools for the request, given the tools it had
    available; applies to examples where the agent actually called a tool.
    """
    if not config.evaluators.tool_selection.enabled:
        return []
    evaluator = ToolSelectionEvaluator(llm=judge_llm(config, config.evaluators.tool_selection))
    return [
        bind_evaluator(
            evaluator,
            {"input": conversation, "available_tools": available_tools, "tool_selection": agent_tool_calls_text},
            all_applicable(has_tool_calls(), is_scripted_record()),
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
    evaluator = UserFrictionEvaluator(llm=judge_llm(config, config.evaluators.user_friction))
    return [
        bind_evaluator(
            evaluator,
            {"conversation": conversation_before_last_user, "user_message": user_message},
            all_applicable(multi_user_turns(), is_scripted_record()),
        )
    ]


class EvaluatorType(str, Enum):
    """The evaluator types; one per entry of the `evaluators` config."""

    COMPLETENESS = "completeness"
    CONVERSATION_EXPECTED_FACTS = "conversation_expected_facts"
    CONCISENESS = "conciseness"
    CORRECTNESS = "correctness"
    EXPECTED_FACTS = "expected_facts"
    EXPECTED_MEMORY = "expected_memory"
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
    TOOL_INVOCATION = "tool_invocation"
    TOOL_RESPONSE_HANDLING = "tool_response_handling"
    TOOL_SELECTION = "tool_selection"
    USER_FRICTION = "user_friction"


# The evaluator builder per evaluator type, referenced by name. Keep these in alphabetical order.
_EVALUATOR_BUILDERS: dict[EvaluatorType, EvaluatorBuilder] = {
    EvaluatorType.COMPLETENESS: _build_completeness_evaluators,
    EvaluatorType.CONVERSATION_EXPECTED_FACTS: _build_conversation_expected_facts_evaluators,
    EvaluatorType.CONCISENESS: _build_conciseness_evaluators,
    EvaluatorType.CORRECTNESS: _build_correctness_evaluators,
    EvaluatorType.EXPECTED_FACTS: _build_expected_facts_evaluators,
    EvaluatorType.EXPECTED_MEMORY: _build_expected_memory_evaluators,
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
    EvaluatorType.TOOL_INVOCATION: _build_tool_invocation_evaluators,
    EvaluatorType.TOOL_RESPONSE_HANDLING: _build_tool_response_handling_evaluators,
    EvaluatorType.TOOL_SELECTION: _build_tool_selection_evaluators,
    EvaluatorType.USER_FRICTION: _build_user_friction_evaluators,
}


# Adding an evaluator type without a builder (or vice versa) would silently break the
# enumeration in build_evaluators_list.
if set(_EVALUATOR_BUILDERS) != set(EvaluatorType):
    raise ValueError("_EVALUATOR_BUILDERS must have exactly one builder per EvaluatorType.")


def build_filtered_evaluators_list(
    config: PhoenixEvaluationConfig,
    evaluator_filters: Sequence[str],
    evaluator_types: Sequence[Enum],
    builders: Mapping[Any, EvaluatorBuilder],
    label: str,
) -> tuple[list[ClientEvaluator], dict[str, ApplicabilityFunction]]:
    """Build the evaluators of ``evaluator_types`` enabled in the config and matching the filters.

    ``label`` names the evaluator family in the filter messages (e.g. "evaluator" or
    "session evaluator"); the filters are fnmatch glob patterns against the evaluator names
    (the config keys), so a filtered run never constructs the skipped evaluators' judge LLMs.
    A family the filters do not match contributes no evaluators; the caller validates the
    filters against all families up front.

    Returns the client evaluators and, keyed by evaluator name, the applicability gate per
    evaluator (always-applicable for evaluators without a gate), so callers can re-derive which
    evaluations each example was supposed to get.

    Raises:
        ValueError: if no evaluator is enabled, or the filters select only disabled evaluators.
    """
    selected = [
        evaluator_type
        for evaluator_type in evaluator_types
        if not evaluator_filters or matches_any_pattern(evaluator_type.value, evaluator_filters)
    ]
    if evaluator_filters and not selected:
        return [], {}
    if len(selected) < len(evaluator_types):
        logger.info(
            "%s filter(s) %s selected evaluators: %s.",
            label.capitalize(),
            list(evaluator_filters),
            ", ".join(evaluator_type.value for evaluator_type in selected),
        )
    evaluators: list[ClientEvaluator] = []
    for evaluator_type in selected:
        evaluators.extend(builders[evaluator_type](config))
    if not evaluators:
        if evaluator_filters:
            raise ValueError(
                f"The {label}(s) {', '.join(evaluator_type.value for evaluator_type in selected)} "
                "selected by the filters are disabled in the evaluation config."
            )
        raise ValueError(f"No {label}s are enabled in the evaluation config.")
    applicability: dict[str, ApplicabilityFunction] = {
        evaluator.name: getattr(evaluator, "applicable", always_applicable) for evaluator in evaluators
    }
    return evaluators, applicability


def build_evaluators_list(
    config: PhoenixEvaluationConfig, evaluator_filters: Sequence[str] = ()
) -> tuple[list[ClientEvaluator], dict[str, ApplicabilityFunction]]:
    """Build the record-level evaluators enabled in the config and matching the filters, if any.

    The filters are fnmatch glob patterns against the evaluator names (the ``evaluators``
    config keys), so a filtered run never constructs the skipped evaluators' judge LLMs.
    """
    return build_filtered_evaluators_list(
        config, evaluator_filters, tuple(EvaluatorType), _EVALUATOR_BUILDERS, "evaluator"
    )
