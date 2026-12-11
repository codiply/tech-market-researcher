"""Builds the list of MLflow scorers from the evaluation config."""

import logging
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import Any

from mlflow.genai.scorers import (
    Completeness,
    Correctness,
    Equivalence,
    ExpectationsGuidelines,
    Fluency,
    Guidelines,
    RelevanceToQuery,
    RetrievalGroundedness,
    RetrievalRelevance,
    RetrievalSufficiency,
    Safety,
    Scorer,
    Summarization,
    ToolCallCorrectness,
    ToolCallEfficiency,
    scorer,
)
from mlflow.genai.utils.trace_utils import parse_outputs_to_str

from evaluations.common.fields import get_field_list
from evaluations.common.filtering import format_record_list, matches_any_pattern
from evaluations.mlflow.configuration import MlflowEvaluationConfig
from evaluations.mlflow.scorers.applicability import (
    always_applicable,
    any_expectation,
    judge_applicable,
    requires_retriever,
)
from evaluations.mlflow.scorers.binding import SCORER_TIMEOUT_SECONDS, wrap_scorer
from evaluations.mlflow.scorers.conversation import (
    build_conversation_expected_facts_scorers,
    build_conversation_guidelines_scorers,
)
from evaluations.mlflow.scorers.judge_llm import JudgeContext, custom_judge_scorer, default_judge_model, judge_model

logger = logging.getLogger(__name__)


# A scorers builder builds the wrapped scorers for a scorer type from the config, end-to-end
# (enabled check, construction, applicability); it may return more than one (e.g. one
# `Guidelines` scorer per configured instance).
ScorersBuilder = Callable[[MlflowEvaluationConfig], list[Scorer]]


class ScorerType(str, Enum):
    """The scorer types; one per entry of the `scorers` config."""

    COMPLETENESS = "completeness"
    CONVERSATION_EXPECTED_FACTS = "conversation_expected_facts"
    CONVERSATION_GUIDELINES = "conversation_guidelines"
    CORRECTNESS = "correctness"
    EQUIVALENCE = "equivalence"
    EXPECTATIONS_GUIDELINES = "expectations_guidelines"
    FLUENCY = "fluency"
    GUIDELINES = "guidelines"
    RELEVANCE_TO_QUERY = "relevance_to_query"
    RETRIEVAL_GROUNDEDNESS = "retrieval_groundedness"
    RETRIEVAL_RELEVANCE = "retrieval_relevance"
    RETRIEVAL_SUFFICIENCY = "retrieval_sufficiency"
    SAFETY = "safety"
    SOURCE_DOCUMENT_GROUNDEDNESS = "source_document_groundedness"
    SUMMARIZATION = "summarization"
    TASK_SUCCESS = "task_success"
    TOOL_CALL_CORRECTNESS = "tool_call_correctness"
    TOOL_CALL_EFFICIENCY = "tool_call_efficiency"


# The built-in scorers are defined in MLflow here:
# https://raw.githubusercontent.com/mlflow/mlflow/refs/heads/master/mlflow/genai/scorers/builtin_scorers.py
# Keep these in alphabetical order.
def _build_completeness_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `completeness` scorer(s), if enabled."""
    if not config.scorers.completeness.enabled:
        return []
    return [
        wrap_scorer(
            Completeness(
                model=judge_model(config, config.scorers.completeness),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            always_applicable,
        )
    ]


def _build_correctness_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `correctness` scorer(s), if enabled."""
    if not config.scorers.correctness.enabled:
        return []
    return [
        wrap_scorer(
            Correctness(
                model=judge_model(config, config.scorers.correctness),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            any_expectation("expected_response", "expected_facts"),
        )
    ]


def _build_equivalence_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `equivalence` scorer(s), if enabled.

    The built-in scorer stringifies whatever output it receives, unlike the judge-based
    built-ins which parse the conversation envelope to the final reply; unwrap it here so
    the scorer compares the final reply against `expected_response`.
    """
    if not config.scorers.equivalence.enabled:
        return []
    return [
        wrap_scorer(
            Equivalence(
                model=judge_model(config, config.scorers.equivalence),
                inference_params=config.scorers.equivalence.inference_params,
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            any_expectation("expected_response"),
            transform_outputs=parse_outputs_to_str,
        )
    ]


def _build_expectations_guidelines_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `expectations_guidelines` scorer(s), if enabled."""
    if not config.scorers.expectations_guidelines.enabled:
        return []
    return [
        wrap_scorer(
            ExpectationsGuidelines(
                model=judge_model(config, config.scorers.expectations_guidelines),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            any_expectation("guidelines"),
        )
    ]


def _build_fluency_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `fluency` scorer(s), if enabled."""
    if not config.scorers.fluency.enabled:
        return []
    # A response that is not prose (e.g. a bare URL the user asked for) cannot be scored for fluency.
    applicable = judge_applicable(
        "Does the agent response contain prose text (natural-language sentences) that can be "
        "assessed for grammar, fluency and naturalness? Answer no if the response is empty or "
        "consists only of non-prose content such as a URL, a number, or bare identifiers.",
        default_judge_model(config),
    )
    return [
        wrap_scorer(
            Fluency(
                model=judge_model(config, config.scorers.fluency),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            applicable,
        )
    ]


def _build_guidelines_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build one `Guidelines` scorer per configured instance, if enabled."""
    guidelines_config = config.scorers.guidelines
    if not guidelines_config.enabled:
        return []
    if not guidelines_config.instances:
        raise ValueError("The `guidelines` scorer is enabled but has no instances.")
    return [
        wrap_scorer(
            Guidelines(
                name=instance.name,
                guidelines=instance.guidelines,
                model=judge_model(config, guidelines_config),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            always_applicable,
        )
        for instance in guidelines_config.instances
    ]


def _build_relevance_to_query_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `relevance_to_query` scorer(s), if enabled."""
    if not config.scorers.relevance_to_query.enabled:
        return []
    return [
        wrap_scorer(
            RelevanceToQuery(
                model=judge_model(config, config.scorers.relevance_to_query),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            always_applicable,
        )
    ]


def _build_source_document_groundedness_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `source_document_groundedness` scorer(s), if enabled.

    Judges the response against the record's `source_documents` expectation: every claim in
    the response must be supported by the provided documents.
    """
    scorer_config = config.scorers.source_document_groundedness
    if not scorer_config.enabled:
        return []
    question = (
        "Is the response consistent with the provided source documents, containing no factual "
        "claim that contradicts them? Answer no if any claim in the response contradicts a fact "
        "stated in the source documents."
    )

    def context(ctx: JudgeContext) -> dict[str, str]:
        return {
            "source_documents": "\n\n".join(get_field_list(ctx.expectations, "source_documents")),
            "response": ctx.response,
        }

    return [
        wrap_scorer(
            custom_judge_scorer(
                name="source_document_groundedness",
                description="Scores whether the response contradicts the record's source documents.",
                question=question,
                context_builder=context,
                model=judge_model(config, scorer_config),
            ),
            any_expectation("source_documents"),
        )
    ]


def _build_retrieval_groundedness_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `retrieval_groundedness` scorer(s), if enabled."""
    if not config.scorers.retrieval_groundedness.enabled:
        return []
    return [
        wrap_scorer(
            RetrievalGroundedness(
                model=judge_model(config, config.scorers.retrieval_groundedness),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            requires_retriever,
        )
    ]


def _build_retrieval_relevance_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `retrieval_relevance` scorer(s), if enabled."""
    if not config.scorers.retrieval_relevance.enabled:
        return []
    return [
        wrap_scorer(
            RetrievalRelevance(
                model=judge_model(config, config.scorers.retrieval_relevance),
                inference_params=config.scorers.retrieval_relevance.inference_params,
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            requires_retriever,
        )
    ]


def _build_retrieval_sufficiency_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `retrieval_sufficiency` scorer(s), if enabled."""
    if not config.scorers.retrieval_sufficiency.enabled:
        return []
    return [
        wrap_scorer(
            RetrievalSufficiency(
                model=judge_model(config, config.scorers.retrieval_sufficiency),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            requires_retriever,
        )
    ]


def _build_safety_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `safety` scorer(s), if enabled."""
    if not config.scorers.safety.enabled:
        return []
    return [
        wrap_scorer(
            Safety(
                model=judge_model(config, config.scorers.safety),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            always_applicable,
        )
    ]


def _build_summarization_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `summarization` scorer(s), if enabled.

    The built-in scorer scores the response as a summary of the request's source content, which
    only applies when the record provides the content to summarize in the request itself;
    whether the response is a good summary is left to the scorer.
    """
    if not config.scorers.summarization.enabled:
        return []
    applicable = judge_applicable(
        "Does the user request ask the agent to summarize or condense source content provided "
        "in the request itself (e.g. a quoted passage, note or document given in the message)? "
        "Answer no if the request is a question or a lookup where the agent must find the "
        "content (e.g. search the web or fetch a page), or if the request does not provide the "
        "content to be summarized.",
        default_judge_model(config),
    )
    return [
        wrap_scorer(
            Summarization(
                model=judge_model(config, config.scorers.summarization),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            applicable,
        )
    ]


def _build_task_success_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `task_success` scorer(s), if enabled. No judge model is needed.

    Scores 1.0 when the evaluation task (the agent run) produced an output and 0.0 when it
    failed; it is the only scorer that runs on a failed task run, so its mean is the task
    success rate.
    """
    if not config.scorers.task_success.enabled:
        return []

    @scorer(
        name="task_success",
        description="Scores 1.0 when the evaluation task produced an output, 0.0 when it failed.",
        timeout=SCORER_TIMEOUT_SECONDS,
    )
    def task_success(_inputs=None, outputs=None, _expectations=None, _trace=None):
        return 1.0 if outputs is not None else 0.0

    return [task_success]


def _build_tool_call_correctness_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `tool_call_correctness` scorer(s), if enabled."""
    if not config.scorers.tool_call_correctness.enabled:
        return []
    return [
        wrap_scorer(
            ToolCallCorrectness(
                model=judge_model(config, config.scorers.tool_call_correctness),
                should_exact_match=config.scorers.tool_call_correctness.should_exact_match,
                should_consider_ordering=config.scorers.tool_call_correctness.should_consider_ordering,
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            always_applicable,
        )
    ]


def _build_tool_call_efficiency_scorers(config: MlflowEvaluationConfig) -> list[Scorer]:
    """Build the `tool_call_efficiency` scorer(s), if enabled."""
    if not config.scorers.tool_call_efficiency.enabled:
        return []
    return [
        wrap_scorer(
            ToolCallEfficiency(
                model=judge_model(config, config.scorers.tool_call_efficiency),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            always_applicable,
        )
    ]


# The scorers builder per scorer type, referenced by name. Keep these in alphabetical order.
_SCORERS_BUILDERS: dict[ScorerType, ScorersBuilder] = {
    ScorerType.COMPLETENESS: _build_completeness_scorers,
    ScorerType.CONVERSATION_EXPECTED_FACTS: build_conversation_expected_facts_scorers,
    ScorerType.CONVERSATION_GUIDELINES: build_conversation_guidelines_scorers,
    ScorerType.CORRECTNESS: _build_correctness_scorers,
    ScorerType.EQUIVALENCE: _build_equivalence_scorers,
    ScorerType.EXPECTATIONS_GUIDELINES: _build_expectations_guidelines_scorers,
    ScorerType.FLUENCY: _build_fluency_scorers,
    ScorerType.GUIDELINES: _build_guidelines_scorers,
    ScorerType.RELEVANCE_TO_QUERY: _build_relevance_to_query_scorers,
    ScorerType.RETRIEVAL_GROUNDEDNESS: _build_retrieval_groundedness_scorers,
    ScorerType.RETRIEVAL_RELEVANCE: _build_retrieval_relevance_scorers,
    ScorerType.RETRIEVAL_SUFFICIENCY: _build_retrieval_sufficiency_scorers,
    ScorerType.SAFETY: _build_safety_scorers,
    ScorerType.SOURCE_DOCUMENT_GROUNDEDNESS: _build_source_document_groundedness_scorers,
    ScorerType.SUMMARIZATION: _build_summarization_scorers,
    ScorerType.TASK_SUCCESS: _build_task_success_scorers,
    ScorerType.TOOL_CALL_CORRECTNESS: _build_tool_call_correctness_scorers,
    ScorerType.TOOL_CALL_EFFICIENCY: _build_tool_call_efficiency_scorers,
}


# Adding a scorer type without a builder (or vice versa) would silently break the enumeration
# in build_scorers_list.
if set(_SCORERS_BUILDERS) != set(ScorerType):
    raise ValueError("_SCORERS_BUILDERS must have exactly one builder per ScorerType.")


def _build_filtered_scorers_list(
    config: MlflowEvaluationConfig,
    scorer_filters: Sequence[str],
    scorer_types: Sequence[Enum],
    builders: Mapping[Any, ScorersBuilder],
    label: str,
) -> list[Scorer]:
    """Build the scorers of ``scorer_types`` enabled in the config and matching the filters.

    The filters are fnmatch glob patterns against the scorer names (the config keys), so a
    filtered run never constructs the skipped scorers' judge clients. ``label`` names the
    scorer family in the filter messages (e.g. "scorer" or "session scorer").
    """
    selected = [
        scorer_type
        for scorer_type in scorer_types
        if not scorer_filters or matches_any_pattern(scorer_type.value, scorer_filters)
    ]
    if scorer_filters and not selected:
        raise ValueError(
            f"No {label} matches the scorer filter(s): {', '.join(scorer_filters)}. "
            f"Available names: {format_record_list([scorer_type.value for scorer_type in scorer_types])}."
        )
    if len(selected) < len(scorer_types):
        logger.info(
            "%s filter(s) %s selected scorers: %s.",
            label.capitalize(),
            list(scorer_filters),
            ", ".join(scorer_type.value for scorer_type in selected),
        )
    scorers: list[Scorer] = []
    for scorer_type in selected:
        scorers.extend(builders[scorer_type](config))
    if not scorers:
        if scorer_filters:
            raise ValueError(
                f"The {label}(s) {', '.join(scorer_type.value for scorer_type in selected)} "
                "selected by the filters are disabled in the evaluation config."
            )
        raise ValueError(f"No {label}s are enabled in the evaluation config.")
    return scorers


def build_scorers_list(config: MlflowEvaluationConfig, scorer_filters: Sequence[str] = ()) -> list[Scorer]:
    """Build the scorers enabled in the config and matching the filters, if any."""
    return _build_filtered_scorers_list(config, scorer_filters, tuple(ScorerType), _SCORERS_BUILDERS, "scorer")
