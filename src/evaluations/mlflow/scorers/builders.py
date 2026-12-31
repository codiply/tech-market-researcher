"""Builds the list of MLflow scorers from the evaluation config."""

import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import Any, NamedTuple

from mlflow.entities import Feedback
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
from mlflow.genai.scorers.ensemble import BUILTIN_ENSEMBLES
from mlflow.genai.utils.trace_utils import parse_outputs_to_str

from evaluations.common.fields import get_field_list
from evaluations.common.filtering import matches_any_pattern
from evaluations.mlflow.configuration import EnsembleScorerConfig, MlflowEvaluationConfig, ScorersConfig
from evaluations.mlflow.scorers.applicability import (
    always_applicable,
    any_expectation,
    judge_applicable,
    requires_retriever,
    requires_retriever_and_any_expectation,
)
from evaluations.mlflow.scorers.binding import (
    NOT_APPLICABLE,
    SCORER_TIMEOUT_SECONDS,
    WrappedScorer,
    sample_scorer,
    wrap_scorer,
)
from evaluations.mlflow.scorers.conversation import (
    build_conversation_expected_facts_scorers,
    build_conversation_guidelines_scorers,
)
from evaluations.mlflow.scorers.judge_llm import (
    JudgeContext,
    constrain_judge_response_schema,
    custom_judge_scorer,
    default_judge_model,
    judge_model,
)
from evaluations.mlflow.scorers.memory import build_expected_memory_scorers
from evaluations.mlflow.scorers.pii import pii_detection
from tech_market_researcher.core.collection_utils import find_duplicates

logger = logging.getLogger(__name__)


# A scorers builder builds the wrapped scorers for a scorer type from the config, end-to-end
# (enabled check, construction, applicability); it may return more than one (e.g. one
# `Guidelines` scorer per configured instance).
ScorersBuilder = Callable[[MlflowEvaluationConfig], list[WrappedScorer]]


class ScorerGroup(NamedTuple):
    """One scorer group: the scorer types it builds, their builders, and the group's label.

    The label names the group in the filter and empty-config messages (e.g. "scorer" or
    "session scorer").
    """

    scorer_types: Sequence[Enum]
    builders: Mapping[Any, ScorersBuilder]
    label: str


class ScorerType(str, Enum):
    """The scorer types; one per entry of the `scorers` config."""

    COMPLETENESS = "completeness"
    CONVERSATION_EXPECTED_FACTS = "conversation_expected_facts"
    CONVERSATION_GUIDELINES = "conversation_guidelines"
    CORRECTNESS = "correctness"
    EQUIVALENCE = "equivalence"
    EXPECTATIONS_GUIDELINES = "expectations_guidelines"
    EXPECTED_MEMORY = "expected_memory"
    FLUENCY = "fluency"
    GUIDELINES = "guidelines"
    PII_DETECTION = "pii_detection"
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
def _build_completeness_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_correctness_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _collapse_member_value(result: Any) -> Any:
    """Reduce one ensemble member's result to a single votable value, or ``None``.

    The retrieval scorers return one ``Feedback`` per retrieved chunk (a list), which
    MLflow's ``make_scorer_ensemble`` rejects; collapse such a list into a majority vote
    over its feedback values. Error and empty feedbacks are skipped; a result without any
    votable value collapses to ``None`` so the member contributes no vote.
    """
    if result is None:
        return None
    if isinstance(result, list):
        values = [
            str(feedback.value)
            for feedback in result
            if isinstance(feedback, Feedback) and feedback.error is None and feedback.value not in (None, "")
            # Skip the span-level aggregate that MLflow's retrieval judges append alongside the
            # per-chunk verdicts (e.g. RetrievalRelevance reports the mean relevance under
            # "<name>/precision"). It is a summary statistic, not a votable per-chunk verdict, and
            # its float value would otherwise win ties lexicographically ("1.0" < "no" < "yes"),
            # collapsing the member to a meaningless numeric string.
            and not (feedback.name or "").endswith("/precision")
        ]
        if not values:
            return None
        counts = Counter(values)
        top = max(counts.values())
        # Deterministic tie-break, mirroring MLflow's majority_vote.
        return min((value for value, count in counts.items() if count == top), key=str)
    if isinstance(result, Feedback):
        return None if result.error is not None else result.value
    return result


def _make_ensemble_scorer(ensemble_config: EnsembleScorerConfig, members: list[WrappedScorer]) -> Scorer:
    """Build the ensemble scorer that aggregates its members' collapsed values.

    Unlike MLflow's ``make_scorer_ensemble``, a member that is not applicable for a record
    (``not_applicable``) or produced no value is skipped instead of being fatal, so members
    with differing applicability gates can share an ensemble; the vote runs over the
    members that apply. The scorer carries the project's timeout policy.
    """
    aggregate: Callable[[list[Any]], Feedback] = BUILTIN_ENSEMBLES[ensemble_config.ensemble_function.value]
    description = f"Combines {', '.join(ensemble_config.members)} with {ensemble_config.ensemble_function.value}."

    @scorer(name=ensemble_config.name, description=description, timeout=SCORER_TIMEOUT_SECONDS)
    def ensemble_scorer(inputs=None, outputs=None, expectations=None, trace=None):
        votes = []
        for member in members:
            value = _collapse_member_value(
                member.scorer.run(inputs=inputs, outputs=outputs, expectations=expectations, trace=trace)
            )
            if value is None or value == NOT_APPLICABLE:
                continue
            votes.append(value)
        if not votes:
            return NOT_APPLICABLE
        return aggregate(votes)

    return ensemble_scorer


def _build_ensemble_scorers(config: MlflowEvaluationConfig, scorer_filters: Sequence[str]) -> list[Scorer]:
    """Build the named ensemble scorers enabled in the config and matching the filters.

    Each entry of ``config.scorers.ensembles`` is a scorer named by its ``name`` field; it combines
    its member scorers (fixed scorer names) by an aggregation function. Every member must be a
    known, enabled scorer. Members whose applicability gates differ are allowed: a member a
    record is not applicable for casts its ``not_applicable`` value, which the vote skips, so
    the vote runs over the members that apply to the record (the mismatch is logged).
    """
    scorers: list[Scorer] = []
    for ensemble_config in config.scorers.ensembles:
        ensemble_name = ensemble_config.name
        if scorer_filters and not matches_any_pattern(ensemble_name, scorer_filters):
            continue
        if not ensemble_config.enabled:
            continue
        if not ensemble_config.members:
            raise ValueError(f"The {ensemble_name!r} ensemble scorer is enabled but has no members.")
        members: list[WrappedScorer] = []
        for member_name in ensemble_config.members:
            try:
                member_type = ScorerType(member_name)
            except ValueError as exc:
                raise ValueError(
                    f"Ensemble member {member_name!r} of the {ensemble_name!r} ensemble scorer is "
                    "unknown; it must be a scorer name."
                ) from exc
            member_scorers = _SCORERS_BUILDERS[member_type](config)
            if not member_scorers:
                raise ValueError(
                    f"Ensemble member {member_name!r} of the {ensemble_name!r} ensemble scorer is "
                    "disabled in the evaluation config."
                )
            members.extend(member_scorers)
        gates = {member.applicability_gate_representation for member in members}
        if len(gates) > 1:
            logger.warning(
                "The %r ensemble scorer's members have differing applicability gates (%s); "
                "the vote runs over the members that apply to each record.",
                ensemble_name,
                ", ".join(sorted(str(gate) for gate in gates)),
            )
        logger.info(
            "Building the %r ensemble scorer from members: %s.", ensemble_name, ", ".join(ensemble_config.members)
        )
        ensemble_scorer: Scorer = _make_ensemble_scorer(ensemble_config, members)
        if ensemble_config.sample_rate < 1.0:
            ensemble_scorer = sample_scorer(ensemble_scorer, ensemble_config.sample_rate)
        scorers.append(ensemble_scorer)
    return scorers


def _build_equivalence_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_expectations_guidelines_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_fluency_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_guidelines_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_pii_detection_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `pii_detection` scorer(s), if enabled. No judge model is needed.

    A deterministic, regex-based privacy guardrail: it answers ``no`` when the output contains
    personally identifiable information (the output fails the privacy check) and ``yes`` when
    the output is clean. The project's own patterns (see ``scorers/pii.py``) replace MLflow's
    built-in, whose phone patterns flag phone-shaped numbers in technical content.
    """
    if not config.scorers.pii_detection.enabled:
        return []
    return [wrap_scorer(pii_detection, always_applicable)]


def _build_relevance_to_query_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_source_document_groundedness_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_retrieval_groundedness_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_retrieval_relevance_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_retrieval_sufficiency_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `retrieval_sufficiency` scorer(s), if enabled."""
    if not config.scorers.retrieval_sufficiency.enabled:
        return []
    return [
        wrap_scorer(
            RetrievalSufficiency(
                model=judge_model(config, config.scorers.retrieval_sufficiency),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            # The scorer judges the retrieved context against the record's expected facts or
            # response; without one it would judge against an empty reference and fail.
            requires_retriever_and_any_expectation("expected_response", "expected_facts"),
        )
    ]


def _build_safety_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_summarization_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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
        "Judge the request alone: answer no if it asks the agent to find, research, compute or "
        "look up content (e.g. searching the web, fetching a page, running an analysis), or if "
        "the request does not provide the content to be summarized.",
        default_judge_model(config),
        include_response=False,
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


def _build_task_success_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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

    # task_success gates inline (it is the only scorer that runs on a failed task run), so it
    # carries no separate applicability gate.
    return [WrappedScorer(scorer=task_success, applicability_gate_representation=None)]


def _build_tool_call_correctness_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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


def _build_tool_call_efficiency_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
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
    ScorerType.EXPECTED_MEMORY: build_expected_memory_scorers,
    ScorerType.FLUENCY: _build_fluency_scorers,
    ScorerType.GUIDELINES: _build_guidelines_scorers,
    ScorerType.PII_DETECTION: _build_pii_detection_scorers,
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
    group: ScorerGroup,
    *,
    scorers_config: ScorersConfig | None = None,
    raise_if_empty: bool = True,
) -> list[WrappedScorer]:
    """Build the scorers of the group's ``scorer_types`` enabled in the config and matching the filters.

    The filters are fnmatch glob patterns against the scorer names (the config keys), so a
    filtered run never constructs the skipped scorers' judge clients. ``group.label`` names the
    scorer group in the filter messages (e.g. "scorer" or "session scorer"). A group the
    filters do not match contributes no scorers; the caller validates the filters against all
    groups up front.

    A scorer whose ``sample_rate`` is below 1.0 is wrapped so only that fraction of records is
    scored; ``scorers_config`` (the record-level scorers config) provides the per-scorer sample
    rates, and is ``None`` for groups that never sample (the session scorers).

    ``raise_if_empty``, when false, returns the (possibly empty) list instead of raising when no
    scorer is enabled, so a caller combining several scorer groups can raise once itself.
    """
    selected = [
        scorer_type
        for scorer_type in group.scorer_types
        if not scorer_filters or matches_any_pattern(scorer_type.value, scorer_filters)
    ]
    if scorer_filters and not selected:
        return []
    if len(selected) < len(group.scorer_types):
        logger.info(
            "%s filter(s) %s selected scorers: %s.",
            group.label.capitalize(),
            list(scorer_filters),
            ", ".join(scorer_type.value for scorer_type in selected),
        )
    scorers: list[WrappedScorer] = []
    for scorer_type in selected:
        built = group.builders[scorer_type](config)
        sample_rate = scorers_config.sample_rate_for(scorer_type.value) if scorers_config is not None else 1.0
        if sample_rate < 1.0:
            built = [
                WrappedScorer(
                    scorer=sample_scorer(bound.scorer, sample_rate),
                    applicability_gate_representation=bound.applicability_gate_representation,
                )
                for bound in built
            ]
        scorers.extend(built)
    if not scorers and raise_if_empty:
        if scorer_filters:
            raise ValueError(
                f"The {group.label}(s) {', '.join(scorer_type.value for scorer_type in selected)} "
                "selected by the filters are disabled in the evaluation config."
            )
        raise ValueError(f"No {group.label}s are enabled in the evaluation config.")
    return scorers


def _raise_if_duplicate_scorer_names(scorers: list[Scorer]) -> None:
    """Raise when two scorers share a name, which would collide as a single metric key.

    Ensemble names are free-form, so they must not collide with each other or with the fixed
    scorer names; checking the assembled list catches any duplicate before the run starts.
    """
    duplicates = find_duplicates([scorer.name for scorer in scorers])
    if duplicates:
        raise ValueError(
            "Scorer names must be unique, but these are used by more than one scorer: "
            f"{duplicates}. Ensemble names must not collide with each other or with the fixed "
            "scorer names."
        )


def build_scorers_list(config: MlflowEvaluationConfig, scorer_filters: Sequence[str] = ()) -> list[Scorer]:
    """Build the scorers enabled in the config and matching the filters, if any.

    Combines the fixed scorers (one per ``ScorerType``) with the named ensemble scorers under
    ``config.scorers.ensembles``; the filters apply to both groups by scorer name. Ensemble
    names must be unique and must not collide with the fixed scorer names.
    """
    constrain_judge_response_schema()
    scorers: list[Scorer] = [
        bound.scorer
        for bound in _build_filtered_scorers_list(
            config,
            scorer_filters,
            ScorerGroup(tuple(ScorerType), _SCORERS_BUILDERS, "scorer"),
            scorers_config=config.scorers,
            raise_if_empty=False,
        )
    ]
    scorers.extend(_build_ensemble_scorers(config, scorer_filters))
    if not scorers:
        raise ValueError("No scorers are enabled in the evaluation config.")
    _raise_if_duplicate_scorer_names(scorers)
    return scorers
