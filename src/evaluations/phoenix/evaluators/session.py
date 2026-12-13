"""Builds the list of Phoenix session-level evaluators from the evaluation config.

Session-level evaluators judge each simulated conversation as a whole: a goal-based example's
task output holds the full simulated transcript, which these evaluators read through the same
extractors as the record-level conversation evaluators. Phoenix has no built-in session
evaluators, so the judges are custom prompts mirroring MLflow's session scorers
(``conversational_safety``, ``knowledge_retention``, ``session_expected_facts``,
``session_guidelines``, ``user_frustration``); ``conversation_completeness`` reuses Phoenix's
built-in CompletenessEvaluator. Every evaluator is gated to goal-based examples only: the
record-level evaluators are gated to scripted examples only, so the two families never mix.
"""

from collections.abc import Sequence
from enum import Enum

from phoenix.client.resources.experiments.types import Evaluator as ClientEvaluator
from phoenix.evals.metrics import CompletenessEvaluator

from evaluations.phoenix.configuration import PhoenixEvaluationConfig
from evaluations.phoenix.evaluators.applicability import (
    ApplicabilityFunction,
    all_applicable,
    any_expected_field,
    any_metadata_field,
    is_goal_example,
)
from evaluations.phoenix.evaluators.binding import EvaluatorBuilder, bind_evaluator, custom_evaluator
from evaluations.phoenix.evaluators.builders import build_filtered_evaluators_list
from evaluations.phoenix.evaluators.extractors import conversation, expected_facts, guidelines
from evaluations.phoenix.evaluators.judge_llm import judge_llm
from evaluations.phoenix.evaluators.prompts import (
    SESSION_CONVERSATIONAL_SAFETY_PROMPT,
    SESSION_EXPECTED_FACTS_PROMPT,
    SESSION_GUIDELINES_PROMPT,
    SESSION_KNOWLEDGE_RETENTION_PROMPT,
    SESSION_USER_FRUSTRATION_PROMPT,
)


class _ConversationCompletenessEvaluator(CompletenessEvaluator):
    """Phoenix's `CompletenessEvaluator` under the session evaluator's name.

    The built-in's name (`completeness`) collides with the record-level evaluator's: the
    experiment registry keys evaluators by name, so a same-named pair would silently drop one.
    """

    NAME = "conversation_completeness"


def _build_conversational_safety_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `conversational_safety` evaluator(s), if enabled."""
    if not config.session_evaluators.conversational_safety.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "conversational_safety",
        SESSION_CONVERSATIONAL_SAFETY_PROMPT,
        {"safe": 1.0, "unsafe": 0.0},
        config.session_evaluators.conversational_safety,
    )
    return [bind_evaluator(evaluator, {"conversation": conversation}, is_goal_example())]


def _build_conversation_completeness_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `conversation_completeness` evaluator(s), if enabled."""
    if not config.session_evaluators.conversation_completeness.enabled:
        return []
    evaluator = _ConversationCompletenessEvaluator(
        llm=judge_llm(config, config.session_evaluators.conversation_completeness)
    )
    return [bind_evaluator(evaluator, {"conversation": conversation}, is_goal_example())]


def _build_knowledge_retention_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `knowledge_retention` evaluator(s), if enabled."""
    if not config.session_evaluators.knowledge_retention.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "knowledge_retention",
        SESSION_KNOWLEDGE_RETENTION_PROMPT,
        {"retained": 1.0, "not_retained": 0.0},
        config.session_evaluators.knowledge_retention,
    )
    return [bind_evaluator(evaluator, {"conversation": conversation}, is_goal_example())]


def _build_session_expected_facts_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `session_expected_facts` evaluator(s), if enabled.

    The session-level counterpart of the record-level `conversation_expected_facts`: judges the
    whole simulated conversation against the example's expected facts.
    """
    if not config.session_evaluators.session_expected_facts.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "session_expected_facts",
        SESSION_EXPECTED_FACTS_PROMPT,
        {"covered": 1.0, "not_covered": 0.0},
        config.session_evaluators.session_expected_facts,
    )
    return [
        bind_evaluator(
            evaluator,
            {"expected_facts": expected_facts, "conversation": conversation},
            all_applicable(is_goal_example(), any_expected_field("expected_facts")),
        )
    ]


def _build_session_guidelines_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `session_guidelines` evaluator(s), if enabled.

    The session-level counterpart of the record-level `guidelines` evaluator: judges the whole
    simulated conversation against the example's guidelines.
    """
    if not config.session_evaluators.session_guidelines.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "session_guidelines",
        SESSION_GUIDELINES_PROMPT,
        {"followed": 1.0, "not_followed": 0.0},
        config.session_evaluators.session_guidelines,
    )
    return [
        bind_evaluator(
            evaluator,
            {"guidelines": guidelines, "conversation": conversation},
            all_applicable(is_goal_example(), any_metadata_field("guidelines")),
        )
    ]


def _build_user_frustration_evaluators(config: PhoenixEvaluationConfig) -> list[ClientEvaluator]:
    """Build the `user_frustration` evaluator(s), if enabled.

    Grades the user's frustration across the whole simulated conversation; Phoenix's built-in
    `user_friction` grades a single user turn instead, so it cannot cover simulated sessions.
    """
    if not config.session_evaluators.user_frustration.enabled:
        return []
    evaluator = custom_evaluator(
        config,
        "user_frustration",
        SESSION_USER_FRUSTRATION_PROMPT,
        {"none": 1.0, "resolved": 0.5, "unresolved": 0.0},
        config.session_evaluators.user_frustration,
    )
    return [bind_evaluator(evaluator, {"conversation": conversation}, is_goal_example())]


# pylint: disable=duplicate-code  # Mirrors the MLflow SessionScorerType: the two platforms list the same session scorers.
class SessionEvaluatorType(str, Enum):
    """The session evaluator types; one per entry of the `session_evaluators` config."""

    CONVERSATIONAL_SAFETY = "conversational_safety"
    CONVERSATION_COMPLETENESS = "conversation_completeness"
    KNOWLEDGE_RETENTION = "knowledge_retention"
    SESSION_EXPECTED_FACTS = "session_expected_facts"
    SESSION_GUIDELINES = "session_guidelines"
    USER_FRUSTRATION = "user_frustration"


# pylint: enable=duplicate-code


# The session evaluator builder per session evaluator type, referenced by name. Keep these in
# alphabetical order.
_SESSION_EVALUATOR_BUILDERS: dict[SessionEvaluatorType, EvaluatorBuilder] = {
    SessionEvaluatorType.CONVERSATIONAL_SAFETY: _build_conversational_safety_evaluators,
    SessionEvaluatorType.CONVERSATION_COMPLETENESS: _build_conversation_completeness_evaluators,
    SessionEvaluatorType.KNOWLEDGE_RETENTION: _build_knowledge_retention_evaluators,
    SessionEvaluatorType.SESSION_EXPECTED_FACTS: _build_session_expected_facts_evaluators,
    SessionEvaluatorType.SESSION_GUIDELINES: _build_session_guidelines_evaluators,
    SessionEvaluatorType.USER_FRUSTRATION: _build_user_frustration_evaluators,
}


# Adding a session evaluator type without a builder (or vice versa) would silently break the
# enumeration in build_session_evaluators_list.
if set(_SESSION_EVALUATOR_BUILDERS) != set(SessionEvaluatorType):
    raise ValueError("_SESSION_EVALUATOR_BUILDERS must have exactly one builder per SessionEvaluatorType.")


def build_session_evaluators_list(
    config: PhoenixEvaluationConfig, evaluator_filters: Sequence[str] = ()
) -> tuple[list[ClientEvaluator], dict[str, ApplicabilityFunction]]:
    """Build the session evaluators enabled in the config and matching the filters, if any.

    The filters are fnmatch glob patterns against the session evaluator names (the
    ``session_evaluators`` config keys), so a filtered run never constructs the skipped
    evaluators' judge LLMs.
    """
    return build_filtered_evaluators_list(
        config,
        evaluator_filters,
        tuple(SessionEvaluatorType),
        _SESSION_EVALUATOR_BUILDERS,
        "session evaluator",
    )
