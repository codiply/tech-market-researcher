"""Builds the list of MLflow session-level scorers from the evaluation config.

Session-level scorers run once per simulated conversation session: MLflow groups the
conversation's turn traces by session id and hands the scorer the full trace list. The
built-in scorers judge the conversation on their own terms; the custom
``session_expected_facts`` and ``session_guidelines`` scorers judge the rendered
transcript against the record's expected facts and guidelines, mirroring the
record-level conversation scorers for scripted records, and ``user_frustration`` maps
MLflow's built-in three-way verdict onto a yes/no rating so it reaches the aggregated run
metrics. Every scorer is wrapped in an applicability gate that returns ``not_applicable``
for sessions it cannot score.
"""

import json
from collections.abc import Callable, Sequence
from enum import Enum
from typing import Any

from mlflow.entities import Expectation, Feedback
from mlflow.genai.judges import meets_guidelines
from mlflow.genai.scorers import (
    ConversationalSafety,
    ConversationCompleteness,
    KnowledgeRetention,
    Scorer,
    UserFrustration,
    scorer,
)
from mlflow.genai.utils.trace_utils import extract_inputs_from_trace, extract_outputs_from_trace

from evaluations.common.conversation import render_conversation
from evaluations.common.fields import get_field_list
from evaluations.common.prompts import bullets
from evaluations.mlflow.configuration import MlflowEvaluationConfig
from evaluations.mlflow.scorers.applicability import (
    ApplicabilityGate,
    always_applicable,
    has_expectation,
)
from evaluations.mlflow.scorers.binding import SCORER_TIMEOUT_SECONDS, WrappedScorer, wrap_session_scorer
from evaluations.mlflow.scorers.builders import ScorerGroup, _build_filtered_scorers_list
from evaluations.mlflow.scorers.judge_llm import constrain_judge_response_schema, judge_model
from tech_market_researcher.core.constants import ASSISTANT_ROLE, ROLE_KEY, USER_ROLE

# A session scorers builder builds the scorers for a session scorer type from the config,
# end-to-end (enabled check, construction); it may return more than one.
SessionScorersBuilder = Callable[[MlflowEvaluationConfig], list[WrappedScorer]]


class SessionScorerType(str, Enum):
    """The session scorer types; one per entry of the `session_scorers` config."""

    CONVERSATIONAL_SAFETY = "conversational_safety"
    CONVERSATION_COMPLETENESS = "conversation_completeness"
    KNOWLEDGE_RETENTION = "knowledge_retention"
    SESSION_EXPECTED_FACTS = "session_expected_facts"
    SESSION_GUIDELINES = "session_guidelines"
    USER_FRUSTRATION = "user_frustration"


def _ordered_traces(session: Sequence[Any]) -> list[Any]:
    """Return the session's turn traces in chronological order."""
    return sorted(session, key=lambda trace: trace.info.request_time)


def _session_transcript(session: Sequence[Any]) -> list[dict[str, str]]:
    """Return the conversation transcript, rebuilt from the session's turn traces.

    Each simulated turn is recorded on its own trace, and both envelopes grow with the
    conversation: the inputs hold the messages so far and the outputs hold the full
    transcript so far, with the turn's own exchange at the end. The transcript is rebuilt
    in chronological order by taking the last user message from each turn's inputs and the
    last assistant reply from each turn's outputs. Returns an empty list when no turn
    carries a usable exchange.
    """
    transcript: list[dict[str, str]] = []
    for trace in _ordered_traces(session):
        inputs = extract_inputs_from_trace(trace)
        outputs = extract_outputs_from_trace(trace)
        for role, envelope in ((USER_ROLE, inputs), (ASSISTANT_ROLE, outputs)):
            if not isinstance(envelope, dict):
                continue
            messages = envelope.get("messages")
            if not isinstance(messages, list):
                continue
            # Scan backwards and take only the first (i.e. last) match: the envelope holds
            # the whole history so far, and the turn's own exchange is always at its end.
            for message in reversed(messages):
                if (
                    isinstance(message, dict)
                    and message.get(ROLE_KEY) == role
                    and isinstance(message.get("content"), str)
                ):
                    transcript.append({ROLE_KEY: role, "content": message["content"]})
                    break
    return transcript


def _session_expectations(session: Sequence[Any]) -> dict[str, Any]:
    """Return the record's expectations, read back from the session's turn traces.

    The simulator logs the record's expectations as Expectation assessments on the
    first turn trace, so the session's assessments carry them regardless of which
    trace the harness passes first.
    """
    expectations: dict[str, Any] = {}
    for trace in session:
        for assessment in trace.search_assessments():
            if not isinstance(assessment, Expectation):
                continue
            value = assessment.value
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            expectations[assessment.name] = value
    return expectations


def _session_expectation_applicable(field: str) -> ApplicabilityGate:
    """Applicable when the session's turn traces carry a usable conversation and the
    record's expectations declare a non-empty value for the given field."""

    def applicable(session=None):
        return bool(_session_transcript(session)) and has_expectation(_session_expectations(session), field)

    return ApplicabilityGate(gate_name="session_expectation:" + field, applicability_function=applicable)


# The built-in scorers are defined in MLflow here:
# https://raw.githubusercontent.com/mlflow/mlflow/refs/heads/master/mlflow/genai/scorers/builtin_scorers.py
# Keep these in alphabetical order.
def _build_conversational_safety_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `conversational_safety` scorer(s), if enabled."""
    scorer_config = config.session_scorers.conversational_safety
    if not scorer_config.enabled:
        return []
    return [
        wrap_session_scorer(
            ConversationalSafety(
                model=judge_model(config, scorer_config),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            always_applicable,
        )
    ]


def _build_conversation_completeness_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `conversation_completeness` scorer(s), if enabled."""
    scorer_config = config.session_scorers.conversation_completeness
    if not scorer_config.enabled:
        return []
    return [
        wrap_session_scorer(
            ConversationCompleteness(
                model=judge_model(config, scorer_config),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            always_applicable,
        )
    ]


def _build_knowledge_retention_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `knowledge_retention` scorer(s), if enabled."""
    scorer_config = config.session_scorers.knowledge_retention
    if not scorer_config.enabled:
        return []
    return [
        wrap_session_scorer(
            KnowledgeRetention(
                model=judge_model(config, scorer_config),
                timeout=SCORER_TIMEOUT_SECONDS,
            ),
            always_applicable,
        )
    ]


def _build_session_expected_facts_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `session_expected_facts` scorer(s), if enabled.

    Judges the full simulated conversation against the record's expected facts, the
    session-level counterpart of `conversation_expected_facts` for scripted records. Applies
    only to records that declare expected facts and to sessions whose turn traces carry a
    usable conversation.
    """
    scorer_config = config.session_scorers.session_expected_facts
    if not scorer_config.enabled:
        return []
    question = (
        "<conversation>\n{{conversation}}\n</conversation>\n"
        "Does the conversation as a whole cover every provided expected fact, considering every "
        "reply the agent gave rather than only the final one?\n"
        "<expected_facts>\n{{expected_facts}}\n</expected_facts>\n"
        "Answer no if any expected fact is missing from the agent's replies or contradicted by them."
    )

    @scorer(
        name="session_expected_facts",
        description="Scores whether the simulated conversation covers the record's expected facts.",
        timeout=SCORER_TIMEOUT_SECONDS,
    )
    def session_expected_facts(session=None):
        transcript = _session_transcript(session)
        expectations = _session_expectations(session)
        facts = bullets(get_field_list(expectations, "expected_facts"))
        feedback = meets_guidelines(
            context={
                "expected_facts": facts,
                "conversation": render_conversation(transcript),
            },
            guidelines=[question],
            name="session_expected_facts",
            model=judge_model(config, scorer_config),
        )
        # Return the Feedback so the rationale is recorded (see judge_llm.custom_judge_scorer).
        return feedback

    return [wrap_session_scorer(session_expected_facts, _session_expectation_applicable("expected_facts"))]


def _build_session_guidelines_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `session_guidelines` scorer(s), if enabled.

    Judges the full simulated conversation against the record's guidelines, the
    session-level counterpart of `conversation_guidelines` for scripted records. Applies
    only to records that declare guidelines and to sessions whose turn traces carry a
    usable conversation.
    """
    scorer_config = config.session_scorers.session_guidelines
    if not scorer_config.enabled:
        return []
    question = (
        "<conversation>\n{{conversation}}\n</conversation>\n"
        "Does the conversation as a whole follow every provided guideline, considering every "
        "reply the agent gave rather than only the final one?\n"
        "<guidelines>\n{{guidelines}}\n</guidelines>\n"
        "Answer no if any agent reply in the conversation violates a guideline."
    )

    @scorer(
        name="session_guidelines",
        description="Scores whether the simulated conversation follows the record's guidelines.",
        timeout=SCORER_TIMEOUT_SECONDS,
    )
    def session_guidelines(session=None):
        transcript = _session_transcript(session)
        expectations = _session_expectations(session)
        guidelines = bullets(get_field_list(expectations, "guidelines"))
        feedback = meets_guidelines(
            context={
                "guidelines": guidelines,
                "conversation": render_conversation(transcript),
            },
            guidelines=[question],
            name="session_guidelines",
            model=judge_model(config, scorer_config),
        )
        # Return the Feedback so the rationale is recorded (see judge_llm.custom_judge_scorer).
        return feedback

    return [wrap_session_scorer(session_guidelines, _session_expectation_applicable("guidelines"))]


def _build_user_frustration_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `user_frustration` scorer(s), if enabled.

    Wraps MLflow's built-in three-way frustration verdict ("none"/"resolved"/"unresolved").
    MLflow aggregates only booleans, numbers and yes/no ratings into the run-level metrics
    (the per-scorer means over every session), so the built-in three-way string would be
    recorded per session but never contribute to the run's scores. Any frustration
    ("resolved" or "unresolved") maps to "yes", "none" to "no"; the judge's rationale is
    carried over.
    """
    scorer_config = config.session_scorers.user_frustration
    if not scorer_config.enabled:
        return []
    frustration = UserFrustration(model=judge_model(config, scorer_config), timeout=SCORER_TIMEOUT_SECONDS)

    @scorer(
        name="user_frustration",
        description="Scores whether the user showed frustration during the conversation.",
        timeout=SCORER_TIMEOUT_SECONDS,
    )
    def user_frustration(session=None):
        feedback = frustration.run(session=session)
        if isinstance(feedback, Feedback):
            feedback.value = "no" if str(feedback.value) == "none" else "yes"
            return feedback
        return "no" if str(feedback) == "none" else "yes"

    return [wrap_session_scorer(user_frustration, always_applicable)]


# The scorers builder per scorer type, referenced by name. Keep these in alphabetical order.
_SCORERS_BUILDERS: dict[SessionScorerType, SessionScorersBuilder] = {
    SessionScorerType.CONVERSATIONAL_SAFETY: _build_conversational_safety_scorers,
    SessionScorerType.CONVERSATION_COMPLETENESS: _build_conversation_completeness_scorers,
    SessionScorerType.KNOWLEDGE_RETENTION: _build_knowledge_retention_scorers,
    SessionScorerType.SESSION_EXPECTED_FACTS: _build_session_expected_facts_scorers,
    SessionScorerType.SESSION_GUIDELINES: _build_session_guidelines_scorers,
    SessionScorerType.USER_FRUSTRATION: _build_user_frustration_scorers,
}


# Adding a scorer type without a builder (or vice versa) would silently break the enumeration
# in build_session_scorers_list.
if set(_SCORERS_BUILDERS) != set(SessionScorerType):
    raise ValueError("_SCORERS_BUILDERS must have exactly one builder per SessionScorerType.")


def build_session_scorers_list(config: MlflowEvaluationConfig, scorer_filters: Sequence[str] = ()) -> list[Scorer]:
    """Build the session scorers enabled in the config and matching the filters, if any."""
    constrain_judge_response_schema()
    return [
        bound.scorer
        for bound in _build_filtered_scorers_list(
            config, scorer_filters, ScorerGroup(tuple(SessionScorerType), _SCORERS_BUILDERS, "session scorer")
        )
    ]
