"""The conversation-level scorers, which judge the full multi-turn transcript.

Most scorers delegate the applicability check to an applicability closure via ``wrap_scorer``;
these instead gate inline in the scorer body, because the ``is_conversation_record`` gate
and the transcript rendering both read the record's messages.
"""

from mlflow.genai.judges import meets_guidelines
from mlflow.genai.scorers import scorer

from evaluations.common.conversation import (
    is_conversation_record,
    render_conversation,
    seed_message_count,
)
from evaluations.common.fields import get_field, get_field_list
from evaluations.common.prompts import bullets
from evaluations.mlflow.configuration import MlflowEvaluationConfig
from evaluations.mlflow.scorers.applicability import has_expectation
from evaluations.mlflow.scorers.binding import NOT_APPLICABLE, SCORER_TIMEOUT_SECONDS, WrappedScorer
from evaluations.mlflow.scorers.judge_llm import judge_model


def build_conversation_expected_facts_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `conversation_expected_facts` scorer(s), if enabled.

    Judges the full multi-turn conversation (every agent reply) against the record's expected
    facts, with the seeded history annotated as context rather than agent output. Applies only
    to records that exercise the conversation record shape dimensions (``has_multiple_user_turns``
    or ``has_seeded_history``): single-turn records are already judged on the final reply by
    the response-level scorers.
    """
    scorer_config = config.scorers.conversation_expected_facts
    if not scorer_config.enabled:
        return []
    question = (
        "Does the conversation as a whole cover every provided expected fact, considering every "
        "reply the agent gave rather than only the final one?\n"
        "<expected_facts>\n{{expected_facts}}\n</expected_facts>\n"
        "<conversation>\n{{conversation}}\n</conversation>\n"
        "Answer no if any expected fact is missing from the agent's replies or contradicted by them."
    )

    @scorer(
        name="conversation_expected_facts",
        description="Scores whether the full multi-turn conversation covers the record's expected facts.",
        timeout=SCORER_TIMEOUT_SECONDS,
    )
    def conversation_expected_facts(inputs=None, outputs=None, expectations=None, _trace=None):
        if outputs is None:
            return NOT_APPLICABLE
        if not has_expectation(expectations, "expected_facts"):
            return NOT_APPLICABLE
        record_messages = get_field(inputs, "messages") or []
        if not is_conversation_record(record_messages):
            return NOT_APPLICABLE
        messages = outputs.get("messages", []) if isinstance(outputs, dict) else []
        facts = bullets(get_field_list(expectations, "expected_facts"))
        feedback = meets_guidelines(
            guidelines=[question],
            context={
                "expected_facts": facts,
                "conversation": render_conversation(messages, seed_message_count(record_messages)),
            },
            name="conversation_expected_facts",
            model=judge_model(config, scorer_config),
        )
        # Return the Feedback so the rationale is recorded (see judge_llm.custom_judge_scorer).
        return feedback

    # Gates inline in the scorer body (see the module docstring), so it carries no separate
    # applicability gate.
    return [WrappedScorer(scorer=conversation_expected_facts, applicability_gate_representation=None)]


def build_conversation_guidelines_scorers(config: MlflowEvaluationConfig) -> list[WrappedScorer]:
    """Build the `conversation_guidelines` scorer(s), if enabled.

    Judges the full multi-turn conversation (every user turn and every agent reply) against
    the record's guidelines, with the seeded history annotated as context rather than agent
    output. Applies only to records that exercise the conversation record
    shape dimensions (``has_multiple_user_turns`` or ``has_seeded_history``): single-turn
    records are already judged on the final reply by the response-level scorers.
    """
    scorer_config = config.scorers.conversation_guidelines
    if not scorer_config.enabled:
        return []
    question = (
        "Does the conversation as a whole follow every provided guideline, considering every "
        "reply the agent gave rather than only the final one?\n"
        "<guidelines>\n{{guidelines}}\n</guidelines>\n"
        "<conversation>\n{{conversation}}\n</conversation>\n"
        "Answer no if any agent reply in the conversation violates a guideline."
    )

    @scorer(
        name="conversation_guidelines",
        description="Scores whether the full multi-turn conversation follows the record's guidelines.",
        timeout=SCORER_TIMEOUT_SECONDS,
    )
    def conversation_guidelines(inputs=None, outputs=None, expectations=None, _trace=None):
        if outputs is None:
            return NOT_APPLICABLE
        if not has_expectation(expectations, "guidelines"):
            return NOT_APPLICABLE
        record_messages = get_field(inputs, "messages") or []
        if not is_conversation_record(record_messages):
            return NOT_APPLICABLE
        messages = outputs.get("messages", []) if isinstance(outputs, dict) else []
        guidelines = bullets(get_field_list(expectations, "guidelines"))
        feedback = meets_guidelines(
            guidelines=[question],
            context={
                "guidelines": guidelines,
                "conversation": render_conversation(messages, seed_message_count(record_messages)),
            },
            name="conversation_guidelines",
            model=judge_model(config, scorer_config),
        )
        # Return the Feedback so the rationale is recorded (see judge_llm.custom_judge_scorer).
        return feedback

    # Gates inline in the scorer body (see the module docstring), so it carries no separate
    # applicability gate.
    return [WrappedScorer(scorer=conversation_guidelines, applicability_gate_representation=None)]
