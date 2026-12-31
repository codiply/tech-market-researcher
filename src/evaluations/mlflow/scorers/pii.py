"""The deterministic PII guardrail scorer.

Replaces MLflow's built-in ``PIIDetection``, whose phone patterns trade precision for recall
(see ``evaluations/common/pii.py`` for the full rationale): the shared tuned patterns keep the
built-in categories but only match structured identifiers, which keeps the guardrail useful on
technical content. The patterns are shared with the Phoenix platform's ``pii_detection`` code
evaluator so the two platforms cannot drift.
"""

import logging

from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer
from mlflow.genai.utils.trace_utils import parse_outputs_to_str

from evaluations.common.pii import detect_pii
from evaluations.mlflow.scorers.binding import SCORER_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)


@scorer(
    name="pii_detection",
    description="Detect common PII (email, phone, SSN, credit card, IP) in the output.",
    timeout=SCORER_TIMEOUT_SECONDS,
)
def pii_detection(_inputs=None, outputs=None, _expectations=None, _trace=None):
    """Answer ``no`` when the output contains PII (it fails the privacy check), else ``yes``."""
    outputs_str = parse_outputs_to_str(outputs)
    detected = detect_pii(outputs_str)
    if detected:
        # Log the categories only, never the matched text or the output itself.
        logger.info("PII detected in the output by category: %s.", ", ".join(detected))
        return Feedback(value="no", rationale=f"Detected PII: {', '.join(detected)}")
    return Feedback(value="yes", rationale="No PII detected")
