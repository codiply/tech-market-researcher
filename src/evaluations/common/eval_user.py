"""Per-record evaluation user identity shared by the evaluation platforms.

Every evaluation record runs as its own unique user so records and runs never contaminate
each other's memory. The user id encodes the record's unique id and a per-process run id:
``{EVALS_USER_ID_PREFIX}-{sanitized_unique_id}-{run_id}``. The run id is generated once by
the evals entry point and propagated through the harness, so every run's users are distinct
and previous runs' memory is invisible without any cleanup.
"""

import re

from evaluations.common.constants import EVALS_USER_ID_PREFIX

# Characters allowed in a user id besides a leading letter: alphanumerics, underscore, hyphen.
# Anything else in the record's unique id (e.g. the "/" separators) is replaced by a hyphen.
_USER_ID_ALLOWED_RE = re.compile(r"[^A-Za-z0-9_-]")


def build_eval_user_id(unique_id: str, run_id: str) -> str:
    """Build the evaluation user id for a record, derived from its unique id and the run id.

    The run id is generated once per evals process by the entry point and passed down, so
    every record's eval user id carries it and two runs never share a user; the id makes each
    record identifiable, while the run id keeps previous runs' memory out of reach.
    """
    sanitized = _USER_ID_ALLOWED_RE.sub("-", unique_id)
    return f"{EVALS_USER_ID_PREFIX}-{sanitized}-{run_id}"
