"""Evaluation-wide constants."""

from enum import Enum

from tech_market_researcher.core.constants import BACKGROUND_PROCESS_MEMORY_CONSOLIDATION_ALL_USERS

DEFAULT_AGENT_CONFIG_NAME = "dev"
DEFAULT_EVALS_CONFIG_NAME = "main"

# The record input key that marks a goal-based example: the simulated user pursues this goal
# instead of a scripted ``messages`` conversation.
GOAL_INPUT_KEY = "goal"

EVALS_USER_ID = "evals"
EVALS_ENVIRONMENT = "evals"
# Names of the agent config mixins applied when running evals, from config/agent/mixins/. The
# shared evals mixin is always applied; the platform mixin adds the platform's own backend.
EVALS_AGENT_MIXIN = "evals"
EVALS_MLFLOW_AGENT_MIXIN = "evals-mlflow"
EVALS_PHOENIX_AGENT_MIXIN = "evals-phoenix"
EVALS_SESSION_ID_PREFIX = "eval-"
EVALS_RUN_NAME_PREFIX = "evals-"
# Prefix of the session ids the replay helper runs previous-conversation turns under, so the
# replay invocations are tagged apart from the evaluated conversation's traces.
EVALS_REPLAY_SESSION_ID_PREFIX = "replay-"
# Prefix of every evaluation's user id, before the record id and the run id.
EVALS_USER_ID_PREFIX = "evals"
# Background processes that eval records must not declare: they act on every user rather than the
# record's own eval user, so a record declaring one fails the run instead of touching memory
# beyond its isolation.
DISALLOWED_BACKGROUND_PROCESSES = frozenset({BACKGROUND_PROCESS_MEMORY_CONSOLIDATION_ALL_USERS})


class EvalsPlatform(str, Enum):
    """Supported evaluation platforms."""

    PHOENIX = "phoenix"
    MLFLOW = "mlflow"


DEFAULT_EVALS_PLATFORM = EvalsPlatform.MLFLOW
