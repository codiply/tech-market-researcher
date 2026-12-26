"""Evaluation-wide constants."""

from enum import Enum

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


class EvalsPlatform(str, Enum):
    """Supported evaluation platforms."""

    PHOENIX = "phoenix"
    MLFLOW = "mlflow"


DEFAULT_EVALS_PLATFORM = EvalsPlatform.MLFLOW
