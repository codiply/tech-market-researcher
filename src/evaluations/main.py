"""Run evaluations of the tech market researcher agent."""

from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()

# These imports must run after load_dotenv(): the agent talks to the MLflow
# AI Gateway and its clients read env vars at import time.
# pylint: disable=wrong-import-position
from evaluations.common.arguments import EvalsCommandLineArguments, get_args
from evaluations.common.cleanup import cleanup_evals_collections
from evaluations.common.constants import (
    EVALS_AGENT_MIXIN,
    EVALS_ENVIRONMENT,
    EVALS_MLFLOW_AGENT_MIXIN,
    EVALS_PHOENIX_AGENT_MIXIN,
    EvalsPlatform,
)
from evaluations.mlflow.configuration import load_config as load_mlflow_config
from evaluations.mlflow.evaluate import MlflowEvaluateParams, mlflow_evaluate
from evaluations.phoenix.configuration import load_config as load_phoenix_config
from evaluations.phoenix.evaluate import PhoenixEvaluateParams, phoenix_evaluate
from tech_market_researcher.core.configuration import ApplicationConfig

# pylint: enable=wrong-import-position


def _update_config(config: ApplicationConfig) -> None:
    """Apply evals-specific mutations to the agent config in place."""
    # Evals run as their own environment so their traces can be told apart.
    config.environment = EVALS_ENVIRONMENT


def main() -> None:
    """Entry point for the evaluations CLI."""
    eval_args = get_args(EvalsCommandLineArguments)
    # One run id per process, generated here and propagated through the harness and the
    # cleanup: every eval user id and run name carries it, so runs never share memory.
    run_id = uuid4().hex[:8]
    # The agent is created by the platform runner, on the event loop it runs the agent on.
    agent_args = eval_args.as_agent_args()
    # The shared evals mixin is injected into the agent config loader so eval runs write their
    # logs to a separate directory from regular agent runs; the per-platform mixin, applied on
    # top of it, gives each platform its own agent backend.
    agent_args.extra_mixins = [*agent_args.extra_mixins, EVALS_AGENT_MIXIN]
    try:
        if eval_args.platform == EvalsPlatform.MLFLOW:
            agent_args.extra_mixins = [*agent_args.extra_mixins, EVALS_MLFLOW_AGENT_MIXIN]
            mlflow_config = load_mlflow_config(eval_args.evals_config_name, eval_args.extra_mixins_evals)
            mlflow_evaluate(
                MlflowEvaluateParams(
                    config=mlflow_config,
                    agent_args=agent_args,
                    config_mutations_hooks=[_update_config],
                    record_filters=eval_args.record_filters,
                    scorer_filters=eval_args.evaluator_filters,
                    run_id=run_id,
                )
            )
        elif eval_args.platform == EvalsPlatform.PHOENIX:
            agent_args.extra_mixins = [*agent_args.extra_mixins, EVALS_PHOENIX_AGENT_MIXIN]
            phoenix_config = load_phoenix_config(eval_args.evals_config_name, eval_args.extra_mixins_evals)
            phoenix_evaluate(
                PhoenixEvaluateParams(
                    config=phoenix_config,
                    agent_args=agent_args,
                    config_mutations_hooks=[_update_config],
                    record_filters=eval_args.record_filters,
                    evaluator_filters=eval_args.evaluator_filters,
                    run_id=run_id,
                )
            )
        else:
            raise NotImplementedError(f"Platform '{eval_args.platform.value}' is not implemented yet.")
    finally:
        # Evals pollute the evals vector store, so delete the collections the agent tagged
        # during the run, even when the evaluation itself failed.
        cleanup_evals_collections(agent_args, run_id)


if __name__ == "__main__":
    main()
