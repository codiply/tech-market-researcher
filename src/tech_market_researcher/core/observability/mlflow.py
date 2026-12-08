"""MLflow tracking setup."""

import mlflow

from tech_market_researcher.core.configuration import MlflowObservabilityConfig
from tech_market_researcher.core.constants import PROJECT_NAME
from tech_market_researcher.core.environment import mlflow_server_uri


def setup_mlflow(config: MlflowObservabilityConfig) -> None:
    """Configure MLflow tracking and auto-tracing."""
    mlflow.set_tracking_uri(mlflow_server_uri())
    mlflow.set_experiment(config.experiment_name)
    mlflow.set_active_model(name=PROJECT_NAME)
    # Enable auto-tracing for LangChain (and LangGraph-based frameworks like Deep Agent)
    mlflow.langchain.autolog()
