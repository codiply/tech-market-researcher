"""MLflow tracking setup."""

import logging
import os

import mlflow
from mlflow.store.artifact.artifact_repository_registry import _artifact_repository_registry
from mlflow.store.artifact.s3_artifact_repo import S3ArtifactRepository

from tech_market_researcher.core.configuration import MlflowObservabilityConfig
from tech_market_researcher.core.constants import PROJECT_NAME
from tech_market_researcher.core.environment import (
    MINIO_ROOT_PASSWORD_ENV,
    MINIO_ROOT_USER_ENV,
    mlflow_server_uri,
)

logger = logging.getLogger(__name__)


def register_minio_artifact_repository() -> None:
    """Register MLflow's s3:// artifact repository to authenticate with the MinIO credentials.

    The client uploads traces and artifacts directly to S3. With the default AWS credential
    chain it would use the machine's real AWS credentials (needed by the agent's Bedrock
    endpoints), which MinIO does not recognize, so the MinIO root credentials are injected
    into the repository instead, leaving the AWS_* environment variables untouched.
    """
    access_key_id = os.environ.get(MINIO_ROOT_USER_ENV)
    secret_access_key = os.environ.get(MINIO_ROOT_PASSWORD_ENV)
    if not access_key_id or not secret_access_key:
        logger.warning(
            "MinIO root credentials (%s/%s) are not set; MLflow's s3:// artifact uploads will "
            "fall back to the default AWS credential chain.",
            MINIO_ROOT_USER_ENV,
            MINIO_ROOT_PASSWORD_ENV,
        )
        return

    class MinioS3ArtifactRepository(S3ArtifactRepository):
        """S3 artifact repository pinned to the MinIO root credentials."""

        def __init__(self, artifact_uri, tracking_uri=None, registry_uri=None):
            super().__init__(
                artifact_uri,
                access_key_id=access_key_id,
                secret_access_key=secret_access_key,
                tracking_uri=tracking_uri,
                registry_uri=registry_uri,
            )

    _artifact_repository_registry.register("s3", MinioS3ArtifactRepository)
    logger.info("Registered MLflow's s3:// artifact repository with the MinIO credentials.")


def setup_mlflow(config: MlflowObservabilityConfig) -> None:
    """Configure MLflow tracking and auto-tracing."""
    register_minio_artifact_repository()
    mlflow.set_tracking_uri(mlflow_server_uri())
    mlflow.set_experiment(config.experiment_name)
    mlflow.set_active_model(name=PROJECT_NAME)
    # Enable auto-tracing for LangChain (and LangGraph-based frameworks like Deep Agent)
    mlflow.langchain.autolog()
