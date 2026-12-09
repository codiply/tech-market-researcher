"""Settings read from environment variables."""

import os

from tech_market_researcher.core.errors import ConfigurationError


def get_required_environment_variable(name: str, treat_empty_as_missing: bool = True) -> str:
    """The value of the required environment variable ``name``.

    Raises ConfigurationError naming the variable and how to set it when unset
    (or empty, when ``treat_empty_as_missing`` is True).
    """
    value = os.environ.get(name)
    if value is None or (treat_empty_as_missing and value == ""):
        raise ConfigurationError(
            f"Missing environment variable {name}. Set it in the environment (e.g. in a .env file or your shell)."
        )
    return value


# Local SearXNG instance (see docker/docker-compose.yml); overridable via env.
SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://localhost:8384")

# The Tailscale host name of this machine, if any; web UIs use it as their public URL so
# devices on the Tailscale mesh can reach them.
TAILSCALE_HOST_NAME = os.environ.get("TAILSCALE_HOST_NAME")

MLFLOW_SERVER_URI_ENV = "MLFLOW_SERVER_URI"
PHOENIX_SERVER_URI_ENV = "PHOENIX_SERVER_URI"
MINIO_ROOT_USER_ENV = "MINIO_ROOT_USER"
MINIO_ROOT_PASSWORD_ENV = "MINIO_ROOT_PASSWORD"
S3_ENDPOINT_URL_ENV = "MLFLOW_S3_ENDPOINT_URL"

AI_GATEWAY_BASE_PATH = "/gateway/mlflow/v1"


def mlflow_server_uri() -> str:
    """The MLflow tracking server base URL, without a trailing slash."""
    return get_required_environment_variable(MLFLOW_SERVER_URI_ENV).rstrip("/")


def phoenix_server_uri() -> str:
    """The Phoenix server base URL, without a trailing slash."""
    return get_required_environment_variable(PHOENIX_SERVER_URI_ENV).rstrip("/")


def ai_gateway_base_url() -> str:
    """The MLflow AI Gateway's OpenAI-compatible base URL, as seen from this host."""
    return mlflow_server_uri() + AI_GATEWAY_BASE_PATH


def env_flag_is_true(env_var: str) -> bool:
    """Whether an env var is set to a truthy flag value ("true" or "1", case-insensitive)."""
    return os.environ.get(env_var, "").lower() in {"true", "1"}
