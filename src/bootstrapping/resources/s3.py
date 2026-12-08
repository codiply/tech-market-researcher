"""MinIO (S3) artifact bucket provisioning."""

import logging
import os

import boto3
from pydantic import BaseModel, SecretStr

from bootstrapping.common.configuration import BootstrapConfig
from bootstrapping.common.exceptions import BootstrapError
from tech_market_researcher.core.environment import (
    MINIO_ROOT_PASSWORD_ENV,
    MINIO_ROOT_USER_ENV,
    S3_ENDPOINT_URL_ENV,
)

logger = logging.getLogger(__name__)


class MinioCredentials(BaseModel):
    """MinIO root credentials for bucket provisioning."""

    username: str
    password: SecretStr


def _minio_credentials() -> MinioCredentials:
    """Read MinIO's root credentials from the environment."""
    missing = [name for name in (MINIO_ROOT_USER_ENV, MINIO_ROOT_PASSWORD_ENV) if not os.environ.get(name)]
    if missing:
        raise BootstrapError(f"Missing {', '.join(missing)} in the environment; cannot authenticate to MinIO.")
    return MinioCredentials(
        username=os.environ[MINIO_ROOT_USER_ENV],
        password=SecretStr(os.environ[MINIO_ROOT_PASSWORD_ENV]),
    )


def _create_buckets(config: BootstrapConfig) -> None:
    """Create the configured buckets if they do not exist (idempotent)."""
    endpoint = os.environ.get(S3_ENDPOINT_URL_ENV, "http://localhost:9000")
    credentials = _minio_credentials()
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=credentials.username,
        aws_secret_access_key=credentials.password.get_secret_value(),
    )
    try:
        names = {b["Name"] for b in s3.list_buckets()["Buckets"]}
    except s3.exceptions.ClientError as e:
        raise BootstrapError(f"Cannot reach S3 at {endpoint}: {e}") from e
    for bucket in config.s3.buckets_to_create:
        if bucket in names:
            logger.info("Bucket '%s' already exists.", bucket)
            continue
        s3.create_bucket(Bucket=bucket)
        logger.info("Created bucket '%s'.", bucket)


def bootstrap_s3(config: BootstrapConfig) -> None:
    """Provision the S3 (MinIO) resources."""
    _create_buckets(config)
