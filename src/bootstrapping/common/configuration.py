"""Config models. All classes here are named XxxConfig."""

import os
import re
from enum import Enum
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator

from bootstrapping.datasets.shape_dimensions import DIMENSION_MEMBERSHIP_PREDICATES
from tech_market_researcher.core.common import BasePydanticModel
from tech_market_researcher.core.config_loader import ConfigLoader, ConfigLoaderParams
from tech_market_researcher.core.constants import (
    ARCHIVE_RENDERED_CONFIGS_ENV_VAR,
    BASE_DEBUG_DIR_PATH,
    DEBUG_CONFIG_ARCHIVE_FOLDER,
    DEBUG_CONFIG_ARCHIVE_MAX_COUNT,
    DEBUG_CONFIG_FOLDER,
    DEBUG_CONFIG_LATEST_FOLDER,
    DEBUG_DUMP_RENDERED_CONFIGS_ENV_VAR,
)
from tech_market_researcher.core.environment import env_flag_is_true, get_required_environment_variable

CONFIG_DIR = Path("config") / "bootstrapping"
# Loader-specific path under the debug config folder.
DEBUG_CONFIG_LOADER_PATH = Path("bootstrapping")
# The bootstrap config used when no other name is given.
DEFAULT_BOOTSTRAP_CONFIG_NAME = "main"


class LlmProvider(str, Enum):
    """Gateway provider ids accepted by the MLflow API."""

    OPENAI = "openai"
    BEDROCK = "bedrock"  # shown as "Amazon Bedrock" in the MLflow UI


class EndpointConfig(BasePydanticModel):
    """One gateway endpoint, each serving a single model."""

    name: str
    model_name: str
    api_key_name: str

    @field_validator("name")
    @classmethod
    def _check_name_charset(cls, name: str) -> str:
        """MLflow endpoint names allow only letters, numbers, _, -, and ."""
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError(
                f"Endpoint name '{name}' may only contain letters, numbers, underscores, hyphens, and dots."
            )
        return name


class LlmConnectionConfig(BasePydanticModel):
    """One LLM connection exposed through the MLflow gateway."""

    api_key_name: str
    provider: LlmProvider
    region_name: str | None = None
    api_key_env_var_name: str | None = None
    api_base_url_env_var_name: str | None = None

    @model_validator(mode="after")
    def _check_region_name(self) -> "LlmConnectionConfig":
        """region_name must be set exactly for bedrock connections."""
        if self.provider is LlmProvider.BEDROCK and self.region_name is None:
            raise ValueError(f"LLM connection '{self.api_key_name}': region_name is required for the bedrock provider.")
        if self.provider is not LlmProvider.BEDROCK and self.region_name is not None:
            raise ValueError(
                f"LLM connection '{self.api_key_name}': region_name is only supported for the bedrock provider."
            )
        return self

    @property
    def api_key(self) -> SecretStr:
        """API key from the env var api_key_env_var_name, or dummy if unset."""
        if self.api_key_env_var_name:
            return SecretStr(get_required_environment_variable(self.api_key_env_var_name))
        return SecretStr("dummy")

    @property
    def api_base_url(self) -> str | None:
        """Base URL from the env var api_base_url_env_var_name, or None if unset."""
        if self.api_base_url_env_var_name:
            return os.environ.get(self.api_base_url_env_var_name)
        return None


class BudgetPolicyResetPeriod(str, Enum):
    """Budget policy window, as written in the config file."""

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"

    @property
    def duration_unit(self) -> str:
        """MLflow BudgetDurationUnit matching this period (always value 1)."""
        return {
            BudgetPolicyResetPeriod.DAILY: "DAYS",
            BudgetPolicyResetPeriod.WEEKLY: "WEEKS",
            BudgetPolicyResetPeriod.MONTHLY: "MONTHS",
        }[self]


class BudgetPolicyAction(str, Enum):
    """Gateway action when a budget policy is exceeded (alert is not exposed for now)."""

    REJECT = "reject"

    @property
    def gateway_action(self) -> str:
        """MLflow BudgetAction matching this action."""
        if self is BudgetPolicyAction.REJECT:
            return "REJECT"
        raise NotImplementedError(f"No gateway action mapping for {self!r}.")


class BudgetPolicyConfig(BasePydanticModel):
    """One global AI gateway budget policy."""

    amount_usd: float = Field(gt=0)
    reset_period: BudgetPolicyResetPeriod
    action: BudgetPolicyAction


class DatasetFiltersConfig(BasePydanticModel):
    """Record predicates for cherry-picking a subset of a dataset's folders.

    Each field is optional: None matches both cases, True selects only records
    with the attribute, False only records without it. Field names must match
    record shape dimension names.
    """

    has_expected_response: bool | None = None
    has_expected_facts: bool | None = None
    has_expected_memory: bool | None = None
    has_expected_tool_calls: bool | None = None
    has_goal: bool | None = None
    has_guidelines: bool | None = None
    has_multiple_user_turns: bool | None = None
    has_seeded_history: bool | None = None
    has_source_documents: bool | None = None
    has_previous_conversations: bool | None = None
    has_background_processes: bool | None = None

    @model_validator(mode="after")
    def _check_dimensions(self) -> "DatasetFiltersConfig":
        """Every set field must name a known record shape dimension."""
        unknown = set(self.model_dump(exclude_none=True)) - set(DIMENSION_MEMBERSHIP_PREDICATES.keys())
        if unknown:
            raise ValueError(f"Unknown record shape dimension(s) in filters: {', '.join(sorted(unknown))}.")
        return self


class DatasetSourceConfig(BasePydanticModel):
    """A dataset sourced from YAML files in local folders under assets/datasets/.

    With developer_sample, the dataset is reduced to a small representative
    sample: for each record shape dimension, a desired number of records
    exercising it is selected, unioned across dimensions; a record can count
    toward several, so a dimension may end up with more records than desired.
    The desired number per dimension is given by either
    developer_sample_desired_count_per_dimension (an absolute count, same for
    every dimension) or developer_sample_desired_ratio_per_dimension (a ratio
    of the records exercising each dimension); exactly one of the two must be
    set when the developer sample is enabled.
    """

    dataset_name: str
    local_directories: list[str] = []
    filters: DatasetFiltersConfig = Field(default_factory=DatasetFiltersConfig)
    developer_sample: bool = False
    developer_sample_desired_count_per_dimension: int | None = Field(default=None, gt=0)
    developer_sample_desired_ratio_per_dimension: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_developer_sample_size(self) -> "DatasetSourceConfig":
        """developer_sample requires exactly one of the two size settings."""
        count = self.developer_sample_desired_count_per_dimension
        ratio = self.developer_sample_desired_ratio_per_dimension
        if count is not None and ratio is not None:
            raise ValueError(
                f"Dataset '{self.dataset_name}': define only one of "
                "developer_sample_desired_count_per_dimension and developer_sample_desired_ratio_per_dimension."
            )
        if self.developer_sample and count is None and ratio is None:
            raise ValueError(
                f"Dataset '{self.dataset_name}': developer_sample requires one of "
                "developer_sample_desired_count_per_dimension or developer_sample_desired_ratio_per_dimension."
            )
        if not self.developer_sample and (count is not None or ratio is not None):
            raise ValueError(
                f"Dataset '{self.dataset_name}': the developer_sample_desired_* settings "
                "require developer_sample to be true."
            )
        return self


class MlflowDatasetConfig(DatasetSourceConfig):
    """One evaluation dataset provisioned under an MLflow experiment."""

    experiment_name: str

    @model_validator(mode="after")
    def _check_goal_filter(self) -> "MlflowDatasetConfig":
        """The has_goal filter must pick one record family; MLflow cannot mix them in one dataset."""
        if self.filters.has_goal is None:
            raise ValueError(
                f"MLflow dataset '{self.dataset_name}': the 'has_goal' filter must be set to true "
                "or false. MLflow datasets must hold records of a single family (scripted or "
                "goal-based), and an unset filter would mix both into one dataset."
            )
        return self


class PhoenixDatasetConfig(DatasetSourceConfig):
    """One dataset provisioned in Phoenix."""

    description: str | None = None


class PhoenixProviderSdk(str, Enum):
    """LLM SDKs Phoenix can use to talk to a provider."""

    OPENAI = "openai"


class PhoenixApiType(str, Enum):
    """OpenAI API surface the provider serves, as written in the config file."""

    CHAT_COMPLETIONS = "chat_completions"
    RESPONSES = "responses"

    @property
    def graphql_value(self) -> str:
        """Enum value expected by the Phoenix GraphQL API (uppercase)."""
        return self.value.upper()


class PhoenixOpenAISettings(BasePydanticModel):
    """OpenAI-SDK settings for one Phoenix custom provider."""

    api_type: PhoenixApiType
    api_key_env_var_name: str | None = None
    api_base_url_env_var_name: str | None = None

    @property
    def api_key(self) -> SecretStr:
        """API key from the env var api_key_env_var_name, or dummy if unset."""
        if self.api_key_env_var_name:
            return SecretStr(get_required_environment_variable(self.api_key_env_var_name))
        return SecretStr("dummy")

    @property
    def api_base_url(self) -> str | None:
        """Base URL from the env var api_base_url_env_var_name, or None if unset."""
        if self.api_base_url_env_var_name:
            return os.environ.get(self.api_base_url_env_var_name)
        return None


class PhoenixAIProviderConfig(BasePydanticModel):
    """One custom LLM provider provisioned in Phoenix."""

    provider_name: str
    description: str | None = None
    sdk: PhoenixProviderSdk
    provider_string: str
    sdk_specific_settings: PhoenixOpenAISettings


class PhoenixModelCosts(BasePydanticModel):
    """Token prices for one Phoenix model, in USD per million tokens.

    Phoenix requires input and output prices; when omitted they are reported as
    zero. Omitted optional kinds are not reported to Phoenix at all.
    """

    input: float = 0.0
    output: float = 0.0
    cache_read: float | None = None
    cache_write: float | None = None
    reasoning: float | None = None


class PhoenixModelConfig(BasePydanticModel):
    """One generative model provisioned in Phoenix for cost tracking."""

    model_name: str
    name_pattern: str
    provider: str | None = None
    costs: PhoenixModelCosts = Field(default_factory=PhoenixModelCosts)

    @field_validator("name_pattern")
    @classmethod
    def _check_name_pattern(cls, pattern: str) -> str:
        """Phoenix compiles it as a regex to match model ids in spans."""
        re.compile(pattern)
        return pattern


class PhoenixConfig(BasePydanticModel):
    """Phoenix settings."""

    datasets: list[PhoenixDatasetConfig] = []
    ai_providers: list[PhoenixAIProviderConfig] = []
    models: list[PhoenixModelConfig] = []


class MlflowConfig(BasePydanticModel):
    """MLflow AI Gateway settings."""

    llm_connections: list[LlmConnectionConfig]
    endpoints: list[EndpointConfig] = []
    budget_policies: list[BudgetPolicyConfig] = []
    datasets: list[MlflowDatasetConfig] = []

    @model_validator(mode="after")
    def _check_duplicate_names(self) -> "MlflowConfig":
        """Reject duplicate names: they would be ambiguous references."""
        connections = {c.api_key_name for c in self.llm_connections}
        if len(connections) != len(self.llm_connections):
            raise ValueError("Duplicate api_key_name in llm_connections.")
        endpoints = {e.name for e in self.endpoints}
        if len(endpoints) != len(self.endpoints):
            raise ValueError("Duplicate name in endpoints.")
        return self

    @property
    def connections_by_key_name(self) -> dict[str, LlmConnectionConfig]:
        """Connections indexed by api_key_name."""
        return {connection.api_key_name: connection for connection in self.llm_connections}


class S3Config(BasePydanticModel):
    """S3 (MinIO) artifact storage settings."""

    buckets_to_create: list[str]


class DebuggingConfig(BasePydanticModel):
    """Debugging aids; disabled by default."""

    # Dump rendered Jinja dataset templates into .debug/datasets/<dir>/<file>.yaml.
    dump_rendered_datasets: bool = False


class BootstrapConfig(BasePydanticModel):
    """Application settings."""

    mlflow: MlflowConfig
    s3: S3Config
    phoenix: PhoenixConfig
    debugging: DebuggingConfig = DebuggingConfig()


# pylint: disable=duplicate-code  # Same lazy-loader pattern as the other configuration.py files.
_CONFIG_LOADER: ConfigLoader | None = None


def get_config_loader() -> ConfigLoader:
    """Lazily construct the config loader on first use."""
    global _CONFIG_LOADER  # pylint: disable=global-statement
    if _CONFIG_LOADER is None:
        base_dir = BASE_DEBUG_DIR_PATH / DEBUG_CONFIG_FOLDER / DEBUG_CONFIG_LOADER_PATH
        debug_dir_path: Path | None = None
        archive_dir_path: Path | None = None
        if env_flag_is_true(DEBUG_DUMP_RENDERED_CONFIGS_ENV_VAR):
            debug_dir_path = base_dir / DEBUG_CONFIG_LATEST_FOLDER
        if env_flag_is_true(ARCHIVE_RENDERED_CONFIGS_ENV_VAR):
            archive_dir_path = base_dir / DEBUG_CONFIG_ARCHIVE_FOLDER
        _CONFIG_LOADER = ConfigLoader(
            BootstrapConfig,
            CONFIG_DIR,
            ConfigLoaderParams(
                default_config_name=DEFAULT_BOOTSTRAP_CONFIG_NAME,
                debug_dir_path=debug_dir_path,
                archive_dir_path=archive_dir_path,
                archive_max_count=DEBUG_CONFIG_ARCHIVE_MAX_COUNT,
            ),
        )
    return _CONFIG_LOADER


# pylint: enable=duplicate-code


def load_config(name: str, extra_mixins: list[str] | None = None) -> BootstrapConfig:
    """Load the bootstrap config at config/bootstrapping/<name>.yaml, applying the extra mixins on top of it."""
    return get_config_loader().load(name, extra_mixins=extra_mixins)
