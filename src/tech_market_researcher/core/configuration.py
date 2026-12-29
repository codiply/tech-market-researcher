"""Config models. All classes here are named XxxConfig.

Keep the config examples in documentation/configuration.md in sync with any changes to these models.
"""

import logging
import re
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, model_validator

from tech_market_researcher.core.collection_utils import find_duplicates
from tech_market_researcher.core.common import BasePydanticModel
from tech_market_researcher.core.config_loader import BaseConfigLoaderError, ConfigLoader, ConfigLoaderParams
from tech_market_researcher.core.constants import (
    AGENT_BACKEND_ROOT_DIR,
    AGENT_DEFAULT_LOG_LEVEL,
    AGENT_DEFAULT_LOG_ROTATION_BACKUP_COUNT,
    AGENT_DEFAULT_LOG_ROTATION_MAX_SIZE_MB,
    AGENT_DEFAULT_LOG_ROTATION_WHEN,
    AGENT_DEFAULT_LOGS_DIR,
    AGENT_MEMORY_POLICY_DIR,
    AGENT_MEMORY_ROOT_DIR,
    AGENT_SUBAGENT_MAX_TOOLS,
    ARCHIVE_RENDERED_CONFIGS_ENV_VAR,
    BASE_DEBUG_DIR_PATH,
    DEBUG_CONFIG_ARCHIVE_FOLDER,
    DEBUG_CONFIG_ARCHIVE_MAX_COUNT,
    DEBUG_CONFIG_FOLDER,
    DEBUG_CONFIG_LATEST_FOLDER,
    DEBUG_DUMP_RENDERED_CONFIGS_ENV_VAR,
    DEFAULT_CONFIG_NAME,
    MODEL_PROVIDER_KIND_BEDROCK_AWS_CREDENTIALS,
    MODEL_PROVIDER_KIND_OPENAI_COMPATIBLE,
    POSTGRES_SCHEMA_NAME_PATTERN,
)
from tech_market_researcher.core.environment import env_flag_is_true, get_required_environment_variable
from tech_market_researcher.core.errors import ConfigurationError

logger = logging.getLogger(__name__)

CONFIG_DIR = Path("config") / "agent"
# Loader-specific path under the debug config folder.
DEBUG_CONFIG_LOADER_PATH = Path("agent")
# Skill bundle names and versions are interpolated into filesystem paths, so restrict them.
SKILL_BUNDLE_COMPONENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class ModelProviderConfig(BasePydanticModel):
    """Connection settings for a model provider.

    Two kinds are supported: ``openai_compatible`` (the default) reaches the provider over
    HTTP using ``base_url`` and an API key; ``bedrock_aws_credentials`` calls AWS Bedrock directly with
    ``boto3``, using the credentials from boto3's default provider chain and the required
    ``region_name``.
    """

    kind: Literal["openai_compatible", "bedrock_aws_credentials"] = MODEL_PROVIDER_KIND_OPENAI_COMPATIBLE
    base_url: str | None = None
    base_url_env_var_name: str | None = None
    api_key_env_var_name: str | None = None
    region_name: str | None = None

    @model_validator(mode="after")
    def _check_kind_fields(self) -> "ModelProviderConfig":
        if self.kind == MODEL_PROVIDER_KIND_OPENAI_COMPATIBLE:
            if (self.base_url is None) == (self.base_url_env_var_name is None):
                raise ConfigurationError(
                    "openai_compatible model provider requires exactly one of base_url or base_url_env_var_name"
                )
        elif self.region_name is None:
            raise ConfigurationError("bedrock_aws_credentials model provider requires region_name")
        return self

    @property
    def resolved_base_url(self) -> str:
        """Base URL, taken from the literal value or the env var base_url_env_var_name."""
        assert self.kind == MODEL_PROVIDER_KIND_OPENAI_COMPATIBLE  # Only openai_compatible providers have a base URL
        if self.base_url is not None:
            return self.base_url
        assert self.base_url_env_var_name is not None  # Validated by _check_kind_fields
        return get_required_environment_variable(self.base_url_env_var_name)

    @property
    def resolved_region_name(self) -> str:
        """Region name, required for bedrock_aws_credentials providers by _check_kind_fields."""
        assert (
            self.kind == MODEL_PROVIDER_KIND_BEDROCK_AWS_CREDENTIALS
        )  # Only bedrock_aws_credentials providers have a region
        assert self.region_name is not None  # Validated by _check_kind_fields
        return self.region_name

    @property
    def api_key(self) -> SecretStr:
        """API key from the env var api_key_env_var_name, or dummy if unset."""
        if self.api_key_env_var_name:
            return SecretStr(get_required_environment_variable(self.api_key_env_var_name))
        return SecretStr("dummy")


class ModelConfig(BasePydanticModel):
    """Model settings."""

    name: str
    provider: str
    # The context window the serving stack allows for this model, per the serving
    # harness's model catalog; goes into the chat model's profile so deepagents'
    # summarization middleware triggers proportionally to it. Defaults to a
    # conservative 128K for models whose served window is unknown.
    max_input_tokens: int = Field(default=131072, ge=1)


class ModelConnectionDetails(BasePydanticModel):
    """Resolved connection details for one model."""

    model_name: str
    provider: str
    kind: Literal["openai_compatible", "bedrock_aws_credentials"] = MODEL_PROVIDER_KIND_OPENAI_COMPATIBLE
    base_url: str | None = None
    region_name: str | None = None
    max_input_tokens: int
    api_key: SecretStr

    @model_validator(mode="after")
    def _check_kind_fields(self) -> "ModelConnectionDetails":
        if self.kind == MODEL_PROVIDER_KIND_OPENAI_COMPATIBLE and self.base_url is None:
            raise ConfigurationError("openai_compatible model connection requires base_url")
        if self.kind == MODEL_PROVIDER_KIND_BEDROCK_AWS_CREDENTIALS and self.region_name is None:
            raise ConfigurationError("bedrock_aws_credentials model connection requires region_name")
        return self

    @property
    def qualified_model_name(self) -> str:
        """The model name prefixed with the provider name, e.g. ``openai::gpt-4o``."""
        return f"{self.provider}::{self.model_name}"


class SearchProvider(str, Enum):
    """Available search tool providers."""

    TAVILY = "tavily"
    SEARXNG = "searxng"
    AGENTCORE = "agentcore"


class ToolCapabilityConfig(BasePydanticModel):
    """Base for capability sections that expose tools to the agent. Omit the section (or set
    enabled: false) to disable."""

    enabled: bool = False
    # Expose the tool(s) to the code interpreter for programmatic tool calling.
    include_in_interpreter: bool = False

    @model_validator(mode="after")
    def _check_interpreter_requires_enabled(self) -> "ToolCapabilityConfig":
        if self.include_in_interpreter and not self.enabled:
            msg = "include_in_interpreter requires the capability to be enabled"
            raise ConfigurationError(msg)
        return self


class SearchToolConfig(ToolCapabilityConfig):
    """Search tool settings. Omit the section (or set enabled: false) to disable."""

    provider: SearchProvider = SearchProvider.SEARXNG
    # Minimum spacing in seconds between SearXNG queries across all agents and subagents.
    # Bursts of metasearch queries trip upstream engine rate limits (HTTP 429), and
    # SearXNG then suspends the affected engines, breaking later searches.
    searxng_min_request_interval_seconds: float = Field(default=1.0, ge=0)
    # AWS region pinning the AgentCore Web Search API endpoint; required for the agentcore provider.
    region_name: str | None = None

    @model_validator(mode="after")
    def _check_provider_fields(self) -> "SearchToolConfig":
        if self.provider is SearchProvider.AGENTCORE and self.region_name is None:
            raise ConfigurationError("agentcore search provider requires region_name")
        return self


class FetchPageConfig(ToolCapabilityConfig):
    """Fetch-page tool settings. Omit the section (or set enabled: false) to disable."""


class BrowserConfig(ToolCapabilityConfig):
    """Browser tool settings (Playwright-backed). Omit the section (or set enabled: false) to disable.

    The browser keeps one page per conversation thread, so JS-heavy pages can be read, login
    flows driven, and screenshots captured as multimodal evidence in reports.
    """

    headless: bool = True
    # Per-navigation deadline in seconds for page loads and wait states.
    navigation_timeout_seconds: float = Field(default=30.0, gt=0)
    # Close a thread's browser session after it has been idle for this many seconds.
    idle_timeout_seconds: float = Field(default=600.0, gt=0)
    # Maximum number of thread browser sessions kept alive at once; the least recently used
    # session is closed when the cap is exceeded.
    max_sessions: int = Field(default=8, ge=1)
    # Backend directory screenshots are uploaded to, so reports can cite them as evidence.
    screenshot_dir: str = "browser_evidence"


class SourceVerificationConfig(ToolCapabilityConfig):
    """Source-verification tool settings. Omit the section (or set enabled: false) to disable.

    The verify_source tool opens a cited source and has a judge model decide whether the source
    supports a claim. When the rubric gate is enabled, the same tool is offered to the rubric
    grader, so cited sources can be verified at grading time as well.
    """

    # Model the verification judge runs on. Omit to inherit the supervisor's model.
    model: ModelConfig | None = None


class TodoListConfig(ToolCapabilityConfig):
    """Todo-list middleware settings. Exposes a `write_todos` tool to the agent."""


class RuntimeContextDebuggerConfig(ToolCapabilityConfig):
    """Runtime-context debugger tool settings. Omit the section (or set enabled: false) to disable."""


class CurrentDateTimeConfig(ToolCapabilityConfig):
    """Current-datetime tool settings. Omit the section (or set enabled: false) to disable."""


class WebpageIndexerConfig(ToolCapabilityConfig):
    """Web-page indexer tool settings. Omit the section (or set enabled: false) to disable.

    Fetched pages are chunked into token-bounded chunks before being embedded, so each chunk stays
    within the embeddings model's input limit and remains individually retrievable.
    """

    collection_name: str | None = None
    # Override the default indexing embeddings model for this indexer.
    embeddings_model: ModelConfig | None = None
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50

    @model_validator(mode="after")
    def _validate_enabled_fields(self) -> "WebpageIndexerConfig":
        if self.enabled and self.collection_name is None:
            msg = "webpage_indexer requires collection_name when enabled"
            raise ConfigurationError(msg)
        if not 0 <= self.chunk_overlap_tokens < self.chunk_size_tokens:
            msg = "webpage_indexer chunk_overlap_tokens must be less than chunk_size_tokens"
            raise ConfigurationError(msg)
        return self


class CheckpointerBackend(str, Enum):
    """Available conversation checkpointer backends."""

    MEMORY = "memory"
    POSTGRES = "postgres"


class PostgresCheckpointerConfig(BasePydanticModel):
    """Connection settings for the postgres checkpointer backend."""

    host: str = "localhost"
    port: int = 5435
    db_name: str = "agent"
    db_user: str = "agent"
    db_password_env_var_name: str = "AGENT_DB_PASSWORD"
    # Schema that holds the checkpoint tables; other features can use their own schemas.
    schema_name: str = "checkpoints"

    @property
    def db_password(self) -> SecretStr:
        """Database password from the env var db_password_env_var_name."""
        return SecretStr(get_required_environment_variable(self.db_password_env_var_name))


class CheckpointerConfig(BasePydanticModel):
    """Conversation checkpointer settings. Omit the section to use the memory backend."""

    backend: CheckpointerBackend = CheckpointerBackend.MEMORY
    postgres: PostgresCheckpointerConfig | None = None

    @model_validator(mode="after")
    def _check_postgres(self) -> "CheckpointerConfig":
        if self.backend is CheckpointerBackend.POSTGRES and self.postgres is None:
            raise ConfigurationError("the postgres section is required when the backend is postgres.")
        return self


class MemoryStoreConfig(BasePydanticModel):
    """Semantic memory via deepagents' MemoryMiddleware + StoreBackend on the agent's Postgres.

    The store reuses the postgres checkpointer's connection settings but keeps its own schema, so
    memory rows never mix with checkpoint rows.
    """

    enabled: bool = False
    # Schema that holds the store tables; must be a plain SQL identifier.
    schema_name: str = "memory"
    # Whether the agent's learned-heuristics memory is scoped per user instead of shared
    # deployment-wide. Off in production (one shared AGENTS.md of heuristics); on during evals,
    # so each eval user gets its own isolated agent memory instead of one shared document.
    user_scoped_agent_memory: bool = False

    @model_validator(mode="after")
    def _check_schema_name(self) -> "MemoryStoreConfig":
        if not POSTGRES_SCHEMA_NAME_PATTERN.fullmatch(self.schema_name):
            msg = (
                f"memory store schema_name must match {POSTGRES_SCHEMA_NAME_PATTERN.pattern}, "
                f"got '{self.schema_name}'."
            )
            raise ConfigurationError(msg)
        return self


class MemoryFilesConfig(BasePydanticModel):
    """Filesystem-backed memory files: per-user memory files plus an org-level read-only policy.

    Per-user files (interests, portfolio context, preferences) live under `root_dir` and are routed
    through the composite backend, so the agent can read and update them with the file tools. The
    org-level policy under `policy_dir` is mounted read-only: writes are denied by a filesystem
    permission.
    """

    enabled: bool = False
    # On-disk root for the per-user memory files (the agent's own storage area).
    root_dir: Path = AGENT_MEMORY_ROOT_DIR
    # Directory holding the org-level read-only policy memory (a repo asset).
    policy_dir: Path = AGENT_MEMORY_POLICY_DIR


class MemoryEpisodicRecallConfig(ToolCapabilityConfig):
    """Episodic recall: a `search_past_conversations` tool over the checkpointer's thread store.

    Lets the agent recall what was discussed in earlier sessions with the same user. Requires the
    postgres checkpointer so the threads actually persist across sessions.
    """

    # Maximum number of the user's most recent threads kept for ranking for relevance.
    max_threads_scanned: int = Field(default=50, ge=1)
    # Maximum number of threads returned to the agent.
    max_results: int = Field(default=5, ge=1)


class MemoryConsolidationConfig(BasePydanticModel):
    """Background memory consolidation ("sleep-time compute"). Omit the section (or set
    enabled: false) to disable.

    The `memory_consolidation` background process reads the user's recent conversations from the
    checkpointer and merges the durable facts into the user's semantic memory document (the store's
    per-user AGENTS.md), so later sessions start with the consolidated memory; the separate
    `memory_consolidation_all_users` process sweeps every user. They run off the conversation hot
    path — triggered manually from the UIs, and by the evals after a record's previous conversations
    are replayed — so they never add latency to a turn.
    """

    enabled: bool = False
    # Upper bound on the user's most recent conversations considered per run.
    max_conversations: int = Field(default=10, ge=1)
    # Model the merge runs on. Omit to inherit the supervisor's model.
    model: ModelConfig | None = None


class MemoryConfig(BasePydanticModel):
    """Persistent memory settings. Each sub-feature is independently switchable; omit a section (or
    set enabled: false) to disable it."""

    store: MemoryStoreConfig = Field(default_factory=MemoryStoreConfig)
    files: MemoryFilesConfig = Field(default_factory=MemoryFilesConfig)
    episodic_recall: MemoryEpisodicRecallConfig = Field(default_factory=MemoryEpisodicRecallConfig)
    consolidation: MemoryConsolidationConfig = Field(default_factory=MemoryConsolidationConfig)


class SkillBundleConfig(BasePydanticModel):
    """One skill bundle under assets/skill-bundles. Set enabled: false to exclude it."""

    bundle_name: str
    version: str
    enabled: bool = True

    @model_validator(mode="after")
    def _check_names(self) -> "SkillBundleConfig":
        for label, value in (("bundle_name", self.bundle_name), ("version", self.version)):
            if not SKILL_BUNDLE_COMPONENT_PATTERN.fullmatch(value):
                raise ConfigurationError(
                    f"skill bundle {label} must match {SKILL_BUNDLE_COMPONENT_PATTERN.pattern}, got '{value}'."
                )
        return self


class CapabilitiesConfig(BasePydanticModel):
    """Settings for the tools and middlewares available to the agent."""

    runtime_context_debugger: RuntimeContextDebuggerConfig = Field(default_factory=RuntimeContextDebuggerConfig)
    current_datetime: CurrentDateTimeConfig = Field(default_factory=CurrentDateTimeConfig)
    fetch_page: FetchPageConfig = Field(default_factory=FetchPageConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    search: SearchToolConfig = Field(default_factory=SearchToolConfig)
    source_verification: SourceVerificationConfig = Field(default_factory=SourceVerificationConfig)
    todo_list: TodoListConfig = Field(default_factory=TodoListConfig)
    webpage_indexer: WebpageIndexerConfig = Field(default_factory=WebpageIndexerConfig)


class FilesystemBackendConfig(BasePydanticModel):
    """On-disk root for the agent's filesystem tools (virtual mode)."""

    root_dir: Path = AGENT_BACKEND_ROOT_DIR


class SandboxBackendConfig(BasePydanticModel):
    """Kubernetes sandbox backend settings; the sandbox pod runs a slim Python image.

    Requires a reachable cluster via the active kubeconfig.
    """

    namespace: str = "default"
    image: str = "python:3.12-slim"
    # The pod's working directory, where relative paths resolve. The container runs as a
    # non-root user, so it must be a directory that user can write to: /workspace (the
    # provider default) is created root-owned and is not writable. /tmp is.
    workdir: str = "/tmp"
    cpu_request: str = "100m"
    cpu_limit: str = "1000m"
    memory_request: str = "256Mi"
    memory_limit: str = "512Mi"
    startup_timeout_seconds: int = 120
    default_exec_timeout_seconds: int = 1800
    # Startup cleanup: sandbox pods with no activity for this long (last execute(), falling back
    # to creation time) are deleted when the agent is built, so pods left behind by crashed or
    # terminated runs do not accumulate.
    pod_max_idle_hours: float = 24.0


class AgentBackendKind(str, Enum):
    """Available agent backends."""

    FILESYSTEM = "filesystem"
    SANDBOX = "sandbox"


# The section holding each backend kind's settings. Every kind in AgentBackendKind must
# have an entry, so a new kind fails loudly until it is mapped here. Sections for kinds
# that are not selected may still be defined; they are ignored.
_AGENT_BACKEND_SECTIONS: dict[AgentBackendKind, str] = {
    AgentBackendKind.FILESYSTEM: "filesystem",
    AgentBackendKind.SANDBOX: "sandbox",
}


class AgentBackendConfig(BasePydanticModel):
    """Agent backend selection. Omit the section to use the filesystem backend."""

    kind: AgentBackendKind = AgentBackendKind.FILESYSTEM
    filesystem: FilesystemBackendConfig = Field(default_factory=FilesystemBackendConfig)
    sandbox: SandboxBackendConfig = Field(default_factory=SandboxBackendConfig)

    @model_validator(mode="before")
    @classmethod
    def _check_selected_section(cls, data: object) -> object:
        if not isinstance(data, dict) or "kind" not in data:
            return data  # No explicit kind; the default backend applies, with no section required.
        kind = data["kind"]
        if isinstance(kind, str) and not isinstance(kind, AgentBackendKind):
            try:
                kind = AgentBackendKind(kind)  # Coerce so valid string values still go through the check below.
            except ValueError:
                return data  # Invalid value; the kind field's enum validation reports it below.
        if not isinstance(kind, AgentBackendKind):
            return data  # Not an enum value; the kind field's enum validation reports it below.
        if kind not in _AGENT_BACKEND_SECTIONS:
            msg = f"no section defined for backend kind {kind}"
            raise ConfigurationError(msg)
        section = _AGENT_BACKEND_SECTIONS[kind]
        if section not in data:
            raise ConfigurationError(f"the {section} section must be defined when kind is {kind}.")
        return data


class SubagentConfig(BasePydanticModel):
    """One specialized subagent the supervisor can delegate to via the task tool.

    Subagents are focused workers: each runs its own system prompt and a small, capped set of
    tools in an isolated context, and returns only its final result to the supervisor, keeping
    its intermediate tool output out of the main conversation.
    """

    name: str
    # What this subagent does, in action-oriented terms; the supervisor uses it to decide when to delegate.
    description: str
    # Full instructions for the subagent; it does not inherit the supervisor's system prompt.
    system_prompt: str
    # Capability tool names (see the tool-definitions debug dump) the subagent may use.
    tools: list[str] = Field(default_factory=list)
    # Model this subagent runs on. Omit to inherit the supervisor's model.
    model: ModelConfig | None = None
    # JSON Schema for a structured result: the subagent's result reaches the supervisor as JSON
    # conforming to it, instead of free text. Omit for the default free-text result.
    response_format: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check_tools(self) -> "SubagentConfig":
        if len(self.tools) > AGENT_SUBAGENT_MAX_TOOLS:
            msg = (
                f"subagent '{self.name}' has {len(self.tools)} tools; "
                f"at most {AGENT_SUBAGENT_MAX_TOOLS} are allowed per subagent"
            )
            raise ConfigurationError(msg)
        if duplicates := find_duplicates(self.tools):
            msg = f"subagent '{self.name}' lists the same tool(s) more than once: {duplicates}"
            raise ConfigurationError(msg)
        return self

    @model_validator(mode="after")
    def _check_response_format(self) -> "SubagentConfig":
        if self.response_format is None:
            return self
        schema_type = self.response_format.get("type")
        if schema_type is not None and schema_type != "object":
            msg = f"subagent '{self.name}' response_format must describe an object schema, got type {schema_type!r}"
            raise ConfigurationError(msg)
        properties = self.response_format.get("properties")
        if not isinstance(properties, dict) or not properties:
            msg = f"subagent '{self.name}' response_format must define a non-empty 'properties' mapping"
            raise ConfigurationError(msg)
        for field_name, field_schema in properties.items():
            if not isinstance(field_schema, dict):
                msg = f"subagent '{self.name}' response_format property '{field_name}' must be a schema mapping"
                raise ConfigurationError(msg)
        required = self.response_format.get("required")
        if required is not None:
            if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
                msg = f"subagent '{self.name}' response_format 'required' must be a list of field names"
                raise ConfigurationError(msg)
            if unknown_fields := [item for item in required if item not in properties]:
                msg = f"subagent '{self.name}' response_format 'required' lists undeclared field(s): {unknown_fields}"
                raise ConfigurationError(msg)
        return self


class CodeInterpreterConfig(BasePydanticModel):
    """Code interpreter (JavaScript REPL) settings."""

    enabled: bool = True
    # Per-eval execution deadline in seconds, measured inside the QuickJS VM: an eval that
    # exceeds it fails. None disables the deadline, which lets a runaway eval run forever.
    timeout_seconds: float | None = 60.0
    # Maximum QuickJS heap, in mebibytes, shared across all REPL contexts.
    memory_limit_mb: float = 64.0
    # Maximum number of programmatic tool (tools.*) bridge calls one eval may make.
    max_ptc_calls: int = 256
    # Results and console output blocks are independently truncated to this many characters.
    max_result_chars: int = 4000
    # REPL state lifetime: the whole conversation, one full agent reply, or one eval call.
    mode: Literal["thread", "turn", "call"] = "thread"
    # Buffer console.log/warn/error calls into stdout blocks alongside the eval result.
    capture_console: bool = True
    # Maximum persisted REPL snapshot size, in mebibytes; None leaves it unbounded.
    max_snapshot_mb: float | None = None
    # Give the REPL access to the agent's filesystem backend via its `fs` bridge.
    # Allowed only with the sandbox agent backend (see SupervisorConfig).
    backend_access: bool = False
    # Give the REPL its dynamic subagents bridge. Off by default; enabling it is a deliberate opt-in.
    subagents: bool = False

    @model_validator(mode="after")
    def _check_timeout_seconds(self) -> "CodeInterpreterConfig":
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ConfigurationError(f"timeout_seconds must be > 0 or null, got {self.timeout_seconds}.")
        return self

    @model_validator(mode="after")
    def _check_memory_limit_mb(self) -> "CodeInterpreterConfig":
        if self.memory_limit_mb <= 0:
            raise ConfigurationError(f"memory_limit_mb must be > 0, got {self.memory_limit_mb}.")
        return self

    @model_validator(mode="after")
    def _check_max_ptc_calls(self) -> "CodeInterpreterConfig":
        if self.max_ptc_calls < 1:
            raise ConfigurationError(f"max_ptc_calls must be >= 1, got {self.max_ptc_calls}.")
        return self

    @model_validator(mode="after")
    def _check_max_result_chars(self) -> "CodeInterpreterConfig":
        if self.max_result_chars < 1:
            raise ConfigurationError(f"max_result_chars must be >= 1, got {self.max_result_chars}.")
        return self

    @model_validator(mode="after")
    def _check_max_snapshot_mb(self) -> "CodeInterpreterConfig":
        if self.max_snapshot_mb is not None and self.max_snapshot_mb <= 0:
            raise ConfigurationError(f"max_snapshot_mb must be > 0 or null, got {self.max_snapshot_mb}.")
        return self


class RubricConfig(BasePydanticModel):
    """Rubric-gated report settings. Omit the section (or set enabled: false) to disable.

    When enabled, a grader model judges the agent's response against the criteria at runtime and
    the agent revises until the grader is satisfied or the iteration cap is reached.
    """

    enabled: bool = False
    # Maximum grader iterations per response; the agent stops revising when the cap is reached
    # without a satisfied verdict.
    max_iterations: int = Field(default=3, ge=1)
    # Research budget per response: hard questions graded by the rubric tend to trigger long
    # research runs, so these caps bound the web_search calls and the distinct sites opened by
    # fetch_page, browser_visit and verify_source. Null means unlimited.
    max_searches: int | None = Field(default=None, ge=1)
    max_sites: int | None = Field(default=None, ge=1)
    # Model the grader runs on. Omit to inherit the supervisor's model.
    model: ModelConfig | None = None
    # Scope note prepended to the criteria.
    scope_note: str = ""
    # What "done" looks like for a market report; each entry is one criterion the grader judges.
    criteria: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_enabled_fields(self) -> "RubricConfig":
        if self.enabled:
            if not self.criteria:
                raise ConfigurationError("rubric criteria are required when enabled is true")
            if not self.scope_note:
                raise ConfigurationError("rubric scope_note is required when enabled is true")
        return self


class SupervisorConfig(BasePydanticModel):
    """Supervisor agent settings."""

    model: ModelConfig
    system_prompt: str
    checkpointer: CheckpointerConfig = Field(default_factory=CheckpointerConfig)
    backend: AgentBackendConfig = Field(default_factory=AgentBackendConfig)
    code_interpreter: CodeInterpreterConfig = Field(default_factory=CodeInterpreterConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    rubric: RubricConfig = Field(default_factory=RubricConfig)
    skill_bundles: list[SkillBundleConfig] = Field(default_factory=list)
    subagents: list[SubagentConfig] = Field(default_factory=list)
    capabilities: CapabilitiesConfig

    @model_validator(mode="after")
    def _check_skill_bundles(self) -> "SupervisorConfig":
        if duplicates := find_duplicates([bundle.bundle_name for bundle in self.skill_bundles]):
            msg = f"skill bundle(s) are defined more than once: {duplicates}"
            raise ConfigurationError(msg)
        return self

    @model_validator(mode="after")
    def _check_subagents(self) -> "SupervisorConfig":
        if duplicates := find_duplicates([subagent.name for subagent in self.subagents]):
            msg = f"subagent(s) are defined more than once: {duplicates}"
            raise ConfigurationError(msg)
        return self

    @model_validator(mode="after")
    def _check_code_interpreter_backend_access(self) -> "SupervisorConfig":
        if (
            self.code_interpreter.enabled
            and self.code_interpreter.backend_access
            and self.backend.kind is not AgentBackendKind.SANDBOX
        ):
            msg = "code interpreter backend access requires the sandbox agent backend"
            raise ConfigurationError(msg)
        return self

    @model_validator(mode="after")
    def _check_consolidation_requires_store(self) -> "SupervisorConfig":
        # Consolidation writes the merged document into the store's per-user memory document, so it
        # needs the store; fail loudly at startup rather than at the first consolidation run.
        if self.memory.consolidation.enabled and not self.memory.store.enabled:
            msg = (
                "memory.consolidation writes into the store's semantic memory document; "
                "set memory.store.enabled to true alongside it."
            )
            raise ConfigurationError(msg)
        return self

    @model_validator(mode="after")
    def _check_memory_postgres_requirements(self) -> "SupervisorConfig":
        # The memory store, episodic recall and consolidation read and write the agent's Postgres
        # (the store reuses the checkpointer's connection), so they need the postgres checkpointer.
        # Fail loudly at startup rather than at first memory use.
        enabled_features = [
            feature_name
            for feature_name, enabled in (
                ("memory.store", self.memory.store.enabled),
                ("memory.episodic_recall", self.memory.episodic_recall.enabled),
                ("memory.consolidation", self.memory.consolidation.enabled),
            )
            if enabled
        ]
        if enabled_features and self.checkpointer.backend is not CheckpointerBackend.POSTGRES:
            features = ", ".join(enabled_features)
            msg = (
                f"{features} require the postgres checkpointer, which they reuse for their "
                "connection; set supervisor.checkpointer.backend to postgres."
            )
            raise ConfigurationError(msg)
        return self


class MlflowObservabilityConfig(BasePydanticModel):
    """MLflow observability settings. Omit the section (or set enabled: false) to disable."""

    enabled: bool = False
    experiment_name: str = ""

    @model_validator(mode="after")
    def _check_experiment_name(self) -> "MlflowObservabilityConfig":
        if self.enabled and not self.experiment_name:
            raise ConfigurationError("experiment_name is required when enabled is true.")
        return self


class PhoenixObservabilityConfig(BasePydanticModel):
    """Phoenix observability settings. Omit the section (or set enabled: false) to disable."""

    enabled: bool = False
    project_name: str = ""

    @model_validator(mode="after")
    def _check_project_name(self) -> "PhoenixObservabilityConfig":
        if self.enabled and not self.project_name:
            raise ConfigurationError("project_name is required when enabled is true.")
        return self


class ObservabilityConfig(BasePydanticModel):
    """Observability settings. Omit the section to disable both MLflow and Phoenix."""

    mlflow: MlflowObservabilityConfig = Field(default_factory=MlflowObservabilityConfig)
    phoenix: PhoenixObservabilityConfig = Field(default_factory=PhoenixObservabilityConfig)


class IndexingConfig(BasePydanticModel):
    """Vector index (Chroma) connection settings."""

    chroma_url_env_var: str = "CHROMA_URL"
    # Default embeddings model for the indexers; an indexer may override it with its own embeddings_model.
    default_embeddings_model: ModelConfig | None = None
    # What to do when an existing collection was created with a different embeddings model:
    # fail, or re-embed the collection's records with the new model (mirrors
    # EmbeddingModelMismatchBehavior; Literal here to avoid a circular import).
    embedding_model_mismatch_behavior: Literal["raise", "migrate"] = "raise"
    # Suffix every collection name with the conversation's thread id, so each
    # conversation reads from and writes to its own collections.
    do_suffix_collection_name_with_thread_id: bool = False
    # Extra metadata recorded on every collection the agent creates.
    additional_collection_metadata: dict[str, str] = Field(default_factory=dict)


class ToolDefinitionsDebugConfig(BasePydanticModel):
    """Tool-definitions dump settings. Omit the section (or set enabled: false) to disable."""

    enabled: bool = False


class SkillsDebugConfig(BasePydanticModel):
    """Skills dump settings. Omit the section (or set enabled: false) to disable."""

    enabled: bool = False


class DebugConfig(BasePydanticModel):
    """Debug dumps written under the .debug folder. Omit the section to disable them all."""

    tool_definitions: ToolDefinitionsDebugConfig = Field(default_factory=ToolDefinitionsDebugConfig)
    skills: SkillsDebugConfig = Field(default_factory=SkillsDebugConfig)


class LoggingConfig(BasePydanticModel):
    """Agent file logging settings."""

    directory: Path = AGENT_DEFAULT_LOGS_DIR
    level: str = AGENT_DEFAULT_LOG_LEVEL
    # Rollover schedule passed to TimedRotatingFileHandler: "midnight"/"D", "H", "M", "S",
    # or "W0"-"W6" (weekly, Monday-Sunday).
    rotation_when: str = AGENT_DEFAULT_LOG_ROTATION_WHEN
    # Number of rotated log files kept alongside the current one.
    rotation_backup_count: int = AGENT_DEFAULT_LOG_ROTATION_BACKUP_COUNT
    # Size cap in megabytes that also triggers a rollover of the current log file.
    rotation_max_size_mb: float = AGENT_DEFAULT_LOG_ROTATION_MAX_SIZE_MB

    @model_validator(mode="after")
    def _check_level(self) -> "LoggingConfig":
        valid = sorted(logging.getLevelNamesMapping())
        if self.level.upper() not in logging.getLevelNamesMapping():
            raise ConfigurationError(f"level must be one of {valid}, got '{self.level}'.")
        return self

    @model_validator(mode="after")
    def _check_rotation_when(self) -> "LoggingConfig":
        if self.rotation_when.upper() not in ("S", "M", "H", "D", "MIDNIGHT") and not re.fullmatch(
            r"W[0-6]", self.rotation_when.upper()
        ):
            raise ConfigurationError(
                f"rotation_when must be one of S, M, H, D, midnight, or W0-W6, got '{self.rotation_when}'."
            )
        return self

    @model_validator(mode="after")
    def _check_rotation_backup_count(self) -> "LoggingConfig":
        if self.rotation_backup_count < 0:
            raise ConfigurationError(f"rotation_backup_count must be >= 0, got {self.rotation_backup_count}.")
        return self

    @model_validator(mode="after")
    def _check_rotation_max_size_mb(self) -> "LoggingConfig":
        if self.rotation_max_size_mb <= 0:
            raise ConfigurationError(f"rotation_max_size_mb must be > 0, got {self.rotation_max_size_mb}.")
        return self


def resolve_model_connection_details(
    model_providers: dict[str, ModelProviderConfig], model: ModelConfig, max_input_tokens_cap: int
) -> ModelConnectionDetails:
    """Resolve a model's provider into its full connection details.

    The effective window is the model's `max_input_tokens` capped at `max_input_tokens_cap`.
    """
    provider = model_providers.get(model.provider)
    if provider is None:
        available = ", ".join(sorted(model_providers))
        raise ConfigurationError(f"Unknown model provider '{model.provider}'. Available: {available}.")
    max_input_tokens = min(model.max_input_tokens, max_input_tokens_cap)
    if provider.kind == MODEL_PROVIDER_KIND_OPENAI_COMPATIBLE:
        return ModelConnectionDetails(
            model_name=model.name,
            provider=model.provider,
            max_input_tokens=max_input_tokens,
            base_url=provider.resolved_base_url,
            api_key=provider.api_key,
        )
    return ModelConnectionDetails(
        model_name=model.name,
        provider=model.provider,
        kind=MODEL_PROVIDER_KIND_BEDROCK_AWS_CREDENTIALS,
        max_input_tokens=max_input_tokens,
        region_name=provider.resolved_region_name,
        api_key=provider.api_key,
    )


class ModelsConfig(BasePydanticModel):
    """Global model settings."""

    # Global ceiling on the effective context window: conversations degrade as they grow,
    # so a model served with a larger window is capped to this. Twice the per-model default.
    max_input_tokens_cap: int = Field(default=262144, ge=1)


class ApplicationConfig(BasePydanticModel):
    """Application settings."""

    environment: str
    model_providers: dict[str, ModelProviderConfig]
    supervisor: SupervisorConfig
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)

    def get_model_connection_details(self, model: ModelConfig) -> ModelConnectionDetails:
        """Resolve a model's provider into its full connection details."""
        return resolve_model_connection_details(self.model_providers, model, self.models.max_input_tokens_cap)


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
            ApplicationConfig,
            CONFIG_DIR,
            ConfigLoaderParams(
                default_config_name=DEFAULT_CONFIG_NAME,
                debug_dir_path=debug_dir_path,
                archive_dir_path=archive_dir_path,
                archive_max_count=DEBUG_CONFIG_ARCHIVE_MAX_COUNT,
            ),
        )
    return _CONFIG_LOADER


# pylint: enable=duplicate-code


def load_config(name: str, extra_mixins: list[str] | None = None) -> ApplicationConfig:
    """Load the agent config at config/agent/<name>.yaml, applying the extra mixins on top of it."""
    try:
        return get_config_loader().load(name, extra_mixins=extra_mixins)
    except BaseConfigLoaderError as exc:
        logger.error("Failed to load config '%s'", name)
        raise ConfigurationError(str(exc)) from exc
