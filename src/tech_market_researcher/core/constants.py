"""Application-wide constants."""

import re
from importlib.metadata import version
from pathlib import Path
from typing import Final

PACKAGE_VERSION = version("tech-market-researcher")
PROJECT_NAME = "tech-market-researcher"

BASE_DEBUG_DIR_PATH = Path(".debug")
# Folders under BASE_DEBUG_DIR_PATH for rendered configs: the latest debug dump and the timestamped archives.
DEBUG_CONFIG_FOLDER = "config"
DEBUG_CONFIG_LATEST_FOLDER = "latest"
DEBUG_CONFIG_ARCHIVE_FOLDER = "archive"
# Maximum number of timestamped config archives to keep per loader; older ones are pruned.
DEBUG_CONFIG_ARCHIVE_MAX_COUNT = 1000
# Folder under BASE_DEBUG_DIR_PATH for the agent's debug dumps, and the file the tool definitions are written to.
DEBUG_AGENT_FOLDER = "agent"
DEBUG_TOOL_DEFINITIONS_FOLDER = "tool-definitions"
TOOL_DEFINITIONS_FILE_NAME = "tool-definitions.json"
DEBUG_SKILLS_FOLDER = "skills"
SKILLS_FILE_NAME = "skills.md"

# On-disk directory the agent's filesystem tools are rooted at (virtual mode).
AGENT_BACKEND_ROOT_DIR = Path(".storage/agent/backend")
# Default persistent memory locations. The files root is the agent's own storage area; the policy
# directory is a repo asset shipped with the agent.
AGENT_MEMORY_ROOT_DIR = Path(".storage/agent/memory")
AGENT_MEMORY_POLICY_DIR = Path("assets/memory-policy")
# Defaults for the agent's file logging (see LoggingConfig).
AGENT_DEFAULT_LOGS_DIR = Path(".storage/agent/logs")
AGENT_DEFAULT_LOG_LEVEL = "INFO"
AGENT_DEFAULT_LOG_ROTATION_WHEN = "midnight"
AGENT_DEFAULT_LOG_ROTATION_BACKUP_COUNT = 14
AGENT_DEFAULT_LOG_ROTATION_MAX_SIZE_MB = 10.0
AGENT_LOG_FILE_NAME = "agent.log"
# Maximum size of a single file the agent can read, in megabytes.
AGENT_BACKEND_MAX_FILE_SIZE_MB = 10
# Hardening for the Kubernetes exec path: exec calls are serialized (the library's exec
# websocket monkey-patches the shared API client) and transient transport failures are
# retried before the error reaches the agent.
K8S_EXEC_MAX_ATTEMPTS = 3
K8S_EXEC_RETRY_BACKOFF_SECONDS = 0.5
# Maximum number of tools a single subagent may be configured with. deepagents itself imposes no
# cap (it only advises keeping subagent tool sets minimal), so this is our own convention: subagents
# are meant to be focused workers, and a subagent that needs many tools is probably doing the
# supervisor's job.
AGENT_SUBAGENT_MAX_TOOLS = 5
# On-disk directory holding skill bundles, laid out as <bundle>/<version>/<skill>.
SKILL_BUNDLES_DIR = Path("assets") / "skill-bundles"
# Directory under the agent's backend root where enabled skill bundles are materialized.
SKILLS_BACKEND_DIR = "skills"

# Env var enabling the dump of rendered configs under BASE_DEBUG_DIR_PATH (True/true/1).
DEBUG_DUMP_RENDERED_CONFIGS_ENV_VAR = "DEBUG_DUMP_RENDERED_CONFIGS"
# Env var enabling the archiving of rendered config dumps into the archive folder (True/true/1).
ARCHIVE_RENDERED_CONFIGS_ENV_VAR = "ARCHIVE_RENDERED_CONFIGS"

DEFAULT_CONFIG_NAME = "dev"
# Checkpoint keys for tagging conversations per user.
AGENT_CHECKPOINT_THREAD_ID_KEY = "thread_id"
AGENT_CHECKPOINT_USER_ID_METADATA_KEY = "tech_market_researcher.user_id"

# Memory route prefixes on the composite backend. The composite backend matches routes by longest
# prefix, so the store routes and the per-user files route never collide.
AGENT_MEMORY_USERS_ROUTE = "/memories/users/"
AGENT_MEMORY_STORE_USER_ROUTE = "/memories/store/user/"
AGENT_MEMORY_STORE_AGENT_ROUTE = "/memories/store/agent/"

# The org-level policy memory is read-only for the agent: deny every write operation below this
# route. Globstar matching (wcmatch) lets the pattern cover files and nested directories alike.
AGENT_MEMORY_POLICY_ROUTE = "/memories/policy/"
AGENT_MEMORY_POLICY_WRITE_DENY_PATTERN = "/memories/policy/**"

# Memory sources injected into the agent's system prompt by the memory middleware. The store and
# policy sources are static; the user-file sources carry the {user_id} placeholder, which the
# middleware resolves per invocation from the runtime context.
AGENT_MEMORY_USER_ID_PLACEHOLDER = "{user_id}"
AGENT_MEMORY_USER_FILE_NAMES = ("interests.md", "portfolio.md", "preferences.md")
# File name of the semantic memory documents in the store.
AGENT_MEMORY_STORE_FILE_NAME = "AGENTS.md"
AGENT_MEMORY_STORE_USER_SOURCE = AGENT_MEMORY_STORE_USER_ROUTE + AGENT_MEMORY_STORE_FILE_NAME
AGENT_MEMORY_STORE_AGENT_SOURCE = AGENT_MEMORY_STORE_AGENT_ROUTE + AGENT_MEMORY_STORE_FILE_NAME
AGENT_MEMORY_POLICY_SOURCE = AGENT_MEMORY_POLICY_ROUTE + "AGENTS.md"

# Store namespaces for the semantic memory. User memory is scoped per user; agent memory (learned
# heuristics) is shared across the whole agent deployment.
AGENT_MEMORY_STORE_USERS_NAMESPACE = ("memories", "users")
AGENT_MEMORY_STORE_AGENTS_NAMESPACE = ("memories", "agents")

# Episodic recall (search_past_conversations) limits, in characters: the per-message truncation for
# the ranking prompt digest and for the tool result the agent sees.
AGENT_EPISODIC_RECALL_DIGEST_MAX_CHARS = 400
AGENT_EPISODIC_RECALL_RESULT_MAX_CHARS = 600
# Memory consolidation (the memory_consolidation background process) prompt limits, in characters:
# the per-message truncation of the conversation turns and the cap on the whole rendered transcript.
AGENT_MEMORY_CONSOLIDATION_MESSAGE_MAX_CHARS = 2000
AGENT_MEMORY_CONSOLIDATION_TRANSCRIPT_MAX_CHARS = 60000
# Name of the background memory consolidation process, registered on the agent wrapper and
# triggerable through TechMarketResearcherAgent.run_background_process.
BACKGROUND_PROCESS_MEMORY_CONSOLIDATION = "memory_consolidation"
# Name of the all-users memory consolidation sweep. A separate process, so the per-user one can
# never sweep every user by accident (e.g. from an eval record or a caller without a user id).
BACKGROUND_PROCESS_MEMORY_CONSOLIDATION_ALL_USERS = "memory_consolidation_all_users"
# Seconds close() waits for in-flight background processes before cancelling them.
BACKGROUND_PROCESS_SHUTDOWN_TIMEOUT_SECONDS = 60.0

DEFAULT_USER_ID = "codiply"
DEFAULT_TIME_ZONE = "Europe/Madrid"

# Roles of the messages in a conversation (dataset records and agent transcripts).
ROLE_KEY = "role"
USER_ROLE = "user"
ASSISTANT_ROLE = "assistant"

# Provider kind reached over HTTP with a base URL and API key (see ModelProviderConfig).
MODEL_PROVIDER_KIND_OPENAI_COMPATIBLE: Final = "openai_compatible"
# Provider kind calling AWS Bedrock via boto3's default credential chain (see ModelProviderConfig).
MODEL_PROVIDER_KIND_BEDROCK_AWS_CREDENTIALS: Final = "bedrock_aws_credentials"

# Postgres identifiers are capped at 63 bytes, and schema names are interpolated
# into DDL, so they must be plain identifiers within that limit.
POSTGRES_SCHEMA_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
