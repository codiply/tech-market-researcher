"""Custom error hierarchy of the Tech Market Researcher; every custom error of the project inherits from it."""


class BaseTechMarketResearcherError(RuntimeError):
    """Base class for every custom error of the Tech Market Researcher."""


class ConfigurationError(BaseTechMarketResearcherError):
    """Raised when user-provided configuration (CLI arguments, or model/tool settings) is invalid."""


class SkillsError(BaseTechMarketResearcherError):
    """Raised when a skill bundle or one of its skills is invalid, or when uploading a bundle to the backend fails."""


class SkillsDebugDumpError(BaseTechMarketResearcherError):
    """Raised when dumping the available-skills section to the debug folder fails."""


class ToolDefinitionsDebugDumpError(BaseTechMarketResearcherError):
    """Raised when dumping the agent's tool definitions to the debug folder fails."""


class ToolExecutionError(BaseTechMarketResearcherError):
    """Raised when the execution of an agent tool fails."""


class AgentBackendError(BaseTechMarketResearcherError):
    """Raised when the agent's backend does not support a required operation, or an operation on it fails."""


class MemoryError(BaseTechMarketResearcherError):  # pylint: disable=redefined-builtin
    """Raised when persistent memory cannot be set up, or a memory operation fails."""


class BackgroundProcessError(BaseTechMarketResearcherError):
    """Raised when a background process cannot be run, or fails."""


class BrowserUnavailableError(BaseTechMarketResearcherError):
    """Raised when the browser capability cannot start, e.g. its Chromium binary or system libraries are missing."""
