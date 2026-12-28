"""Shared models and helpers used across the package."""

from datetime import datetime
from typing import Any, Protocol
from uuid import uuid4

from deepagents.middleware import RUBRIC_GRADER_MESSAGE_SOURCE
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict, Field, model_validator


class AsyncReleasableResource(Protocol):  # pylint: disable=too-few-public-methods
    """An object holding async resources, released by awaiting its close() method."""

    async def close(self) -> None:
        """Release the held resources."""
        ...


# User ids must start with a letter, then contain only alphanumeric characters, underscores and hyphens.
USER_ID_PATTERN = r"^[A-Za-z][A-Za-z0-9_-]*$"
# Session ids may only contain alphanumeric characters, underscores and hyphens.
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]+$"


class BasePydanticModel(BaseModel):
    """Base for all pydantic models; unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


type SessionId = str


class UserSession(BasePydanticModel):
    """A stored agent session owned by a single user."""

    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    # Time of the session's most recent checkpoint, timezone-aware UTC.
    last_activity_at: datetime


class AgentRuntimeContext(BaseModel):
    """Per-run runtime context passed to agents on every invocation."""

    user_id: str = Field(pattern=USER_ID_PATTERN)
    session_id: str | None = None
    time_zone: str

    @model_validator(mode="before")
    @classmethod
    def _generate_new_session_id(cls, data: Any) -> Any:
        """Generate a fresh session id when it is omitted or passed as None, so each run starts its own thread."""
        if isinstance(data, dict) and data.get("session_id") is None:
            data = {**data, "session_id": str(uuid4())}
        return data

    @property
    def thread_id(self) -> str:
        """Conversation key."""
        return f"{self.user_id}:{self.session_id}"


def is_rubric_grader_message(message: BaseMessage) -> bool:
    """Whether the message is synthetic feedback injected by the rubric grader rather than a real user turn."""
    return (
        message.name == RUBRIC_GRADER_MESSAGE_SOURCE
        or message.additional_kwargs.get("lc_source") == RUBRIC_GRADER_MESSAGE_SOURCE
    )


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate text to max_chars on a character boundary, marking the cut."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"
