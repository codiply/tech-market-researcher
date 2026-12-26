"""Pydantic models for dataset records stored in assets/datasets/.

Two record families exist: scripted records (``MessageInput``) carry the conversation
turns the agent runs, and goal-based records (``GoalInput``) carry a goal an
LLM-simulated user pursues against the agent in a simulated conversation.
"""

from typing import Any

from pydantic import Field, model_validator

from tech_market_researcher.core.common import BasePydanticModel
from tech_market_researcher.core.constants import ROLE_KEY, USER_ROLE


class MessageInput(BasePydanticModel):
    """What the agent receives for a scripted record."""

    messages: list[dict[str, str]]
    context: dict[str, str] = {}

    def dump(self) -> dict[str, Any]:
        """Serialize the input for the evaluation platforms; every field travels."""
        return self.model_dump()


class GoalInput(BasePydanticModel):
    """What the simulated user receives for a goal-based record.

    The simulator drives the user model with the goal and persona, steering it
    with the simulation guidelines, for up to the record's max turns.
    """

    goal: str
    persona: str | None = None
    simulation_guidelines: str | list[str] | None = None
    context: dict[str, str] = {}

    def dump(self) -> dict[str, Any]:
        """Serialize the input for the evaluation platforms, omitting unset optionals so
        the simulated user never sees null persona or guidelines."""
        return self.model_dump(exclude_none=True)


class ExpectedToolCall(BasePydanticModel):
    """A tool call expected for a record."""

    name: str
    arguments: dict[str, object] | None = None


class PreviousConversation(BasePydanticModel):
    """A conversation replayed for the record's user before the evaluated conversation.

    A fixture (pre-test setup), not something the simulated user sees: only user-role
    messages are carried, so the agent's own past replies — and what it learned from them
    into memory — are produced by the agent during replay, not scripted.
    """

    messages: list[dict[str, str]]

    @model_validator(mode="after")
    def _validate_user_roles_only(self) -> "PreviousConversation":
        for message in self.messages:
            if message.get(ROLE_KEY) != USER_ROLE:
                raise ValueError("previous_conversations messages must be user-role only.")
        return self


class DatasetRecord(BasePydanticModel):
    """One record in a dataset YAML file."""

    unique_id: str
    input: MessageInput | GoalInput
    disabled: bool = False
    expected_response: object | None = None
    expected_facts: list[str] | None = None
    expected_tool_calls: list[ExpectedToolCall] | None = None
    guidelines: list[str] = []
    tags: dict[str, str] = {}
    source_documents: list[str] = []
    # Goal-based records only: the record's own cap on conversation turns. The
    # simulator stops early when the goal is achieved, so the cap is a budget
    # guard, not a target.
    max_turns: int | None = Field(default=None, gt=0)
    # Conversations replayed for the record's user before the evaluated conversation, so the
    # agent has real past threads (and memory) to recall. A fixture, not a simulated turn.
    previous_conversations: list[PreviousConversation] = []

    @model_validator(mode="after")
    def _validate_max_turns(self) -> "DatasetRecord":
        if self.max_turns is not None and not isinstance(self.input, GoalInput):
            raise ValueError("max_turns is only allowed on goal-based records.")
        return self
