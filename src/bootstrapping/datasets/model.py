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
    """A tool call expected for a record: one call, or any of several equivalent calls.

    An ``any_of`` entry lists alternative calls, each of which satisfies the expectation on its
    own; the record is met when the agent's calls match any one alternative. Use it when more
    than one tool can fulfil the record's intent, so the expectation pins the goal rather than
    a single mechanism.
    """

    name: str | None = None
    arguments: dict[str, object] | None = None
    any_of: list[ExpectedToolCall] | None = None

    @model_validator(mode="after")
    def _validate_form(self) -> "ExpectedToolCall":
        if self.any_of:
            if self.name is not None or self.arguments is not None:
                raise ValueError("An `any_of` expected tool call must not also set `name` or `arguments`.")
            if any(alternative.any_of for alternative in self.any_of):
                raise ValueError("`any_of` alternatives must be single expected tool calls; nesting is not allowed.")
        elif self.name is None:
            raise ValueError("An expected tool call must set `name`, or `any_of` with alternative calls.")
        return self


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


class BackgroundProcessTrigger(BasePydanticModel):
    """One agent background process a record runs around its evaluated conversation.

    The record opts into the process explicitly; a record that does not declare one never runs
    it. The process name matches one of the agent's background-process names. The eval harness
    always waits for a declared process to finish before the next step.
    """

    name: str


class BackgroundProcessHooks(BasePydanticModel):
    """The background processes a record runs around its evaluated conversation.

    ``before_conversation`` runs after the record's previous-conversation setup and before the
    evaluated conversation, so the conversation starts with the processes' effects (e.g. the
    consolidated memory). ``after_conversation`` runs after the evaluated conversation, so its
    effects (e.g. the memory the conversation left behind) can be judged afterwards. Both are
    empty by default: a record runs only the processes it declares.
    """

    before_conversation: list[BackgroundProcessTrigger] = []
    after_conversation: list[BackgroundProcessTrigger] = []


class DatasetRecord(BasePydanticModel):
    """One record in a dataset YAML file."""

    unique_id: str
    input: MessageInput | GoalInput
    disabled: bool = False
    expected_response: object | None = None
    expected_facts: list[str] | None = None
    expected_tool_calls: list[ExpectedToolCall] | None = None
    # Natural-language expectations about the user's memory document, judged against it after the
    # conversation (and its after-conversation background processes) by the expected_memory
    # scorer/evaluator. Not an assertion on the conversation itself.
    expected_memory: list[str] | None = None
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
    # The agent background processes to run around the evaluated conversation, per hook phase.
    background_processes: BackgroundProcessHooks = Field(default_factory=BackgroundProcessHooks)

    @model_validator(mode="after")
    def _validate_max_turns(self) -> "DatasetRecord":
        if self.max_turns is not None and not isinstance(self.input, GoalInput):
            raise ValueError("max_turns is only allowed on goal-based records.")
        return self

    @model_validator(mode="after")
    def _validate_no_user_id_in_context(self) -> "DatasetRecord":
        if "user_id" in self.input.context:
            msg = (
                "The input context must not set user_id: every record runs as its own eval user "
                "(derived from its unique id and the run id), so a record-pinned user would let "
                "two records share one user and contaminate each other's memory."
            )
            raise ValueError(msg)
        return self
