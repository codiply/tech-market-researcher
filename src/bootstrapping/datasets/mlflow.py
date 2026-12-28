"""Pydantic model for MLflow evaluation dataset records."""

import hashlib
import json

from pydantic import BaseModel

from bootstrapping.datasets.model import DatasetRecord


def record_input_hash(inputs: dict) -> str:
    """Stable hash of a record's inputs; MLflow uses it as its record dedup key."""
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


class MlflowExpectations(BaseModel):
    """The expectations attached to an MLflow dataset record."""

    guidelines: list[str] | None = None
    expected_response: object | None = None
    expected_facts: list[str] | None = None
    expected_memory: list[str] | None = None
    expected_tool_calls: list[dict[str, object]] | None = None
    source_documents: list[str] | None = None


class MlflowDatasetRecord(BaseModel):
    """One record as stored in an MLflow evaluation dataset."""

    inputs: dict[str, object]
    expectations: MlflowExpectations | None = None
    tags: dict[str, str] | None = None

    def input_hash(self) -> str:
        """Stable hash of the record's inputs; MLflow uses it as its dedup key."""
        return record_input_hash(self.inputs)


def to_mlflow_record(record: DatasetRecord) -> MlflowDatasetRecord:
    """Map a local dataset record to its MLflow representation."""
    expectations = (
        MlflowExpectations(
            guidelines=record.guidelines or None,
            expected_response=record.expected_response or None,
            expected_facts=record.expected_facts or None,
            expected_memory=record.expected_memory or None,
            expected_tool_calls=(
                [call.model_dump(exclude_none=True) for call in record.expected_tool_calls]
                if record.expected_tool_calls
                else None
            ),
            source_documents=record.source_documents or None,
        )
        if (
            record.guidelines
            or record.expected_response
            or record.expected_facts
            or record.expected_memory
            or record.expected_tool_calls
            or record.source_documents
        )
        else None
    )
    # The unique_id tag is the key the evaluations' record filtering matches on. MLflow
    # deduplicates records by the hash of their inputs, so it is only unambiguous while
    # every local record has distinct inputs.
    tags = dict(record.tags or {})
    tags["unique_id"] = record.unique_id
    # A goal-based record's max_turns cap is stored as a tag, not an expectation: the
    # evals read it as run metadata to bound the simulated conversation, whereas
    # expectations are the judged criteria.
    if record.max_turns is not None:
        tags["max_turns"] = str(record.max_turns)
    # A record's previous conversations are replayed for its user before the evaluated
    # conversation. MLflow tags are str -> str, so the structured conversations are serialized
    # as JSON and parsed back by the harness; keeping them out of inputs means the simulator
    # never sees them.
    if record.previous_conversations:
        tags["previous_conversations"] = json.dumps(
            [conversation.model_dump() for conversation in record.previous_conversations]
        )
    # The record's background-process hooks around the evaluated conversation are carried the same
    # way: the harness reads them back per record, so only records that declare processes pay for them.
    if record.background_processes.before_conversation or record.background_processes.after_conversation:
        tags["background_processes"] = json.dumps(record.background_processes.model_dump())
    return MlflowDatasetRecord(
        inputs=record.input.dump(),
        expectations=expectations,
        tags=tags,
    )
