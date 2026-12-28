"""Pydantic model for Phoenix dataset examples."""

from pydantic import BaseModel

from bootstrapping.datasets.model import DatasetRecord


class PhoenixExample(BaseModel):
    """One example in a Phoenix dataset, as sent by the upload API."""

    example_id: str
    input: dict[str, object]
    output: dict[str, object] = {}
    metadata: dict[str, object] = {}

    @staticmethod
    def to_payload(name: str, examples: list[PhoenixExample]) -> dict:
        """Build the /v1/datasets/upload payload for the given examples."""
        return {
            "name": name,
            "inputs": [example.input for example in examples],
            "outputs": [example.output for example in examples],
            "metadata": [example.metadata for example in examples],
            "example_ids": [example.example_id for example in examples],
        }


def to_phoenix_example(record: DatasetRecord) -> PhoenixExample:
    """Map a local dataset record to its Phoenix representation.

    Guidelines, tags and (for goal-based records) the max_turns cap go to example metadata;
    the expectations go to the example output (the record's expected/reference output). The
    evaluations read both places back: see the field convention documented in
    evaluations/phoenix/evaluators/extractors.py.
    """
    metadata: dict[str, object] = {}
    if record.guidelines:
        metadata["guidelines"] = record.guidelines
    if record.tags:
        metadata["tags"] = record.tags
    if record.source_documents:
        metadata["source_documents"] = record.source_documents
    # The example's unique id, used by the eval harness to derive the record's eval user id.
    metadata["unique_id"] = record.unique_id
    # A record's previous conversations are replayed for its user before the evaluated
    # conversation; carried as example metadata so the harness can read them back.
    if record.previous_conversations:
        metadata["previous_conversations"] = [
            conversation.model_dump() for conversation in record.previous_conversations
        ]
    # The record's background-process hooks around the evaluated conversation, read back by the
    # harness per example; examples that declare no processes carry no hooks.
    if record.background_processes.before_conversation or record.background_processes.after_conversation:
        metadata["background_processes"] = record.background_processes.model_dump()
    # A goal-based record's max_turns cap is stored as example metadata, not as an expectation:
    # the harness reads it as run metadata to bound the simulated conversation, mirroring the
    # MLflow harness reading the record's max_turns tag.
    if record.max_turns is not None:
        metadata["max_turns"] = record.max_turns
    output: dict[str, object] = {}
    if record.expected_response:
        output["expected_response"] = record.expected_response
    if record.expected_facts:
        output["expected_facts"] = record.expected_facts
    if record.expected_memory:
        output["expected_memory"] = record.expected_memory
    if record.expected_tool_calls:
        output["expected_tool_calls"] = [call.model_dump(exclude_none=True) for call in record.expected_tool_calls]
    return PhoenixExample(
        example_id=record.unique_id,
        input=record.input.dump(),
        output=output,
        metadata=metadata,
    )
