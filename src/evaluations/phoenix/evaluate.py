"""Phoenix evaluation runner."""

import asyncio
import fnmatch
import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from phoenix.client import AsyncClient
from phoenix.client.resources.datasets import Dataset
from phoenix.client.resources.experiments.types import RanExperiment
from pydantic import Field

from evaluations.common.constants import EVALS_RUN_NAME_PREFIX
from evaluations.common.conversation import run_conversation
from evaluations.common.filtering import format_record_list
from evaluations.phoenix.configuration import PhoenixEvaluationConfig
from evaluations.phoenix.evaluators.applicability import ApplicabilityFunction
from evaluations.phoenix.evaluators.builders import build_evaluators_list
from tech_market_researcher.agents.main import TechMarketResearcherAgent, create_agent
from tech_market_researcher.core.arguments import AgentCommandLineArguments
from tech_market_researcher.core.common import BasePydanticModel
from tech_market_researcher.core.configuration import ApplicationConfig
from tech_market_researcher.core.environment import phoenix_server_uri

logger = logging.getLogger(__name__)


async def _predict_fn_for(agent: TechMarketResearcherAgent, example_input: Mapping[str, Any]) -> dict[str, Any]:
    """Run the example's turns as one agent session and return the conversation result.

    The result is ``{"response": <final reply>, "conversation": [<role, content> ...],
    "tool_calls": [{"name", "arguments"} ...]}``; the evaluators read all three (see the field
    convention in evaluations/phoenix/evaluators/).
    """
    return await run_conversation(agent, example_input)


def _run_name() -> str:
    """Build the experiment name for an evaluation, e.g. evals-20261108-103015."""
    return f"{EVALS_RUN_NAME_PREFIX}{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"


def _filter_dataset_examples(dataset: Dataset, patterns: Sequence[str]) -> Dataset:
    """Return a copy of the dataset with only the examples whose id matches a pattern.

    The patterns use fnmatch glob syntax and are matched against each example's id, the unique id
    ``<dataset>/<file>/<number>`` assigned at bootstrap; e.g. ``benchmark/records-002/1`` selects one
    example and ``benchmark/records-002/*`` every example of a file.
    """
    kept = [
        example for example in dataset.examples if any(fnmatch.fnmatch(example["id"], pattern) for pattern in patterns)
    ]
    data = dataset.to_dict()
    data["examples"] = kept
    return Dataset.from_dict(data)


def _apply_record_filters(dataset: Dataset, record_filters: Sequence[str]) -> Dataset:
    """Return the dataset examples whose id matches any of the glob patterns, if any."""
    if not record_filters:
        return dataset
    before = len(dataset.examples)
    all_ids = [example["id"] for example in dataset.examples]
    filtered = _filter_dataset_examples(dataset, record_filters)
    if not filtered.examples:
        raise ValueError(
            f"No dataset example matches the record filter(s): {', '.join(record_filters)}. "
            f"Available ids: {format_record_list(all_ids)}."
        )
    logger.info(
        "Record filter(s) %s selected %d of %d dataset example(s).",
        record_filters,
        len(filtered.examples),
        before,
    )
    return filtered


def _is_goal_example(example: Mapping[str, Any]) -> bool:
    """Whether the example is goal-based rather than scripted."""
    return "goal" in (example.get("input") or {})


def _drop_goal_examples(dataset: Dataset) -> Dataset:
    """Return a copy of the dataset without the goal-based examples.

    The conversation simulator is implemented in the MLflow harness only, so goal records
    run there only; Phoenix skips them here.
    """
    kept = [example for example in dataset.examples if not _is_goal_example(example)]
    skipped = len(dataset.examples) - len(kept)
    if skipped:
        logger.info(
            "Skipped %d goal-based example(s); simulated conversations run in the MLflow harness only.",
            skipped,
        )
    data = dataset.to_dict()
    data["examples"] = kept
    return Dataset.from_dict(data)


class PhoenixEvaluateParams(BasePydanticModel):
    """Parameters of one Phoenix evaluation run."""

    config: PhoenixEvaluationConfig
    agent_args: AgentCommandLineArguments
    config_mutations_hooks: list[Callable[[ApplicationConfig], None]]
    record_filters: list[str] = Field(default_factory=list)
    evaluator_filters: list[str] = Field(default_factory=list)


def _log_missing_evaluations(
    ran_experiment: RanExperiment,
    examples: Sequence[Mapping[str, Any]],
    applicability: Mapping[str, ApplicabilityFunction],
) -> None:
    """Log applicable evaluation results missing from the finished experiment.

    The client records a raised evaluator exception as an evaluation error, but an evaluation
    that keeps timing out past its retries is dropped without any record; comparing the
    recorded evaluation names against each example's applicability catches both. Task runs whose
    task failed carry no output, so the evaluators' gates log no evaluations for them; they are
    skipped here and counted in a separate log line, since the run itself already records the
    error.
    """
    examples_by_id: dict[str, Mapping[str, Any]] = {}
    for example in examples:
        # Task runs reference the example's node_id, not its (possibly external) id.
        examples_by_id[example["id"]] = example
        examples_by_id[example["node_id"]] = example
    recorded: dict[str, set[str]] = {}
    for evaluation in ran_experiment["evaluation_runs"]:
        recorded.setdefault(evaluation.experiment_run_id, set()).add(evaluation.name)
    missing: list[str] = []
    errored = 0
    for run in ran_experiment["task_runs"]:
        if run.get("error"):
            errored += 1
            continue
        task_example = examples_by_id.get(run["dataset_example_id"])
        if task_example is None:
            continue
        for name, applicable in applicability.items():
            if not applicable(
                input=task_example.get("input"),
                output=run.get("output"),
                expected=task_example.get("output"),
                metadata=task_example.get("metadata"),
            ):
                continue
            if name not in recorded.get(run["id"], set()):
                missing.append(f"{name} for example {task_example['id']}")
    if errored:
        logger.info(
            "Phoenix experiment %s: %d task run(s) errored; the evaluators logged no results for them.",
            ran_experiment["experiment_id"],
            errored,
        )
    if missing:
        logger.error(
            "Phoenix experiment %s is missing %d applicable evaluation result(s); the client drops "
            "timed-out evaluations without an error: %s",
            ran_experiment["experiment_id"],
            len(missing),
            ", ".join(sorted(missing)),
        )


def phoenix_evaluate(params: PhoenixEvaluateParams) -> None:
    """Evaluate the agent against the Phoenix dataset named by the config using its evaluators."""
    config = params.config
    evaluators, applicability = build_evaluators_list(config, params.evaluator_filters)

    # Phoenix's sync API runs serially; the async API's `concurrency` parameter controls how
    # many tasks and evaluations run in parallel. Unset/0 leaves the Phoenix default (3).
    # `timeout` is the per-task execution timeout in seconds; unset leaves the Phoenix
    # default (60), which cancels and re-queues agent turns that take longer than that.
    extra: dict[str, Any] = {}
    if config.harness.max_concurrent:
        extra["concurrency"] = config.harness.max_concurrent
    if config.harness.task_timeout_seconds:
        extra["timeout"] = config.harness.task_timeout_seconds

    async def run() -> None:
        # The checkpointer binds to the loop it is built on, so build the agent on the same loop.
        agent = await create_agent(params.agent_args, params.config_mutations_hooks)

        async def task(example_input: Mapping[str, Any]) -> dict[str, Any]:
            """Run the example's turns as one agent session and return the conversation result."""
            return await _predict_fn_for(agent, example_input)

        client = AsyncClient(base_url=phoenix_server_uri())
        dataset = await client.datasets.get_dataset(dataset=config.dataset_name)
        dataset = _apply_record_filters(dataset, params.record_filters)
        dataset = _drop_goal_examples(dataset)
        async with agent:
            ran_experiment = await client.experiments.run_experiment(
                dataset=dataset,
                task=task,
                evaluators=evaluators,
                experiment_name=_run_name(),
                **extra,
            )
        _log_missing_evaluations(ran_experiment, dataset.examples, applicability)

    asyncio.run(run())
