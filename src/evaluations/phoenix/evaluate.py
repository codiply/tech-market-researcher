"""Phoenix evaluation runner."""

import asyncio
import fnmatch
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from phoenix.client import AsyncClient
from phoenix.client.resources.datasets import Dataset
from pydantic import Field

from evaluations.common.constants import EVALS_RUN_NAME_PREFIX
from evaluations.common.conversation import run_conversation
from evaluations.common.filtering import format_example_list
from evaluations.phoenix.configuration import PhoenixEvaluationConfig
from evaluations.phoenix.evaluators import build_evaluators_list
from tech_market_researcher.agents.main import TechMarketResearcherAgent, create_agent
from tech_market_researcher.core.arguments import AgentCommandLineArguments
from tech_market_researcher.core.common import BasePydanticModel
from tech_market_researcher.core.configuration import ApplicationConfig

# The Phoenix REST API base; the UI/collector ports are documented in .env.
PHOENIX_SERVER_URI_ENV = "PHOENIX_SERVER_URI"

logger = logging.getLogger(__name__)


async def _predict_fn_for(agent: TechMarketResearcherAgent, record_input: Mapping[str, Any]) -> dict[str, Any]:
    """Run the record's turns as one agent session and return the conversation result.

    The result is ``{"response": <final reply>, "conversation": [<role, content> ...]}``;
    the evaluators read both places (see the field convention in evaluations/phoenix/evaluators.py).
    """
    return await run_conversation(agent, record_input)


def _run_name() -> str:
    """Build the experiment name for an evaluation, e.g. evals-20261108-103015."""
    return f"{EVALS_RUN_NAME_PREFIX}{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"


def _filter_dataset_examples(dataset: Dataset, patterns: Sequence[str]) -> Dataset:
    """Return a copy of the dataset with only the examples whose id matches a pattern.

    The patterns use fnmatch glob syntax and are matched against each example's id,
    which is the record's unique id ``<dataset>/<file>/<number>`` assigned at
    bootstrap; e.g. ``benchmark/records-002/1`` selects one record and
    ``benchmark/records-002/*`` every record of a file.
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
            f"Available ids: {format_example_list(all_ids)}."
        )
    logger.info(
        "Record filter(s) %s selected %d of %d dataset example(s).",
        record_filters,
        len(filtered.examples),
        before,
    )
    return filtered


class PhoenixEvaluateParams(BasePydanticModel):
    """Parameters of one Phoenix evaluation run."""

    config: PhoenixEvaluationConfig
    agent_args: AgentCommandLineArguments
    config_mutations_hooks: list[Callable[[ApplicationConfig], None]]
    record_filters: list[str] = Field(default_factory=list)
    evaluator_filters: list[str] = Field(default_factory=list)


def phoenix_evaluate(params: PhoenixEvaluateParams) -> None:
    """Evaluate the agent against the Phoenix dataset named by the config using its evaluators."""
    config = params.config
    evaluators = build_evaluators_list(config, params.evaluator_filters)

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

        async def task(record_input: Mapping[str, Any]) -> dict[str, Any]:
            """Run the record's turns as one agent session and return the conversation result."""
            return await _predict_fn_for(agent, record_input)

        client = AsyncClient(base_url=os.environ[PHOENIX_SERVER_URI_ENV].rstrip("/"))
        dataset = await client.datasets.get_dataset(dataset=config.dataset_name)
        dataset = _apply_record_filters(dataset, params.record_filters)
        async with agent:
            await client.experiments.run_experiment(
                dataset=dataset,
                task=task,
                evaluators=evaluators,
                experiment_name=_run_name(),
                **extra,
            )

    asyncio.run(run())
