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

from evaluations.common.constants import EVALS_RUN_NAME_PREFIX, EVALS_USER_ID
from evaluations.common.conversation import is_goal_record, run_conversation
from evaluations.common.eval_user import build_eval_user_id
from evaluations.common.filtering import format_record_list, matches_any_pattern
from evaluations.common.replay import replay_previous_conversations
from evaluations.phoenix.configuration import PhoenixEvaluationConfig
from evaluations.phoenix.evaluators.applicability import ApplicabilityFunction
from evaluations.phoenix.evaluators.builders import EvaluatorType, build_evaluators_list
from evaluations.phoenix.evaluators.session import SessionEvaluatorType, build_session_evaluators_list
from evaluations.phoenix.simulator import resolve_max_turns, simulate_conversation
from tech_market_researcher.agents.main import TechMarketResearcherAgent, create_agent
from tech_market_researcher.core.arguments import AgentCommandLineArguments
from tech_market_researcher.core.collection_utils import partition
from tech_market_researcher.core.common import BasePydanticModel
from tech_market_researcher.core.configuration import ApplicationConfig
from tech_market_researcher.core.environment import phoenix_server_uri

logger = logging.getLogger(__name__)


async def _predict_fn_for(agent: TechMarketResearcherAgent, example_input: Mapping[str, Any]) -> dict[str, Any]:
    """Run the example's turns as one agent session and return the conversation result.

    The result is ``{"response": <final reply>, "conversation": [<role, content> ...],
    "tool_calls": [{"name", "arguments"} ...], "tool_results": [{"name", "result"} ...]}``; the
    evaluators read these (see the field convention in evaluations/phoenix/evaluators/). The
    harness adds the agent's ``available_tools`` description on top (see ``task`` below).
    """
    return await run_conversation(agent, example_input)


def _run_name(run_id: str) -> str:
    """Build the experiment name for an evaluation, e.g. evals-20261108-103015-a1b2c3d4.

    The run id keeps concurrent runs' names distinct even when they start in the same second.
    """
    return f"{EVALS_RUN_NAME_PREFIX}{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{run_id}"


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


def _validate_evaluator_filters(evaluator_filters: Sequence[str]) -> None:
    """Raise when the filters match no evaluator name in either the record or session family.

    Each family's builder tolerates a filter that selects none of its evaluators (the other
    family may still have matches), so the typo check happens once here, over both families.
    """
    if not evaluator_filters:
        return
    names = [evaluator_type.value for evaluator_type in EvaluatorType] + [
        session_type.value for session_type in SessionEvaluatorType
    ]
    if not any(matches_any_pattern(name, evaluator_filters) for name in names):
        raise ValueError(
            f"No evaluator matches the evaluator filter(s): {', '.join(evaluator_filters)}. "
            f"Available names: {format_record_list(names)}."
        )


class PhoenixEvaluateParams(BasePydanticModel):
    """Parameters of one Phoenix evaluation run."""

    config: PhoenixEvaluationConfig
    agent_args: AgentCommandLineArguments
    config_mutations_hooks: list[Callable[[ApplicationConfig], None]]
    record_filters: list[str] = Field(default_factory=list)
    evaluator_filters: list[str] = Field(default_factory=list)
    run_id: str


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
    _validate_evaluator_filters(params.evaluator_filters)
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
        client = AsyncClient(base_url=phoenix_server_uri())
        dataset = await client.datasets.get_dataset(dataset=config.dataset_name)
        dataset = _apply_record_filters(dataset, params.record_filters)
        goal_examples, scripted_examples = partition(
            dataset.examples, lambda example: is_goal_record(example.get("input"))
        )
        logger.info(
            "Running %d scripted and %d goal-based example(s) from dataset '%s'.",
            len(scripted_examples),
            len(goal_examples),
            config.dataset_name,
        )
        if not goal_examples and not evaluators:
            raise ValueError(
                "The evaluator filter(s) select session evaluators only, but the dataset contains no "
                "goal-based examples, so nothing would be evaluated."
            )
        # Goal-based examples run through the conversation simulator, which needs the simulated
        # user model and turn cap from the config; scripted examples run as their turns directly.
        simulator = config.simulator
        if goal_examples:
            if simulator is None:
                raise ValueError(
                    f"The dataset contains {len(goal_examples)} goal-based example(s), but the config has no "
                    "'simulator' section; set the simulated user model and turn cap to run them."
                )
            session_evaluators, session_applicability = build_session_evaluators_list(config, params.evaluator_filters)
            # The experiment registry keys evaluators by name, so a record-level and a session-level
            # evaluator sharing a name would silently drop one of the pair; the two families must
            # stay name-disjoint.
            overlapping = set(applicability) & set(session_applicability)
            if overlapping:
                raise ValueError(
                    "Record-level and session-level evaluators share names, which the experiment "
                    f"registry cannot keep apart: {', '.join(sorted(overlapping))}."
                )
            evaluators.extend(session_evaluators)
            applicability.update(session_applicability)
            logger.info(
                "Simulating %d conversation(s) with the user model '%s' (max %d turn(s)).",
                len(goal_examples),
                simulator.user_model_name,
                simulator.max_turns,
            )

        async def task(  # pylint: disable-next=redefined-builtin
            input: Mapping[str, Any],
            metadata: Mapping[str, Any] | None = None,
        ) -> dict[str, Any]:
            """Run the example: its scripted turns, or a simulated conversation for goal-based ones.

            The example's eval user id is derived from its unique id and the run id, so the
            record runs as its own user and its memory cannot leak from another record or run. A
            record's previous conversations are replayed for that user before the evaluated one.
            """
            unique_id = str((metadata or {}).get("unique_id") or "")
            # Fall back to the default evals user when the example carries no unique id (the
            # metadata is always set at bootstrap, so this is only a safety net), mirroring the
            # MLflow harness.
            eval_user_id = build_eval_user_id(unique_id, params.run_id) if unique_id else EVALS_USER_ID
            # Inject the eval user id into the example's context so build_runtime_context picks it
            # up; a record that sets its own user_id keeps its value (the record context wins).
            example_input = dict(input)
            context = dict(example_input.get("context") or {})
            context.setdefault("user_id", eval_user_id)
            example_input["context"] = context
            previous_conversations = (metadata or {}).get("previous_conversations") or []
            if previous_conversations:
                await replay_previous_conversations(agent, previous_conversations, eval_user_id)
            if is_goal_record(example_input):
                # Reached only for goal examples, which require a simulator (validated above).
                assert simulator is not None
                result = await simulate_conversation(
                    agent,
                    example_input,
                    resolve_max_turns(metadata, simulator.max_turns),
                    simulator.user_model_name,
                    config.harness.llm_timeout_seconds,
                )
            else:
                result = await _predict_fn_for(agent, example_input)
            # The tool evaluators judge the agent's calls against the tools it had; the agent
            # exposes them as a rendered description, identical for every example.
            result["available_tools"] = agent.available_tools or ""
            return result

        async with agent:
            ran_experiment = await client.experiments.run_experiment(
                dataset=dataset,
                task=task,
                evaluators=evaluators,
                experiment_name=_run_name(params.run_id),
                **extra,
            )
        _log_missing_evaluations(ran_experiment, dataset.examples, applicability)

    asyncio.run(run())
