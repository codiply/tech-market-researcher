"""Phoenix evaluation runner."""

import asyncio
import fnmatch
import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from phoenix.client import AsyncClient
from phoenix.client.resources.datasets import Dataset
from phoenix.client.resources.experiments.types import Evaluator as ClientEvaluator
from phoenix.client.resources.experiments.types import RanExperiment
from pydantic import Field, ValidationError

from bootstrapping.datasets.model import BackgroundProcessHooks
from evaluations.common.background import run_background_processes
from evaluations.common.constants import EVALS_RUN_NAME_PREFIX
from evaluations.common.conversation import is_goal_record, run_conversation
from evaluations.common.eval_user import build_eval_user_id
from evaluations.common.filtering import format_record_list, matches_any_pattern
from evaluations.common.replay import replay_previous_conversations
from evaluations.phoenix.configuration import PhoenixEvaluationConfig, SimulatorConfig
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


def _example_background_hooks(metadata: Mapping[str, Any] | None) -> BackgroundProcessHooks:
    """The example's background-process hooks, from its metadata (empty when absent)."""
    raw = (metadata or {}).get("background_processes")
    if not raw:
        return BackgroundProcessHooks()
    try:
        return BackgroundProcessHooks.model_validate(raw)
    except ValidationError as exc:
        msg = (
            f"Example {(metadata or {}).get('unique_id')} has an invalid background_processes "
            "metadata. The bootstrap upload validates records, so the dataset must have been "
            "altered after upload; re-upload it."
        )
        raise ValueError(msg) from exc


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


def _example_input_for_eval_user(
    example_input: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    run_id: str,
) -> tuple[dict[str, Any], str]:
    """The example input rewritten to run as its own eval user, plus that user's id.

    The eval user id is derived from the example's unique id and the run id, so the record runs as
    its own user and its memory cannot leak from another record or run. The id is injected into the
    example's context so build_runtime_context picks it up; it always wins: every example runs as
    its own user, so an example cannot pin one. The dataset loader rejects a context user_id; a
    hand-uploaded example's value is overridden here with a warning.
    """
    unique_id = str((metadata or {}).get("unique_id") or "")
    # Validated up front for every example; the guard keeps a hand-crafted task call from ever
    # landing on a shared fallback user.
    if not unique_id:
        raise ValueError("An example carries no unique_id, but every example must run as its own generated eval user.")
    eval_user_id = build_eval_user_id(unique_id, run_id)
    rewritten = dict(example_input)
    context = dict(rewritten.get("context") or {})
    if "user_id" in context:
        logger.warning(
            "Example %s sets a user_id in its context; the eval user id overrides it.",
            unique_id,
        )
    context["user_id"] = eval_user_id
    rewritten["context"] = context
    return rewritten, eval_user_id


def _build_session_evaluators_for_goal_examples(
    config: PhoenixEvaluationConfig,
    evaluator_filters: Sequence[str],
    goal_examples: Sequence[Mapping[str, Any]],
    record_applicability: Mapping[str, ApplicabilityFunction],
) -> tuple[SimulatorConfig | None, list[ClientEvaluator], dict[str, ApplicabilityFunction]]:
    """The simulator and session-level evaluators for a run's goal-based examples.

    Returns empty session evaluators and a ``None`` simulator when the dataset has no goal-based
    examples. Otherwise requires a simulator section in the config and checks that the two
    evaluator families stay name-disjoint: the experiment registry keys evaluators by name, so a
    record-level and a session-level evaluator sharing a name would silently drop one of the pair.
    """
    if not goal_examples:
        return None, [], {}
    simulator = config.simulator
    if simulator is None:
        raise ValueError(
            f"The dataset contains {len(goal_examples)} goal-based example(s), but the config has no "
            "'simulator' section; set the simulated user model and turn cap to run them."
        )
    session_evaluators, session_applicability = build_session_evaluators_list(config, evaluator_filters)
    overlapping = set(record_applicability) & set(session_applicability)
    if overlapping:
        raise ValueError(
            "Record-level and session-level evaluators share names, which the experiment "
            f"registry cannot keep apart: {', '.join(sorted(overlapping))}.",
        )
    logger.info(
        "Simulating %d conversation(s) with the user model '%s' (max %d turn(s)).",
        len(goal_examples),
        simulator.user_model_name,
        simulator.max_turns,
    )
    return simulator, session_evaluators, session_applicability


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


def _experiment_run_kwargs(config: PhoenixEvaluationConfig) -> dict[str, Any]:
    """The Phoenix experiment-run kwargs derived from the harness config.

    Phoenix's sync API runs serially; the async API's `concurrency` parameter controls how many
    tasks and evaluations run in parallel. Unset/0 leaves the Phoenix default (3). `timeout` is the
    per-task execution timeout in seconds; unset leaves the Phoenix default (60), which cancels and
    re-queues agent turns that take longer than that.
    """
    extra: dict[str, Any] = {}
    if config.harness.max_concurrent:
        extra["concurrency"] = config.harness.max_concurrent
    if config.harness.task_timeout_seconds:
        extra["timeout"] = config.harness.task_timeout_seconds
    return extra


def _validate_example_unique_ids(examples: Sequence[Mapping[str, Any]]) -> None:
    """Raise when an example carries no unique id.

    Every example runs as its own generated eval user, derived from its unique id and the run id;
    an example without one has no user to generate it for, so the run fails instead of sharing a
    fallback user with any other example.
    """
    for example in examples:
        if not (example.get("metadata") or {}).get("unique_id"):
            raise ValueError(
                f"Example {example.get('id')} carries no unique_id metadata, but every example must "
                "run as its own generated eval user. Re-upload the dataset through the bootstrap, "
                "which stamps every example."
            )


def _validate_goal_examples(goal_examples: Sequence[Mapping[str, Any]]) -> None:
    """Raise when a goal-based example declares something the scripted-only evaluator cannot judge.

    The expected_memory evaluator judges scripted examples only, and the memory document it judges
    is attached after the task run, so goal-based examples cannot declare the memory expectations or
    the after-conversation processes that feed them; mirrors the MLflow harness.
    """
    for example in goal_examples:
        hooks = _example_background_hooks(example.get("metadata"))
        example_id = example.get("id")
        if hooks.after_conversation:
            raise ValueError(
                f"Example {example_id} is goal-based and declares after_conversation background "
                "processes, but the expected_memory evaluator judges scripted examples only; "
                "move the example to scripted turns or drop the declaration."
            )
        if (example.get("output") or {}).get("expected_memory"):
            raise ValueError(
                f"Example {example_id} is goal-based and declares expected_memory, but the "
                "expected_memory evaluator judges scripted examples only; move the example to "
                "scripted turns or drop the declaration."
            )


def phoenix_evaluate(params: PhoenixEvaluateParams) -> None:
    """Evaluate the agent against the Phoenix dataset named by the config using its evaluators."""
    config = params.config
    _validate_evaluator_filters(params.evaluator_filters)
    evaluators, applicability = build_evaluators_list(config, params.evaluator_filters)

    extra = _experiment_run_kwargs(config)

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
        _validate_example_unique_ids(dataset.examples)
        _validate_goal_examples(goal_examples)
        simulator, session_evaluators, session_applicability = _build_session_evaluators_for_goal_examples(
            config, params.evaluator_filters, goal_examples, applicability
        )
        if not goal_examples and not evaluators:
            raise ValueError(
                "The evaluator filter(s) select session evaluators only, but the dataset contains no "
                "goal-based examples, so nothing would be evaluated."
            )
        # Goal-based examples run through the conversation simulator, which needs the simulated
        # user model and turn cap from the config; scripted examples run as their turns directly.
        evaluators.extend(session_evaluators)
        applicability.update(session_applicability)

        async def task(  # pylint: disable-next=redefined-builtin
            input: Mapping[str, Any],
            metadata: Mapping[str, Any] | None = None,
        ) -> dict[str, Any]:
            """Run the example: its scripted turns, or a simulated conversation for goal-based ones.

            The example runs as its own eval user derived from its unique id and the run id (see
            ``_example_input_for_eval_user``). A record's previous conversations are replayed for
            that user before the evaluated one, and the background processes it declares run
            around the evaluated conversation.
            """
            example_input, eval_user_id = _example_input_for_eval_user(input, metadata, params.run_id)
            hooks = _example_background_hooks(metadata)
            previous_conversations = (metadata or {}).get("previous_conversations") or []
            if previous_conversations:
                await replay_previous_conversations(agent, previous_conversations, eval_user_id)
            if hooks.before_conversation:
                await run_background_processes(agent, eval_user_id, hooks.before_conversation)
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
            if hooks.after_conversation:
                await run_background_processes(agent, eval_user_id, hooks.after_conversation)
            # Attach the user's memory document after the conversation (and its after-conversation
            # processes) have run, so the expected_memory evaluator judges what the agent left in
            # memory. "" when the memory store is off.
            result["memory_document"] = await agent.read_user_memory_document(eval_user_id)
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
