"""MLflow evaluation runner."""

import asyncio
import fnmatch
import json
import logging
import math
import os
import threading
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any

import mlflow
from mlflow.entities import DatasetRecord
from mlflow.genai import ConversationSimulator
from mlflow.genai.evaluation.entities import EvaluationResult
from mlflow.genai.scorers import Scorer
from mlflow.pyfunc.context import Context, get_prediction_context, set_prediction_context
from mlflow.tracing.processor.base_mlflow import flush_all_batch_processors
from opentelemetry import context as otel_context
from pydantic import ConfigDict, Field, ValidationError

from bootstrapping.datasets.model import BackgroundProcessHooks
from evaluations.common.background import run_background_processes
from evaluations.common.constants import EVALS_RUN_NAME_PREFIX, EVALS_SESSION_ID_PREFIX
from evaluations.common.conversation import ensure_checkpointer, is_goal_record, run_conversation
from evaluations.common.eval_user import build_eval_user_id
from evaluations.common.filtering import format_record_list, matches_any_pattern
from evaluations.common.replay import replay_previous_conversations
from evaluations.common.runtime_context import build_runtime_context
from evaluations.mlflow.configuration import HarnessConfig, MlflowEvaluationConfig
from evaluations.mlflow.scorers.builders import ScorerType, build_scorers_list
from evaluations.mlflow.scorers.session import SessionScorerType, build_session_scorers_list
from tech_market_researcher.agents.main import TechMarketResearcherAgent, create_agent
from tech_market_researcher.core.arguments import AgentCommandLineArguments
from tech_market_researcher.core.collection_utils import partition
from tech_market_researcher.core.common import AgentRuntimeContext, BasePydanticModel
from tech_market_researcher.core.configuration import ApplicationConfig
from tech_market_researcher.core.constants import ASSISTANT_ROLE, ROLE_KEY
from tech_market_researcher.core.environment import mlflow_server_uri

logger = logging.getLogger(__name__)


def _find_dataset(client: mlflow.MlflowClient, experiment_id: str, name: str):
    """Return the dataset with the given name in the experiment."""
    for dataset in client.search_datasets(experiment_ids=[experiment_id]):
        if dataset.name == name:
            return dataset
    raise ValueError(f"Dataset '{name}' not found in experiment with id {experiment_id}.")


async def _predict_fn_for(
    agent: TechMarketResearcherAgent,
    messages: list[dict[str, str]],
    context: dict[str, str],
    prediction_context: Context | None = None,
) -> dict[str, Any]:
    """Run the record's turns as one agent session and return the full transcript.

    The result is the ``{"messages": [transcript]}`` shape: MLflow's built-in scorers parse the
    last message (the final reply), and the conversation scorers read the whole transcript
    (see the conversation scorers in evaluations/mlflow/scorers/conversation.py).

    ``prediction_context`` is the harness's prediction context captured on the calling thread;
    the agent runs on its own loop thread where the context is not set, so it is re-established
    here for the duration of the run, letting the harness find the run's trace by its request
    id to attach the assessments to.
    """
    guard = set_prediction_context(prediction_context) if prediction_context is not None else nullcontext()
    with guard:
        result = await run_conversation(agent, {"messages": messages, "context": context})
    return {"messages": result["conversation"]}


def _run_name(run_id: str) -> str:
    """Build the MLflow run name for an evaluation, e.g. evals-20261108-103015-a1b2c3d4.

    The run id keeps concurrent runs' names distinct even when they start in the same second.
    """
    return f"{EVALS_RUN_NAME_PREFIX}{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{run_id}"


def _apply_harness_env(harness: HarnessConfig) -> None:
    """Export MLflow evaluation-harness env vars from the config.

    Unset (None) values are left to the MLflow defaults.
    """
    values = {
        "MLFLOW_GENAI_EVAL_MAX_WORKERS": harness.max_workers,
        "MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS": harness.max_scorer_workers,
        "MLFLOW_GENAI_EVAL_PREDICT_RATE_LIMIT": harness.predict_rate_limit_per_second,
        "MLFLOW_GENAI_EVAL_SCORER_RATE_LIMIT": harness.scorer_rate_limit_per_second,
        "MLFLOW_GENAI_EVAL_MAX_RETRIES": harness.max_retries,
        "MLFLOW_GENAI_EVAL_LLM_TIMEOUT": harness.llm_timeout_seconds,
        # The simulator runs conversations on its own thread pool, so the predict worker
        # cap does not reach it; mirror it so goal-based conversations respect it too.
        "MLFLOW_GENAI_SIMULATOR_MAX_WORKERS": harness.max_workers,
    }
    for name, value in values.items():
        if value is not None:
            os.environ[name] = str(value)


def _filter_dataset_records(records: list[DatasetRecord], patterns: Sequence[str]) -> list[DatasetRecord]:
    """Return the records whose unique id matches a pattern.

    The patterns use fnmatch glob syntax and are matched against each record's unique id
    ``<dataset>/<file>/<number>`` assigned at bootstrap; e.g. ``benchmark/records-002/1``
    selects one record and ``benchmark/records-002/*`` every record of a file.
    """
    return [
        record
        for record in records
        if (unique_id := (record.tags or {}).get("unique_id"))
        and any(fnmatch.fnmatch(unique_id, pattern) for pattern in patterns)
    ]


def _apply_record_filters(records: list[DatasetRecord], record_filters: Sequence[str]) -> list[DatasetRecord]:
    """Return the records whose unique id matches any of the glob patterns, if any."""
    if not record_filters:
        return records
    before = len(records)
    all_ids = [(record.tags or {}).get("unique_id") or "(no unique_id)" for record in records]
    filtered = _filter_dataset_records(records, record_filters)
    if not filtered:
        raise ValueError(
            f"No dataset record matches the record filter(s): {', '.join(record_filters)}. "
            f"Available unique ids: {format_record_list(all_ids)}."
        )
    logger.info(
        "Record filter(s) %s selected %d of %d dataset record(s).",
        record_filters,
        len(filtered),
        before,
    )
    return filtered


def _validate_scorer_filters(scorer_filters: Sequence[str]) -> None:
    """Raise when the filters match no scorer name in either the record or session family.

    Each family's builder tolerates a filter that selects none of its scorers (the other
    family may still have matches), so the typo check happens once here, over both families.
    """
    if not scorer_filters:
        return
    names = [scorer_type.value for scorer_type in ScorerType] + [
        session_type.value for session_type in SessionScorerType
    ]
    if not any(matches_any_pattern(name, scorer_filters) for name in names):
        raise ValueError(
            f"No scorer matches the scorer filter(s): {', '.join(scorer_filters)}. "
            f"Available names: {format_record_list(names)}."
        )


def _record_max_turns(record: DatasetRecord, cap: int) -> int:
    """Return the record's conversation-turn cap: the record's own max_turns tag, or the cap."""
    tag = (record.tags or {}).get("max_turns")
    if tag is None:
        return cap
    try:
        return min(int(tag), cap)
    except ValueError:
        logger.warning(
            "Record %s has a non-integer max_turns tag '%s'; using the cap.",
            (record.tags or {}).get("unique_id"),
            tag,
        )
        return cap


def _is_goal_record(record: DatasetRecord) -> bool:
    """Whether the record is goal-based (drives a simulated conversation) rather than scripted."""
    return is_goal_record(record.inputs)


def _eval_user_id(record: DatasetRecord, run_id: str) -> str:
    """The eval user id for a record, derived from its unique id tag and the run id.

    The id encodes the record, so the record runs as its own user and its memory cannot leak from
    another record or run. The record must carry a unique id tag (always set at bootstrap); a
    record without one raises, so no two records can ever share a user.
    """
    unique_id = (record.tags or {}).get("unique_id")
    if not unique_id:
        msg = (
            "A record carries no unique_id tag, but every record must run as its own generated "
            "eval user. Re-upload the dataset through the bootstrap, which stamps every record."
        )
        raise ValueError(msg)
    return build_eval_user_id(unique_id, run_id)


def _record_previous_conversations(record: DatasetRecord) -> list[dict[str, str]]:
    """The record's previous conversations, parsed from its JSON tag (empty when absent)."""
    raw = (record.tags or {}).get("previous_conversations")
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Record %s has a malformed previous_conversations tag; ignoring it.", _unique_id(record))
        return []
    if not isinstance(parsed, list):
        logger.warning("Record %s has a non-list previous_conversations tag; ignoring it.", _unique_id(record))
        return []
    return [conversation for conversation in parsed if isinstance(conversation, dict)]


def _record_background_hooks(record: DatasetRecord) -> BackgroundProcessHooks:
    """The record's background-process hooks, parsed from its JSON tag (empty when absent)."""
    raw = (record.tags or {}).get("background_processes")
    if not raw:
        return BackgroundProcessHooks()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        msg = (
            f"Record {_unique_id(record)} has a malformed background_processes tag. The bootstrap "
            "upload validates records, so the dataset must have been altered after upload; "
            "re-upload it."
        )
        raise ValueError(msg) from exc
    try:
        return BackgroundProcessHooks.model_validate(parsed)
    except ValidationError as exc:
        msg = (
            f"Record {_unique_id(record)} has an invalid background_processes tag. The bootstrap "
            "upload validates records, so the dataset must have been altered after upload; "
            "re-upload it."
        )
        raise ValueError(msg) from exc


def _unique_id(record: DatasetRecord) -> str | None:
    """The record's unique id tag, if any."""
    return (record.tags or {}).get("unique_id")


def _record_context_with_user(record: DatasetRecord, run_id: str) -> dict[str, str]:
    """The record's input context with the eval user id injected.

    The eval user id always wins: every record runs as its own user, so a record cannot pin one.
    The dataset loader rejects a context ``user_id``; a hand-uploaded record's value is overridden
    here with a warning.
    """
    context = dict((record.inputs or {}).get("context") or {})
    if "user_id" in context:
        logger.warning(
            "Record %s sets a user_id in its input context; the eval user id overrides it.",
            _unique_id(record),
        )
    context["user_id"] = _eval_user_id(record, run_id)
    return context


async def _simulated_turn(
    agent: TechMarketResearcherAgent,
    messages: list[dict[str, str]],
    mlflow_session_id: str,
    sessions: dict[str, AgentRuntimeContext],
    context: dict[str, str],
) -> dict[str, Any]:
    """Run one simulated conversation turn on the agent's session.

    Each simulated session maps to one runtime context, so the checkpointer keeps the
    conversation alive across the simulator's turns. Returns the ``{"messages":
    [transcript]}`` envelope: the simulator extracts the last assistant reply, and the
    session scorers read the full transcript from it.
    """
    ensure_checkpointer(agent)
    if mlflow_session_id not in sessions:
        sessions[mlflow_session_id] = build_runtime_context(
            {**context, "session_id": f"{EVALS_SESSION_ID_PREFIX}{mlflow_session_id}"}
        )
    result = await agent.ainvoke([dict(messages[-1])], sessions[mlflow_session_id])
    content = result["messages"][-1].content
    reply = content if isinstance(content, str) else str(content)
    logger.info("Simulated session %s replied to turn %d.", mlflow_session_id, len(messages) // 2 + 1)
    return {"messages": [*messages, {ROLE_KEY: ASSISTANT_ROLE, "content": reply}]}


def _flush_trace_exports() -> None:
    """Register the current trace's pending spans with the server before anything reads it back.

    The agent runs on a dedicated thread, so MLflow defers a trace's full export until a
    later span of the same trace is exported; with no such span, the trace would only be
    registered at shutdown, and a reader (the simulator's log_expectation call, or the
    harness's trace lookup after predict_fn returns) would miss it. Ending a no-op span on
    the current trace forces the deferred export; the flushes then drain the remaining
    queues. Logging is synchronous inside the evaluation harness, so the trace is registered
    with the server on return.
    """
    flush_all_batch_processors()
    mlflow.flush_trace_async_logging()


def _aggregatable_value(value: Any) -> float | None:
    """Cast one scorer feedback value the way MLflow's metric aggregation does, or None to exclude it.

    Mirrors ``mlflow.genai.scorers.aggregation``: booleans and numbers aggregate as-is, only
    yes/no ratings map to numbers, and every other value (e.g. ``not_applicable``) is dropped.
    """
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        if isinstance(value, float) and math.isnan(value):
            # A missing cell in the result DataFrame; excluded so it cannot poison the combined mean.
            return None
        return float(value)
    if isinstance(value, str) and value.lower() in ("yes", "no"):
        return 1.0 if value.lower() == "yes" else 0.0
    return None


def _log_combined_session_metrics(results: Sequence[EvaluationResult]) -> None:
    """Re-log the session scorers' means across all turn-cap groups.

    Each group's ``mlflow.genai.evaluate`` call logs its own run-level metrics, so with more
    than one group the last group's means would silently replace the others'. Combine every
    group's per-session values and overwrite the means with the run-wide ones, casting each
    value the way MLflow's own aggregation does so the numbers match what the scorers logged.
    """
    if len(results) < 2:
        return
    values_by_scorer: dict[str, list[float]] = {}
    for result in results:
        result_df = result.result_df
        if result_df is None:
            logger.warning("Skipping metric combination for a turn-cap group without a result DataFrame.")
            continue
        for column in result_df.columns:
            if not column.endswith("/value"):
                continue
            scorer_name = column[: -len("/value")]
            for value in result_df[column].tolist():
                cast = _aggregatable_value(value)
                if cast is not None:
                    values_by_scorer.setdefault(scorer_name, []).append(cast)
    combined = {f"{name}/mean": sum(values) / len(values) for name, values in values_by_scorer.items()}
    if not combined:
        return
    mlflow.log_metrics(combined)
    logger.info("Re-logged %d session metric(s) combined across %d turn-cap group(s).", len(combined), len(results))


class EvalAgentParams(BasePydanticModel):
    """The agent, the dedicated event loop it was created on, and the evaluation's run id."""

    # TechMarketResearcherAgent and AbstractEventLoop are not pydantic-compatible types,
    # so skip schema generation for them.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent: TechMarketResearcherAgent
    loop: asyncio.AbstractEventLoop
    run_id: str


def _run_simulated_part(
    config: MlflowEvaluationConfig,
    eval_agent: EvalAgentParams,
    records: list[DatasetRecord],
    scorer_filters: Sequence[str] = (),
) -> None:
    """Run the goal-based records through MLflow's ConversationSimulator.

    The records' goals are pursued by an LLM-simulated user, which is passed as the
    ``data`` of ``mlflow.genai.evaluate``; session-level scorers judge each simulated
    conversation as a whole. Records are grouped by their effective turn cap, so one
    simulator instance runs per distinct cap.

    The simulator logs each record's expectations on the session's first turn trace
    immediately after predict_fn returns. The agent runs on a dedicated thread, so
    MLflow defers the trace's registration with the server until that thread's spans
    end; predict_fn forces that registration before returning (see
    _flush_trace_exports) to close the race.
    """
    if not records:
        return
    session_scorers: list[Scorer] = build_session_scorers_list(config, scorer_filters)
    if not session_scorers:
        logger.info("Scorer filter(s) selected no session scorers; skipping the goal-based records.")
        return
    simulator_config = config.simulator
    if simulator_config is None:
        raise ValueError(
            f"The dataset contains {len(records)} goal-based record(s), but the config has no "
            "'simulator' section; set the simulated user model and turn cap to run them."
        )
    groups: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        max_turns = _record_max_turns(record, simulator_config.max_turns)
        groups.setdefault(max_turns, []).append(
            {
                **record.inputs,
                "context": _record_context_with_user(record, eval_agent.run_id),
                "expectations": record.expectations,
            }
        )
    # One runtime context per simulated session, created lazily on the first turn.
    sessions: dict[str, AgentRuntimeContext] = {}

    def predict_fn(messages: list[dict[str, str]], **context: str) -> dict[str, Any]:
        """Run one simulated turn on the agent's session and return the full transcript."""
        # The prediction must run on the agent loop, i.e. the loop the agent was created on,
        # so the coroutine is dispatched there and its result awaited.
        mlflow_session_id = context["mlflow_session_id"]
        result = asyncio.run_coroutine_threadsafe(
            _simulated_turn(eval_agent.agent, messages, mlflow_session_id, sessions, context), eval_agent.loop
        ).result()
        # The simulator collects the trace active on its own thread, which is this one; record
        # the turn's exchange on it so the session scorers can read the conversation back.
        with mlflow.start_span(name="simulated turn") as span:
            span.set_inputs({"messages": messages})
            span.set_outputs(result)
        _flush_trace_exports()
        return result

    group_results: list[EvaluationResult] = []
    for max_turns, test_cases in sorted(groups.items()):
        logger.info(
            "Simulating %d conversation(s) with the user model 'gateway:/%s' (max %d turn(s)).",
            len(test_cases),
            simulator_config.user_model_name,
            max_turns,
        )
        simulator = ConversationSimulator(
            test_cases=test_cases,
            max_turns=max_turns,
            user_model=f"gateway:/{simulator_config.user_model_name}",
        )
        group_results.append(mlflow.genai.evaluate(data=simulator, predict_fn=predict_fn, scorers=session_scorers))
    _log_combined_session_metrics(group_results)


def _run_scripted_part(
    config: MlflowEvaluationConfig,
    eval_agent: EvalAgentParams,
    records: list[DatasetRecord],
    scorer_filters: Sequence[str] = (),
) -> None:
    """Run the scripted records' turns as one agent session each, with the record-level scorers."""
    data = [
        {
            "inputs": {**record.inputs, "context": _record_context_with_user(record, eval_agent.run_id)},
            "expectations": record.expectations,
        }
        for record in records
        if record.expectations
    ]
    if not data:
        return

    # The after-conversation background processes are per record, and predict_fn only sees the
    # record's context, so they are keyed by the eval user id the context carries. Only records
    # with expectations run (the same filter as `data`), so only theirs are mapped.
    after_triggers_by_user = {
        _record_context_with_user(record, eval_agent.run_id)["user_id"]: _record_background_hooks(
            record
        ).after_conversation
        for record in records
        if record.expectations
    }

    def predict_fn(messages: list[dict[str, str]], context: dict[str, str]) -> dict[str, Any]:
        """Run the record's turns as one agent session and return the full transcript.

        The whole conversation runs inside a single MLflow trace: the harness expects one trace
        per predict call and attaches the assessments to it, and the trace-based scorers (the
        tool-call and retrieval ones) need every turn's spans, not just the last turn's. The
        agent runs on its own loop thread, so the active trace context is captured here and
        attached inside the coroutine dispatched there, nesting the agent's spans under the
        root span.
        """
        prediction_context = get_prediction_context()
        with mlflow.start_span(name="record run") as span:
            span.set_inputs({"messages": messages, "context": context})
            parent_context = otel_context.get_current()

            async def run_record() -> dict[str, Any]:
                token = otel_context.attach(parent_context)
                try:
                    result = await _predict_fn_for(eval_agent.agent, messages, context, prediction_context)
                    user_id = context.get("user_id", "")
                    if after_triggers_by_user.get(user_id):
                        await run_background_processes(eval_agent.agent, user_id, after_triggers_by_user[user_id])
                    # Attach the user's memory document after the conversation (and its
                    # after-conversation processes) have run, so the expected_memory scorer judges
                    # what the agent left in memory. "" when the memory store is off.
                    result["memory_document"] = await eval_agent.agent.read_user_memory_document(user_id)
                    return result
                finally:
                    otel_context.detach(token)

            # The prediction must run on the agent loop, i.e. the loop the agent was created on,
            # so the coroutine is dispatched there and its result awaited.
            result = asyncio.run_coroutine_threadsafe(run_record(), eval_agent.loop).result()
            span.set_outputs(result)
        # Register the trace with the server before the harness reads it back to attach the
        # assessments, so the nested agent spans are not lost to a deferred export.
        _flush_trace_exports()
        return result

    # The judge runs against the AI Gateway endpoint of the active tracking server.
    scorers: list[Scorer] = build_scorers_list(config, scorer_filters)
    if not scorers:
        logger.info("Scorer filter(s) selected no record-level scorers; skipping the scripted records.")
        return
    mlflow.genai.evaluate(data=data, predict_fn=predict_fn, scorers=scorers)


def _run_harness(
    config: MlflowEvaluationConfig,
    eval_agent: EvalAgentParams,
    record_filters: Sequence[str] = (),
    scorer_filters: Sequence[str] = (),
) -> None:
    """Run the MLflow evaluation harness against the datasets named by the config.

    The records of every named dataset are pooled; scripted records run as one agent session
    each with the record-level scorers, and goal-based records run through the conversation
    simulator with the session-level scorers. Both parts log into the same run.
    """
    # The run is started on this thread: MLflow's active run is thread-local, and
    # genai.evaluate reuses the active run, so the named run must be started here.
    with mlflow.start_run(run_name=_run_name(eval_agent.run_id)):
        experiment = mlflow.set_experiment(config.experiment_name)
        client = mlflow.MlflowClient()
        records = []
        for dataset_name in config.dataset_names:
            dataset = _find_dataset(client, experiment.experiment_id, dataset_name)
            logger.info("Loaded %d record(s) from dataset '%s'.", len(dataset.records), dataset_name)
            records.extend(dataset.records)
        records = _apply_record_filters(records, record_filters)
        goal_records, scripted_records = partition(records, _is_goal_record)
        logger.info(
            "Running %d scripted and %d goal-based record(s) from dataset(s) %s.",
            len(scripted_records),
            len(goal_records),
            ", ".join(config.dataset_names),
        )
        _run_record_setup(eval_agent, records)
        _run_scripted_part(config, eval_agent, scripted_records, scorer_filters)
        _run_simulated_part(config, eval_agent, goal_records, scorer_filters)


def _run_record_setup(eval_agent: EvalAgentParams, records: list[DatasetRecord]) -> None:
    """Set up every record's eval user before the parts run.

    Each record's previous conversations are replayed for its eval user, then its declared
    before-conversation background processes run, so the evaluated conversation starts with the
    processes' effects (e.g. the consolidated memory). Records that declare no processes run
    none, and records whose conversation will not run (scripted records without expectations)
    are skipped entirely. The agent runs on a dedicated event loop, so each step is dispatched
    there and awaited.
    """
    for record in records:
        hooks = _record_background_hooks(record)
        if _is_goal_record(record):
            # The simulator drives goal-based conversations and has no post-conversation point,
            # so they cannot run after-conversation processes or be judged on the memory they
            # leave behind.
            if hooks.after_conversation:
                raise ValueError(
                    f"Record {_unique_id(record)} is goal-based and declares after_conversation "
                    "background processes, but the simulator has no post-conversation point; "
                    "move the record to scripted messages or drop the declaration."
                )
            if record.expectations and record.expectations.get("expected_memory"):
                raise ValueError(
                    f"Record {_unique_id(record)} is goal-based and declares expected_memory, "
                    "but the expected_memory scorer only runs on scripted records; move the "
                    "record to scripted messages or drop the declaration."
                )
        elif not record.expectations:
            # The scripted part runs only records with expectations, so this record's conversation
            # will not run; skip its setup (replay and the before hooks) rather than doing work no
            # conversation will use.
            continue
        user_id = _eval_user_id(record, eval_agent.run_id)
        previous_conversations = _record_previous_conversations(record)
        if previous_conversations:
            asyncio.run_coroutine_threadsafe(
                replay_previous_conversations(eval_agent.agent, previous_conversations, user_id),
                eval_agent.loop,
            ).result()
        if hooks.before_conversation:
            asyncio.run_coroutine_threadsafe(
                run_background_processes(eval_agent.agent, user_id, hooks.before_conversation),
                eval_agent.loop,
            ).result()


class MlflowEvaluateParams(BasePydanticModel):
    """Parameters of one MLflow evaluation run."""

    config: MlflowEvaluationConfig
    agent_args: AgentCommandLineArguments
    config_mutations_hooks: list[Callable[[ApplicationConfig], None]]
    record_filters: list[str] = Field(default_factory=list)
    scorer_filters: list[str] = Field(default_factory=list)
    run_id: str


def mlflow_evaluate(params: MlflowEvaluateParams) -> None:
    """Evaluate the agent against the MLflow datasets named by the config using their guidelines."""
    config = params.config
    _validate_scorer_filters(params.scorer_filters)
    _apply_harness_env(config.harness)
    mlflow.set_tracking_uri(mlflow_server_uri())
    # MLflow's evaluation harness runs each record on its own short-lived event loop, but
    # the agent's async model client caches a connection pool bound to the loop it first
    # runs on; reusing that pool from a closed loop raises `RuntimeError: Event loop is
    # closed`. So every agent call is driven by one dedicated, long-lived loop instead.
    agent_loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=agent_loop.run_forever, daemon=True)
    loop_thread.start()
    # The agent must be created on the same event loop on which it is invoked, so
    # create it on the dedicated agent loop.
    agent = asyncio.run_coroutine_threadsafe(
        create_agent(params.agent_args, params.config_mutations_hooks), agent_loop
    ).result()

    async def _evaluate() -> None:
        # Exiting the agent context releases its async resources before the loop is
        # stopped, so no background task is left pending at interpreter exit.
        async with agent:
            # The harness blocks, so run it in a worker thread to keep the agent loop
            # free to service the agent calls the harness dispatches to it. The loop is
            # passed so those calls are dispatched to the same loop the agent was created on.
            await asyncio.to_thread(
                _run_harness,
                config,
                EvalAgentParams(agent=agent, loop=agent_loop, run_id=params.run_id),
                params.record_filters,
                params.scorer_filters,
            )

    asyncio.run_coroutine_threadsafe(_evaluate(), agent_loop).result()
    # Stop the dedicated agent loop, which otherwise keeps running in its daemon thread;
    # `call_soon_threadsafe` because the loop may only be stopped from its own thread.
    agent_loop.call_soon_threadsafe(agent_loop.stop)
    # Wait for the loop thread to terminate so the process exits with everything shut down.
    loop_thread.join()
