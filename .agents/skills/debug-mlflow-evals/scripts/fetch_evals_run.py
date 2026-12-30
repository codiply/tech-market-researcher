#!/usr/bin/env python3
"""Fetch an MLflow evaluation run's data: metrics, dataset records, and the
per-record scorer matrix, so an agent can identify issues with the evaluation
dataset or the scorers (configuration or implementation).

Usage:
    fetch_evals_run.py [--full] [--all-rationales] [run_id_or_name]

``--full`` prints responses, rationales and record fields in full instead of
truncated, for verdicts that hinge on the complete text.

By default only failing ``no`` and ``unknown`` verdicts print a rationale;
``--all-rationales`` also prints them for passing ``yes`` verdicts.

With no argument, the most recent run (finished or failed) whose name starts
with the evaluation run prefix (``evals-``) is fetched; a run still in progress
(RUNNING) is skipped. The argument may be a full run ID or a run name (exact
match, then prefix match).
"""

import argparse
import json
import os
import sys

# Set before importing mlflow so its agent hints stay disabled.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# pylint: disable=wrong-import-position
import mlflow  # noqa: E402

# pylint: enable=wrong-import-position

TRACKING_URI = os.environ.get("MLFLOW_SERVER_URI", "http://localhost:5000").rstrip("/")
# Set the active tracking URI so lazy dataset-record loading resolves against this
# server instead of the local default store.
mlflow.set_tracking_uri(TRACKING_URI)
RUN_NAME_PREFIX = "evals-"
RATIONALE_MAX = 300
RESPONSE_MAX = 500
# ``--full`` turns this off so every printed field shows its complete text.
TRUNCATE = True
# ``--all-rationales`` turns this on so passing ``yes`` verdicts print a rationale too.
ALL_RATIONALES = False


def clip(text: str, limit: int) -> str:
    """Return ``text`` truncated to ``limit``, or the whole text when truncation is off."""
    return text if not TRUNCATE else text[:limit]


def make_client() -> mlflow.MlflowClient:
    """Return a client for the MLflow tracking server."""
    return mlflow.MlflowClient(tracking_uri=TRACKING_URI)


def all_runs(client: mlflow.MlflowClient):
    """Yield all runs across all experiments."""
    for experiment in client.search_experiments():
        yield from client.search_runs(experiment_ids=[experiment.experiment_id], max_results=100)


def find_run(client: mlflow.MlflowClient, arg: str | None):
    """Resolve the argument (run ID or run name) to a run; default to the most recent evals run.

    The default includes failed runs — a crashed latest run is still the latest run, and its
    failure is part of the diagnosis — but skips runs still in progress, whose data is partial.
    """
    if arg and len(arg) == 32 and all(c in "0123456789abcdef" for c in arg):
        return client.get_run(arg)
    runs = list(all_runs(client))
    if arg:
        for run in runs:
            if run.data.tags.get("mlflow.runName") == arg:
                return run
        for run in runs:
            if run.data.tags.get("mlflow.runName", "").startswith(arg):
                return run
        sys.exit(f"No run found matching '{arg}'.")
    candidates = [
        r
        for r in runs
        if r.data.tags.get("mlflow.runName", "").startswith(RUN_NAME_PREFIX) and r.info.status != "RUNNING"
    ]
    if not candidates:
        sys.exit(f"No run with name prefix '{RUN_NAME_PREFIX}' found.")
    return max(candidates, key=lambda r: r.info.start_time or 0)


def final_response(trace) -> str:
    """Return the text of the last AI message of the trace's root span."""
    try:
        outputs = trace.search_spans()[0].outputs
        if isinstance(outputs, str):
            outputs = json.loads(outputs)
        last = outputs["messages"][-1]
        content = last["content"]
        if isinstance(content, list):
            content = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
        return clip(str(content), RESPONSE_MAX)
    except json.JSONDecodeError, IndexError, KeyError, TypeError:
        return "<unavailable>"


def run_id_of(trace) -> str | None:
    """Return the evaluation run ID associated with the trace, if any."""
    metadata = trace.info.to_dict().get("trace_metadata") or {}
    value = metadata.get("mlflow.runId") or metadata.get("mlflow.sourceRun") or ""
    return value.rsplit("/", 1)[-1] or None


def record_shape(record) -> str:
    """Return 'conversation' or 'single-turn' from the record's message roles."""
    inputs = record.inputs or {}
    roles = [message.get("role") for message in inputs.get("messages", []) if isinstance(message, dict)]
    return "conversation" if roles.count("user") > 1 or "assistant" in roles else "single-turn"


def print_dataset_records(client: mlflow.MlflowClient, experiment_id: str) -> None:
    """Print all datasets of the experiment with their records' unique ids, shape, inputs and expectations."""
    print("\nDATASETS IN EXPERIMENT")
    for dataset in client.search_datasets(experiment_ids=[experiment_id]):
        data = client.get_dataset(dataset.dataset_id)
        print(f"\nDataset '{dataset.name}' ({len(data.records)} records):")
        for i, record in enumerate(data.records):
            unique_id = (record.tags or {}).get("unique_id", "(none)")
            inputs_preview = clip(json.dumps(record.inputs, default=str), 300)
            print(f"  record {i} [{unique_id}] ({record_shape(record)}): inputs={inputs_preview}")
            print(f"            expectations={clip(json.dumps(record.expectations, default=str), 300)}")


_INFRA_SPAN_TYPES = {"EMBEDDING", "RETRIEVER"}


def is_standalone_llm_trace(trace) -> bool:
    """True when the trace is a bare LLM call or agent-internal infrastructure call, not an agent-run trace.

    The agent's own gateway LLM calls log as standalone traces alongside the evaluation
    run's trace: a single CHAT_MODEL span, no assessments, and a bare ``eval-…`` session.
    The agent's tools (e.g. the web page index) can likewise log bare EMBEDDING/RETRIEVER
    spans as their own traces. Run traces are created inside the harness's ``evals:``-
    prefixed session scope, so a trace whose session carries that prefix (or has no session)
    is never classified as standalone, except for those infrastructure-only traces, which
    carry no CHAT_MODEL span a run trace would have.
    """
    if trace.search_assessments():
        return False
    spans = trace.search_spans()
    span_types = {span.attributes.get("mlflow.spanType") for span in spans}
    if span_types and span_types <= _INFRA_SPAN_TYPES:
        return True
    metadata = trace.info.to_dict().get("trace_metadata") or {}
    session = str(metadata.get("mlflow.trace.session") or "")
    if not session or session.startswith("evals:"):
        return False
    return len(spans) <= 1 and span_types <= {"CHAT_MODEL"}


def print_trace(index: int, trace) -> None:
    """Print one trace with its span types, final response, and scorer assessments."""
    preview = trace.info.to_dict().get("request_preview")
    span_types = sorted({s.attributes.get("mlflow.spanType") for s in trace.search_spans()})
    print(f"\nTRACE {index}: {clip(str(preview), 100)}")
    print(f"  span types: {span_types}")
    print(f"  final response: {final_response(trace)}")


def print_assessments(trace, summary: dict[str, dict[str, int]], errors: dict[str, dict[str, int]]) -> None:
    """Print the trace's scorer assessments and tally their outcomes in the given dicts."""
    for assessment in sorted(trace.search_assessments(), key=lambda a: a.name):
        name = assessment.name
        if type(assessment).__name__ == "Expectation":
            print(f"  expectation {name}: {clip(str(assessment.value), 200)}")
            continue
        value = assessment.value
        error = assessment.error_message
        bucket = "error" if error else str(value)
        summary.setdefault(name, {}).setdefault(bucket, 0)
        summary[name][bucket] += 1
        line = f"  {name}: {value if not error else 'ERROR'}"
        if error:
            line += f" :: {clip(error, 160)}"
            errors.setdefault(name, {}).setdefault(clip(error, 200), 0)
            errors[name][clip(error, 200)] += 1
        elif (value in ("no", "unknown") or ALL_RATIONALES) and assessment.rationale:
            line += f" :: {clip(assessment.rationale, RATIONALE_MAX)}"
        print(line)


def print_summary(
    scorer_summary: dict[str, dict[str, int]], scorer_errors: dict[str, dict[str, int]], n_traces: int
) -> None:
    """Print the scorer outcome summary, flagging scorers that failed on every record."""
    print("\nSCORER SUMMARY (across all records; error=failed invocation)")
    for name in sorted(scorer_summary):
        counts = ", ".join(f"{k}={v}" for k, v in sorted(scorer_summary[name].items()))
        print(f"  {name}: {counts}")
    failed = {n: s for n, s in scorer_summary.items() if s.get("error", 0) == n_traces}
    if failed:
        print("\nScorers that failed on EVERY record (no metric is logged for these):")
        for name, errs in scorer_errors.items():
            if name in failed:
                for msg, count in sorted(errs.items(), key=lambda x: -x[1]):
                    print(f"  {name}: [{count}x] {msg}")


def _parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        prog="fetch_evals_run.py",
        description=(
            "Fetch an MLflow evaluation run's data: metrics, dataset records, and the "
            "per-record scorer matrix, so an agent can identify issues with the evaluation "
            "dataset or the scorers (configuration or implementation)."
        ),
    )
    parser.add_argument(
        "run_id_or_name",
        nargs="?",
        help=(
            "full run ID or run name (exact match, then prefix match); defaults to the most "
            "recent (finished or failed) run whose name starts with 'evals-'"
        ),
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="print responses, rationales and record fields in full instead of truncated",
    )
    parser.add_argument(
        "--all-rationales",
        action="store_true",
        help=(
            "also print rationales for passing 'yes' verdicts; by default only failing "
            "'no' and 'unknown' verdicts show one"
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Fetch and print the evaluation run's data, then exit."""
    global TRUNCATE, ALL_RATIONALES  # pylint: disable=global-statement
    parsed_args = _parse_args()
    if parsed_args.full:
        TRUNCATE = False
    if parsed_args.all_rationales:
        ALL_RATIONALES = True
    mlflow_client = make_client()
    run = find_run(mlflow_client, parsed_args.run_id_or_name)
    run_id = run.info.run_id
    experiment_id = run.info.experiment_id

    print(f"RUN {run.data.tags.get('mlflow.runName')} id={run_id} experiment={experiment_id} status={run.info.status}")

    print("\nRUN METRICS")
    for key, value in run.data.metrics.items():
        print(f"  {key} = {value}")

    print_dataset_records(mlflow_client, experiment_id)

    # Filter traces server-side by run: the experiment accumulates traces from every
    # run, and fetching them all (full spans included) can exhaust memory.
    traces = [
        t
        for t in mlflow_client.search_traces(locations=[experiment_id], max_results=500, run_id=run_id)
        if run_id_of(t) == run_id
    ]
    run_traces = [trace for trace in traces if not is_standalone_llm_trace(trace)]
    standalone = len(traces) - len(run_traces)
    header = f"\nTRACES ({len(run_traces)} record runs"
    if standalone:
        header += f"; {standalone} standalone agent LLM/infrastructure call(s) omitted"
    header += ")"
    print(header)
    summary: dict[str, dict[str, int]] = {}
    errors: dict[str, dict[str, int]] = {}
    for i, trace in enumerate(run_traces):
        print_trace(i, trace)
        print_assessments(trace, summary, errors)

    print_summary(summary, errors, len(run_traces))


if __name__ == "__main__":
    main()
