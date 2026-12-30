---
name: debug-mlflow-evals
description: "Inspect evaluation runs on the MLflow platform: run a fresh evaluation (or take an existing run id/name from the user) and identify issues with the evaluation dataset, the test cases, or the scorers (configuration or implementation). Use when the user asks to inspect or diagnose an MLflow evaluation run. The agent implementation under evaluation is assumed to be fixed; this skill is about the evaluation, not the agent."
---

# Debug MLflow Evals

Inspect an MLflow evaluation run and find issues with the **evaluation dataset** or the **scorers** (configuration or implementation) — not with the agent. Fix issues in the evaluation itself (dataset, scorer configs, scorer implementation under `src/evaluations/` and `src/bootstrapping/`); the agent implementation under `src/tech_market_researcher/` is out of scope.

## Steps

1. Determine which run to inspect:
   - **User provided a run id or name** → inspect that run.
   - **User asked for the latest run and does not want a fresh one** → resolve it from the server, never from saved logs: the fetch script with no argument fetches the most recent `evals-` run. Saved logs under `.debug/` only cover runs made through this workflow; the user or another session may have run evaluations since the last saved log, possibly with a different configuration. If the resolved run is FAILED, its failure is itself a finding — analyze it; do not silently fall back to an older finished run.
   - **Otherwise, run a fresh evaluation first**:
     - Make sure the docker compose stack is up: `./stack.sh ps`; if not, `./stack.sh up -d`.
     - Confirm the evaluation dataset has been bootstrapped (fresh stacks run the bootstrap automatically; re-run with `./stack.sh bootstrap` if a dataset is missing).
     - Run the evaluation from the repo root: `uv run evals --platform mlflow`. Honor flags the user gave, e.g. `--evals-config-name`, `--agent-config-name`, `--record-filter`, `--scorer-filter`; otherwise use the defaults. This blocks until the run finishes; the run is named `evals-<timestamp>-<run_id>` and lives in the experiment named by the evaluation config (`config/evaluations/mlflow/<name>.yaml`).
     - Always save the evaluation's output to a log file, so you can go back to it without re-running: `mkdir -p .debug/evals/mlflow && uv run evals --platform mlflow 2>&1 | tee .debug/evals/mlflow/eval-$(date +%Y%m%d-%H%M%S).log`. Evaluation runs are expensive (agent runs plus judge calls). Don't pipe the `tee`'d stream to `head`/`less`: closing the pipe sends SIGPIPE and can truncate the log file mid-write, so page through the saved log separately. For a long run you may background it instead (`nohup uv run evals --platform mlflow > <log> 2>&1 &`); its progress lines are carriage-return-separated, so read them with `tr '\r' '\n' < <log> | tail`.
     - Note the run id and run name the evaluation prints, so the run can be fetched later by id instead of relying on "most recent". The run name's timestamp is a few seconds after the log filename's (the run is created when the run starts, not when the command is invoked) — never resolve a run by its log filename.
2. Fetch the run data (from the repo root):

   ```bash
   uv run python .agents/skills/debug-mlflow-evals/scripts/fetch_evals_run.py [run_id_or_name]
   ```

   - Pass the run id/name the user gave; with no argument the script fetches the most recent run whose name starts with `evals-` (skipping one still RUNNING; a FAILED run is included) — which is the run created in step 1.
   - Add `--full` when a verdict hinges on the complete text (a response, rationale, or record field): it prints those fields untruncated instead of the default previews, so a passing or failing judgment can be checked against the exact wording.
   - The output contains the run's metrics, the dataset's records (inputs + expectations), the per-record scorer assessments (with error messages and rationales for failing "no" verdicts), and a summary of scorer outcomes across all records, flagging scorers that failed on every record (those log no metric at all).
   - Save the fetch output to a log file as well, e.g. `... | tee .debug/evals/mlflow/fetch-$(date +%Y%m%d-%H%M%S).log`, so it can be re-analyzed without re-fetching. (Fetching is cheap and read-only.)
3. Read the full output and analyze it with your judgment. You are looking for problems in the evaluation itself — in the dataset/records or in the scorers — while assuming the agent is fixed. A `no` verdict is not automatically an eval bug: read its rationale, and if it describes agent behavior (wrong facts, hedging, a failed memory recall) the issue is agent-side — report it, do not fix it (see Rules). Treat a `no` as eval-side only when the scorer or harness is at fault (a transcript-only judge false-negativing a process guideline, an ensemble vote contaminated by a non-categorical value, a parse failure). Before analyzing, check the working tree for uncommitted changes (`git status`, `git diff HEAD`): they are new code not yet confirmed bug free, so treat the code paths they touch as suspect while attributing failures (see Rules). Cross-check the pieces against each other: the dataset records, the per-record assessments, the rationales, and the run-level metrics, and use your own judgment to decide what is wrong and why.
4. Report your findings to the user: a list of issues, each with evidence from the output (record indices, error messages, metric values) and which part of the evaluation it affects (dataset or scorers). If nothing is wrong, say so, noting anything suspicious you could not conclusively attribute.
5. Fix the issues that are in scope (see Rules), then re-run to confirm. Code and config fixes take effect on the next `uv run evals`. A dataset record edit does **not**: the eval reads the dataset registered in MLflow, not the repo files, so after editing a dataset file run `./stack.sh bootstrap` to re-sync it before re-running — otherwise the re-run silently uses the stale registered copy and the fix looks like it did nothing.

6. Reflect on the run and propose improvements to this skill based on what happened during it (see Skill improvement).

## Targeted runs

A full run over all records and scorers is not always needed. When the scope is clear, restrict the run instead, so it finishes faster and the output stays focused:

- **Debugging a specific scorer** — e.g. the user is working on a scorer or names one: run the eval with `--scorer-filter <name>` (names are the keys under `scorers:` in the evals config, `config/evaluations/mlflow/<name>.yaml`) so only that scorer runs. Add `--record-filter` patterns to include only records that exercise it, i.e. records whose shape and expectations satisfy its applicability gate — the dataset section of the fetch output shows each record's shape and expectations. If you cannot tell which records exercise it, do a full run first and look at which records' assessments came back `not_applicable`.
- **Debugging a specific record** — the user points at one (or a few) records: run with `--record-filter <unique_id>` (repeatable; globs work). Do not add a scorer filter: let all configured scorers run; some reporting `not_applicable` on that record is expected, not a failure.

Suggest the targeted mode when the context makes it obviously useful: if the user mentions a scorer they are working on, offer to run just that scorer; if the user points at a failing record, offer to run just that record.

## Reading the output

- Dataset records are printed with their `unique_id` tag in brackets (what `--record-filter` matches) and their shape (`conversation` or `single-turn`).
- A `not_applicable` assessment means the scorer's applicability gate excluded the record (a missing expectation or the wrong record shape). If every assessment of a scorer is `not_applicable`, its scoring path never ran — the selected records don't satisfy its gate; pick records that do, using the dataset section above.
- An empty verdict (`name: ` with nothing after it, no `ERROR`, no rationale) means the scorer ran but returned no parseable value — typically a judge invocation whose output the judge parser could not turn into a yes/no verdict. Such scorers log no run metric at all, so check the run metrics against the configured scorers and treat the gap as a finding (usually the judge model, not the scorer wiring).
- An `unknown` verdict (`name: unknown`) means the judge returned output the parser could not map to yes/no — MLflow's `CategoricalRating` maps unrecognized values to `UNKNOWN`. It is a judge-reliability signal, distinct from an empty verdict (nothing parsed at all) and from `no` (a clean negative). Count `unknown`s across records; a cluster — especially with substantive rationales behind them — is a finding about the judge model, not the scorer wiring.
- The agent's own gateway LLM calls can log as standalone single-span `CHAT_MODEL` traces alongside the run traces, and its tools (e.g. the web page index) as standalone `EMBEDDING`/`RETRIEVER` traces; the script folds them into the TRACES header instead of printing them. They are agent-tracing artifacts, not scorer or judge calls.
- The fetch script sets the tracking URI for you (from `MLFLOW_SERVER_URI`). If you inspect traces with the MLflow API directly instead of the script, set the tracking URI the same way first — a bare `MlflowClient()` silently falls back to a local file store and sees no runs — and note `client.search_traces` takes `locations=[experiment_id]`, not `experiment_ids=`.

## Rules

- Fixes to the evaluation are in scope: dataset files in this repo, evaluation configs (`config/evaluations/`), and the scorer/evaluation implementation under `src/evaluations/` and `src/bootstrapping/`. A dataset record edit only reaches the eval after `./stack.sh bootstrap` re-syncs the MLflow-registered dataset the eval actually reads (see step 5).
- Uncommitted changes (staged or unstaged) are new code not yet confirmed bug free. When running this skill, check `git status` and the working diff, and review the uncommitted changes for bugs when a failure could trace to code they touch — newly added functionality is a prime suspect. The "the agent is fixed" assumption does not extend to uncommitted work-in-progress code: a bug found there is a finding to report, even when it is in the agent implementation. Fixing such a bug still needs the user's explicit approval, per the rule above.
- Do not modify the agent implementation or its config in `src/tech_market_researcher/`, by default or at all, unless the user explicitly asks. If the evidence suggests the issue is actually in the agent implementation, do not fix it — tell the user what you found and where you think the fix belongs.
- Do not modify any datasets or dataset records on the MLflow server — no upserting, editing, or deleting records through the API or directly. Changes to the dataset files in this repo are the only allowed form of a dataset fix.
- If the user did not provide a run id and does not object to running a fresh evaluation, just run one — do not ask.
- Evaluation runs are expensive. Never re-run one just to re-read its output: the eval command's output and the fetch script's output are saved under `.debug/evals/mlflow/` (gitignored); consult the saved logs. But saved logs are a cache for re-reading output, not a registry of runs: they only cover runs made through this workflow, and the user may have run evaluations since (with different configs). Never identify "the latest run" from saved log timestamps — resolve the run from the server first (the fetch script's no-argument default does this). If a run's output was lost, fetch the run again (the fetch script is cheap and read-only) — re-running the evaluation is the last resort.
- The script is read-only; it never mutates MLflow state.

## Skill improvement

At the end of every run, whether or not issues were found, reflect on how the run went and propose improvements to this skill based on what actually happened.

- Propose a change when the run surfaced friction: a command or flag that failed or behaved unexpectedly, fetch output that misled you or lacked information you needed, a step ambiguous enough that you had to guess, a rule that contradicted what you observed, a workaround you had to invent, or a dead end that cost effort.
- Ground each proposal in the run: cite the evidence (the command that failed, the output that misled, the ambiguity you hit) and state the concrete change — exact wording for this file, or a change to `scripts/fetch_evals_run.py` when the friction is in the script.
- Present the proposed edits to the user and apply them only after approval; never edit this skill or its script silently.
- Propose only what the run actually showed: no speculative or stylistic rewrites, and no changes to the skill's scope or rules unless the run proved one wrong or incomplete.
- If the run went smoothly and there was no friction, say nothing — silence is the signal that the skill needs no change.
- Check whether the improvement also applies to the sister skill (`.agents/skills/debug-phoenix-evals/`) and propose porting it there, so the two skills do not silently diverge.
- When applying an approved change, keep the skill terse: it is loaded into agent context, so prefer tightening or replacing existing text over adding new prose.
