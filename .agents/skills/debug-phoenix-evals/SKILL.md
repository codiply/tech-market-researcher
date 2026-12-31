---
name: debug-phoenix-evals
description: "Inspect evaluation experiments on the Phoenix platform: run a fresh evaluation (or take an existing experiment name/id from the user) and identify issues with the evaluation dataset, the test cases, or the evaluators (configuration or implementation). Use when the user asks to inspect or diagnose a Phoenix evaluation experiment. The agent implementation under evaluation is assumed to be fixed; this skill is about the evaluation, not the agent."
---

# Debug Phoenix Evals

Inspect a Phoenix evaluation experiment and find issues with the **evaluation dataset** or the **evaluators** (configuration or implementation) — not with the agent. Fix issues in the evaluation itself (dataset, evaluator configs, evaluator implementation under `src/evaluations/` and `src/bootstrapping/`); the agent implementation under `src/tech_market_researcher/` is out of scope.

All access is through the Phoenix client / REST API only. Do not connect to or query the Phoenix Postgres database in any way.

## Steps

1. Determine which experiment to inspect:
   - **User provided an experiment name or id** → inspect that experiment.
   - **User asked for the latest experiment and does not want a fresh one** → resolve it from the server, never from saved logs: the fetch script with no argument fetches the most recently created `evals-` experiment. Saved logs under `.debug/` only cover runs made through this workflow; the user or another session may have run evaluations since the last saved log, possibly with a different configuration. If the latest experiment has failed or missing runs, that incompleteness is itself a finding — analyze it; do not silently fall back to an older experiment.
   - **Otherwise, run a fresh evaluation first**:
     - Make sure the docker compose stack is up: `./stack.sh ps`; if not, `./stack.sh up -d`.
     - Confirm the evaluation dataset has been bootstrapped (fresh stacks run the bootstrap automatically; re-run with `./stack.sh bootstrap` if a dataset is missing or you have edited dataset files — see step 5).
     - Run the evaluation from the repo root: `uv run evals --platform phoenix`. Honor flags the user gave, e.g. `--evals-config-name`, `--agent-config-name`, `--example-filter`, `--evaluator-filter`; otherwise use the defaults. This blocks until the experiment finishes; the experiment is named `evals-<timestamp>-<run_id>` and is attached to the dataset named in the evaluation config (`config/evaluations/phoenix/<name>.yaml`).
     - Always save the evaluation's output to a log file, so you can go back to it without re-running: `mkdir -p .debug/evals/phoenix && uv run evals --platform phoenix 2>&1 | tee .debug/evals/phoenix/eval-$(date +%Y%m%d-%H%M%S).log`. Evaluation runs are expensive (agent runs plus judge calls). Don't pipe the `tee`'d stream to `head`/`less`: closing the pipe sends SIGPIPE and can truncate the log file mid-write, so page through the saved log separately. For a long run you may background it instead (`nohup uv run evals --platform phoenix > <log> 2>&1 &`); its progress lines are carriage-return-separated, so read them with `tr '\r' '\n' < <log> | tail`.
     - Note the experiment name or id the evaluation prints (the `🔗 View this experiment:` line carries the base64 id), so the experiment can be fetched later by id instead of relying on "most recent". The experiment name's timestamp is a few seconds after the log filename's (the experiment is created when the run starts, not when the command is invoked) — never resolve an experiment by its log filename.
2. Fetch the experiment data (from the repo root):

   ```bash
   uv run python .agents/skills/debug-phoenix-evals/scripts/fetch_evals_experiment.py [experiment_name_or_id]
   ```

   - Pass the experiment name/id the user gave; with no argument the script fetches the most recently created experiment whose name starts with `evals-` (even if its runs failed or are missing) — which is the experiment created in step 1.
   - Add `--full` when a verdict hinges on the complete text (an agent output, evaluator explanation, or example field): it prints those fields untruncated instead of the default previews, so a passing or failing judgment can be checked against the exact wording.
   - The output contains the experiment's run counts, the dataset's examples (inputs + expected outputs), the per-run agent output, the per-run evaluator evaluations (with errors and explanations), and a summary of evaluator outcomes across all runs, flagging evaluators that failed on every run (those record no result at all).
   - Save the fetch output to a log file as well, e.g. `... | tee .debug/evals/phoenix/fetch-$(date +%Y%m%d-%H%M%S).log`, so it can be re-analyzed without re-fetching. (Fetching is cheap and read-only.)
   - The summary only covers evaluators that logged results; an evaluator that logged nothing is absent from it, so cross-check the evaluators listed in the evaluation config (`config/evaluations/phoenix/*.yaml`) against the summary and treat any missing one as a likely failure.
3. Read the full output and analyze it with your judgment. You are looking for problems in the evaluation itself — in the dataset/examples or in the evaluators — while assuming the agent is fixed. A failing result is not automatically an eval bug: read the evaluator's explanation, and if it describes agent behavior (wrong facts, hedging, a failed memory recall, a tool the agent never called) the issue is agent-side — report it, do not fix it (see Rules). Treat a failing result as eval-side only when the evaluator or the example is at fault (e.g. a judge that can't see the evidence it needs, an evaluator misparsing the agent's output, or an expectation that no longer matches the benchmark's intent). Before analyzing, check the working tree for uncommitted changes (`git status`, `git diff HEAD`): they are new code not yet confirmed bug free, so treat the code paths they touch as suspect while attributing failures (see Rules). Cross-check the pieces against each other: the dataset examples, the agent outputs, the evaluator results and explanations, and the run-level counts, and use your own judgment to decide what is wrong and why. Check that every configured evaluator appears in the summary — a whole evaluator missing from the results (e.g. all its judge invocations failed) is itself a finding, distinct from per-record errors.
4. Report your findings to the user: a list of issues, each with evidence from the output (example indices, error messages, result values) and which part of the evaluation it affects (dataset or evaluators). If nothing is wrong, say so, noting anything suspicious you could not conclusively attribute.
5. Fix the issues that are in scope (see Rules), then re-run to confirm. Code and config fixes take effect on the next `uv run evals`. A dataset example edit does **not**: the eval reads the dataset registered in Phoenix, not the repo files, so after editing a dataset file run `./stack.sh bootstrap` to re-sync it before re-running — otherwise the re-run silently uses the stale registered copy and the fix looks like it did nothing. The bootstrap upserts examples by id and publishes a new immutable dataset version (past experiments keep the version they ran against), but it cannot delete examples: one removed from the repo is not pruned from the registered dataset (Phoenix has no delete endpoint), so the eval will still run it.

6. Reflect on the run and propose improvements to this skill based on what happened during it (see Skill improvement).

## Targeted runs

A full run over all examples and evaluators is not always needed. When the scope is clear, restrict the run instead, so it finishes faster and the output stays focused:

- **Debugging a specific evaluator** — e.g. the user is working on an evaluator or names one: run the eval with `--evaluator-filter <name>` (names are the keys under `evaluators:` or `session_evaluators:` in the evals config, `config/evaluations/phoenix/<name>.yaml`) so only that evaluator runs. Add `--example-filter` patterns to include only examples that exercise it, i.e. examples whose input/expected output satisfy its applicability gate — the record-level evaluators apply to scripted examples and the session-level evaluators to goal-based examples; the dataset section of the fetch output shows each example's input and expected output. If you cannot tell which examples exercise it, do a full run first and look at which runs recorded no evaluation for it.
- **Debugging a specific example** — the user points at one (or a few) examples: run with `--example-filter <id>` (repeatable; globs work). Do not add an evaluator filter: let all configured evaluators run; an evaluator that does not apply to that example records no evaluation, which is expected, not a failure.

Suggest the targeted mode when the context makes it obviously useful: if the user mentions an evaluator they are working on, offer to run just that evaluator; if the user points at a failing example, offer to run just that example.

## Reading the output

- Dataset examples are printed with their id in brackets (what `--example-filter` matches) and their shape (`conversation`, `single-turn`, or `goal-based`). Goal-based examples are simulated conversations judged by the session-level evaluators only.
- A built-in judge evaluator's prompt lives in the installed Phoenix package under `phoenix/evals/__generated__/classification_evaluator_configs/` (generated config objects, not a `.py` module) — inspect its prompt template before attributing a verdict to a prompt rule.
- A verdict whose explanation is empty, a placeholder (`n/a`, `...`), or meta-commentary about the rubric instead of a judgment is an unsubstantiated judge output: the label can be wrong (e.g. `refusal: refused :: n/a` on a complete report), so attribute it to judge-model reliability, not to the agent or the evaluator wiring.

## Rules

- Fixes to the evaluation are in scope: dataset files in this repo, evaluation configs (`config/evaluations/`), and the evaluator/evaluation implementation under `src/evaluations/` and `src/bootstrapping/`.
- Uncommitted changes (staged or unstaged) are new code not yet confirmed bug free. When running this skill, check `git status` and the working diff, and review the uncommitted changes for bugs when a failure could trace to code they touch — newly added functionality is a prime suspect. The "the agent is fixed" assumption does not extend to uncommitted work-in-progress code: a bug found there is a finding to report, even when it is in the agent implementation. Fixing such a bug still needs the user's explicit approval, per the rule above.
- Do not modify the agent implementation or its config in `src/tech_market_researcher/`, by default or at all, unless the user explicitly asks. If the evidence suggests the issue is actually in the agent implementation, do not fix it — tell the user what you found and where you think the fix belongs.
- Do not modify any datasets or dataset examples on the Phoenix server — no adding, editing, or deleting examples through the API or directly. Changes to the dataset files in this repo are the only allowed form of a dataset fix; an edit only reaches the eval after `./stack.sh bootstrap` re-syncs the Phoenix-registered dataset the eval actually reads (see step 5).
- Do not access the Phoenix database (Postgres) directly; the Phoenix client / REST API is the only allowed access path.
- If the user did not provide an experiment name and does not object to running a fresh evaluation, just run one — do not ask.
- Evaluation runs are expensive. Never re-run one just to re-read its output: the eval command's output and the fetch script's output are saved under `.debug/evals/phoenix/` (gitignored); consult the saved logs. But saved logs are a cache for re-reading output, not a registry of experiments: they only cover runs made through this workflow, and the user may have run evaluations since (with different configs). Never identify "the latest experiment" from saved log timestamps — resolve the experiment from the server first (the fetch script's no-argument default does this). If an experiment's output was lost, fetch the experiment again (the fetch script is cheap and read-only) — re-running the evaluation is the last resort.
- The script is read-only; it never mutates Phoenix state.

## Skill improvement

At the end of every run, whether or not issues were found, reflect on how the run went and propose improvements to this skill based on what actually happened.

- Propose a change when the run surfaced friction: a command or flag that failed or behaved unexpectedly, fetch output that misled you or lacked information you needed, a step ambiguous enough that you had to guess, a rule that contradicted what you observed, a workaround you had to invent, or a dead end that cost effort.
- Ground each proposal in the run: cite the evidence (the command that failed, the output that misled, the ambiguity you hit) and state the concrete change — exact wording for this file, or a change to `scripts/fetch_evals_experiment.py` when the friction is in the script.
- Present the proposed edits to the user and apply them only after approval; never edit this skill or its script silently.
- Propose only what the run actually showed: no speculative or stylistic rewrites, and no changes to the skill's scope or rules unless the run proved one wrong or incomplete.
- If the run went smoothly and there was no friction, say nothing — silence is the signal that the skill needs no change.
- Check whether the improvement also applies to the sister skill (`.agents/skills/debug-mlflow-evals/`) and propose porting it there, so the two skills do not silently diverge.
- When applying an approved change, keep the skill terse: it is loaded into agent context, so prefer tightening or replacing existing text over adding new prose.
