# Tech Market Researcher

> **Demo project**: a personal agent built on the [deepagents](https://github.com/langchain-ai/deepagents) library, together with a docker compose stack of supporting services and tools, and evaluations (MLflow and Phoenix) run against it — showcasing advanced features of deepagents, MLflow, and Phoenix.
>
> **Built with the [Pi](https://pi.dev/) agent harness** and Qwen models:
>
> - [OMLX](https://omlx.ai/) (local): [Jundot/Qwen3.8-27B-oQ4e-mtp](https://huggingface.co/Jundot/Qwen3.8-27B-oQ4e-mtp), [mlx-community/Qwen4-35B-A3B-oQ4h-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4h-mtp)
> - EC2 (vLLM, [CloudFormation stack](assets/infrastructure/cloudformation/inference-server/README.md)): [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8), [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
>
> Development was heavily human-steered, with direction given commit by commit.

## Design

See [design.md](documentation/design.md) for the design and architecture diagrams, [configuration.md](documentation/configuration.md) for agent config examples, and [models.md](documentation/models.md) for the models exposed through the AI Gateway.

## Start

```bash
./stack.sh up -d
```

This also runs the bootstrap, which provisions the stack's resources (S3, MLflow, Phoenix) from `config/`. It is idempotent; re-run it any time with `./stack.sh bootstrap` (e.g. after updating the bootstrap config). Note that gateway endpoints and their API keys are written into the AI Gateway during the bootstrap, so if you change an endpoint URL or a secret in `.env` you must re-run the bootstrap for the gateway to pick it up.

The stack exposes:

| Service | URL | Notes |
| --- | --- | --- |
| [MLflow](https://mlflow.org) (UI) | [http://0.0.0.0:5000](http://0.0.0.0:5000) | experiments, models, AI Gateway |
| [SearXNG](https://docs.searxng.org/) (UI) | [http://0.0.0.0:8384](http://0.0.0.0:8384) | local metasearch backend for the search tool; its JSON API powers the agent, no login |
| [MinIO](https://min.io) (UI) | [http://0.0.0.0:9001](http://0.0.0.0:9001) | log in with `minio` / `minio12345` (fixed local default; MinIO requires an 8+ char root password) |
| [pgAdmin](https://www.pgadmin.org) (UI) | [http://0.0.0.0:5050](http://0.0.0.0:5050) | log in with `admin@example.com` / `pgadmin12345` (fixed local default, override with `PGADMIN_PASSWORD`); the MLflow, Phoenix, and agent databases are pre-configured with the `MLFLOW_DB_*` / `PHOENIX_DB_*` / `AGENT_DB_*` credentials from `.env` |
| [Arize Phoenix](https://arize.com) (UI) | [http://0.0.0.0:6006](http://0.0.0.0:6006) | LLM/agent observability server + UI; also the OTLP HTTP collector on `6006` and gRPC collector on `4317` |
| Gradio App (Web UI) | [http://0.0.0.0:8899](http://0.0.0.0:8899) | chat app for the agent; not part of the docker stack — started separately with `uv run agent_gradio_app` |
| Textual App (Web UI) | [http://0.0.0.0:8898](http://0.0.0.0:8898) | chat app for the agent; not part of the docker stack — started separately with `uv run agent_textual_app` |
| [MinIO](https://min.io) (S3 API) | `http://0.0.0.0:9000` | S3 endpoint for MLflow artifacts (`MLFLOW_S3_ENDPOINT_URL`) |
| MLflow database ([Postgres](https://www.postgresql.org)) | `0.0.0.0:5433` | backend store; credentials in `.env` (`MLFLOW_DB_*`) |
| Phoenix database ([Postgres](https://www.postgresql.org)) | `0.0.0.0:5434` | backend store; credentials in `.env` (`PHOENIX_DB_*`) |
| Agent database ([Postgres](https://www.postgresql.org)) | `0.0.0.0:5435` | agent's database; credentials in `.env` (`AGENT_DB_*`) |
| [Chroma Admin](https://github.com/flanker/chromadb-admin) (UI) | [http://0.0.0.0:8385](http://0.0.0.0:8385) | web UI for the Chroma vector stores; on first use it shows a setup page with the connection settings below |
| [Chroma](https://www.trychroma.com/) (API) | [http://0.0.0.0:8386](http://0.0.0.0:8386) | vector store (RAG); API only, no UI, no auth (local service) |
| [Chroma for Evals](https://www.trychroma.com/) (API) | [http://0.0.0.0:8387](http://0.0.0.0:8387) | second vector store instance, used by the evals |

The Chroma Admin UI is stateless: its setup page (shown until you save settings, kept in your browser's localStorage) asks for the Chroma connection — use connection string `http://chroma:8000` (queries run server-side in the UI container, so it must be the container name, not `http://localhost:8386`), tenant `default_tenant`, database `default_database`, and no auth.

The agent's browser capability (reading JS-heavy pages, driving logins, and capturing screenshots as multimodal evidence in reports) runs headless Chromium on the machine the agent runs on, through Playwright. Install its browser binary once per clone:

```bash
uv run playwright install chromium        # the browser binary
uv run playwright install-deps chromium   # the system libraries it needs (asks for sudo)
```

When the binary or its libraries are missing, the agent fails at startup (the browser is launched during the build). See [design.md](documentation/design.md) for how the capability works.

## Run the agent

```bash
uv run agent_cli
```

Starts an interactive chat REPL against the MLflow AI Gateway configured in `.env`. Flags: `--config-name` (name of the config to load; its file `<name>.yaml` is read, default `dev`), `--extra-mixin` (alias `--x-mx`; mixin from `config/agent/mixins/` applied on top of the loaded config, repeatable in order, e.g. `--x-mx bedrock-nova-lite`), `--user-id`, `--session-id`, and `--time-zone` (user IANA time zone used by tools that report times, e.g. `Europe/Madrid`).

Config examples (sandbox backend, subagents) are in [configuration.md](documentation/configuration.md).

### Gradio App

```bash
uv run agent_gradio_app
```

Starts a [Gradio](https://gradio.app) chat web UI for the agent on port `8899`, listening on `0.0.0.0`, so it is reachable at `http://localhost:8899`. The flags are `--config-name` and `--extra-mixin` (alias `--x-mx`; same semantics as the CLI). User id, session id and time zone are selected in the UI: editable textboxes pre-filled with the defaults (the session id is a random one per server start), and the Apply button switches the agent to the conversation thread stored under that context and loads its saved messages.

### Textual App

```bash
uv run agent_textual_app
```

Starts a [Textual](https://github.com/Textualize/textual) chat web UI for the agent on port `8898`, served to a browser by [textual-serve](https://pypi.org/project/textual-serve/); each browser connection runs its own app instance. It listens on `0.0.0.0`, so it is reachable at `http://localhost:8898`; when `TAILSCALE_HOST_NAME` is set in `.env` it also advertises that host as its public URL, so devices on the Tailscale mesh can reach it. The flags are `--config-name` and `--extra-mixin` (alias `--x-mx`; same semantics as the CLI); user id, session id and time zone are selected in the UI.

## Run the evaluations

```bash
uv run evals
```
Runs the agent against an evaluation dataset and scores each record with the configured evaluators: LLM judges served through the AI Gateway, plus platform-specific code evaluators (e.g. exact match and regex checks on Phoenix).

The `task_success` metric (code evaluator on Phoenix, code scorer on MLflow) scores each record 1.0/0.0 for whether the agent run produced a response, so its mean is the task success rate. The other evaluators skip a failed run rather than judge a missing response, so their means cover successful runs only.

Records may span several user turns: the evals run them as one conversation per record. Conversation-level evaluators (e.g. `completeness`/`user_friction`/`conversation_expected_facts` on Phoenix, `conversation_guidelines`/`conversation_expected_facts` on MLflow) judge the full transcript, with the seeded history annotated as planted context so the judges treat it as context rather than the agent's own output.

Records may also be goal-based: an LLM-simulated user (with a persona and optional simulation guidelines) converses with the agent until the goal is achieved or the record's turn cap (`max_turns`) is reached. Both platforms run the simulated conversations inside the same eval run, and session-level evaluators (`conversational_safety`, `conversation_completeness`, `knowledge_retention`, `session_expected_facts`, `session_guidelines`, `user_frustration`) judge each simulated conversation as a whole, while the record-level evaluators judge scripted records only. Simulated conversations need a checkpointer, so enable `supervisor.checkpointer` before running them.

The platform is selected with `--platform`: `mlflow` (default) stores the results as MLflow evaluation runs under the dataset's experiment, and `phoenix` stores them as a Phoenix experiment attached to the dataset.

Requires the docker compose stack to be running and the dataset to have been bootstrapped. After each run, the evals code deletes the vector-store collections the agent created during the run, so the evals database stays clean between runs.

The evals score against the copy of the dataset registered in MLflow, not the YAML files under `assets/datasets/` directly. After editing a record's YAML, re-run `./stack.sh bootstrap` to re-sync the registered dataset; until then the evals silently use the stale registered copy and the edit has no effect.

Flags:

- `--agent-config-name` — name of the agent config to load, its file `<name>.yaml` will be read (default `dev`)
- `--evals-config-name` — name of the evaluations config to load from `config/evaluations/<platform>/` (default `main`)
- `--platform` — `mlflow` (default) or `phoenix`
- `--record-filter` (alias `--example-filter`) — repeatable glob pattern matched against the records' unique ids, e.g. `benchmark/records-002/1` or `benchmark/records-002/*`; runs only the matching records
- `--evaluator-filter` (alias `--scorer-filter`) — repeatable glob pattern matched against the evaluators' names, e.g. `faithfulness` or `retrieval_*`; runs only the matching evaluators, useful when developing a single evaluator
- `--extra-mixin-evals` (alias `--x-mx-ev`) — mixin from `config/evaluations/<platform>/mixins/` applied on top of the evals config
- `--extra-mixin-agent` (alias `--x-mx-ag`) — mixin from `config/agent/mixins/` applied on top of the agent config

Both extra-mixin flags are repeatable and applied in order, e.g. `uv run evals --x-mx-ev bedrock-nova-lite --x-mx-ag bedrock-nova-lite`.

For a quick smoke test, pass the `dev-sample` mixin (`--x-mx-ev dev-sample`): it swaps the full benchmark for the small developer-sample datasets (one record per dimension) on either platform, so a run finishes fast and cheaply before a full evaluation.

The evaluation suite doubles as the project's end-to-end tests: it exercises the agent's whole logic end to end, so it is the main quality check, and unit/integration tests are kept few. This is a demo, so exhaustive coverage is not the goal — unit tests would still have value, but they are not the focus.

Running the evaluations is not free: every run makes LLM calls that cost money on cloud models, or time on slower local models, so the suite is run from time to time rather than on every change, which is enough to catch regressions.

The evaluations test three connected things: the quality of the code, the quality of the eval dataset (the benchmark), and the quality of the evals harness and evaluators. The quality guarantee comes from a combination of metrics rather than the error rate alone (see [design.md](documentation/design.md)). Each evals platform has a skill that runs the evals and fixes issues in the code or the datasets — `debug-mlflow-evals` and `debug-phoenix-evals`; see the skills for details.

## Common commands

```bash
./stack.sh ps                      # status
./stack.sh logs -f mlflow_server   # follow one service
./stack.sh down                    # stop and remove containers
./stack.sh bootstrap               # re-run the (idempotent) bootstrap, e.g. after updating its config; forwards extra args (e.g. `--x-mx <name>` to apply an extra mixin)
```

## Pre-commit hooks

The repo uses the [pre-commit](https://pre-commit.com) framework: `.pre-commit-config.yaml` (tracked in git) declares the code-quality checks, and a git hook runs them on every `git commit` against the staged Python files. Formatting tools auto-fix and re-stage any changes; checkers fail the commit on errors.

### Install

Setup is per-clone:

```bash
uv sync --group dev         # 1. install the checkers into the project venv
uv tool install pre-commit  # 2. install the pre-commit tool
pre-commit install          # 3. wire the hook into git (writes .git/hooks/pre-commit)
```

If `uv tool` is not available, you can install pre-commit manually (e.g. `pip install pre-commit` or `pipx install pre-commit`). The reason pre-commit is installed as a standalone tool rather than added to `pyproject.toml` is that the git hook it generates calls the `pre-commit` binary from your `PATH` on every commit, so it must exist outside the project venv.

### Updating the config

Changes to `.pre-commit-config.yaml` are picked up automatically. Re-run `pre-commit install` only if you change the hook stage/type (e.g. `--hook-type pre-merge-commit`).

Do not install a pre-commit `pre-push` hook here — it would overwrite the custom force-push guard documented below.

### Run the checks manually

```bash
pre-commit run --all-files   # run all checks on every file
pre-commit run <id>          # run a single check (ids in .pre-commit-config.yaml)
```

You can also run any of the checkers in the `dev` group directly, e.g. `uv run <tool> src/`.

### Bypassing the hook in an emergency

If you need to save work fast (e.g. battery about to die and need to push my work) and the checks are blocking you, skip the hook with:

```bash
git commit --no-verify -m "emergency save"
```

This commits exactly what you have without running any of the checks. Fix the lint/type issues later with a normal commit.

## Pushing to main

This is a personal repo: pushing directly to `main` is allowed and expected — there is no PR workflow. Regular (fast-forward) pushes to `main` and all other branches work normally.

GitHub does not offer branch protection on free accounts, so server-side branch rules (e.g. disallowing force push) cannot be configured. Instead, a local `pre-push` hook guards against the dangerous operations on `main`: **force pushes (non-fast-forward) and deletion of the branch are rejected**, so an accidental `git push --force` or `git push --delete main` can't rewrite or erase published history. Everything else — fast-forward pushes, creating `main`, other branches, deleting feature branches — is unaffected.

### Install the pre-push hook

The hook lives in `scripts/git-hooks/pre-push` (tracked in git). Setup is per-clone, since git hooks are local to each `.git` directory:

```bash
cp scripts/git-hooks/pre-push .git/hooks/pre-push
chmod +x .git/hooks/pre-push
```

## Learning Resources

- [LangChain Deep Agents documentation](https://docs.langchain.com/oss/python/deepagents/overview) — docs for the `deepagents` framework the agent is built on.
- [Evaluating and Improving Agentic Applications](https://learn.deeplearning.ai/courses/evaluating-and-improving-agentic-applications) — DeepLearning.AI course on evaluating and improving agents, which uses Phoenix by Arize.

## License

Licensed under the [MIT License](LICENSE).
