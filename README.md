# Tech Market Researcher

> **Built with the [Pi](https://pi.dev/) agent harness** and the Qwen3.8-27B model (Qwen 3.8, 27B parameters), used in two configurations: [Jundot/Qwen3.8-27B-oQ4e-mtp](https://huggingface.co/Jundot/Qwen3.8-27B-oQ4e-mtp) running locally on an M5 Pro MacBook via [OMLX](https://omlx.ai/), and [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) served with [vLLM](https://docs.vllm.ai/) on an EC2 instance. Development was heavily human-steered, with direction given commit by commit.

## Design

See [design.md](documentation/design.md) for the design and architecture diagrams, and [models.md](documentation/models.md) for the models exposed through the AI Gateway.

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

## Run the agent

```bash
uv run agent_cli
```

Starts an interactive chat REPL against the MLflow AI Gateway configured in `.env`. Flags: `--config-name` (name of the config to load; its file `<name>.yaml` is read, default `base`), `--extra-mixin` (alias `--x-mx`; mixin from `config/agent/mixins/` applied on top of the loaded config, repeatable in order, e.g. `--x-mx bedrock-nova-lite`), `--user-id`, `--session-id`, and `--time-zone` (user IANA time zone used by tools that report times, e.g. `Europe/Madrid`).

### Sandbox backend (Kubernetes)

By default, the agent's filesystem tools are backed by an on-disk directory. Selecting the sandbox backend in the agent config instead runs the agent's file operations — and shell commands, which only the sandbox backend exposes — inside a Kubernetes pod:

```yaml
supervisor:
  backend:
    kind: sandbox
    sandbox:
      namespace: default
      image: python:3.12-slim
```

**No manual setup is needed on the cluster**: the sandbox runs in raw mode, creating and managing its pod directly through the Kubernetes API with the active `kubectl` kubeconfig. No manifests, controllers, or CRDs are installed on the cluster — the only requirement is a running cluster that `kubectl` can reach (minikube). `./stack.sh up` starts minikube if it is not running, and `./stack.sh down` stops it (both are no-ops when minikube is not installed). Each pod comes with a deny-all NetworkPolicy, and both the pod and the policy are deleted automatically when the agent shuts down, so nothing lingers on the cluster.

### Subagents

The supervisor can delegate work to subagents, configured under `supervisor.subagents`. A subagent runs its own system prompt in an isolated context with a small, focused set of capability tools, and returns only its final result to the supervisor — its intermediate tool output stays out of the main conversation:

```yaml
supervisor:
  subagents:
    - name: it-jobs-watch-researcher
      description: >
        Researches trends in the UK IT job market on ITJobWatch, covering both permanent
        and contract roles, and reports the most in-demand skills together with their
        salary levels.
      system_prompt: |-
        You are an IT jobs market researcher. Your source is ITJobWatch (...)
        Use fetch_page to read the permanent and contract job adverts tables, paging
        deeper via the `page` query parameter. Summarise the market trends, including the
        most in-demand skills and their salary levels...
      tools: [fetch_page]  # capability tool names, max 5 per subagent
```

An example subagent ships in the config: the `subagent-it-jobs-watch-researcher` mixin in `config/agent/mixins/` appends an `it-jobs-watch-researcher` subagent, which researches UK IT job market trends on ITJobWatch (permanent and contract roles). Enable it by adding its name to a `_mixins` list, or pass it at runtime with `--extra-mixin`.

Tool names must exist in the capability toolset of the running config (check the tool-definitions debug dump), so a tool whose capability is disabled fails the agent build.

### Gradio App

```bash
uv run agent_gradio_app
```

Starts a [Gradio](https://gradio.app) chat web UI for the agent on port `8899`, listening on `0.0.0.0`, so it is reachable at `http://localhost:8899`. The flags are `--config-name` and `--extra-mixin` (alias `--x-mx`; same semantics as the CLI); user id, session id and time zone are fixed to their defaults.

### Textual App

```bash
uv run agent_textual_app
```

Starts a [Textual](https://github.com/Textualize/textual) chat web UI for the agent on port `8898`, served to a browser by [textual-serve](https://pypi.org/project/textual-serve/); each browser connection runs its own app instance. It listens on `0.0.0.0`, so it is reachable at `http://localhost:8898`; when `TAILSCALE_HOST_NAME` is set in `.env` it also advertises that host as its public URL, so devices on the Tailscale mesh can reach it. The flags are `--config-name` and `--extra-mixin` (alias `--x-mx`; same semantics as the CLI); user id, session id and time zone are selected in the UI.

## Run the evaluations

```bash
uv run evals
```
Runs the agent against an evaluation dataset; each record is scored by the configured evaluators — LLM judges served through the AI Gateway, plus platform-specific code evaluators (e.g. exact match and regex checks on Phoenix). The platform is selected with `--platform`: with `mlflow` (default) the results are stored as MLflow evaluation runs under the dataset's experiment, and with `phoenix` they are stored as a Phoenix experiment attached to the dataset. Requires the docker compose stack to be running and the dataset to have been bootstrapped. After each run, the evals code deletes the vector-store collections the agent created during the run, so the evals database stays clean between runs.

Flags:

- `--agent-config-name` — name of the agent config to load, its file `<name>.yaml` will be read (default `base`)
- `--evals-config-name` — name of the evaluations config to load from `config/evaluations/<platform>/` (default `main`)
- `--platform` — `mlflow` (default) or `phoenix`
- `--record-filter` — repeatable glob pattern matched against the records' unique ids, e.g. `benchmark/news/001` or `benchmark/news/*`; runs only the matching records
- `--extra-mixin-evals` (alias `--x-mx-ev`) — mixin from `config/evaluations/<platform>/mixins/` applied on top of the evals config
- `--extra-mixin-agent` (alias `--x-mx-ag`) — mixin from `config/agent/mixins/` applied on top of the agent config

Both extra-mixin flags are repeatable and applied in order, e.g. `uv run evals --x-mx-ev bedrock-nova-lite --x-mx-ag bedrock-nova-lite`.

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
