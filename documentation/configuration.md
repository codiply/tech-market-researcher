# Configuration

Examples of agent config settings, as they appear in the agent's YAML config. For how configs are loaded and merged, see [design.md](design.md).

## Model providers

Providers are declared under `model_providers`, keyed by the name referenced from `model` settings (e.g. the supervisor's model or the indexers' default `indexing.default_embeddings_model`). Two kinds are supported.

OpenAI-compatible providers (the default) reach the model over HTTP. Exactly one of `base_url` or `base_url_env_var_name` is required, and `api_key_env_var_name` optionally names the env var holding the API key:

```yaml
model_providers:
  omlx:
    base_url_env_var_name: OMLX_BASE_URL
    api_key_env_var_name: OMLX_API_KEY
```

Bedrock providers call the Bedrock runtime API directly with `boto3`, using the credentials from boto3's default provider chain (env vars or `~/.aws`) — no API key is read from config. The `region_name` (required) pins the AWS region:

```yaml
model_providers:
  bedrock_aws_credentials:
    kind: bedrock_aws_credentials
    region_name: eu-west-1
```

Only embeddings models support the ``bedrock_aws_credentials`` kind (e.g. `amazon.titan-embed-text-v2:0` as the default `indexing.default_embeddings_model`); chat models on a Bedrock provider fail at startup with a configuration error. Chat access to Bedrock-hosted models goes through the MLflow Gateway via an openai-compatible provider instead.

## Model context window

Long research sessions are kept inside the model's context window by the context-engineering middleware that `create_deep_agent` installs by default: large tool results and evicted conversation history are offloaded to files in the agent's filesystem backend, and older history is summarized as the conversation approaches the window.

Two settings control how much context a model may use:

- `max_input_tokens` (per model): the context window the model is served with. The serving stack decides this (e.g. vLLM's `--max-model-len`) and the gateway does not report it at runtime, so each model setting pins it from the serving harness's model catalog. Models that omit it fall back to a conservative default. Set it on the supervisor's `model` or a subagent's `model`.
- `models.max_input_tokens_cap` (global): a ceiling on the effective window. Conversations degrade as they grow, so a model served with a larger window is capped to this; smaller windows pass through untouched.

```yaml
supervisor:
  model:
    provider: mlflow_gateway
    name: omlx.Qwen4-35B-A3B-oQ4h-mtp
    max_input_tokens: 225280
```

Because mixins merge into `_common.yaml`, a model-switching mixin that omits `max_input_tokens` inherits the default model's window, so every mixin that changes the model pins its own.

## Sandbox backend (Kubernetes)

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

## Code interpreter

The code interpreter middleware adds a sandboxed JavaScript REPL to the supervisor. `supervisor.code_interpreter.enabled` turns it off entirely; the defaults below then have no effect.

- `timeout_seconds` (default `60`): per-eval deadline in seconds, measured inside the QuickJS VM; an eval that exceeds it fails. `null` disables the deadline.
- `memory_limit_mb` (default `64`): maximum QuickJS heap, in MiB.
- `max_ptc_calls` (default `256`): maximum programmatic tool calls one eval may make.
- `max_result_chars` (default `4000`): results and console output blocks are independently truncated to this many characters.
- `mode` (default `thread`): how long the variables and globals of earlier `eval` calls survive — for the whole conversation (`thread`); for one full agent reply to a user message, which spans all of its tool calls and LLM calls (`turn`); or never, with each `eval` running in a fresh REPL (`call`).
- `capture_console` (default `true`): buffer `console.log/warn/error` calls into stdout blocks alongside the eval result.
- `max_snapshot_mb` (default `null`): maximum persisted REPL snapshot size, in MiB; `null` leaves it unbounded.
- `subagents` (default `false`): give the REPL its dynamic subagents bridge; set `true` to opt in.

By default, the code interpreter's REPL has no access to the agent's filesystem backend. `supervisor.code_interpreter.backend_access` gives the REPL an `fs` bridge (read, write, list, stat, and delete) to the backend. It is a config validation error unless the [sandbox backend](#sandbox-backend-kubernetes) is selected, so the REPL can only ever reach the pod's filesystem, never the host:

```yaml
supervisor:
  backend:
    kind: sandbox
  code_interpreter:
    enabled: true
    timeout_seconds: 60
    backend_access: true
```

The per-capability `include_in_interpreter` flags expose the capability's tools to the REPL's programmatic tool calling. They are ignored (a warning is logged) when the code interpreter itself is disabled.

## Persistent memory

The agent remembers its users across sessions through four independently switchable sub-features under `supervisor.memory`. `store`, `episodic_recall` and `consolidation` reuse the postgres checkpointer's connection, so enabling any of them on a non-postgres checkpointer fails config validation at startup with an error naming the missing dependency. `files` is filesystem-based and has no such requirement. `consolidation` also writes into the store's per-user document, so enabling it with `store` off fails config validation too.

The *Storage layout* table in design.md (Persistent memory) lists every schema and folder these sub-features use, which are read-only for the agent, and which are updated during a conversation.

- `store` — semantic memory on the agent's Postgres via deepagents' `MemoryMiddleware` and `StoreBackend`. It keeps its own schema (`schema_name`, default `memory`) so memory rows never mix with checkpoint rows, and holds two `AGENTS.md` documents: a per-user one (preferences, companies covered) under a user namespace, and an agent-scoped one (learned heuristics) shared across the deployment. `user_scoped_agent_memory` (default `false`) scopes that agent-scoped document per user instead — the evals set it `true` so one record's learned heuristics cannot leak into another record's or run's. The agent reads both at session start and updates them mid-conversation.
- `files` — per-user memory files (`interests.md`, `portfolio.md`, `preferences.md`) on the filesystem backend under `root_dir`, plus an org-level policy memory under `policy_dir`. Both are mounted through the composite backend under `/memories/`, so the file tools reach them like any other path. The policy memory is read-only — a filesystem permission denies writes to `/memories/policy/**`. `policy_dir` must exist, or the agent fails at startup; the policy content is its `AGENTS.md`.
- `episodic_recall` — a `search_past_conversations` tool for looking up the agent's own past conversations with the same user ("last time you researched vendor X, we found ..."). Threads are scoped to the current user and ranked by the supervisor's model for relevance, falling back to recency when the ranking model is unavailable.
- `consolidation` — background memory consolidation ("sleep-time compute"): the `memory_consolidation` background process reads the user's recent conversations from the checkpointer, merges the durable facts into the user's semantic memory document (the store's per-user `AGENTS.md`) with its model, and writes the updated document back, so later sessions start with the consolidated memory. It runs off the conversation hot path — never adding latency to a turn. A production system would trigger it from a scheduler (e.g. a periodic sweep), but here the trigger point is chosen manually: from the UIs (a "Consolidate memory" button: the user in the User ID box, or every user when the box is empty), and by eval records that declare it in their `background_processes` hooks (typically in `before_conversation`, after the replay of previous conversations, so the conversation under test starts with the consolidated memory; see design.md). `memory_consolidation` requires a user id and consolidates strictly (failures raise); the separate `memory_consolidation_all_users` process sweeps every user best-effort (one user's failure is logged, never sinks the sweep), so the sweep can't be triggered by accident. Evals keep a disallowed list of background processes: a record may not declare the sweep, since it acts on users beyond the record's eval user.

```yaml
supervisor:
  memory:
    store:
      enabled: true
      # Dedicated Postgres schema; must be a plain SQL identifier.
      schema_name: memory
      # Scope the agent's learned heuristics per user instead of sharing one document.
      user_scoped_agent_memory: false
    files:
      enabled: true
      root_dir: .storage/agent/memory
      # Org-level read-only policy memory (a repo asset).
      policy_dir: assets/memory-policy
    episodic_recall:
      enabled: true
      # Upper bound on the user's past conversations kept for ranking per call.
      max_threads_scanned: 50
      # Upper bound on past conversations returned to the agent.
      max_results: 5
    consolidation:
      enabled: true
      # Upper bound on the user's most recent conversations considered per run.
      max_conversations: 10
      # Model the merge runs on; the common config pins it to the supervisor's model, and
      # mixins that switch the supervisor's model pin the same model here.
      model:
        provider: mlflow_gateway
        name: omlx.Qwen4-35B-A3B-oQ4h-mtp
        max_input_tokens: 225280
```

Each sub-feature defaults to `enabled: false`; omit its section or set `enabled: false` to disable it. The common agent config enables all four.

## Rubric-gated reports

The rubric gate adds runtime self-correction to the supervisor: a grader model judges each response against configured criteria and feeds the failures back to the agent, which revises until the grader is satisfied or the iteration cap is reached. `supervisor.rubric.enabled` turns the gate on or off; when it is off, the settings below have no effect. The criteria the common config ships with describe what "done" looks like for a market report (structure, cited sources, quantified claims, vendor coverage); they apply only to report-shaped responses, so greetings and clarifying questions are never gated:

```yaml
supervisor:
  rubric:
    enabled: true
    # Maximum grader iterations per response; the agent stops revising when the cap is reached.
    max_iterations: 3
    # Model the grader runs on; omit to inherit the supervisor's model. It is a full model
    # config, so the grader's context window can be pinned separately via `max_input_tokens`.
    # model:
    #   provider: mlflow_gateway
    #   name: omlx.Qwen4-35B-A3B-oQ4h-mtp
    #   max_input_tokens: 225280
    # Scope note prepended to the criteria; required when enabled.
    scope_note: >-
      These criteria apply when the agent's response is a market research report or analysis. (...)
    criteria:
      - The response is a structured market research report with clear sections (...).
      - Claims about vendors, products or market trends are grounded in concrete sources (...).
```

- `criteria` (required when enabled): what "done" looks like, one criterion per entry. It is a config validation error to enable the gate without criteria.
- `scope_note` (required when enabled): prepended to the criteria; tells the grader which responses the criteria actually apply to (report-shaped answers only, e.g.). It is a config validation error to enable the gate without it.
- `max_iterations` (default `3`): the grader may ask for revisions this many times per response before the agent settles for the current draft.
- `model` (optional): the grader's model; omitting it inherits the supervisor's model. Its `max_input_tokens` sets the grader's context window independently of the supervisor's.

Grader feedback is a synthetic notification message (source `rubric_grader`), not a user turn. The UIs label it as such: Textual shows a "Rubric grader" label, the CLI prints `grader>` turns, and Gradio renders the feedback as system messages.

## Subagents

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
      # model:  # optional; defaults to the supervisor's model when omitted
      #   name: <model name>
      #   provider: <key into model_providers>
```

A subagent can run on a model other than the supervisor's by setting `model` (a `name` and a `provider` key into `model_providers`); omitting it inherits the supervisor's model. This is useful for running extraction-heavy subagents on a cheaper or faster model while the supervisor stays on a stronger one.

A subagent can return its result to the supervisor as structured JSON instead of free text by setting `response_format` to a JSON Schema for the result. The schema's fields, types, and descriptions guide the subagent, and the supervisor receives the result as JSON:

```yaml
      response_format:
        type: object
        properties:
          summary:
            type: string
          confidence:
            type: string
            enum: [low, medium, high]
          sources:
            type: array
            items: {type: string}
        required: [summary, confidence, sources]
```

The schema must describe an object with non-empty `properties`, and `required` names must be declared properties; an invalid schema fails config loading. Omit the field for the default free-text result.

Two example subagents ship in the config, as mixins in `config/agent/mixins/`:

- `subagent-it-jobs-watch-researcher` appends an `it-jobs-watch-researcher` subagent, which researches UK IT job market trends on ITJobWatch (permanent and contract roles) and returns a free-text result.
- `subagent-web-researcher` appends a `web-researcher` subagent, which researches open-ended questions on the general web and returns structured findings via `response_format`.

They are enabled by default in the common agent config; other configs can add them to their `_mixins` list, or pass them at runtime with `--extra-mixin`.

Tool names must exist in the capability toolset of the running config (check the tool-definitions debug dump), so a tool whose capability is disabled fails the agent build.
