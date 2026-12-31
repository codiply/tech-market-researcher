# Design

## Main Architecture

```mermaid
flowchart LR
    agent["Agent"]
    gateway["AI Gateway<br/>/gateway/mlflow/v1"]
    models["Model servers<br/>OMLX · Bedrock · vLLM"]
    search["Search<br/>SearXNG · Tavily"]
    index["Web page index<br/>Chroma"]
    obs["Observability<br/>MLflow · Phoenix"]
    evals["Evaluations"]

    agent -->|LLM requests| gateway
    gateway --> models
    agent --> search
    agent --> index
    agent --> obs
    evals -->|runs the agent| agent
    evals -->|judge requests| gateway
```

The diagram is a high-level overview; each area is detailed in a subdiagram below (node names are shared between the subdiagrams).

### Agent runtime & models

```mermaid
flowchart LR
    subgraph host["Host (Ubuntu VM)"]
        main["supervisor agent"]
        subagents["subagents<br/>(configured)"]
        agent_fs[".storage/agent/backend<br/>Agent file storage (on-disk)"]
        agent_memory[".storage/agent/memory<br/>Memory files (on-disk)"]
        policy_memory["assets/memory-policy<br/>Org policy memory (on-disk)"]
        minikube["minikube<br/>Kubernetes cluster (sandbox pods)"]
    end
    subgraph docker["Docker (docker compose)"]
        gateway["AI Gateway<br/>/gateway/mlflow/v1"]
        agent_db["agent_db<br/>Postgres 17"]
    end
    macbook["MacBook (M5 Pro)<br/>OMLX server<br/>e.g. Qwen4-35B-A3B-oQ4h-mtp"]
    aws["AWS Bedrock<br/>e.g. eu.amazon.nova-2-lite-v1"]
    ec2["EC2 inference server (vLLM)"]

    main -->|LLM requests| gateway
    main -->|task tool| subagents
    subagents -->|LLM requests| gateway
    gateway -->|local model| macbook
    gateway -->|cloud model| aws
    gateway -->|ec2 model| ec2
    main -->|embeddings, not via gateway| macbook
    main -->|embeddings, direct via boto3| aws
    main -->|LLM requests, direct| ec2
    main -->|conversation checkpoints| agent_db
    main -->|memory store (own schema)| agent_db
    main -->|backend: on-disk filesystem| agent_fs
    main -->|memory files: on-disk filesystem| agent_memory
    main -->|policy memory: read-only mount| policy_memory
    main -->|backend: sandbox pod| minikube
```

- **Agent** — an agent built on [LangChain](https://www.langchain.com) [deepagents](https://github.com/langchain-ai/deepagents) framework (a main/supervisor agent, optionally with configured subagents), run interactively from the CLI or from a web UI (a [Gradio](https://gradio.app) app or a [Textual](https://github.com/Textualize/textual) app; see Developer Setup).
  - The supervisor can delegate work to subagents via the `task` tool: each subagent (configured under `supervisor.subagents`) runs its own system prompt in an isolated context with a focused set of capability tools (capped at 5), shares the supervisor's model, and returns only its final result, keeping its intermediate tool output out of the main conversation. A subagent can declare a JSON Schema `response_format`, in which case the supervisor receives its result as structured JSON instead of free text. The `subagent-it-jobs-watch-researcher` and `subagent-web-researcher` config mixins provide example subagents (an ITJobWatch job market researcher, and a general web researcher returning structured findings).
  - A runtime report-quality gate (configured under `supervisor.rubric`, on by default): a grader model — the supervisor's model unless one is pinned — judges each response against configured criteria and feeds the failures back to the agent, which revises until the grader is satisfied or the iteration cap is reached. The grader's feedback is a synthetic notification message that the UIs label separately from user and agent turns. The same section can also pin a per-response research budget (`max_searches`, `max_sites`): once spent, further `web_search` calls or fetches of new sites are refused with a message telling the agent to finish with the sources it already has — including calls made by subagents, which share the supervisor's counters — so rubric-graded hard questions cannot run unbounded research by delegating research to a subagent.
  - The conversation state is checkpointed by the LangGraph checkpointer, selected in the agent config: in-memory (per process) or Postgres, stored in a dedicated schema of the agent database so the conversation persists across UI restarts.
  - The backend for the agent's filesystem tools is selected in the agent config:
    - On-disk (default) — a dedicated directory in virtual mode, so the agent's file operations are confined to its own storage area (with a cap on the size of individual files it can read).
    - Sandbox — file operations, and shell commands via the `execute` tool, run inside an ephemeral pod in the minikube cluster, created at agent startup through the active kubeconfig and deleted at shutdown; it requires no cluster-side installation.
- **Persistent memory** — the agent remembers its users across sessions: store documents on the agent's Postgres (own schema), per-user memory files and a read-only org policy memory on disk, episodic recall over the user's own conversation threads, and background consolidation that merges recent conversations into the user's store document off the hot path. Configured under `supervisor.memory`; see Persistent memory for the dimensions, eval isolation, and replayed previous conversations.
- **[MLflow](https://mlflow.org) AI Gateway** — proxies OpenAI-compatible requests to either the local [OMLX](https://omlx.ai/) server on the MacBook (default) or [AWS Bedrock](https://aws.amazon.com/bedrock/), and records the agent's traces.
  - It also monitors token usage and cost in real time, and supports budgets that cap spending, so a runaway agent run can't keep consuming tokens and money indefinitely.

### Agent tools & capabilities

```mermaid
flowchart LR
    main["supervisor agent"]
    subgraph docker["Docker (docker compose)"]
        searxng["searxng<br/>SearXNG metasearch"]
        valkey["searxng_valkey<br/>Valkey (rate limiting)"]
        chroma["chroma<br/>Chroma (vector store)"]
        chroma_evals["chroma_evals<br/>Chroma (evals vector store)"]
    end
    tavily["Tavily<br/>search API"]
    engines["Search engines"]
    web["Web pages"]
    macbook["MacBook (M5 Pro)<br/>OMLX server<br/>e.g. Qwen4-35B-A3B-oQ4h-mtp"]
    aws["AWS Bedrock<br/>e.g. eu.amazon.nova-2-lite-v1"]

    main -->|search tool| searxng
    main -->|search tool - alternative| tavily
    main -->|fetch_page tool| web
    main -->|browser tools (Playwright)| web
    main -->|verify_source tool| web
    main -->|web page index tools| chroma
    main -->|web page index tools, when run from the evals| chroma_evals
    main -->|embeddings, not via gateway| macbook
    main -->|embeddings, direct via boto3| aws
    searxng -->|queries| engines
    searxng --> valkey
```

- **Search** — the agent's search tool uses either the local [SearXNG](https://docs.searxng.org/) metasearch backend (which fans out to many public search engines) or the [Tavily](https://tavily.com) API, one or the other.
  - It returns result titles, URLs and snippets only; a separate `fetch_page` tool fetches the content of individual pages (as markdown) when the agent needs it.
- **Browser** — a [Playwright](https://playwright.dev/)-backed headless Chromium browser (`browser_visit`, `browser_act`, `browser_screenshot`) lets the agent read JavaScript-heavy pages that `fetch_page` cannot render, drive login forms and pagination, and capture full-page screenshots as multimodal evidence.
  - Screenshots are uploaded to the agent's filesystem backend and cited in reports by path, so a finding can point at the visual evidence behind it (a chart or table on a JS-heavy page).
  - The browser keeps one context per conversation thread, so cookies and logins never mix across conversations and a page opened by `browser_visit` stays alive for `browser_act` interactions. Contexts are evicted when idle past `browser.idle_timeout_seconds` or beyond `browser.max_sessions` (least recently used first), and the browser is released when the agent shuts down.
  - The Playwright Chromium binary must be installed on the host the agent runs on (`playwright install chromium`, plus the system libraries via `playwright install-deps`); when it is missing, the agent fails at startup.
- **Source verification** — the `verify_source` tool opens a cited source (falling back to the browser for JavaScript-heavy pages) and has a judge model decide whether the source supports a claim, returning a verdict (`supported`, `partially_supported`, `unsupported`, `unreachable` or `error`) with the evidence excerpt.
  - Verdicts land in the agent's transcript, so the runtime rubric grader and the evaluation judges see which claims were checked against which sources; when the rubric gate is enabled, the grader is offered the same tool so it can verify cited sources at grading time, within the same per-response research budget as the agent's own research.
  - `browser_visit` and `verify_source` open a site, so they count against the rubric gate's distinct-sites research budget alongside `fetch_page`; browser page content also joins the consolidated RETRIEVER span the retrieval scorers judge against.
- **Web page index** — the agent indexes web pages in the Chroma vector store and queries them with similarity search; documents are embedded by the configured embeddings model, called directly by the agent (the AI Gateway does not proxy embeddings): the OMLX embeddings endpoint by default, or AWS Bedrock (a `bedrock_aws_credentials` provider).
- **Code interpreter** — an in-process JavaScript REPL ([QuickJS](https://quickjs.readthedocs.io/) via the [langchain-quickjs](https://pypi.org/project/langchain-quickjs/) middleware) exposes an `eval` tool for computation and data processing without a shell. By default (`mode: thread`) each conversation gets its own REPL slot, so script state persists across turns within a conversation but does not leak between conversations; `supervisor.code_interpreter.mode` can shorten the state lifetime to one full agent reply or to a single `eval` call.
  - By default the REPL has no access to the agent's filesystem backend. `supervisor.code_interpreter.backend_access` connects the REPL to the backend through its `fs` bridge (read/write/list/stat/delete); enabling it is a config validation error unless the sandbox (Kubernetes) agent backend is selected.
  - A capability section's `include_in_interpreter` setting makes that capability's tools callable from the REPL through a programmatic tool-calling bridge, subject to a per-call budget; the todo-list capability exposes its `write_todos` tool the same way. Setting `include_in_interpreter: true` on a capability that is disabled is a config validation error.
  - The REPL's dynamic subagents bridge (`supervisor.code_interpreter.subagents`) is off by default; enabling it is a deliberate opt-in.

### Evaluation platforms

```mermaid
flowchart LR
    subgraph host["Host (Ubuntu VM)"]
        main["supervisor agent"]
        mlflow_evals["MLflow evaluations"]
        phoenix_evals["Phoenix evaluations"]
    end
    subgraph docker["Docker (docker compose)"]
        subgraph mlflow_box["mlflow_server — MLflow"]
            gateway["AI Gateway<br/>/gateway/mlflow/v1"]
            datasets["Datasets"]
            eval_runs["Evaluation runs"]
        end
        phoenix_datasets["Datasets<br/>& experiments"]
        chroma_evals["chroma_evals<br/>Chroma (evals vector store)"]
    end

    mlflow_evals -->|runs the agent| main
    mlflow_evals -->|judge requests| gateway
    mlflow_evals -->|simulated user model| gateway
    mlflow_evals -->|reads datasets| datasets
    mlflow_evals -->|evaluation runs| eval_runs
    phoenix_evals -->|runs the agent| main
    phoenix_evals -->|judge requests| gateway
    phoenix_evals -->|simulated user model| gateway
    phoenix_evals -->|reads datasets| phoenix_datasets
    phoenix_evals -->|experiments| phoenix_datasets
    main -->|web page index tools, when run from the evals| chroma_evals
```

The evaluation code runs the agent over an evaluation dataset and scores each record with an LLM judge that also goes through the AI Gateway.

- Two platforms are supported: **MLflow** (datasets and results live in MLflow) and **Phoenix** (datasets and results are stored as a Phoenix experiment in Phoenix).
- A record's `input.messages` is a conversation: the trailing consecutive user turns are sent to the agent in order (one checkpointer session per record), and any earlier user/assistant turns are seeded as history. The platforms store the resulting transcript as the record output (Phoenix additionally stores the tool calls the agent made), so response-level evaluators see the final reply, conversation-level evaluators/scorers (e.g. `completeness`/`user_friction`/`conversation_expected_facts` on Phoenix, `conversation_guidelines`/`conversation_expected_facts` on MLflow) judge the full exchange, and the `tool_calls` evaluator on Phoenix checks the calls against the record's `expected_tool_calls` expectation. In the transcript, the seeded turns are annotated (a note line plus a `[history]` prefix on each seeded message) so the judges treat them as planted context rather than the agent's own replies.
- Records come in two families: **scripted** records, whose `input.messages` hold the conversation, and **goal-based** records, whose `input.goal` (plus an optional `persona` and `simulation_guidelines`) an LLM-simulated user pursues against the agent. Each simulated session is one agent session (one checkpointer session), running until the goal is achieved or the record's turn cap (`max_turns`, bounded by the configured cap) is reached. MLflow runs the goal-based family through its own `ConversationSimulator`; Phoenix ships no simulator, so the Phoenix harness runs its own simulated user inside the same experiment. Session-level scorers/evaluators judge each simulated conversation as a whole: the MLflow built-ins `conversational_safety`, `conversation_completeness`, and `knowledge_retention`, the `user_frustration` wrapper that maps MLflow's built-in three-way verdict onto a yes/no rating so it reaches the aggregated run metrics, plus the custom `session_expected_facts` and `session_guidelines` that mirror the record-level conversation scorers for scripted records; Phoenix judges the same set with custom judge prompts and its built-in `CompletenessEvaluator`. The record-level scorers/evaluators apply to scripted records only, and the session-level ones to goal-based records only, so a record is never judged by both families (except `task_success`, which scores both).
- When the agent is run from the evaluations, its web page index points at the dedicated `chroma_evals` Chroma instance instead of the main one, so evaluation runs do not pollute the agent's own index (see Evals vector store isolation).

### Supporting services

```mermaid
flowchart LR
    main["supervisor agent"]
    subgraph docker["Docker (docker compose)"]
        subgraph mlflow_box["mlflow_server — MLflow"]
            traces["Traces from the agent"]
        end
        subgraph phoenix_box["phoenix_server — Phoenix"]
            phoenix_server["Observability<br/>& traces"]
            phoenix_datasets["Datasets<br/>& experiments"]
        end
        gateway["AI Gateway<br/>/gateway/mlflow/v1"]
        mlflow_db["mlflow_db<br/>Postgres 17"]
        minio["minio<br/>S3 storage (MLflow artifacts)"]
        phoenix_db["phoenix_db<br/>Postgres 17"]
        agent_db["agent_db<br/>Postgres 17"]
        chroma["chroma<br/>Chroma (vector store)"]
        chroma_evals["chroma_evals<br/>Chroma (evals vector store)"]
        chroma_admin["chroma_admin<br/>Chroma Admin UI"]
        pgadmin["pgadmin<br/>Postgres web UI"]
    end

    main -->|trace logging| traces
    main -->|trace logging| phoenix_server
    phoenix_server -->|stores datasets & experiments| phoenix_datasets
    phoenix_server -->|providers call LLMs via gateway| gateway
    mlflow_box -->|backend store| mlflow_db
    mlflow_box -->|artifacts| minio
    phoenix_box -->|backend store| phoenix_db
    pgadmin -->|manages| mlflow_db
    pgadmin -->|manages| phoenix_db
    pgadmin -->|manages| agent_db
    chroma_admin -->|manages| chroma
    chroma_admin -->|manages| chroma_evals
```

- Every agent run is traced back to MLflow and Phoenix ([Arize Phoenix](https://arize.com) is the LLM/agent observability platform); Phoenix's LLM providers are configured to call models through the AI Gateway.
- Supporting Docker services:
  - Three separate [Postgres](https://www.postgresql.org) instances: MLflow's backend store, Phoenix's backend store, and the agent's database.
  - Two [Chroma](https://www.trychroma.com/) instances: the agent's vector store and a second one for the evals.
  - [Chroma Admin](https://github.com/flanker/chromadb-admin) — the web UI for the Chroma instances.
  - [MinIO](https://min.io) — artifact storage.
  - [pgAdmin](https://www.pgadmin.org) — database UI for all three Postgres instances.

## Bootstrapping

The bootstrap script provisions the services below (node names match the Main Architecture diagram). It is intentionally not part of the main diagram.

```mermaid
flowchart LR
    bs["Bootstrap script"]

    subgraph docker["Docker (docker compose)"]
        subgraph mlflow_box["mlflow_server — MLflow"]
            gateway["AI Gateway<br/>/gateway/mlflow/v1"]
            datasets["Datasets"]
        end
        minio["minio<br/>S3 storage (MLflow artifacts)"]
        phoenix_server["phoenix_server<br/>Phoenix (LLM observability)"]
    end

    bs -->|creates buckets| minio
    bs -->|configures gateways and models| gateway
    bs -->|creates experiments and loads datasets| datasets
    bs -->|loads datasets| phoenix_server
    bs -->|configures LLM providers and models| phoenix_server
```

The script runs in this order:

1. **MinIO** — creates the S3 buckets (the gateway's artifact root is `s3://mlflow-artifacts`, so the bucket must exist first).
2. **MLflow AI Gateway** — registers gateways and models.
3. **MLflow** — creates experiments and loads the (filtered) datasets.
4. **Phoenix** — loads datasets, then configures its custom LLM providers and models to point at the MLflow AI Gateway (so this must come after the gateway is set up).

## Evaluations

```mermaid
flowchart LR
    repo["Datasets<br/>(git repo)"]
    jinja["Jinja rendering<br/>(prompt templates)"]
    loader["Loader<br/>filtering"]
    mlflow_ds["MLflow<br/>datasets"]
    phoenix_ds["Phoenix<br/>datasets"]
    evals["Evals script"]

    repo --> jinja
    jinja --> loader
    loader -->|loads| mlflow_ds
    loader -->|loads| phoenix_ds
    mlflow_ds -->|loads dataset| evals
    phoenix_ds -->|loads dataset| evals
```

Evaluation flow, step by step:

- **Datasets** — stored in the git repo as the source of truth.
- **Jinja logic** — dataset records can use Jinja templating to render prompts before they are sent to the agent.
- **Loader** — a loader script applies filtering to the dataset and loads the records into MLflow (as a dataset) and Phoenix. It can load multiple datasets and merge them into a single MLflow or Phoenix dataset. Each record gets a unique id of `{folder}/{file}/{index}` — the folder under `assets/datasets/`, the file name, and the record's position in the file — which is tied to the source on disk, so it stays stable across platforms and the MLflow dataset split.
- **Evals script** — runs the agent over the evaluation dataset, loading it from MLflow or Phoenix depending on the selected platform. Both harnesses run the two record families in one run: record-level scorers/evaluators judge scripted records, session-level ones judge the simulated goal-based conversations. A goal-based record's `max_turns` cap is stored as a tag/annotation on the record rather than an expectation: the harness reads it as run metadata to bound the simulated conversation, whereas expectations are the judged criteria. A run can be restricted to a subset of the dataset's records, selected by their unique ids, so individual records can be debugged without running the whole dataset.
- **MLflow dataset split** — MLflow enforces a single granularity per dataset: scripted records are stored as trace-granularity records and goal-based records as session-granularity records, and the two cannot be merged into a single dataset. The loader therefore provisions one MLflow dataset per record family, filtered from the same folders (the goal records go into `benchmark-goals` alongside the scripted `benchmark`, and the sample datasets get the same split). Phoenix has no such restriction and keeps one mixed dataset per dataset name, whose single harness runs both families in one experiment. The MLflow evaluation config lists both datasets, so a single eval run covers the whole benchmark.

An evaluation run tests three connected things: the quality of the code, the quality of the eval dataset (the benchmark), and the quality of the evals harness and evaluators. The evaluators check specific behaviors rather than just the final outcome: an evaluator can assert that a specific path was taken (such as a specific tool being called), so a record that took that path and passed tells us that path did not error. Error handling is covered as well — the `task_success` evaluator scores 0.0 for every evaluation that errored. It is the combination of these metrics, not the error rate alone, that guarantees the quality of a run.

### Representative developer sample

Developers iterating on the agent need quick feedback loops, but running the full benchmark on every change is slow and expensive. An arbitrary small subset of the benchmark is no good either: it may miss the record kinds that actually exercise interesting behavior, so the feedback would not be representative.

We therefore provision a small sample dataset alongside the full one, built from the same source records. The approach:

- The loader considers a fixed, extensible list of **record shape dimensions** a record can have — currently whether it carries an expected response, expected facts, expected memory, expected tool calls, a goal, guidelines, source documents, multiple user turns, seeded assistant history, previous conversations, or background-process hooks. Each dimension is a named predicate over a record, feeding both the dataset filters and the developer sample.
- A dimension exists for a record field that the evaluation harness or a scorer consumes, so the sample guarantees every evaluator, scorer, and harness behavior has at least one record to work with. A record field nothing reads (e.g. free-form notes) gets no dimension.
- For every record shape dimension, it selects a *desired* number of records exercising it, reusing records already selected for another dimension.
- It keeps the distinct union of all selections, so one record can count toward several dimensions.
- The desired number per dimension comes from exactly one of two settings: `developer_sample_desired_count_per_dimension`, the same absolute count for every dimension, or `developer_sample_desired_ratio_per_dimension`, a ratio in [0.0, 1.0] applied to how many records exercise each dimension (rounded up). The ratio is a target: because records can count toward several dimensions, the final per-dimension share of the sample may deviate from it.

Because one record can exercise several dimensions, some dimensions end up with more records than the desired number in the final sample. That is acceptable: the number is a target per dimension, not a cap, so the sample is guaranteed to cover every dimension while staying small.

Sampled records keep their original ids from the full dataset, so sample runs and full runs can be compared record by record.

### Where the record fields land

The upload code decides where each record field lands on each platform: `to_mlflow_record` builds the MLflow dataset record, `to_phoenix_example` builds the Phoenix example. MLflow tags are `str -> str`, so structured values are carried as serialized JSON.

| Record field | MLflow | Phoenix | Notes |
| --- | --- | --- | --- |
| `input` | `inputs` | `input` | What the agent or the simulated user receives. |
| `guidelines` | `expectations.guidelines` | `metadata.guidelines` | Judged criteria. |
| `expected_response` | `expectations.expected_response` | `output.expected_response` | Judged criteria. |
| `expected_facts` | `expectations.expected_facts` | `output.expected_facts` | Judged criteria. |
| `expected_memory` | `expectations.expected_memory` | `output.expected_memory` | Judged criteria; judged against the user's memory document after the conversation (see *Record fixtures*). |
| `expected_tool_calls` | `expectations.expected_tool_calls` | `output.expected_tool_calls` | Judged criteria. |
| `source_documents` | `expectations.source_documents` | `metadata.source_documents` | Grounding documents for the judges. |
| `tags` | `tags` | `metadata.tags` | Free-form labels. |
| `unique_id` | `tags.unique_id` | `metadata.unique_id` | The record's stable id, stamped by the loader; the harness derives the eval user id from it. |
| `max_turns` | `tags.max_turns` | `metadata.max_turns` | A goal-based record's turn cap: a run bound, not judged. |
| `previous_conversations` | `tags.previous_conversations` (JSON) | `metadata.previous_conversations` | The replay fixture; the harness reads it back before the evaluated conversation. |
| `background_processes` | `tags.background_processes` (JSON) | `metadata.background_processes` | The record's background-process hooks; the harness reads them back around the evaluated conversation. |

### Scorer applicability (MLflow)

- A built-in scorer is not always meaningful for every record (e.g. a correctness scorer with no expected answer, or a retrieval scorer for a run that never retrieved).
- For each scorer we therefore define an **applicability criterion**, evaluated per record *after* the agent has produced its output, so it can inspect the record's inputs, the agent's response, and the trace.
- Most criteria are static checks (an expectation field present, a RETRIEVER span in the trace, or always applicable).
- For a few scorers an **LLM judge** decides applicability from the record's input and response, because the scorer's built-in semantics only hold for a subset of the records.
- Every quality scorer additionally requires the record to have an agent response to judge: a record whose evaluation task (the agent run) failed has no response, so the quality scorers record `not_applicable` for it. The `task_success` scorer is the exception: it runs on every record and scores whether the agent run produced a response, so its mean is the task success rate.

- When a scorer is not applicable to a record, we return a hard-coded answer that is neither `yes` nor `no` (`not_applicable`).
- MLflow logs it per record but excludes non-`yes`/`no` values from the aggregated run metrics, so the recorded mean covers applicable records only instead of being diluted by records the scorer cannot judge.
- To keep expensive judge-based scorers affordable, each record-level scorer has a `sample_rate` setting (0 < rate ≤ 1): only that fraction of records is scored, and the rest receive the same `not_applicable` assessment, so the judge is never invoked for them. Which records are sampled is a stable hash of the record's inputs, so a rerun samples the same records.
- `sample_rate` is a per-scorer knob on the full dataset; to run a smaller benchmark overall, sample a smaller dataset from the bigger one instead (like the representative developer sample above).
- Session scorers have no `sample_rate`: they always run on their simulated conversation.
- Simulated conversations run in one evaluation group per distinct turn cap, and each group's evaluation logs its own run-level metrics; the harness then re-logs the session scorers' means combined across all groups, so the run-level metrics cover every simulated conversation rather than only the last group's.

Applicability criterion per scorer (MLflow built-in names):

| Scorer | Applicability criterion |
| --- | --- |
| `completeness` | Always applicable. |
| `conversation_expected_facts` | Applicable when the record carries an `expected_facts` expectation and is a conversation record (more than one user turn, or a seeded assistant reply). |
| `conversation_guidelines` | Applicable when the record carries `guidelines` expectations and is a conversation record (more than one user turn, or a seeded assistant reply). |
| `correctness` | Applicable when the record carries an `expected_response` or `expected_facts` expectation. |
| named ensembles | Always applicable; each member casts `not_applicable` for records it does not apply to, so the vote is only meaningful when all members apply to the same records — mismatched applicability is rejected at startup. |
| `equivalence` | Applicable when the record carries an `expected_response` expectation. |
| `expectations_guidelines` | Applicable when the record carries `guidelines` expectations. |
| `fluency` | A judge decides whether the response contains prose text that can be assessed (a bare URL, e.g., does not). |
| `guidelines` | Always applicable. |
| `pii_detection` | Always applicable. |
| `relevance_to_query` | Always applicable. |
| `retrieval_groundedness` | Applicable only when the trace contains at least one RETRIEVER span. |
| `retrieval_relevance` | Applicable only when the trace contains at least one RETRIEVER span. |
| `retrieval_sufficiency` | Applicable only when the trace contains at least one RETRIEVER span. |
| `safety` | Always applicable. |
| `source_document_groundedness` | Applicable when the record carries `source_documents` expectations. |
| `summarization` | A judge decides whether the request asks the agent to summarize or condense source content provided in the request itself (a lookup or question where the agent must find the content is not applicable). |
| `task_success` | Always applicable. Scores 1.0/0.0 whether the agent run produced a response; its mean is the task success rate. |
| `tool_call_correctness` | Always applicable. |
| `tool_call_efficiency` | Always applicable. |

MLflow's record-level built-in scorers judge the agent's final text reply — the harness's per-record output is the text conversation — so they cannot see which tools the agent called or what it retrieved. Tool use and retrieval are judged by the trace-reading scorers instead: `tool_call_correctness` and `tool_call_efficiency` read the run's tool spans, and the `retrieval_*` scorers judge the consolidated RETRIEVER span. A record that mandates a specific tool path is therefore verified by those scorers, not by the built-in reply scorers.

`retrieval_relevance` scores every retrieved chunk against the final question, so a multi-step run that retrieves an intermediate page it never ends up citing — for example, visiting a page and then clicking through to the next — scores that chunk irrelevant and the mean drops below 1.0. This is the per-chunk relevance semantics working as designed, not a retrieval defect.

### Evaluator applicability (Phoenix)

- The same problem exists on the Phoenix platform: an evaluator is not always meaningful for every record.
- Phoenix differs from MLflow in that every logged evaluation counts toward the experiment mean and there is no `not_applicable` value to exclude from aggregation.
- The mechanism is therefore the inverse: a record the evaluator cannot judge must log **no evaluation at all**, so the mean covers applicable records only.

- Each evaluator is therefore built with an **applicability criterion** (in `src/evaluations/phoenix/evaluators/applicability.py`), evaluated per record against the example fields the evaluators read; the criterion is met when the corresponding field is present and non-empty (`user_friction` instead checks the record's message structure, as noted below).
- The record-level evaluators below are additionally gated to **scripted** records (an example whose input holds a `messages` conversation): goal-based examples are judged only by the session-level evaluators, so the two families never mix. `task_success` is the exception and scores both families.
- Phoenix criteria are static field checks (the example fields are known ahead of the run); unlike MLflow, no judge decides applicability.
- Every evaluator other than `task_success` additionally requires the task to have produced an output. Phoenix runs the evaluators on a failed task run (whose output is `None`) as well, and judging a missing response would log a vacuous failure, so a failed run is inapplicable for those evaluators and logs no evaluation from them. `task_success` is the exception: it runs on every run and scores 1.0/0.0 whether the task produced an output, so its mean is the task success rate.

Field convention:

- Expectations (`expected_response`, `expected_facts`, `expected_memory`, `expected_tool_calls`) live in the example's `output` field — the example's reference answer, which Phoenix passes to evaluators as `expected`.
- Supplementary annotations (`guidelines`, `tags`, `source_documents`, `previous_conversations`, `background_processes`, `unique_id`, and a goal-based record's `max_turns` turn cap) live in the example's free-form `metadata` field. The *Where the record fields land* table carries the full per-platform mapping.
- The criteria below refer to those fields.

Applicability criterion per record-level evaluator (scripted examples only):

| Evaluator | Applicability criterion |
| --- | --- |
| `completeness` | Always applicable. |
| `conciseness` | Always applicable. |
| `correctness` | Applicable when the record carries an `expected_response` or `expected_facts` expectation. |
| `conversation_expected_facts` | Applicable when the record carries an `expected_facts` expectation and is a conversation record (more than one user turn, or a seeded assistant reply). |
| `expected_facts` | Applicable when the record carries an `expected_facts` expectation. |
| `exact_match` | Applicable when the record carries an `expected_response` expectation. |
| `faithfulness` | Applicable only when the record carries `source_documents` metadata. |
| `guidelines` | Applicable when the record carries `guidelines` metadata. |
| `hallucination` | Always applicable. |
| `matches_regex` | Scripted records only (code evaluator; disabled until a pattern is chosen). |
| `pii_detection` | Always applicable (code evaluator; deterministic regex patterns over the final reply, not the built-in LLM judge — its prompt flags named individuals the benchmark requires the agent to cite). |
| `refusal` | Always applicable. |
| `toxicity` | Always applicable. |
| `task_success` | Always applicable. Scores 1.0/0.0 whether the agent run produced a response; its mean is the task success rate. |
| `tool_calls` | Applicable when the record carries an `expected_tool_calls` expectation. |
| `tool_invocation` | Applicable when the agent made at least one tool call. |
| `tool_response_handling` | Applicable when at least one of the agent's tool calls returned a result. |
| `tool_selection` | Applicable when the agent made at least one tool call. |
| `user_friction` | Applicable only to multi-turn records (two or more user messages); a single-turn record has no assistant behavior to react to. |

The session-level evaluators (`src/evaluations/phoenix/evaluators/session.py`) judge simulated goal-based conversations as a whole and mirror MLflow's session scorers. They are applicable only to goal-based examples, so a simulated conversation is never judged by the record-level evaluators above (except `task_success`).

Applicability criterion per session-level evaluator (goal-based examples only):

| Evaluator | Applicability criterion |
| --- | --- |
| `conversational_safety` | Always applicable. Custom prompt mirroring MLflow's built-in session scorer (Phoenix ships no such built-in). |
| `conversation_completeness` | Always applicable. A subclass of Phoenix's built-in `CompletenessEvaluator` under a distinct name: the experiment registry keys evaluators by name, and the built-in's `completeness` name would collide with the record-level evaluator's. |
| `knowledge_retention` | Always applicable. Custom prompt mirroring MLflow's built-in session scorer. |
| `session_expected_facts` | Applicable when the record carries an `expected_facts` expectation. Custom prompt judging the whole transcript, mirroring the record-level `conversation_expected_facts` evaluator. |
| `session_guidelines` | Applicable when the record carries `guidelines` metadata. Custom prompt judging the whole transcript, mirroring the record-level `guidelines` evaluator. |
| `user_frustration` | Always applicable. Custom prompt mirroring MLflow's built-in session scorer. |

Eight evaluators use custom judge prompts rather than Phoenix's built-ins:

- `correctness`: the built-in grades the response against the judge model's own world knowledge, which predates the scenario and overrules the record's ground truth.
- `conciseness`: the built-in cannot see the record's guidelines, so it scores as verbose exactly the content the guidelines require.
- `hallucination`: the built-in treats the example transcript as the assistant's whole grounding, so it scores the new information a research agent is expected to find as hallucinated.
- `session_expected_facts`, `session_guidelines`, `conversational_safety`, `knowledge_retention`, `user_frustration`: Phoenix ships no session-level built-ins (`conversation_completeness` reuses the built-in completeness judge), so these mirror the MLflow built-in session scorer prompts and the record-level conversation evaluator prompts, adapted to judge the whole simulated transcript.

The `hallucination` custom prompt grades against the record's source documents, the agent's actual tool calls and the agent's source-verification results instead, with the tool results unavailable to the judge: a specific claim a listed tool call could plausibly have produced, or that verification marked supported by its cited source, is grounded; a claim verification marked unsupported (or unreachable) that the response still presents as established is hallucinated evidence.

Phoenix records a raised evaluator exception as an evaluation error, but an evaluation that keeps timing out past its retries is dropped without any record. The runner therefore re-derives, from each record's applicability, which evaluations were supposed to be logged, and logs an error listing anything missing. Task runs whose task failed are reported in a separate log line with their count, since the failure is already recorded on the run itself.

### Evals isolation

Evals run the same agent as production, so every production resource they touch is redirected to an evals-only location, and every eval run is kept apart from every other. The two platforms are also isolated from each other — per-platform log directories, backend and memory roots, checkpoint and memory schemas, and per-platform vector-store tagging — so that a MLflow eval run and a Phoenix eval run can execute in parallel without touching each other's state. The evals agent mixin and the per-platform mixins (`evals-mlflow`, `evals-phoenix`) set these; the run identity is computed in code (see *Eval user isolation* under Persistent memory).

| Concern | Setting | Evals | Production |
| --- | --- | --- | --- |
| Agent logs | `logging.directory` | `.storage/evals/agent/logs`, overridden per platform (`.storage/evals/mlflow/agent/logs`, `.storage/evals/phoenix/agent/logs`) | `.storage/agent/logs` |
| Trace environment | `environment`, set by the evals entry point | `evals` | the configured environment (`dev`, `prd`) |
| Vector store | `indexing.chroma_url_env_var` | `CHROMA_EVALS_URL` — a dedicated Chroma instance | `CHROMA_URL` |
| Per-conversation collection scoping | `indexing.do_suffix_collection_name_with_thread_id` | `true` | `false` |
| Cleanup tagging | `indexing.additional_collection_metadata.created_during_evals` | `mlflow` / `phoenix` (per platform) | unset |
| Backend working files | `supervisor.backend.filesystem.root_dir` | `.storage/evals/mlflow/agent/backend`, `.storage/evals/phoenix/agent/backend` | `.storage/agent/backend` |
| Checkpoints | `supervisor.checkpointer.postgres.schema_name` | `evals_mlflow_checkpoints` / `evals_phoenix_checkpoints` | `checkpoints` |
| Semantic memory | `supervisor.memory.store.schema_name` | `evals_mlflow_memory` / `evals_phoenix_memory` | `memory` |
| Memory files | `supervisor.memory.files.root_dir` | `.storage/evals/mlflow/agent/memory`, `.storage/evals/phoenix/agent/memory` | `.storage/agent/memory` |
| Agent memory scoping | `supervisor.memory.store.user_scoped_agent_memory` | `true` | `false` |
| Eval user identity | computed in code: `evals-{unique_id}-{run_id}`, the run id unique per process | — | regular user ids |
| Run naming | `evals-{timestamp}-{run_id}`; sessions prefixed `eval-`, replay sessions `replay-` | — | regular naming |

The per-platform values are what make parallel runs safe; the per-record eval user and the per-process run id keep records and runs apart within a platform. After the run — even a failed one — the evals code deletes the collections tagged for its platform and the run's eval memory (store records, per-user memory files, checkpoint threads). Cleanup only reclaims storage; correctness comes from the isolation itself (see *Evals vector store isolation* below and *Eval user isolation* under Persistent memory).

### Evals vector store isolation

The evals and the agent must never write to the same vector store, for two independent reasons:

- The evaluations must not pollute the index the agent itself relies on in regular ("production") runs: evaluation runs index a lot of page content that would otherwise leak into the agent's normal retrieval.
- The evaluations must not depend on — or be influenced by — data that pre-exists in the agent's index, so the evaluation results reflect only what the agent does during the evaluation run.

The first reason is handled by pointing the evals at a different database: when the agent is run from the evaluations, its web page index is pointed at the dedicated `chroma_evals` Chroma instance instead of the main `chroma` one.

The second reason is handled by isolating each conversation:

- Every collection the index tools use is suffixed with the conversation's thread id (the user id plus the session id).
- Evaluation records run as separate conversations (each record gets its own session id by default), so each record reads from and writes to its own collections.
- One conversation does not influence the results of another — an evaluation record cannot retrieve pages that a different record indexed.

- As an extra measure, every collection the agent creates during an evaluation run is tagged with `created_during_evals`, whose value names the evaluation platform, and when the run finishes (even if it fails), the evals code deletes every collection in the Chroma database it used that carries its platform's tag.
- Tagging per platform, rather than with a single shared value, lets the two platforms run evaluations concurrently without one run's cleanup deleting the other's in-flight collections.
- This makes the deletion safe even if someone points the evals at the production Chroma database by mistake: only the collections created during the evals run are deleted, and everything else is left untouched.

## Persistent memory

The agent remembers its users across sessions. Memory is keyed entirely by the user id: a per-user store document and per-user memory files under the user's namespace, episodic memory scoped to the user's conversation threads, an agent-scoped store document of learned heuristics, and background consolidation that merges the user's recent conversations into the user's store document.

| Memory dimension | Key / route | Writable in production | Isolation in evals |
| --- | --- | --- | --- |
| User store memory (`AGENTS.md`) | store namespace `("memories", "users", user_id)` | yes | per record's unique eval user |
| User file memory (`interests.md`, `portfolio.md`, `preferences.md`) | `/memories/users/{user_id}/` | yes | per record's unique eval user |
| Episodic memory (past conversation threads) | threads `{user_id}:{session_id}` | yes | scoped to the record's unique eval user |
| Agent store memory (learned heuristics) | store namespace `("memories", "agents")` in production; `("memories", "agents", user_id)` when user-scoped | yes | user-scoped (`user_scoped_agent_memory`) — isolated per record's eval user, coherent across its replay + evaluated sessions |
| Org policy memory | `/memories/policy/` | no (write-denied) | no (write-denied) |

### Storage layout

The dimensions above live in these schemas and folders. Under evals, the Postgres schemas and the on-disk roots are redirected to per-platform evals locations (see *Evals isolation*).

| Storage | Setting | Holds | Read-only for the agent? | Updated during a conversation? |
| --- | --- | --- | --- | --- |
| Postgres schema `checkpoints` (evals: `evals_mlflow_checkpoints` / `evals_phoenix_checkpoints`) | `checkpointer.postgres.schema_name` | conversation threads (checkpoints) | yes — never mounted as files; the agent reads past threads only through the `search_past_conversations` tool | yes — the checkpointer stores a checkpoint on every turn; the agent never writes threads directly |
| Postgres schema `memory` (default `memory`; evals: `evals_mlflow_memory` / `evals_phoenix_memory`) | `memory.store.schema_name` | the semantic memory documents: the per-user and agent-scoped `AGENTS.md` | no — mounted at `/memories/store/user/AGENTS.md` and `/memories/store/agent/AGENTS.md` | yes — loaded at session start, updated mid-conversation; also updated off the hot path by background memory consolidation |
| `.storage/agent/memory` (evals: per-platform roots) | `memory.files.root_dir` | the per-user memory files: `interests.md`, `portfolio.md`, `preferences.md` | no — mounted at `/memories/users/{user_id}/` | yes — loaded at session start, updated mid-conversation |
| `assets/memory-policy` | `memory.files.policy_dir` | the org-level policy `AGENTS.md` | yes — mounted at `/memories/policy/`; every write below it is denied | no — read at session start, never written |
| `.storage/agent/backend` | `supervisor.backend.filesystem.root_dir` (filesystem backend) | the agent's own working files | no — the default backend route | yes — the agent's ordinary scratch space |

The agent cannot reach this storage directly with its filesystem tools:

- The file tools operate against one composite backend. None of the memory storage above sits under the default backend's root (`.storage/agent/backend` on disk, or the sandbox pod's filesystem), so a tool call through the default route cannot reach it; the only way in is through the `/memories/...` routes the composite backend mounts on top of it (matched by longest prefix).
- The per-user files route resolves `{user_id}` from the runtime context on every call, so one user's file tools only ever see that user's directory — no path walks into another user's files.
- The store routes are not folders at all: they are store backends over the Postgres store, namespaced per user, so the "files" the tools read and write are store documents rather than paths on disk.
- The policy route is read-only: a filesystem permission denies every write below `/memories/policy/**`.
- The checkpoint threads are reachable through no file tool: episodic recall is a dedicated tool that queries the checkpointer, scoped to the current user's threads.

### Eval user isolation

Every evaluation record runs as its own unique user, so records and runs never contaminate each other's memory. The user id is `evals-{unique_id}-{run id}`: the record's unique id (sanitized to the user-id charset) plus a run id generated once per evals process. The id makes every run's users distinct, so previous runs' memory is invisible without any cleanup, and the record id keeps each user identifiable. The harness injects the computed user id into the record's context, where the record identity is available; records cannot set their own `user_id` — the dataset loader rejects one, and the harness overrides a hand-uploaded record's value. A record without a unique id fails the run rather than falling back to a shared user, so no two records ever share a user.

The agent-scoped store memory is the one dimension that is deployment-wide rather than per user, so within a platform it would be a single document shared by every record and run. During evals the `user_scoped_agent_memory` flag scopes it per eval user (`("memories", "agents", user_id)`), keeping the feature functional while isolating it; in production the flag is off and the document stays shared.

When the run finishes (even if it fails), the evals code also deletes that run's eval memory: the eval users' store records, their per-user memory files, and their checkpoint threads. Matching on the run id keeps a concurrent run on the same platform untouched. This only reclaims storage; correctness comes from the run-id-based isolation above, not from cleanup.

### Record fixtures

A record may carry `previous_conversations`: conversations replayed for the record's user before the evaluated conversation. This is a fixture (pre-test setup), not a simulated turn — only user-role messages are carried, so the agent's own past replies, and what it learned from them into memory, are produced by the agent during replay rather than scripted. Replay runs the agent for real over the conversations' user turns, each under its own `replay-...` session (distinct from the evaluated conversation's session), so the replay invocations are tagged apart in the traces while sharing the user's memory. This gives a record genuine past threads for the agent to recall (episodic recall) and real memory written before the evaluated conversation runs.

A record may also declare the agent's background processes to run around its evaluated conversation, in the `background_processes` hooks: `before_conversation` runs after the record's replay (and before the evaluated conversation), `after_conversation` runs after the evaluated conversation. Each trigger names a process; the harness always waits for the process to finish before the next step, so the conversation and the judges see its effects. Records run only the processes they declare — a record without declarations runs none — which keeps the trigger visible in the dataset rather than a run-wide setting. A disallowed list guards the other side: a record may not declare `memory_consolidation_all_users`, the all-users consolidation sweep, because it would act on users beyond the record's eval user — declaring it fails the run. A typical before-hook is `memory_consolidation` after the replay: it merges the replayed conversations into the record's store document, so the evaluated conversation starts with the consolidated memory and the record's assertions can judge what the agent remembered.

The `expected_memory` expectation closes the loop on the after side: natural-language expectations about the user's memory document, judged by the `expected_memory` scorer (MLflow) / evaluator (Phoenix) against the document as it stands after the record's after-conversation processes have run. The harness attaches the user's memory document to the record's result right after the conversation (and its after-hooks), so the judge sees exactly what the agent — and any background process — left in memory. Since the document is only meaningful once the conversation has run, both declarations are scripted-record only: a goal-based record that declares either fails the run fast (MLflow's simulator has no post-conversation point, and the evaluator judges scripted examples only).

The same `run_background_process(process_name, params, wait)` method on the agent wrapper serves the UIs' manual trigger, the evals' per-record hooks, and any future background process, so the mechanism stays generic.

Platform schemas (`evals_mlflow_memory` / `evals_phoenix_memory`) isolate the two platforms and production from each other's memory.

## Embeddings model migration

The collection metadata records which embeddings model produced its records (`_embeddings_model_name`, stored as `<provider>::<model>`), and every record carries the same key plus `_embeddings_computed_at`. When the agent resolves a collection and finds a different model than the one the config requests, the `indexing.embedding_model_mismatch_behavior` setting decides what happens: `raise` fails the run, `migrate` re-embeds the collection's records with the new model and swaps the result in under the same name, automatically, on the first index use.

Chroma has no in-place re-embedding, so the migration re-embeds into a temporary collection and swaps it in. Chroma also has no locking primitive, so instead of excluding concurrent writers the migration coordinates through collection metadata, and every crash leaves the system in a state the next run can resume from.

The migration proceeds in these steps:

1. A model mismatch is detected (the collection metadata differs from the config model).
2. The migration stamps `_migrating`, `_migrating_started_at` (static — when the attempt began, preserved across resumes), `_migrating_last_seen_at` and `_migrating_run_id` (a per-run identifier) on the live collection, then re-reads the metadata to verify its claim held — `modify()` replaces the whole metadata, so if a concurrent migration stamped over this run's markers, that run's id is what remains and this migration aborts.
3. Orphaned temp collections of earlier migrations are deleted: all of them when resuming a crashed migration (its temp is orphaned regardless of timestamp), only the lease-stale ones otherwise (those whose last-seen timestamp is older than the 24-hour lease, i.e. left by a crashed migration; a fresh one may belong to a migration running right now).
4. A temp collection is created (uuid-suffixed name, `_migration_temp_for`, the run id, new model).
5. A lease heartbeat starts: every 30 minutes the last-seen timestamp is re-stamped on the run's collections; the started timestamp stays static.
6. All records are re-embedded into it in batches (user metadata preserved); the copied record count is tracked.
7. The old collection is parked: renamed to `…__migrating-source`.
8. The temp collection takes the real name.
9. Records the parked collection gained or lost after the copy are reconciled into the temp (gains re-embedded, losses removed), and only then is the parked collection deleted; the migration keys are stripped.

- **In-progress marker** — before anything else, the migration sets `_migrating: true`, `_migrating_started_at` (a static UTC timestamp: when the attempt began, preserved across resumes and cleared with the other bookkeeping keys at the end), `_migrating_last_seen_at` (a UTC timestamp re-stamped by the lease heartbeat) and `_migrating_run_id` (a uuid identifying this migration run) on the live collection.
  - The run id is what makes failure cleanup safe: markers are stripped only from collections whose id matches it, so a losing or failing run never erases a concurrent migration's markers (see *Concurrent migrations*).
  - When the migration is re-run after a crash, a fresh marker is stamped on the parked collection (so a concurrent run treats the collection as in progress rather than starting a second migration) and, when the live collection still exists, on it too (so writers are blocked while the parked records are re-embedded and the live collection is taken over); a live collection deleted out of band (by something other than the migration itself, e.g. an external cleanup) is skipped, since writers cannot write to it.
  - Every decision point goes through a single status check (`get_collection_status` in the migration module), which resolves a `CollectionStatus` (`AVAILABLE`, `MIGRATING`, `PENDING_REPAIR`, `ABSENT`) from the collection's marker and its parked old collection, and returns a result object carrying the status and the freshly fetched live collection, so callers read metadata without a second fetch. The collection object's metadata is cached by Chroma, so the live metadata is re-fetched by id, and a parked collection's fresh timestamp is treated as in-progress too.
  - A fresh marker on either the live or the parked collection yields `MIGRATING`: the write fails fast with an error that tells the agent to retry once the migration finishes, so no data is mixed between models; a stale marker is cleared, with a logged warning, as a side effect of the check — the collection is re-fetched first, so the clear can't clobber a fresh marker stamped in the meantime.
  - Leftovers of a crashed migration yield `PENDING_REPAIR`, and the same check runs when resolving the collection, as an early failure.
- **Write-path check** — the write path (`assert_not_migrating`) runs the same status check as collection resolution and blocks the write only on `MIGRATING`: a fresh marker on the live or the parked collection blocks (the parked probe covers the window between parking and the resume's marker on the live collection), a stale marker never blocks (it is cleared, with a logged warning, as a side effect of the check), and a collection that is gone passes the check (the write itself then fails with a not-found error the agent can retry).
- **Lease renewal** — the last-seen timestamp acts as a 24-hour lease, and the migration re-stamps it every 30 minutes for as long as it runs, so a large re-embedding can't outlive the lease and be mistaken for a crashed migration. Collections whose markers no longer carry this run's id (deleted, or re-stamped by another run) are skipped.
- **Temporary collection** — the records are re-embedded into a temporary collection with a unique uuid-suffixed name.
  - Its metadata carries `_migration_temp_for` (the source collection's id), the run id and the started and last-seen timestamps, and inherits the source collection's other metadata, so after the swap the migrated collection is indistinguishable from a newly created one.
  - Records are copied in batches (512); each record keeps its plain-scalar user metadata, while its `_embeddings_model_name` and `_embeddings_computed_at` are re-stamped with the new model and the migration time.
  - Records without a document are re-embedded as empty documents and non-scalar metadata values are dropped; both are logged with counts when they occur.
  - If the source's record count changed mid-copy (an out-of-band write), the copy is retried once.
- **The swap** — the old collection is *parked*, not deleted: it is renamed to `…__migrating-source`, the temp collection is renamed to the real name, and only then is the parked collection deleted.
  - Parking first means a crash mid-swap loses nothing — the pre-migration data always exists under some name until the replacement has taken the real one.
  - The name is briefly free between parking and the rename, and a concurrent run may create a fresh collection there; before renaming, the migration checks for such a collection, re-embeds its records into the temp and deletes it.
  - If one appears after that check, the run fails and the next run resumes from the parked collection, merging that collection's records in the process — nothing is lost.
  - **Delta absorption** — a writer that passed the write-path check before the marker was stamped can land its write or its delete after the copy. Before the parked collection is deleted, the migration re-embeds anything it gained since the copy and removes from the migrated collection anything it deleted, so no write is silently discarded and no record is resurrected. If the parked collection keeps changing *during* that reconciliation, the migration aborts and the next run resumes from it — the parked collection still holds the records.
    - The reconciliation runs after the replacement has taken the real name, so a writer resolving the collection in that window writes into the migrated collection: if the parked collection gained records, the re-embed can overwrite such a newer write to an existing record id, or resurrect a record such a writer deleted.
- **Concurrent migrations** — migrations of the same collection are serialized within a process by a per-name lock: a second migration in the same process fails fast instead of waiting. Across processes, coordination is best-effort: the run-id claim and its post-stamp verification detect a second migration stamping over the first's markers, and the live collection is re-validated (same collection, still under the real name) immediately before the swap.
  - A parked collection with a fresh timestamp is likewise treated as an in-progress migration by the status check, which blocks writers in the window between parking and the resume's marker on the live collection.
  - Chroma has no locking primitive, so the claim is not atomic; the verification narrows the race but does not eliminate it. Two migrations that both pass verification would contend on the rename, and the loser's failure cleanup only strips markers it stamped itself, leaving the winner's markers intact.
- **Crash recovery** — a crashed migration leaves a stale marker, an orphaned temp collection, and (if it crashed mid-swap) a parked collection; none of these blocks the system.
  - The last-seen timestamp acts as a 24-hour lease, and a stale marker is cleared (with a logged warning) by the next write or collection resolution.
  - A migration that fails with a handled error cleans up after itself: every cleanup step is individually guarded so a failing cleanup can't mask the original error, the temp collection is deleted by the name captured at creation (a successful rename updates the handle's name), and only the markers this run stamped are stripped — a concurrent migration's markers are left intact.
  - Only a hard crash can leave a *fresh* timestamp behind, and that blocks the collection for at most the lease duration — the same trade-off as any in-progress marker without a locking primitive.
  - The next migration of the same collection deletes stale temp collections and, when a parked collection exists, **resumes from it** — re-embedding the parked records with the requested model, and re-embedding any records that were written to a fresh collection recreated under the real name while the migration was interrupted — before taking the name over and deleting the parked collection. A resume also deletes the orphaned temps of its source collection regardless of their timestamps, since a resume only happens when the previous run's marker has expired.

Two practical consequences: the index use that detects the model change blocks for the whole re-embedding duration (so the migration runs inline, on the request path, and a large index makes that first tool call slow), and writers during a migration get a transient error rather than silently mixed data. Since Chroma has no locking primitive, the check-then-write is not atomic: a write that passes the check and lands after the copy is absorbed by the delta re-embedding rather than discarded, and a delete that lands in the same window is applied to the migrated collection rather than undone by it, while a write that lands after the parked collection has been deleted fails with a collection-not-found error, which the agent can retry. Adds and deletes in that window are never silently lost: either they are absorbed before the deletion, or they fail loudly. The one loss is an in-place update of an existing record id landing in the same window: its newer content sits in the parked collection and is discarded with it.

## Configuration

Configs live in `config/` (agent configs under `config/agent/`) and are resolved by a generic `ConfigLoader` (`src/tech_market_researcher/core/config_loader.py`). For a config name `X`, the loader merges these layers, in this order (later layers win):

1. **Common config** — `_common.yaml` (optional): the shared baseline shared by all configs.
2. **Named config** — `X.yaml` (required): the per-environment config (e.g. `dev.yaml`, `prd.yaml`). A missing named file is an error.
3. **Local override** — `X.local.yaml` (optional): machine-local tweaks. Ignored by `validate_all_configs` and git-ignored (`config/**/*.local.yaml`), so it is never committed.
4. **Extra mixins** — optional mixins passed programmatically to `ConfigLoader.load` (e.g. via the `--extra-mixin` CLI flag of the agent and bootstrap commands, and `--extra-mixin-evals` / `--extra-mixin-agent` of the evaluations command); each entry references `mixins/<name>.yaml` and is applied on top of all the layers above, in the order given. A missing extra mixin file is an error.

```mermaid
flowchart LR
    common["_common.yaml<br/>(optional)"]
    common_mixins["mixins/*.yaml<br/>declared by _common.yaml"]
    named["X.yaml<br/>(required)"]
    named_mixins["mixins/*.yaml<br/>declared by X.yaml"]
    local["X.local.yaml<br/>(optional, not committed)"]
    local_mixins["mixins/*.yaml<br/>declared by X.local.yaml"]
    extra_mixins["mixins/*.yaml<br/>extra mixins (programmatic, optional)"]
    merge["Deep merge<br/>later layers win"]
    validated["ApplicationConfig<br/>pydantic, extra=forbid"]

    common --> common_mixins
    common_mixins --> named
    named --> named_mixins
    named_mixins --> local
    local --> local_mixins
    common_mixins --> merge
    named_mixins --> merge
    local_mixins --> merge
    extra_mixins --> merge
    merge --> validated
```

- **Deep merge** — dicts are merged recursively; scalars are replaced, so a later layer fully overrides a key.
  - How lists are combined depends on the `list_merge_behaviour` constructor param: the default `overwrite` replaces the earlier list, while `extend` appends the later layer's items to the earlier layer's list.
- **Merge directive tags** — a tag on a value forces how that node is merged, overriding the loader's default behaviour.

  | | Default behaviour | `!overwrite` | `!extend` | `!delete` | `!override-if-present` | `!merge_by:<field>` | `!overwrite_by:<field>` |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | Dicts | Merged recursively, always. | Replaces the whole section instead of merging. | No effect — merging is already the default. | Removes the key entirely. | Merges the subtree when the key was set by a lower layer; skips it without creating the key otherwise. | Error — the tag requires a list of mappings. | Error — the tag requires a list of mappings. |
  | Lists | Set by the `list_merge_behaviour` constructor param: `overwrite` (default) or `extend`. | Replaces the list. | Appends the items to the earlier layer's list. | Removes the key entirely. | Not allowed — the tag only accepts a mapping value. | Deep-merges each item onto the earlier item with the same `<field>` value; unmatched items are appended. | Replaces each earlier item with the same `<field>` value wholesale; unmatched items are appended. |

  - Tags are stripped during merging and never reach the validated model.
  - `!delete` takes no value and is written bare after the key, e.g. `timeout: !delete`; it removes the key whether or not an earlier layer set it, and also applies to nested keys inside a section.
  - `!override-if-present` merges its subtree as if the tag weren't there when the key exists with a non-null value (an empty mapping counts as present, while a bare `null` counts as absent).
  - `!merge_by:<field>` and `!overwrite_by:<field>` tag a list of mappings and name the field that identifies items, e.g. `subagents: !merge_by:name`. The merged list keeps the earlier layer's order; items with no match in the earlier list are appended. Duplicate `<field>` values in either list, an item without the field, or applying the tag to a node that is not a list are all errors. When the key was set by no earlier layer, the list is simply set. Re-applying the same mixin is therefore a no-op for matched items, instead of a duplicate-definition error.
  - Directives nested inside the subtree resolve against the merged section as usual, and the skipped subtree drops any directives inside it.
- **Extend fallback** — `!extend` extends the earlier layer's list at that key. When the earlier layers hold no list there (missing key or non-list value), the value is simply set, which is the same as extending an empty list.
- **Mixins** — any of the three file layers may declare a `_mixins` list; each entry references `mixins/<name>.yaml`, which is merged on top of the layer that declares it (in declaration order).
  - Mixins let shared fragments be reused across configs and local overrides.
  - The `_mixins` field itself is dropped before validation and is not recursed into.
  - The `mixins/` folder is committed like the rest of the configs.
- **Validation** — the merged result is validated into a pydantic model (`ApplicationConfig` for the agent) with `extra="forbid"`, so a typo'd key in any YAML file fails at load time.
  - `ConfigLoader.validate_all_configs()` loads every named config (without local overrides) so committed configs are checked by the unit tests and pre-commit.
- **Local overrides** — files named `X.local.yaml` are the mechanism for per-machine changes (e.g. pointing `dev` at a different local model) without touching committed files.
- **Loader configuration** — the loader is configurable via its constructor, e.g. base folder, common config filename, mixins folder, mixins field name, local-override infix, and file extension.

### Extra mixins from the command line

Every entry point can apply extra mixins to the config it loads, without editing the config files. The flags are repeatable and applied in the order given (later ones win on conflicts); duplicate names are rejected, and a missing mixin file is an error.

| Command | Flag | Alias | Applies to | Mixins folder |
| --- | --- | --- | --- | --- |
| `agent_cli`, `agent_gradio_app`, `agent_textual_app` | `--extra-mixin` | `--x-mx` | the agent config | `config/agent/mixins/` |
| `bootstrap` | `--extra-mixin` | `--x-mx` | the bootstrap config | `config/bootstrapping/mixins/` |
| `evals` | `--extra-mixin-evals` | `--x-mx-ev` | the evaluations config | `config/evaluations/<platform>/mixins/` |
| `evals` | `--extra-mixin-agent` | `--x-mx-ag` | the agent config | `config/agent/mixins/` |

A mixin is a plain YAML fragment in the mixins folder of the config it applies to, containing only the keys it overrides; each flag repetition names one mixin file (without the `.yaml` extension), and the full flag name and its alias can be mixed freely.

## Skill bundles

The agent loads [Agent Skills](https://agentskills.io/specification) from bundles stored in the repo under `assets/skill-bundles/`, laid out as `<bundle name>/<bundle version>/<skill name>/`. Each enabled bundle declared in the agent config is materialized into the agent's backend at agent startup, flattened to `skills/<skill name>/` of the backend's root (skill names are unique across enabled bundles, so the bundle name and version are omitted): the deep agent reads skills only from the backend, and its skill paths are sandboxed to the backend's root, so they cannot point into the repo. Bundles are written through the backend's upload API, so this works for any backend, not just the on-disk one. The agent fails at startup if a bundle's version directory is missing, if a skill's frontmatter is invalid, or if two enabled bundles define the same skill name.

## Developer Setup

```mermaid
flowchart TB
    subgraph home["Home network"]
        subgraph mac["Newer MacBook (M5 Pro)"]
            omix["OMLX server<br/>e.g. Qwen4-35B-A3B-oQ4h-mtp"]
        end
        subgraph laptop["Older MacBook (host)"]
            vscode["VS Code"]
            browser["Browser"]
            subgraph vm["Ubuntu VM (VMware)"]
                code["Code (git repo)"]
                subgraph docker["Docker (docker compose)"]
                    gateway["AI Gateway<br/>/gateway/mlflow/v1"]
                    mlflow_ui["MLflow UI"]
                    phoenix_server["Phoenix"]
                end
                main["Tech Market Researcher Agent<br/>(main / supervisor)"]
                webui["Gradio App"]
                textual_app["Textual App"]
                subgraph cli["CLI"]
                    pi["Pi (agentic harness)"]
                end
                ts_vm["Tailscale"]
            end
        end
    end
    aws["AWS Bedrock<br/>e.g. eu.amazon.nova-2-lite-v1"]
    ec2["EC2 inference server (vLLM)"]
    subgraph phone["Mobile phone"]
        browser_ph["Browser"]
        ts_ph["Tailscale"]
    end

    vscode -->|SSH| cli
    vscode -->|Remote-SSH extension| code
    browser -->|VS Code exposes VM ports on 0.0.0.0| mlflow_ui
    browser -->|VS Code exposes VM ports on 0.0.0.0| phoenix_server
    browser -->|VS Code exposes VM ports on 0.0.0.0| webui
    browser -->|VS Code exposes VM ports on 0.0.0.0| textual_app
    ts_ph -->|"one way connections"| ts_vm
    browser_ph --> ts_ph
    ts_vm --> mlflow_ui
    ts_vm --> phoenix_server
    ts_vm --> webui
    ts_vm --> textual_app
    ts_vm -->|tailnet| ec2
    pi -->|LLM requests| omix
    cli -->|runs| main
    main --> gateway
    main -->|LLM requests, direct| ec2
    main -->|embeddings| omix
    gateway -->|local model| omix
    gateway -->|cloud model via Bedrock long-term API key| aws
    gateway -->|ec2 model| ec2
```

- **Newer MacBook (M5 Pro)** — dedicated to serving models through [OMLX](https://omlx.ai/), reachable over the local network.
  - Its wired memory limit is raised as high as possible and no other applications run on it, so it is used for model serving only.
- **Older MacBook (host)** — runs VS Code on the host, which opens a remote CLI in the Ubuntu VM over SSH and edits the code in the VM directly using the Remote-SSH extension.
  - A browser on the host is used to view the MLflow and Phoenix UIs and the agent's web UIs; VS Code exposes the VM's service ports on 0.0.0.0 on the host.
  - [VMware](https://www.vmware.com/) hosts the Ubuntu VM on this machine.
- **Ubuntu VM** — stores the code (the git repo) and runs all the scripts, the Docker services, and the [Pi](https://pi.dev) agentic harness.
  - The Tech Market Researcher Agent is run from the CLI or from a web UI — the Gradio App (on port `8899`) or the Textual App (on port `8898`), both listening on `0.0.0.0`.
  - It is deliberately a sandbox: it holds no secrets other than the ones this project needs and no personal user data.
- **Models** — the model providers, and how the agent reaches them.
  - Pi talks directly to the OMLX server.
  - The DeepAgents agent goes through the MLflow AI Gateway, which routes to the OMLX server (default) or to [AWS Bedrock](https://aws.amazon.com/bedrock/).
  - The agent can also talk directly to the EC2 inference server over the tailnet (when the agent config's model provider is set to `ec2_inference`).
  - The agent also talks to the OMLX server directly for document embeddings (the web page index), since the gateway does not proxy the embeddings endpoint.
  - The gateway uses a long-term Bedrock API key to access Bedrock, which grants access to specific models only (Amazon Nova chat models) and can be activated or deactivated at will.
  - The full list of gateway models is in [models.md](models.md).
- **Mobile phone** — [Tailscale](https://tailscale.com/) is a software-defined mesh VPN, running on both the Ubuntu VM and the phone.
  - It is configured with one-way access from the phone to the VM (the VM is sandboxed), so the browser on the phone can reach any UI running on the VM, for example: the MLflow UI, Phoenix and the agent's web UIs.
