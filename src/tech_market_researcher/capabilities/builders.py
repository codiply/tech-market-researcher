"""Builders that turn the capabilities config into agent tools and middlewares."""

import functools
import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any

from deepagents import SubAgent
from deepagents.backends import BackendProtocol
from deepagents.middleware import RubricEvaluation, RubricMiddleware
from langchain.agents.middleware import TodoListMiddleware
from langchain.agents.middleware.todo import write_todos
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_quickjs import CodeInterpreterMiddleware
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import ConfigDict, model_validator

from tech_market_researcher.capabilities.browser import (
    BrowserSessionPool,
    get_browser_tools,
    render_url_with_browser,
)
from tech_market_researcher.capabilities.clock import current_datetime
from tech_market_researcher.capabilities.indexing import (
    DocumentMetadataMapper,
    DocumentRecord,
    FetchedDocument,
    IndexToolsParams,
    MetadataParameter,
    build_index_tools,
)
from tech_market_researcher.capabilities.memory import build_search_past_conversations_tool
from tech_market_researcher.capabilities.research_budget import ResearchBudgetMiddleware
from tech_market_researcher.capabilities.retrieval_trace import (
    RetrievalAccumulator,
    RetrievalTraceMiddleware,
    wrap_retrieval_tools,
)
from tech_market_researcher.capabilities.runtime_context import runtime_context_debugger
from tech_market_researcher.capabilities.search import get_search_tool
from tech_market_researcher.capabilities.verification import VERIFY_SOURCE_TOOL_NAME, get_verify_source_tool
from tech_market_researcher.capabilities.webpage import get_fetch_page_tool
from tech_market_researcher.core.collection_utils import find_duplicates
from tech_market_researcher.core.common import BasePydanticModel
from tech_market_researcher.core.configuration import (
    ApplicationConfig,
    CodeInterpreterConfig,
    RubricConfig,
    SubagentConfig,
    TodoListConfig,
    ToolCapabilityConfig,
    WebpageIndexerConfig,
)
from tech_market_researcher.core.errors import ConfigurationError
from tech_market_researcher.core.memory import build_memory_middleware
from tech_market_researcher.core.models import build_chat_model
from tech_market_researcher.core.webpage import domain_from_url, fetch_as_markdown
from tech_market_researcher.integrations.chroma.collection import EmbeddingModelMismatchBehavior
from tech_market_researcher.integrations.chroma.common import get_client

logger = logging.getLogger(__name__)


def render_available_tools(tools: Sequence[Any]) -> str:
    """Render the agent's tools as a readable description of what it can call."""
    lines: list[str] = []
    for tool in tools:
        lines.append(f"- {tool.name}: {tool.description}")
        # The tool-call schema is what the model is offered; the raw input schema would include
        # injected arguments such as ToolRuntime.
        tool_call_schema = getattr(tool, "tool_call_schema", None)
        arguments = (
            tool_call_schema.model_json_schema() if tool_call_schema is not None else getattr(tool, "args", None)
        )
        if arguments:
            lines.append(f"  arguments: {json.dumps(arguments, default=str)}")
    return "\n".join(lines)


def _log_rubric_evaluation(evaluation: RubricEvaluation) -> None:
    """Log each grader verdict so rubric-gated runs can be diagnosed from the logs."""
    logger.info(
        "Rubric grading: iteration=%s, result=%s",
        evaluation["iteration"],
        evaluation["result"],
    )


class CapabilityTools(BasePydanticModel):
    """One capability: its config and the tools it produces (a config may produce several)."""

    config: ToolCapabilityConfig
    tools: list[BaseTool]

    @property
    def enabled(self) -> bool:
        """Whether this capability contributes tools to the agent."""
        return self.config.enabled

    @property
    def include_in_interpreter(self) -> bool:
        """Whether its tools are exposed to the code interpreter (implies the capability is enabled)."""
        return self.config.enabled and self.config.include_in_interpreter


class CapabilityToolset(BasePydanticModel):
    """All the capability tools built for the agent: one entry per enabled capability."""

    tools: list[CapabilityTools]

    @model_validator(mode="after")
    def _validate_unique_tool_names(self) -> "CapabilityToolset":
        """Reject the toolset if any tool name appears more than once across the capabilities.

        Duplicate names would collide on the agent's tools list, so fail at build time instead.
        """
        names = [tool.name for capability in self.tools for tool in capability.tools]
        if duplicates := find_duplicates(names):
            raise ConfigurationError(f"the capability toolset contains duplicate tool names: {sorted(duplicates)}")
        return self

    def flattened_tools(self) -> list[BaseTool]:
        """Flatten the per-capability tool lists into the agent's tools list."""
        return [tool for capability in self.tools for tool in capability.tools]

    def interpreter_tool_names(self, todo_list: TodoListConfig) -> list[str]:
        """Names of the tools the code interpreter can call via programmatic tool
        calling: the tools of the capabilities exposed to it, plus the todo-list tool
        when it is exposed as well."""
        names: list[str] = [
            tool.name for capability in self.tools if capability.include_in_interpreter for tool in capability.tools
        ]
        if todo_list.include_in_interpreter:
            names.append(write_todos.name)
        if duplicates := find_duplicates(names):
            raise ConfigurationError(f"the interpreter's tool list contains duplicate names: {duplicates}")
        return names


def build_code_interpreter_middleware(
    code_interpreter: CodeInterpreterConfig,
    interpreter_tool_names: list[str],
) -> AgentMiddleware[Any, Any, Any] | None:
    """Build the code interpreter middleware, or None when the interpreter is disabled. The
    interpreter gets programmatic access to the tools of the capabilities exposed to it;
    the tool list is ignored (with a warning) when the interpreter is off."""
    if not code_interpreter.enabled:
        if interpreter_tool_names:
            logger.warning(
                "the code interpreter is disabled, so its programmatic tool calling list is ignored: %s",
                interpreter_tool_names,
            )
        return None
    logger.info(
        "adding the code interpreter middleware, with programmatic tool calling for: %s, backend access: %s, "
        "subagents: %s, mode: %s, timeout_seconds: %s",
        interpreter_tool_names or "no tools",
        code_interpreter.backend_access,
        code_interpreter.subagents,
        code_interpreter.mode,
        code_interpreter.timeout_seconds,
    )
    ptc: list[str | BaseTool] | None = list(interpreter_tool_names) or None
    return CodeInterpreterMiddleware(
        ptc=ptc,
        fs=code_interpreter.backend_access or None,
        subagents=code_interpreter.subagents,
        timeout=code_interpreter.timeout_seconds,
        memory_limit=round(code_interpreter.memory_limit_mb * 1024 * 1024),
        max_ptc_calls=code_interpreter.max_ptc_calls,
        max_result_chars=code_interpreter.max_result_chars,
        mode=code_interpreter.mode,
        capture_console=code_interpreter.capture_console,
        max_snapshot_bytes=(
            round(code_interpreter.max_snapshot_mb * 1024 * 1024)
            if code_interpreter.max_snapshot_mb is not None
            else None
        ),
    )


# Produces the middlewares to attach to one subagent's stack; see
# MiddlewareContainer.subagent_middleware_factory.
SubagentMiddlewareFactory = Callable[[], list[AgentMiddleware[Any, Any, Any]]]


class MiddlewareContainer(BasePydanticModel):
    """The middleware stack built for the agent, the research budget middleware (None when
    no budget cap is set), and the rubric text it grades responses against (None when the
    rubric gate is off)."""

    # AgentMiddleware is not a pydantic-compatible type, so skip schema generation for it.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    middleware_list: list[AgentMiddleware[Any, Any, Any]]
    research_budget: ResearchBudgetMiddleware | None = None
    retrieval_trace: RetrievalTraceMiddleware | None = None
    rubric: str | None = None

    def subagent_middleware_factory(self) -> SubagentMiddlewareFactory:
        """Return a factory producing the middlewares to attach to a subagent's stack.

        The container owns this decision, so callers building subagents never name a concrete
        middleware. The factory is called once per subagent: a middleware carrying per-graph
        state must return a fresh instance on each call, while a stateless one may return a
        single shared instance (like the research budget variant, which only holds the
        supervisor's shared counters, and the retrieval-trace variant, which only holds the
        shared accumulator).
        """
        variants: list[AgentMiddleware[Any, Any, Any]] = []
        if self.research_budget is not None:
            variants.append(self.research_budget.as_subagent_middleware())
        if self.retrieval_trace is not None:
            variants.append(self.retrieval_trace.as_subagent_middleware())
        if not variants:
            return lambda: []
        return lambda: list(variants)


def build_middleware_list(config: ApplicationConfig, capability_toolset: CapabilityToolset) -> MiddlewareContainer:
    """Build the middleware stack: the capabilities enabled in the config, the code interpreter
    (which gets programmatic access to the tools of the capabilities exposed to it), the
    retrieval-trace middleware, and the research budget and the rubric gate when it is
    enabled.

    The retrieval-trace middleware aggregates the retrieval tools' output into one RETRIEVER span.
    Because the code interpreter calls tools outside the middleware's tool hooks, the capture lives
    in the tools themselves: this wires each retrieval tool to a fresh accumulator the middleware
    then reads, so both call paths are recorded.
    """
    supervisor = config.supervisor
    middleware_list: list[AgentMiddleware[Any, Any, Any]] = []
    if supervisor.capabilities.todo_list.enabled:
        middleware_list.append(TodoListMiddleware())
    if middleware := build_code_interpreter_middleware(
        supervisor.code_interpreter,
        capability_toolset.interpreter_tool_names(supervisor.capabilities.todo_list),
    ):
        middleware_list.append(middleware)
    retrieval_accumulator = RetrievalAccumulator()
    wrap_retrieval_tools(capability_toolset.flattened_tools(), retrieval_accumulator)
    retrieval_trace = RetrievalTraceMiddleware(accumulator=retrieval_accumulator)
    middleware_list.append(retrieval_trace)
    rubric: str | None = None
    research_budget: ResearchBudgetMiddleware | None = None
    if supervisor.rubric.enabled:
        if middleware := _build_research_budget_middleware(supervisor.rubric):
            middleware_list.append(middleware)
            research_budget = middleware
        # When source verification is on, the grader may open cited sources itself to check the
        # grounding criteria at grading time; the shared research-budget variant keeps its
        # verification within the same per-response site budget as the agent's own research.
        grader_tools = _grader_verification_tools(capability_toolset)
        grader_middleware = [research_budget.as_subagent_middleware()] if research_budget else None
        middleware_list.append(
            _build_rubric_middleware(
                supervisor.rubric, config, grader_tools=grader_tools, grader_middleware=grader_middleware
            )
        )
        rubric = _build_rubric_text(supervisor.rubric)
    return MiddlewareContainer(
        middleware_list=middleware_list,
        research_budget=research_budget,
        retrieval_trace=retrieval_trace,
        rubric=rubric,
    )


def build_agent_middlewares(
    config: ApplicationConfig,
    capability_toolset: CapabilityToolset,
    backend: BackendProtocol,
) -> MiddlewareContainer:
    """Build the agent's middleware stack: the capability middlewares plus the memory middleware.

    The memory middleware injects the enabled memory sources into the system prompt; it is
    absent when no memory source is enabled.
    """
    container = build_middleware_list(config, capability_toolset)
    memory_middleware = build_memory_middleware(config.supervisor.memory, backend)
    if memory_middleware is not None:
        container.middleware_list.append(memory_middleware)
    return container


def _build_research_budget_middleware(rubric: RubricConfig) -> ResearchBudgetMiddleware | None:
    """Build the research budget middleware, or None when no budget cap is set.

    The budget bounds the web_search calls and the distinct sites opened while working on one
    response (fetch_page, browser_visit and verify_source all open a site), so rubric-graded
    hard questions cannot run unbounded research. The same budget is enforced inside subagents
    through their middleware variants, so delegating research to a subagent does not bypass it.
    """
    if rubric.max_searches is None and rubric.max_sites is None:
        return None
    logger.info(
        "adding the research budget middleware, max_searches: %s, max_sites: %s",
        rubric.max_searches,
        rubric.max_sites,
    )
    return ResearchBudgetMiddleware(max_searches=rubric.max_searches, max_sites=rubric.max_sites)


def _grader_verification_tools(capability_toolset: CapabilityToolset) -> list[BaseTool] | None:
    """The verification tools the rubric grader may call to check cited sources, if any are enabled."""
    tools = [
        tool
        for capability in capability_toolset.tools
        if capability.enabled
        for tool in capability.tools
        if tool.name == VERIFY_SOURCE_TOOL_NAME
    ]
    return tools or None


def _build_rubric_middleware(
    rubric: RubricConfig,
    config: ApplicationConfig,
    grader_tools: Sequence[BaseTool] | None = None,
    grader_middleware: Sequence[AgentMiddleware[Any, Any, Any]] | None = None,
) -> AgentMiddleware[Any, Any, Any]:
    """Build the rubric middleware.

    The grader judges the agent's response against the configured criteria at runtime; failing
    criteria are fed back to the agent, which revises until the grader is satisfied or the
    iteration cap is reached. `grader_tools` are offered to the grader itself (so it can verify
    cited sources against the live web), bounded by `grader_middleware` when given.
    """
    grader_model_config = rubric.model or config.supervisor.model
    grader_model_connection = config.get_model_connection_details(grader_model_config)
    grader_model = build_chat_model(grader_model_connection)
    logger.info(
        "adding the rubric middleware, grader model: %s, max_iterations: %s, criteria count: %s, grader tools: %s",
        grader_model_connection.qualified_model_name,
        rubric.max_iterations,
        len(rubric.criteria),
        [tool.name for tool in grader_tools or ()] or "none",
    )
    return RubricMiddleware(
        model=grader_model,
        max_iterations=rubric.max_iterations,
        tools=grader_tools,
        grader_middleware=grader_middleware,
        on_evaluation=_log_rubric_evaluation,
    )


def _build_rubric_text(rubric: RubricConfig) -> str:
    """Assemble the rubric the grader judges against: the scope note plus the configured criteria.

    Only call this when the rubric gate is enabled; the text is passed to the agent on every
    invocation so the middleware activates.
    """
    criteria = "\n".join(f"- {criterion}" for criterion in rubric.criteria)
    return f"{rubric.scope_note}\n\n{criteria}"


def _subagent_response_format(subagent: SubagentConfig) -> dict[str, Any] | None:
    """Return the langchain response_format spec for the subagent, or None for a free-text result."""
    if subagent.response_format is None:
        return None
    response_format = dict(subagent.response_format)
    # langchain derives the structured-output tool's description from the schema's
    # top-level "description"; an empty one makes Bedrock reject the request, so default it.
    if not response_format.get("description"):
        response_format["description"] = f"Structured result of the {subagent.name} subagent."
    return response_format


def build_subagents(
    config: ApplicationConfig,
    subagent_configs: Sequence[SubagentConfig],
    capability_toolset: CapabilityToolset,
    default_model: BaseChatModel,
    middleware_container: MiddlewareContainer,
) -> list[SubAgent]:
    """Build the deepagents subagent specs from the supervisor's subagents config.

    Each subagent's configured tool names are resolved against the capability toolset, so an
    unknown or disabled tool name fails the agent build. A subagent that configures its own
    model runs on it; otherwise it inherits the supervisor's model. A subagent with a
    `response_format` returns its result to the supervisor as JSON conforming to the schema,
    instead of free text. The middlewares the container's factory produces are attached to
    each spec, so subagent behavior stays consistent with the supervisor's stack.
    """
    make_subagent_middlewares = middleware_container.subagent_middleware_factory()
    tools_by_name = {tool.name: tool for capability in capability_toolset.tools for tool in capability.tools}
    return [
        _build_single_subagent(subagent, config, tools_by_name, default_model, make_subagent_middlewares)
        for subagent in subagent_configs
    ]


def _build_single_subagent(
    subagent: SubagentConfig,
    config: ApplicationConfig,
    tools_by_name: dict[str, BaseTool],
    default_model: BaseChatModel,
    make_subagent_middlewares: SubagentMiddlewareFactory,
) -> SubAgent:
    """Build one subagent's spec, resolving its tools, model, middlewares and response format."""
    tools: list[BaseTool] = []
    for tool_name in subagent.tools:
        if tool_name not in tools_by_name:
            msg = (
                f"subagent '{subagent.name}' references tool '{tool_name}', which is not in "
                "the capability toolset; check the tool name and that its capability is enabled"
            )
            raise ConfigurationError(msg)
        tools.append(tools_by_name[tool_name])
    model: BaseChatModel = default_model
    logging_model_label = "inherited"
    if subagent.model is not None:
        model_connection = config.get_model_connection_details(subagent.model)
        model = build_chat_model(model_connection)
        logging_model_label = model_connection.qualified_model_name
    spec: SubAgent = {
        "name": subagent.name,
        "description": subagent.description,
        "system_prompt": subagent.system_prompt,
        "tools": tools,
        "model": model,
    }
    middlewares = make_subagent_middlewares()
    if middlewares:
        spec["middleware"] = middlewares
        logger.info(
            "Applying middlewares to subagent '%s': %s",
            subagent.name,
            [type(m).__name__ for m in middlewares],
        )
    response_format = _subagent_response_format(subagent)
    if response_format is not None:
        spec["response_format"] = response_format
    logger.info(
        "Configured subagent '%s' with model=%s, tools: %s, response format: %s",
        subagent.name,
        logging_model_label,
        [tool.name for tool in tools] or "none",
        (
            "structured: " + ", ".join(sorted(subagent.response_format["properties"]))
            if subagent.response_format
            else "free text"
        ),
    )
    return spec


WEBPAGE_INDEX_TOOL_NAME_PREFIX = "webpage"
WEBPAGE_INDEX_COLLECTION_DESCRIPTION = (
    "A vector index of web pages the agent has fetched during its research. "
    "Each document is the text content of a fetched page. "
    "Use it to recall the content of pages you have already fetched instead of fetching them again."
)
WEBPAGE_INDEX_METADATA_PARAMETERS = [
    MetadataParameter(
        name="source_url",
        description=(
            "The URL of the web page this document was fetched from. Always include it when "
            "storing a page so the source of the content can be identified and the page can be "
            "re-fetched later if needed. Must be the full URL, including the scheme "
            "(e.g. https://example.com/article). Do not use it for anything other than the "
            "page's URL."
        ),
    ),
]
WEBPAGE_INDEX_DOCUMENT_ID_DESCRIPTION = (
    "The URL of the web page this record stores. Always use the page's full URL, including the "
    "scheme (e.g. https://example.com/article), as the ID, so re-fetching the same page replaces "
    "its previous record instead of duplicating it."
)


def _page_domain(record: DocumentRecord) -> str | None:
    """Extract the page's domain from the URL stored as the record's key."""
    return domain_from_url(record.key)


async def _fetch_webpage_with_metadata(url: str) -> FetchedDocument:
    """Fetch a page and record the time it was fetched as record metadata."""
    content = fetch_as_markdown(url)
    return FetchedDocument(
        content=content,
        metadata={"fetched_at": datetime.now(timezone.utc).isoformat()},
    )


WEBPAGE_INDEX_METADATA_MAPPERS = [
    DocumentMetadataMapper(
        name="domain",
        description="The domain of the web page this document was fetched from (e.g. example.com).",
        mapper=_page_domain,
    ),
]


async def _build_webpage_index_tools(config: ApplicationConfig, indexer: WebpageIndexerConfig) -> list[BaseTool]:
    """Build the web page index tools for the enabled indexer capability."""
    assert indexer.collection_name is not None  # Validated by WebpageIndexerConfig
    embeddings_model = indexer.embeddings_model or config.indexing.default_embeddings_model
    if embeddings_model is None:
        raise ConfigurationError(
            "webpage_indexer is enabled but no embeddings model is configured; set "
            "webpage_indexer.embeddings_model or the default indexing.default_embeddings_model"
        )
    client = await get_client(config.indexing.chroma_url_env_var)
    return await build_index_tools(
        client,
        IndexToolsParams(
            tool_name_prefix=WEBPAGE_INDEX_TOOL_NAME_PREFIX,
            collection_name=indexer.collection_name,
            collection_description=WEBPAGE_INDEX_COLLECTION_DESCRIPTION,
            is_document_id_required=True,
            document_id_description=WEBPAGE_INDEX_DOCUMENT_ID_DESCRIPTION,
            metadata_parameters=WEBPAGE_INDEX_METADATA_PARAMETERS,
            metadata_mappers=WEBPAGE_INDEX_METADATA_MAPPERS,
            embeddings_model=config.get_model_connection_details(embeddings_model),
            document_fetcher=_fetch_webpage_with_metadata,
            chunk_size_tokens=indexer.chunk_size_tokens,
            chunk_overlap_tokens=indexer.chunk_overlap_tokens,
            do_suffix_collection_name_with_thread_id=(config.indexing.do_suffix_collection_name_with_thread_id),
            additional_collection_metadata=config.indexing.additional_collection_metadata,
            mismatch_behavior=EmbeddingModelMismatchBehavior(config.indexing.embedding_model_mismatch_behavior),
        ),
    )


async def build_tool_list(
    config: ApplicationConfig,
    backend: BackendProtocol,
) -> tuple[CapabilityToolset, BrowserSessionPool | None]:
    """Build the capability tools from the capabilities config, one entry per enabled capability.

    Returns the toolset alongside the browser session pool (None when the browser capability is
    off), so the agent can release the pool's browser on shutdown.
    """
    capabilities = config.supervisor.capabilities
    browser_tools: list[BaseTool] = []
    browser_pool: BrowserSessionPool | None = None
    if capabilities.browser.enabled:
        browser_tools, browser_pool = get_browser_tools(capabilities.browser, backend)
        # Fail the build when the browser binary or its libraries are missing, rather than at
        # the first browser tool call.
        await browser_pool.preflight()
    verification_tools: list[BaseTool] = []
    if capabilities.source_verification.enabled:
        judge_model_config = capabilities.source_verification.model or config.supervisor.model
        judge_model = build_chat_model(config.get_model_connection_details(judge_model_config))
        render_with_browser = functools.partial(render_url_with_browser, browser_pool) if browser_pool else None
        verification_tools = [get_verify_source_tool(judge_model, render_with_browser)]
    capability_tools = [
        CapabilityTools(config=capabilities.search, tools=[get_search_tool(capabilities.search)]),
        CapabilityTools(config=capabilities.fetch_page, tools=[get_fetch_page_tool()]),
        CapabilityTools(config=capabilities.browser, tools=browser_tools),
        CapabilityTools(config=capabilities.source_verification, tools=verification_tools),
        CapabilityTools(config=capabilities.runtime_context_debugger, tools=[runtime_context_debugger]),
        CapabilityTools(config=capabilities.current_datetime, tools=[current_datetime]),
    ]
    if capabilities.webpage_indexer.enabled:
        capability_tools.append(
            CapabilityTools(
                config=capabilities.webpage_indexer,
                tools=await _build_webpage_index_tools(config, capabilities.webpage_indexer),
            )
        )
    return CapabilityToolset(tools=[capability for capability in capability_tools if capability.enabled]), browser_pool


class BuildAgentToolsResponse(BasePydanticModel):
    """The agent's tools as one structured result: the capability toolset, the full tools list,
    and the browser session pool the agent owns (None when the browser capability is off)."""

    # BrowserSessionPool is not a pydantic-compatible type, so skip schema generation for it.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    toolset: CapabilityToolset
    tools: list[BaseTool]
    browser_pool: BrowserSessionPool | None = None


async def build_agent_tools(
    config: ApplicationConfig,
    checkpointer: BaseCheckpointSaver[Any],
    model: BaseChatModel,
    backend: BackendProtocol,
) -> BuildAgentToolsResponse:
    """Build the capability toolset, the agent's full tools list and the browser session pool.

    The tools list is the capability tools plus the episodic recall tool when enabled. The
    toolset comes back alongside it because the middleware and subagent builders resolve
    capability tool names against it; the episodic recall tool stays outside the toolset
    (it is memory, not a capability, and it needs the checkpointer and the ranking model).
    """
    capability_toolset, browser_pool = await build_tool_list(config, backend)
    tools = capability_toolset.flattened_tools()
    episodic_recall = config.supervisor.memory.episodic_recall
    if episodic_recall.enabled:
        tools.append(build_search_past_conversations_tool(checkpointer, model, episodic_recall))
    return BuildAgentToolsResponse(toolset=capability_toolset, tools=tools, browser_pool=browser_pool)
