"""Source-verification tool: open a cited source and judge whether it supports a claim.

The tool fetches the cited page (falling back to the browser capability for JS-heavy pages),
then asks a judge model whether the page's content supports the claim, returning a structured
verdict with the supporting evidence. The verdict lands in the agent's transcript, so the
runtime rubric grader and the evaluation judges can see which claims were verified against
which sources; when the rubric gate is enabled, the same tool is offered to the grader itself.
"""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Literal

from langchain.tools import ToolRuntime, tool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool

from tech_market_researcher.core.common import AgentRuntimeContext
from tech_market_researcher.core.threads import message_text
from tech_market_researcher.core.webpage import fetch_as_markdown

logger = logging.getLogger(__name__)

VERIFY_SOURCE_TOOL_NAME = "verify_source"

# A plain fetch returning less than this many characters usually means a JS-rendered page whose
# content never reached the HTML, so the browser renders it instead.
THIN_CONTENT_CHARS = 500
# Cap on the source content sent to the judge, so one huge page cannot flood the judge's context.
MAX_JUDGE_CONTENT_CHARS = 40_000
# The prefix fetch_as_markdown returns when the fetch itself failed.
_FETCH_ERROR_PREFIX = "Error fetching"

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

VerificationVerdict = Literal["supported", "partially_supported", "unsupported", "unreachable", "error"]
"""What the judge decided about a claim against its cited source.

- `supported`: the source states the claim or its substance clearly.
- `partially_supported`: the source supports part of the claim, or supports it with caveats
  or a different scope.
- `unsupported`: the source does not mention the claim, or contradicts it.
- `unreachable`: the source could not be loaded at all.
- `error`: the source loaded but the judge's verdict could not be parsed.
"""

_JUDGE_PROMPT = """You are a source-verification judge. Decide whether the source content supports the claim.

<claim>
{claim}
</claim>

<source_content>
{content}
</source_content>

Respond with a single JSON object and nothing else, with exactly these fields:
- "verdict": one of "supported", "partially_supported", "unsupported"
- "evidence": a short excerpt of the source content that supports or contradicts the claim ("" when there is none)
- "reasoning": one or two sentences explaining the verdict

Verdict meanings:
- "supported": the source states the claim or its substance clearly
- "partially_supported": the source supports part of the claim, or supports it with caveats or a different scope
- "unsupported": the source does not mention the claim, or contradicts it

Judge only from the source content; do not use your own world knowledge."""


def _parse_verdict(reply: str) -> dict[str, str] | None:
    """Parse the judge's reply into a verdict object, or None when it holds no usable JSON."""
    match = _JSON_OBJECT_RE.search(reply)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        logger.debug("Source-verification judge reply was not valid JSON")
        return None
    if not isinstance(parsed, dict):
        return None
    verdict = parsed.get("verdict")
    if verdict not in ("supported", "partially_supported", "unsupported"):
        return None
    evidence = parsed.get("evidence")
    reasoning = parsed.get("reasoning")
    return {
        "verdict": str(verdict),
        "evidence": str(evidence) if evidence else "",
        "reasoning": str(reasoning) if reasoning else "",
    }


def _format_result(verdict: VerificationVerdict, url: str, evidence: str = "", reasoning: str = "") -> str:
    """Format a verification result for the model."""
    lines = [f"Verdict: {verdict}", f"Source: {url}"]
    if evidence:
        lines.append(f"Evidence: {evidence}")
    if reasoning:
        lines.append(f"Reasoning: {reasoning}")
    return "\n".join(lines)


def get_verify_source_tool(
    model: BaseChatModel,
    render_with_browser: Callable[[str, str | None], Awaitable[str]] | None = None,
) -> BaseTool:
    """Build the verify_source tool, as a fresh instance per agent build.

    `render_with_browser` renders a URL as markdown through the browser capability (bound to the
    browser session pool by the builders); it is used for JS-heavy sources when provided. The
    judge `model` decides whether the fetched content supports the claim.
    """

    async def _fetch_source(url: str, thread_id: str | None) -> tuple[str, str]:
        """Fetch the source, returning its content and how it was fetched ("http" or "browser")."""
        content = await asyncio.to_thread(fetch_as_markdown, url)
        plain_failed = content.startswith(_FETCH_ERROR_PREFIX)
        if render_with_browser is not None and (plain_failed or len(content) < THIN_CONTENT_CHARS):
            logger.info("verify_source: plain fetch thin or failed; rendering with the browser")
            rendered = await render_with_browser(url, thread_id)
            if rendered and not rendered.startswith(_FETCH_ERROR_PREFIX):
                return rendered, "browser"
        return content, "http"

    async def _judge(claim: str, content: str) -> dict[str, str] | None:
        """Ask the judge model whether the content supports the claim; None when unparseable."""
        truncated = content[:MAX_JUDGE_CONTENT_CHARS]
        prompt = _JUDGE_PROMPT.format(claim=claim, content=truncated)
        try:
            response = await model.ainvoke([HumanMessage(content=prompt)])
        except Exception:  # pylint: disable=broad-exception-caught
            logger.warning("verify_source: judge model call failed", exc_info=True)
            return None
        return _parse_verdict(message_text(response))

    @tool(parse_docstring=True)
    async def verify_source(
        claim: str,
        url: str,
        runtime: ToolRuntime[AgentRuntimeContext],  # pylint: disable=unused-argument
    ) -> str:
        """Open a cited source and verify whether it supports a claim.

        Use this to check that a source you plan to cite (or already cited) actually backs the
        claim you draw from it, before the claim reaches the report.

        Args:
            claim: the claim to verify, stated as precisely as possible
            url: URL of the cited source to open

        Returns:
            The verdict (supported, partially_supported, unsupported, unreachable or error), the
            supporting evidence excerpt and the reasoning, or an error message if verification failed
        """
        logger.info("verify_source: verifying a claim against a source")
        try:
            content, method = await _fetch_source(url, runtime.context.thread_id if runtime.context else None)
        except Exception as e:  # pylint: disable=broad-exception-caught
            # The exception text can carry the URL, which must not reach the logs.
            logger.warning("verify_source failed to fetch the source (%s)", type(e).__name__)
            return _format_result("unreachable", url, reasoning=f"The source could not be loaded: {e!s}")
        if content.startswith(_FETCH_ERROR_PREFIX) or not content.strip():
            logger.info("verify_source: source unreachable (method=%s)", method)
            return _format_result("unreachable", url, reasoning="The source could not be loaded or was empty.")
        verdict = await _judge(claim, content)
        if verdict is None:
            logger.info("verify_source: judge verdict unparseable (method=%s)", method)
            return _format_result("error", url, reasoning="The judge model's reply could not be parsed.")
        logger.info("verify_source: verified a claim (verdict=%s, method=%s)", verdict["verdict"], method)
        return _format_result(verdict["verdict"], url, verdict["evidence"], verdict["reasoning"])  # type: ignore[arg-type]

    return verify_source
