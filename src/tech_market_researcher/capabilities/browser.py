"""Browser tools backed by Playwright: read JS-heavy pages, drive login flows, capture screenshots.

The capability keeps one browser context (and one main page) per conversation thread, so a page
opened by ``browser_visit`` stays alive for ``browser_act`` interactions (logins, pagination) and
``browser_screenshot`` captures within the same session. Contexts are evicted when idle past the
configured timeout or beyond the session cap (least recently used first), and the whole pool is
released with the agent. Screenshots are uploaded to the agent's filesystem backend so reports can
cite them as multimodal evidence.
"""

import asyncio
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from deepagents.backends import BackendProtocol
from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool
from playwright.async_api import Browser, Page, async_playwright

from tech_market_researcher.core.common import AgentRuntimeContext
from tech_market_researcher.core.configuration import BrowserConfig
from tech_market_researcher.core.errors import AgentBackendError, BrowserUnavailableError
from tech_market_researcher.core.webpage import domain_from_url, html_to_markdown

BROWSER_VISIT_TOOL_NAME = "browser_visit"
BROWSER_ACT_TOOL_NAME = "browser_act"
BROWSER_SCREENSHOT_TOOL_NAME = "browser_screenshot"

# Cap on the page content handed back to the model, so one huge page cannot flood the context.
MAX_CONTENT_CHARS = 100_000
# Best-effort settle time after an action that may trigger a navigation, in milliseconds.
POST_ACTION_SETTLE_MILLISECONDS = 5_000
# Domain characters that are safe to embed in a screenshot file name.
_DOMAIN_SLUG_PATTERN = re.compile(r"[^A-Za-z0-9.-]+")

logger = logging.getLogger(__name__)


class BrowserActAction(str, Enum):
    """Actions the browser_act tool can perform on the session's current page."""

    CLICK = "click"
    TYPE = "type"
    PRESS_KEY = "press_key"


def _truncate_content(content: str) -> str:
    """Cut the page content to the model-facing cap, marking the cut."""
    if len(content) <= MAX_CONTENT_CHARS:
        return content
    return content[:MAX_CONTENT_CHARS].rstrip() + "\n\n...(truncated)"


def _screenshot_file_name(url: str) -> str:
    """Build a collision-free screenshot file name from the page's domain and a random suffix."""
    domain = domain_from_url(url) or "page"
    slug = _DOMAIN_SLUG_PATTERN.sub("-", domain).strip("-.") or "page"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}_{slug}_{uuid.uuid4().hex[:8]}.png"


class _BrowserSession:
    """One thread's browser context and its main page, with an idle clock for eviction."""

    def __init__(self, context: Any, page: Page) -> None:
        self.context = context
        self.page = page
        self.last_used_monotonic = time.monotonic()

    def touch(self) -> None:
        """Record that the session is in use now."""
        self.last_used_monotonic = time.monotonic()

    async def close(self) -> None:
        """Close the context (and its pages), tolerating an already-closed context."""
        try:
            await self.context.close()
        except Exception:  # pylint: disable=broad-exception-caught
            logger.warning("Failed to close a browser session cleanly", exc_info=True)


class BrowserSessionPool:
    """Per-thread Playwright browser sessions, shared by the supervisor and its subagents.

    One Chromium browser is launched up front (``preflight``) and shared; each thread gets its own
    browser context (so cookies and logins never mix across conversations). Sessions are evicted
    when idle past the configured timeout or beyond the session cap, least recently used first.
    The pool is an async-releasable resource: the agent closes it on shutdown.
    """

    def __init__(self, config: BrowserConfig) -> None:
        self._config = config
        self._lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._playwright: Any = None
        self._browser: Browser | None = None
        self._sessions: dict[str, _BrowserSession] = {}

    @property
    def navigation_timeout_milliseconds(self) -> int:
        """The per-navigation deadline in milliseconds."""
        return round(self._config.navigation_timeout_seconds * 1000)

    def _lock_for_loop(self, loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
        """Return the pool's asyncio lock, recreating it (and dropping stale sessions) on a new loop.

        Playwright's async objects are bound to the event loop that created them; when the agent
        runs on a different loop than before (e.g. a fresh eval run in the same process), the old
        sessions are unusable and are dropped without closing.
        """
        if self._loop is not loop:
            if self._sessions:
                logger.warning("Dropping %d browser session(s) created on a different event loop", len(self._sessions))
            self._sessions = {}
            # The browser and its driver are bound to the old loop too: keep no reference to
            # them, so the next use starts a fresh browser on the current loop.
            self._playwright = None
            self._browser = None
            self._lock = asyncio.Lock()
            self._loop = loop
        assert self._lock is not None
        return self._lock

    async def _ensure_browser(self) -> Browser:
        """Lazily start Playwright and launch the shared Chromium browser."""
        if self._browser is not None:
            return self._browser
        playwright = await async_playwright().start()
        try:
            browser = await playwright.chromium.launch(headless=self._config.headless)
        except BaseException:
            await playwright.stop()
            raise
        self._playwright = playwright
        self._browser = browser
        logger.info("Launched the shared browser (headless=%s)", self._config.headless)
        return browser

    async def preflight(self) -> None:
        """Launch the shared browser at build time, so a missing Chromium binary or system
        libraries fails the agent's startup instead of the first browser tool call."""
        # Bind the pool to the build loop: close() only releases the browser when the pool's
        # recorded loop matches, and preflight launches the browser before any session exists.
        self._lock_for_loop(asyncio.get_running_loop())
        try:
            await self._ensure_browser()
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Browser preflight failed: %s", e)
            raise BrowserUnavailableError(f"the browser capability cannot start: {e}") from e

    async def _evict(self) -> None:
        """Close idle sessions, then the least recently used ones beyond the session cap."""
        now = time.monotonic()
        idle = [
            thread_id
            for thread_id, session in self._sessions.items()
            if now - session.last_used_monotonic > self._config.idle_timeout_seconds
        ]
        for thread_id in idle:
            await self._sessions.pop(thread_id).close()
            logger.info("Closed an idle browser session (thread=%s)", thread_id)
        overflow = sorted(self._sessions.items(), key=lambda item: item[1].last_used_monotonic)
        while len(self._sessions) > self._config.max_sessions:
            thread_id, session = overflow.pop(0)
            self._sessions.pop(thread_id, None)
            await session.close()
            logger.info("Closed the least recently used browser session (thread=%s)", thread_id)

    async def get(self, thread_id: str) -> _BrowserSession:
        """Return the thread's session, creating it (with a fresh browser context) on first use."""
        loop = asyncio.get_running_loop()
        async with self._lock_for_loop(loop):
            await self._evict()
            session = self._sessions.get(thread_id)
            if session is None:
                browser = await self._ensure_browser()
                context = await browser.new_context()
                page = await context.new_page()
                session = _BrowserSession(context, page)
                self._sessions[thread_id] = session
                logger.info("Opened a browser session (thread=%s)", thread_id)
            session.touch()
            return session

    async def close(self) -> None:
        """Close every session and stop the shared browser (the agent's shutdown path)."""
        if self._loop is None:
            return
        # Acquire on the running loop: when the pool's loop is gone (e.g. a stopped eval run),
        # _lock_for_loop drops the stale sessions and the close below becomes a no-op.
        async with self._lock_for_loop(asyncio.get_running_loop()):
            sessions = list(self._sessions.values())
            self._sessions.clear()
            for session in sessions:
                await session.close()
            browser, playwright = self._browser, self._playwright
            self._browser = None
            self._playwright = None
        if browser is not None:
            try:
                await browser.close()
            except Exception:  # pylint: disable=broad-exception-caught
                logger.warning("Failed to close the shared browser cleanly", exc_info=True)
        if playwright is not None:
            try:
                await playwright.stop()
            except Exception:  # pylint: disable=broad-exception-caught
                logger.warning("Failed to stop Playwright cleanly", exc_info=True)
            logger.info("Stopped the shared browser")


async def _settle(page: Page, milliseconds: int) -> None:
    """Best-effort wait for the page to go idle, tolerating pages that never settle."""
    try:
        await page.wait_for_load_state("networkidle", timeout=milliseconds)
    except Exception:  # pylint: disable=broad-exception-caught
        # networkidle is best effort: analytics-heavy pages never settle, so carry on with
        # whatever the page has rendered.
        pass


async def _page_state(page: Page) -> str:
    """Render the page's title, URL and content as markdown for the model."""
    title = await page.title()
    content = _truncate_content(html_to_markdown(await page.content()))
    return f"Title: {title}\nURL: {page.url}\n\n{content}"


async def _upload_screenshot(backend: BackendProtocol, file_name: str, png: bytes, screenshot_dir: str) -> str:
    """Upload a screenshot to the agent's backend and return its path, or raise on failure."""
    path = f"{screenshot_dir.rstrip('/')}/{file_name}"
    responses = await backend.aupload_files([(path, png)])
    errors = [response.error for response in responses if response.error]
    if errors:
        msg = f"storing the screenshot failed: {errors[0]}"
        raise AgentBackendError(msg)
    return path


async def render_url_with_browser(pool: BrowserSessionPool, url: str, thread_id: str | None) -> str:
    """Render a URL's content as markdown in a throwaway page of the thread's browser context.

    Used by the source-verification tool for JS-heavy sources: rendering happens in a separate
    page so the session's main page (e.g. a login the agent drove) is not navigated away, while
    the context's cookies still apply. Returns "" when there is no thread to render in.
    """
    if thread_id is None:
        return ""
    session = await pool.get(thread_id)
    page = await session.context.new_page()
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=pool.navigation_timeout_milliseconds)
        await _settle(page, POST_ACTION_SETTLE_MILLISECONDS)
        return _truncate_content(html_to_markdown(await page.content()))
    finally:
        await page.close()


def get_browser_tools(
    config: BrowserConfig,
    backend: BackendProtocol,
) -> tuple[list[BaseTool], BrowserSessionPool]:
    """Build the browser tools and their session pool, as fresh instances per agent build.

    The pool is returned alongside the tools so the agent can release it on shutdown.
    """
    pool = BrowserSessionPool(config)

    @tool(parse_docstring=True)
    async def browser_visit(
        url: str,
        runtime: ToolRuntime[AgentRuntimeContext],  # pylint: disable=unused-argument
        take_screenshot: bool = False,
    ) -> str:
        """Open a URL in this conversation's browser and return the rendered page.

        Use this for JavaScript-heavy pages that fetch_page cannot render, or for pages that
        need interaction (e.g. a login) before their content can be read. The browser session
        persists across calls, so browser_act can then interact with the open page.

        Args:
            url: URL of the page to open
            take_screenshot: also capture a full-page screenshot and store it in the agent's filesystem

        Returns:
            The page title, final URL and rendered content as markdown, plus the screenshot's
            backend path when one was captured, or an error message if the page failed to load
        """
        logger.info("browser_visit: opening a page (timeout_seconds=%s)", config.navigation_timeout_seconds)
        try:
            session = await pool.get(runtime.context.thread_id)
            page = session.page
            await page.goto(url, wait_until="domcontentloaded", timeout=pool.navigation_timeout_milliseconds)
            await _settle(page, POST_ACTION_SETTLE_MILLISECONDS)
            result = await _page_state(page)
            if take_screenshot:
                png = await page.screenshot(full_page=True)
                path = await _upload_screenshot(backend, _screenshot_file_name(url), png, config.screenshot_dir)
                result += f"\n\nScreenshot stored at: {path}"
                logger.info("browser_visit: captured a screenshot (%d bytes)", len(png))
            logger.info("browser_visit: page rendered successfully")
            return result
        except Exception as e:  # pylint: disable=broad-exception-caught
            # The exception text can carry the URL, which must not reach the logs.
            logger.warning("browser_visit failed (%s)", type(e).__name__)
            return (
                f"Error browsing {url}: {e!s}. "
                "The page may need JavaScript, a login, or the browser may be unavailable."
            )

    @tool(parse_docstring=True)
    async def browser_act(
        action: BrowserActAction,
        runtime: ToolRuntime[AgentRuntimeContext],  # pylint: disable=unused-argument
        selector: str | None = None,
        text: str | None = None,
    ) -> str:
        """Perform an action on the current page of this conversation's browser.

        Use this to drive interactive pages: log in to a form, click a button or paginate. The
        page persists across calls; call browser_visit first if no page is open yet.

        Args:
            action: 'click' an element, 'type' text into a field (replacing its current value),
                or 'press_key' a key
            selector: CSS selector of the element to act on; required for 'click' and 'type',
                optional for 'press_key' (which then acts on the focused element)
            text: the text to type (required for 'type') or the key to press (required for
                'press_key', e.g. 'Enter')

        Returns:
            The page state after the action (title, URL and rendered content as markdown), or an
            error message when the action's arguments are missing or the element was not found
        """
        logger.info("browser_act: performing a %s action", action.value)
        try:
            session = await pool.get(runtime.context.thread_id)
            page = session.page
            timeout = pool.navigation_timeout_milliseconds
            if action is BrowserActAction.CLICK:
                if not selector:
                    return "Error: the 'click' action requires a selector."
                await page.click(selector, timeout=timeout)
            elif action is BrowserActAction.TYPE:
                if not selector or text is None:
                    return "Error: the 'type' action requires a selector and text."
                await page.fill(selector, text, timeout=timeout)
            else:
                if text is None:
                    return "Error: the 'press_key' action requires text (the key to press, e.g. 'Enter')."
                if selector:
                    await page.press(selector, text, timeout=timeout)
                else:
                    await page.keyboard.press(text)
            await _settle(page, POST_ACTION_SETTLE_MILLISECONDS)
            logger.info("browser_act: action completed")
            return await _page_state(page)
        except Exception as e:  # pylint: disable=broad-exception-caught
            # The exception text can carry selectors or URLs, which must not reach the logs.
            logger.warning("browser_act failed (%s)", type(e).__name__)
            return f"Error performing the {action.value} action: {e!s}"

    @tool(parse_docstring=True)
    async def browser_screenshot(
        runtime: ToolRuntime[AgentRuntimeContext],  # pylint: disable=unused-argument
        full_page: bool = True,
    ) -> str:
        """Capture the current page of this conversation's browser as a PNG screenshot.

        The screenshot is stored in the agent's filesystem; cite its path in the report as
        multimodal evidence behind a finding (e.g. a chart or table on a JavaScript-heavy page).

        Args:
            full_page: capture the whole scrollable page rather than just the visible viewport

        Returns:
            The backend path of the stored screenshot, or an error message if the capture failed
        """
        logger.info("browser_screenshot: capturing the current page")
        try:
            session = await pool.get(runtime.context.thread_id)
            png = await session.page.screenshot(full_page=full_page)
            file_name = _screenshot_file_name(session.page.url)
            path = await _upload_screenshot(backend, file_name, png, config.screenshot_dir)
            logger.info("browser_screenshot: stored a screenshot (%d bytes)", len(png))
            return f"Screenshot stored at: {path}"
        except Exception as e:  # pylint: disable=broad-exception-caught
            # The exception text can carry the page URL, which must not reach the logs.
            logger.warning("browser_screenshot failed (%s)", type(e).__name__)
            return f"Error capturing the screenshot: {e!s}"

    return [browser_visit, browser_act, browser_screenshot], pool
