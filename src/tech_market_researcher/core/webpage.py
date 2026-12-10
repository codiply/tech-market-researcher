"""Webpage fetching helpers."""

import logging
from urllib.parse import urlsplit

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify

logger = logging.getLogger(__name__)


def domain_from_url(url: str) -> str | None:
    """Extract the domain (hostname) from a URL, or None if the URL has no host."""
    return urlsplit(url).hostname


def _extract_plain_text(html: str) -> str:
    """Extract the page's visible text without recursing into the HTML tree."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["script", "style", "noscript"]):
        tag.decompose()
    lines = (line.strip() for line in soup.get_text("\n").splitlines())
    return "\n".join(line for line in lines if line)


def fetch_as_markdown(url: str, timeout: float = 10.0) -> str:
    """Fetch a webpage and convert its HTML to markdown.

    Falls back to plain text extraction if the markup is too deeply nested for
    the recursive markdown conversion, so the page's full content is still returned.
    """
    logger.info("Fetching webpage (timeout=%.1fs)", timeout)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        response = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
        response.raise_for_status()
        logger.info("Webpage fetched successfully")
        html = response.text
        try:
            return markdownify(html)
        except RecursionError:
            logger.warning("Webpage HTML too deeply nested for markdown conversion; falling back to plain text")
            return _extract_plain_text(html)
    except (httpx.InvalidURL, httpx.HTTPError) as e:
        logger.warning("Webpage fetch failed: %s", e)
        return f"Error fetching {url}: {e!s}"
