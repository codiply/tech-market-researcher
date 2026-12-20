"""Prompt-fragment helpers shared by the evaluators and scorers."""

from typing import Any


def bullets(items: list[Any]) -> str:
    """Render items as a newline-separated bullet list."""
    return "\n".join(f"- {item}" for item in items)
