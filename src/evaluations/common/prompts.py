"""Helpers for building the prompt fragments the evaluators and scorers hand to the judges."""

from typing import Any


def bullets(items: list[Any]) -> str:
    """Render items as a newline-separated bullet list."""
    return "\n".join(f"- {item}" for item in items)
