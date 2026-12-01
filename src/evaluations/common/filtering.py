"""Glob pattern matching and error helpers shared by the evals command-line filters."""

import fnmatch
from collections.abc import Sequence


def matches_any_pattern(value: str, patterns: Sequence[str]) -> bool:
    """Return True if the value matches any of the fnmatch glob patterns."""
    return any(fnmatch.fnmatch(value, pattern) for pattern in patterns)


def format_example_list(values: Sequence[str], limit: int = 20) -> str:
    """Return the values comma-separated, showing at most `limit` and counting the rest."""
    shown = ", ".join(values[:limit])
    if len(values) > limit:
        shown += f", ... and {len(values) - limit} more"
    return shown
