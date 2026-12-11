"""Helpers for working with collections."""

from collections.abc import Callable, Sequence


def partition[T](items: Sequence[T], predicate: Callable[[T], bool]) -> tuple[list[T], list[T]]:
    """Split the items in a single pass, in order: those the predicate matches, then the rest."""
    matched: list[T] = []
    rest: list[T] = []
    for item in items:
        (matched if predicate(item) else rest).append(item)
    return matched, rest


def find_duplicates[T](items: Sequence[T]) -> list[T]:
    """Return the items that appear more than once, in order of first appearance."""
    seen: set[T] = set()
    duplicates: list[T] = []
    for item in items:
        if item in seen and item not in duplicates:
            duplicates.append(item)
        seen.add(item)
    return duplicates
