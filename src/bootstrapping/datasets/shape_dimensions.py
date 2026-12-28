"""The record shape dimensions a dataset record can exercise.

A record shape dimension is a named predicate over a record: True means the
record exercises that dimension (e.g. it carries guidelines). The registry is
the single extension point for new record shape dimensions: it feeds both the
dataset filters and the developer sample, and a filter config field may be
declared for each dimension name.

A dimension exists for a record field that the evaluation harness or a scorer
consumes — either a scorer-read field (expected facts, guidelines, tags, input
context) or a field the harness treats specially (e.g. previous conversations,
which are replayed before the evaluated conversation), so the developer sample
guarantees every evaluator, scorer, and harness behavior has at least one
record to exercise. A record field nothing reads (e.g. free-form notes) gets no
dimension.
"""

from collections.abc import Callable

from bootstrapping.datasets.model import DatasetRecord, GoalInput, MessageInput
from tech_market_researcher.core.constants import ASSISTANT_ROLE, ROLE_KEY, USER_ROLE

#: The name of a record shape dimension.
DimensionName = str

#: A predicate testing whether a record exercises a record shape dimension,
#: i.e. is a member of it.
MembershipPredicate = Callable[[DatasetRecord], bool]

#: Membership tests for the named shape dimensions, mapping a dimension name
#: to its predicate.
DIMENSION_MEMBERSHIP_PREDICATES: dict[DimensionName, MembershipPredicate] = {
    "has_expected_response": lambda r: r.expected_response is not None,
    "has_expected_facts": lambda r: r.expected_facts is not None,
    "has_expected_memory": lambda r: r.expected_memory is not None,
    "has_expected_tool_calls": lambda r: r.expected_tool_calls is not None,
    "has_goal": lambda r: isinstance(r.input, GoalInput),
    "has_guidelines": lambda r: len(r.guidelines) > 0,
    "has_multiple_user_turns": lambda r: isinstance(r.input, MessageInput)
    and sum(1 for m in r.input.messages if m.get(ROLE_KEY) == USER_ROLE) > 1,
    "has_seeded_history": lambda r: isinstance(r.input, MessageInput)
    and any(m.get(ROLE_KEY) == ASSISTANT_ROLE for m in r.input.messages),
    "has_source_documents": lambda r: len(r.source_documents) > 0,
    "has_previous_conversations": lambda r: len(r.previous_conversations) > 0,
    "has_background_processes": lambda r: len(r.background_processes.before_conversation) > 0
    or len(r.background_processes.after_conversation) > 0,
}
