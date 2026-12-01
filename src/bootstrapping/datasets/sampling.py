"""Building a representative developer sample from loaded dataset records."""

import logging
import math
from collections.abc import Mapping

from bootstrapping.datasets.model import DatasetRecord
from bootstrapping.datasets.shape_dimensions import DIMENSION_MEMBERSHIP_PREDICATES, DimensionName

logger = logging.getLogger(__name__)


def sample_records(records: list[DatasetRecord], desired_counts: Mapping[DimensionName, int]) -> list[DatasetRecord]:
    """Select a representative sample covering every record shape dimension.

    For each dimension, the first ``desired_counts[dimension]`` records
    exercising it are selected; a record already selected for another
    dimension also counts toward the current dimension's quota, so the
    union stays compact. Selected records keep their original unique ids
    and are deduplicated on them, returned in the order they were
    selected. Because one record can exercise several dimensions, the
    final count for a dimension may exceed its desired count.
    """
    selected: list[DatasetRecord] = []
    seen: set[str] = set()
    for name, is_member in DIMENSION_MEMBERSHIP_PREDICATES.items():
        desired = desired_counts[name]
        taken = 0
        for record in records:
            if taken >= desired:
                break
            if is_member(record):
                if record.unique_id not in seen:
                    seen.add(record.unique_id)
                    selected.append(record)
                taken += 1
    logger.info(
        "Developer sample: selected %d of %d records (desired per dimension: %s).",
        len(selected),
        len(records),
        ", ".join(f"{name}={desired_counts[name]}" for name in DIMENSION_MEMBERSHIP_PREDICATES),
    )
    return selected


def desired_counts_from_count(desired_count_per_dimension: int) -> dict[DimensionName, int]:
    """The same desired record count for every record shape dimension."""
    return {name: desired_count_per_dimension for name in DIMENSION_MEMBERSHIP_PREDICATES}


def desired_counts_from_ratio(
    records: list[DatasetRecord], desired_ratio_per_dimension: float
) -> dict[DimensionName, int]:
    """Desired per-dimension counts as a ratio of the records exercising each dimension.

    Each dimension's desired count is ceil(ratio * records exercising it).
    Because one record can exercise several dimensions, the final sample
    may deviate from the desired ratio per dimension; the ratio is a
    target, not a guarantee.
    """
    return {
        name: math.ceil(sum(1 for record in records if is_member(record)) * desired_ratio_per_dimension)
        for name, is_member in DIMENSION_MEMBERSHIP_PREDICATES.items()
    }
