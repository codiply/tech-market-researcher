"""Building a representative developer sample from loaded dataset records."""

import logging

from bootstrapping.datasets.model import DatasetRecord
from bootstrapping.datasets.shape_dimensions import DIMENSION_MEMBERSHIP_PREDICATES

logger = logging.getLogger(__name__)


def sample_records(records: list[DatasetRecord], desired_count_per_dimension: int) -> list[DatasetRecord]:
    """Select a representative sample covering every record shape dimension.

    For each dimension, the first ``desired_count_per_dimension`` records
    exercising it are selected; a record already selected for another
    dimension also counts toward the current dimension's quota, so the
    union stays compact. Selected records keep their original unique ids
    and are deduplicated on them, returned in the order they were
    selected. Because one record can exercise several dimensions, the
    final count for a dimension may exceed the desired count.
    """
    selected: list[DatasetRecord] = []
    seen: set[str] = set()
    for is_member in DIMENSION_MEMBERSHIP_PREDICATES.values():
        taken = 0
        for record in records:
            if taken >= desired_count_per_dimension:
                break
            if is_member(record):
                if record.unique_id not in seen:
                    seen.add(record.unique_id)
                    selected.append(record)
                taken += 1
    logger.info(
        "Developer sample: selected %d of %d records (%d desired per dimension).",
        len(selected),
        len(records),
        desired_count_per_dimension,
    )
    return selected
