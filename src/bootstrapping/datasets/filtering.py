"""Filtering dataset records loaded from assets/datasets/."""

from bootstrapping.common.configuration import DatasetFiltersConfig
from bootstrapping.datasets.model import DatasetRecord
from bootstrapping.datasets.shape_dimensions import DIMENSION_MEMBERSHIP_PREDICATES


def apply_filters(records: list[DatasetRecord], filters: DatasetFiltersConfig) -> list[DatasetRecord]:
    """Return the records matching all the configured filters.

    An unset filter (None) matches every record; the filters combine with a
    logical AND.
    """
    configured = filters.model_dump(exclude_none=True)

    def matches(record: DatasetRecord) -> bool:
        return all(DIMENSION_MEMBERSHIP_PREDICATES[name](record) is value for name, value in configured.items())

    return [record for record in records if matches(record)]
