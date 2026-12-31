"""What a streamed study keeps of an output, as plain numbers (ADR-0722).

The compiled module returns the same tuple for the points that it ran.
"""

from __future__ import annotations

from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis.stats.descriptive.binned_counts import _binned
from uncertis.stats.descriptive.exact_moments import _exact_sums

#: The exact sum and the sum of squares in their units, the smallest and the largest
#: value, ascending keys of bins and their counts, and the counts above the limits.
Kept = tuple[int, int, float, float, Sequence[int], Sequence[int], Sequence[int]]


@_equation("EQ-STAT-BINS-001")
@_equation("EQ-STAT-EXACT-001")
def kept_of(values: Sequence[float], limits: Sequence[float], digits: int) -> Kept:
    """Return the sums and the counts of finite floats.

    Args:
        values: At least one float.
        limits: Limits; the values above each of them are counted.
        digits: Binary digits that tell two bins apart.

    References:
        [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001].

    """
    total, squares = _exact_sums(values)
    found = _binned(values, digits)
    assert found is not None
    keys, counts, smallest, largest = found
    above = tuple([sum(map(limit.__lt__, values)) for limit in limits])
    return total, squares, smallest, largest, keys, counts, above
