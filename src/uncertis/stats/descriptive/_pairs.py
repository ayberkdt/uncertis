"""Matrices with a number for every pair of points of a sample."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import repeat

from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled

__all__ = ["distance_table", "mirrored"]

Rows = tuple[tuple[float, ...], ...]


@_source("REF-SZEKELY-RIZZO-2013", where=None, relation="background")
def mirrored(above: Sequence[Sequence[float]]) -> Rows:
    """Return a symmetric matrix with zeros on its diagonal.

    Args:
        above: Row ``i`` holds the numbers for the pairs ``(i, i + 1)`` to
            ``(i, n - 1)``. The last row is empty.

    References:
        [REF-SZEKELY-RIZZO-2013]. No equation is evaluated.

    """
    size = len(above)
    full = [(*repeat(0.0, size - len(row)), *row) for row in above]
    columns = zip(*full, strict=True)
    return tuple([(*column[:i], *full[i][i:]) for i, column in enumerate(columns)])


@_compiled("distance_table")
@_source("REF-SZEKELY-RIZZO-2013", where=None, relation="background")
def distance_table(points: Sequence[Sequence[float]]) -> Rows:
    """Return the Euclidean distances between the points of a sample.

    The squares of the differences are added exactly. In one dimension the
    distance is the size of the difference.

    Args:
        points: Points with the same number of coordinates.

    References:
        [REF-SZEKELY-RIZZO-2013]. No equation is evaluated.

    """
    if len(points[0]) == 1:
        line = [point[0] for point in points]
        return mirrored([[abs(a - b) for b in line[i:]] for i, a in enumerate(line, 1)])
    return mirrored(
        [
            [
                math.sqrt(
                    math.fsum([(a - b) ** 2 for a, b in zip(first, other, strict=True)])
                )
                for other in points[i:]
            ]
            for i, first in enumerate(points, 1)
        ]
    )
