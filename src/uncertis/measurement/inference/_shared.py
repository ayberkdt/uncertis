"""Private helpers shared by modules of ``uncertis.measurement.inference``."""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation


@_equation("EQ-MEAS-INT-090")
def check_grid(grid: Sequence[float] | None, m: int) -> tuple[float, ...]:
    """Validate or build the grid.

    Args:
        grid: Optional ``m`` finite grid values (``0, 1, ...`` when ``None``).
        m: Number of grid points.

    Returns:
        The grid as a tuple of floats.

    Raises:
        ValueError: If the grid has the wrong length or a non-finite value.

    References:
        [EQ-MEAS-INT-090]. No mathematical equation is evaluated.

    """
    if grid is None:
        return tuple(float(j) for j in range(m))
    pts = tuple(float(g) for g in grid)
    if len(pts) != m or any(not math.isfinite(g) for g in pts):
        raise ValueError("grid must be finite with one value per grid point")
    return pts
