"""Norms of matrices with bounds.

References:
    [EQ-SPEC-PSEUDO-001], [EQ-SPEC-PSEUDO-005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis.numerics.spectral import _matrices as m
from uncertis.numerics.spectral.schur import triangularized

Rows = list[list[complex]]


@_equation("EQ-SPEC-PSEUDO-005")
def largest_eigenvalue(h: Rows) -> tuple[float, list[complex], float]:
    """Return the largest eigenvalue of a Hermitian matrix, its vector, and an error.

    References:
        [EQ-SPEC-PSEUDO-005]. No other equation is evaluated.

    """
    t, q = triangularized(h)
    n = len(t)
    top = max(range(n), key=lambda i: t[i][i].real)
    rest = math.hypot(
        *(abs(v) for i, row in enumerate(t) for v in row[i + 1 :]),
        *(row[i].imag for i, row in enumerate(t)),
        0.0,
    )
    error = rest + 16.0 * n * m.UNIT * m.size(h)
    return t[top][top].real, [row[top] for row in q], error


@_equation("EQ-SPEC-PSEUDO-001")
def norm_bounds(a: Sequence[Sequence[complex]]) -> tuple[float, float]:
    """Return a lower and an upper bound of the norm of a matrix.

    References:
        [EQ-SPEC-PSEUDO-001]. No other equation is evaluated.

    """
    size = m.size(a)
    if size == 0.0:
        return 0.0, 0.0
    scaled = m.scaled(a, 1.0 / size)
    columns = m.product(m.adjoint(scaled), scaled)
    _, vector, error = largest_eigenvalue(columns)
    low = m.length(m.image(scaled, vector)) / m.length(vector)
    n = len(a)
    allowance = 8.0 * n * m.UNIT
    high = math.sqrt(low * low + 2.0 * error) + allowance
    return size * max(0.0, low - allowance), size * min(1.0 + allowance, high)


@_equation("EQ-SPEC-PSEUDO-004")
def growth_rate(a: Sequence[Sequence[complex]]) -> float:
    """Return an upper bound of the largest eigenvalue of ``(A + A*) / 2``.

    References:
        [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

    """
    half = m.scaled(a, 0.5)
    value, _, error = largest_eigenvalue(m.combined(half, m.adjoint(half)))
    return value + error
