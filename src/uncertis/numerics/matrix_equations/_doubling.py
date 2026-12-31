"""Doublings of the Riccati recursion.

One step of the recursion for a covariance is ``P -> Q + F P (I + S P)^(-1) F'``. Many
steps together have the same form with other matrices, and those for twice as many steps
follow from them. So thirty doublings replace a billion steps.

References:
    [EQ-CTL-LQR-001], [REF-CHU-FAN-LIN-2005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._dense import symmetric_part
from uncertis.numerics.linalg.dense import Matrix, add, lu_solve_many, matmul, transpose

Rows = Sequence[Sequence[float]]


@_source("REF-LAUB-1979", where=None, relation="background")
def divided(a: Rows, b: Rows) -> Matrix:
    """Return ``a^(-1) b`` by elimination with pivoting on scaled rows.

    Raises:
        ArithmeticError: If the matrix is singular.

    References:
        [REF-LAUB-1979]. No equation of the registry is evaluated.

    """
    left, right = [], []
    for row, other in zip(a, b, strict=True):
        top = max(map(abs, row))
        if not 0.0 < top < math.inf:
            raise ArithmeticError("the matrix is singular")
        left.append(tuple([v / top for v in row]))
        right.append(tuple([v / top for v in other]))
    try:
        columns = lu_solve_many(tuple(left), tuple(zip(*right, strict=True)))
    except ValueError:
        raise ArithmeticError("the matrix is singular") from None
    return tuple(zip(*columns, strict=True))


@_source("REF-LAUB-1979", where=None, relation="background")
def shifted(a: Rows, shift: float) -> Matrix:
    """Return ``a + shift I``.

    References:
        [REF-LAUB-1979]. No mathematical equation is evaluated.

    """
    return tuple([(*row[:i], row[i] + shift, *row[i + 1 :]) for i, row in enumerate(a)])


@_equation("EQ-CTL-LQR-001")
@_source("REF-CHU-FAN-LIN-2005", where=None, relation="background")
def doubled(a: Matrix, g: Matrix, h: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    """Return the matrices of ``P -> H + A' P (I + G P)^(-1) A`` for two such steps.

    Raises:
        ArithmeticError: If ``I + G H`` is singular or no longer finite.

    References:
        [EQ-CTL-LQR-001], [REF-CHU-FAN-LIN-2005].

    """
    n = len(a)
    beside = matmul(g, transpose(a))
    both = divided(
        shifted(matmul(g, h), 1.0),
        [(*x, *y) for x, y in zip(a, beside, strict=True)],
    )
    left, right = tuple([row[:n] for row in both]), tuple([row[n:] for row in both])
    return (
        matmul(a, left),
        symmetric_part(add(g, matmul(a, right))),
        symmetric_part(add(h, matmul(transpose(a), matmul(h, left)))),
    )


@_equation("EQ-FILT-KF-005")
@_source("REF-CHU-FAN-LIN-2005", where=None, relation="background")
def steady_covariance(
    f: Matrix, s: Matrix, q: Matrix, start: Matrix, tolerance: float, most: int
) -> tuple[Matrix, int, bool]:
    """Repeat ``P -> Q + F P (I + S P)^(-1) F'`` until the start does not matter.

    The recursion from ``start`` is compared with that from zero after 1, 2, 4, ...
    steps. No other test can tell a slow change from none.

    Args:
        f: ``F``.
        s: ``S = H' R^(-1) H``.
        q: ``Q``.
        start: The first covariance.
        tolerance: Largest difference of an entry relative to the deviations of its two
            states.
        most: Largest number of steps.

    Returns:
        The covariance, the number of steps, and whether the start does not matter.

    References:
        [EQ-FILT-KF-005], [REF-CHU-FAN-LIN-2005].

    """
    units = [2.0 ** round(math.log2(v)) if v > 0.0 else 1.0 for v in _deviations(start)]
    inverse = [1.0 / u for u in units]
    a = _in_units(transpose(f), units, inverse)
    g = _in_units(s, units, units)
    h = _in_units(q, inverse, inverse)
    first = _in_units(start, inverse, inverse)
    found, steps, settled = first, 0, False
    count = 1
    while True:
        try:
            moved = divided(shifted(matmul(g, first), 1.0), a)
            after = symmetric_part(add(h, matmul(transpose(a), matmul(first, moved))))
        except ArithmeticError:
            break
        if not all(math.isfinite(v) for row in after for v in row):
            break
        found, steps = after, count
        sizes = _deviations(after)
        settled = all(
            abs(v - w) <= tolerance * x * y
            for *rows, x in zip(after, h, sizes, strict=True)
            for v, w, y in zip(*rows, sizes, strict=True)
        )
        if settled or 2 * count > most:
            break
        try:
            a, g, h = doubled(a, g, h)
        except ArithmeticError:
            break
        count *= 2
    return _in_units(found, units, units), steps, settled


@_equation("EQ-FILT-KF-005")
def _deviations(covariance: Matrix) -> list[float]:
    """Return the standard deviations.

    References:
        [EQ-FILT-KF-005]. No other equation is evaluated.

    """
    return [math.sqrt(max(row[i], 0.0)) for i, row in enumerate(covariance)]


@_equation("EQ-FILT-KF-005")
def _in_units(a: Rows, left: Sequence[float], right: Sequence[float]) -> Matrix:
    """Return the entries times two factors.

    References:
        [EQ-FILT-KF-005]. No other equation is evaluated.

    """
    return tuple(
        tuple([x * v * y for v, y in zip(row, right, strict=True)])
        for row, x in zip(a, left, strict=True)
    )
