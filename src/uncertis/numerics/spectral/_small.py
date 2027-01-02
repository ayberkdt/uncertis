"""Eigenvalues that are as small as the errors of a triangular form.

A singular matrix has the eigenvalue zero, and its computed value is a rounding error. A
logarithm or an inverse of this number is large and has nothing to do with the matrix.
A small eigenvalue can also be a true one, as in a diagonal matrix with entries of very
different sizes. The residual of the triangular form tells the difference.

With the residual ``E = A Q - Q T``, whose entries are rounded only once, the matrix
``A`` is similar to ``T + M`` with ``M = Q^(-1) E``. Let the small eigenvalues come
first, ``T = [[S, C], [0, G]]``. The columns ``[I; W]`` span an invariant space of
``T + M`` if

    ``G W - W S = W (M_11 + (C + M_12) W) - M_21 - M_22 W``,

and the small eigenvalues are those of ``S + M_11 + (C + M_12) W``. ``W`` is as small as
``M`` and comes from a few steps with this equation. The errors that are left are
rounding errors relative to ``M``.

The same is done again with this block, whose own small eigenvalues need it. The block
is kept as the sum of ``S`` and its change, because one matrix of floats would not hold
both. An eigenvalue is zero if the errors that are left, times its condition number,
reach it, and if a change of that size can make the triangle singular. The second test
is needed for groups of eigenvalues, whose condition numbers say little. If the steps
for ``W`` do not settle, nothing is changed, and the size of ``M`` decides.

References:
    [EQ-SPEC-SCHUR-003], [REF-KATO-1995].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg._complex_rows import triangular_sylvester
from uncertis.numerics.spectral import _matrices as m
from uncertis.numerics.spectral._digits import (
    condition,
    residual,
    rounding,
    stays_away,
)
from uncertis.numerics.spectral.schur import ordered, triangularized

__all__ = ["settle_small_eigenvalues"]

Rows = list[list[complex]]

#: Only eigenvalues below this share of the matrix are looked at. The errors of an
#: eigenvalue zero with a chain of ``k`` vectors are about ``u^(1/k)``.
_SMALL = 2.0**-4
#: They are formed again if their relative error can be larger than this number.
_DOUBT = 2.0**-32
#: Largest number of steps for the space of the small eigenvalues
_STEPS = 40


@_equation("EQ-SPEC-SCHUR-003")
@_source("REF-KATO-1995", where=None, relation="background")
def settle_small_eigenvalues(rows: Rows, t: Rows, q: Rows) -> int:
    """Form the small eigenvalues of ``A = Q T Q*`` again and count the zeros.

    The triangle ``T`` and ``Q`` change in place: small eigenvalues come first, with
    digits relative to themselves. An eigenvalue that cannot be told from zero becomes
    zero and the first one, if there is only one and if it is a rounding error of the
    triangle. So does a block that cannot be told from zero. Other eigenvalues that may
    be zero belong to chains of vectors. They are only counted, because the triangle
    with zeros on its diagonal would belong to another matrix.

    Args:
        rows: The matrix ``A``.
        t: Its triangular form.
        q: The unitary matrix of the form.

    Returns:
        The number of eigenvalues that are zero or cannot be told from it.

    References:
        [EQ-SPEC-SCHUR-003], [REF-KATO-1995].

    """
    zeros = _settled((rows,), t, q, 0.0)
    if len(zeros) == 1 and abs(t[zeros[0]][zeros[0]]) <= rounding(t):
        ordered(t, q, [int(i != zeros[0]) for i in range(len(t))])
        t[0][0] = 0.0j
    return len(zeros)


@_equation("EQ-SPEC-SCHUR-003")
def _settled(parts: Sequence[Rows], t: Rows, q: Rows, left: float) -> list[int]:
    """Form small eigenvalues again and return the places of those that are zero.

    Args:
        parts: Matrices whose sum is the matrix, or the block of small eigenvalues of a
            larger one.
        t: The triangular form.
        q: The unitary matrix of the form.
        left: Error of the block, or zero for a whole matrix.

    References:
        [EQ-SPEC-SCHUR-003]. No other equation is evaluated.

    """
    n, size = len(t), m.size(t)
    if size <= left:
        t[:] = m.scaled(m.unit(n), 0.0)
        return list(range(n))
    poles = [abs(row[i]) for i, row in enumerate(t)]
    rest = size * size - math.fsum(v * v for v in poles)
    above = math.sqrt(max(rest, 0.0)) + 2.0**-20 * size  # The triangle over them.
    doubt = n * m.UNIT / _DOUBT * size
    small_ones = [
        v
        for i, v in enumerate(poles)
        if v <= _SMALL * size
        and not (4.0 * above <= v and v > 4.0 * doubt)
        and not v > doubt * condition(t, i, 0.5 * v)
    ]
    if not small_ones and left == 0.0:
        return []
    ranks = [int(v > _border(poles, small_ones)) for v in poles]
    k = ranks.count(0)
    zeros: list[int] = []
    ordered(t, q, ranks)
    errors = residual(parts, t, q)
    reach = 1.0
    found = _corrected(errors, t, k) if 0 < k < n else None
    if found is None:
        k = 0  # The eigenvalues stay as they are.
    else:
        small, change, more, reach = found
        inner, turns = triangularized(m.combined(small, change))
        zeros = _settled((small, change), inner, turns, more + left * reach)
        beside = m.product(m.adjoint(turns), [row[k:] for row in t[:k]])
        for row, one, two in zip(t, inner, beside, strict=False):
            row[:] = one + two
        for row in q:
            row[:k] = m.product([row[:k]], turns)[0]
    left += 4.0 * m.size(errors)
    poles = [abs(row[i]) for i, row in enumerate(t)]
    others = [
        i for i in range(k, n) if not poles[i] > left * condition(t, i, 0.5 * poles[i])
    ]
    if others and stays_away([row[k:] for row in t[k:]], 0.0j, left * reach):
        return zeros
    return zeros + others


@_equation("EQ-SPEC-SCHUR-003")
def _border(poles: Sequence[float], small_ones: Sequence[float]) -> float:
    """Return a border for the size of eigenvalues that are formed again.

    Equal eigenvalues stay together, whatever their condition numbers are. If nothing is
    left on the other side, the border is where neighbours differ most.

    References:
        [EQ-SPEC-SCHUR-003]. No other equation is evaluated.

    """
    limit = 4.0 * max(small_ones, default=-1.0)
    order = sorted(poles)
    if limit < order[-1]:
        return limit
    steps = [
        (y / x if x > 0.0 else math.inf if y > 0.0 else 1.0, x)
        for x, y in pairwise(order)
    ]
    step, below = max(steps, default=(1.0, 0.0))
    return below if step >= 4.0 else limit


@_equation("EQ-SPEC-SCHUR-003")
def _corrected(errors: Rows, t: Rows, k: int) -> tuple[Rows, Rows, float, float] | None:
    """Return the block of the first eigenvalues of ``T + M`` as a sum, and its error.

    Returns:
        ``S`` and its change, the error of the change, and the factor for errors of the
        whole matrix; or ``None`` if there is no invariant space near the first columns.

    References:
        [EQ-SPEC-SCHUR-003]. No other equation is evaluated.

    """
    small = [row[:k] for row in t[:k]]
    across = [row[k:] for row in t[:k]]
    rest = [row[k:] for row in t[k:]]
    first = [row[:k] for row in errors[:k]]
    below = m.scaled([row[:k] for row in errors[k:]], -1.0)
    beside = m.combined(across, [row[k:] for row in errors[:k]])
    corner = [row[k:] for row in errors[k:]]
    w = triangular_sylvester(rest, small, below)
    step = m.size(w)
    for _ in range(_STEPS):
        change = m.combined(first, m.product(beside, w))
        goal = m.combined(below, m.product(w, change))
        goal = m.combined(goal, m.product(corner, w), -1.0)
        after = triangular_sylvester(rest, small, goal)
        before, step = step, m.size(m.combined(after, w, -1.0))
        w = after
        if step <= 4.0 * m.UNIT * m.size(w):
            break
        if not step <= 0.25 * before:
            return None
    else:
        return None
    # An error of the lower rows has the effect Z on the block, S Z - Z G = C.
    reach = 1.0 + m.size(triangular_sylvester(small, rest, across))
    size = m.size(errors) + m.size(w) * (m.size(small) + m.size(rest))
    left = 64.0 * len(t) * m.UNIT * size * reach
    return small, m.combined(first, m.product(beside, w)), left, reach
