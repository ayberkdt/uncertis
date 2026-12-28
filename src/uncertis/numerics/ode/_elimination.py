"""Elimination with row exchanges for real and complex matrices with a narrow profile.

Every row is stored from its first to its last entry. Matrices with a band need work in
proportion to their length, full matrices the usual work.

References:
    [EQ-ODE-RADAU-001], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled

__all__ = ["Parts", "PivotedFactor", "SingularMatrixError"]

#: The row of every pivot, the other rows with their factors, the entries behind the
#: pivots and the inverses of the pivots
Parts = tuple[
    tuple[int, ...],
    tuple[tuple[tuple[int, Any], ...], ...],
    tuple[tuple[Any, ...], ...],
    tuple[Any, ...],
]


class SingularMatrixError(ArithmeticError):
    """No pivot was found in a column.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """


class PivotedFactor:
    """The factors of a square matrix.

    Args:
        rows: The entries of every row by column.

    Attributes:
        parts: See :func:`_eliminated`.
        weakest: Smallest share of a pivot in the largest entry of its row.

    Raises:
        SingularMatrixError: If a column has no pivot.

    References:
        [EQ-ODE-RADAU-001], [REF-GOLUB-VANLOAN-2013].

    """

    __slots__ = ("parts", "weakest")

    @_equation("EQ-ODE-RADAU-001")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.4", relation="background")
    def __init__(self, rows: Sequence[Mapping[int, Any]]) -> None:
        """Eliminate column by column; the pivot is the largest entry of its row.

        References:
            [EQ-ODE-RADAU-001], [REF-GOLUB-VANLOAN-2013].

        """
        self.parts, self.weakest = _eliminated(rows)

    @_equation("EQ-ODE-RADAU-001")
    def solve(self, right: Sequence[Any]) -> tuple[Any, ...]:
        """Return the solution for one right-hand side.

        References:
            [EQ-ODE-RADAU-001].

        """
        return _solution(self.parts, right)


@_compiled("eliminated")
@_equation("EQ-ODE-RADAU-001")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.4", relation="background")
def _eliminated(rows: Sequence[Mapping[int, Any]]) -> tuple[Parts, float]:
    """Eliminate column by column; the pivot is the largest entry of its row.

    Args:
        rows: The entries of every row by column.

    Returns:
        For every column the row of the pivot, the other rows with their factors, the
        entries behind the pivot and the inverse of the pivot; and the smallest share of
        a pivot in the largest entry of its row.

    Raises:
        SingularMatrixError: If a column has no pivot.

    References:
        [EQ-ODE-RADAU-001], [REF-GOLUB-VANLOAN-2013].

    """
    size = len(rows)
    work: list[list[Any]] = []
    scales: list[float] = []
    waiting: list[list[int]] = [[] for _ in range(size + 1)]
    for i, row in enumerate(rows):
        scale = max(map(abs, row.values()), default=0.0)
        if scale == 0.0:
            raise SingularMatrixError("the matrix has an empty row")
        low, high = min(row), max(row)
        line: list[Any] = [0.0] * (high - low + 1)
        for j, value in row.items():
            line[j - low] = value
        work.append(line)
        scales.append(scale)
        waiting[low].append(i)
    order: list[int] = []
    moves: list[tuple[tuple[int, Any], ...]] = []
    tails: list[tuple[Any, ...]] = []
    inverses: list[Any] = []
    weakest = 1.0
    for k in range(size):
        best, top = -1, 0.0
        for i in waiting[k]:
            share = abs(work[i][0]) / scales[i]
            if share > top:
                best, top = i, share
        if best < 0:
            raise SingularMatrixError(f"column {k} has no pivot")
        weakest = min(weakest, top)
        pivot, *tail = work[best]
        moved = []
        for i in waiting[k]:
            if i == best:
                continue
            first, *rest = work[i]
            if first != 0.0:
                factor = first / pivot
                moved.append((i, factor))
                if len(rest) < len(tail):
                    rest += [0.0] * (len(tail) - len(rest))
                head = [a - factor * b for a, b in zip(rest, tail, strict=False)]
                rest = head + rest[len(tail) :]
            work[i] = rest or [0.0]
            waiting[k + 1].append(i)
        order.append(best)
        moves.append(tuple(moved))
        tails.append(tuple(tail))
        inverses.append(1.0 / pivot)
    return (tuple(order), tuple(moves), tuple(tails), tuple(inverses)), weakest


@_compiled("eliminated_solution")
@_equation("EQ-ODE-RADAU-001")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.1", relation="background")
def _solution(parts: Parts, right: Sequence[Any]) -> tuple[Any, ...]:
    """Return the solution for one right-hand side.

    Args:
        parts: The first result of :func:`_eliminated`.
        right: One number for every row.

    References:
        [EQ-ODE-RADAU-001], [REF-GOLUB-VANLOAN-2013].

    """
    order, moves, tails, inverses = parts
    values = list(right)
    size = len(values)
    for best, moved in zip(order, moves, strict=True):
        value = values[best]
        for i, factor in moved:
            values[i] -= factor * value
    found: list[Any] = [0.0] * size
    for k in range(size - 1, -1, -1):
        tail = tails[k]
        rest = values[order[k]]
        if tail:
            rest -= sum(map(mul, tail, found[k + 1 : k + 1 + len(tail)]))
        found[k] = rest * inverses[k]
    return tuple(found)
