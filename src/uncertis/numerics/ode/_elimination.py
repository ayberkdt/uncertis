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

__all__ = ["PivotedFactor", "SingularMatrixError"]


class SingularMatrixError(ArithmeticError):
    """No pivot was found in a column.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """


class PivotedFactor:
    """The factors of a square matrix.

    Args:
        rows: The entries of every row by column.

    Raises:
        SingularMatrixError: If a column has no pivot.

    References:
        [EQ-ODE-RADAU-001], [REF-GOLUB-VANLOAN-2013].

    """

    __slots__ = ("_inverses", "_moves", "_order", "_tails", "weakest")

    @_equation("EQ-ODE-RADAU-001")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 3.4", relation="background")
    def __init__(self, rows: Sequence[Mapping[int, Any]]) -> None:
        """Eliminate column by column; the pivot is the largest entry of its row.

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
        self._order: list[int] = []
        self._moves: list[list[tuple[int, Any]]] = []
        self._tails: list[list[Any]] = []
        self._inverses: list[Any] = []
        self.weakest = 1.0
        for k in range(size):
            best, top = -1, 0.0
            for i in waiting[k]:
                share = abs(work[i][0]) / scales[i]
                if share > top:
                    best, top = i, share
            if best < 0:
                raise SingularMatrixError(f"column {k} has no pivot")
            self.weakest = min(self.weakest, top)
            pivot, *tail = work[best]
            moves = []
            for i in waiting[k]:
                if i == best:
                    continue
                first, *rest = work[i]
                if first != 0.0:
                    factor = first / pivot
                    moves.append((i, factor))
                    if len(rest) < len(tail):
                        rest += [0.0] * (len(tail) - len(rest))
                    head = [a - factor * b for a, b in zip(rest, tail, strict=False)]
                    rest = head + rest[len(tail) :]
                work[i] = rest or [0.0]
                waiting[k + 1].append(i)
            self._order.append(best)
            self._moves.append(moves)
            self._tails.append(tail)
            self._inverses.append(1.0 / pivot)

    @_equation("EQ-ODE-RADAU-001")
    def solve(self, right: Sequence[Any]) -> list[Any]:
        """Return the solution for one right-hand side.

        References:
            [EQ-ODE-RADAU-001].

        """
        values = list(right)
        size = len(values)
        for k, best in enumerate(self._order):
            value = values[best]
            for i, factor in self._moves[k]:
                values[i] -= factor * value
        found: list[Any] = [0.0] * size
        for k in range(size - 1, -1, -1):
            tail = self._tails[k]
            rest = values[self._order[k]]
            if tail:
                rest -= sum(map(mul, tail, found[k + 1 : k + 1 + len(tail)]))
            found[k] = rest * self._inverses[k]
        return found
