"""Linear programs in which some unknowns are whole numbers.

How many of each part go into a launch, which tests are done, which sensors are built
in: the answers are whole numbers, and rounding the answer of a linear program can be
far from the best or not allowed at all. The problem is solved by cases: where an
unknown is not whole, it is either at most the number below or at least the one above.
A linear program for every case gives a bound, and cases whose bound is worse than a
known answer are dropped ([EQ-OPT-INT-001]).

Main entry points:
    ``solve_integer_program``: the best answer with a proved bound.

Assumptions:
    Linear costs and limits, and finite bounds of all unknowns.

Common pitfalls:
    - The number of cases can grow exponentially. ``max_cases`` stops the search, and
      the bound says how far the answer can be from the best one.
    - Bounds that are much too wide make the bounds of the cases weak.
    - Limits with an unknown that switches a large number on or off are weak too: take
      this number as small as possible.

Guide: docs/foundations/whole-numbers-and-several-goals.md

References:
    [EQ-OPT-INT-001], [EQ-OPT-INT-002], [REF-LAND-DOIG-1960].

"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, non_negative_real

__all__ = ["IntegerSolution", "solve_integer_program"]

Rows = Sequence[Sequence[float]]


@dataclass(frozen=True, slots=True)
class IntegerSolution:
    """The answer of an integer program.

    Attributes:
        status: ``"optimal"``, ``"infeasible"`` or ``"limit"`` if the number of cases
            was reached.
        x: The best answer that was found, empty if there is none.
        value: Its cost, infinite if there is none.
        bound: No answer has a smaller cost. This includes rounding errors.
        cases: Number of linear programs that were solved.

    References:
        [EQ-OPT-INT-001].

    """

    status: str
    x: tuple[float, ...]
    value: float
    bound: float
    cases: int


class _Table:
    """A linear program with bounds in the form of a simplex table.

    The unknowns are followed by one slack for every limit. All rows are kept for all
    columns, so a case is a copy with one changed bound.

    References:
        [EQ-OPT-INT-002].

    """

    __slots__ = ("at_high", "basis", "costs", "high", "low", "rows", "values")

    rows: list[list[Any]]
    costs: list[Any]
    basis: list[int]
    values: list[Any]
    low: list[Any]
    high: list[Any]
    at_high: list[bool]

    @_equation("EQ-OPT-INT-002")
    def copy(self) -> _Table:
        """Return an independent copy.

        References:
            [EQ-OPT-INT-002]. No equation is evaluated.

        """
        other = _Table()
        other.rows = [list(row) for row in self.rows]
        other.costs, other.basis = list(self.costs), list(self.basis)
        other.values = list(self.values)
        other.low, other.high = list(self.low), list(self.high)
        other.at_high = list(self.at_high)
        return other

    @_equation("EQ-OPT-INT-002")
    def solve(self, *, exact: bool = False, limit: int = 20_000) -> int | None:
        """Repair all violated bounds.

        Args:
            exact: Whether the table holds rational numbers, so nothing is rounded.
            limit: Largest number of steps.

        Returns:
            Nothing, or the number of a row that cannot be repaired.

        Raises:
            ArithmeticError: If the number of steps is reached.

        References:
            [EQ-OPT-INT-002]. The dual method: costs stay best, bounds are repaired.

        """
        inside = [False] * len(self.costs)
        for j in self.basis:
            inside[j] = True
        small, equal = (0, 0) if exact else (1e-9, 1e-12)
        for step in range(limit):
            place, worst = -1, small
            for i, j in enumerate(self.basis):
                size = 1 + abs(self.values[i])
                gap = max(self.low[j] - self.values[i], self.values[i] - self.high[j])
                # After many steps the first violation is taken, which cannot cycle.
                if gap > worst * size:
                    place = i
                    if step > 2000:
                        break
                    worst = gap / size
            if place < 0:
                return None
            row, leaving = self.rows[place], self.basis[place]
            rising = self.values[place] < self.low[leaving]
            entering, best, pivot = -1, math.inf, 0.0
            least = small * (1 + abs(self.values[place]))
            for j, entry in enumerate(row):
                # What counts is how far the unknown can move the row.
                if inside[j] or abs(entry) * (self.high[j] - self.low[j]) <= least:
                    continue
                helps = (entry > 0.0) == (self.at_high[j] == rising)
                if not helps:
                    continue
                ratio = abs(self.costs[j] / entry)
                if (
                    entering < 0
                    or ratio < best - equal
                    or (ratio <= best + equal and abs(entry) > abs(pivot))
                ):
                    entering, best, pivot = j, min(best, ratio), entry
            if entering < 0:
                return place
            goal = self.low[leaving] if rising else self.high[leaving]
            self._exchange(place, entering, goal)
            self.at_high[leaving] = not rising
            inside[leaving], inside[entering] = False, True
        raise ArithmeticError("the linear program needs too many steps")

    @_equation("EQ-OPT-INT-002")
    def _exchange(self, place: int, entering: int, goal: float) -> None:
        """Let an unknown enter the basis so that another one reaches a bound.

        References:
            [EQ-OPT-INT-002].

        """
        row = self.rows[place]
        pivot = row[entering]
        move = (self.values[place] - goal) / pivot
        start = self.high[entering] if self.at_high[entering] else self.low[entering]
        for i, other in enumerate(self.rows):
            if i != place:
                self.values[i] -= other[entering] * move
        self.values[place] = start + move
        row = self.rows[place] = [v / pivot for v in row]
        row[entering] = 1.0
        for i, other in enumerate(self.rows):
            factor = other[entering]
            if i != place and factor != 0.0:
                new = [a - factor * b for a, b in zip(other, row, strict=True)]
                new[entering] = 0.0
                self.rows[i] = new
        factor = self.costs[entering]
        self.costs = [a - factor * b for a, b in zip(self.costs, row, strict=True)]
        self.costs[entering] = 0.0
        self.basis[place] = entering

    @_equation("EQ-OPT-INT-002")
    def point(self) -> list[float]:
        """Return the values of all unknowns and slacks.

        References:
            [EQ-OPT-INT-002].

        """
        found = [
            h if at else v
            for v, h, at in zip(self.low, self.high, self.at_high, strict=True)
        ]
        for j, value in zip(self.basis, self.values, strict=True):
            found[j] = value
        return found


@_equation("EQ-OPT-INT-002")
def _exponent(value: float) -> int:
    """Return the exponent of a number that is not zero: ``2^e`` is just above it.

    References:
        [EQ-OPT-INT-002]. No equation is evaluated.

    """
    return math.frexp(value)[1]


class _Program:
    """The data of an integer program in units in which its numbers are near one.

    The units are powers of two. So every number keeps all its digits, and a proof for
    the numbers here is one for the given numbers.

    Attributes:
        cost: Costs in units of the largest term of the total cost.
        rows: Limits, each in units of its largest term.
        right: Right-hand sides in the same units.
        low: Lowest values. Unknowns that need not be whole have units of their own.
        high: Highest values.
        whole: Numbers of the unknowns that must be whole.
        step: All costs are multiples of this number; zero if none is known.
        exact: Below this size sums of such multiples have no rounding error.
        units: Exponents of the units of the unknowns.
        price: Exponent of the unit of the cost.

    References:
        [EQ-OPT-INT-001], [EQ-OPT-INT-002].

    """

    @_equation("EQ-OPT-INT-001")
    def __init__(
        self,
        cost: Sequence[float],
        less: tuple[Rows, Sequence[float]],
        equal: tuple[Rows, Sequence[float]],
        bounds: Sequence[tuple[float, float]],
        whole: Sequence[int],
    ) -> None:
        """Check sizes and numbers.

        Raises:
            ValueError: If they do not fit.

        References:
            [EQ-OPT-INT-001]. No equation is evaluated.

        """
        self.cost = [float(v) for v in cost]
        size = len(self.cost)
        self.rows = [[float(v) for v in row] for row in (*less[0], *equal[0])]
        self.right = [float(v) for v in (*less[1], *equal[1])]
        self.low = [float(a) for a, _ in bounds]
        self.high = [float(b) for _, b in bounds]
        self.whole = sorted(set(whole))
        finite_entries((*self.cost, *self.right), "cost and right-hand sides")
        finite_entries((*self.low, *self.high), "the bounds")
        finite_entries(self.rows, "the limits")
        if (
            size == 0
            or len(self.low) != size
            or len(self.rows) != len(self.right)
            or len(less[0]) != len(less[1])
            or any(len(row) != size for row in self.rows)
        ):
            raise ValueError("the sizes of cost, limits and bounds do not fit")
        if self.whole and not 0 <= self.whole[0] <= self.whole[-1] < size:
            raise ValueError("whole must contain numbers of unknowns")
        for j in self.whole:
            self.low[j] = math.ceil(self.low[j] - 1e-9)
            self.high[j] = math.floor(self.high[j] + 1e-9)
        self.count = len(less[0])
        self._scale()
        self.step = self.exact = 0.0
        if len(self.whole) == size and any(self.cost):
            parts = [Fraction(v) for v in self.cost if v]
            scale = max(v.denominator for v in parts)
            self.step = math.gcd(*(int(v * scale) for v in parts)) / scale
            self.exact = 2**52 / scale

    @_equation("EQ-OPT-INT-002")
    def _scale(self) -> None:
        """Choose the units of the unknowns, the limits and the cost.

        References:
            [EQ-OPT-INT-002].

        """
        far = [max(abs(a), abs(b)) for a, b in zip(self.low, self.high, strict=True)]
        whole = set(self.whole)
        self.units = [
            0 if j in whole or f == 0.0 else _exponent(f) for j, f in enumerate(far)
        ]
        for j, unit in enumerate(self.units):
            self.low[j] = math.ldexp(self.low[j], -unit)
            self.high[j] = math.ldexp(self.high[j], -unit)

        @_equation("EQ-OPT-INT-002")
        def scaled(row: Sequence[float]) -> tuple[list[float], int]:
            """Return a row whose largest term is about one, and its exponent.

            References:
                [EQ-OPT-INT-002]. An unknown that is fixed at zero has no influence.

            """
            sizes = [
                _exponent(v) + _exponent(f)
                for v, f in zip(row, far, strict=True)
                if v != 0.0 and f != 0.0
            ]
            top = max(sizes, default=0)
            return [
                math.ldexp(v, unit - top) if f != 0.0 else 0.0
                for v, f, unit in zip(row, far, self.units, strict=True)
            ], top

        self.cost, self.price = scaled(self.cost)
        for i, right in enumerate(self.right):
            self.rows[i], top = scaled(self.rows[i])
            # A side beyond this cannot be reached by any sum of the terms.
            beyond = right != 0.0 and _exponent(right) - top > 80
            self.right[i] = (
                math.copysign(2.0**80, right) if beyond else math.ldexp(right, -top)
            )

    @_equation("EQ-OPT-INT-002")
    def table(self, case: _Table | None = None) -> _Table:
        """Return a first table, with the slacks as its basis.

        Args:
            case: A case whose table is wanted in rational numbers. The limits are then
                wider by half of the accepted violation. By default the table belongs to
                the whole problem and holds ordinary numbers.

        References:
            [EQ-OPT-INT-002].

        """
        size, limits = len(self.cost), len(self.rows)
        kind: Callable[[float], Any] = float if case is None else Fraction
        total: Callable[[Iterable[Any]], Any] = math.fsum if case is None else sum
        sides = self if case is None else case
        start = _Table()
        start.low = [kind(v) for v in sides.low[:size]]
        start.high = [kind(v) for v in sides.high[:size]]
        start.at_high = [c < 0.0 for c in self.cost]
        start.costs = [kind(v) for v in (*self.cost, *[0.0] * limits)]
        start.rows = [
            [kind(v) for v in (*row, *(float(k == i) for k in range(limits)))]
            for i, row in enumerate(self.rows)
        ]
        start.basis = [size + i for i in range(limits)]
        bounds = list(zip(start.low, start.high, strict=True))
        x = [b if at else a for (a, b), at in zip(bounds, start.at_high, strict=True)]
        start.values = []
        for i, (row, side) in enumerate(zip(start.rows, self.right, strict=True)):
            right = kind(side)
            start.values.append(
                right - total(v * w for v, w in zip(row, x, strict=False))
            )
            # The largest slack that the bounds allow is a bound without influence.
            lowest = total(
                v * (a if v > 0 else b) for v, (a, b) in zip(row, bounds, strict=False)
            )
            most = max(right - lowest, kind(0.0)) + kind(1.0)
            most += kind(1e-9) * (abs(right) + abs(lowest))
            room = kind(0.0)
            if case is not None:
                room = abs(right) + total(
                    abs(row[j] * bounds[j][1]) for j in self.whole
                )
                room *= kind(5e-10)
            start.low.append(-room)
            start.high.append(most if i < self.count else room)
            start.at_high.append(False)
        return start

    @_equation("EQ-OPT-INT-001")
    def bound(self, table: _Table) -> float:
        """Return a cost that no point within the bounds of a table can fall below.

        References:
            [EQ-OPT-INT-001]. The prices of the limits come from the table and may be
            wrong by rounding; the bound holds for all prices with the right sign.

        """
        size = len(self.cost)
        prices = [-v for v in table.costs[size:]]
        for i in range(self.count):
            prices[i] = min(prices[i], 0.0)
        parts, sizes = [], []
        for j in range(size):
            pieces = [self.cost[j]]
            pieces += [-p * row[j] for p, row in zip(prices, self.rows, strict=True)]
            slope = math.fsum(pieces)
            doubt = 1.2e-16 * (len(pieces) + 2) * math.fsum(map(abs, pieces))
            low, high = table.low[j], table.high[j]
            far = max(abs(low), abs(high))
            parts.append(min(slope * low, slope * high))
            sizes.append(doubt * far + 2.3e-16 * abs(slope) * far)
        for p, right in zip(prices, self.right, strict=True):
            parts.append(p * right)
            sizes.append(2.3e-16 * abs(p * right))
        total = math.fsum(parts)
        total -= 1.01 * math.fsum(sizes) + 4.5e-16 * abs(total)
        if self.step and abs(total) < self.exact:
            return math.ceil(total / self.step) * self.step
        return total

    @_equation("EQ-OPT-INT-001")
    def empty(self, table: _Table, place: int) -> bool:
        """Return whether a row of a table proves that no point is left.

        The row is a sum of the limits with factors that stand in the columns of the
        slacks. If the sum cannot reach its right side anywhere within the bounds, the
        case is empty. This includes rounding errors, also those of the factors.

        References:
            [EQ-OPT-INT-001].

        """
        size, row = len(self.cost), table.rows[place]
        factors = row[size:]
        low, high, sizes = [], [], []
        for j in range(size):
            pieces = [f * r[j] for f, r in zip(factors, self.rows, strict=True)]
            slope = math.fsum(pieces)
            a, b = slope * table.low[j], slope * table.high[j]
            low.append(min(a, b))
            high.append(max(a, b))
            far = max(abs(table.low[j]), abs(table.high[j]))
            sizes.append((len(pieces) + 4) * math.fsum(map(abs, pieces)) * far)
        for i, factor in enumerate(factors[: self.count]):
            a, b = 0.0, factor * table.high[size + i]
            low.append(min(a, b))
            high.append(max(a, b))
            sizes.append(4.0 * abs(b))
        right = list(map(mul, factors, self.right))
        sizes += [4.0 * abs(v) for v in right]
        doubt = 2.3e-16 * math.fsum(sizes)
        goal = math.fsum(right)
        return goal < math.fsum(low) - doubt or goal > math.fsum(high) + doubt

    @_equation("EQ-OPT-INT-001")
    def allowed(self, x: Sequence[float]) -> bool:
        """Return whether a point satisfies all limits and bounds.

        References:
            [EQ-OPT-INT-001]. A violation of 1e-9, relative to the largest value of
            an unknown or to the terms of a limit, is accepted. The bounds of whole
            numbers hold exactly.

        """
        for j, (v, a, b) in enumerate(zip(x, self.low, self.high, strict=True)):
            room = 0.0 if j in self.whole else 2e-9
            if not a - room <= v <= b + room:
                return False
        for i, (row, right) in enumerate(zip(self.rows, self.right, strict=True)):
            terms = list(map(mul, row, x))
            gap = math.fsum((*terms, -right))
            size = 1e-9 * (abs(right) + math.fsum(map(abs, terms)) + 1e-300)
            if gap > size or (i >= self.count and gap < -size):
                return False
        return True


@_equation("EQ-OPT-INT-001")
def _broken(table: _Table, x: Sequence[float], whole: Sequence[int]) -> list[int]:
    """Return the unknowns that are not whole, the middle ones first.

    Rounding errors can put an unknown beyond its bounds. Such a one divides nothing.

    References:
        [EQ-OPT-INT-001]. No equation is evaluated.

    """
    found = [
        (-abs(x[j] - round(x[j])), j)
        for j in whole
        if abs(x[j] - round(x[j])) > 1e-7 and table.low[j] < x[j] < table.high[j]
    ]
    return [j for _, j in sorted(found)]


_Case = tuple[float, _Table]


class _Search:
    """The cases of an integer program that are left, and the best answer so far.

    References:
        [EQ-OPT-INT-001], [REF-LAND-DOIG-1960].

    """

    @_equation("EQ-OPT-INT-001")
    def __init__(self, program: _Program, allowed: float, limit: int) -> None:
        """Start without an answer.

        References:
            [EQ-OPT-INT-001]. No equation is evaluated.

        """
        self.program, self.allowed, self.limit = program, allowed, limit
        self.size = len(program.cost)
        self.mixed = 0 < len(program.whole) < self.size
        self.best: tuple[float, ...] = ()
        self.value = math.inf
        self.cases = 0
        # How much the bound rises per unit when an unknown is pushed down or up.
        self.rises = [[[0.0, 0], [0.0, 0]] for _ in range(self.size)]

    @_equation("EQ-OPT-INT-001")
    def tried(self, table: _Table, x: Sequence[float]) -> None:
        """Round a point within its case; keep it if it is allowed and the best one.

        References:
            [EQ-OPT-INT-001].

        """
        program = self.program
        point = list(x[: self.size])
        for j in program.whole:
            nearest = float(round(point[j]))
            point[j] = min(max(nearest, table.low[j]), table.high[j])
        total = math.fsum(map(mul, program.cost, point))
        if total < self.value and program.allowed(point):
            self.best, self.value = tuple(v + 0.0 for v in point), total

    @_equation("EQ-OPT-INT-001")
    def solved(self, table: _Table) -> _Case | None:
        """Solve the linear program of a case; return none if the case is empty.

        If rounding errors leave open whether it is empty, it is kept and divided
        further. The bound holds in any case.

        References:
            [EQ-OPT-INT-001].

        """
        self.cases += 1
        place = table.solve()
        if place is not None and self.program.empty(table, place):
            return None
        return self.program.bound(table), table

    @_equation("EQ-OPT-INT-001")
    def child(self, parent: _Table, j: int, place: float, up: bool) -> _Case | None:
        """Return the part of a case in which an unknown is below or above a place.

        References:
            [EQ-OPT-INT-001].

        """
        table = parent.copy()
        if up:
            table.low[j] = float(math.ceil(place))
        else:
            table.high[j] = float(math.floor(place))
        if table.low[j] > table.high[j]:
            return None
        if j not in table.basis:
            # The unknown moves with its bound, and the others follow.
            sides = (parent, table)
            old, new = (t.high[j] if t.at_high[j] else t.low[j] for t in sides)
            if new != old:
                for i, row in enumerate(table.rows):
                    table.values[i] -= row[j] * (new - old)
        return self.solved(table)

    @_equation("EQ-OPT-INT-001")
    def parts(
        self, table: _Table, x: Sequence[float], here: float, most: int
    ) -> list[_Case | None] | None:
        """Return both parts of a case, or none if its best answer is known.

        Raises:
            ArithmeticError: If rounding errors leave the answer open.

        References:
            [EQ-OPT-INT-001].

        """
        broken = _broken(table, x, self.program.whole)
        if broken:
            return self.promising(table, x, here, broken[:most])
        whole = self.program.whole
        if self.mixed:
            # The other unknowns are found again for the rounded ones.
            fixed = table.copy()
            for j in whole:
                fixed.low[j] = fixed.high[j] = float(round(x[j]))
            self.cases += 1
            if fixed.solve() is None:
                self.tried(fixed, fixed.point())
        free = [j for j in whole if table.low[j] < table.high[j]]
        if self.mixed or not whole:
            # The other unknowns satisfy their limits up to rounding errors only.
            if self.value <= here + self.allowed + 1e-9 * (1.0 + abs(here)):
                return None
            if not free:
                return self.exactly(table)
        if not free:
            return []  # one point was left, and it has been tried
        # The rounded point is not allowed: cut off one side of it.
        j = max(free, key=lambda j: (abs(x[j] - round(x[j])), table.high[j]))
        place = min(max(x[j], table.low[j]), table.high[j])
        if place == round(place):
            place += 0.5 if place < table.high[j] else -0.5
        return [self.child(table, j, place, up) for up in (False, True)]

    @_equation("EQ-OPT-INT-001")
    @_equation("EQ-OPT-INT-002")
    def exactly(self, case: _Table) -> list[_Case | None]:
        """Solve the last linear program of a case in rational numbers.

        This is slow and only done if rounding errors leave the answer open.

        Raises:
            ArithmeticError: If the program is too large for this.

        References:
            [EQ-OPT-INT-001], [EQ-OPT-INT-002].

        """
        exact = self.program.table(case)
        if len(exact.rows) * len(exact.costs) > 10_000:
            raise ArithmeticError("the limits are too badly scaled")
        if exact.solve(exact=True) is not None:
            return []
        x = exact.point()
        self.tried(case, list(map(float, x)))
        cost = sum(Fraction(c) * v for c, v in zip(self.program.cost, x, strict=False))
        bound = float(cost)
        return [(math.nextafter(bound, -math.inf) if bound > cost else bound, case)]

    @_equation("EQ-OPT-INT-001")
    def promising(
        self,
        table: _Table,
        x: Sequence[float],
        here: float,
        broken: Sequence[int],
    ) -> list[_Case | None]:
        """Return both parts for the unknown whose division raises the bounds most.

        The first divisions of an unknown are tried, later ones are estimated.

        References:
            [EQ-OPT-INT-001].

        """
        best_score, choice = -1.0, broken[0]
        pair: list[_Case | None] = []
        for j in broken:
            down = x[j] - math.floor(x[j])
            shares = (down, 1.0 - down)
            known, cut = self.rises[j], []
            if known[0][1] >= 3 and known[1][1] >= 3:
                gains = [known[k][0] / known[k][1] * shares[k] for k in (0, 1)]
            else:
                cut = [self.child(table, j, x[j], up) for up in (False, True)]
                gains = [1e6 if c is None else max(c[0] - here, 0.0) for c in cut]
                for k, case in enumerate(cut):
                    if case is not None:
                        known[k][0] += gains[k] / shares[k]
                        known[k][1] += 1
            score = max(gains[0], 1e-6) * max(gains[1], 1e-6)
            if score > best_score:
                best_score, choice, pair = score, j, cut
            if self.cases >= self.limit:
                break
        return pair or [
            self.child(table, choice, x[choice], up) for up in (False, True)
        ]

    @_equation("EQ-OPT-INT-001")
    @_source("REF-LAND-DOIG-1960", where=None, relation="background")
    def run(self) -> tuple[str, float]:
        """Work through the cases; return the status and the bound.

        References:
            [EQ-OPT-INT-001], [REF-LAND-DOIG-1960].

        """
        first = self.solved(self.program.table())
        waiting = [] if first is None else [(first[0], 0, first[1])]
        dropped, order = math.inf, 0
        while waiting and self.cases < self.limit:
            here, _, table = heapq.heappop(waiting)
            # Follow the better case at once until nothing is left of it.
            while True:
                x = table.point()
                if here < self.value - self.allowed:
                    self.tried(table, x)
                nearly = here + 1e-12 * (1.0 + abs(here))
                if nearly >= self.value - self.allowed:
                    dropped = min(dropped, here)
                    break
                if self.cases >= self.limit:
                    order += 1
                    heapq.heappush(waiting, (here, order, table))
                    break
                pair = self.parts(table, x, here, 6 if len(waiting) < 40 else 12)
                if pair is None:
                    dropped = min(dropped, here)
                    break
                kept = sorted((c for c in pair if c is not None), key=lambda c: c[0])
                if not kept:
                    break
                for bound, other in kept[1:]:
                    order += 1
                    heapq.heappush(waiting, (max(bound, here), order, other))
                here, table = max(kept[0][0], here), kept[0][1]
            while waiting and waiting[0][0] >= self.value - self.allowed:
                dropped = min(dropped, heapq.heappop(waiting)[0])
        if not waiting and not self.best:
            return "infeasible", math.inf
        bound = min(dropped, self.value, *(w[0] for w in waiting))
        return "limit" if waiting else "optimal", bound


@_equation("EQ-OPT-INT-001")
@_equation("EQ-OPT-INT-002")
@_source("REF-LAND-DOIG-1960", where=None, relation="background")
@_scientific_method(
    "uncertis.solve_integer_program", operation="numerics.optimize.integer_program"
)
def solve_integer_program(
    cost: Sequence[float],
    *,
    bounds: Sequence[tuple[float, float]],
    whole: Sequence[int] | None = None,
    less: tuple[Rows, Sequence[float]] = ((), ()),
    equal: tuple[Rows, Sequence[float]] = ((), ()),
    gap: float = 0.0,
    max_cases: int = 100_000,
) -> IntegerSolution:
    """Minimize a linear cost over whole numbers.

    Args:
        cost: The cost of one unit of every unknown.
        bounds: Lowest and highest value of every unknown.
        whole: Numbers of the unknowns that must be whole, all if missing.
        less: Rows ``A`` and right-hand sides ``b`` of the limits ``A x <= b``.
        equal: Rows and right-hand sides of equations.
        gap: Allowed distance of the answer from the best one.
        max_cases: Largest number of linear programs.

    Raises:
        ArithmeticError: If some unknowns need not be whole and rounding errors leave
            open whether a case is empty or a point is allowed. This happens for limits
            with numbers of very different size only.
        ValueError: If sizes do not fit or a number is not finite.

    Equation:
        [EQ-OPT-INT-001].

    References:
        [EQ-OPT-INT-001], [EQ-OPT-INT-002], [REF-LAND-DOIG-1960].

    """
    names = range(len(cost)) if whole is None else whole
    program = _Program(cost, less, equal, bounds, names)
    allowed = non_negative_real(gap, "gap")
    if allowed:
        # In the unit of the cost; what is too large for a number allows everything.
        far = _exponent(allowed) - program.price > 1000
        allowed = math.inf if far else math.ldexp(allowed, -program.price)
    search = _Search(program, allowed, integer_at_least(max_cases, "max_cases"))
    if any(a > b for a, b in zip(program.low, program.high, strict=True)):
        return IntegerSolution("infeasible", (), math.inf, math.inf, 0)
    status, bound = search.run()
    return IntegerSolution(
        status,
        tuple(map(math.ldexp, search.best, program.units)) if search.best else (),
        math.ldexp(search.value, program.price),
        math.ldexp(bound, program.price),
        search.cases,
    )
