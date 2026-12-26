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
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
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

    rows: list[list[float]]
    costs: list[float]
    basis: list[int]
    values: list[float]
    low: list[float]
    high: list[float]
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
    def solve(self, limit: int = 20_000) -> int | None:
        """Repair all violated bounds.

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
        for step in range(limit):
            place, worst = -1, 1e-9
            for i, j in enumerate(self.basis):
                size = 1.0 + abs(self.values[i])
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
            least = 1e-9 * (1.0 + abs(self.values[place]))
            for j, entry in enumerate(row):
                # What counts is how far the unknown can move the row.
                if inside[j] or abs(entry) * (self.high[j] - self.low[j]) <= least:
                    continue
                helps = (entry > 0.0) == (self.at_high[j] == rising)
                if not helps:
                    continue
                ratio = abs(self.costs[j] / entry)
                if ratio < best - 1e-12 or (
                    ratio <= best + 1e-12 and abs(entry) > abs(pivot)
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


class _Program:
    """The data of an integer program.

    References:
        [EQ-OPT-INT-001].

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
        # All costs whole: then every value is a multiple of a whole number.
        every = len(self.whole) == size
        self.steps = every and all(v == int(v) for v in self.cost)

    @_equation("EQ-OPT-INT-002")
    def table(self) -> _Table:
        """Return the first table, with the slacks as its basis.

        References:
            [EQ-OPT-INT-002].

        """
        size, limits = len(self.cost), len(self.rows)
        start = _Table()
        start.low, start.high = list(self.low), list(self.high)
        start.at_high = [c < 0.0 for c in self.cost]
        start.costs = [*self.cost, *[0.0] * limits]
        start.rows = [
            [*row, *(1.0 if k == i else 0.0 for k in range(limits))]
            for i, row in enumerate(self.rows)
        ]
        start.basis = [size + i for i in range(limits)]
        x = [
            b if at else a
            for a, b, at in zip(start.low, start.high, start.at_high, strict=True)
        ]
        start.values = []
        for i, (row, right) in enumerate(zip(self.rows, self.right, strict=True)):
            start.values.append(right - math.fsum(map(mul, row, x)))
            # The largest slack that the bounds allow is a bound without influence.
            lowest = math.fsum(
                v * (a if v > 0.0 else b)
                for v, a, b in zip(row, self.low, self.high, strict=True)
            )
            start.low.append(0.0)
            most = max(right - lowest, 0.0)
            most += 1.0 + 1e-9 * (abs(right) + abs(lowest))
            start.high.append(most if i < self.count else 0.0)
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
        if self.steps and abs(total) < 1e15:
            return float(math.ceil(total))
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
            [EQ-OPT-INT-001]. A violation of 1e-9, relative, is accepted.

        """
        for v, a, b in zip(x, self.low, self.high, strict=True):
            if not a - 1e-9 * (1.0 + abs(a)) <= v <= b + 1e-9 * (1.0 + abs(b)):
                return False
        for i, (row, right) in enumerate(zip(self.rows, self.right, strict=True)):
            terms = list(map(mul, row, x))
            gap = math.fsum((*terms, -right))
            size = 1e-9 * (abs(right) + math.fsum(map(abs, terms)) + 1e-300)
            if gap > size or (i >= self.count and gap < -size):
                return False
        return True


@_equation("EQ-OPT-INT-001")
def _broken(x: Sequence[float], whole: Sequence[int]) -> list[tuple[float, int]]:
    """Return the unknowns that are not whole, the middle ones first.

    References:
        [EQ-OPT-INT-001]. No equation is evaluated.

    """
    found = []
    for j in whole:
        away = abs(x[j] - round(x[j]))
        if away > 1e-7:
            found.append((-away, j))
    return sorted(found)


@_equation("EQ-OPT-INT-001")
@_equation("EQ-OPT-INT-002")
@_source("REF-LAND-DOIG-1960", where=None, relation="background")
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
        ArithmeticError: If rounding errors leave open whether a case is empty or a
            point is allowed. This happens for limits with numbers of very different
            size only.
        ValueError: If sizes do not fit or a number is not finite.

    Equation:
        [EQ-OPT-INT-001].

    References:
        [EQ-OPT-INT-001], [EQ-OPT-INT-002], [REF-LAND-DOIG-1960].

    """
    names = range(len(cost)) if whole is None else whole
    program = _Program(cost, less, equal, bounds, names)
    allowed = non_negative_real(gap, "gap")
    limit = integer_at_least(max_cases, "max_cases")
    size = len(program.cost)
    if any(a > b for a, b in zip(program.low, program.high, strict=True)):
        return IntegerSolution("infeasible", (), math.inf, math.inf, 0)
    cases, order = 1, 0
    best: tuple[float, ...] = ()
    value = math.inf
    # How much the bound rises per unit when an unknown is pushed down or up.
    rises = [[[0.0, 0], [0.0, 0]] for _ in range(size)]

    @_equation("EQ-OPT-INT-001")
    def tried(x: Sequence[float]) -> None:
        """Keep a point if it is allowed and better than the best one.

        References:
            [EQ-OPT-INT-001].

        """
        nonlocal best, value
        point = list(x[:size])
        for j in program.whole:
            point[j] = float(round(point[j]))
        total = math.fsum(map(mul, program.cost, point))
        if total < value and program.allowed(point):
            best, value = tuple(v + 0.0 for v in point), total

    @_equation("EQ-OPT-INT-001")
    def child(parent: _Table, j: int, up: bool) -> tuple[float, _Table] | None:
        """Return bound and table of a case, or none if it is empty.

        References:
            [EQ-OPT-INT-001].

        """
        nonlocal cases
        table = parent.copy()
        x = parent.values[parent.basis.index(j)]
        if up:
            table.low[j] = float(math.ceil(x))
        else:
            table.high[j] = float(math.floor(x))
        cases += 1
        return None if nothing_left(table) else (program.bound(table), table)

    @_equation("EQ-OPT-INT-001")
    def nothing_left(table: _Table) -> bool:
        """Solve the linear program of a case and return whether it is empty.

        Raises:
            ArithmeticError: If the case seems to be empty and the proof fails.

        References:
            [EQ-OPT-INT-001].

        """
        place = table.solve()
        if place is not None and not program.empty(table, place):
            raise ArithmeticError("the limits are too badly scaled")
        return place is not None

    root = program.table()
    if nothing_left(root):
        return IntegerSolution("infeasible", (), math.inf, math.inf, cases)
    waiting: list[tuple[float, int, _Table]] = [(program.bound(root), 0, root)]
    lowest = waiting[0][0]
    dropped = math.inf
    while waiting:
        lowest, _, table = heapq.heappop(waiting)
        here = lowest
        # Follow the better case at once until nothing is left of it.
        while True:
            if here >= value - allowed:
                dropped = min(dropped, here)
                break
            x = table.point()
            broken = _broken(x, program.whole)
            tried(x)
            if not broken:
                if program.whole and len(program.whole) < size and here < value:
                    # The other unknowns are found again for the rounded ones.
                    fixed = table.copy()
                    for j in program.whole:
                        fixed.low[j] = fixed.high[j] = float(round(x[j]))
                    cases += 1
                    if fixed.solve() is None:
                        tried(fixed.point())
                if value > here + 1e-6 * (1.0 + abs(here)) + allowed:
                    raise ArithmeticError("the limits are too badly scaled")
                dropped = min(dropped, here)
                break
            if cases >= limit:
                order += 1
                heapq.heappush(waiting, (here, order, table))
                lowest = min(waiting[0][0], here)
                break
            best_score, choice = -1.0, broken[0][1]
            pair: list[tuple[float, _Table] | None] = [None, None]
            for _, j in broken[:6] if len(waiting) < 40 else broken[:12]:
                known = all(rises[j][k][1] >= 3 for k in (0, 1))
                down = x[j] - math.floor(x[j])
                shares = (down, 1.0 - down)
                if known:
                    gains = [
                        rises[j][k][0] / rises[j][k][1] * shares[k] for k in (0, 1)
                    ]
                    cut: list[tuple[float, _Table] | None] = [None, None]
                    fresh = False
                else:
                    cut = [child(table, j, bool(k)) for k in (0, 1)]
                    fresh = True
                    gains = []
                    for k, case in enumerate(cut):
                        gain = 1e6 if case is None else max(case[0] - here, 0.0)
                        gains.append(gain)
                        if case is not None:
                            rises[j][k][0] += gain / shares[k]
                            rises[j][k][1] += 1
                score = max(gains[0], 1e-6) * max(gains[1], 1e-6)
                if score > best_score:
                    best_score, choice = score, j
                    pair = cut if fresh else [None, None]
                    chosen_fresh = fresh
                if cases >= limit:
                    break
            if not chosen_fresh:
                pair = [child(table, choice, bool(k)) for k in (0, 1)]
            kept = sorted(
                (case for case in pair if case is not None), key=lambda c: c[0]
            )
            if not kept:
                break
            for bound, other in kept[1:]:
                order += 1
                heapq.heappush(waiting, (max(bound, here), order, other))
            here, table = max(kept[0][0], here), kept[0][1]
        if cases >= limit:
            break
        while waiting and waiting[0][0] >= value - allowed:
            dropped = min(dropped, heapq.heappop(waiting)[0])
    if waiting:
        bound = min(min(w[0] for w in waiting), dropped, value)
        return IntegerSolution("limit", best, value, bound, cases)
    if not best:
        return IntegerSolution("infeasible", (), math.inf, math.inf, cases)
    return IntegerSolution("optimal", best, value, min(dropped, value), cases)
