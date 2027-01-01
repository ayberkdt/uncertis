"""Geometric programs: designs whose costs and limits are sums of products of powers.

The volume of a beam, the pressure drop of a pipe, the drag of a wing, the time constant
of a circuit: many formulas of a first design are sums of products of powers of positive
quantities, with positive factors. Such a sum is called a posynomial. To minimize one
while others stay below a limit looks nonlinear, but in the logarithms of the quantities
the problem is convex ([EQ-OPT-GP-001]). The best design is therefore the best one
everywhere and not only near the start, and a second problem gives a bound that shows
it.

The multipliers have a plain meaning: if a limit is loosened by one percent, the best
value falls by as many percent as the multiplier says ([EQ-OPT-GP-002]). If no design
satisfies all limits, the multipliers name the limits that contradict each other.

Main entry points:
    ``positive_variables``: the quantities of a design; formulas are written with the
        usual operators, limits with ``<=``.
    ``minimize_posynomial``: the best design.
    ``solve_geometric``: the same with matrices, for other parts of the library.

Assumptions:
    All quantities are positive and all factors of the products too. A difference is no
    posynomial; often it can be moved to the other side of a limit.

Common pitfalls:
    - A limit has a posynomial on the smaller side and a single product on the larger
      one. ``x + y >= 1`` is not of this kind.
    - A quantity that wants to go to zero or infinity stops at a factor of ``1e108``;
      the status is then ``"unbounded"``.

Guide: docs/foundations/geometric-programs.md

References:
    [EQ-OPT-GP-001], [EQ-OPT-GP-002], [REF-BOYD-ETAL-2007], [REF-CHIANG-BOYD-2004].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.numerics.linalg import cholesky, cholesky_solve, cholesky_solve_many

__all__ = [
    "GeometricSolution",
    "OptimalDesign",
    "Posynomial",
    "PosynomialLimit",
    "minimize_posynomial",
    "positive_variables",
    "solve_geometric",
]

Vector = tuple[float, ...]
Exponents = tuple[tuple[int, float], ...]
#: A product of powers in logarithms: the logarithm of its factor and its exponents.
Term = tuple[float, Exponents]
#: Largest change of a logarithm: quantities stay within a factor of 1e108.
_REACH = 250.0


@dataclass(frozen=True, slots=True)
class GeometricSolution:
    """Outcome of a geometric program in logarithms.

    Attributes:
        status: ``"optimal"``, ``"infeasible"``, ``"unbounded"`` or ``"stalled"``. The
            last one means that the tolerance was not reached, for example because the
            limits can only just be satisfied.
        logs: Logarithms of the quantities.
        value: Value of the linear objective.
        multipliers: One number for every limit; for an infeasible problem the weights
            of the limits that contradict each other.
        shares: For every limit the share of each of its products in its value.
        balance: Multipliers of the equations.
        gap: Difference of the value and of the bound of the second problem.
        residual: Largest error in the equations of the optimum.
        iterations: Number of steps.

    References:
        [EQ-OPT-GP-001], [EQ-OPT-GP-002].

    """

    status: str
    logs: Vector
    value: float
    multipliers: Vector
    shares: tuple[Vector, ...]
    balance: Vector
    gap: float
    residual: float
    iterations: int


class _Program:
    """Sums of exponentials of linear functions, and their first two derivatives.

    References:
        [EQ-OPT-GP-001].

    """

    @_equation("EQ-OPT-GP-001")
    def __init__(self, size: int, limits: Sequence[Sequence[Term]]) -> None:
        """Store the products of every limit.

        References:
            [EQ-OPT-GP-001].

        """
        self.size, self.limits = size, limits

    @_equation("EQ-OPT-GP-001")
    def values(self, logs: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        """Return the logarithm of every sum and the shares of its products.

        References:
            [EQ-OPT-GP-001].

        """
        sums, shares = [], []
        for terms in self.limits:
            powers = [
                factor + math.fsum(e * logs[i] for i, e in exponents)
                for factor, exponents in terms
            ]
            top = max(powers)
            weights = [math.exp(p - top) for p in powers]
            total = math.fsum(weights)
            sums.append(top + math.log(total))
            shares.append([w / total for w in weights])
        return sums, shares

    @_equation("EQ-OPT-GP-001")
    def slopes(self, shares: Sequence[Sequence[float]]) -> list[list[float]]:
        """Return the derivatives, one row for every quantity.

        References:
            [EQ-OPT-GP-001].

        """
        rows = [[0.0] * len(self.limits) for _ in range(self.size)]
        for j, (terms, weights) in enumerate(zip(self.limits, shares, strict=True)):
            parts: dict[int, list[float]] = {}
            for (_, exponents), w in zip(terms, weights, strict=True):
                for i, e in exponents:
                    parts.setdefault(i, []).append(w * e)
            for i, values in parts.items():
                rows[i][j] = values[0] if len(values) == 1 else math.fsum(values)
        return rows

    @_equation("EQ-OPT-GP-001")
    def curvature(
        self, shares: Sequence[Sequence[float]], multipliers: Sequence[float]
    ) -> list[list[float]]:
        """Return the weighted sum of the squares of the exponents of all products.

        References:
            [EQ-OPT-GP-001].

        """
        matrix = [[0.0] * self.size for _ in range(self.size)]
        for terms, weights, y in zip(self.limits, shares, multipliers, strict=True):
            for (_, exponents), w in zip(terms, weights, strict=True):
                weight = w * y
                for i, e in exponents:
                    row, scaled = matrix[i], weight * e
                    for k, f in exponents:
                        if k <= i:
                            row[k] += scaled * f
        return matrix


@_equation("EQ-OPT-GP-001")
def _newton_step(
    matrix: list[list[float]],
    right: Sequence[float],
    equations: Sequence[Vector],
    missing: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Return the step of the logarithms and of the multipliers of the equations.

    Directions along which nothing changes make the matrix singular; a very small
    multiple of its largest entry is then added.

    References:
        [EQ-OPT-GP-001].

    """
    top = max((matrix[i][i] for i in range(len(matrix))), default=1.0) or 1.0
    shift = 0.0
    while True:
        try:
            factor = cholesky(
                tuple(
                    (*row[:i], row[i] + shift, *row[i + 1 :])
                    for i, row in enumerate(matrix)
                )
            )
            break
        except ValueError:
            shift = max(10.0 * shift, 1e-16 * top)
            if not shift < 1e6 * top:
                raise ArithmeticError("the Newton equations are singular") from None
    step = list(cholesky_solve(factor, tuple(right)))
    if not equations:
        return step, []
    columns = cholesky_solve_many(factor, equations)
    small = tuple(tuple(math.fsum(map(mul, a, c)) for c in columns) for a in equations)
    wanted = tuple(
        math.fsum(map(mul, a, step)) - m
        for a, m in zip(equations, missing, strict=True)
    )
    extra = cholesky_solve(cholesky(small), wanted)
    for value, column in zip(extra, columns, strict=True):
        step = [s - value * c for s, c in zip(step, column, strict=True)]
    return step, list(extra)


class _Path:
    """The central path of a program: logarithms ``u`` and multipliers ``y`` together.

    All limits hold with room to spare at every step; ``z`` is that room. Every
    logarithm stays in an interval, so that the path exists even when nothing fixes a
    quantity.

    References:
        [EQ-OPT-GP-001], [EQ-OPT-GP-002], [REF-BOYD-ETAL-2007].

    """

    @_equation("EQ-OPT-GP-001")
    def __init__(
        self,
        program: _Program,
        cost: Sequence[float],
        equations: Sequence[Vector],
        levels: Sequence[float],
        start: Sequence[float],
        free: int | None = None,
    ) -> None:
        """Start at logarithms that satisfy the equations and lie inside the limits.

        References:
            [EQ-OPT-GP-001].

        """
        self.program, self.cost = program, cost
        self.equations, self.levels = equations, levels
        reach = [math.inf if i == free else _REACH for i in range(program.size)]
        self.low = [u - r for u, r in zip(start, reach, strict=True)]
        self.high = [u + r for u, r in zip(start, reach, strict=True)]
        self.u = list(map(float, start))
        self.sums, self.shares = program.values(self.u)
        self.goal = 1.0 / max(len(self.sums), 1)
        self.z = [-g for g in self.sums]
        self.y = [min(self.goal / z, 1e3) for z in self.z]
        self.v = [0.0] * len(equations)
        self.p = [self.goal / r for r in reach]
        self.q = list(self.p)
        self.slopes = program.slopes(self.shares)
        self._measure()
        self.recent = [self.error()]

    @_equation("EQ-OPT-GP-001")
    def _measure(self) -> None:
        """Store the errors in the equations of the optimum.

        References:
            [EQ-OPT-GP-001].

        """
        self.left = [
            math.fsum(
                [c, *map(mul, row, self.y), q, -p]
                + [a[i] * v for a, v in zip(self.equations, self.v, strict=True)]
            )
            for i, (c, row, p, q) in enumerate(
                zip(self.cost, self.slopes, self.p, self.q, strict=True)
            )
        ]
        self.off = [
            math.fsum(map(mul, a, self.u)) - b
            for a, b in zip(self.equations, self.levels, strict=True)
        ]
        self.residual = max(map(abs, [0.0, *self.left, *self.off]))

    @_equation("EQ-OPT-GP-001")
    def error(self) -> float:
        """Return the largest error, that of the products of the pairs included.

        References:
            [EQ-OPT-GP-001].

        """
        pairs = [y * z for y, z in zip(self.y, self.z, strict=True)]
        for u, low, high, p, q in zip(
            self.u, self.low, self.high, self.p, self.q, strict=True
        ):
            if p > 0.0:
                pairs += [p * (u - low), q * (high - u)]
        return max(self.residual, *(abs(x - self.goal) for x in pairs))

    @_equation("EQ-OPT-GP-001")
    def step(self) -> float:
        """Take one step of Newton's method with a line search and return its length.

        The error may grow for a few steps, because a valley that bends would otherwise
        force very short ones.

        Raises:
            ArithmeticError: If the equations of the step are singular.

        References:
            [EQ-OPT-GP-001].

        """
        goal, slopes = self.goal, self.slopes
        matrix = self.program.curvature(self.shares, self.y)
        bend = [y / z - y for y, z in zip(self.y, self.z, strict=True)]
        push = [goal / z - y for y, z in zip(self.y, self.z, strict=True)]
        right = []
        for i, row in enumerate(slopes):
            scaled = list(map(mul, row, bend))
            line = matrix[i]
            if any(scaled):
                for k in range(i + 1):
                    line[k] += math.fsum(map(mul, scaled, slopes[k]))
            pushed = -self.left[i] - math.fsum(map(mul, row, push))
            if self.p[i] > 0.0:
                below, above = self.u[i] - self.low[i], self.high[i] - self.u[i]
                line[i] += self.p[i] / below + self.q[i] / above
                pushed += goal / below - self.p[i] - goal / above + self.q[i]
            right.append(pushed)
        du, dv = _newton_step(matrix, right, self.equations, [-r for r in self.off])
        columns = zip(*slopes, strict=True)
        along = [math.fsum(map(mul, column, du)) for column in columns]
        dy = [
            (goal - y * z + y * a) / z
            for y, z, a in zip(self.y, self.z, along, strict=True)
        ]
        dp, dq = [0.0] * len(du), [0.0] * len(du)
        length = min(1.0, 5.0 / max(max(map(abs, du), default=0.0), 1e-300))
        for i, d in enumerate(du):
            if self.p[i] > 0.0:
                below, above = self.u[i] - self.low[i], self.high[i] - self.u[i]
                dp[i] = (goal - self.p[i] * (below + d)) / below
                dq[i] = (goal - self.q[i] * (above - d)) / above
                length = min(length, _room(below, d), _room(above, -d))
        for values, changes in ((self.y, dy), (self.p, dp), (self.q, dq)):
            for value, d in zip(values, changes, strict=True):
                length = min(length, _room(value, d))
        before = max(self.recent[-6:])
        old, room = (self.u, self.v, self.y, self.p, self.q), self.z
        while True:
            self.u, self.v, self.y, self.p, self.q = (
                [x + length * d for x, d in zip(values, changes, strict=True)]
                for values, changes in zip(old, (du, dv, dy, dp, dq), strict=True)
            )
            self.sums, self.shares = self.program.values(self.u)
            self.z = [-g for g in self.sums]
            if any(z < 0.01 * z0 for z, z0 in zip(self.z, room, strict=True)):
                if length < 1e-12:
                    raise ArithmeticError("no step stays inside the limits")
                length *= 0.6
                continue
            self.slopes = self.program.slopes(self.shares)
            self._measure()
            now = self.error()
            if now <= (1.0 - 1e-4 * length) * before + 1e-13 or length < 1e-8:
                self.recent.append(now)
                return length
            length *= 0.5

    @_equation("EQ-OPT-GP-002")
    def bound(self) -> float:
        """Return a value that the objective cannot fall below.

        It is the value of the second problem. Errors that are left in its equations
        are moved to the multipliers of the intervals of the logarithms, so that the
        equations hold exactly, and rounding errors are subtracted.

        References:
            [EQ-OPT-GP-002].

        """
        parts = [-b * v for b, v in zip(self.levels, self.v, strict=True)]
        for terms, shares, y in zip(
            self.program.limits, self.shares, self.y, strict=True
        ):
            parts += [
                -y * share * (math.log(share) - factor)
                for (factor, _), share in zip(terms, shares, strict=True)
                if share > 0.0
            ]
        doubt = 0.0
        for i, (low, high, p, q, left) in enumerate(
            zip(self.low, self.high, self.p, self.q, self.left, strict=True)
        ):
            if p > 0.0:
                p, q = p + max(left, 0.0), q + max(-left, 0.0)
                parts += [p * low, -q * high]
                sizes = [self.cost[i], p, q, *map(mul, self.slopes[i], self.y)]
                sizes += [a[i] * v for a, v in zip(self.equations, self.v, strict=True)]
                doubt += math.fsum(map(abs, sizes)) * max(abs(low), abs(high))
        doubt += math.fsum(map(abs, parts))
        return math.fsum(parts) - 9e-16 * doubt


@_equation("EQ-OPT-GP-001")
def _room(value: float, change: float) -> float:
    """Return the length of a step that keeps a positive number positive.

    References:
        [EQ-OPT-GP-001].

    """
    return -0.99 * value / change if change < -0.99 * value else 1.0


@_equation("EQ-OPT-GP-001")
@_equation("EQ-OPT-GP-002")
@_source("REF-BOYD-ETAL-2007", where=None, relation="background")
def _follow(
    path: _Path,
    tolerance: float,
    max_iterations: int,
    enough: float | None = None,
) -> GeometricSolution:
    """Follow the central path until the bounds of the value meet.

    ``enough`` ends the search as soon as the value falls below it.

    References:
        [EQ-OPT-GP-001], [EQ-OPT-GP-002], [REF-BOYD-ETAL-2007].

    """
    last = 0.25 * tolerance / (len(path.y) + 2 * len(path.u) + 1)
    status, rest, count = "stalled", 0, 0
    value = math.fsum(map(mul, path.cost, path.u))
    for steps in range(1, max_iterations + 1):
        try:
            length = path.step()
        except (ArithmeticError, ValueError):
            break
        count = steps
        value = math.fsum(map(mul, path.cost, path.u))
        if enough is not None and value < enough and max(path.sums) < 0.0:
            status = "optimal"
            break
        if path.error() < max(0.3 * path.goal, 1e-12):
            if path.goal <= last:
                rest += 1
                if rest == 2:
                    status = "optimal"
                    break
            path.goal = max((0.1 if length > 0.9 else 0.4) * path.goal, last)
    if status == "optimal" and enough is None and max(*path.p, *path.q) > 1e-7:
        status = "unbounded"
    return GeometricSolution(
        status,
        tuple(path.u),
        value,
        tuple(path.y),
        tuple(map(tuple, path.shares)),
        tuple(path.v),
        value - path.bound(),
        path.residual,
        count,
    )


@_equation("EQ-OPT-GP-001")
def _on_the_equations(
    rows: Sequence[Vector], levels: Sequence[float], size: int
) -> list[float]:
    """Return the shortest vector that satisfies the equations.

    References:
        [EQ-OPT-GP-001].

    """
    begin = [0.0] * size
    if rows:
        square = tuple(tuple(math.fsum(map(mul, a, b)) for b in rows) for a in rows)
        dependent = "the equations must be independent"
        try:
            factor = cholesky(square)
        except ValueError:
            raise ValueError(dependent) from None
        for i, line in enumerate(factor):
            if line[i] ** 2 <= 1e-12 * square[i][i]:
                raise ValueError(dependent)
        weights = cholesky_solve(factor, tuple(map(float, levels)))
        for value, row in zip(weights, rows, strict=True):
            begin = [b + value * v for b, v in zip(begin, row, strict=True)]
    return begin


@_equation("EQ-OPT-GP-001")
@_equation("EQ-OPT-GP-002")
@_source("REF-BOYD-ETAL-2007", where=None, relation="background")
@_source("REF-CHIANG-BOYD-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.solve_geometric", operation="numerics.optimize.geometric_program"
)
def solve_geometric(
    cost: Sequence[float],
    limits: Sequence[Sequence[Term]],
    *,
    equations: Sequence[Sequence[float]] = (),
    levels: Sequence[float] = (),
    start: Sequence[float] | None = None,
    tolerance: float = 1e-9,
    max_iterations: int = 300,
) -> GeometricSolution:
    """Minimize a linear function of logarithms while sums of products stay below one.

    The problem is ``min c'u`` subject to ``sum_k exp(b_k + a_k'u) <= 1`` for every
    limit and ``E u = e``.

    Args:
        cost: The vector ``c``.
        limits: For every limit its products, each as ``(b, ((index, exponent), ...))``.
        equations: Rows of ``E``.
        levels: The vector ``e``.
        start: Logarithms at which all limits are satisfied with room to spare and all
            equations hold. Without it such a point is searched first.
        tolerance: Wanted difference between the value and its bound.
        max_iterations: Largest number of steps.

    Raises:
        ValueError: If the sizes do not fit or a number is not finite.

    Equation:
        [EQ-OPT-GP-001], [EQ-OPT-GP-002].

    References:
        [EQ-OPT-GP-001], [EQ-OPT-GP-002], [REF-BOYD-ETAL-2007],
        [REF-CHIANG-BOYD-2004].

    """
    c = tuple(map(float, cost))
    finite_entries((c, tuple(levels)), "the cost and the levels")
    positive_real(tolerance, "the tolerance")
    integer_at_least(max_iterations, "max_iterations")
    size = len(c)
    parts = [[(float(b), tuple(a)) for b, a in terms] for terms in limits]
    for terms in parts:
        if not terms:
            raise ValueError("a limit needs at least one product")
        for factor, exponents in terms:
            finite_entries((factor, [e for _, e in exponents]), "a product")
            if any(not 0 <= i < size for i, _ in exponents):
                raise ValueError("a product contains an unknown quantity")
    rows = [tuple(map(float, row)) for row in equations]
    finite_entries(rows, "the equations")
    if len(rows) != len(levels) or any(len(row) != size for row in rows):
        raise ValueError("the equations must fit to the quantities and levels")
    program = _Program(size, parts)
    if start is not None:
        begin = list(map(float, start))
        if len(begin) != size or max(program.values(begin)[0], default=-1.0) >= 0.0:
            raise ValueError("the start must satisfy all limits with room to spare")
    else:
        begin = _on_the_equations(rows, levels, size)
        worst = max(program.values(begin)[0], default=-1.0)
        if worst >= -1e-3:
            # All sums may be larger by the same factor, which is made small.
            wide = _Program(
                size + 1, [[(b, (*a, (size, -1.0))) for b, a in t] for t in parts]
            )
            path = _Path(
                wide,
                [0.0] * size + [1.0],
                [(*row, 0.0) for row in rows],
                levels,
                [*begin, max(worst, 0.0) + 1.0],
                free=size,
            )
            found = _follow(path, 1e-9, max_iterations, enough=-0.05)
            if found.logs[-1] >= -1e-9:
                # Errors in the equations move the bound by at most this much.
                doubt = 2.0 * _REACH * (size + 1) * found.residual
                proved = found.value - found.gap > doubt
                if proved:
                    return replace(
                        found, status="infeasible", logs=found.logs[:-1], value=math.inf
                    )
                # The limits can only just be satisfied, so nothing bounds the value.
                return replace(
                    found,
                    status="stalled",
                    logs=found.logs[:-1],
                    value=math.fsum(map(mul, c, found.logs)),
                    gap=math.inf,
                )
            begin = list(found.logs[:-1])
    path = _Path(program, c, rows, levels, begin)
    return _follow(path, tolerance, max_iterations)


@dataclass(frozen=True, slots=True, eq=False)
class Posynomial:
    """A sum of products of powers of positive quantities.

    Sums, products, quotients by a single product and powers are written with the usual
    operators; ``<=`` and ``>=`` give a :class:`PosynomialLimit`.

    Attributes:
        terms: The products: exponents by name, and the factor.

    References:
        [EQ-OPT-GP-001].

    """

    terms: tuple[tuple[tuple[tuple[str, float], ...], float], ...]

    @classmethod
    @_equation("EQ-OPT-GP-001")
    def _of(cls, value: object) -> Posynomial:
        """Return a posynomial, also for a positive number.

        References:
            [EQ-OPT-GP-001].

        """
        if isinstance(value, Posynomial):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return cls((((), positive_real(value, "a factor of a posynomial")),))
        raise TypeError("a posynomial consists of positive numbers and quantities")

    @classmethod
    @_equation("EQ-OPT-GP-001")
    def _gathered(
        cls, terms: Sequence[tuple[Mapping[str, float], float]]
    ) -> Posynomial:
        """Return the sum of products, equal ones put together.

        References:
            [EQ-OPT-GP-001].

        """
        found: dict[tuple[tuple[str, float], ...], float] = {}
        for exponents, factor in terms:
            key = tuple(sorted((n, e) for n, e in exponents.items() if e != 0.0))
            found[key] = found.get(key, 0.0) + factor
        return cls(tuple(found.items()))

    @property
    @_equation("EQ-OPT-GP-001")
    def single(self) -> bool:
        """Return whether this is one product.

        References:
            [EQ-OPT-GP-001].

        """
        return len(self.terms) == 1

    @_equation("EQ-OPT-GP-001")
    def __add__(self, other: object) -> Posynomial:
        """Return the sum; zero may be added, so that ``sum`` works.

        References:
            [EQ-OPT-GP-001].

        """
        if isinstance(other, (int, float)) and other == 0:
            return self
        both = (*self.terms, *self._of(other).terms)
        return self._gathered([(dict(e), c) for e, c in both])

    __radd__ = __add__

    @_equation("EQ-OPT-GP-001")
    def __mul__(self, other: object) -> Posynomial:
        """Return the product.

        References:
            [EQ-OPT-GP-001].

        """
        found = []
        for first, a in self.terms:
            for second, b in self._of(other).terms:
                exponents = dict(first)
                for name, e in second:
                    exponents[name] = exponents.get(name, 0.0) + e
                found.append((exponents, a * b))
        return self._gathered(found)

    __rmul__ = __mul__

    @_equation("EQ-OPT-GP-001")
    def __pow__(self, exponent: float) -> Posynomial:
        """Return a power: any one of a product, a whole positive one of a sum.

        References:
            [EQ-OPT-GP-001].

        """
        if self.single:
            exponents, factor = self.terms[0]
            return self._gathered(
                [({n: e * exponent for n, e in exponents}, factor**exponent)]
            )
        if exponent != int(exponent) or exponent < 1:
            raise ValueError("a sum has only whole positive powers")
        result = self
        for _ in range(int(exponent) - 1):
            result = result * self
        return result

    @_equation("EQ-OPT-GP-001")
    def __truediv__(self, other: object) -> Posynomial:
        """Return the quotient by a single product.

        References:
            [EQ-OPT-GP-001].

        """
        below = self._of(other)
        if not below.single:
            raise ValueError("a posynomial can only be divided by a single product")
        return self * below**-1.0

    @_equation("EQ-OPT-GP-001")
    def __rtruediv__(self, other: object) -> Posynomial:
        """Return a number divided by this product.

        References:
            [EQ-OPT-GP-001].

        """
        return self._of(other) / self

    @_equation("EQ-OPT-GP-001")
    def __le__(self, other: object) -> PosynomialLimit:
        """Return the limit ``self <= other``; ``other`` is a single product.

        References:
            [EQ-OPT-GP-001].

        """
        return PosynomialLimit(self / self._of(other), equal=False)

    @_equation("EQ-OPT-GP-001")
    def __ge__(self, other: object) -> PosynomialLimit:
        """Return the limit ``other <= self``; ``self`` is a single product.

        References:
            [EQ-OPT-GP-001].

        """
        return PosynomialLimit(self._of(other) / self, equal=False)

    @_equation("EQ-OPT-GP-001")
    def equals(self, other: object) -> PosynomialLimit:
        """Return the condition that two single products are equal.

        Raises:
            ValueError: If one side is a sum.

        References:
            [EQ-OPT-GP-001].

        """
        ratio = self / self._of(other)
        if not ratio.single:
            raise ValueError("only single products can be set equal")
        return PosynomialLimit(ratio, equal=True)

    @_equation("EQ-OPT-GP-001")
    def at(self, values: Mapping[str, float]) -> float:
        """Return the value for given quantities.

        References:
            [EQ-OPT-GP-001].

        """
        return math.fsum(
            factor * math.prod(values[name] ** e for name, e in exponents)
            for exponents, factor in self.terms
        )


@dataclass(frozen=True, slots=True, eq=False)
class PosynomialLimit:
    """A posynomial that must not exceed one, or a product that must be one.

    Attributes:
        ratio: The posynomial divided by its limit.
        equal: Whether the value one is required.

    References:
        [EQ-OPT-GP-001].

    """

    ratio: Posynomial
    equal: bool


@_equation("EQ-OPT-GP-001")
@_scientific_method(
    "uncertis.positive_variables", operation="numerics.optimize.design_variables"
)
def positive_variables(*names: str) -> tuple[Posynomial, ...]:
    """Return positive quantities for the formulas of a design.

    Raises:
        ValueError: If a name is empty or occurs twice.

    References:
        [EQ-OPT-GP-001].

    """
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("every quantity needs a name of its own")
    return tuple(Posynomial(((((name, 1.0),), 1.0),)) for name in names)


@dataclass(frozen=True, slots=True)
class OptimalDesign:
    """The best design of a geometric program.

    Attributes:
        status: ``"optimal"``, ``"infeasible"``, ``"unbounded"`` or ``"stalled"``.
        values: The quantities.
        value: The smallest value of the objective.
        bound: No design has a smaller value, also if the search stalled. Zero if
            nothing better is known.
        sensitivities: By how many percent the best value falls if a limit is loosened
            by one percent, in the order of the limits. For an infeasible problem the
            weights of the limits that contradict each other; zero for the others.
        solution: The solution in logarithms.

    References:
        [EQ-OPT-GP-001], [EQ-OPT-GP-002].

    """

    status: str
    values: Mapping[str, float]
    value: float
    bound: float
    sensitivities: Vector
    solution: GeometricSolution = field(repr=False)


@_equation("EQ-OPT-GP-001")
@_equation("EQ-OPT-GP-002")
@_source("REF-BOYD-ETAL-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.minimize_posynomial", operation="numerics.optimize.geometric_program"
)
def minimize_posynomial(
    objective: Posynomial,
    limits: Sequence[PosynomialLimit],
    *,
    tolerance: float = 1e-9,
    max_iterations: int = 300,
) -> OptimalDesign:
    """Return the design with the smallest value of a posynomial.

    To maximize a single product, minimize its reciprocal.

    Args:
        objective: The posynomial.
        limits: Conditions written with ``<=``, ``>=`` or ``equals``.
        tolerance: Wanted relative difference between the value and its bound.
        max_iterations: Largest number of steps.

    Raises:
        TypeError: If an argument is not of the right kind.

    Equation:
        [EQ-OPT-GP-001], [EQ-OPT-GP-002].

    References:
        [EQ-OPT-GP-001], [EQ-OPT-GP-002], [REF-BOYD-ETAL-2007].

    """
    target = Posynomial._of(objective)
    if not all(isinstance(limit, PosynomialLimit) for limit in limits):
        raise TypeError("limits are written with <=, >= or equals")
    names = sorted(
        {
            name
            for p in (target, *(limit.ratio for limit in limits))
            for exponents, _ in p.terms
            for name, _ in exponents
        }
    )
    place = {name: i for i, name in enumerate(names)}
    level = len(names)  # The logarithm of the objective is the last quantity.

    @_equation("EQ-OPT-GP-001")
    def written(p: Posynomial) -> list[Term]:
        """Return the products with the places of their quantities.

        References:
            [EQ-OPT-GP-001].

        """
        return [
            (math.log(factor), tuple((place[n], e) for n, e in exponents))
            for exponents, factor in p.terms
        ]

    sums = [[(b, (*a, (level, -1.0))) for b, a in written(target)]]
    rows: list[list[float]] = []
    levels: list[float] = []
    kinds: list[tuple[str, int]] = []
    for limit in limits:
        terms = written(limit.ratio)
        if limit.equal:
            row = [0.0] * (level + 1)
            for i, e in terms[0][1]:
                row[i] += e
            kinds.append(("equation", len(rows)))
            rows.append(row)
            levels.append(-terms[0][0])
        else:
            kinds.append(("limit", len(sums)))
            sums.append(terms)
    found = solve_geometric(
        [0.0] * level + [1.0],
        sums,
        equations=rows,
        levels=levels,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    weights = tuple(
        found.multipliers[i] if kind == "limit" else found.balance[i]
        for kind, i in kinds
    )
    if found.status == "infeasible":
        top = max((abs(w) for w in weights), default=0.0)
        weights = tuple(w if abs(w) > 1e-6 * top else 0.0 for w in weights)
        return OptimalDesign("infeasible", {}, math.inf, math.inf, weights, found)
    values = {name: math.exp(found.logs[i]) for name, i in place.items()}
    if found.status == "unbounded":
        return OptimalDesign("unbounded", values, 0.0, 0.0, weights, found)
    return OptimalDesign(
        found.status,
        values,
        target.at(values),
        math.exp(found.value - found.gap),
        weights,
        found,
    )
