"""The largest norm of the exponentials or of the powers of a matrix.

The times 1, 2, 4, ... steps come first, up to one where the norm is below one: all
later norms are smaller than an earlier one. Then every interval between two of them is
halved until a bound of the norms inside is close to the largest norm that was found.

With ``Y(t) = exp(t A)`` and ``Y(a + s) = Y(a) Y(s)`` the norm between ``a`` and
``b = a + h`` is at most

- ``|Y(a)| G``,
- ``(|Y(a)| + |Y(b)| + h |A Y(a)| G) / 2``, by the first derivative, and
- ``max(|Y(a)|, |Y(b)|) + h^2/8 C`` by a bound ``C`` of the second derivative, which is
  ``|A^2 Y(a)| G`` or, by the same rule, ``max(|A^2 Y(a)|, |A^2 Y(b)|)`` plus
  ``h^2/8 |A^4 Y(a)| G``,

if ``G`` is a bound of the norms for all times up to ``h``. It is known, because short
times are covered first. The products are formed in the given units and in those in
which ``A`` is balanced, and the smaller one is taken. The powers obey the same rules
with ``A - 1`` in the place of ``A`` and differences in the place of derivatives, and
also with ``-A``, whose powers have the same norms.

All matrices are multiplied in balanced units, and their rounding errors are estimated.
With ``n`` rows and ``e = 8 n u |A|`` a computed matrix belongs to some ``A + E`` with
``|E| <= e``. The difference is the integral of ``Y(t - s) E Y(s)`` over ``s``. One of
both times is at least ``t/2``, so the error of ``A^k Y(t)`` is at most ``e`` times

    ``I_0 max |A^k Y| + I_k max |Y|``,

where ``I_k`` is the integral of ``|A^k Y|`` over the first half and the maxima belong
to the second half. The errors of the last products come in addition. The estimate is
part of all bounds. If ``e`` times the integral of ``|Y|`` over all times is not well
below one, the matrix ``A + E`` may not be stable, and there is no result.

References:
    [EQ-SPEC-PSEUDO-004], [REF-TREFETHEN-EMBREE-2005].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import chain, count, pairwise
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis.numerics.linalg import balance, eigenvalues_nonsymmetric, matmul
from uncertis.numerics.linalg._exponential import exponential
from uncertis.numerics.spectral._matrices import UNIT
from uncertis.numerics.spectral._norms import growth_rate, norm_bounds
from uncertis.numerics.spectral.functions import whole_power

__all__ = ["Growth", "largest_exponential", "largest_power"]

Matrix = tuple[tuple[float, ...], ...]

_MOST = 20_000


@dataclass(frozen=True, slots=True)
class Growth:
    """Bounds of the largest norm, the time where it was found and the number of times.

    References:
        [EQ-SPEC-PSEUDO-004].

    """

    lower: float
    upper: float
    time: float
    evaluations: int


@dataclass(frozen=True, slots=True)
class _Point:
    """``Y(t)`` and norms without their rounding errors.

    Args:
        rows: The matrix in balanced units.
        time: The time.
        error: Bound of the errors of the products in which it was formed.
        low: Lower bound of the norm in given units.
        high: Upper bound of the norm in given units.
        sizes: The size of ``Y``, and of ``S Y``, ``S^2 Y`` and ``S^4 Y`` for every
            slope ``S``, in balanced units.
        slopes: The same sizes without the first one in given units.

    References:
        [EQ-SPEC-PSEUDO-004].

    """

    rows: Matrix
    time: float
    error: float
    low: float
    high: float
    sizes: tuple[float, ...]
    slopes: tuple[float, ...]


@_equation("EQ-SPEC-PSEUDO-004")
def largest_exponential(rows: Sequence[Sequence[complex]], tolerance: float) -> Growth:
    """Return bounds of the largest norm of ``exp(t A)`` for ``t >= 0``.

    Raises:
        ValueError: If an eigenvalue has a real part that is not negative.
        ArithmeticError: If there is no bound within the largest number of evaluations,
            or if rounding errors hide whether the matrix is stable.

    References:
        [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

    """
    matrix = _as_real(rows)
    level, units = balance(matrix)
    if max(v.real for v in eigenvalues_nonsymmetric(level)) >= 0.0:
        raise ValueError("the matrix has an eigenvalue that is not stable")
    rate = growth_rate(matrix)
    if rate <= 0.0:
        return Growth(1.0, 1.0, 0.0, 0)

    @_equation("EQ-SPEC-PSEUDO-004")
    def flow(time: float) -> Matrix:
        """Return ``exp(t A)`` in balanced units.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        rows = tuple([tuple([time * v for v in row]) for row in level])
        return exponential(rows, checked=False)

    # The norm grows by at most a factor of e over the first step.
    first = -math.frexp(rate)[1]
    return _Search(flow, level, units, rate, tolerance).over_all_times(first)


@_equation("EQ-SPEC-PSEUDO-004")
def largest_power(rows: Sequence[Sequence[complex]], tolerance: float) -> Growth:
    """Return bounds of the largest norm of ``A^k`` for ``k = 0, 1, 2, ...``.

    Raises:
        ValueError: If an eigenvalue has a modulus of one or more.
        ArithmeticError: If there is no bound within the largest number of evaluations,
            or if rounding errors hide whether the powers decay.

    References:
        [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

    """
    level, units = balance(_as_real(rows))
    if max(map(abs, eigenvalues_nonsymmetric(level))) >= 1.0:
        raise ValueError("an eigenvalue does not lie inside the unit circle")
    given = [[complex(v) for v in row] for row in level]

    @_equation("EQ-SPEC-PSEUDO-004")
    def flow(time: float) -> Matrix:
        """Return ``A^t`` in balanced units.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        found = whole_power(given, int(time), checked=False)
        return tuple([tuple(map(_real_part, row)) for row in found])

    return _Search(flow, level, units, None, tolerance).over_all_times(0)


class _Search:
    """Bounds of the norm for all times.

    Args:
        flow: Returns the matrix after some time, in balanced units.
        matrix: ``A`` in balanced units.
        units: The diagonal of ``D``; the matrix in given units is ``D Y D^(-1)``.
        rate: Bound of the growth rate at the start, or ``None`` for whole times.
        tolerance: Wanted relative distance of the bounds.

    References:
        [EQ-SPEC-PSEUDO-004].

    """

    @_equation("EQ-SPEC-PSEUDO-004")
    def __init__(
        self,
        flow: Callable[[float], Matrix],
        matrix: Matrix,
        units: Sequence[float],
        rate: float | None,
        tolerance: float,
    ) -> None:
        """Store the matrices and form the slopes and their sizes.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        n = len(matrix)
        self.flow = flow
        self.steps: dict[int, tuple[Matrix, float, float]] = {}
        # The derivative of exp(t A), or the differences of A^t and of (-A)^t.
        self.slopes = [matrix]
        if rate is None:
            self.slopes = [_moved(matrix, -1.0), _moved(matrix, 1.0)]
        self.reach = [1.0]
        for slope in map(_size, self.slopes):
            self.reach += [slope, slope**2, slope**4]
        self.start = _moved(tuple([(0.0,) * n] * n), 1.0)
        self.rate = rate
        self.tolerance = tolerance
        self.ratios = [[x / y for y in units] for x in units]
        self.spread = math.hypot(*units) * math.hypot(*(1.0 / x for x in units))
        self.unit = 8.0 * n * UNIT
        self.change = self.unit * _size(matrix)
        self.best, self.place = 1.0, 0.0
        self.ceiling = 1.0
        self.highest = 0.0  # in balanced units
        self.within: dict[int, tuple[float, float]] = {}
        self.area = 0.0
        self.count = 0

    @_equation("EQ-SPEC-PSEUDO-004")
    def over_all_times(self, first: int) -> Growth:
        """Return the bounds; the first step takes ``2^first`` units of time.

        Raises:
            ArithmeticError: If there is no bound.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        points = [self.point(self.start, 0.0, 0.0)]
        noise = []
        integral = [0.0] * len(self.reach)  # over the first half of the times
        for last in count(first):
            time = math.ldexp(1.0, last)
            points.append(self.point(self.step(last)[0], time, 0.0))
            late = [max(v) for v in zip(*(p.sizes for p in points[-3:]), strict=True)]
            noise.append(self.noise(points, integral, late))
            self.keep_the_largest(points[-1], noise[-1])
            length = time - points[-2].time
            pair = zip(points[-2].sizes, points[-1].sizes, strict=True)
            integral = [
                v + length * max(sizes) for v, sizes in zip(integral, pair, strict=True)
            ]
            self.check(integral[0])
            if points[-1].high + noise[-1][0] <= 1.0 and points[-1].sizes[0] <= 0.5:
                break
        for k, (a, b) in enumerate(pairwise(points)):
            self.cover(a, b, first + max(k - 1, 0), noise[k])
            self.within[first + k] = self.ceiling, self.highest
        self.check(2.0 * self.area)  # with all later times
        return Growth(self.best, max(self.ceiling, self.best), self.place, self.count)

    @_equation("EQ-SPEC-PSEUDO-004")
    def noise(
        self, points: Sequence[_Point], integral: Sequence[float], late: Sequence[float]
    ) -> list[float]:
        """Return rounding errors of the norm and of the slopes in given units.

        Args:
            points: The points up to the last time.
            integral: Integrals of all sizes over the first half of the times.
            late: The largest sizes in the second half.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        most = max(p.sizes[0] for p in points)
        return [
            self.spread
            * (
                self.change * (integral[0] * largest + late[0] * whole)
                + self.unit * reach * most * late[0]
            )
            for largest, whole, reach in zip(late, integral, self.reach, strict=True)
        ]

    @_equation("EQ-SPEC-PSEUDO-004")
    def check(self, area: float) -> None:
        """Refuse a matrix that is stable only without its rounding errors.

        Args:
            area: The integral of the norms.

        Raises:
            ArithmeticError: If its product with the change is larger than one half.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        if not self.change * area <= 0.5:
            raise ArithmeticError("rounding errors hide whether the matrix is stable")

    @_equation("EQ-SPEC-PSEUDO-004")
    def step(self, exponent: int) -> tuple[Matrix, float, float]:
        """Return the matrix after ``2^k`` units of time, its norm and its size.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        if exponent not in self.steps:
            rows = self.flow(math.ldexp(1.0, exponent))
            self.steps[exponent] = rows, norm_bounds(rows)[1], _size(rows)
        return self.steps[exponent]

    @_equation("EQ-SPEC-PSEUDO-004")
    def point(self, rows: Matrix, time: float, error: float) -> _Point:
        """Return the matrix at one time with its norms.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        self.count += 1
        sizes, slopes = [_size(rows)], []
        for slope in self.slopes:
            products = [rows]
            for _ in range(4):
                products.append(matmul(slope, products[-1]))
            del products[3], products[0]
            sizes += map(_size, products)
            slopes += [_size(self.in_given_units(v)) for v in products]
        low, high = norm_bounds(self.in_given_units(rows))
        return _Point(rows, time, error, low, high, tuple(sizes), tuple(slopes))

    @_equation("EQ-SPEC-PSEUDO-004")
    def keep_the_largest(self, point: _Point, noise: Sequence[float]) -> None:
        """Keep the largest lower bound and its time.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        if point.low - noise[0] > self.best:
            self.best, self.place = point.low - noise[0], point.time

    @_equation("EQ-SPEC-PSEUDO-004")
    def in_given_units(self, rows: Matrix) -> Matrix:
        """Return ``D Y D^(-1)``.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        return tuple(
            [
                tuple(map(mul, row, ratios))
                for row, ratios in zip(rows, self.ratios, strict=True)
            ]
        )

    @_equation("EQ-SPEC-PSEUDO-004")
    def cover(self, a: _Point, b: _Point, level: int, noise: Sequence[float]) -> None:
        """Bound the norms between two times that are ``2^level`` units apart.

        Args:
            a: The first point.
            b: The last point.
            level: Exponent of the length of the interval.
            noise: The rounding errors for these times.

        Raises:
            ArithmeticError: If too many points are needed.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        open_parts = [(a, b, level)]
        while open_parts:
            a, b, level = open_parts.pop()
            top = max(a.high, b.high) + noise[0]
            bound, balanced = self.bounds(a, b, level, noise)
            bound = max(top, bound)
            room = max(self.tolerance * self.best, noise[0])
            # Bounds of short times shorten the search for later ones.
            needed = min(self.best + room, max(self.ceiling, 2.0 * top))
            if bound <= needed or bound - top <= room:
                size = max(a.sizes[0], b.sizes[0])
                balanced = max(balanced, size + noise[0] / self.spread)
                self.ceiling = max(self.ceiling, bound)
                self.highest = max(self.highest, balanced)
                self.area += math.ldexp(size, level)
                continue
            if self.count >= _MOST:
                raise ArithmeticError("the norm changes too often for a bound")
            middle = self.after(a, level - 1, noise)
            self.keep_the_largest(middle, noise)
            open_parts += [(middle, b, level - 1), (a, middle, level - 1)]

    @_equation("EQ-SPEC-PSEUDO-004")
    def bounds(
        self, a: _Point, b: _Point, level: int, noise: Sequence[float]
    ) -> tuple[float, float]:
        """Return bounds of the norms between two points, in given and balanced units.

        A bound for the first point is multiplied by the largest norm for short times.
        This is done in both units, and the smaller product is taken.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        if self.rate is None and level == 0:
            return 0.0, 0.0  # There is no whole number between them.
        length = math.ldexp(1.0, level)
        within, balanced = self.within.get(level, (math.inf, math.inf))
        if self.rate is not None:
            grown = math.exp(min(700.0, self.rate * length))
            within, balanced = min(within, grown), min(balanced, grown * self.spread)
        errors = [v / self.spread for v in noise]
        starts = [v + e for v, e in zip(a.sizes, errors, strict=True)]
        ends = [v + e for v, e in zip(b.sizes, errors, strict=True)]
        later = [v * balanced for v in starts]
        plain = _between(starts, ends, later, length)
        starts = [v + e for v, e in zip((a.high, *a.slopes), noise, strict=True)]
        ends = [v + e for v, e in zip((b.high, *b.slopes), noise, strict=True)]
        later = [
            min(v * within, self.spread * w) for v, w in zip(starts, later, strict=True)
        ]
        return _between(starts, ends, later, length), plain

    @_equation("EQ-SPEC-PSEUDO-004")
    def after(self, a: _Point, exponent: int, noise: Sequence[float]) -> _Point:
        """Return the point ``2^k`` units of time after another one.

        The product is taken if its error is small. An error of the first factor is
        multiplied by the norm of the second one.

        Args:
            a: The point.
            exponent: ``k``.
            noise: The rounding errors for this time.

        References:
            [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

        """
        time = a.time + math.ldexp(1.0, exponent)
        step, norm, size = self.step(exponent)
        error = a.error * norm + 2.0 * UNIT * a.sizes[0] * size
        lost = self.spread * error
        if all(lost * r <= e for r, e in zip(self.reach, noise, strict=True)):
            return self.point(matmul(a.rows, step), time, error)
        return self.point(self.flow(time), time, 0.0)


@_equation("EQ-SPEC-PSEUDO-004")
def _between(
    starts: Sequence[float],
    ends: Sequence[float],
    later: Sequence[float],
    length: float,
) -> float:
    """Return a bound of the first of some norms between two times.

    Args:
        starts: The norm of ``Y``, and of ``S Y``, ``S^2 Y`` and ``S^4 Y`` for every
            slope ``S``, at the first time.
        ends: The same norms at the last time.
        later: Bounds of these norms for all times between them.
        length: The time between both.

    References:
        [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

    """
    found = later[0]
    room = 0.125 * length * length
    for k in range(1, len(starts), 3):
        line = 0.5 * (starts[0] + ends[0] + length * later[k])
        bend = min(later[k + 1], max(starts[k + 1], ends[k + 1]) + room * later[k + 2])
        found = min(found, line, max(starts[0], ends[0]) + room * bend)
    return found


@_equation("EQ-SPEC-PSEUDO-004")
def _as_real(rows: Sequence[Sequence[complex]]) -> Matrix:
    """Return a real matrix with the same norms, of twice the size for complex entries.

    References:
        [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

    """
    real = [[v.real for v in row] for row in rows]
    if not any(v.imag for row in rows for v in row):
        return tuple(map(tuple, real))
    beside = [[v.imag for v in row] for row in rows]
    return tuple(
        [(*x, *(-v for v in y)) for x, y in zip(real, beside, strict=True)]
        + [(*y, *x) for x, y in zip(real, beside, strict=True)]
    )


@_equation("EQ-SPEC-PSEUDO-004")
def _moved(rows: Matrix, shift: float) -> Matrix:
    """Return ``A + s``.

    References:
        [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

    """
    return tuple(
        [
            tuple([v + shift if i == j else v for j, v in enumerate(row)])
            for i, row in enumerate(rows)
        ]
    )


@_equation("EQ-SPEC-PSEUDO-004")
def _real_part(value: complex) -> float:
    """Return the real part of a number.

    References:
        [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

    """
    return value.real


@_equation("EQ-SPEC-PSEUDO-004")
def _size(rows: Matrix) -> float:
    """Return the length of all entries.

    References:
        [EQ-SPEC-PSEUDO-004]. No other equation is evaluated.

    """
    return math.hypot(*chain.from_iterable(rows))
