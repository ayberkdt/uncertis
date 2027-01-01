"""Gaussian processes with thousands of points, by conditioning on near ones.

The exact method needs the factorization of a table with all points, so its work grows
with the third power of their number. Here every value is predicted from its nearest
neighbours among the points before it ([EQ-SUR-NEAR-001]). The product of these
conditional laws is a normal law again, and the work grows like the number of points.
The order goes from coarse to fine, so the early points carry the long waves and the
late ones the details ([EQ-SUR-NEAR-002]).

Main entry points:
    ``fit_neighbour_process``: lengths, variances and trend from readings.
    ``neighbour_process``: the same model with given parameters.
    ``NeighbourProcess``: predictions with variances, and random functions.

Assumptions:
    A stationary covariance with one length for every direction, normal noise with one
    variance, and a mean that is linear in some known functions.

Common pitfalls:
    - The law is an approximation. ``with_neighbours`` with twice the number shows
      whether the likelihood still changes. This is an estimate and no bound.
    - Smooth kernels need more neighbours than rough ones, and so do many inputs and
      much noise.
    - Without noise, points that are close together make a smooth kernel singular. An
      error says so; nothing is added in silence.

Guide: docs/foundations/thousands-of-readings.md

References:
    [EQ-SUR-NEAR-001], [EQ-SUR-NEAR-002], [EQ-SUR-NEAR-003], [EQ-SUR-NEAR-004],
    [REF-VECCHIA-1988], [REF-STEIN-CHI-WELTY-2004], [REF-DATTA-ETAL-2016],
    [REF-GUINNESS-2018], [REF-GUINNESS-2021].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    integer_at_least,
    non_negative_real,
    positive_real,
)
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.linalg import (
    cholesky,
    cholesky_solve,
    cholesky_solve_many,
    identity,
)
from uncertis.uq.surrogates._point_tree import PointTree, spread_order
from uncertis.uq.surrogates.gaussian_process import (
    KERNELS,
    _correlation,
    _length_scale_factor,
    _sumprod,
)

__all__ = ["NeighbourProcess", "fit_neighbour_process", "neighbour_process"]

Vector = tuple[float, ...]
Table = tuple[Vector, ...]
Trend = Callable[[Vector], Sequence[float]]
_LOG_TWO_PI = math.log(2.0 * math.pi)
# A neighbour whose part that the others do not know is below this share adds nothing.
_KNOWN = 1e-12


def _constant(point: Vector) -> Vector:
    """Return the only function of a trend that is a constant.

    References:
        [EQ-SUR-NEAR-003]. No equation is evaluated.

    """
    return (1.0,)


class _SingularError(ArithmeticError):
    """Raised when neighbours determine a value without noise.

    References:
        [EQ-SUR-NEAR-001].

    """


@dataclass(frozen=True, slots=True)
class _Readings:
    """Points in their order, readings with trend functions, and neighbours.

    References:
        [EQ-SUR-NEAR-001], [EQ-SUR-NEAR-002].

    """

    points: Table
    columns: Table
    near: tuple[Sequence[int], ...]


@dataclass(slots=True)
class _Sums:
    """Sums over all points that likelihood, trend and derivatives need.

    References:
        [EQ-SUR-NEAR-003]. ``squares`` belongs to the readings and the trend functions
        together, so the best trend follows without a second pass.

    """

    logs: float
    squares: list[list[float]]
    slopes: list[float]
    changes: list[list[list[float]]]
    information: list[list[float]]


@_equation("EQ-SUR-NEAR-002")
@_source("REF-STEIN-CHI-WELTY-2004", where=None, relation="background")
def _chosen(tree: PointTree, place: Vector, count: int, before: int) -> list[int]:
    """Return the points that a value is predicted from.

    Three quarters are the nearest points. The others are the nearest ones of the first
    tenth of the order, which lie farther apart. With noise they carry what the crowd
    around the point cannot tell.

    References:
        [EQ-SUR-NEAR-002], [REF-STEIN-CHI-WELTY-2004].

    """
    wide, early = count // 4, before // 10
    if early < wide:
        return tree.nearest(place, count, before)
    near = tree.nearest(place, count - wide, before)
    known = set(near)
    others = [j for j in tree.nearest(place, count, early) if j not in known]
    return near + others[:wide]


@_equation("EQ-SUR-NEAR-002")
def _in_units(point: Vector, lengths: Vector) -> Vector:
    """Return a point in units of the lengths.

    References:
        [EQ-SUR-NEAR-002].

    """
    return tuple(x / u for x, u in zip(point, lengths, strict=True))


@dataclass(frozen=True, slots=True)
class _Map:
    """Coordinates for the order and the choice of neighbours.

    The order depends on every digit of a distance. Therefore coordinates are shares of
    the range of the points with twelve digits, and lengths have two digits, which are
    enough to say what is near. So neither units nor rounding errors change who is a
    neighbour of whom.

    References:
        [EQ-SUR-NEAR-002].

    """

    lows: Vector
    ranges: Vector
    lengths: Vector

    @classmethod
    @_equation("EQ-SUR-NEAR-002")
    def of(cls, points: Table, lengths: Vector) -> _Map:
        """Return the map for some points and the lengths of a covariance.

        References:
            [EQ-SUR-NEAR-002].

        """
        columns = list(zip(*points, strict=True))
        ranges = tuple(
            (max(c) - min(c)) or u for c, u in zip(columns, lengths, strict=True)
        )
        shares = (float(f"{u / r:.1e}") for u, r in zip(lengths, ranges, strict=True))
        return cls(tuple(map(min, columns)), ranges, tuple(shares))

    @_equation("EQ-SUR-NEAR-002")
    def __call__(self, point: Vector) -> Vector:
        """Return the coordinates of a point.

        References:
            [EQ-SUR-NEAR-002].

        """
        return tuple(
            round((x - low) / size, 12) / length
            for x, low, size, length in zip(
                point, self.lows, self.ranges, self.lengths, strict=True
            )
        )


@_equation("EQ-SUR-NEAR-002")
def _arranged(
    points: Table, columns: Table, lengths: Vector, neighbours: int
) -> _Readings:
    """Order points in units of the lengths and find their neighbours.

    References:
        [EQ-SUR-NEAR-002].

    """
    scaled = list(map(_Map.of(points, lengths), points))
    order = spread_order(scaled)
    tree = PointTree([scaled[i] for i in order])
    return _Readings(
        tuple(points[i] for i in order),
        tuple(columns[i] for i in order),
        tuple(_chosen(tree, tree.points[i], neighbours, i) for i in range(len(order))),
    )


@_equation("EQ-SUR-NEAR-001")
def _back(rows: Sequence[Sequence[float]], right: Sequence[float]) -> list[float]:
    """Solve with the transpose of a lower triangle.

    References:
        [EQ-SUR-NEAR-001].

    """
    left = list(right)
    for k in range(len(left) - 1, -1, -1):
        row = rows[k]
        value = left[k] / row[k]
        left[k] = value
        left[:k] = [a - value * b for a, b in zip(left[:k], row, strict=False)]
    return left


@_equation("EQ-SUR-NEAR-001")
def _forward(rows: Sequence[Sequence[float]], right: Sequence[float]) -> list[float]:
    """Solve with a lower triangle.

    References:
        [EQ-SUR-NEAR-001].

    """
    found: list[float] = []
    for row, value in zip(rows, right, strict=False):
        found.append((value - _sumprod(found, row[: len(found)])) / row[-1])
    return found


@_equation("EQ-SUR-NEAR-001")
@_equation("EQ-SUR-NEAR-003")
@_source("REF-VECCHIA-1988", where=None, relation="background")
@_source("REF-GUINNESS-2021", where=None, relation="background")
def _sums(
    data: _Readings,
    kernel: str,
    lengths: Vector,
    variance: float,
    noise: float,
    derivatives: bool,
) -> _Sums:
    """Return the sums of one pass over all points.

    Raises:
        _SingularError: If a value is determined by its neighbours and has no noise.

    References:
        [EQ-SUR-NEAR-001], [EQ-SUR-NEAR-003], [REF-VECCHIA-1988],
        [REF-GUINNESS-2021]. The parameters are the logarithms of the lengths, of the
        variance and of the noise.

    """
    wide, size = len(data.columns[0]), len(lengths)
    count = size + 2
    sums = _Sums(
        0.0,
        [[0.0] * wide for _ in range(wide)],
        [0.0] * count,
        [[[0.0] * wide for _ in range(wide)] for _ in range(count)],
        [[0.0] * count for _ in range(count)],
    )
    scaled = [_in_units(p, lengths) for p in data.points]
    total, axes = variance + noise, range(size)
    for i, near in enumerate(data.near):
        members = [*near, i]
        local = [scaled[j] for j in members]
        rows: list[list[float]] = []
        parts: list[list[list[float]]] = []
        for a, p in enumerate(local):
            moved = [
                [(x - y) ** 2 for x, y in zip(p, q, strict=True)] for q in local[:a]
            ]
            lags = [sum(m) for m in moved]
            row: list[float] = []
            for lag, above in zip(lags, rows, strict=True):
                value = variance * _correlation(kernel, lag)
                row.append((value - _sumprod(row, above[:-1])) / above[-1])
            pivot = total - _sumprod(row, row)
            if pivot <= _KNOWN * total:
                raise _SingularError("a value is determined by its neighbours")
            row.append(math.sqrt(pivot))
            rows.append(row)
            if derivatives:
                slopes = [variance * _length_scale_factor(kernel, lag) for lag in lags]
                parts.append(
                    [
                        [s * m[k] for s, m in zip(slopes, moved, strict=True)]
                        for k in axes
                    ]
                )
        last, spread = rows[-1], rows[-1][-1] ** 2
        whitened = [
            _forward(rows, [data.columns[j][c] for j in members]) for c in range(wide)
        ]
        errors = [z[-1] * last[-1] for z in whitened]
        sums.logs += math.log(spread)
        for c in range(wide):
            for e in range(wide):
                sums.squares[c][e] += errors[c] * errors[e] / spread
        if not derivatives:
            continue
        weights = _back(rows[:-1], last[:-1])
        both = [*(-w for w in weights), 1.0]
        alphas = [_back(rows[:-1], z[:-1]) for z in whitened]
        # The change of the covariance times ``both``, for every parameter.
        turned = [[0.0] * len(both) for _ in range(count)]
        for a, table in enumerate(parts):
            factor = both[a]
            for k in axes:
                line, target = table[k], turned[k]
                target[a] += _sumprod(line, both[:a])
                target[:a] = [
                    t + factor * v for t, v in zip(target[:a], line, strict=True)
                ]
        turned[size] = [-noise * b for b in both]
        turned[size][-1] += spread
        turned[size + 1] = [noise * b for b in both]
        inner = [_forward(rows[:-1], q[:-1]) for q in turned]
        rates = [_sumprod(both, q) / spread for q in turned]
        moves = [[-_sumprod(q[:-1], alpha) for alpha in alphas] for q in turned]
        for j in range(count):
            rate, move, change = rates[j], moves[j], sums.changes[j]
            sums.slopes[j] -= 0.5 * rate
            for c in range(wide):
                for e in range(wide):
                    change[c][e] += (
                        0.5 * rate * errors[c] * errors[e]
                        - 0.5 * (errors[c] * move[e] + move[c] * errors[e])
                    ) / spread
            for k in range(j + 1):
                share = 0.5 * rate * rates[k] + _sumprod(inner[j], inner[k]) / spread
                sums.information[j][k] += share
                if k < j:
                    sums.information[k][j] += share
    return sums


@_equation("EQ-SUR-NEAR-003")
def _with_trend(sums: _Sums, size: int) -> tuple[float, Vector, Table]:
    """Return the logarithm of the likelihood, the best trend and its covariance.

    Raises:
        ValueError: If the functions of the trend depend on each other.

    References:
        [EQ-SUR-NEAR-003].

    """
    table = tuple(tuple(row[1:]) for row in sums.squares[1:])
    rest, best, spread = sums.squares[0][0], Vector(), Table()
    if table:
        try:
            factor = cholesky(table)
        except ValueError:
            factor = ()
        # The square of a pivot is what the functions before this one leave unexplained.
        if not factor or any(
            factor[i][i] ** 2 <= _KNOWN * row[i] for i, row in enumerate(table)
        ):
            raise ValueError(
                "the functions of the trend depend on each other at the points"
            )
        links = tuple(sums.squares[0][1:])
        best = tuple(cholesky_solve(factor, links))
        rest -= math.fsum(map(mul, best, links))
        spread = cholesky_solve_many(factor, identity(len(best)))
    return -0.5 * (size * _LOG_TWO_PI + sums.logs + rest), best, spread


@dataclass(frozen=True, slots=True)
class NeighbourProcess:
    """A normal law of functions, conditioned on readings.

    Attributes:
        kernel: Name of the covariance.
        lengths: Length of the covariance in every direction.
        variance: Variance of the function around its trend.
        noise: Variance of the noise of a reading.
        coefficients: Factors of the functions of the trend.
        neighbours: Number of neighbours in the likelihood.
        close: Number of neighbours for a prediction.
        log_likelihood: Logarithm of the density of all readings.
        at_bound: Names of parameters that ended on a bound of the search.
        rounds: Logarithm of the likelihood after every step of the fit.

    References:
        [EQ-SUR-NEAR-001], [EQ-SUR-NEAR-004].

    """

    kernel: str
    lengths: Vector
    variance: float
    noise: float
    coefficients: Vector
    neighbours: int
    close: int
    log_likelihood: float
    at_bound: tuple[str, ...]
    rounds: Vector
    _points: Table
    _columns: Table
    _trend: Trend
    _spread: Table
    _scaled: Table
    _map: _Map
    _tree: PointTree

    @_equation("EQ-SUR-NEAR-004")
    def _links(
        self, point: Vector, drawn: Sequence[tuple[float, int, Vector]] = ()
    ) -> tuple[list[int], list[float], float]:
        """Return the points behind a prediction, their weights and its variance.

        ``drawn`` are values without noise: distance in units of the rounded lengths,
        number and scaled point. In the result they have the numbers ``-1 - n``. The
        variance is that of a known trend.

        References:
            [EQ-SUR-NEAR-004].

        """
        points, place = self._scaled, _in_units(point, self.lengths)
        spot = self._map(point)
        near = _chosen(self._tree, spot, self.close, len(points))
        known = [(math.dist(spot, self._tree.points[j]), j, points[j]) for j in near]
        known += [(length, -1 - n, q) for length, n, q in drawn]
        known.sort()
        rows: list[list[float]] = []
        kept: list[tuple[float, int, Vector]] = []
        for entry in known[: self.close]:
            row: list[float] = []
            for other, above in zip(kept, rows, strict=True):
                lag = math.dist(entry[2], other[2]) ** 2
                value = self.variance * _correlation(self.kernel, lag)
                row.append((value - _sumprod(row, above[:-1])) / above[-1])
            level = self.variance + (self.noise if entry[1] >= 0 else 0.0)
            pivot = level - _sumprod(row, row)
            if pivot > _KNOWN * self.variance:
                rows.append([*row, math.sqrt(pivot)])
                kept.append(entry)
        share = _forward(
            rows,
            [
                self.variance * _correlation(self.kernel, math.dist(place, k[2]) ** 2)
                for k in kept
            ],
        )
        variance = self.variance - _sumprod(share, share)
        return [k[1] for k in kept], _back(rows, share), max(variance, 0.0)

    @_equation("EQ-SUR-NEAR-004")
    def _law(self, point: Vector) -> tuple[float, float]:
        """Return mean and variance of the function at a point.

        References:
            [EQ-SUR-NEAR-004].

        """
        near, weights, variance = self._links(point)
        # The first column holds the readings, the others the functions of the trend.
        sums = [
            _sumprod(weights, column)
            for column in zip(*(self._columns[j] for j in near), strict=True)
        ]
        functions = [float(v) for v in self._trend(point)]
        gaps = [h - s for h, s in zip(functions, sums[1:], strict=True)]
        mean = sums[0] + math.fsum(map(mul, gaps, self.coefficients))
        turned = [math.fsum(map(mul, row, gaps)) for row in self._spread]
        return mean, variance + math.fsum(map(mul, gaps, turned))

    @_equation("EQ-SUR-NEAR-004")
    def predict(self, x: Sequence[float]) -> float:
        """Return the expected value of the function at a point.

        References:
            [EQ-SUR-NEAR-004].

        """
        return self._law(self._checked(x))[0]

    @_equation("EQ-SUR-NEAR-004")
    def predict_with_variance(self, x: Sequence[float]) -> tuple[float, float]:
        """Return expected value and variance of the function at a point.

        The variance contains the uncertainty of the trend, not that of the lengths and
        variances. A new reading has the variance ``noise`` in addition.

        References:
            [EQ-SUR-NEAR-004].

        """
        return self._law(self._checked(x))

    @_equation("EQ-SUR-NEAR-004")
    def sample(
        self,
        points: Sequence[Sequence[float]],
        draws: int = 1,
        seed: int | RandomStream | None = None,
    ) -> Table:
        """Return the values of random functions at some points.

        Every point is drawn after those before it, from the nearest readings and the
        nearest values that were drawn already. The weights are the same for all
        functions, so many of them cost little more than one.

        Args:
            points: Where the functions are evaluated.
            draws: Number of functions.
            seed: Seed of the random numbers.

        References:
            [EQ-SUR-NEAR-004].

        """
        chosen = [self._checked(x) for x in points]
        integer_at_least(draws, "draws")
        rng = resolve_stream(seed).generator()
        if not chosen:
            return ((),) * draws
        scaled = [_in_units(p, self.lengths) for p in chosen]
        functions = [tuple(float(v) for v in self._trend(p)) for p in chosen]
        spots = [self._map(p) for p in chosen]
        order = spread_order(spots)
        plan = []
        for turn, i in enumerate(order):
            near = sorted((math.dist(spots[i], spots[j]), j) for j in order[:turn])
            near = near[: self.close]
            plan.append(
                (i, *self._links(chosen[i], [(g, j, scaled[j]) for g, j in near]))
            )
        factor = cholesky(self._spread) if self._spread else ()
        found = []
        for _ in range(draws):
            normal = [rng.gauss(0.0, 1.0) for _ in self.coefficients]
            best = [
                b + _sumprod(row[: len(normal)], normal)
                for b, row in zip(self.coefficients, factor, strict=True)
            ]
            # Values without their trend, first those of the readings that are used.
            rests: dict[int, float] = {}
            values = [0.0] * len(chosen)
            for i, near_points, weights, variance in plan:
                for j in near_points:
                    if j >= 0 and j not in rests:
                        column = self._columns[j]
                        rests[j] = column[0] - math.fsum(map(mul, best, column[1:]))
                mean = _sumprod(weights, [rests[j] for j in near_points])
                rests[-1 - i] = rng.gauss(mean, math.sqrt(variance))
                values[i] = rests[-1 - i] + math.fsum(map(mul, best, functions[i]))
            found.append(tuple(values))
        return tuple(found)

    @_equation("EQ-SUR-NEAR-001")
    def with_neighbours(self, neighbours: int) -> NeighbourProcess:
        """Return the model with the same parameters and another number of neighbours.

        The difference of the likelihoods shows what the approximation still costs. On
        average it is not negative if more neighbours are used.

        References:
            [EQ-SUR-NEAR-001].

        """
        return neighbour_process(
            self._points,
            [c[0] for c in self._columns],
            lengths=self.lengths,
            variance=self.variance,
            noise=self.noise,
            kernel=self.kernel,
            neighbours=neighbours,
            close=self.close,
            trend=self._trend,
        )

    @_equation("EQ-SUR-NEAR-004")
    def _checked(self, x: Sequence[float]) -> Vector:
        """Return a point as numbers.

        Raises:
            ValueError: If its size is wrong or a number is not finite.

        References:
            [EQ-SUR-NEAR-004]. No equation is evaluated.

        """
        point = tuple(float(v) for v in x)
        if len(point) != len(self.lengths):
            raise ValueError(f"a point needs {len(self.lengths)} numbers")
        finite_entries([point], "point")
        return point


@_equation("EQ-SUR-NEAR-001")
def _tables(
    points: Sequence[Sequence[float]],
    values: Sequence[float],
    kernel: str,
    trend: Trend | None,
) -> tuple[Table, Table]:
    """Return points, and readings with the functions of the trend, as numbers.

    Raises:
        ValueError: If sizes do not fit, a number is not finite or the kernel unknown.

    References:
        [EQ-SUR-NEAR-001]. No equation is evaluated.

    """
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}")
    places = tuple(tuple(float(v) for v in p) for p in points)
    if len(places) < 2 or len(places) != len(values):
        raise ValueError("at least two points with one value each are needed")
    if not places[0] or any(len(p) != len(places[0]) for p in places):
        raise ValueError("all points need the same number of coordinates")
    functions = trend or _constant
    columns = tuple(
        (float(y), *(float(v) for v in functions(p)))
        for p, y in zip(places, values, strict=True)
    )
    if any(len(c) != len(columns[0]) for c in columns):
        raise ValueError("the trend needs the same number of functions everywhere")
    finite_entries(places, "points")
    finite_entries(columns, "values")
    return places, columns


@_equation("EQ-SUR-NEAR-001")
@_source("REF-VECCHIA-1988", where=None, relation="background")
@_source("REF-DATTA-ETAL-2016", where=None, relation="background")
@_scientific_method(
    "uncertis.neighbour_process", operation="uq.surrogates.neighbour_process"
)
def neighbour_process(
    points: Sequence[Sequence[float]],
    values: Sequence[float],
    *,
    lengths: Sequence[float],
    variance: float,
    noise: float,
    kernel: str = "matern52",
    neighbours: int = 30,
    close: int = 120,
    trend: Trend | None = None,
) -> NeighbourProcess:
    """Return a process with given parameters, conditioned on readings.

    Args:
        points: Coordinates of the readings.
        values: The readings.
        lengths: Length of the covariance in every direction.
        variance: Variance of the function around its trend.
        noise: Variance of the noise, zero for exact readings.
        kernel: ``"matern32"``, ``"matern52"`` or ``"squared_exponential"``.
        neighbours: Number of neighbours of every reading in the likelihood.
        close: Number of readings that a prediction is made from.
        trend: Functions of a point whose combination is the mean, a constant if
            missing. An empty result means that the mean is zero.

    Raises:
        ValueError: If numbers are wrong, or if neighbours determine a value and there
            is no noise.

    Equation:
        [EQ-SUR-NEAR-001].

    References:
        [EQ-SUR-NEAR-001], [REF-VECCHIA-1988], [REF-DATTA-ETAL-2016].

    """
    places, columns = _tables(points, values, kernel, trend)
    scales = tuple(positive_real(v, "lengths") for v in lengths)
    if len(scales) != len(places[0]):
        raise ValueError("every direction needs one length")
    positive_real(variance, "variance")
    non_negative_real(noise, "noise")
    count = integer_at_least(neighbours, "neighbours")
    integer_at_least(close, "close")
    data = _arranged(places, columns, scales, count)
    try:
        sums = _sums(data, kernel, scales, variance, noise, False)
    except _SingularError as error:
        raise ValueError(
            "some values are determined by their neighbours; a noise above zero, a "
            "rougher kernel or shorter lengths are needed"
        ) from error
    value, best, spread = _with_trend(sums, len(places))
    way = _Map.of(places, scales)
    return NeighbourProcess(
        kernel,
        scales,
        float(variance),
        float(noise),
        best,
        count,
        close,
        value,
        (),
        (value,),
        data.points,
        data.columns,
        trend or _constant,
        spread,
        tuple(_in_units(p, scales) for p in data.points),
        way,
        PointTree(list(map(way, data.points))),
    )


@_equation("EQ-SUR-NEAR-003")
def _step(
    sums: _Sums, coefficients: Vector, free: Sequence[int]
) -> tuple[Vector, float]:
    """Return the step of the free parameters and the gain that it promises.

    References:
        [EQ-SUR-NEAR-003].

    """
    weights = (1.0, *(-b for b in coefficients))
    slopes = [
        sums.slopes[j]
        + math.fsum(
            a * b * v
            for a, row in zip(weights, sums.changes[j], strict=True)
            for b, v in zip(weights, row, strict=True)
        )
        for j in range(len(sums.slopes))
    ]
    step = [0.0] * len(slopes)
    if free:
        table = tuple(
            tuple(sums.information[j][k] * (1.0 + 1e-9 * (j == k)) for k in free)
            for j in free
        )
        found = cholesky_solve(cholesky(table), tuple(slopes[j] for j in free))
        for j, value in zip(free, found, strict=True):
            step[j] = value
    return tuple(step), 0.5 * math.fsum(map(mul, step, slopes))


@_equation("EQ-SUR-NEAR-003")
@_source("REF-GUINNESS-2021", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_neighbour_process", operation="uq.surrogates.neighbour_process_fit"
)
def fit_neighbour_process(
    points: Sequence[Sequence[float]],
    values: Sequence[float],
    *,
    kernel: str = "matern52",
    neighbours: int = 30,
    close: int = 120,
    trend: Trend | None = None,
    noise: float | None = None,
    lengths: Sequence[float] | None = None,
    tolerance: float = 1e-3,
) -> NeighbourProcess:
    """Estimate lengths, variances and trend from readings, by the likelihood.

    The first round uses ten neighbours. The points are ordered again with the lengths
    that were found, until the ratios of these change by less than a fifth. Closer
    agreement makes no sense, because another order moves the estimates a little.

    Args:
        points: Coordinates of the readings.
        values: The readings.
        kernel: ``"matern32"``, ``"matern52"`` or ``"squared_exponential"``.
        neighbours: Number of neighbours of every reading in the likelihood.
        close: Number of readings that a prediction is made from.
        trend: Functions of a point whose combination is the mean, a constant if
            missing.
        noise: Variance of the noise if it is known; estimated if missing.
        lengths: Lengths to begin with, 0.3 times the range if missing.
        tolerance: The search ends when a step promises a smaller gain of the logarithm
            of the likelihood than this.

    Raises:
        ValueError: If numbers are wrong, all values are equal, or neighbours determine
            a value and there is no noise.

    Equation:
        [EQ-SUR-NEAR-003].

    References:
        [EQ-SUR-NEAR-003], [REF-GUINNESS-2021].

    """
    places, columns = _tables(points, values, kernel, trend)
    count = integer_at_least(neighbours, "neighbours")
    positive_real(tolerance, "tolerance")
    ranges = [max(c) - min(c) for c in zip(*places, strict=True)]
    if min(ranges) <= 0.0:
        raise ValueError("the points have the same coordinate in one direction")
    size = len(ranges)
    mean = math.fsum(c[0] for c in columns) / len(columns)
    whole = math.fsum((c[0] - mean) ** 2 for c in columns) / len(columns)
    if whole <= 0.0:
        raise ValueError("all values are equal")
    begin = [0.3 * r for r in ranges] if lengths is None else list(lengths)
    if len(begin) != size:
        raise ValueError("every direction needs one length")
    known = noise is not None
    level = non_negative_real(noise, "noise") if noise is not None else 0.05 * whole
    # Zero noise has no logarithm. It never changes, and its derivative is zero.
    theta = [math.log(positive_real(v, "lengths")) for v in begin]
    theta += [math.log(whole), math.log(level) if level else 0.0]
    low = [math.log(1e-3 * r) for r in ranges] + [math.log(1e-6 * whole)]
    high = [math.log(1e3 * r) for r in ranges] + [math.log(1e6 * whole)]
    low.append(theta[-1] if known else math.log(1e-10 * whole))
    high.append(theta[-1] if known else math.log(1e2 * whole))
    theta = [min(max(t, a), b) for t, a, b in zip(theta, low, high, strict=True)]

    @_equation("EQ-SUR-NEAR-003")
    def judged(data: _Readings, at: Sequence[float]) -> tuple[float, Vector, _Sums]:
        """Return likelihood, trend and sums for some parameters.

        References:
            [EQ-SUR-NEAR-003].

        """
        sums = _sums(
            data,
            kernel,
            tuple(map(math.exp, at[:size])),
            math.exp(at[size]),
            math.exp(at[size + 1]) if level else 0.0,
            True,
        )
        value, best, _ = _with_trend(sums, len(places))
        return value, best, sums

    history: list[float] = []
    for turn in range(5):
        near = min(count, 10) if turn == 0 else count
        used = list(theta)
        data = _arranged(places, columns, tuple(map(math.exp, theta[:size])), near)
        try:
            state = judged(data, theta)
        except _SingularError as error:
            raise ValueError(
                "some values are determined by their neighbours at the begin; a noise "
                "above zero, a rougher kernel or shorter lengths are needed"
            ) from error
        history.append(state[0])
        goal = 30.0 * tolerance if turn == 0 else tolerance
        for _ in range(100):
            free = list(range(size + 1 if known else size + 2))
            while True:
                step, promise = _step(state[2], state[1], free)
                inside = [
                    j
                    for j in free
                    if low[j] < theta[j] < high[j]
                    or (theta[j] <= low[j]) == (step[j] > 0)
                ]
                if inside == free:
                    break
                free = inside
            if promise < goal:
                break
            part = min(1.0, 1.5 / max(map(abs, step)))
            better = None
            for _ in range(12):
                trial = [
                    min(max(t + part * s, a), b)
                    for t, s, a, b in zip(theta, step, low, high, strict=True)
                ]
                try:
                    other = judged(data, trial)
                except _SingularError:
                    other = None
                if other is not None and other[0] > state[0]:
                    better = other
                    break
                part *= 0.4
            if better is None:
                break
            theta, state = trial, better
            history.append(state[0])
        moved = [a - b for a, b in zip(theta[:size], used[:size], strict=True)]
        if turn > 0 and max(moved) - min(moved) < 0.2:
            break
    names = [f"length {k + 1}" for k in range(size)] + ["variance", "noise"]
    ends = tuple(
        f"{name}: {'upper' if t >= b else 'lower'}"
        for name, t, a, b in zip(names, theta, low, high, strict=True)
        if (t <= a or t >= b) and not (known and name == "noise")
    )
    found = neighbour_process(
        places,
        [c[0] for c in columns],
        lengths=[math.exp(t) for t in theta[:size]],
        variance=math.exp(theta[size]),
        noise=math.exp(theta[size + 1]) if level else 0.0,
        kernel=kernel,
        neighbours=count,
        close=close,
        trend=trend,
    )
    return replace(found, at_bound=ends, rounds=tuple(history))
