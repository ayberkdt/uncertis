"""The straight way between two normal laws of several variables.

The information metric turns the set of all normal laws into a curved space. The length
of the shortest way between two laws is a distance that does not change with the units
or with any other linear change of the variables. It says how well observations can tell
the laws along the way apart. For one variable there is an old formula. For several
variables the straight ways that leave a law in a given direction are known, but not the
one that hits a second law.

Here the second problem is solved. A normal law with ``n`` variables corresponds to
positive definite matrices of the size ``2 n + 1``, and in their space straight ways are
matrix exponentials ([EQ-INFO-NORMAL-001]). Every law belongs to many such matrices,
which differ by a skew matrix. The straight way between two laws belongs to the nearest
pair ([EQ-INFO-NORMAL-002]).

Main entry points:
    ``normal_geodesic``: the way between two laws, its length and a lower bound.
    ``NormalGeodesic.at``: the laws along the way.

Assumptions:
    Both covariances are positive definite.

Common pitfalls:
    - The mean of the covariances is not the covariance in the middle, and the middle
      does not have the mean of the means.
    - The length is that of a straight way that was found and checked. That no shorter
      one exists is not proved for more than one variable; ``lower`` is a proved bound.

Guide: docs/foundations/spaces-of-laws.md

References:
    [EQ-INFO-NORMAL-001], [EQ-INFO-NORMAL-002], [REF-KOBAYASHI-2023],
    [REF-CALVO-OLLER-1990].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, finite_real
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    cholesky_of_covariance,
    inverse_spd,
    solve_lower,
    solve_lower_many,
    symmetric_eigen,
    transpose,
)

__all__ = ["NormalGeodesic", "normal_geodesic"]

Rows = Sequence[Sequence[float]]


@dataclass(frozen=True, slots=True)
class NormalGeodesic:
    """A straight way between two normal laws.

    Attributes:
        distance: Its length.
        lower: A proved lower bound of the distance.
        error: Largest deviation of the end of the way from the second law, in standard
            deviations of the first one.

    References:
        [EQ-INFO-NORMAL-001], [EQ-INFO-NORMAL-002].

    """

    distance: float
    lower: float
    error: float
    _mean: Vector = field(repr=False)
    _half: Matrix = field(repr=False)
    _rates: Vector = field(repr=False)
    _vectors: tuple[Vector, ...] = field(repr=False)

    @_equation("EQ-INFO-NORMAL-001")
    @_source("REF-KOBAYASHI-2023", where=None, relation="background")
    def at(self, share: float) -> tuple[Vector, Matrix]:
        """Return mean and covariance after a share of the way.

        Zero gives the first law and one the second. Other numbers follow the way beyond
        its ends.

        References:
            [EQ-INFO-NORMAL-001], [REF-KOBAYASHI-2023].

        """
        mean, spread = _law(
            self._rates, self._vectors, finite_real(share, "the share"), len(self._mean)
        )
        n, half = len(self._mean), self._half
        moved = tuple(
            m + math.fsum(map(mul, row, mean))
            for m, row in zip(self._mean, half, strict=True)
        )
        left = [[math.fsum(map(mul, row, c)) for c in spread] for row in half]
        turned = tuple(
            tuple(
                0.5
                * math.fsum(
                    left[i][k] * half[j][k] + left[j][k] * half[i][k] for k in range(n)
                )
                for j in range(n)
            )
            for i in range(n)
        )
        return moved, turned


@_equation("EQ-INFO-NORMAL-001")
def _law(
    rates: Vector, vectors: tuple[Vector, ...], share: float, size: int
) -> tuple[list[float], Matrix]:
    """Return mean and covariance from the blocks of a matrix exponential.

    References:
        [EQ-INFO-NORMAL-001].

    """
    grown = [math.exp(share * r) for r in rates]
    block = tuple(
        tuple(
            math.fsum(g * v[i] * v[j] for g, v in zip(grown, vectors, strict=True))
            for j in range(size)
        )
        for i in range(size)
    )
    beside = [
        math.fsum(g * v[i] * v[size] for g, v in zip(grown, vectors, strict=True))
        for i in range(size)
    ]
    spread = inverse_spd(block)
    return [math.fsum(map(mul, row, beside)) for row in spread], spread


@_equation("EQ-INFO-NORMAL-001")
def _lifted(mean: Sequence[float], spread: Matrix, skew: Rows) -> Matrix:
    """Return the matrix ``M D M'`` of a law and a skew matrix.

    References:
        [EQ-INFO-NORMAL-001].

    """
    n, size = len(mean), 2 * len(mean) + 1
    inverse = inverse_spd(spread)
    # Rows of M, whose blocks below the diagonal hold the mean and the skew matrix.
    low = [[skew[i][j] - 0.5 * mean[i] * mean[j] for j in range(n)] for i in range(n)]
    rows = [[0.0] * size for _ in range(size)]
    for i in range(n):
        rows[i][i] = 1.0
        rows[n][i] = mean[i]
        rows[n + 1 + i][n] = -mean[i]
        rows[n + 1 + i][n + 1 + i] = 1.0
        rows[n + 1 + i][:n] = low[i]
    rows[n][n] = 1.0
    middle = [[0.0] * size for _ in range(size)]
    middle[n][n] = 1.0
    for i, j in itertools.product(range(n), repeat=2):
        middle[i][j] = inverse[i][j]
        middle[n + 1 + i][n + 1 + j] = spread[i][j]
    half = [[math.fsum(map(mul, row, column)) for column in middle] for row in rows]
    return tuple(
        tuple(
            0.5 * math.fsum((*map(mul, half[i], rows[j]), *map(mul, half[j], rows[i])))
            for j in range(size)
        )
        for i in range(size)
    )


@_equation("EQ-INFO-NORMAL-001")
def _spectrum(matrix: Matrix, size: int) -> tuple[Vector, tuple[Vector, ...]]:
    """Return logarithms of the eigenvalues and the eigenvectors.

    An exchange of the first and the last block turns the matrix into its inverse. So
    only the large eigenvalues are taken from the matrix, and the small ones are exact
    partners of them.

    References:
        [EQ-INFO-NORMAL-001].

    """
    values, table = symmetric_eigen(matrix)
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
    vectors = [tuple(row[k] for row in table) for k in order]
    large = vectors[:size]
    logs = [max(math.log(values[k]), 0.0) for k in order[:size]]
    partners = [(*v[size + 1 :], v[size], *v[:size]) for v in large]
    return (*logs, 0.0, *(-v for v in logs)), (*large, vectors[size], *partners)


@_equation("EQ-INFO-NORMAL-002")
def _momentum(rates: Vector, vectors: tuple[Vector, ...], size: int) -> list[float]:
    """Return the skew block of the logarithm, one number for every pair of variables.

    References:
        [EQ-INFO-NORMAL-002].

    """
    return [
        math.fsum(
            r * v[size + 1 + a] * v[b] for r, v in zip(rates, vectors, strict=True)
        )
        for a, b in itertools.combinations(range(size), 2)
    ]


@_equation("EQ-INFO-NORMAL-002")
def _changes(
    rates: Vector,
    vectors: tuple[Vector, ...],
    mean: Sequence[float],
    spread: Matrix,
    skew: Rows,
) -> list[list[float]]:
    """Return how the skew block of the logarithm changes with the skew matrix.

    References:
        [EQ-INFO-NORMAL-002]. The derivative of a matrix logarithm in the basis of its
        eigenvectors has the divided differences of the logarithm as factors.

    """
    n, count = len(mean), len(rates)
    inverse = inverse_spd(spread)
    values = [math.exp(r) for r in rates]
    share = [
        [
            1.0 / values[i]
            if abs(rates[i] - rates[j]) < 1e-9
            else (rates[i] - rates[j]) / (values[i] - values[j])
            for j in range(count)
        ]
        for i in range(count)
    ]
    # Row j of the inverse covariance times the first block column of M', turned.
    rows = []
    for j in range(n):
        own = inverse[j]
        whole = [
            *own,
            math.fsum(map(mul, own, mean)),
            *(
                math.fsum(
                    own[k] * (skew[i][k] - 0.5 * mean[i] * mean[k]) for k in range(n)
                )
                for i in range(n)
            ),
        ]
        rows.append([math.fsum(map(mul, v, whole)) for v in vectors])
    ends = [[v[n + 1 + a] for v in vectors] for a in range(n)]
    pairs = list(itertools.combinations(range(n), 2))
    found: list[list[float]] = [[0.0] * len(pairs) for _ in pairs]
    for place, (a, b) in enumerate(pairs):
        turned = [
            [
                share[i][j]
                * (
                    ends[a][i] * rows[b][j]
                    + ends[a][j] * rows[b][i]
                    - ends[b][i] * rows[a][j]
                    - ends[b][j] * rows[a][i]
                )
                for j in range(count)
            ]
            for i in range(count)
        ]
        for other, (c, d) in enumerate(pairs):
            along = [
                math.fsum(map(mul, line, [v[d] for v in vectors])) for line in turned
            ]
            found[other][place] = math.fsum(map(mul, ends[c], along))
    return found


@_equation("EQ-INFO-NORMAL-001")
@_equation("EQ-INFO-NORMAL-002")
@_source("REF-KOBAYASHI-2023", where=None, relation="background")
@_source("REF-CALVO-OLLER-1990", where=None, relation="background")
@_scientific_method(
    "uncertis.normal_geodesic", operation="stats.information.normal_geodesic"
)
def normal_geodesic(
    first_mean: Sequence[float],
    first_covariance: Rows,
    second_mean: Sequence[float],
    second_covariance: Rows,
) -> NormalGeodesic:
    """Return the straight way between two normal laws in the metric of information.

    Args:
        first_mean: Mean of the first law.
        first_covariance: Its covariance.
        second_mean: Mean of the second law.
        second_covariance: Its covariance.

    Raises:
        ArithmeticError: If no straight way is found, for laws that are extremely far
            apart.
        ValueError: If a covariance is not positive definite or the sizes do not fit.

    Equation:
        [EQ-INFO-NORMAL-001], [EQ-INFO-NORMAL-002].

    References:
        [EQ-INFO-NORMAL-001], [EQ-INFO-NORMAL-002], [REF-KOBAYASHI-2023],
        [REF-CALVO-OLLER-1990].

    """
    start, end = (tuple(map(float, m)) for m in (first_mean, second_mean))
    tables = [
        tuple(tuple(map(float, row)) for row in c)
        for c in (first_covariance, second_covariance)
    ]
    finite_entries((start, end, *tables), "means and covariances")
    n = len(start)
    if (
        n < 1
        or len(end) != n
        or any(len(t) != n or any(len(row) != n for row in t) for t in tables)
    ):
        raise ValueError("means and covariances need the same number of variables")
    half = cholesky_of_covariance(tables[0])
    cholesky_of_covariance(tables[1])
    # In units of the first law it has the mean zero and the unit matrix.
    mean = solve_lower(half, tuple(b - a for a, b in zip(start, end, strict=True)))
    columns = solve_lower_many(half, transpose(tables[1]))
    rows = solve_lower_many(half, transpose(columns))
    spread = tuple(
        tuple(0.5 * (rows[i][j] + rows[j][i]) for j in range(n)) for i in range(n)
    )
    skew = [[0.0] * n for _ in range(n)]
    pairs = list(itertools.combinations(range(n), 2))
    rates, vectors = _spectrum(_lifted(mean, spread, skew), n)
    size = math.fsum(r * r for r in rates)
    for _ in range(100 if pairs else 0):
        slope = _momentum(rates, vectors, n)
        steepest = max(map(abs, slope))
        if steepest <= 1e-14 * (1.0 + math.sqrt(size)):
            break
        table = _changes(rates, vectors, mean, spread, skew)
        step = _descent(table, slope)
        scale, moved = 1.0, False
        while scale > 1e-6:
            trial = [row[:] for row in skew]
            for (a, b), v in zip(pairs, step, strict=True):
                trial[a][b] -= scale * v
                trial[b][a] += scale * v
            fresh, basis = _spectrum(_lifted(mean, spread, trial), n)
            now = math.fsum(r * r for r in fresh)
            if now < size or steepest <= 1e-7 and now <= size * (1.0 + 1e-14):
                skew, rates, vectors, moved = trial, fresh, basis, now < size
                size = now
                break
            scale *= 0.5
        if not moved:
            break
    left = max((abs(v) for v in _momentum(rates, vectors, n)), default=0.0)
    if left > 1e-9 * (1.0 + math.sqrt(size)):
        raise ArithmeticError("no straight way between the laws was found")
    ends = _law(rates, vectors, 1.0, n)
    error = max(
        *(abs(a - b) for a, b in zip(ends[0], mean, strict=True)),
        *(
            abs(a - b)
            for p, q in zip(ends[1], spread, strict=True)
            for a, b in zip(p, q, strict=True)
        ),
    )
    return NormalGeodesic(
        0.5 * math.sqrt(size),
        min(_embedded(mean, spread), 0.5 * math.sqrt(size)),
        error,
        start,
        half,
        rates,
        vectors,
    )


@_equation("EQ-INFO-NORMAL-002")
def _descent(table: list[list[float]], slope: Sequence[float]) -> list[float]:
    """Return a step that lowers the length: that of Newton, damped where needed.

    References:
        [EQ-INFO-NORMAL-002].

    """
    size = len(slope)
    values, vectors = symmetric_eigen(
        tuple(
            tuple(0.5 * (table[i][j] + table[j][i]) for j in range(size))
            for i in range(size)
        )
    )
    large = max(map(abs, values))
    step = [0.0] * size
    for k, value in enumerate(values):
        share = math.fsum(vectors[i][k] * slope[i] for i in range(size))
        share /= max(abs(value), 1e-8 * large)
        for i in range(size):
            step[i] += share * vectors[i][k]
    return step


@_equation("EQ-INFO-NORMAL-002")
@_source("REF-CALVO-OLLER-1990", where=None, relation="background")
def _embedded(mean: Sequence[float], spread: Matrix) -> float:
    """Return the distance in a space of matrices that contains the normal laws.

    A way through the larger space may be shorter, so this is a lower bound.

    References:
        [EQ-INFO-NORMAL-002], [REF-CALVO-OLLER-1990].

    """
    rows = tuple(
        (*(v + m * w for v, w in zip(row, mean, strict=True)), m)
        for row, m in zip(spread, mean, strict=True)
    )
    values = symmetric_eigen((*rows, (*mean, 1.0)))[0]
    # Every value is moved towards one by more than its rounding error.
    error = 1e-15 * len(values) * max(values)
    near = [
        max(v - error, 1.0) if v > 1.0 else min(max(v, 0.0) + error, 1.0)
        for v in values
    ]
    return math.sqrt(0.5 * math.fsum(math.log(v) ** 2 for v in near))
