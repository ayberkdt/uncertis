"""Random fields on curved surfaces, and maps from a few readings.

The temperature of a tank, the thickness of a coating or the roughness of a casting vary
along a surface. Their correlation follows the way along the surface and not the
straight line through the material: two sides of a thin wall are close in space and far
apart on the surface. Putting the distance along the surface into a usual covariance
function does not work in general, the matrix may lose its positive eigenvalues.

Here the field is the answer of the surface to white noise ([EQ-PROC-SURFFIELD-001]).
This is always a valid field. In a flat piece it has the covariance of Matérn. The
matrix that belongs to it is sparse, so thousands of points are no problem.

Main entry points:
    ``SurfaceField``: samples, covariances and standard deviations.
    ``SurfaceField.predict``: the map from readings, with its uncertainty and with
        random fields that agree with the readings.

Assumptions:
    A normal field with one correlation length. The triangles are clearly smaller than
    this length.

Common pitfalls:
    - Near a border and where the surface is strongly bent the standard deviation is not
      the given one, near a border it is larger. ``even=True`` corrects this.
    - The map says nothing about errors of the correlation length. Compare several with
      ``log_evidence``.
    - Readings between the points belong to a triangle and three weights.

Guide: docs/foundations/triangle-surfaces.md

References:
    [EQ-PROC-SURFFIELD-001], [EQ-PROC-SURFFIELD-002], [EQ-INV-LG-005],
    [REF-LINDGREN-RUE-LINDSTROM-2011].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from operator import mul
from random import Random

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    finite_real,
    integer_at_least,
    non_negative_real,
    positive_real,
)
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    cholesky,
    cholesky_solve,
    solve_lower,
    solve_lower_many,
    transpose,
)
from uncertis.numerics.linalg.sparse import COOBuilder
from uncertis.numerics.linalg.sparse_factorization import sparse_cholesky
from uncertis.numerics.surfaces import TriangleSurface, mass_matrix, stiffness

__all__ = ["SurfaceField", "SurfacePrediction"]

Place = int | tuple[int, Sequence[float]]


@dataclass(frozen=True, slots=True)
class SurfacePrediction:
    """A map from readings.

    Attributes:
        values: The expected field at all points.
        mean: The mean of the field that was given or estimated.
        log_evidence: Logarithm of the density of the readings, with this mean. A larger
            value means that the length, the deviation and the noise fit better.
        weights: Weight of every reading in the solution.

    References:
        [EQ-PROC-SURFFIELD-002].

    """

    values: Vector
    mean: float
    log_evidence: float
    weights: Vector
    _field: SurfaceField = field(repr=False)
    _columns: tuple[Vector, ...] = field(repr=False)
    _lower: Matrix = field(repr=False)
    _spread: float = field(repr=False)
    _rows: tuple[dict[int, float], ...] = field(repr=False)
    _errors: Vector = field(repr=False)

    @_equation("EQ-PROC-SURFFIELD-002")
    def deviations(self) -> Vector:
        """Return the standard deviation of the field at all points, given the readings.

        References:
            [EQ-PROC-SURFFIELD-002]. It needs one solution for every point.

        """
        ones = solve_lower(self._lower, (1.0,) * len(self._columns))
        found = []
        parts = solve_lower_many(self._lower, transpose(self._columns))
        for prior, part in zip(self._field.deviations, parts, strict=True):
            value = prior * prior - math.fsum(map(mul, part, part))
            if self._spread > 0.0:
                # The mean was estimated too.
                gap = 1.0 - math.fsum(map(mul, part, ones))
                value += gap * gap * self._spread
            found.append(math.sqrt(max(value, 0.0)))
        return tuple(found)

    @_equation("EQ-INV-LG-005")
    def sample(self, seed: int | RandomStream | None = None) -> Vector:
        """Return one field that could have given the readings.

        Many of them answer questions about the whole surface, like the probability that
        the field crosses a limit somewhere.

        References:
            [EQ-INV-LG-005]. A random field is read with random errors, and the map of
            these readings is replaced by the map of the true ones.

        """
        stream = resolve_stream(seed)
        found = self._field.sample(stream.child("field"))
        generator = stream.child("errors").generator()
        given = tuple(
            math.fsum(w * found[p] for p, w in row.items())
            + error * generator.gauss(0.0, 1.0)
            for row, error in zip(self._rows, self._errors, strict=True)
        )
        level = 0.0
        if self._spread > 0.0:
            ones = cholesky_solve(self._lower, (1.0,) * len(given))
            level = self._spread * math.fsum(map(mul, ones, given))
        weights = cholesky_solve(self._lower, tuple(v - level for v in given))
        return tuple(
            f + v - level - math.fsum(map(mul, weights, column))
            for f, v, column in zip(
                found, self.values, zip(*self._columns, strict=True), strict=True
            )
        )


class SurfaceField:
    """A random field with mean zero on a surface made of triangles.

    Args:
        surface: The surface.
        length: Distance at which the correlation has fallen to about 0.14 in a flat
            piece.
        deviation: Standard deviation, far away from borders and strong bends.
        smoothness: How often the field can be differentiated, roughly; a whole number
            from one on.
        even: Whether the field is scaled so that it has the given standard deviation at
            every point. This needs one solution for every point.

    Raises:
        ValueError: If a number is not positive.

    References:
        [EQ-PROC-SURFFIELD-001], [REF-LINDGREN-RUE-LINDSTROM-2011].

    """

    @_equation("EQ-PROC-SURFFIELD-001")
    @_source("REF-LINDGREN-RUE-LINDSTROM-2011", where=None, relation="background")
    def __init__(
        self,
        surface: TriangleSurface,
        length: float,
        deviation: float = 1.0,
        *,
        smoothness: int = 1,
        even: bool = False,
    ) -> None:
        """Assemble and factor the matrix of the field.

        References:
            [EQ-PROC-SURFFIELD-001], [REF-LINDGREN-RUE-LINDSTROM-2011].

        """
        self.surface = surface
        self.length = positive_real(length, "the length")
        self.deviation = positive_real(deviation, "the deviation")
        self.smoothness = integer_at_least(smoothness, "smoothness")
        nu = self.smoothness
        kappa = math.sqrt(8.0 * nu) / self.length
        builder = COOBuilder((len(surface.points),) * 2)
        builder.extend(stiffness(surface).to_triplets())
        for i, j, mass in mass_matrix(surface).to_triplets():
            builder.add(i, j, kappa * kappa * mass)
        factor = sparse_cholesky(builder.to_csr(), "min_degree")
        if not factor.converged:
            raise ArithmeticError("the matrix of the field is not positive definite")
        self._factor = factor
        # The spread that cancels the largest error of the mesh, see the derivation.
        self._spread = (nu + 1.0) / (2.0 * nu)
        self._between = mass_matrix(surface, self._spread)
        # Variance in the plane: 1 / (4 pi nu kappa^(2 nu)) for noise with the size one.
        self._size = self.deviation * math.sqrt(4.0 * math.pi * nu) * kappa**nu
        self._scales = [1.0] * len(surface.points)
        if even:
            self._scales = [self.deviation / v for v in self._raw_deviations()]
            self.__dict__["deviations"] = (self.deviation,) * len(self._scales)

    @_equation("EQ-PROC-SURFFIELD-001")
    def _smoothed(self, values: Sequence[float], times: int) -> Sequence[float]:
        """Return the solutions of the matrix with the masses in between.

        References:
            [EQ-PROC-SURFFIELD-001].

        """
        found = values
        for k in range(times):
            if k > 0:
                found = self._between.matvec(found)
            found = self._factor.solve(found)
        return found

    @_equation("EQ-PROC-SURFFIELD-001")
    def _row(self, place: Place) -> dict[int, float]:
        """Return the points and weights of a place.

        Raises:
            ValueError: If there is no such place.

        References:
            [EQ-PROC-SURFFIELD-001]. No equation is evaluated.

        """
        if isinstance(place, int) and not isinstance(place, bool):
            if not 0 <= place < len(self.surface.points):
                raise ValueError(f"there is no point {place}")
            return {place: 1.0}
        if not isinstance(place, tuple) or len(place) != 2:
            raise ValueError("a place is a point, or a triangle with three weights")
        triangle, weights = place
        shares = [float(w) for w in weights]
        if (
            not 0 <= triangle < len(self.surface.triangles)
            or len(shares) != 3
            or min(shares) < -1e-9
            or abs(math.fsum(shares) - 1.0) > 1e-9
        ):
            raise ValueError("a triangle needs three weights that add up to one")
        return dict(zip(self.surface.triangles[triangle], shares, strict=True))

    @_equation("EQ-PROC-SURFFIELD-001")
    def covariances(self, place: Place) -> Vector:
        """Return the covariance of the field at a place with that at all points.

        Args:
            place: Number of a point, or a triangle with three weights.

        References:
            [EQ-PROC-SURFFIELD-001].

        """
        return self._column(self._row(place))

    @_equation("EQ-PROC-SURFFIELD-001")
    def _column(self, row: Mapping[int, float]) -> Vector:
        """Return the covariance of a weighted sum of the field with all points.

        References:
            [EQ-PROC-SURFFIELD-001].

        """
        values = [0.0] * len(self._scales)
        for point, weight in row.items():
            values[point] = weight * self._scales[point]
        found = self._smoothed(values, self.smoothness + 1)
        square = self._size * self._size
        return tuple(square * s * v for s, v in zip(self._scales, found, strict=True))

    @_equation("EQ-PROC-SURFFIELD-001")
    def _raw_deviations(self) -> list[float]:
        """Return the standard deviations before the field is made even.

        References:
            [EQ-PROC-SURFFIELD-001].

        """
        count = len(self._scales)
        half, odd = divmod(self.smoothness + 1, 2)
        total = [0.0] * count
        for j in range(count):
            unit = [0.0] * count
            unit[j] = 1.0
            # The covariance is a product of a half on the left and one on the right.
            left = self._smoothed(unit, half)
            load = self._between.matvec(left)
            right = self._factor.solve(load) if odd else left
            total[j] = math.fsum(map(mul, load, right))
        return [self._size * math.sqrt(v) for v in total]

    @cached_property
    @_equation("EQ-PROC-SURFFIELD-001")
    def deviations(self) -> Vector:
        """Return the standard deviation of the field at every point.

        References:
            [EQ-PROC-SURFFIELD-001]. It needs one solution for every point.

        """
        return tuple(self._raw_deviations())

    @_equation("EQ-PROC-SURFFIELD-001")
    def sample(self, seed: int | RandomStream | None = None) -> Vector:
        """Return one random field.

        References:
            [EQ-PROC-SURFFIELD-001].

        """
        generator = resolve_stream(seed).generator()
        half, odd = divmod(self.smoothness + 1, 2)
        if odd:
            values = self._rooted([generator.gauss(0.0, 1.0) for _ in self._scales])
        else:
            values = self._factor.solve(self._noise(generator))
            half -= 1
        for _ in range(half):
            values = self._factor.solve(self._between.matvec(values))
        return tuple(
            self._size * s * v for s, v in zip(self._scales, values, strict=True)
        )

    @_equation("EQ-PROC-SURFFIELD-001")
    def _noise(self, generator: Random) -> list[float]:
        """Return noise whose covariance is the matrix of the masses.

        References:
            [EQ-PROC-SURFFIELD-001]. Every triangle gets three numbers. With the share
            ``s`` its matrix is ``area / 12 ((4 - 3 s) I + s 1 1')``.

        """
        found = [0.0] * len(self._scales)
        single = math.sqrt(4.0 - 3.0 * self._spread)
        for triangle, area in zip(
            self.surface.triangles, self.surface.areas, strict=True
        ):
            size = math.sqrt(area / 12.0)
            draws = [generator.gauss(0.0, 1.0) for _ in range(3)]
            common = (2.0 - single) / 3.0 * math.fsum(draws)
            for point, draw in zip(triangle, draws, strict=True):
                found[point] += size * (single * draw + common)
        return found

    @_equation("EQ-PROC-SURFFIELD-001")
    def _rooted(self, noise: Sequence[float]) -> list[float]:
        """Return noise whose covariance is the inverse of the matrix.

        References:
            [EQ-PROC-SURFFIELD-001]. The equation ``L' z = noise`` is solved.

        """
        factor = self._factor
        starts, rows, data = (
            factor.factor_indptr,
            factor.factor_indices,
            factor.factor_data,
        )
        found = [0.0] * len(noise)
        for j in range(len(noise) - 1, -1, -1):
            first, last = starts[j], starts[j + 1]
            rest = noise[j] - math.fsum(
                data[k] * found[rows[k]] for k in range(first + 1, last)
            )
            found[j] = rest / data[first]
        moved = [0.0] * len(noise)
        for new, old in enumerate(factor.symbolic.permutation):
            moved[old] = found[new]
        return moved

    @_equation("EQ-PROC-SURFFIELD-002")
    @_source("REF-LINDGREN-RUE-LINDSTROM-2011", where=None, relation="background")
    def predict(
        self,
        places: Sequence[Place],
        readings: Sequence[float],
        noise: float | Sequence[float],
        *,
        mean: float | None = 0.0,
    ) -> SurfacePrediction:
        """Return the expected field at all points, given some readings.

        Args:
            places: Numbers of points, or triangles with three weights.
            readings: The readings.
            noise: Standard deviation of the readings, one number or one for each. Zero
                is allowed for exact readings.
            mean: Mean of the field; none if it is to be estimated from the readings.

        Raises:
            ValueError: If the sizes do not fit or readings contradict each other.

        Equation:
            [EQ-PROC-SURFFIELD-002].

        References:
            [EQ-PROC-SURFFIELD-002], [REF-LINDGREN-RUE-LINDSTROM-2011].

        """
        rows = [self._row(place) for place in places]
        given = tuple(map(float, readings))
        finite_entries(given, "readings")
        count = len(rows)
        errors = (
            [non_negative_real(noise, "noise")] * count
            if isinstance(noise, (int, float))
            else [non_negative_real(v, "noise") for v in noise]
        )
        if count == 0 or len(given) != count or len(errors) != count:
            raise ValueError(
                "places, readings and noise need the same number of entries"
            )
        columns = tuple(self._column(row) for row in rows)
        table = [
            [math.fsum(w * column[p] for p, w in row.items()) for column in columns]
            for row in rows
        ]
        spread = tuple(
            tuple(
                0.5 * (table[i][j] + table[j][i])
                + (errors[i] * errors[i] if i == j else 0.0)
                for j in range(count)
            )
            for i in range(count)
        )
        try:
            lower = cholesky(spread)
        except ValueError:
            raise ValueError("two exact readings belong to the same place") from None
        uncertain = 0.0
        if mean is None:
            ones = cholesky_solve(lower, (1.0,) * count)
            uncertain = 1.0 / math.fsum(ones)
            level = uncertain * math.fsum(map(mul, ones, given))
        else:
            level = finite_real(mean, "the mean")
        rest = tuple(v - level for v in given)
        weights = cholesky_solve(lower, rest)
        values = tuple(
            level + math.fsum(w * c[i] for w, c in zip(weights, columns, strict=True))
            for i in range(len(self._scales))
        )
        evidence = math.fsum(
            (
                -0.5 * math.fsum(map(mul, rest, weights)),
                *(-math.log(lower[i][i]) for i in range(count)),
                -0.5 * count * math.log(math.tau),
            )
        )
        return SurfacePrediction(
            values,
            level,
            evidence,
            tuple(weights),
            self,
            columns,
            lower,
            uncertain,
            tuple(rows),
            tuple(errors),
        )
