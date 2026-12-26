"""How neighbouring geodesics spread, and where a geodesic stops being the shortest way.

Two ships leave the equator on parallel courses due north. They come nearer to each
other and meet at the pole. On a saddle they would move apart. The rate is the
curvature: the distance vector of neighbouring geodesics obeys a linear equation, the
equation of Jacobi ([EQ-GEO-JACOBI-001]).

Where geodesics from one point meet again to first order lies a conjugate point. Behind
the first one a geodesic is certainly not the shortest way any more
([EQ-GEO-JACOBI-002]). The points are found by counting half turns of a matrix, so that
points of any multiplicity are found and none between two samples is missed
([EQ-GEO-JACOBI-003]).

Main entry points:
    ``GeodesicSpread``: changes of a geodesic with its start and velocity, and its
        conjugate points.

Assumptions:
    The metric is positive definite and given by functions, as for ``GeodesicFlow``.

Common pitfalls:
    - A geodesic without a conjugate point need not be the shortest way. On a cylinder
      there are none, and still a long way around is no shortest one.
    - The spread is a statement of first order. Large differences need two geodesics.

Guide: docs/foundations/curves-and-surfaces.md

References:
    [EQ-GEO-JACOBI-001], [EQ-GEO-JACOBI-002], [EQ-GEO-JACOBI-003], [REF-LEE-2018].

"""

from __future__ import annotations

import cmath
import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real, positive_real
from uncertis.numerics.geometry.charts import Point
from uncertis.numerics.geometry.geodesics import GeodesicFlow
from uncertis.numerics.geometry.tensors import UP, Tensor, tensor
from uncertis.numerics.linalg import cholesky, lu_solve, symmetric_eigen

__all__ = ["ConjugatePoint", "GeodesicSpread"]

Matrix = tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class ConjugatePoint:
    """A point where geodesics from the start meet again to first order.

    Attributes:
        time: Value of the parameter.
        multiplicity: Number of independent directions in which they meet.
        point: Coordinates.

    References:
        [EQ-GEO-JACOBI-002].

    """

    time: float
    multiplicity: int
    point: Point


class GeodesicSpread:
    """A geodesic together with all its neighbours to first order.

    Args:
        flow: Geodesics of a metric.
        velocity: Vector at the start.
        duration: Length of the interval of the parameter, positive.

    Raises:
        ArithmeticError: If the curve reaches a singularity.
        ValueError: If the metric is not positive definite or the velocity zero.

    References:
        [EQ-GEO-JACOBI-001], [REF-LEE-2018].

    """

    __slots__ = ("_begin", "_n", "_recorded", "_steps", "_times", "chart", "duration")

    @_equation("EQ-GEO-JACOBI-001")
    @_source("REF-LEE-2018", where=None, relation="background")
    def __init__(
        self, flow: GeodesicFlow, velocity: Tensor, duration: float = 1.0
    ) -> None:
        """Integrate the geodesic with its derivatives.

        References:
            [EQ-GEO-JACOBI-001], [REF-LEE-2018].

        """
        self.duration = positive_real(duration, "the duration")
        x, v = flow._vector(velocity)
        if not flow._definite(x):
            raise ValueError("the metric must be positive definite")
        if not any(v):
            raise ValueError("the velocity must not be zero")
        n = self._n = len(x)
        self.chart = flow.metric.chart
        self._recorded = flow._recorded
        # A change of the start with a carried velocity, then changes of the velocity.
        columns = []
        for i in range(n):
            unit = [float(i == j) for j in range(n)]
            rate = [float(w) for w in self._recorded.carried(x, v, unit, True)]
            columns.append([*unit, *rate])
        columns += [[0.0] * n + [float(i == j) for j in range(n)] for i in range(n)]
        tangents = [[c[i] for c in columns] for i in range(2 * n)]
        self._begin = list(x)
        self._steps = list(
            flow._flow("geodesic", True).steps(
                [*x, *v], self.duration, tangents=tangents
            )
        )
        self._times = [step.time for step in self._steps]

    @_equation("EQ-GEO-JACOBI-001")
    def _state(self, time: float) -> tuple[list[float], list[float], list[list[float]]]:
        """Return position, velocity and all derivatives at a time.

        References:
            [EQ-GEO-JACOBI-001].

        """
        n = self._n
        t = finite_real(time, "the time")
        if not -1e-12 * self.duration <= t <= self.duration * (1.0 + 1e-12):
            raise ValueError("the time lies outside of the interval")
        step = self._steps[max(bisect_right(self._times, t) - 1, 0)]
        values = step.at(t - step.time)
        rest = values[2 * n :]
        rows = [rest[2 * n * i : 2 * n * (i + 1)] for i in range(2 * n)]
        return values[:n], values[n : 2 * n], rows

    @_equation("EQ-GEO-JACOBI-001")
    def change(
        self,
        time: float,
        start: Sequence[float] | None = None,
        rate: Sequence[float] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return how the geodesic changes at a time, and at which rate.

        Args:
            time: Value of the parameter.
            start: Change of the starting point; none by default.
            rate: Change of the velocity, apart from that of carrying it along with the
                starting point; none by default.

        Raises:
            ValueError: If a vector has the wrong length or the time lies outside.

        Equation:
            [EQ-GEO-JACOBI-001].

        References:
            [EQ-GEO-JACOBI-001].

        """
        n = self._n
        first = [0.0] * n if start is None else list(map(float, start))
        second = [0.0] * n if rate is None else list(map(float, rate))
        if len(first) != n or len(second) != n:
            raise ValueError("a change needs one entry for every coordinate")
        x, v, rows = self._state(time)
        moved = [
            math.fsum(a * b for a, b in zip(row, (*first, *second), strict=True))
            for row in rows
        ]
        carried = self._recorded.carried(x, v, moved[:n], True)
        turned = [a - float(b) for a, b in zip(moved[n:], carried, strict=True)]
        return tensor(self.chart, x, UP, moved[:n]), tensor(self.chart, x, UP, turned)

    @_equation("EQ-GEO-JACOBI-003")
    def _pair(self, time: float) -> tuple[Matrix, Matrix]:
        """Return the fields that vanish at the start, and their rates.

        Both are given in an orthonormal basis at the point.

        References:
            [EQ-GEO-JACOBI-003].

        """
        n = self._n
        x, v, rows = self._state(time)
        half = cholesky(
            tuple(tuple(float(g) for g in row) for row in self._recorded.at(x)[0])
        )
        fields: list[tuple[float, ...]] = []
        rates: list[tuple[float, ...]] = []
        for k in range(n, 2 * n):
            field = [rows[i][k] for i in range(n)]
            carried = self._recorded.carried(x, v, field, True)
            rate = [rows[n + i][k] - float(c) for i, c in enumerate(carried)]
            for found, vector in ((fields, field), (rates, rate)):
                found.append(
                    tuple(
                        math.fsum(half[i][j] * vector[i] for i in range(j, n))
                        for j in range(n)
                    )
                )
        return tuple(zip(*fields, strict=True)), tuple(zip(*rates, strict=True))

    @_equation("EQ-GEO-JACOBI-001")
    def spread(self, time: float) -> tuple[float, ...]:
        """Return by which factors neighbouring geodesics spread, against flat space.

        One means the same as in flat space, less that they come nearer to each other. A
        zero belongs to a conjugate point. One of the factors is always one: along the
        geodesic nothing spreads.

        References:
            [EQ-GEO-JACOBI-001]. The singular values of the derivative of the
            exponential map, in ascending order.

        """
        t = positive_real(time, "the time")
        fields, start = self._pair(t)[0], self._recorded.at(self._begin)[0]
        # Lengths of the velocities are measured at the start.
        lower = cholesky(tuple(tuple(float(g) for g in row) for row in start))
        rows = []
        for row in fields:
            # Solve z L' = row from the last column on.
            z = [0.0] * self._n
            for j in range(self._n):
                z[j] = (
                    row[j] - math.fsum(z[k] * lower[j][k] for k in range(j))
                ) / lower[j][j]
            rows.append(z)
        square = tuple(
            tuple(math.fsum(a * b for a, b in zip(p, q, strict=True)) for q in rows)
            for p in rows
        )
        values = symmetric_eigen(square)[0]
        return tuple(math.sqrt(max(v, 0.0)) / t for v in values)

    @_equation("EQ-GEO-JACOBI-002")
    @_equation("EQ-GEO-JACOBI-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    def conjugate_points(self) -> tuple[ConjugatePoint, ...]:
        """Return all conjugate points of the start within the interval.

        If there is one before the end, the geodesic is not the shortest way.

        References:
            [EQ-GEO-JACOBI-002], [EQ-GEO-JACOBI-003], [REF-LEE-2018].

        """
        unit = 0.25 * self.duration
        grid = []
        for step in self._steps:
            grid += [step.time + step.length * k / 8.0 for k in range(1, 9)]
        grid = [t for t in grid if t < self.duration] + [self.duration]
        before = grid[0] * 1e-3
        angle, count = self._turns(before, unit)
        total, found = angle, 0
        times: list[float] = []

        @_equation("EQ-GEO-JACOBI-003")
        def advanced(start: float, first: float, end: float) -> tuple[float, float]:
            """Return the angle at the end and its growth since the start.

            References:
                [EQ-GEO-JACOBI-003].

            """
            last = self._turns(end, unit)[0]
            growth = math.remainder(last - first, math.tau)
            if abs(growth) > 0.5 and end - start > 1e-9 * self.duration:
                middle = 0.5 * (start + end)
                half, one = advanced(start, first, middle)
                _, two = advanced(middle, half, end)
                return last, one + two
            return last, growth

        for time in grid:
            last, growth = advanced(before, angle, time)
            ahead = total + growth
            passed = round((ahead - self._turns(time, unit)[1]) / math.pi)
            for number in range(found + 1, passed + 1):
                low, high = before, time
                while high - low > 1e-15 * self.duration:
                    middle = 0.5 * (low + high)
                    if middle in {low, high}:
                        break
                    more = total + advanced(before, angle, middle)[1]
                    seen = round((more - self._turns(middle, unit)[1]) / math.pi)
                    low, high = (low, middle) if seen >= number else (middle, high)
                times.append(0.5 * (low + high))
            before, angle, total, found = time, last, ahead, max(found, passed)
        points: list[ConjugatePoint] = []
        for time in times:
            if points and time - points[-1].time <= 1e-8 * self.duration:
                old = points.pop()
                points.append(ConjugatePoint(old.time, old.multiplicity + 1, old.point))
            else:
                points.append(ConjugatePoint(time, 1, tuple(self._state(time)[0])))
        return tuple(points)

    @_equation("EQ-GEO-JACOBI-003")
    def _turns(self, time: float, unit: float) -> tuple[float, float]:
        """Return the angle of a determinant, and the sum of angles below a half turn.

        References:
            [EQ-GEO-JACOBI-003].

        """
        fields, rates = self._pair(time)
        n = self._n
        rows = [
            [complex(b, a / unit) for a, b in zip(p, q, strict=True)]
            for p, q in zip(fields, rates, strict=True)
        ]
        angle = 0.0
        for i in range(n):
            k = max(range(i, n), key=[abs(row[i]) for row in rows].__getitem__)
            if k != i:
                rows[i], rows[k] = rows[k], [-v for v in rows[i]]
            angle += cmath.phase(rows[i][i])
            for r in range(i + 1, n):
                share = rows[r][i] / rows[i][i]
                rows[r] = [a - share * b for a, b in zip(rows[r], rows[i], strict=True)]
        # Eigenvalues of rates / fields are cotangents of the angles.
        turned = tuple(zip(*fields, strict=True))
        try:
            ratio = [lu_solve(turned, row) for row in rates]
        except (ValueError, ArithmeticError):
            # Exactly at a conjugate point; a tiny step does not change the count.
            return self._turns(time * (1.0 + 1e-14), unit)
        square = tuple(
            tuple(0.5 * unit * (ratio[i][j] + ratio[j][i]) for j in range(n))
            for i in range(n)
        )
        values = symmetric_eigen(square)[0]
        return angle, math.fsum(math.atan2(1.0, v) for v in values)
