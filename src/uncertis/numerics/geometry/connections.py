"""Rules for carrying vectors along curves, and what a round trip changes.

To compare a direction here with a direction there one needs a rule that carries
vectors along a path. A metric gives one such rule, but not the only one. A navigator
who keeps the angle to the north uses another, and in statistics two rules belong
together as a pair ([EQ-GEO-CONNECT-001]). A rule has a torsion, which says that small
parallelograms do not close, and a curvature ([EQ-GEO-CONNECT-002]).

A vector that is carried around a closed path does not return as it was. The pendulum of
Foucault shows it: its plane turns although nothing turns it, because the earth carries
it around a circle. The change is called holonomy ([EQ-GEO-CONNECT-003]).

Main entry points:
    ``Connection``: a rule from components, from a metric, or the dual of another one.
    ``Connection.transport``, ``Connection.holonomy``: the matrix of a path and of a
        closed path.
    ``holonomy_angles``: the angles of a closed path for a metric.

Assumptions:
    The components are smooth and written with operators and
    :class:`~uncertis.numerics.admath`.

Common pitfalls:
    - The first lower index of the components is the direction of the path, the second
      one belongs to the vector. For a rule with torsion the order matters.
    - Angles are only known up to full turns.

Guide: docs/foundations/round-trips.md

References:
    [EQ-GEO-CONNECT-001], [EQ-GEO-CONNECT-002], [EQ-GEO-CONNECT-003],
    [REF-AMARI-NAGAOKA-2000], [REF-LEE-2018].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real
from uncertis.numerics import admath
from uncertis.numerics.autodiff.differentiated import Differentiated
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.geometry import _entries as entries
from uncertis.numerics.geometry._entries import Entry, slope, times, total
from uncertis.numerics.geometry.charts import Chart, Point, variables
from uncertis.numerics.geometry.fields import TensorField
from uncertis.numerics.geometry.geodesics import _linear, _Recorded
from uncertis.numerics.geometry.metrics import Metric
from uncertis.numerics.geometry.tensors import DOWN, UP
from uncertis.numerics.linalg import cholesky, symmetric_eigen
from uncertis.numerics.ode.taylor_series import TaylorFlow

__all__ = ["Connection", "holonomy_angles"]

Matrix = tuple[tuple[float, ...], ...]
Symbols = Callable[[Point, int], list[Entry]]
Carry = Callable[[Sequence[Any], Sequence[Any], Sequence[Any]], list[Any]]


class Connection:
    """A rule that carries vectors along curves.

    Args:
        chart: The coordinates.
        function: Components ``[k][i][j]`` as a function of the list of coordinates: the
            change of the vector ``j`` on a way in the direction ``i`` has the component
            ``k``.

    References:
        [EQ-GEO-CONNECT-001], [REF-LEE-2018].

    """

    __slots__ = ("_carry", "_symbols", "chart")

    @_equation("EQ-GEO-CONNECT-001")
    def __init__(self, chart: Chart, function: Callable[[Sequence[Any]], Any]) -> None:
        """Store the components.

        References:
            [EQ-GEO-CONNECT-001]. No equation is evaluated.

        """
        if not callable(function):
            raise TypeError("a connection needs a function of the coordinates")
        n, known = chart.dimension, Differentiated(function)

        @_equation("EQ-GEO-CONNECT-001")
        def carried(x: Sequence[Any], v: Sequence[Any], w: Sequence[Any]) -> list[Any]:
            """Return the change of a vector on a way with the velocity ``v``.

            References:
                [EQ-GEO-CONNECT-001].

            """
            rows = known(x)
            return [
                -admath.fsum(
                    [rows[k][i][j] * v[i] * w[j] for i in range(n) for j in range(n)]
                )
                for k in range(n)
            ]

        self.chart = chart
        self._symbols: Symbols = lambda point, order: entries.flattened(
            known(variables(point, order)), n, 3
        )
        self._carry: Carry = carried

    @classmethod
    @_equation("EQ-GEO-CONNECT-001")
    def _made(cls, chart: Chart, symbols: Symbols, carry: Carry) -> Connection:
        """Return a connection from its two evaluations.

        References:
            [EQ-GEO-CONNECT-001]. No equation is evaluated.

        """
        found = object.__new__(cls)
        found.chart, found._symbols, found._carry = chart, symbols, carry
        return found

    @classmethod
    @_equation("EQ-GEO-CONNECT-001")
    @_source("REF-LEE-2018", where=None, relation="background")
    def of_metric(cls, metric: Metric) -> Connection:
        """Return the rule of a metric: lengths stay, and there is no torsion.

        Raises:
            ValueError: If the metric is not given by functions.

        References:
            [EQ-GEO-CONNECT-001], [REF-LEE-2018].

        """
        recorded = _Recorded(metric)
        return cls._made(
            metric.chart,
            metric._symbols,
            lambda x, v, w: recorded.carried(x, v, w, False),
        )

    @classmethod
    @_equation("EQ-GEO-CONNECT-001")
    @_source("REF-AMARI-NAGAOKA-2000", where=None, relation="background")
    def of_statistics(
        cls, metric: Metric, cubic: Callable[[Sequence[Any]], Any], alpha: float
    ) -> Connection:
        """Return a member of the family that belongs to a symmetric cubic tensor.

        With the metric of Fisher and the third moments of the score, ``alpha = 1``
        is the rule of exponential families and ``alpha = -1`` that of mixtures. The
        rules for ``alpha`` and ``-alpha`` are dual to each other.

        Args:
            metric: The metric.
            cubic: Components ``[i][j][k]`` of the tensor as a function of the
                coordinates, symmetric in all indices.
            alpha: Number of the member; zero gives the rule of the metric.

        References:
            [EQ-GEO-CONNECT-001], [REF-AMARI-NAGAOKA-2000].

        """
        n, chart, recorded = metric.chart.dimension, metric.chart, _Recorded(metric)
        weight, known = 0.5 * finite_real(alpha, "alpha"), Differentiated(cubic)

        @_equation("EQ-GEO-CONNECT-001")
        def symbols(point: Point, order: int) -> list[Entry]:
            """Return the components as power series.

            References:
                [EQ-GEO-CONNECT-001].

            """
            own = metric._symbols(point, order)
            inverse = metric.inverse.expand(point, order)
            third = entries.flattened(known(variables(point, order)), n, 3)
            return [
                total(
                    (
                        own[(k * n + i) * n + j],
                        *(
                            times(
                                -weight,
                                times(inverse[k * n + m], third[(i * n + j) * n + m]),
                            )
                            for m in range(n)
                        ),
                    )
                )
                for k, i, j in itertools.product(range(n), repeat=3)
            ]

        @_equation("EQ-GEO-CONNECT-001")
        def carried(x: Sequence[Any], v: Sequence[Any], w: Sequence[Any]) -> list[Any]:
            """Return the change of a vector on a way with the velocity ``v``.

            References:
                [EQ-GEO-CONNECT-001].

            """
            own = recorded.carried(x, v, w, True)
            third, matrix = known(x), recorded.at(x)[0]
            right = [
                weight
                * admath.fsum(
                    [third[i][j][m] * v[i] * w[j] for i in range(n) for j in range(n)]
                )
                for m in range(n)
            ]
            extra = _linear(matrix, right, True)
            return [a + b for a, b in zip(own, extra, strict=True)]

        return cls._made(chart, symbols, carried)

    @_equation("EQ-GEO-CONNECT-001")
    @_source("REF-AMARI-NAGAOKA-2000", where=None, relation="background")
    def dual(self, metric: Metric) -> Connection:
        """Return the rule that keeps products together with this one.

        If one vector is carried by this rule and another one by the dual rule, their
        scalar product does not change.

        Raises:
            ValueError: If the metric belongs to another chart.

        References:
            [EQ-GEO-CONNECT-001], [REF-AMARI-NAGAOKA-2000].

        """
        if metric.chart != self.chart:
            raise ValueError("the metric must belong to the same chart")
        n, recorded = self.chart.dimension, _Recorded(metric)

        @_equation("EQ-GEO-CONNECT-001")
        def symbols(point: Point, order: int) -> list[Entry]:
            """Return the components as power series.

            References:
                [EQ-GEO-CONNECT-001].

            """
            own = self._symbols(point, order)
            rows = metric.tensor.expand(point, order + 1)
            inverse = metric.inverse.expand(point, order)
            lowered = {
                (i, j, k): total(
                    (
                        slope(rows[j * n + k], i),
                        *(
                            times(-1, times(rows[m * n + k], own[(m * n + i) * n + j]))
                            for m in range(n)
                        ),
                    )
                )
                for i, j, k in itertools.product(range(n), repeat=3)
            }
            return [
                total(times(inverse[k * n + m], lowered[i, m, j]) for m in range(n))
                for k, i, j in itertools.product(range(n), repeat=3)
            ]

        @_equation("EQ-GEO-CONNECT-001")
        def carried(x: Sequence[Any], v: Sequence[Any], w: Sequence[Any]) -> list[Any]:
            """Return the change of a vector on a way with the velocity ``v``.

            References:
                [EQ-GEO-CONNECT-001].

            """
            matrix, slopes = recorded.at(x)
            low = [
                admath.fsum([a * b for a, b in zip(row, w, strict=True)])
                for row in matrix
            ]
            right = []
            for j in range(n):
                unit = [float(i == j) for i in range(n)]
                moved = self._carry(x, v, unit)
                right.append(
                    -admath.fsum(
                        [
                            *(
                                slopes[i][j][k] * v[i] * w[k]
                                for i in range(n)
                                for k in range(n)
                            ),
                            *(a * b for a, b in zip(low, moved, strict=True)),
                        ]
                    )
                )
            return _linear(matrix, right, False)

        return self._made(self.chart, symbols, carried)

    @_equation("EQ-GEO-CONNECT-001")
    def symbols(self, point: Sequence[Any]) -> Any:
        """Return the components ``[k][i][j]`` at a point.

        References:
            [EQ-GEO-CONNECT-001].

        """
        place = self.chart.point(point)
        numbers = [entries.number(v) for v in self._symbols(place, 0)]
        if not isinstance(place[0], Fraction):
            numbers = [float(v) for v in numbers]
        return entries.nested(numbers, self.chart.dimension, 3)

    @property
    @_equation("EQ-GEO-CONNECT-002")
    def torsion(self) -> TensorField:
        """Return the torsion, the part of the components that changes sign.

        References:
            [EQ-GEO-CONNECT-002].

        """
        n = self.chart.dimension

        @_equation("EQ-GEO-CONNECT-002")
        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the components as power series.

            References:
                [EQ-GEO-CONNECT-002].

            """
            own = self._symbols(point, order)
            return [
                total((own[(k * n + i) * n + j], times(-1, own[(k * n + j) * n + i])))
                for k, i, j in itertools.product(range(n), repeat=3)
            ]

        return TensorField._made(self.chart, UP + DOWN + DOWN, expansion)

    @property
    @_equation("EQ-GEO-CONNECT-002")
    @_source("REF-LEE-2018", where=None, relation="background")
    def curvature(self) -> TensorField:
        """Return the curvature ``R^i_jkm``, with the signs of ``Metric.riemann``.

        References:
            [EQ-GEO-CONNECT-002], [REF-LEE-2018].

        """
        n = self.chart.dimension

        @_equation("EQ-GEO-CONNECT-002")
        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the components as power series.

            References:
                [EQ-GEO-CONNECT-002].

            """
            own = self._symbols(point, order + 1)
            found: list[Entry] = [0] * n**4
            for i, j in itertools.product(range(n), repeat=2):
                for k, m in itertools.combinations(range(n), 2):
                    terms = [
                        slope(own[(i * n + m) * n + j], k),
                        times(-1, slope(own[(i * n + k) * n + j], m)),
                    ]
                    for p in range(n):
                        one, two = own[(i * n + k) * n + p], own[(p * n + m) * n + j]
                        terms.append(times(one, two))
                        one, two = own[(i * n + m) * n + p], own[(p * n + k) * n + j]
                        terms.append(times(-1, times(one, two)))
                    value = total(terms)
                    found[((i * n + j) * n + k) * n + m] = value
                    found[((i * n + j) * n + m) * n + k] = times(-1, value)
            return found

        return TensorField._made(self.chart, UP + DOWN * 3, expansion)

    @_equation("EQ-GEO-CONNECT-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    def transport(
        self,
        curve: Callable[[Any], Sequence[Any]],
        duration: float,
        *,
        start: float = 0.0,
        tolerance: float = 1e-16,
    ) -> Matrix:
        """Return the matrix that carries vectors along a curve.

        Args:
            curve: Coordinates as functions of a parameter, written with operators and
                ``admath``.
            duration: Length of the interval of the parameter.
            start: Value of the parameter at the start.
            tolerance: Relative truncation error of a step.

        Raises:
            ValueError: If the curve has another number of coordinates.

        Equation:
            [EQ-GEO-CONNECT-003].

        References:
            [EQ-GEO-CONNECT-003], [REF-LEE-2018].

        """
        n = self.chart.dimension
        path = trace_program(lambda t: list(curve(t[0])), 1)
        if len(path.outputs) != n:
            raise ValueError("the curve needs one value per coordinate")
        slopes = path.jacobian([0])
        flow = TaylorFlow(
            lambda t, w: self._carry(path.evaluate([t]), slopes.evaluate([t]), w),
            n,
            tolerance=tolerance,
        )
        found = flow.integrate(
            [0.0] * n,
            finite_real(duration, "the duration"),
            start=finite_real(start, "the start"),
            tangents=[[float(i == j) for j in range(n)] for i in range(n)],
            dense=False,
        )
        return tuple(tuple(row) for row in found.derivative or ())

    @_equation("EQ-GEO-CONNECT-003")
    def holonomy(
        self,
        loop: Callable[[Any], Sequence[Any]],
        duration: float,
        *,
        start: float = 0.0,
    ) -> Matrix:
        """Return the matrix of a round trip along a closed curve.

        Coordinates that are angles may differ by full turns at the ends if the
        components have this period.

        Raises:
            ValueError: If the curve does not end where it began.

        References:
            [EQ-GEO-CONNECT-003].

        """
        path = trace_program(lambda t: list(loop(t[0])), 1)
        ends = [
            self.chart.point([float(v) for v in path.evaluate([t])])
            for t in (start, start + duration)
        ]
        size = 1.0 + max(abs(float(v)) for v in ends[0])
        for a, b in zip(*ends, strict=True):
            if abs(math.remainder(float(b) - float(a), math.tau)) > 1e-9 * size:
                raise ValueError("the curve is not closed")
        one, two = (
            [float(entries.number(v)) for v in self._symbols(end, 0)] for end in ends
        )
        large = max(1e-300, *map(abs, one), *map(abs, two))
        if max(abs(a - b) for a, b in zip(one, two, strict=True)) > 1e-8 * large:
            raise ValueError("the curve is not closed")
        return self.transport(loop, duration, start=start)


@_equation("EQ-GEO-CONNECT-003")
@_source("REF-LEE-2018", where=None, relation="background")
@_scientific_method("uncertis.holonomy_angles", operation="numerics.geometry.holonomy")
def holonomy_angles(
    metric: Metric,
    loop: Callable[[Any], Sequence[Any]],
    duration: float,
    *,
    start: float = 0.0,
) -> tuple[float, ...]:
    """Return the angles by which a round trip turns the vectors at its start.

    On a surface there is one angle, between minus and plus a half turn. It is positive
    for a turn from the first coordinate to the second one and equals the integral of
    the curvature over the enclosed area, up to full turns. In more dimensions the
    angles of the planes that are turned are returned without a sign, the largest one
    first.

    Raises:
        ValueError: If the curve is not closed or the metric not positive definite.

    Equation:
        [EQ-GEO-CONNECT-003].

    References:
        [EQ-GEO-CONNECT-003], [REF-LEE-2018].

    """
    moved = Connection.of_metric(metric).holonomy(loop, duration, start=start)
    n = metric.chart.dimension
    path = trace_program(lambda t: list(loop(t[0])), 1)
    point = tuple(float(v) for v in path.evaluate([start]))
    rows = metric.tensor.at(point).nested()
    lower = cholesky(tuple(tuple(float(v) for v in row) for row in rows))
    # In orthonormal components the matrix is L' M L'^-1.
    left = [
        [math.fsum(lower[k][i] * moved[k][j] for k in range(i, n)) for j in range(n)]
        for i in range(n)
    ]
    turned = []
    for row in left:
        z = [0.0] * n
        for j in range(n):
            z[j] = (row[j] - math.fsum(z[k] * lower[j][k] for k in range(j))) / lower[
                j
            ][j]
        turned.append(z)
    if n == 2:
        return (math.atan2(turned[1][0] - turned[0][1], turned[0][0] + turned[1][1]),)
    even = tuple(
        tuple(0.5 * (turned[i][j] + turned[j][i]) for j in range(n)) for i in range(n)
    )
    # The symmetric part has the cosine of every angle twice.
    cosines = sorted(symmetric_eigen(even)[0])
    odd = [[0.5 * (turned[i][j] - turned[j][i]) for j in range(n)] for i in range(n)]
    sines = sorted(
        symmetric_eigen(
            tuple(
                tuple(math.fsum(a * b for a, b in zip(p, q, strict=True)) for q in odd)
                for p in odd
            )
        )[0],
        reverse=True,
    )
    angles = []
    for k in range(n // 2):
        cosine = 0.5 * (cosines[2 * k] + cosines[2 * k + 1])
        # The sine belongs to the same plane if it fits to the cosine.
        wanted = 1.0 - cosine * cosine
        fit = sines[min(range(n), key=[abs(v - wanted) for v in sines].__getitem__)]
        angles.append(math.atan2(math.sqrt(max(fit, 0.0)), cosine))
    return tuple(sorted(angles, reverse=True))
