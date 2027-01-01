"""Surfaces and other submanifolds: how they bend in the space around them.

A sheet of metal can be rolled but not dented without a stretch. The difference is
between two kinds of curvature. The second fundamental form says how a surface bends in
the space around it ([EQ-GEO-SHAPE-001]). Its eigenvalues are the principal curvatures:
the largest and smallest bending and their directions ([EQ-GEO-SHAPE-002]). Products of
them give the curvature that a being inside of the surface can measure; this is the
equation of Gauss ([EQ-GEO-SHAPE-003]).

The same quantities exist for surfaces of any dimension in spaces of any dimension, and
for surfaces that are given by an equation, such as the limit between failure and
safety ([EQ-GEO-SHAPE-004]).

Main entry points:
    ``Submanifold``: given by a function of parameters.
    ``level_set_shape``: given by an equation ``f(x) = c``.
    ``Shape``: tangents, normals, both forms and the curvatures at a point.

Assumptions:
    Functions are smooth and written with operators and
    :class:`~uncertis.numerics.admath`. The space around has the usual lengths.

Common pitfalls:
    - The sign of a principal curvature depends on the side of the normal. Here it is
      positive where the surface bends towards the normal. The product of all of them
      in an even dimension has no such ambiguity.
    - A parametrization can be singular although the surface is smooth, like the poles
      of a sphere. Use another one there.

Guide: docs/foundations/curves-and-surfaces.md

References:
    [EQ-GEO-SHAPE-001], [EQ-GEO-SHAPE-002], [EQ-GEO-SHAPE-003], [EQ-GEO-SHAPE-004],
    [REF-LEE-2018].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least
from uncertis.numerics.differential_algebra import TruncatedSeries
from uncertis.numerics.geometry.charts import CoordinateMap, cartesian
from uncertis.numerics.geometry.curves import Vector, _dot, _without, completed
from uncertis.numerics.linalg import symmetric_eigen

__all__ = ["Shape", "Submanifold", "level_set_shape"]

Matrix = tuple[Vector, ...]


@_equation("EQ-GEO-SHAPE-001")
def _expanded(entry: Any, size: int) -> tuple[float, Vector, Matrix]:
    """Return value, first and second derivatives of a component.

    References:
        [EQ-GEO-SHAPE-001].

    """
    every = range(size)
    if not isinstance(entry, TruncatedSeries):
        zero = (0.0,) * size
        return float(entry), zero, (zero,) * size

    @_equation("EQ-GEO-SHAPE-001")
    def part(*places: int) -> float:
        """Return a derivative.

        References:
            [EQ-GEO-SHAPE-001].

        """
        index = tuple(places.count(i) for i in every)
        scale = math.prod(math.factorial(k) for k in index)
        return scale * float(entry.taylor_coefficient(index))

    return (
        part(),
        tuple(part(i) for i in every),
        tuple(tuple(part(i, j) for j in every) for i in every),
    )


@dataclass(frozen=True, slots=True)
class Shape:
    """How a submanifold lies in space near one of its points.

    Attributes:
        point: The point.
        tangents: Orthonormal vectors along the submanifold.
        normals: Orthonormal vectors across it.
        second: For every normal the second form in the basis of ``tangents``: the
            acceleration along the normal of a curve inside of the submanifold.

    References:
        [EQ-GEO-SHAPE-001], [EQ-GEO-SHAPE-002], [EQ-GEO-SHAPE-003].

    """

    point: Vector
    tangents: Matrix
    normals: Matrix
    second: tuple[Matrix, ...]

    @classmethod
    @_equation("EQ-GEO-SHAPE-004")
    def of_level_set(
        cls,
        point: Sequence[float],
        gradient: Sequence[float],
        hessian: Sequence[Sequence[float]],
    ) -> Shape:
        """Return the shape of a level set from the derivatives of the function.

        The normal points to larger values.

        Raises:
            ArithmeticError: If the gradient is zero.

        References:
            [EQ-GEO-SHAPE-004].

        """
        size = math.hypot(*gradient)
        if size == 0.0:
            raise ArithmeticError("the gradient is zero at this point")
        normal = tuple(v / size for v in gradient)
        tangents = tuple(completed([normal], len(normal))[1:])
        # The two halves of the matrix may differ by rounding or by differences.
        rows = [[_dot(row, t) for row in hessian] for t in tangents]
        second = tuple(
            tuple(
                -0.5 * (_dot(rows[j], s) + _dot(rows[i], t)) / size
                for j, t in enumerate(tangents)
            )
            for i, s in enumerate(tangents)
        )
        return cls(tuple(point), tangents, (normal,), (second,))

    @_equation("EQ-GEO-SHAPE-002")
    @_source("REF-LEE-2018", where=None, relation="background")
    def principal(self, normal: int = 0) -> tuple[Vector, Matrix]:
        """Return the principal curvatures for a normal, and their directions.

        The curvatures are in ascending order. A curvature is one over the radius of the
        circle that fits best, positive if the surface bends towards the normal.

        References:
            [EQ-GEO-SHAPE-002], [REF-LEE-2018].

        """
        values, vectors = symmetric_eigen(self.second[normal])
        size = len(self.point)
        directions = tuple(
            tuple(
                math.fsum(vectors[i][k] * t[a] for i, t in enumerate(self.tangents))
                for a in range(size)
            )
            for k in range(len(values))
        )
        return tuple(values), directions

    @property
    @_equation("EQ-GEO-SHAPE-002")
    def mean_curvature(self) -> Vector:
        """Return the mean curvature as a vector across the submanifold.

        It points in the direction in which the area falls fastest. Its length is the
        mean of the principal curvatures.

        References:
            [EQ-GEO-SHAPE-002].

        """
        m = len(self.tangents)
        means = [math.fsum(h[i][i] for i in range(m)) / m for h in self.second]
        return tuple(
            math.fsum(v * n[a] for v, n in zip(means, self.normals, strict=True))
            for a in range(len(self.point))
        )

    @_equation("EQ-GEO-SHAPE-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    def riemann(self, i: int, j: int, k: int, m: int) -> float:
        """Return a component of the inner curvature in the basis of ``tangents``.

        ``riemann(i, j, j, i)`` is the curvature of the plane of two tangents. For a
        surface in space it is the product of both principal curvatures.

        References:
            [EQ-GEO-SHAPE-003], [REF-LEE-2018].

        """
        return math.fsum(
            sign * h[a][b] * h[c][d]
            for h in self.second
            for sign, a, b, c, d in ((1.0, i, m, j, k), (-1.0, i, k, j, m))
        )

    @property
    @_equation("EQ-GEO-SHAPE-003")
    def scalar_curvature(self) -> float:
        """Return the scalar curvature: twice the sum over all planes of tangents.

        References:
            [EQ-GEO-SHAPE-003].

        """
        pairs = itertools.combinations(range(len(self.tangents)), 2)
        return 2.0 * math.fsum(self.riemann(i, j, j, i) for i, j in pairs)


class Submanifold:
    """A submanifold that is given by a function of parameters.

    Args:
        function: Coordinates in space as a function of the list of parameters.
        dimension: Number of parameters.
        space: Number of coordinates, larger than the number of parameters.

    References:
        [EQ-GEO-SHAPE-001], [REF-LEE-2018].

    """

    __slots__ = ("dimension", "map", "space")

    @_equation("EQ-GEO-SHAPE-001")
    def __init__(
        self,
        function: Callable[[Sequence[Any]], Sequence[Any]],
        dimension: int,
        space: int,
    ) -> None:
        """Store the function as a map between charts.

        References:
            [EQ-GEO-SHAPE-001]. No equation is evaluated.

        """
        self.dimension = integer_at_least(dimension, "dimension")
        self.space = integer_at_least(space, "space", self.dimension + 1)
        self.map = CoordinateMap(cartesian(dimension), cartesian(space), function)

    @_equation("EQ-GEO-SHAPE-001")
    def __call__(self, parameters: Sequence[float]) -> Vector:
        """Return the point for some parameters.

        References:
            [EQ-GEO-SHAPE-001]. No equation is evaluated.

        """
        return tuple(map(float, self.map(tuple(map(float, parameters)))))

    @_equation("EQ-GEO-SHAPE-001")
    @_source("REF-LEE-2018", where=None, relation="background")
    def shape(self, parameters: Sequence[float]) -> Shape:
        """Return tangents, normals and the second form at a point.

        The last normal is chosen so that tangents and normals are right-handed.

        Raises:
            ArithmeticError: If the parametrization is singular at the point.

        References:
            [EQ-GEO-SHAPE-001], [REF-LEE-2018].

        """
        m, n = self.dimension, self.space
        point = self.map.source.point(tuple(map(float, parameters)))
        rows = [_expanded(v, m) for v in self.map.expand(point, 2)]
        finite_entries([(v, a, b) for v, a, b in rows], "the submanifold")
        slopes = [tuple(row[1][i] for row in rows) for i in range(m)]
        tangents: list[Vector] = []
        # Row i holds the components of the i-th slope in the orthonormal basis.
        shares: list[list[float]] = []
        for slope in slopes:
            rest = _without(slope, tangents)
            size = math.hypot(*rest)
            if size <= 1e-13 * math.hypot(*slope) or size == 0.0:
                raise ArithmeticError("the parametrization is singular at this point")
            shares.append([*(_dot(slope, t) for t in tangents), size])
            tangents.append(tuple(v / size for v in rest))
        normals = completed(tangents, n)[m:]
        second = []
        for normal in normals:
            raw = [
                [_dot([row[2][i][j] for row in rows], normal) for j in range(m)]
                for i in range(m)
            ]
            second.append(_in_basis(raw, shares))
        return Shape(
            tuple(row[0] for row in rows),
            tuple(tangents),
            tuple(normals),
            tuple(second),
        )


@_equation("EQ-GEO-SHAPE-001")
def _in_basis(form: Sequence[Sequence[float]], shares: list[list[float]]) -> Matrix:
    """Return ``L^-1 H L^-T`` for a lower triangular matrix with short rows.

    References:
        [EQ-GEO-SHAPE-001].

    """
    size = len(shares)

    @_equation("EQ-GEO-SHAPE-001")
    def forward(columns: Sequence[Sequence[float]]) -> list[list[float]]:
        """Return ``L^-1`` times a matrix that is given by its rows.

        References:
            [EQ-GEO-SHAPE-001].

        """
        done: list[list[float]] = []
        for i in range(size):
            row = [
                (columns[i][j] - math.fsum(shares[i][k] * done[k][j] for k in range(i)))
                / shares[i][i]
                for j in range(size)
            ]
            done.append(row)
        return done

    half = forward(form)
    turned = forward([[half[j][i] for j in range(size)] for i in range(size)])
    return tuple(
        tuple(0.5 * (turned[i][j] + turned[j][i]) for j in range(size))
        for i in range(size)
    )


@_equation("EQ-GEO-SHAPE-004")
@_scientific_method(
    "uncertis.level_set_shape", operation="numerics.geometry.level_set_curvature"
)
def level_set_shape(
    function: Callable[[Sequence[Any]], Any], point: Sequence[float]
) -> Shape:
    """Return the shape of the set on which a function has its value at a point.

    The normal points to larger values. For a limit state that is negative for failure
    a positive curvature bends towards the safe side.

    Args:
        function: A function of the list of coordinates.
        point: A point of the set.

    Raises:
        ArithmeticError: If the gradient is zero.

    Equation:
        [EQ-GEO-SHAPE-004].

    References:
        [EQ-GEO-SHAPE-004].

    """
    n = len(point)
    integer_at_least(n, "number of coordinates", 2)
    given = CoordinateMap(cartesian(n), cartesian(1), lambda x: [function(x)])
    start = given.source.point(tuple(map(float, point)))
    value, slope, bend = _expanded(given.expand(start, 2)[0], n)
    finite_entries((value, slope, bend), "the function")
    return Shape.of_level_set(tuple(map(float, point)), slope, bend)
