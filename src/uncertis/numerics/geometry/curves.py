"""Curves in space: how they bend and twist, and how frames move along them.

A road, a cable, the path of a tool and the orbit of a satellite are curves. Their shape
does not depend on how fast they are traversed or where they lie. It is given by
curvatures: one number in the plane, curvature and torsion in space, and ``n - 1``
numbers in ``n`` dimensions ([EQ-GEO-CURVE-001]). They come with a frame that moves
along the curve. Conversely, the curvatures as functions of the length determine the
curve up to its position ([EQ-GEO-CURVE-002]).

Where a curve is straight for a moment the frame of the curvatures does not exist, and
it can turn wildly nearby. For a tool or a camera one wants a frame that turns as little
as possible. It exists everywhere ([EQ-GEO-CURVE-003]).

Main entry points:
    ``Curve``: points, derivatives, length, frames and curvatures.
    ``curve_from_curvatures``: the curve with given curvatures.
    ``Curve.quiet_frame``: a frame without unnecessary turns.

Assumptions:
    The function is smooth and written with operators and
    :class:`~uncertis.numerics.admath`. The speed is nowhere zero.

Common pitfalls:
    - All curvatures but the last one are positive by definition. The last one has a
      sign: positive for a turn to the left in the plane and for a right-handed screw
      in space.
    - The quiet frame does not return to its start on a closed curve. The angle that is
      left is a property of the curve.

Guide: docs/foundations/curves-and-surfaces.md

References:
    [EQ-GEO-CURVE-001], [EQ-GEO-CURVE-002], [EQ-GEO-CURVE-003], [REF-LEE-2018].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    finite_real,
    integer_at_least,
    positive_real,
)
from uncertis.numerics.differential_algebra import TruncatedSeries
from uncertis.numerics.geometry import _entries as entries
from uncertis.numerics.geometry.charts import CoordinateMap, cartesian
from uncertis.numerics.ode.taylor_series import TaylorFlow, TaylorSolution
from uncertis.numerics.quadrature.gauss_kronrod import gauss_kronrod

__all__ = ["Curve", "CurveFrame", "ShapedCurve", "curve_from_curvatures"]

Vector = tuple[float, ...]


@_equation("EQ-GEO-CURVE-001")
def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the scalar product.

    References:
        [EQ-GEO-CURVE-001].

    """
    return math.fsum(map(mul, a, b))


@_equation("EQ-GEO-CURVE-001")
def _without(vector: Sequence[float], basis: Sequence[Vector]) -> list[float]:
    """Return the part of a vector that is orthogonal to an orthonormal basis.

    The projection is repeated once, which removes the rounding errors of the first one.

    References:
        [EQ-GEO-CURVE-001].

    """
    rest = list(vector)
    for _ in range(2):
        for b in basis:
            share = _dot(rest, b)
            rest = [v - share * w for v, w in zip(rest, b, strict=True)]
    return rest


@_equation("EQ-GEO-CURVE-001")
def completed(basis: Sequence[Vector], dimension: int) -> list[Vector]:
    """Return an orthonormal basis of the space that begins with the given vectors.

    The last vector is chosen so that the basis is right-handed.

    References:
        [EQ-GEO-CURVE-001].

    """
    found = [tuple(v) for v in basis]
    while len(found) < dimension:
        rests = [
            _without([float(i == j) for j in range(dimension)], found)
            for i in range(dimension)
        ]
        best = max(rests, key=lambda r: _dot(r, r))
        size = math.hypot(*best)
        found.append(tuple(v / size for v in best))
    if float(entries.determinant(found)) < 0.0 and len(basis) < dimension:
        found[-1] = tuple(-v for v in found[-1])
    return found


@_equation("EQ-GEO-CURVE-001")
def _coefficient(entry: Any, order: int) -> float:
    """Return a coefficient of a coordinate as a power series of the parameter.

    References:
        [EQ-GEO-CURVE-001].

    """
    if isinstance(entry, TruncatedSeries):
        return float(entry.taylor_coefficient((order,)))
    return float(entry) if order == 0 else 0.0


@dataclass(frozen=True, slots=True)
class CurveFrame:
    """The frame of a curve at a point.

    Attributes:
        point: The point.
        vectors: Orthonormal vectors. The first one is the direction of the curve; each
            further one is the direction in which the span of the earlier ones turns.
        curvatures: How fast the frame turns per unit of length, one number for every
            pair of neighbouring vectors.
        speed: Length per unit of the parameter.

    References:
        [EQ-GEO-CURVE-001].

    """

    point: Vector
    vectors: tuple[Vector, ...]
    curvatures: Vector
    speed: float


class Curve:
    """A curve in space.

    Args:
        function: Coordinates as a function of the parameter.
        dimension: Number of coordinates, at least two.

    References:
        [EQ-GEO-CURVE-001], [REF-LEE-2018].

    """

    __slots__ = ("_map", "dimension")

    @_equation("EQ-GEO-CURVE-001")
    def __init__(
        self, function: Callable[[Any], Sequence[Any]], dimension: int
    ) -> None:
        """Store the function.

        References:
            [EQ-GEO-CURVE-001]. No equation is evaluated.

        """
        if not callable(function):
            raise TypeError("a curve needs a function of its parameter")
        self.dimension = integer_at_least(dimension, "dimension", 2)
        self._map = CoordinateMap(
            cartesian(1), cartesian(self.dimension), lambda t: function(t[0])
        )

    @_equation("EQ-GEO-CURVE-001")
    def derivatives(self, parameter: float, order: int) -> tuple[Vector, ...]:
        """Return the point and the derivatives up to an order.

        References:
            [EQ-GEO-CURVE-001].

        """
        t = finite_real(parameter, "the parameter")
        rows = self._map.expand((t,), integer_at_least(order, "order", 0))
        found = []
        for k in range(order + 1):
            row = tuple(math.factorial(k) * _coefficient(v, k) for v in rows)
            finite_entries(row, "the curve")
            found.append(row)
        return tuple(found)

    @_equation("EQ-GEO-CURVE-001")
    def __call__(self, parameter: float) -> Vector:
        """Return the point at a value of the parameter.

        References:
            [EQ-GEO-CURVE-001]. No equation is evaluated.

        """
        return self.derivatives(parameter, 0)[0]

    @_equation("EQ-GEO-CURVE-001")
    @_source("REF-LEE-2018", where=None, relation="background")
    def frame(self, parameter: float) -> CurveFrame:
        """Return the frame and the curvatures at a value of the parameter.

        Raises:
            ArithmeticError: If the first ``n - 1`` derivatives do not span as many
                directions, for example where a curve in space is straight.

        References:
            [EQ-GEO-CURVE-001], [REF-LEE-2018].

        """
        n = self.dimension
        rows = self.derivatives(parameter, n)
        basis: list[Vector] = []
        sizes: list[float] = []
        for row in rows[1:n]:
            rest = _without(row, basis)
            size = math.hypot(*rest)
            if size <= 1e-13 * math.hypot(*row) or size == 0.0:
                raise ArithmeticError("the curve has no frame at this point")
            basis.append(tuple(v / size for v in rest))
            sizes.append(size)
        last = completed(basis, n)[-1]
        sizes.append(_dot(rows[n], last))
        speed = sizes[0]
        curvatures = tuple(
            b / a / speed for a, b in zip(sizes, sizes[1:], strict=False)
        )
        return CurveFrame(rows[0], (*basis, last), curvatures, speed)

    @_equation("EQ-GEO-CURVE-001")
    def length(self, start: float, end: float) -> float:
        """Return the length between two values of the parameter.

        References:
            [EQ-GEO-CURVE-001].

        """
        a, b = finite_real(start, "start"), finite_real(end, "end")

        @_equation("EQ-GEO-CURVE-001")
        def speed(t: float) -> float:
            """Return the speed.

            References:
                [EQ-GEO-CURVE-001].

            """
            return math.hypot(*self.derivatives(t, 1)[1])

        if a == b:
            return 0.0
        sign = 1.0 if a < b else -1.0
        found = gauss_kronrod(speed, min(a, b), max(a, b), rel_tol=1e-13)
        return sign * found.value

    @_equation("EQ-GEO-CURVE-003")
    def quiet_frame(
        self,
        start: float,
        end: float,
        *,
        frame: Sequence[Sequence[float]] | None = None,
        tolerance: float = 1e-10,
    ) -> tuple[Vector, ...]:
        """Move a frame along the curve without a turn about the curve.

        Args:
            start: Value of the parameter at which the frame is given.
            end: Value of the parameter to which it is moved.
            frame: Orthonormal vectors at the start, the first one along the curve. By
                default some frame is chosen.
            tolerance: Allowed error of a component.

        Raises:
            ArithmeticError: If the tolerance is not reached.
            ValueError: If the vectors are no such frame.

        Equation:
            [EQ-GEO-CURVE-003].

        References:
            [EQ-GEO-CURVE-003].

        """
        n = self.dimension
        a, b = finite_real(start, "start"), finite_real(end, "end")
        positive_real(tolerance, "tolerance")
        first = self.derivatives(a, 1)[1]
        size = math.hypot(*first)
        along = tuple(v / size for v in first)
        if frame is None:
            given = completed([along], n)
        else:
            given = [tuple(map(float, row)) for row in frame]
            fits = len(given) == n and all(
                abs(_dot(u, v) - (i == j)) <= 1e-9
                for i, u in enumerate(given)
                for j, v in enumerate(given)
            )
            if not fits or 1.0 - _dot(given[0], along) > 1e-9:
                raise ValueError(
                    "the frame must be orthonormal and begin along the curve"
                )
        steps, before = 8, self._reflected(a, b, given, 4)
        while steps <= 65536:
            now = self._reflected(a, b, given, steps)
            # The error of the method falls with the fourth power of the step.
            better = [
                [y + (y - x) / 15.0 for x, y in zip(p, q, strict=True)]
                for p, q in zip(before, now, strict=True)
            ]
            error = max(
                abs(y - x)
                for p, q in zip(before, now, strict=True)
                for x, y in zip(p, q, strict=True)
            )
            if error <= 15.0 * tolerance:
                basis: list[Vector] = []
                for row in better:
                    rest = _without(row, basis)
                    size = math.hypot(*rest)
                    basis.append(tuple(v / size for v in rest))
                return tuple(basis)
            before, steps = now, 2 * steps
        raise ArithmeticError("the frame did not reach the tolerance")

    @_equation("EQ-GEO-CURVE-003")
    def _reflected(
        self, start: float, end: float, frame: Sequence[Vector], steps: int
    ) -> list[Vector]:
        """Return the frame after some steps, each made of two reflections.

        The first one exchanges the two points, the second one corrects the direction.

        References:
            [EQ-GEO-CURVE-003].

        """
        vectors = [tuple(v) for v in frame]
        point = self.derivatives(start, 0)[0]
        for k in range(1, steps + 1):
            t = start + (end - start) * k / steps
            ahead, turn = self.derivatives(t, 1)
            size = math.hypot(*turn)
            along = tuple(v / size for v in turn)
            chord = [q - p for p, q in zip(point, ahead, strict=True)]
            mirrored = [_mirrored(v, chord) for v in vectors]
            other = [q - p for p, q in zip(mirrored[0], along, strict=True)]
            vectors = [_mirrored(v, other) for v in mirrored]
            point = ahead
        return vectors


@_equation("EQ-GEO-CURVE-003")
def _mirrored(vector: Sequence[float], normal: Sequence[float]) -> Vector:
    """Return a vector reflected in the plane with a normal.

    References:
        [EQ-GEO-CURVE-003].

    """
    size = _dot(normal, normal)
    if size == 0.0:
        return tuple(vector)
    share = 2.0 * _dot(vector, normal) / size
    return tuple(v - share * w for v, w in zip(vector, normal, strict=True))


@dataclass(frozen=True, slots=True)
class ShapedCurve:
    """A curve that was found from its curvatures.

    Attributes:
        length: Length of the curve.
        dimension: Number of coordinates.
        drift: Largest deviation of the last frame from an orthonormal one.

    References:
        [EQ-GEO-CURVE-002].

    """

    length: float
    dimension: int
    drift: float
    _start: Vector = field(repr=False)
    _unit: float = field(repr=False)
    _solution: TaylorSolution = field(repr=False)

    @_equation("EQ-GEO-CURVE-002")
    def at(self, length: float) -> tuple[Vector, tuple[Vector, ...]]:
        """Return the point and the frame after some length.

        References:
            [EQ-GEO-CURVE-002].

        """
        state, n = self._solution(length / self._unit), self.dimension
        rows = tuple(state[n * (i + 1) : n * (i + 2)] for i in range(n))
        point = tuple(
            p + self._unit * v for p, v in zip(self._start, state[:n], strict=True)
        )
        return point, rows


@_equation("EQ-GEO-CURVE-002")
@_source("REF-LEE-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.curve_from_curvatures",
    operation="numerics.geometry.curve_from_curvatures",
)
def curve_from_curvatures(
    curvatures: Sequence[Callable[[Any], Any] | float],
    length: float,
    *,
    point: Sequence[float] | None = None,
    frame: Sequence[Sequence[float]] | None = None,
) -> ShapedCurve:
    """Return the curve with given curvatures as functions of its length.

    One curvature gives a curve in the plane, curvature and torsion one in space.

    Args:
        curvatures: Numbers, or functions of the length that are written with operators
            and ``admath``.
        length: Length of the curve.
        point: Start; the origin by default.
        frame: Orthonormal vectors at the start; the axes by default.

    Raises:
        ValueError: If the sizes do not fit or the frame is not orthonormal.

    Equation:
        [EQ-GEO-CURVE-002].

    References:
        [EQ-GEO-CURVE-002], [REF-LEE-2018].

    """
    n = len(curvatures) + 1
    if n < 2:
        raise ValueError("at least one curvature is needed")
    whole = finite_real(length, "the length")
    begin = [0.0] * n if point is None else list(map(float, point))
    finite_entries(begin, "the point")
    axes = [[float(i == j) for j in range(n)] for i in range(n)]
    rows = axes if frame is None else [list(map(float, row)) for row in frame]
    if len(begin) != n or len(rows) != n or any(len(row) != n for row in rows):
        raise ValueError("point and frame need one entry for every coordinate")
    if _defect(rows) > 1e-9:
        raise ValueError("the frame must be orthonormal")

    # The unit is the length of the curve and the origin its start. So point and frame
    # have numbers of the same size, and both are found with the same accuracy.
    unit = abs(whole) or 1.0

    @_equation("EQ-GEO-CURVE-002")
    def rhs(s: Any, z: Sequence[Any]) -> list[Any]:
        """Return the change of point and frame per unit of length.

        References:
            [EQ-GEO-CURVE-002].

        """
        bends = [unit * (k(unit * s) if callable(k) else k) for k in curvatures]
        e = [z[n * (i + 1) : n * (i + 2)] for i in range(n)]
        found = list(e[0])
        for i in range(n):
            for j in range(n):
                value: Any = 0.0
                if i + 1 < n:
                    value = value + bends[i] * e[i + 1][j]
                if i > 0:
                    value = value - bends[i - 1] * e[i - 1][j]
                found.append(value)
        return found

    flow = TaylorFlow(rhs, n * (n + 1))
    solution = flow.integrate(
        [*[0.0] * n, *(v for row in rows for v in row)], whole / unit
    )
    last = [solution.final[n * (i + 1) : n * (i + 2)] for i in range(n)]
    return ShapedCurve(whole, n, _defect(last), tuple(begin), unit, solution)


@_equation("EQ-GEO-CURVE-002")
def _defect(rows: Sequence[Sequence[float]]) -> float:
    """Return the largest deviation of some vectors from orthonormal ones.

    References:
        [EQ-GEO-CURVE-002].

    """
    return max(
        abs(_dot(u, v) - (i == j))
        for i, u in enumerate(rows)
        for j, v in enumerate(rows)
    )
