"""Central differences whose steps are found from the function.

The best step depends on the distance over which a function changes. A thickness of
``1e-9`` metres needs another one than an angle, and a date in days since 1858 another
one than a duration. The rule of :func:`central_jacobian` takes the size of a
coordinate, but at least one, and is wrong in every digit for the thickness. Here a step
is tested: the differences with a step and with 0.37 of it must agree. If they do not,
other steps are tried, and the one with the smallest estimate of the error is taken, if
a further step repeats its first digit ([EQ-OPT-FD-006]).
:func:`checked_central_jacobian` has another task. It halves a step of the right order
until rounding stops it, and reports the error of every entry.

Main entry points:
    ``settled_jacobian``, ``settled_gradient``, ``settled_hessian``,
    ``settled_matrix_derivatives``, ``settled_directional_derivative``: derivatives with
    the number of evaluations.

Assumptions:
    The function is smooth over some distance around the point. Its values have relative
    errors of a few units in the last place.

Common pitfalls:
    - Agreement is an observation and no proof. A feature that is much narrower than all
      steps that were tried cannot be seen.
    - A coordinate that is exactly zero says nothing about its unit. Units between
      ``1e-14`` and ``1e10`` are found for it, and wider ones not always.
    - A function with errors of its own, like a simulation with random numbers, settles
      nowhere. Then the step with the smallest estimate is used. With relative errors
      ``R`` a first derivative keeps an error of about ``R^(2/3)`` and a second one of
      ``R^(1/2)``. :func:`estimate_hessian` says how large it is, and gives the error
      one where no step repeats a derivative.

References:
    [EQ-OPT-FD-001], [EQ-OPT-FD-002], [EQ-OPT-FD-006], [REF-RIDDERS-1982],
    [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_real
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    inverse_spd,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.optimize._common import _EPS, ScalarFunction, VectorFunction
from uncertis.numerics.optimize._mixed_differences import Axis, MixedDifferences
from uncertis.numerics.optimize._step_search import StepSearch
from uncertis.numerics.optimize.finite_differences import (
    _CENTRAL_FACTOR,
)

__all__ = [
    "HessianEstimate",
    "estimate_hessian",
    "settled_directional_derivative",
    "settled_gradient",
    "settled_hessian",
    "settled_jacobian",
    "settled_matrix_derivatives",
]


@_equation("EQ-OPT-FD-004")
@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-006")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def settled_jacobian(
    function: VectorFunction,
    x: Sequence[float],
    *,
    relative_step: float | None = None,
) -> tuple[Matrix, int]:
    """Return the Jacobian by central differences whose steps fit to the function.

    The first step is that of :func:`central_jacobian`. If the function is nearly
    straight over this step, the result is the same, for three evaluations by coordinate
    in place of two. Otherwise every output gets the step that suits it. Where the
    function has values on one side of a coordinate only, one-sided quotients are used.

    Args:
        function: Vector-valued function of a vector.
        x: Evaluation point.
        relative_step: Factor of the first step, ``eps^(1/3)`` if missing.

    Returns:
        ``m`` by ``n`` Jacobian and the number of evaluations.

    Raises:
        ValueError: If the function has no value at the point or on both sides of it, or
            changes its output length.

    Equation:
        [EQ-OPT-FD-001], [EQ-OPT-FD-004], [EQ-OPT-FD-006].

    References:
        [EQ-OPT-FD-006], [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """
    point = as_vector(x, name="x")
    factor = _CENTRAL_FACTOR
    if relative_step is not None:
        factor = positive_real(relative_step, "relative_step")
    centre, evaluations = _at_the_point(function, point), 1
    columns: list[Vector] = []
    for index in range(len(point)):
        search = StepSearch(function, point, centre, index, 1, factor)
        column = search.derivatives()
        if column is None:
            raise ValueError(f"no step gives a derivative by coordinate {index} near x")
        columns.append(column)
        evaluations += search.evaluations
    return transpose(tuple(columns)), evaluations


@_equation("EQ-OPT-FD-006")
def _at_the_point(function: VectorFunction, point: Vector) -> Vector:
    """Return the outputs at the point itself.

    What the function says about wrong input there is told to the caller. At the other
    places an error only means that the function ends before them.

    References:
        [EQ-OPT-FD-006]. No equation is evaluated.

    """
    try:
        values = tuple(float(v) for v in function(point))
    except ArithmeticError as error:
        raise ValueError("function has no value at x") from error
    if not all(map(math.isfinite, values)):
        raise ValueError("function is not finite at x")
    return values


@_equation("EQ-OPT-FD-006")
def _after(function: VectorFunction, point: Vector) -> Vector | None:
    """Return the outputs at another place, or none if there are none.

    References:
        [EQ-OPT-FD-006]. No equation is evaluated.

    """
    try:
        values = tuple(float(v) for v in function(point))
    except (ValueError, RuntimeError, ArithmeticError):
        return None
    return values if all(map(math.isfinite, values)) else None


@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-006")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def settled_gradient(
    function: ScalarFunction,
    x: Sequence[float],
    *,
    relative_step: float | None = None,
) -> tuple[Vector, int]:
    """Return the gradient by central differences whose steps fit to the function.

    Args:
        function: Scalar function of a vector.
        x: Evaluation point.
        relative_step: Factor of the first step, ``eps^(1/3)`` if missing.

    Returns:
        Gradient and the number of evaluations.

    Raises:
        ValueError: If the function has no value around a coordinate.

    Equation:
        [EQ-OPT-FD-001], [EQ-OPT-FD-006].

    References:
        [EQ-OPT-FD-006], [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """
    rows, evaluations = settled_jacobian(
        _listed(function), x, relative_step=relative_step
    )
    return rows[0], evaluations


@_equation("EQ-OPT-FD-006")
def _listed(function: ScalarFunction) -> Callable[[Vector], Sequence[float]]:
    """Return a scalar function as one with a single output.

    References:
        [EQ-OPT-FD-006]. No equation is evaluated.

    """
    return lambda point: (function(point),)


@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-006")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def settled_directional_derivative(
    function: VectorFunction,
    x: Sequence[float],
    direction: Sequence[float],
    *,
    relative_step: float | None = None,
) -> tuple[Vector, int]:
    """Return the derivative of a function along a direction.

    The direction is measured in the length of ``x``. The coordinates that move may be
    much smaller than this length, or have other units than the largest one. Their own
    size is therefore known to the search, and if no output changes, the function is
    looked at much farther away. An output that does not change, although it does from
    ``x`` to ``x + v``, is measured again in the length of the direction.

    Args:
        function: Vector-valued function of a vector.
        x: Evaluation point.
        direction: Direction ``v``.
        relative_step: Factor of the first step, ``eps^(1/3)`` if missing.

    Returns:
        The derivative ``J(x) v`` and the number of evaluations.

    Raises:
        ValueError: If the function has no value around the point or changes its output
            length.

    Equation:
        [EQ-OPT-FD-001], [EQ-OPT-FD-006].

    References:
        [EQ-OPT-FD-006], [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """
    point = as_vector(x, name="x")
    way = as_vector(direction, name="direction")
    size, length = math.hypot(*point), math.hypot(*way)
    factor = _CENTRAL_FACTOR if relative_step is None else relative_step
    centre: Vector = ()

    @_equation("EQ-OPT-FD-006")
    def walk(share: float, start: float) -> tuple[Vector, int]:
        """Return the slopes along ``v`` with steps in ``share v``, from ``t = start``.

        The start is the size of what moves. The outputs there are kept.

        References:
            [EQ-OPT-FD-006].

        """

        @_equation("EQ-OPT-FD-006")
        def along(t: Sequence[float]) -> Sequence[float]:
            """Return the outputs at a place of the walk.

            References:
                [EQ-OPT-FD-006]. No equation is evaluated.

            """
            nonlocal centre
            step = (t[0] - start) * share
            outputs = tuple(
                function(tuple(a + step * b for a, b in zip(point, way, strict=True)))
            )
            if t[0] == start:
                centre = outputs
            return outputs

        rows, evaluations = settled_jacobian(
            along, (start,), relative_step=relative_step
        )
        return tuple(
            row[0] / share if share > 0.0 else 0.0 for row in rows
        ), evaluations

    if length == 0.0:
        return walk(0.0, 0.0)
    moving = math.hypot(*(a for a, b in zip(point, way, strict=True) if b != 0.0))
    walks = [(size / length, moving / size), (size / length, 0.0)] if size > 0.0 else []
    if not 1e-3 < size < 1e3:
        walks.append((1.0 / length, 0.0))
    evaluations = 0
    for share, start in dict.fromkeys(walks):
        slopes, more = walk(share, start)
        evaluations += more
        if any(slopes):
            break
    step = factor * share
    still = [
        i
        for i, (slope, now) in enumerate(zip(slopes, centre, strict=True))
        if abs(slope) * step <= 8.0 * _EPS * abs(now)
    ]
    if not still:
        return slopes, evaluations
    there = _after(function, tuple(a + b for a, b in zip(point, way, strict=True)))
    evaluations += 1
    if there is not None:
        still = [
            i
            for i in still
            if abs(there[i] - centre[i]) > 8.0 * _EPS * (abs(there[i]) + abs(centre[i]))
        ]
    if not still:
        return slopes, evaluations
    others, more = walk(1.0, 0.0)
    new = tuple(others[i] if i in still else v for i, v in enumerate(slopes))
    return new, evaluations + more


@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-006")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def settled_matrix_derivatives(
    function: Callable[[Vector], Sequence[Sequence[float]]],
    x: Sequence[float],
    *,
    relative_step: float | None = None,
) -> tuple[tuple[Matrix, ...], int]:
    """Return the derivatives of a matrix by every coordinate.

    Args:
        function: Matrix-valued function of a vector.
        x: Evaluation point.
        relative_step: Factor of the first step, ``eps^(1/3)`` if missing.

    Returns:
        One matrix per coordinate and the number of evaluations.

    Raises:
        ValueError: If the function has no value around a coordinate or changes the
            shape of its matrix.

    Equation:
        [EQ-OPT-FD-001], [EQ-OPT-FD-006].

    References:
        [EQ-OPT-FD-006], [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """
    widths: set[int] = set()

    @_equation("EQ-OPT-FD-006")
    def flat(point: Vector) -> list[float]:
        """Return the entries of the matrix, row by row.

        References:
            [EQ-OPT-FD-006]. No equation is evaluated.

        """
        rows = function(point)
        widths.update(len(row) for row in rows)
        return [entry for row in rows for entry in row]

    slopes, evaluations = settled_jacobian(flat, x, relative_step=relative_step)
    if len(widths) != 1:
        raise ValueError("matrix function changed the shape of its matrix")
    width = widths.pop()
    starts = range(0, len(slopes), width)
    return tuple(
        tuple(tuple(row[i] for row in slopes[k : k + width]) for k in starts)
        for i in range(len(tuple(x)))
    ), evaluations


@dataclass(frozen=True, slots=True)
class HessianEstimate:
    """Second derivatives from differences, with an estimate of their errors.

    Attributes:
        matrix: Symmetric matrix of second derivatives.
        error: Largest estimated error of an entry, relative to the geometric mean of
            the two curvatures. It is one if a curvature is not seen at all.
        evaluations: Number of evaluations of the function.

    References:
        [EQ-OPT-FD-006], [EQ-OPT-FD-007], [EQ-OPT-FD-009].

    """

    matrix: Matrix
    error: float
    evaluations: int

    @_equation("EQ-OPT-FD-009")
    def inverse(self) -> Matrix:
        """Return the inverse, such as a covariance from an observed information.

        Rounding errors make a singular matrix regular. Its inverse then has huge
        entries, or it is refused, by chance. Here a matrix is refused if its errors
        could make it singular. The inverse is known to a tenth otherwise.

        Returns:
            Symmetric positive definite matrix.

        Raises:
            ValueError: If the matrix is not positive definite, or if it is so only
                within the errors of its entries.

        Equation:
            [EQ-OPT-FD-009].

        References:
            [EQ-OPT-FD-009].

        """
        size = len(self.matrix)
        curvatures = [self.matrix[i][i] for i in range(size)]
        if min(curvatures) <= 0.0:
            raise ValueError("matrix must be positive definite")
        roots = [math.sqrt(v) for v in curvatures]
        scaled = tuple(
            tuple(v / a / b for v, b in zip(row, roots, strict=True))
            for row, a in zip(self.matrix, roots, strict=True)
        )
        if min(symmetric_eigen(scaled)[0]) <= 10.0 * size * self.error:
            raise ValueError(
                "matrix is not positive definite beyond the errors of its differences"
            )
        return inverse_spd(self.matrix)


@_equation("EQ-OPT-FD-007")
@_equation("EQ-OPT-FD-002")
@_equation("EQ-OPT-FD-006")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def settled_hessian(
    function: ScalarFunction,
    x: Sequence[float],
    *,
    relative_step: float = 1e-4,
) -> tuple[Matrix, int]:
    """Return the second derivatives by differences whose steps fit to the function.

    Use :func:`estimate_hessian` where the matrix is inverted.

    Args:
        function: Scalar function of a vector.
        x: Evaluation point.
        relative_step: Factor of the first step.

    Returns:
        Symmetric matrix and the number of evaluations.

    Raises:
        ValueError: If the function has no value at the point, if it ends so near that a
            derivative cannot be measured, or if no steps settle a mixed derivative.

    Equation:
        [EQ-OPT-FD-002], [EQ-OPT-FD-006], [EQ-OPT-FD-007].

    References:
        [EQ-OPT-FD-006], [EQ-OPT-FD-007],
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """
    found = estimate_hessian(function, x, relative_step=relative_step)
    return found.matrix, found.evaluations


@_equation("EQ-OPT-FD-002")
@_equation("EQ-OPT-FD-006")
@_equation("EQ-OPT-FD-007")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def estimate_hessian(
    function: ScalarFunction,
    x: Sequence[float],
    *,
    relative_step: float = 1e-4,
) -> HessianEstimate:
    """Return second derivatives by differences, with an estimate of their errors.

    The steps are found from the second derivatives by single coordinates. The mixed
    ones use the same steps, and are tested with 0.37 of them. If they fail the test,
    they are searched on their own. For ``n`` coordinates and steps that fit at once
    there are ``4 n^2 + 1`` evaluations.

    Args:
        function: Scalar function of a vector.
        x: Evaluation point.
        relative_step: Factor of the first step.

    Returns:
        The matrix, its error and the number of evaluations.

    Raises:
        ValueError: If the function has no value at the point, if it ends so near that a
            derivative cannot be measured, or if no steps settle a mixed derivative.

    Equation:
        [EQ-OPT-FD-002], [EQ-OPT-FD-006], [EQ-OPT-FD-007].

    References:
        [EQ-OPT-FD-006], [EQ-OPT-FD-007],
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """
    point = as_vector(x, name="x")
    factor = positive_real(relative_step, "relative_step")
    outputs = _listed(function)
    centre, evaluations = _at_the_point(outputs, point), 1
    axes: list[Axis] = []
    for i in range(len(point)):
        search = StepSearch(outputs, point, centre, i, 2, factor)
        if search.idle():
            axes.append(Axis(search.usual, 0.0, 1.0))
        elif search.run():
            found = search.best(0)
            axes.append(Axis(search.shortest(0), found.second[0], found.error(2)))
        else:
            raise ValueError(
                f"no step gives a second derivative by coordinate {i} near x"
            )
        evaluations += search.evaluations
    mixed = MixedDifferences(outputs, point, axes, factor)
    rows = [[0.0] * len(axes) for _ in axes]
    worst = max((axis.error for axis in axes), default=0.0)
    for i, axis in enumerate(axes):
        rows[i][i] = axis.curvature
        for j in range(i):
            value, error = mixed.derivative(j, i)
            rows[i][j] = rows[j][i] = value
            size = math.sqrt(abs(axis.curvature)) * math.sqrt(abs(axes[j].curvature))
            worst = max(worst, min(error / size, 1.0) if size > 0.0 else 1.0)
    return HessianEstimate(
        tuple(map(tuple, rows)), worst, evaluations + mixed.evaluations
    )
