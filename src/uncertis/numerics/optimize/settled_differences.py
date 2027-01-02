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
from dataclasses import dataclass, replace
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_real
from uncertis.core.many_points import Ahead, Composition, takes_many
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    inverse_spd,
    log_det_spd,
    matmul,
    sandwich,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.optimize._common import _EPS, ScalarFunction, VectorFunction
from uncertis.numerics.optimize._mixed_differences import Axis, MixedDifferences
from uncertis.numerics.optimize._step_search import StepSearch, ask_for_steps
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

# So often are second derivatives measured again in better coordinates.
_FRAMES: Final = 3
# The first step there, in standard deviations.
_FRAME_STEP: Final = 1e-3
# With larger errors the axes of a matrix say nothing.
_TOO_ROUGH: Final = 0.1
# So many times farther than across a valley can one go along it. Six digits of the
# coordinates are left there, and a function that is flat along it shows only errors.
_FARTHEST: Final = 1e9


@_equation("EQ-OPT-FD-004")
@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-006")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
@_scientific_method(
    "uncertis.settled_jacobian", operation="numerics.differentiation.jacobian"
)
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
    if takes_many(function) and not isinstance(function, Ahead):
        function = Ahead(function)
        ask_for_steps(function, [point], factor)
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
@_scientific_method(
    "uncertis.settled_gradient", operation="numerics.differentiation.gradient"
)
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
    if takes_many(function):
        return Composition(function, after=lambda value: (value,))
    return lambda point: (function(point),)


@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-006")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
@_scientific_method(
    "uncertis.settled_directional_derivative",
    operation="numerics.differentiation.directional_derivative",
)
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
@_scientific_method(
    "uncertis.settled_matrix_derivatives",
    operation="numerics.differentiation.matrix_derivatives",
)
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
        spread: Square root of the sum of the squares of the errors of all entries. If
            it is missing, every entry is taken to have the largest error.
        frame: Second derivatives in other coordinates, if the inverse has less than two
            digits in the given ones.

    References:
        [EQ-OPT-FD-006], [EQ-OPT-FD-007], [EQ-OPT-FD-009], [EQ-OPT-FD-010].

    """

    matrix: Matrix
    error: float
    evaluations: int
    spread: float | None = None
    frame: _Frame | None = None

    @_equation("EQ-OPT-FD-009")
    def _axes(self) -> _Axes | None:
        """Return the principal axes in units of the curvatures, none without a unit.

        References:
            [EQ-OPT-FD-009].

        """
        size = len(self.matrix)
        curvatures = [self.matrix[i][i] for i in range(size)]
        if not min(curvatures, default=0.0) > 0.0:
            return None
        roots = tuple(math.sqrt(v) for v in curvatures)
        scaled = tuple(
            tuple(v / a / b for v, b in zip(row, roots, strict=True))
            for row, a in zip(self.matrix, roots, strict=True)
        )
        spread = size * self.error if self.spread is None else self.spread
        return _Axes(roots, *symmetric_eigen(scaled), spread)

    @_equation("EQ-OPT-FD-009")
    @_equation("EQ-OPT-FD-010")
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
            [EQ-OPT-FD-009], [EQ-OPT-FD-010].

        References:
            [EQ-OPT-FD-009], [EQ-OPT-FD-010].

        """
        best = self if self.frame is None else self.frame.estimate
        axes = best._axes()
        if axes is None and best is self:
            raise ValueError("matrix must be positive definite")
        if axes is None or not axes.inverse_is_known(1):
            raise ValueError(
                "matrix is not positive definite beyond the errors of its differences"
            )
        inverse = inverse_spd(best.matrix)
        if self.frame is None:
            return inverse
        inverse = sandwich(self.frame.basis, inverse)
        if any(
            inverse[i][i] * row[i] > _FARTHEST**2 for i, row in enumerate(self.matrix)
        ):
            raise ValueError(
                "matrix is not positive definite beyond the rounding errors of the "
                "coordinates"
            )
        return inverse

    @_equation("EQ-OPT-FD-010")
    def log_determinant(self) -> float:
        """Return the logarithm of the determinant of the matrix.

        Raises:
            ValueError: If the matrix is not positive definite.

        References:
            [EQ-OPT-FD-010].

        """
        if self.frame is None:
            return log_det_spd(self.matrix)
        return log_det_spd(self.frame.estimate.matrix) - 2.0 * self.frame.log_volume


@dataclass(frozen=True, slots=True)
class _Frame:
    """Second derivatives by coordinates ``z`` with ``x = x_0 + B z``.

    Attributes:
        basis: ``B``.
        log_volume: ``log |det B|``.
        estimate: The second derivatives by ``z``.

    References:
        [EQ-OPT-FD-010].

    """

    basis: Matrix
    log_volume: float
    estimate: HessianEstimate


@dataclass(frozen=True, slots=True)
class _Axes:
    """Principal axes of ``D (S + E) D``, where ``S + E`` has ones on its diagonal.

    Attributes:
        roots: The diagonal of ``D``.
        values: Eigenvalues of ``S + E`` in rising order.
        vectors: Its eigenvectors as columns.
        spread: Limit of the norm of ``E``.

    References:
        [EQ-OPT-FD-009].

    """

    roots: Vector
    values: Vector
    vectors: Matrix
    spread: float

    @_equation("EQ-OPT-FD-009")
    def inverse_is_known(self, digits: int) -> bool:
        """Return whether the inverse has at least so many digits.

        References:
            [EQ-OPT-FD-009].

        """
        return self.values[0] > 10.0**digits * self.spread

    @_equation("EQ-OPT-FD-010")
    def basis(self) -> tuple[Matrix, float]:
        """Return coordinates in which the matrix is about the unit matrix.

        An eigenvalue below the errors is not known, and the errors take its place.

        Returns:
            The coordinates as columns, and the logarithm of their volume.

        References:
            [EQ-OPT-FD-010].

        """
        lengths = [1.0 / math.sqrt(max(v, self.spread)) for v in self.values]
        columns = tuple(
            tuple(v * length / root for v, length in zip(row, lengths, strict=True))
            for row, root in zip(self.vectors, self.roots, strict=True)
        )
        volume = math.fsum(map(math.log, lengths)) - math.fsum(
            map(math.log, self.roots)
        )
        return columns, volume


@_equation("EQ-OPT-FD-007")
@_equation("EQ-OPT-FD-002")
@_equation("EQ-OPT-FD-006")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
@_scientific_method(
    "uncertis.settled_hessian", operation="numerics.differentiation.hessian"
)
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
    point = as_vector(x, name="x")
    factor = positive_real(relative_step, "relative_step")
    found = _second_derivatives(_listed(function), point, factor)
    return found.matrix, found.evaluations


@_equation("EQ-OPT-FD-002")
@_equation("EQ-OPT-FD-006")
@_equation("EQ-OPT-FD-007")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
@_scientific_method(
    "uncertis.estimate_hessian", operation="numerics.differentiation.hessian_estimate"
)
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
    found = now = _second_derivatives(outputs, point, factor)
    evaluations = found.evaluations
    frame: _Frame | None = None
    for _ in range(_FRAMES):
        axes = now._axes()
        if axes is None or axes.inverse_is_known(2) or not axes.spread < _TOO_ROUGH:
            break
        basis, volume = axes.basis()
        if frame is not None:
            basis, volume = matmul(frame.basis, basis), frame.log_volume + volume
        moved = _Along(outputs, point, basis)
        try:
            now = _second_derivatives(moved, (1.0,) * len(point), _FRAME_STEP)
        except ValueError:
            break
        finally:
            evaluations += moved.calls
        frame = _Frame(basis, volume, now)
    return replace(found, evaluations=evaluations, frame=frame)


class _Along:
    """A function of the coordinates ``w`` with ``x = x_0 + B (w - 1)``.

    Around one a coordinate has a size, so that its unit need not be searched.

    Attributes:
        calls: How often the function was called.

    References:
        [EQ-OPT-FD-010].

    """

    __slots__ = ("basis", "calls", "function", "point")

    @_equation("EQ-OPT-FD-010")
    def __init__(self, function: VectorFunction, point: Vector, basis: Matrix) -> None:
        """Keep the function and the axes.

        References:
            [EQ-OPT-FD-010]. No equation is evaluated.

        """
        self.function, self.point, self.basis = function, point, basis
        self.calls = 0

    @_equation("EQ-OPT-FD-010")
    def __call__(self, w: Vector) -> Sequence[float]:
        """Return the outputs at the place of these coordinates.

        References:
            [EQ-OPT-FD-010].

        """
        self.calls += 1
        moves = [v - 1.0 for v in w]
        return self.function(
            tuple(
                x + math.fsum(b * m for b, m in zip(row, moves, strict=True))
                for x, row in zip(self.point, self.basis, strict=True)
            )
        )


@_equation("EQ-OPT-FD-002")
@_equation("EQ-OPT-FD-006")
@_equation("EQ-OPT-FD-007")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def _second_derivatives(
    outputs: VectorFunction, point: Vector, factor: float
) -> HessianEstimate:
    """Return the second derivatives in the given coordinates.

    Args:
        outputs: Function with one output.
        point: Evaluation point.
        factor: Factor of the first step.

    Raises:
        ValueError: As for :func:`estimate_hessian`.

    References:
        [EQ-OPT-FD-002], [EQ-OPT-FD-006], [EQ-OPT-FD-007],
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """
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
    errors = [axis.error for axis in axes]
    for i, axis in enumerate(axes):
        rows[i][i] = axis.curvature
        for j in range(i):
            value, error = mixed.derivative(j, i)
            rows[i][j] = rows[j][i] = value
            size = math.sqrt(abs(axis.curvature)) * math.sqrt(abs(axes[j].curvature))
            errors += [min(error / size, 1.0) if size > 0.0 else 1.0] * 2
    return HessianEstimate(
        tuple(map(tuple, rows)),
        max(errors, default=0.0),
        evaluations + mixed.evaluations,
        math.hypot(*errors),
    )
