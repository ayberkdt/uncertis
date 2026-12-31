"""Values and gradients of a scalar function at many points.

A method that needs a gradient at every point of a sample knows most of the places for
the differences in advance. Here they are asked for together, which matters for a
function that takes many points, such as a model that runs in parallel.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import islice

from uncertis._scimeta import equation as _equation
from uncertis.core.many_points import Ahead, outcomes_at, takes_many, values_at
from uncertis.numerics.linalg import Vector
from uncertis.numerics.optimize._common import ScalarFunction
from uncertis.numerics.optimize._step_search import ask_for_steps
from uncertis.numerics.optimize.finite_differences import (
    _CENTRAL_FACTOR,
    _both_sides,
    _central_quotients,
    _difference_steps,
    central_gradient,
)
from uncertis.numerics.optimize.settled_differences import (
    _listed,
    settled_gradient,
    settled_jacobian,
)

__all__ = ["values_and_gradients"]

# So many places are asked for together, if there are so many points.
_TOGETHER = 4096


@_equation("EQ-BATCH-001")
@_equation("EQ-OPT-FD-001")
def values_and_gradients(
    function: ScalarFunction,
    points: Iterable[Vector],
    *,
    relative_step: float | None = None,
    settled: bool = False,
) -> Iterator[tuple[float, Vector]]:
    """Yield the value and the gradient at every point, by central differences.

    The results and the number of evaluations are those of a call of the function and
    one of :func:`central_gradient` or :func:`settled_gradient` for each point.

    Args:
        function: Scalar function of a vector.
        points: The points.
        relative_step: Factor of the steps, ``eps^(1/3)`` if missing.
        settled: Whether the steps are tested, as :func:`settled_gradient` does.

    Yields:
        The value and the gradient at a point.

    Raises:
        ValueError: If the function has no values around a point.

    Equation:
        [EQ-OPT-FD-001].

    References:
        [EQ-OPT-FD-001], [EQ-BATCH-001].

    """
    if not takes_many(function):
        rule = settled_gradient if settled else central_gradient
        for point in points:
            value = function(point)
            yield value, rule(function, point, relative_step=relative_step)[0]
        return
    rest = iter(points)
    while block := list(islice(rest, 1)):
        places = (3 if settled else 2) * len(block[0]) + 2
        block += islice(rest, max(_TOGETHER // places, 1))
        asked = _asked_for_steps if settled else _asked_for_sides
        yield from asked(function, block, relative_step)


@_equation("EQ-BATCH-001")
@_equation("EQ-OPT-FD-001")
def _asked_for_sides(
    function: ScalarFunction, points: list[Vector], relative_step: float | None
) -> Iterator[tuple[float, Vector]]:
    """Yield values and gradients with the usual steps.

    References:
        [EQ-BATCH-001], [EQ-OPT-FD-001].

    """
    values = values_at(function, points)
    steps = [
        _difference_steps(
            point,
            factor=_CENTRAL_FACTOR,
            relative_step=relative_step,
            step=None,
            typical_scale=None,
        )
        for point in points
    ]
    places = [_both_sides(*pair) for pair in zip(points, steps, strict=True)]
    found = iter(outcomes_at(function, [place for some in places for place in some]))
    for point, value, some, moves in zip(points, values, places, steps, strict=True):
        around = list(islice(found, len(some)))
        gradient = _central_quotients(around, moves)
        if gradient is None:
            ahead = Ahead(function)
            ahead.put(some, around)
            gradient, _ = central_gradient(ahead, point, relative_step=relative_step)
        yield value, gradient


@_equation("EQ-BATCH-001")
@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-006")
def _asked_for_steps(
    function: ScalarFunction, points: list[Vector], relative_step: float | None
) -> Iterator[tuple[float, Vector]]:
    """Yield values and gradients with tested steps.

    References:
        [EQ-BATCH-001], [EQ-OPT-FD-001], [EQ-OPT-FD-006].

    """
    values = values_at(function, points)
    ahead = Ahead(_listed(function))
    factor = _CENTRAL_FACTOR if relative_step is None else relative_step
    ask_for_steps(ahead, points, factor)
    for point, value in zip(points, values, strict=True):
        yield value, settled_jacobian(ahead, point, relative_step=relative_step)[0][0]
