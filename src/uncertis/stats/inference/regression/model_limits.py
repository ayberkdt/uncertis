"""The simplest model nearby: limits of a model that explain the data as well.

A fit often leaves some combination of the parameters nearly free. A standard error of a
thousand percent says that, but not what to do. The predictions of a model form a curved
surface, and this surface has edges: parameters that go to zero or to infinity, or two
rates that become equal. At an edge the model has one parameter less.

Start at the estimates in the weakest direction and go straight on. The way ends at an
edge ([EQ-LM-LIMIT-001]). If the way is short, compared with the errors of the readings,
the readings cannot tell the model from its limit, and the limit is the better model: it
has fewer parameters, and all of them can be estimated.

Main entry points:
    ``model_limits``: the edges on both sides, their distance and what they cost.

Assumptions:
    The parameters are positive, or ``logarithms=False`` is given. The errors of the
    readings are independent with known standard deviations. The model is written with
    operators and :class:`~uncertis.numerics.admath`.

Common pitfalls:
    - The result says which parameters run away and in which proportion. The formula of
      the simpler model must be written by hand.
    - Another edge may be nearer in another direction. The weakest direction is the
      usual choice, not a proof.
    - A model that is needed for other predictions than those of the data may lose them
      in the limit.

Guide: docs/foundations/model-geometry.md

References:
    [EQ-LM-LIMIT-001], [REF-TRANSTRUM-QIU-2014].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, positive_real
from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.geometry import (
    CoordinateMap,
    GeodesicFlow,
    Metric,
    cartesian,
    tensor,
)
from uncertis.numerics.geometry.tensors import UP
from uncertis.numerics.linalg import Vector, symmetric_eigen
from uncertis.numerics.optimize import least_squares

__all__ = ["ModelLimit", "model_limits"]


@dataclass(frozen=True, slots=True)
class ModelLimit:
    """An edge of a model near its estimates.

    Attributes:
        width: Length of the straight way to the edge, in standard deviations of the
            readings.
        loss: Distance between the predictions at the estimates and those of the best
            model on the edge nearby, in standard deviations. The sum of squares of a
            fit grows by about its square.
        growth: Rates at which the logarithms of the parameters (or the parameters
            themselves) run away, relative to the fastest one.
        finite: Whether the edge lies at finite parameters. There the model has a fold:
            two parameters have become exchangeable.
        parameters: Parameters close to the edge, with the best remaining ones.
        predictions: Predictions there.

    References:
        [EQ-LM-LIMIT-001].

    """

    width: float
    loss: float
    growth: Vector
    finite: bool
    parameters: Vector
    predictions: Vector


@_equation("EQ-LM-LIMIT-001")
@_source("REF-TRANSTRUM-QIU-2014", where=None, relation="background")
@_scientific_method("uncertis.model_limits", operation="stats.regression.model_limits")
def model_limits(
    model: Callable[[Sequence[Any]], Sequence[Any]],
    estimates: Sequence[float],
    sigma: float | Sequence[float],
    *,
    logarithms: bool = True,
    longest: float = 100.0,
) -> tuple[ModelLimit, ...]:
    """Return the edges of a model on both sides along its weakest direction.

    Args:
        model: Predictions of all readings as a function of the list of parameters.
        estimates: Fitted parameters.
        sigma: Standard deviation of the errors, one number or one for every reading.
        logarithms: Whether the way is followed in the logarithms of the parameters,
            which must then be positive.
        longest: Length after which the search ends, in standard deviations.

    Returns:
        The edges that were found, the one with the smallest loss first. The result is
        empty if there is none within ``longest``.

    Raises:
        ArithmeticError: If the readings do not determine all parameters.
        ValueError: If a number is not finite, a parameter is not positive, or the sizes
            do not fit.

    Equation:
        [EQ-LM-LIMIT-001].

    References:
        [EQ-LM-LIMIT-001], [REF-TRANSTRUM-QIU-2014].

    """
    given = tuple(map(float, estimates))
    finite_entries(given, "the estimates")
    p = len(given)
    if p < 1 or logarithms and min(given) <= 0.0:
        raise ValueError("the parameters must be positive to use logarithms")
    start = [math.log(v) for v in given] if logarithms else list(given)
    count = len(trace_program(lambda t: list(model(t)), p).outputs)
    errors = (
        [positive_real(sigma, "sigma")] * count
        if isinstance(sigma, (int, float))
        else [positive_real(v, "sigma") for v in sigma]
    )
    if len(errors) != count or count < p:
        raise ValueError("sigma or the number of readings does not fit")

    @_equation("EQ-LM-LIMIT-001")
    def scaled(x: Sequence[Any]) -> list[Any]:
        """Return the predictions in standard deviations.

        References:
            [EQ-LM-LIMIT-001].

        """
        values = model([admath.exp(v) for v in x] if logarithms else list(x))
        return [v / s for v, s in zip(values, errors, strict=True)]

    program = trace_program(scaled, p)
    flow = GeodesicFlow(
        Metric.induced(CoordinateMap(cartesian(p), cartesian(count), scaled))
    )
    slopes = program.jacobian(range(p))
    first = [float(v) for v in slopes.evaluate(start)]
    square = tuple(
        tuple(
            math.fsum(first[k * p + i] * first[k * p + j] for k in range(count))
            for j in range(p)
        )
        for i in range(p)
    )
    values, vectors = symmetric_eigen(square)
    if values[0] <= 1e-14 * values[-1]:
        raise ArithmeticError("the readings do not determine all parameters")
    weakest = [row[0] / math.sqrt(values[0]) for row in vectors]
    here = [float(v) for v in program.evaluate(start)]
    found = []
    for sign in (1.0, -1.0):
        way = [sign * v for v in weakest]
        edge = _edge(flow, start, way, positive_real(longest, "longest"))
        if edge is None:
            continue
        width, place, along, finite = edge
        if finite:
            finite = _folded(program, place, along)
        if not finite:
            place = _best_on_edge(program, slopes, place, along, here)
        there = [float(v) for v in program.evaluate(place)]
        fast = max(along, key=abs)
        found.append(
            ModelLimit(
                width,
                math.dist(here, there),
                tuple(v / abs(fast) for v in along),
                finite,
                tuple(math.exp(v) for v in place) if logarithms else tuple(place),
                tuple(v * s for v, s in zip(there, errors, strict=True)),
            )
        )
    return tuple(sorted(found, key=lambda limit: limit.loss))


@_equation("EQ-LM-LIMIT-001")
def _edge(
    flow: GeodesicFlow, start: list[float], way: list[float], longest: float
) -> tuple[float, list[float], Vector, bool] | None:
    """Follow a straight way to an edge.

    Returns:
        Length of the way, coordinates near the edge, the direction in which they move
        there, and whether the edge is at finite coordinates; nothing if no edge is
        reached.

    References:
        [EQ-LM-LIMIT-001]. Near an edge the coordinates move with the speed ``u``, and
        the length that is left is ``1 / (k u)`` with ``k = d(log u) / d(path)``.

    """
    velocity = tensor(flow.metric.chart, start, UP, way)
    before: tuple[float, Sequence[float], Sequence[float]] = (0.0, start, way)
    path, last = 0.0, None
    for time, point, speed in flow.followed(velocity, longest):
        now = time, [float(v) for v in point], speed
        speeds = math.hypot(*before[2]), math.hypot(*now[2])
        stride = math.dist(now[1], before[1])
        path += stride
        if stride > 0.0:
            growth = math.log(speeds[1] / speeds[0]) / stride
            last = growth, speeds[1], now
        before = now
        if last is None or last[0] <= 0.0:
            continue
        rest = 1.0 / (last[0] * speeds[1])
        # Far out in the coordinates, or so close to a fold that nothing changes.
        if path > 4.0 and rest < 1e-5 * now[0] or last[0] > 1e4:
            break
    if last is None or last[0] <= 0.0 or before[0] >= longest * (1.0 - 1e-12):
        return None
    growth, size, (time, place, along) = last
    finite = growth * path > 50.0
    rest = 1.0 / ((2.0 if finite else 1.0) * growth * size)
    if rest > 0.05 * (time + rest):
        return None
    shift = 1.0 / growth if finite else 0.0
    end = [x + shift * v / size for x, v in zip(place, along, strict=True)]
    return time + rest, end, tuple(along), finite


@_equation("EQ-LM-LIMIT-001")
def _folded(program: Any, edge: list[float], along: Vector) -> bool:
    """Return whether the predictions turn back at a point, or have stopped to change.

    Behind a fold they move away again with the square of the distance. If a parameter
    has run away they stay where they are.

    References:
        [EQ-LM-LIMIT-001].

    """
    size = math.hypot(*along)
    step = 1e-3
    there = [
        [
            float(v)
            for v in program.evaluate(
                [x + k * step * a / size for x, a in zip(edge, along, strict=True)]
            )
        ]
        for k in (0, 1, 3)
    ]
    near, far = math.dist(there[0], there[1]), math.dist(there[0], there[2])
    return far > 4.0 * near and far > 1e-12


@_equation("EQ-LM-LIMIT-001")
def _best_on_edge(
    program: Any, slopes: Any, end: list[float], along: Vector, wanted: list[float]
) -> list[float]:
    """Return the point near an edge whose predictions are closest to some values.

    The coordinates change across the direction in which the way runs to the edge.

    References:
        [EQ-LM-LIMIT-001].

    """
    p, size = len(end), math.hypot(*along)
    unit = [v / size for v in along]
    others: list[list[float]] = []
    for i in range(p):
        rest = [float(i == j) for j in range(p)]
        for _ in range(2):
            for basis in (unit, *others):
                share = math.fsum(map(mul, basis, rest))
                rest = [r - share * v for r, v in zip(rest, basis, strict=True)]
        length = math.hypot(*rest)
        if length > 0.5 / math.sqrt(p) and len(others) < p - 1:
            others.append([r / length for r in rest])
    if not others:
        return end

    @_equation("EQ-LM-LIMIT-001")
    def moved(y: Sequence[float]) -> list[float]:
        """Return coordinates after a change across the way.

        References:
            [EQ-LM-LIMIT-001].

        """
        return [
            v + math.fsum(a * row[i] for a, row in zip(y, others, strict=True))
            for i, v in enumerate(end)
        ]

    @_equation("EQ-LM-LIMIT-001")
    def gaps(y: Sequence[float]) -> tuple[float, ...]:
        """Return the differences of the predictions.

        References:
            [EQ-LM-LIMIT-001].

        """
        return tuple(
            float(a) - b
            for a, b in zip(program.evaluate(moved(y)), wanted, strict=True)
        )

    @_equation("EQ-LM-LIMIT-001")
    def rates(y: Sequence[float]) -> tuple[tuple[float, ...], ...]:
        """Return the derivatives of the differences.

        References:
            [EQ-LM-LIMIT-001].

        """
        flat = slopes.evaluate(moved(y))
        return tuple(
            tuple(
                math.fsum(float(flat[k * p + i]) * row[i] for i in range(p))
                for row in others
            )
            for k in range(len(wanted))
        )

    found = least_squares(gaps, [0.0] * len(others), jacobian=rates)
    return moved(found.x)
