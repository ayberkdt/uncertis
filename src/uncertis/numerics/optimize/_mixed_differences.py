"""Mixed second derivatives whose steps are tested.

A function can be straight along two axes and curved between them. The steps that were
found along the axes say nothing then, as with ``x + x^3 y`` at ``y = 0``. Hence every
mixed quotient is formed with two pairs of steps. If they do not agree, the difference
along one coordinate is taken as a function of the other one, and
:class:`~uncertis.numerics.optimize._step_search.StepSearch` finds the step
([EQ-OPT-FD-007]).

Main entry points:
    ``MixedDifferences``: The mixed derivatives of one function around one point.

Assumptions:
    The function is smooth over some distance around the point. Its values have relative
    errors of a few units in the last place.

Common pitfalls:
    - Agreement is an observation and no proof.

References:
    [EQ-OPT-FD-002], [EQ-OPT-FD-006], [EQ-OPT-FD-007].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise, product
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import Vector
from uncertis.numerics.optimize._common import _EPS, VectorFunction
from uncertis.numerics.optimize._step_search import _NEAR, StepSearch, real_step
from uncertis.numerics.optimize.finite_differences import (
    _CENTRAL_FACTOR,
    _PROBE_FACTOR,
    _moved,
)

__all__ = ["Axis", "MixedDifferences"]

# Shares of the steps at which a mixed difference that is not seen is looked for again,
# and at which the step of a coordinate without a size is searched.
_ELSEWHERE: Final = (1.0, 1e5, 1e10, 1e-3, 1e-6, 1e-9)
_LADDER: Final = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e2, 1e4, 1e6, 1e8)

# Largest disagreement of a mixed derivative, and the one that is refused.
_CLOSE: Final = 1e-3

# Distance of the places at which the error of the function is measured, as a share of
# the coordinates.
_TINY: Final = 2.0**-40
_POOR: Final = 0.1


@dataclass(frozen=True, slots=True)
class Axis:
    """What the differences along one coordinate have shown.

    Attributes:
        step: Step for the second derivative along the coordinate.
        curvature: The second derivative.
        error: Its estimated relative error, one if it is not seen.

    References:
        [EQ-OPT-FD-006].

    """

    step: float
    curvature: float
    error: float


@dataclass(frozen=True, slots=True)
class _Found:
    """A mixed derivative with the step that was searched for it.

    Attributes:
        value: The derivative.
        step: The step along the coordinate that was searched.
        error: Its estimated relative error.

    References:
        [EQ-OPT-FD-007].

    """

    value: float
    step: float
    error: float


class MixedDifferences:
    """The mixed second derivatives of a function around a point.

    References:
        [EQ-OPT-FD-002], [EQ-OPT-FD-007].

    """

    @_equation("EQ-OPT-FD-007")
    def __init__(
        self,
        function: VectorFunction,
        point: Vector,
        axes: Sequence[Axis],
        factor: float,
    ) -> None:
        """Store the function with one output and what is known about the axes.

        A coordinate has a size if its curvature is known, or if it is not small. For
        the others the step for their own size is a guess.

        References:
            [EQ-OPT-FD-007]. No equation is evaluated.

        """
        self.function, self.point, self.axes = function, point, axes
        # Error of the function itself, measured when it matters.
        self.noise = -1.0
        self.evaluations = 0
        self._known: dict[Vector, float | None] = {}
        self.curved = [axis.error <= 1e-2 for axis in axes]
        self.sized = [
            curved or abs(x) >= 0.1
            for curved, x in zip(self.curved, point, strict=True)
        ]
        self.steps = [
            axis.step if curved else real_step(x, factor * self._size(x))
            for axis, curved, x in zip(axes, self.curved, point, strict=True)
        ]
        self.usual = [real_step(x, factor * max(abs(x), 1.0)) for x in point]

    @staticmethod
    @_equation("EQ-OPT-FD-007")
    def _size(x: float) -> float:
        """Return the size of a coordinate, one if it is zero.

        References:
            [EQ-OPT-FD-007].

        """
        return abs(x) if 0.0 < abs(x) < 0.1 else max(abs(x), 1.0)

    @_equation("EQ-OPT-FD-007")
    def _value(self, point: Vector) -> float | None:
        """Return the function at a place, or none outside of its domain.

        References:
            [EQ-OPT-FD-007]. No equation is evaluated.

        """
        if point not in self._known:
            self.evaluations += 1
            try:
                value = float(self.function(point)[0])
            except (ValueError, ArithmeticError, RuntimeError):
                value = math.nan
            self._known[point] = value if math.isfinite(value) else None
        return self._known[point]

    @_equation("EQ-OPT-FD-002")
    @_equation("EQ-OPT-FD-007")
    def _cross(self, i: int, a: float, j: int, b: float) -> tuple[float, float] | None:
        """Return the mixed quotient for two steps and its rounding error.

        References:
            [EQ-OPT-FD-002], [EQ-OPT-FD-007].

        """
        a, b = real_step(self.point[i], a), real_step(self.point[j], b)
        corners = [
            self._value(_moved(_moved(self.point, i, s * a), j, t * b))
            for s, t in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))
        ]
        values = [v for v in corners if v is not None]
        if len(values) < 4:
            return None
        difference = values[0] - values[1] - values[2] + values[3]
        error = max(_EPS * math.fsum(map(abs, values)), 4.0 * self.noise)
        noise = error / abs(4.0 * a * b)
        quotient = difference / (4.0 * a * b)
        return (quotient, noise) if math.isfinite(quotient + noise) else None

    @_equation("EQ-OPT-FD-007")
    def _floor(self, i: int, j: int) -> float:
        """Return the size below which a mixed derivative is of little importance.

        A tenth of the geometric mean of the curvatures along the two axes.

        References:
            [EQ-OPT-FD-007].

        """
        if not (self.curved[i] and self.curved[j]):
            return 0.0
        one, two = (abs(self.axes[k].curvature) for k in (i, j))
        return 0.1 * math.sqrt(one) * math.sqrt(two)

    @_equation("EQ-OPT-FD-008")
    @_source("REF-MORE-WILD-2011", where=None, relation="background")
    def _measured_noise(self) -> float:
        """Return the error of the function, from differences of high order.

        The function is evaluated at seven places that are close together. A smooth
        change is gone after a few differences, and errors of the function are left.

        References:
            [EQ-OPT-FD-008], [REF-MORE-WILD-2011].

        """
        table = []
        for m in range(7):
            place = tuple(
                x + m * _TINY * max(abs(x), abs(step)) * (1.0 + 0.1 * k)
                for k, (x, step) in enumerate(zip(self.point, self.usual, strict=True))
            )
            value = self._value(place)
            if value is None:
                return 0.0
            table.append(value)
        found = 0.0
        for order in range(1, 5):
            table = [b - a for a, b in pairwise(table)]
            square = math.fsum(v * v for v in table) / len(table)
            if order > 1:
                found = max(found, math.sqrt(square / math.comb(2 * order, order)))
        return found

    @_equation("EQ-OPT-FD-007")
    def derivative(self, i: int, j: int) -> tuple[float, float]:
        """Return the mixed derivative of two coordinates, and an estimate of its error.

        The quotient for the steps of the two axes is taken if it passes its test. If
        not, the error of the function is measured, and the test is repeated with it.
        Then the steps are searched.

        Raises:
            ValueError: If no steps give even one digit of a derivative that is seen.

        References:
            [EQ-OPT-FD-007].

        """
        found = self._tested(i, j)
        if found is None and self.noise < 0.0:
            self.noise = 2.0 * self._measured_noise()
            found = self._tested(i, j)
        if found is None:
            found = self._searched(i, j)
        if found is None:
            raise ValueError(
                f"no steps settle the mixed derivative of coordinates {i} and {j}"
            )
        return found

    @_equation("EQ-OPT-FD-007")
    def _tested(self, i: int, j: int) -> tuple[float, float] | None:
        """Return the quotient for the steps of the two axes, or none if it is no good.

        It is taken if 0.37 of the steps gives the same one. If it does not stand out,
        it is taken as it is, unless other steps show something.

        References:
            [EQ-OPT-FD-007].

        """
        a, b = self.steps[i], self.steps[j]
        found = self._cross(i, a, j, b)
        check = self._cross(i, _PROBE_FACTOR * a, j, _PROBE_FACTOR * b)
        if found is None or check is None:
            return None
        (one, noise), (two, more) = found, check
        if abs(one) <= 4.0 * noise and abs(two) <= 4.0 * more:
            return self._hidden(i, j, one, noise)
        size, limit = max(abs(one), abs(two), self._floor(i, j)), _CLOSE
        if self.curved[i] and self.curved[j]:
            limit = max(limit, *(10.0 * self.axes[k].error for k in (i, j)))
        if abs(one - two) > limit * size + 4.0 * more or noise > limit * size:
            return None
        good = self._holds_near(i, a, j, b, one)
        return (one, abs(one - two) + noise) if good else None

    @_equation("EQ-OPT-FD-007")
    def _differs(self, i: int, a: float, j: int, b: float, value: float) -> bool:
        """Return whether two steps show another mixed derivative than the given one.

        They do if two pairs of shorter steps repeat the deviation. Errors of the
        function do not repeat, and a difference that is zero shows nothing.

        References:
            [EQ-OPT-FD-007].

        """
        off = 0.0
        for share in (1.0, _PROBE_FACTOR, _PROBE_FACTOR**2):
            found = self._cross(i, share * a, j, share * b)
            if found is None or found[0] == 0.0:
                return False
            again = found[0] - value
            if share == 1.0:
                off = again
                if abs(off) <= 1e-2 * abs(value) + 4.0 * found[1]:
                    return False
            elif abs(off - again) > 0.2 * min(abs(off), abs(again)):
                return False
        return True

    @_equation("EQ-OPT-FD-007")
    def _holds_near(self, i: int, a: float, j: int, b: float, value: float) -> bool:
        """Return whether shorter steps give the same derivative, where they matter.

        They do for coordinates that say nothing about their unit. A product of two
        coordinates can hide what happens over a millionth of them.

        References:
            [EQ-OPT-FD-007].

        """
        steps = []
        for k, step in ((i, a), (j, b)):
            near = [s * self.usual[k] for s in _NEAR if s * self.usual[k] < step]
            small = abs(self.point[k]) < self.usual[k]
            steps.append((step, *near) if small else (step,))
        others = list(product(*steps))[1:]
        return not any(self._differs(i, one, j, two, value) for one, two in others)

    @_equation("EQ-OPT-FD-007")
    def _hidden(
        self, i: int, j: int, quotient: float, noise: float
    ) -> tuple[float, float] | None:
        """Return a mixed derivative that does not stand out, or none if it does.

        It is accepted if its rounding error is small against the curvatures along the
        axes, or against the function over the sizes of the two coordinates. Otherwise
        other steps are tried, and the quotient with the smallest error is returned.

        References:
            [EQ-OPT-FD-007].

        """
        x, y = self.point[i], self.point[j]
        a, b = self.steps[i], self.steps[j]
        level = abs(self._value(self.point) or 0.0)
        if 0.0 < noise <= 1e-2 * self._floor(i, j):
            return (quotient, noise) if self._holds_near(i, a, j, b, 0.0) else None
        if min(abs(x), abs(y)) >= 0.1 and noise * abs(x) * abs(y) <= 1e-6 * level:
            return quotient, noise
        shares = [_ELSEWHERE if abs(self.point[k]) < 0.1 else (1.0,) for k in (i, j)]
        for s, t in product(*shares):
            if self._differs(i, s * a, j, t * b, 0.0):
                return None
            found = self._cross(i, s * a, j, t * b)
            if found is not None and found[1] < noise:
                quotient, noise = found
        return quotient, noise

    @_equation("EQ-OPT-FD-007")
    @_source("REF-RIDDERS-1982", where=None, relation="background")
    def _searched(self, i: int, j: int) -> tuple[float, float] | None:
        """Return the derivative by one coordinate of the difference along the other.

        The two coordinates take turns: the step that was found for one of them is used
        while that of the other is searched, until two results in a row agree.

        References:
            [EQ-OPT-FD-007], [REF-RIDDERS-1982].

        """
        starts = [self.steps[j], self.usual[j]]
        if not self.sized[j]:
            starts += [share * self.usual[j] for share in _LADDER]
        nearest, best = math.inf, (0.0, 0.0)
        for start in dict.fromkeys(starts):
            p, q, step = i, j, start
            before: _Found | None = None
            for _ in range(4):
                found = self._along(p, q, step)
                if found is None:
                    break
                if before is not None:
                    size = max(abs(found.value), abs(before.value), self._floor(i, j))
                    error = found.error * abs(found.value)
                    apart = max(abs(found.value - before.value), error) / size
                    if apart < nearest:
                        nearest, best = apart, (found.value, apart * size)
                    if apart <= _CLOSE:
                        return best
                p, q, step, before = q, p, found.step, found
        return best if nearest <= _POOR else None

    @_equation("EQ-OPT-FD-001")
    @_equation("EQ-OPT-FD-007")
    def _along(self, p: int, q: int, step: float) -> _Found | None:
        """Return a mixed derivative whose step along ``p`` is searched, or none.

        The step along ``q`` is given.

        References:
            [EQ-OPT-FD-001], [EQ-OPT-FD-007].

        """
        h = real_step(self.point[q], step)

        @_equation("EQ-OPT-FD-001")
        def ends(point: Vector) -> tuple[float, float]:
            """Return the function after a step along ``q`` to both sides.

            References:
                [EQ-OPT-FD-001]. No equation is evaluated.

            """
            above = self._value(_moved(point, q, h))
            below = self._value(_moved(point, q, -h))
            if above is None or below is None:
                raise ValueError("function ends within the step")
            return above, below

        @_equation("EQ-OPT-FD-001")
        def slope(point: Vector) -> Vector:
            """Return the difference quotient along ``q``.

            References:
                [EQ-OPT-FD-001].

            """
            above, below = ends(point)
            return ((above - below) / (2.0 * h),)

        try:
            largest = max(map(abs, ends(self.point)))
        except ValueError:
            return None
        rounding = max(_EPS * largest, self.noise) / abs(h)
        search = StepSearch(
            slope,
            self.point,
            slope(self.point),
            p,
            1,
            _CENTRAL_FACTOR,
            errors=(rounding,),
        )
        quotient, move, error = search.straight()[0], search.usual, 1e-5
        if quotient is None:
            if not search.run():
                return None
            best = search.best(0)
            quotient, move, error = best.first[0], best.steps[0], best.error(1)
        if abs(quotient) <= 4.0 * rounding / move and self._floor(p, q) == 0.0:
            return None
        return _Found(quotient, move, error)
