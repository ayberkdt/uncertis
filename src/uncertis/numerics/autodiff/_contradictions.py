"""Automatic derivatives that the values of the function contradict.

A result that comes from a search which is steered by comparisons, such as a bisection,
has the right value and no derivative. The quotients of the function show it: over a
distance the function changes by more than its derivative says.

What counts are distances of 0.1 and of 0.8 percent of an input. A search has a
tolerance, and over shorter distances its result often stays the same, just as the
derivative says. A slope is contradicted if the quotients over two distances agree with
each other and not with the slope. A function that is rough over these distances has
quotients that do not agree with each other, and its slope is accepted. A slope is
refuted if the slopes on both sides of the point are contradicted as well.

Main entry points:
    ``refuse_lost_derivatives``: raises
        :class:`~uncertis.numerics.LostDerivativeError`.

Assumptions:
    The values have relative errors of about ``1e-14``. Quotients with fewer than two
    digits say nothing.

Common pitfalls:
    - A slope that lacks less than one percent is accepted.
    - An input that is zero does not say in which unit it is measured. Then the
      distances are 0.001 and 0.008.

References:
    [EQ-AD-CONFIRM-001], [EQ-OPT-FD-001].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.autodiff.forward import LostDerivativeError, jacobian

__all__: list[str] = []

Vector = tuple[float, ...]

#: Largest share of a slope that may be missing, and largest relative difference between
#: two quotients that agree with each other
_SAME_SLOPE: Final = 1e-2
_SAME_QUOTIENT: Final = 1e-1
#: Relative error of a value of the function
_NOISE: Final = 1e-14
#: Distances relative to the inputs. The first one is for functions that change fast.
_STEPS: Final = (2.0**-17, 2.0**-10, 2.0**-7)
#: With more inputs several of them move at the same time.
_MOST_DIRECTIONS: Final = 64


@_equation("EQ-OPT-FD-001")
def _quotients(ahead: float, centre: float, behind: float, step: float) -> Vector:
    """Return the central, forward and backward quotient, as far as they exist.

    References:
        [EQ-OPT-FD-001].

    """
    sides = ((ahead - centre) / step, (centre - behind) / step)
    finite = tuple([slope for slope in sides if math.isfinite(slope)])
    return (0.5 * finite[0] + 0.5 * finite[1], *finite) if len(finite) == 2 else finite


@_equation("EQ-AD-CONFIRM-001")
def _distance(slope: float, value: float, quotients: Vector, step: float) -> float:
    """Return how far a slope is from the nearest quotient.

    At a kink the slope may be that of one side.

    Returns:
        Zero if they agree, and ``nan`` if the quotients have too few digits.

    References:
        [EQ-AD-CONFIRM-001].

    """
    limit = _SAME_SLOPE * max([abs(slope), *map(abs, quotients)])
    noise = _NOISE * abs(value) / step
    if not quotients or noise > limit:
        return math.nan
    distance = min([abs(quotient - slope) for quotient in quotients])
    return distance if distance > limit + noise else 0.0


@_equation("EQ-AD-CONFIRM-001")
def _instead_of(slope: float, value: float, seen: Sequence[Vector]) -> float | None:
    """Return the slope that the quotients agree on if they contradict the given one.

    Args:
        slope: The slope that is compared.
        value: The value of the function.
        seen: The quotients over each of the distances.

    Returns:
        ``None`` if the slope is accepted, and ``nan`` if the quotients say nothing.

    References:
        [EQ-AD-CONFIRM-001].

    """
    pairs = zip(seen, _STEPS, strict=True)
    far = [_distance(slope, value, quotients, step) for quotients, step in pairs]
    if all(map(math.isnan, far)):
        return math.nan
    if 0.0 in far[1:]:
        return None  # Over the shortest distance a search may stay where it is.
    for k in range(1, len(far)):
        if far[k - 1] > 0.0 and far[k] > 0.0:
            one, two = seen[k - 1][0], seen[k][0]
            if abs(one - two) <= _SAME_QUOTIENT * max(abs(one), abs(two)):
                return two
    return None


class _Comparison:
    """A function of the user around a point, by its values and by its derivatives.

    References:
        [EQ-AD-CONFIRM-001].

    """

    __slots__ = ("_differentiated", "_function", "_lengths", "_results", "directions")

    @_equation("EQ-AD-CONFIRM-001")
    def __init__(
        self,
        differentiated: Callable[[Sequence[Any]], Sequence[Any]],
        function: Callable[[Sequence[float]], Sequence[float]],
        lengths: Sequence[float],
        results: int,
    ) -> None:
        """Choose the unit of every input.

        Args:
            differentiated: The function for dual numbers.
            function: The same for floats.
            lengths: The units.
            results: Number of results.

        References:
            [EQ-AD-CONFIRM-001].

        """
        self._differentiated, self._function = differentiated, function
        self._lengths, self._results = lengths, results
        self.directions = min(len(lengths), _MOST_DIRECTIONS)

    @_equation("EQ-AD-CONFIRM-001")
    def moved(self, point: Sequence[float], by: dict[int, Any]) -> list[Any]:
        """Return a point after a move along some directions.

        References:
            [EQ-AD-CONFIRM-001].

        """
        there: list[Any] = list(point)
        for direction, step in by.items():
            for i in range(direction, len(there), self.directions):
                there[i] = point[i] + step * self._lengths[i]
        return there

    @_equation("EQ-AD-CONFIRM-001")
    def values(self, point: Sequence[float]) -> Sequence[float]:
        """Return the results at a point, ``nan`` outside the domain.

        References:
            [EQ-AD-CONFIRM-001]. The function is evaluated.

        """
        try:
            found = self._function(point)
        except (ValueError, ArithmeticError):
            found = ()
        return found if len(found) == self._results else (math.nan,) * self._results

    @_equation("EQ-AD-CONFIRM-001")
    def slopes(
        self, point: Sequence[float], directions: Sequence[int]
    ) -> Sequence[Sequence[float]] | None:
        """Return the automatic slopes of every result, or ``None`` if there are none.

        References:
            [EQ-AD-CONFIRM-001].

        """

        def along(by: Sequence[Any]) -> Sequence[Any]:
            """Return the results after a move along the directions.

            References:
                [EQ-AD-CONFIRM-001]. The function is evaluated.

            """
            steps = dict(zip(directions, by, strict=True))
            return self._differentiated(self.moved(point, steps))

        try:
            rows = jacobian(along, (0.0,) * len(directions))
        except (TypeError, ValueError, ArithmeticError):
            return None  # Only the reverse mode knows the function.
        return rows if len(rows) == self._results else None

    @_equation("EQ-AD-CONFIRM-001")
    def instead_of(
        self,
        point: Sequence[float],
        values: Sequence[float],
        direction: int,
        slopes: dict[int, float],
    ) -> dict[int, float]:
        """Return the right slopes of those results whose slopes are contradicted.

        Args:
            point: The point.
            values: The results there.
            direction: The direction.
            slopes: The automatic slopes, by the number of the result.

        Returns:
            ``nan`` for a slope about which the quotients say nothing.

        References:
            [EQ-AD-CONFIRM-001].

        """
        slopes = {k: slope for k, slope in slopes.items() if math.isfinite(slope)}
        if not slopes:
            return {}
        sides = [
            [self.values(self.moved(point, {direction: h})) for h in (step, -step)]
            for step in _STEPS
        ]
        found = {}
        for k, slope in slopes.items():
            seen = [
                _quotients(ahead[k], values[k], behind[k], step)
                for (ahead, behind), step in zip(sides, _STEPS, strict=True)
            ]
            right = _instead_of(slope, values[k], seen)
            if right is not None:
                found[k] = right
        return found

    @_equation("EQ-AD-CONFIRM-001")
    def is_lost(self, point: Sequence[float], direction: int, result: int) -> bool:
        """Return whether the slope is contradicted on both sides of a point as well.

        A search lacks its derivative everywhere. A function with a kink or a narrow
        peak close to the point has the right slopes farther away.

        References:
            [EQ-AD-CONFIRM-001].

        """
        for step in (_STEPS[-1], -_STEPS[-1]):
            there = self.moved(point, {direction: step})
            values = self.values(there)
            rows = self.slopes(there, [direction])
            if rows is None or not math.isfinite(values[result]):
                continue
            slope = {result: rows[result][0]}
            right = self.instead_of(there, values, direction, slope)
            if math.isnan(right.get(result, math.nan)):
                return False
        return True


@_equation("EQ-AD-CONFIRM-001")
@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def refuse_lost_derivatives(
    differentiated: Callable[[Sequence[Any]], Sequence[Any]],
    function: Callable[[Sequence[float]], Sequence[float]],
    centre: Sequence[float],
    values: Sequence[float],
) -> None:
    """Raise an error if the values of a function contradict its automatic derivatives.

    It takes one run of the forward mode and six calls for each of up to 64 directions,
    and some more if a slope is contradicted. The unit of an input is its own size. If
    the quotients have too few digits then, because the input is close to zero, the unit
    is one.

    Args:
        differentiated: The function for dual numbers. It returns its results as a list.
        function: The same for floats.
        centre: The point.
        values: The results there, all of them finite.

    Raises:
        LostDerivativeError: If a derivative is refuted.

    Equation:
        [EQ-AD-CONFIRM-001].

    References:
        [EQ-AD-CONFIRM-001], [REF-GRIEWANK-WALTHER-2008].

    """
    own = [abs(v) or 1.0 for v in centre]
    count = min(len(own), _MOST_DIRECTIONS)
    left = {direction: list(range(len(values))) for direction in range(count)}
    for lengths in (own, [max(1.0, length) for length in own]):
        here = _Comparison(differentiated, function, lengths, len(values))
        rows = here.slopes(centre, list(left)) if left else None
        if rows is None:
            return
        for place, (direction, results) in enumerate(list(left.items())):
            slopes = {k: rows[k][place] for k in results}
            right = here.instead_of(centre, values, direction, slopes)
            for k, slope in right.items():
                if math.isfinite(slope) and here.is_lost(centre, direction, k):
                    inputs = ", ".join(map(str, range(direction, len(own), count)))
                    unit = lengths[direction]
                    raise LostDerivativeError(
                        f"the automatic derivative of result {k} along input {inputs} "
                        f"is {slopes[k] / unit:.6g}, and differences of the function "
                        f"give {slope / unit:.6g}. The function may contain a search "
                        "that is steered by comparisons, for example a bisection; such "
                        "a loop has no derivative"
                    )
            left[direction] = [k for k, slope in right.items() if math.isnan(slope)]
        # The unit one is only for inputs that are smaller.
        left = {d: results for d, results in left.items() if results and own[d] < 1.0}
