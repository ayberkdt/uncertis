"""The search for the steps of central differences.

The differences with a step and with 0.37 of it must agree. If they do not, other steps
are tried, and the one with the smallest estimate of the error is taken
([EQ-OPT-FD-006]). The public functions stand in
:mod:`uncertis.numerics.optimize.settled_differences`.

Main entry points:
    ``StepSearch``: The steps for one coordinate of a vector function.
    ``Pair``: The differences of one output for a step and for 0.37 of it.

Assumptions:
    The function is smooth over some distance around the point. Its values have relative
    errors of a few units in the last place.

Common pitfalls:
    - Agreement is an observation and no proof.

References:
    [EQ-OPT-FD-001], [EQ-OPT-FD-002], [EQ-OPT-FD-004], [EQ-OPT-FD-006],
    [REF-RIDDERS-1982].

"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.many_points import Ahead
from uncertis.numerics.linalg import Vector
from uncertis.numerics.optimize._common import _EPS, VectorFunction
from uncertis.numerics.optimize.finite_differences import (
    _PROBE_FACTOR,
    _moved,
)

__all__ = ["AGREEMENT", "Pair", "StepSearch", "ask_for_steps", "real_step"]

# A quotient is settled when a step of 0.37 of the length changes it by less than this
# share, for first and for second derivatives. With one half all places would be in step
# with a function of the same period.
AGREEMENT: Final = {1: 1e-5, 2: 1e-4}

# Ratios of steps. They are irrational: a step that is a multiple of a period by chance
# must not be one again when it is changed.
_SHORTER: Final = math.sqrt(0.02)
_LONGER: Final = math.sqrt(30.0)
_FAR_SHORTER: Final = math.sqrt(1.1e-4)
_FAR_LONGER: Final = math.sqrt(1.1e4)

# Places, in usual steps, at which a function is looked at if the coordinate is so small
# that it says nothing about its unit.
_FAR: Final = (1e5, 1e10)
_NEAR: Final = (1e-3, 1e-6, 1e-9)


@_equation("EQ-OPT-FD-003")
def real_step(x: float, wanted: float) -> float:
    """Return the step by which a coordinate really moves.

    References:
        [EQ-OPT-FD-003].

    """
    return (x + wanted) - x or wanted


@dataclass(frozen=True, slots=True)
class Pair:
    """First and second differences of one output, with a step and with 0.37 of it.

    Attributes:
        steps: The two steps.
        first: The two first differences over their steps.
        second: The two second differences over the squares of their steps.
        rounding: Rounding error of a sum of the values.
        alone: Whether no other step repeats the derivative. The two differences can
            agree by chance then, and no digit counts as known.

    References:
        [EQ-OPT-FD-001], [EQ-OPT-FD-002], [EQ-OPT-FD-006].

    """

    steps: tuple[float, float]
    first: tuple[float, float]
    second: tuple[float, float]
    rounding: float
    alone: bool = False

    @_equation("EQ-OPT-FD-006")
    def parts(self, order: int) -> tuple[float, float, float]:
        """Return the size of a derivative, its change with the step, and the rounding.

        References:
            [EQ-OPT-FD-006].

        """
        h = self.steps[1]
        a, b = self.first if order == 1 else self.second
        noise = self.rounding / h if order == 1 else 2.0 * self.rounding / h / h
        return max(abs(a), abs(b)), abs(a - b), noise

    @_equation("EQ-OPT-FD-006")
    def error(self, order: int) -> float:
        """Return the error of a derivative relative to it, one if nothing is seen.

        Next to a stationary point the first derivative does not stand out, and its
        relative error says nothing. It is good enough there if the error is a small
        share of its change over one step.

        References:
            [EQ-OPT-FD-006].

        """
        size, off, noise = self.parts(order)
        share = min((off + noise) / size, 1.0) if size > 0.0 else 1.0
        if self.alone:
            return 1.0
        if order == 1 and share > AGREEMENT[1] and self.error(2) <= 0.1:
            change = abs(self.second[1]) * self.steps[0]
            if noise <= 1e-3 * change and off <= max(4.0 * noise, 1e-5 * change):
                return AGREEMENT[1]
        return share

    @_equation("EQ-OPT-FD-006")
    def spread(self, order: int) -> float:
        """Return the absolute error of a derivative.

        References:
            [EQ-OPT-FD-006].

        """
        return sum(self.parts(order)[1:])

    @_equation("EQ-OPT-FD-001")
    @_equation("EQ-OPT-FD-002")
    def log_difference(self, order: int) -> float:
        """Return the logarithm of a difference over the longer step.

        References:
            [EQ-OPT-FD-001], [EQ-OPT-FD-002].

        """
        size = abs((self.first if order == 1 else self.second)[0])
        return math.log(size) + order * math.log(self.steps[0]) if size else -math.inf

    @_equation("EQ-OPT-FD-006")
    def seen(self, order: int) -> bool:
        """Return whether a derivative stands out from the rounding errors.

        References:
            [EQ-OPT-FD-006].

        """
        size, _, noise = self.parts(order)
        return size > 4.0 * noise

    @_equation("EQ-OPT-FD-006")
    def excludes(self, other: Pair, order: int, *, repeated: bool = False) -> bool:
        """Return whether these shorter steps say that another derivative is wrong.

        It must differ by more than 100 times the errors here, since these can be small
        by chance. If a further step has repeated the first digit, a difference by one
        half is meant.

        References:
            [EQ-OPT-FD-006].

        """
        if self.steps[0] >= other.steps[0]:
            return False
        mine, theirs = self.spread(order), other.spread(order)
        a, b = ((v.first if order == 1 else v.second)[0] for v in (self, other))
        room = 0.5 * abs(a) if repeated else 100.0 * mine
        return abs(a - b) > room + 4.0 * theirs

    @_equation("EQ-OPT-FD-006")
    def surprise(self, order: int, move: float, change: float) -> tuple[float, float]:
        """Return the deviation of a derivative over a short move, and its uncertainty.

        For a first derivative the prediction is a parabola with the two derivatives,
        which are known up to their own errors. For a second one ``change`` is the
        second difference, where the slope does not count.

        References:
            [EQ-OPT-FD-006].

        """
        _, off, noise = self.parts(2)
        bow, known = self.second[1], 4.0 * (off + noise)
        if order == 2:
            return change / move / move - bow, 1e-3 * abs(bow) + known
        bow, known, line = 0.5 * bow * move, 0.5 * known * abs(move), self.first[1]
        _, off, noise = self.parts(1)
        known += 1e-3 * (abs(line) + abs(bow)) + 4.0 * (off + noise)
        return change / move - line - bow, known

    @property
    @_equation("EQ-OPT-FD-006")
    def long(self) -> bool:
        """Whether the step is too long, so that a shorter one gives something else.

        References:
            [EQ-OPT-FD-006].

        """
        return any(
            off > 4.0 * noise for _, off, noise in (self.parts(1), self.parts(2))
        )


@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-006")
def ask_for_steps(function: Ahead, points: Iterable[Vector], factor: float) -> None:
    """Ask for the outputs that first derivatives at some points are certain to need.

    These are the outputs at the point and beside it, for the usual step of every
    coordinate. Where they show a change, the search looks at 0.37 of the step, too.

    Args:
        function: Vector-valued function that takes many points.
        points: Points of the derivatives.
        factor: Usual step relative to the coordinate.

    References:
        [EQ-OPT-FD-001], [EQ-OPT-FD-006].

    """
    asked = list(points)
    moves = [
        (point, index, real_step(x, factor * max(abs(x), 1.0)))
        for point in asked
        for index, x in enumerate(point)
    ]
    both = [_moved(point, i, move) for point, i, h in moves for move in (h, -h)]
    function.ask([*asked, *both])
    between: list[Vector] = []
    for k, (point, index, h) in enumerate(moves):
        found = [function.seen(at) for at in (point, both[2 * k], both[2 * k + 1])]
        if any(isinstance(value, Exception) for value in found):
            continue
        now, above, below = (tuple([float(v) for v in value]) for value in found)
        if all(map(math.isfinite, (*above, *below))) and not above == below == now:
            step = real_step(point[index], _PROBE_FACTOR * h)
            between.append(_moved(point, index, step))
    function.ask(between)


# What stands for an output if all steps so far were too long for it.
_UNKNOWN: Final = Pair((math.inf, math.inf), (0.0, 0.0), (0.0, 0.0), 0.0)


class StepSearch:
    """The search for the step of one coordinate, for every output on its own.

    Attributes:
        evaluations: Number of evaluations of the function.
        usual: Step of the usual rule.
        found: The differences of the outputs that are settled.
        tried: The differences of every output for the steps that suit it so far.
        hidden: Outputs that change, but not as the usual step says.
        seen: Outputs whose derivative stands out from rounding errors at some step.
        ceiling: Steps from which on the differences of an output are wrong.
        dropped: The settled differences that were found wrong in this way.
        rough: Number of levels in a row at which only errors of an output have grown.
        bursts: Whether a number was too large at some place.

    References:
        [EQ-OPT-FD-006], [REF-RIDDERS-1982].

    """

    @_equation("EQ-OPT-FD-006")
    def __init__(
        self,
        function: VectorFunction,
        point: Vector,
        centre: Vector,
        index: int,
        order: int,
        factor: float,
        errors: Vector | None = None,
    ) -> None:
        """Store the function.

        Args:
            function: Vector-valued function of a vector.
            point: Point of the derivative.
            centre: The outputs there.
            index: The coordinate.
            order: Order of the derivative, one or two.
            factor: Usual step relative to the coordinate.
            errors: Rounding errors of the outputs, if they are larger than those of the
                numbers themselves.

        References:
            [EQ-OPT-FD-006]. No equation is evaluated.

        """
        self.function, self.point, self.centre = function, point, centre
        self.index, self.order, self.factor = index, order, factor
        self.errors = errors or (0.0,) * len(centre)
        self.size = abs(point[index])
        self.usual = self._exact(factor * max(self.size, 1.0))
        self.evaluations = 0
        self.found: dict[int, Pair] = {}
        self.tried: dict[int, list[Pair]] = {i: [] for i in range(len(centre))}
        self.hidden: set[int] = set()
        self.seen: set[int] = set()
        self.ceiling: dict[int, float] = {}
        self.dropped: dict[int, Pair] = {}
        self.rough: dict[int, int] = {}
        self.bursts = False
        self._open: list[int] = list(range(len(centre)))
        self._known: dict[float, Vector | None] = {}

    @_equation("EQ-OPT-FD-003")
    def _exact(self, wanted: float) -> float:
        """Return the step by which the coordinate really moves.

        References:
            [EQ-OPT-FD-003].

        """
        return real_step(self.point[self.index], wanted)

    @_equation("EQ-OPT-FD-006")
    def _after(self, move: float) -> Vector | None:
        """Return the outputs after a move of the coordinate, or none if there are none.

        A number that is too large is noted: a function that bursts depends on the
        coordinate, and one that ends may not. A model that cannot be solved at a place
        has no value there.

        References:
            [EQ-OPT-FD-006]. No equation is evaluated.

        """
        if move not in self._known:
            self.evaluations += 1
            found: Vector | None = None
            try:
                values = self.function(_moved(self.point, self.index, move))
                found = tuple(float(v) for v in values)
            except (ValueError, RuntimeError):
                pass
            except ArithmeticError:
                self.bursts = True
            if found is not None and len(found) != len(self.centre):
                raise ValueError("vector function changed output length")
            if found is not None and not all(map(math.isfinite, found)):
                self.bursts = self.bursts or any(map(math.isinf, found))
                found = None
            self._known[move] = found
        return self._known[move]

    @_equation("EQ-OPT-FD-006")
    def _beside(self, move: float) -> tuple[Vector, float] | None:
        """Return the outputs after a move to one side, or else to the other side.

        References:
            [EQ-OPT-FD-006]. No equation is evaluated.

        """
        for way in (move, -move):
            there = self._after(way)
            if there is not None:
                return there, way
        return None

    @_equation("EQ-OPT-FD-006")
    def _cut(self, step: float) -> bool:
        """Return whether the function ends within a step.

        References:
            [EQ-OPT-FD-006]. No equation is evaluated.

        """
        return None in (self._after(step), self._after(-step))

    @_equation("EQ-OPT-FD-004")
    @_equation("EQ-OPT-FD-006")
    def _sides(self, step: float) -> tuple[Vector, Vector, float] | None:
        """Return the outputs after a step up and one down, and their share of rounding.

        Where one side has no value, the parabola through the point and two values of
        the other side is continued. The quotient is then the one-sided one of
        [EQ-OPT-FD-004]. A second derivative needs both sides.

        References:
            [EQ-OPT-FD-004], [EQ-OPT-FD-006].

        """
        above, below = self._after(step), self._after(-step)
        if above is not None and below is not None:
            return above, below, 1.0
        near = below if above is None else above
        far = self._after(-2.0 * step if above is None else 2.0 * step)
        if near is None or far is None or self.order == 2:
            return None
        beyond = tuple(
            3.0 * (now - a) + b
            for now, a, b in zip(self.centre, near, far, strict=True)
        )
        return (beyond, near, 3.0) if above is None else (near, beyond, 3.0)

    @_equation("EQ-OPT-FD-006")
    def _rounding(self, output: int) -> float:
        """Return the largest change of an output by rounding errors alone.

        References:
            [EQ-OPT-FD-006].

        """
        return 16.0 * _EPS * abs(self.centre[output]) + 8.0 * self.errors[output]

    @_equation("EQ-OPT-FD-002")
    @_equation("EQ-OPT-FD-006")
    def _quotients(self, move: float) -> tuple[list[float], float] | None:
        """Return the changes of all outputs over a move, and the move.

        For a second derivative they are the second differences.

        References:
            [EQ-OPT-FD-002], [EQ-OPT-FD-006].

        """
        if self.order == 1:
            found = self._beside(move)
            if found is None:
                return None
            pairs = zip(found[0], self.centre, strict=True)
            return [there - now for there, now in pairs], found[1]
        above, below = self._after(move), self._after(-move)
        if above is None or below is None:
            return None
        rows = zip(above, self.centre, below, strict=True)
        return [a - 2.0 * now + b for a, now, b in rows], move

    @_equation("EQ-OPT-FD-006")
    def _as_predicted(self, expected: Mapping[int, Pair]) -> bool:
        """Return whether outputs near the point are those that the differences predict.

        A coordinate that is smaller than the usual step says nothing about its unit. A
        pulse can be over after a microsecond, and a drift that goes on for hours hides
        it. For an output that is not as predicted, steps down to that place are too
        long. A deviation counts if shorter moves repeat it.

        References:
            [EQ-OPT-FD-006].

        """
        if self.size >= self.usual:
            return True
        left = dict(expected)
        for share in _NEAR:
            found = self._quotients(share * self.usual) if left else None
            if found is None:
                continue
            changes, move = found
            for i, pair in tuple(left.items()):
                off, known = pair.surprise(self.order, move, changes[i])
                known += self._rounding(i) / abs(move) ** self.order
                if abs(move) >= pair.steps[1] or abs(off) <= known or not changes[i]:
                    continue
                if self._repeats(i, pair, move, off):
                    self.hidden.add(i)
                    self.dropped[i] = pair
                    ceiling = min(1e3 * abs(move), pair.steps[0])
                    self.ceiling[i] = ceiling
                    self.tried[i] = [v for v in self.tried[i] if v.steps[0] < ceiling]
                    del left[i]
        return len(left) == len(expected)

    @_equation("EQ-OPT-FD-006")
    def _repeats(self, output: int, pair: Pair, move: float, off: float) -> bool:
        """Return whether two shorter moves show the same deviation from the prediction.

        Errors of the function do not repeat: they grow when the move shrinks. A change
        that is not seen at all is none of another size: ``log(1 + x^2)`` is zero for
        every ``x`` below ``1e-8``.

        References:
            [EQ-OPT-FD-006].

        """
        for share in (_PROBE_FACTOR, _PROBE_FACTOR**2):
            found = self._quotients(share * move)
            if found is None or found[0][output] == 0.0:
                return False
            again, _ = pair.surprise(self.order, found[1], found[0][output])
            if abs(off - again) > 0.2 * min(abs(off), abs(again)):
                return False
        return True

    @_equation("EQ-OPT-FD-006")
    def _look_elsewhere(self, outputs: Iterable[int]) -> None:
        """Note the outputs that do not change over the usual step, but elsewhere.

        The change can be lost in rounding errors, or the output can be back at its
        value. For a coordinate that is not small, a change that is not seen is of no
        importance.

        References:
            [EQ-OPT-FD-006].

        """
        waiting = [i for i in outputs if i not in self.hidden]
        if self.size >= self.usual or not waiting:
            return
        for share in _FAR:
            left = [i for i in waiting if i not in self.hidden]
            found = self._beside(share * self.usual) if left else None
            if found is not None:
                pairs = zip(found[0], self.centre, strict=True)
                changes = [abs(there - now) for there, now in pairs]
                self.hidden |= {i for i in left if changes[i] > self._rounding(i)}
        steps = (self.usual, _PROBE_FACTOR * self.usual)
        nothing = Pair(steps, (0.0, 0.0), (0.0, 0.0), 0.0)
        self._as_predicted(dict.fromkeys(waiting, nothing))

    @_equation("EQ-OPT-FD-006")
    def idle(self) -> bool:
        """Return whether nothing depends on the coordinate.

        A function that ends within the usual step depends on the coordinate in some
        way, and is looked at more closely.

        References:
            [EQ-OPT-FD-006].

        """
        if not self._after(self.usual) == self._after(-self.usual) == self.centre:
            return False
        self._look_elsewhere(range(len(self.centre)))
        return not self.hidden

    @_equation("EQ-OPT-FD-001")
    @_equation("EQ-OPT-FD-006")
    def derivatives(self) -> Vector | None:
        """Return the first derivative of every output, or none if one has no values.

        Outputs that are nearly straight over the usual step need no search.

        References:
            [EQ-OPT-FD-001], [EQ-OPT-FD-006].

        """
        quotients = self.straight()
        waiting = [i for i, v in enumerate(quotients) if v is None]
        if waiting and not self.run(waiting):
            return None
        return tuple(
            self.best(i).first[0] if v is None else v for i, v in enumerate(quotients)
        )

    @_equation("EQ-OPT-FD-001")
    @_equation("EQ-OPT-FD-006")
    def straight(self) -> list[float | None]:
        """Return the quotients of the usual rule where a function is nearly straight.

        A second difference that is small against the change excludes a bend and errors
        of the function, and the value after 0.37 of the step a curve of third order.
        An output that is bent has no quotient, and then those without a change have
        none either.

        References:
            [EQ-OPT-FD-001], [EQ-OPT-FD-006].

        """
        h, n = self.usual, len(self.centre)
        sides = self._sides(h)
        if sides is None:
            return [None] * n
        above, below, share = sides
        usual = [(a - b) / (2.0 * h) for a, b in zip(above, below, strict=True)]
        if self.idle():
            return list(usual)
        between = self._beside(self._exact(_PROBE_FACTOR * h))
        if between is None:
            return [None] * n
        near, part = between
        good: dict[int, Pair] = {}
        still: list[int] = []
        for i, quotient in enumerate(usual):
            a, b, now = above[i], below[i], self.centre[i]
            change = abs(a - b)
            rounding = share * (_EPS * (abs(a) + abs(b)) + 2.0 * self.errors[i])
            bend = max(abs(a - 2.0 * now + b), abs(near[i] - now - part * quotient))
            if max(change, bend) <= 4.0 * rounding:
                still.append(i)
            elif max(bend, rounding) <= 1e-5 * change and math.isfinite(quotient):
                pair = (quotient, quotient)
                good[i] = Pair((h, abs(part)), pair, (0.0, 0.0), 0.0)
            else:
                self.seen.add(i)
        self._look_elsewhere(still)
        self._as_predicted(good)
        if self.bursts and self._cut(h):
            self.hidden |= set(still)
        fits = {i for i in good if i not in self.hidden}
        if len(fits) + len(still) == n and good and self.hidden.isdisjoint(still):
            fits.update(still)
        return [v if i in fits else None for i, v in enumerate(usual)]

    @_equation("EQ-OPT-FD-001")
    @_equation("EQ-OPT-FD-002")
    @_equation("EQ-OPT-FD-006")
    def _level(self, wanted: float) -> dict[int, Pair] | None:
        """Return the differences of the open outputs for a step, if there are values.

        References:
            [EQ-OPT-FD-001], [EQ-OPT-FD-002], [EQ-OPT-FD-006].

        """
        h = self._exact(wanted)
        k = self._exact(_PROBE_FACTOR * h)
        long = self._sides(h)
        short = None if long is None else self._sides(k)
        if long is None or short is None:
            return None
        level = {}
        for i in self._open:
            now, (a, b), (c, d) = (
                self.centre[i],
                *((v[0][i], v[1][i]) for v in (long, short)),
            )
            first = ((a - b) / (2.0 * h), (c - d) / (2.0 * k))
            second = ((a - 2.0 * now + b) / h / h, (c - 2.0 * now + d) / k / k)
            rounding = _EPS * (abs(c) + 2.0 * abs(now) + abs(d)) + 4.0 * self.errors[i]
            level[i] = Pair((h, k), first, second, short[2] * rounding)
            if not all(map(math.isfinite, first if self.order == 1 else second)):
                return None
        return level

    @_equation("EQ-OPT-FD-006")
    def _take(self, level: Mapping[int, Pair]) -> None:
        """Note the differences for a step, and close the outputs that are settled.

        References:
            [EQ-OPT-FD-006].

        """
        ready = {}
        for i, pair in level.items():
            if pair.steps[0] < self.ceiling.get(i, math.inf):
                self.tried[i].append(pair)
                if pair.seen(self.order):
                    self.seen.add(i)
                if pair.error(self.order) <= AGREEMENT[self.order]:
                    if not self._excluded(i, pair):
                        ready[i] = pair
        self._as_predicted(ready)
        self.found |= {
            i: v for i, v in ready.items() if any(v is w for w in self.tried[i])
        }
        self._open = [i for i in self._open if i not in self.found]

    @_equation("EQ-OPT-FD-006")
    def best(self, output: int) -> Pair:
        """Return the first level that is settled for an output, else the best one.

        Levels that shorter steps exclude are left out. Errors of a function agree by
        chance now and then, but not at two levels: a digit counts if another level
        repeats it. If there is none, the smallest absolute error decides, since a
        derivative that is zero has no digits.

        References:
            [EQ-OPT-FD-006].

        """
        if output in self.found:
            return self.found[output]
        order, limit = self.order, AGREEMENT[self.order]
        tried = self.tried[output] or [_UNKNOWN]
        pairs = [v for v in tried if not self._excluded(output, v)] or tried
        good = [replace(v, alone=False) for v in pairs if self._repeated(v, pairs, 0.1)]
        if good:
            return min(good, key=lambda pair: max(pair.error(order), limit))
        return replace(min(pairs, key=lambda pair: pair.spread(order)), alone=True)

    @_equation("EQ-OPT-FD-006")
    def _repeated(self, pair: Pair, pairs: Iterable[Pair], limit: float) -> bool:
        """Return whether a derivative has small errors and another step repeats it.

        One digit is enough for the other step, which must not be nearly the same.

        References:
            [EQ-OPT-FD-006].

        """
        one = replace(pair, alone=False)
        if one.error(self.order) > limit:
            return False
        mine = (pair.first if self.order == 1 else pair.second)[0]
        for other in pairs:
            apart = abs(math.log(other.steps[0] / pair.steps[0])) > 0.2
            if apart and other.error(self.order) <= 0.3:
                value = (other.first if self.order == 1 else other.second)[0]
                if abs(value - mine) <= 0.3 * min(abs(value), abs(mine)):
                    return True
        return False

    @_equation("EQ-OPT-FD-006")
    def _excluded(self, output: int, pair: Pair) -> bool:
        """Return whether shorter steps say that a derivative is wrong.

        Two of them are needed, or one that gives two digits which another step repeats.
        Steps over which only rounding errors change say nothing. A parabola dominates
        everything else over a very long step, and its curvature is settled there.

        References:
            [EQ-OPT-FD-006].

        """
        tried = self.tried[output]
        against = [
            other
            for other in tried
            if other.excludes(pair, self.order) and (other.seen(1) or other.seen(2))
        ]
        return len(against) >= 2 or any(
            other.excludes(pair, self.order, repeated=True)
            and self._repeated(other, tried, 1e-2)
            for other in tried
        )

    @_equation("EQ-OPT-FD-006")
    def shortest(self, output: int) -> float:
        """Return the shortest step that is settled for an output, else the best one.

        References:
            [EQ-OPT-FD-006].

        """
        limit = AGREEMENT[self.order]
        pairs = self.tried[output]
        settled = [v.steps[0] for v in pairs if v.error(self.order) <= limit]
        return min(settled, default=self.best(output).steps[0])

    @_equation("EQ-OPT-FD-006")
    def _waiting(self) -> list[int]:
        """Return the open outputs whose derivative is seen at some level, or must be.

        References:
            [EQ-OPT-FD-006].

        """
        return [i for i in self._open if i in self.hidden or i in self.seen]

    @_equation("EQ-OPT-FD-006")
    def _done(self) -> bool:
        """Return whether some outputs are settled, and no other one is seen.

        References:
            [EQ-OPT-FD-006].

        """
        return len(self._open) < len(self.centre) and not self._waiting()

    @_equation("EQ-OPT-FD-006")
    @_source("REF-RIDDERS-1982", where=None, relation="background")
    def run(self, outputs: Sequence[int] = (0,)) -> bool:
        """Try steps for some outputs, and return whether they can be measured.

        References:
            [EQ-OPT-FD-006], [REF-RIDDERS-1982].

        """
        self._open = list(outputs)
        first = self._level(self.usual)
        own = self._own_level(first) if 0.0 < self.size < 0.1 else None
        for level in (first, own):
            self._take(level or {})
        for ratio in (30.0, 900.0):
            # With a large constant in the outputs the own step has few digits.
            step = ratio * self.factor * self.size
            if own is not None and step < self.usual and not self._done():
                self._take(self._level(step) or {})
        if self._done():
            return True
        shortest = 16.0 * _EPS * self.size if self.size > 0.0 else 1e-33
        # Steps beyond some tenths of a coordinate can lead a model out of its range.
        ways = [(_FAR_LONGER, 8 if self.size < self.usual else 3 - self.order)]
        if first is None or not self._ends(self.usual, first):
            ways.insert(0, (_FAR_SHORTER, 16))
        for ratio, most in ways:
            self._walk(self.usual, ratio, most, shortest)
            if self._done():
                return True
        late = [self.ceiling[i] for i in self._open if i in self.ceiling]
        if late:
            # The way up has shown that all steps from some length on are wrong.
            self._walk(10.0 * max(late), _FAR_SHORTER, 16, shortest)
            if self._done():
                return True
        self._refine()
        for i in [i for i in self._open if i in self.dropped]:
            if not self.best(i).excludes(self.dropped[i], self.order):
                # No shorter step says something else: the deviation was no evidence.
                self.found[i] = self.dropped[i]
                self._open.remove(i)
        return all(self._measured(i) for i in self._open)

    @_equation("EQ-OPT-FD-006")
    def _refine(self) -> None:
        """Try steps next to those that seem to give digits.

        The output with the largest error decides. If a shorter step gives two digits
        and no other one repeats them, the steps next to it are tried, too. This is done
        once more if no step repeats the best derivative of some output.

        References:
            [EQ-OPT-FD-006].

        """
        order = self.order
        for again in (False, True):
            waiting = [i for i in self._waiting() or self._open[:1] if self.tried[i]]
            middles = {i: self._middle(i) for i in waiting}
            known = [self._repeated(v, self.tried[i], 0.1) for i, v in middles.items()]
            if all(known) and (again or not known):
                return
            step = max(middles.values(), key=lambda pair: pair.error(order)).steps[0]
            single = [
                v.steps[0]
                for i in waiting
                for v in self.tried[i]
                if v.error(order) <= 1e-2 and not self._repeated(v, self.tried[i], 1e-2)
            ]
            for h in dict.fromkeys((step, min(single, default=step))):
                for ratio in (_SHORTER, _LONGER):
                    self._take(self._level(ratio * h) or {})

    @_equation("EQ-OPT-FD-006")
    def _middle(self, output: int) -> Pair:
        """Return the level next to which better ones can be.

        It is the one with the smallest error, if another step repeats its derivative.
        Otherwise the good steps are where the difference rises most: over shorter ones
        it is an error of the function, and over longer ones it has the size of the
        function. If it rises nowhere, the smallest absolute error decides.

        References:
            [EQ-OPT-FD-006].

        """
        order, tried = self.order, self.tried[output]
        best = min(tried, key=lambda pair: pair.error(order))
        if self._repeated(best, tried, 0.1):
            return best
        found = min(tried, key=lambda pair: pair.spread(order))
        most = math.log(300.0)
        levels = sorted(tried, key=lambda pair: pair.steps[0])
        for before, pair, after in zip(levels, levels[1:], levels[2:], strict=False):
            a, b, c = (v.log_difference(order) for v in (before, pair, after))
            if most < c - a < math.inf:
                sides = (before, pair) if b - a > c - b else (pair, after)
                found, most = min(sides, key=lambda pair: pair.error(order)), c - a
        return found

    @_equation("EQ-OPT-FD-006")
    def _own_level(self, first: dict[int, Pair] | None) -> dict[int, Pair] | None:
        """Return the differences for a step that suits the size of the coordinate.

        A coordinate can be small by chance or because of its unit. With a step for its
        own size and with the usual one the derivative is then the same. An output for
        which the usual step is worse, or wrong, is taken out of ``first``.

        References:
            [EQ-OPT-FD-006].

        """
        own = self._level(self.factor * self.size)
        if own is None or first is None:
            return own
        if any(
            own[i].seen(self.order) and own[i].excludes(pair, self.order)
            for i, pair in first.items()
        ):
            # Next to zero the own size is short, and has few digits.
            own = self._level(30.0 * self.factor * self.size) or own
        for i, pair in tuple(first.items()):
            mine, usual = own[i].spread(self.order), pair.spread(self.order)
            if mine < 1e-2 * usual or self._clash(pair, own[i]):
                del first[i]
        return own

    @_equation("EQ-OPT-FD-006")
    def _measured(self, output: int) -> bool:
        """Return whether the best difference of an open output says something.

        If the function ends near the point, rounding errors can be all that is left. A
        first derivative that is not seen with a step for the size of the coordinate is
        of no importance then. The error of a second one is of none if it does not
        change the slope over the longest step.

        References:
            [EQ-OPT-FD-006].

        """
        if output in self.ceiling and self.best(output).error(self.order) > 0.1:
            return False
        if not self.tried[output]:
            return False
        values = [v[output] for v in self._known.values() if v is not None]
        still = all(v == self.centre[output] for v in values)
        if len(values) == len(self._known) or still:
            return True
        if self.best(output).error(self.order) <= 1e-2:
            return True
        longest = max(self.tried[output], key=lambda pair: pair.steps[0])
        h, needed = longest.steps[0], self.usual
        if self.order == 1 and self.size > 0.0:
            needed = self.factor * self.size
        change = longest.spread(2) * h
        slope = max(abs(pair.first[0]) for pair in self.tried[output])
        bent = self.order == 2 and change > 1e-2 * slope
        return h >= 0.1 * needed and not bent

    @_equation("EQ-OPT-FD-006")
    def _walk(self, step: float, ratio: float, most: int, shortest: float) -> None:
        """Try steps that change by a ratio until all outputs settle or get worse.

        References:
            [EQ-OPT-FD-006].

        """
        for _ in range(most):
            step *= ratio
            level = self._level(step) if step >= shortest else None
            if level is None and (step < shortest or ratio > 1.0):
                return
            if level is None:
                continue
            self._take(self._confirmed(level) if ratio < 1.0 else level)
            if self._done() or (ratio < 1.0 and self._ends(step, level)):
                return
            waiting = self._waiting()
            if waiting and all(map(self._behind, waiting)):
                return

    @_equation("EQ-OPT-FD-006")
    def _behind(self, output: int) -> bool:
        """Return whether the good steps of an output are behind.

        The errors have then grown at two levels in a row.

        References:
            [EQ-OPT-FD-006].

        """
        tried = self.tried[output]
        if len(tried) < 3:
            return False
        good = min(tried, key=lambda pair: pair.error(self.order))
        limit = 10.0 * good.error(self.order)
        return self._repeated(good, tried, 1e-3) and all(
            pair.error(self.order) > limit for pair in tried[-2:]
        )

    @_equation("EQ-OPT-FD-006")
    def _ends(self, step: float, level: Mapping[int, Pair]) -> bool:
        """Return whether steps that are shorter than a level show nothing new.

        They do if the steps so far were too long for an output, or if the function ends
        within the level. Otherwise they are useless where only rounding errors change
        the quotients, and where errors of the function itself hide them. For a
        coordinate that says nothing about its unit two such levels are needed.

        References:
            [EQ-OPT-FD-006].

        """
        ends = True
        for i in self._open:
            pair = level.get(i)
            if pair is None or i in self.ceiling:
                return False
            rough = self._rough(i, pair)
            self.rough[i] = self.rough.get(i, 0) + 1 if rough else 0
            if self.rough[i] < (2 if self.size < self.usual else 1):
                ends = ends and not (self._cut(step) or pair.long)
        return ends

    @_equation("EQ-OPT-FD-006")
    def _rough(self, output: int, pair: Pair) -> bool:
        """Return whether errors of the function itself hide the derivative.

        A shorter step gives the same derivative with fewer digits then.

        References:
            [EQ-OPT-FD-006].

        """
        now = pair.error(self.order)
        return now < 0.1 and any(
            other.error(self.order) < min(now, 0.01)
            and other.steps[0] > pair.steps[0]
            and not self._apart(other, pair)
            for other in self.tried[output]
        )

    @_equation("EQ-OPT-FD-006")
    def _confirmed(self, level: dict[int, Pair]) -> dict[int, Pair]:
        """Return a level in which agreements by chance are marked.

        If the function has errors of its own, two quotients of errors agree now and
        then. A shorter step repeats the derivative only if it is one.

        References:
            [EQ-OPT-FD-006].

        """
        limit = AGREEMENT[self.order]
        ready = [i for i, pair in level.items() if pair.error(self.order) <= limit]
        check = self._level(_SHORTER * level[ready[0]].steps[0]) if ready else None
        if check is None:
            return level
        return {
            i: pair
            if i not in ready or self._repeated(pair, (check[i],), limit)
            else replace(pair, alone=True)
            for i, pair in level.items()
        }

    @_equation("EQ-OPT-FD-006")
    def _apart(self, one: Pair, two: Pair) -> bool:
        """Return whether two derivatives differ by more than their errors.

        References:
            [EQ-OPT-FD-006].

        """
        a, b = ((v.first if self.order == 1 else v.second)[1] for v in (one, two))
        errors = one.spread(self.order) + two.spread(self.order)
        return abs(a - b) > 4.0 * errors

    @_equation("EQ-OPT-FD-006")
    def _clash(self, one: Pair, two: Pair) -> bool:
        """Return whether the second derivative is settled and contradicts the first.

        References:
            [EQ-OPT-FD-006].

        """
        return two.error(self.order) <= AGREEMENT[self.order] and self._apart(one, two)
