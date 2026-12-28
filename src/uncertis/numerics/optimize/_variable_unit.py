"""The units in which an optimizer measures its unknowns.

A test ``||g|| <= 1e-8`` compares a number of the unit "objective over unknown" with a
fixed one. For a position of ``1e7`` metres it is met while a change of one part in a
thousand still lowers the objective, and for ``1e12`` it is met at the start. The answer
was then reported as converged.

The change of the objective that the gradient predicts for a change of an unknown by its
own size has no unit of the unknown. A run is accepted if this number is small as well
[EQ-OPT-UNIT-002]. If it is not, the run goes on from its last point, with every unknown
divided by a power of two near its size. The same happens when no step lowers the
objective any more and an unknown is far from one: a first step of length one cannot be
seen next to ``1e12``, and steps out of the domain of ``1e-12``.

A run whose unknowns have sizes up to about a thousand is not changed by this.

A start at zero says nothing about a size, one at ``1e-9`` may only have been put next
to zero, and one of one says nothing about an unknown of ``1e9``. The slope of such an
unknown is small from the start and does not fall. At the end of a run the objective is
then evaluated at places far down this slope. A visibly lower value there says that the
unit is larger, and the run goes on from the lowest place.

A size is then measured: it is the length over which the objective changes by as much as
it did in the run ([EQ-OPT-UNIT-004]). So every one of a few unknowns has a unit of its
own, however different they are.

References:
    [EQ-OPT-UNIT-002], [EQ-OPT-UNIT-004],
    [REF-DENNIS-SCHNABEL-1996, Sections 7.1 and 7.2].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Generic, TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import Vector

# Unknowns between 1/1024 and 1024 are left in the unit of the caller.
_ORDINARY: Final = 1024.0
# The relative gradient that Dennis and Schnabel suggest as a stopping test.
_RELATIVE_GRADIENT: Final = (2.0**-52) ** (1.0 / 3.0)
# Relative changes of an objective above this share are no rounding errors.
_VISIBLE: Final = 1e3 * 2.0**-52
# A run is continued in other units at most this often.
_CHANGES: Final = 3
# An unknown has found its minimum if its slope has fallen below this share of its
# value at the start, and if it accounts for at least this share of the whole decrease.
_SETTLED: Final = 1e-3
# Up to so many unknowns can each have a unit of its own. Many of them are the values of
# one field, and share a unit.
FEW: Final = 64

_R = TypeVar("_R")


@_equation("EQ-OPT-UNIT-002")
@_source("REF-DENNIS-SCHNABEL-1996", where="Section 7.2", relation="background")
def relative_gradient(
    g: Sequence[float], x: Sequence[float], value: float, typical: Sequence[float]
) -> float:
    """Return the scale-free relative gradient of Dennis and Schnabel.

    ``max_i |g_i| max(|x_i|, typ_i) / max(|f|, 1)``, with the typical value of ``f``
    taken as one.

    References:
        [EQ-OPT-UNIT-002], [REF-DENNIS-SCHNABEL-1996, Section 7.2].

    """
    unit = max(abs(value), 1.0)
    return max(
        (
            abs(gi) * max(abs(xi), scale) / unit
            for gi, xi, scale in zip(g, x, typical, strict=True)
        ),
        default=0.0,
    )


@_equation("EQ-OPT-UNIT-002")
def usual_sizes(x: Sequence[float]) -> Vector:
    """Return the size of every unknown at the start, one for a zero.

    References:
        [EQ-OPT-UNIT-002].

    """
    return tuple(map(size_of, x))


@_equation("EQ-OPT-UNIT-002")
def size_of(value: float) -> float:
    """Return the size of one unknown at the start, one for a zero.

    References:
        [EQ-OPT-UNIT-002].

    """
    return abs(value) or 1.0


@_equation("EQ-OPT-UNIT-002")
def hides_the_gradient(relative: float, tolerance: float) -> bool:
    """Return whether a relative gradient is too large for a converged run.

    References:
        [EQ-OPT-UNIT-002], [REF-DENNIS-SCHNABEL-1996, Section 7.2].

    """
    return relative > max(_RELATIVE_GRADIENT, _ORDINARY * tolerance)


@dataclass(frozen=True, slots=True)
class VariableUnits:
    """Units ``2^k_i`` of the unknowns, ``x_i = 2^k_i z_i``.

    Args:
        exponents: ``k_i``, all zero for the units of the caller.
        chosen: Whether they are the sizes of the unknowns.

    References:
        [EQ-OPT-UNIT-002].

    """

    exponents: tuple[int, ...]
    chosen: bool = field(default=False, compare=False)

    @classmethod
    @_equation("EQ-OPT-UNIT-002")
    def of(cls, sizes: Sequence[float]) -> VariableUnits:
        """Return the units in which all sizes are between one and two.

        References:
            [EQ-OPT-UNIT-002].

        """
        return cls(tuple(math.frexp(v)[1] - 1 for v in sizes), chosen=True)

    @property
    @_equation("EQ-OPT-UNIT-002")
    def plain(self) -> bool:
        """Whether these are the units of the caller.

        References:
            [EQ-OPT-UNIT-002].

        """
        return not any(self.exponents)

    @_equation("EQ-OPT-UNIT-002")
    def typical(self, given: Vector) -> Vector:
        """Return the typical sizes of the unknowns in a run with these units.

        References:
            [EQ-OPT-UNIT-002].

        """
        return self.outer((1.0,) * len(given)) if self.chosen else given

    @_equation("EQ-OPT-UNIT-002")
    def apart(self, other: VariableUnits) -> int:
        """Return the largest difference of two exponents.

        References:
            [EQ-OPT-UNIT-002]. No equation is evaluated.

        """
        pairs = zip(self.exponents, other.exponents, strict=True)
        return max((abs(a - b) for a, b in pairs), default=0)

    @_equation("EQ-OPT-UNIT-002")
    def below(self, other: VariableUnits) -> bool:
        """Return whether one of the units is smaller than in other units.

        References:
            [EQ-OPT-UNIT-002]. No equation is evaluated.

        """
        pairs = zip(self.exponents, other.exponents, strict=True)
        return any(a < b for a, b in pairs)

    @_equation("EQ-OPT-UNIT-002")
    def outer(self, z: Vector) -> Vector:
        """Return ``x``; a gradient by ``x`` becomes one by ``z`` in the same way.

        References:
            [EQ-OPT-UNIT-002].

        """
        if self.plain:
            return z
        return tuple(_power(v, k) for v, k in zip(z, self.exponents, strict=True))

    @_equation("EQ-OPT-UNIT-002")
    def inner(self, x: Vector) -> Vector:
        """Return ``z``; a gradient by ``z`` becomes one by ``x`` in the same way.

        References:
            [EQ-OPT-UNIT-002].

        """
        if self.plain:
            return x
        return tuple(_power(v, -k) for v, k in zip(x, self.exponents, strict=True))

    @_equation("EQ-OPT-UNIT-002")
    def note(self, message: str) -> str:
        """Return a message that says in which units its numbers are given.

        References:
            [EQ-OPT-UNIT-002].

        """
        return message if self.plain else f"{message} [unknowns in units of their size]"


@_equation("EQ-OPT-UNIT-002")
def _power(value: float, exponent: int) -> float:
    """Return ``2^k value``, ``+-inf`` when it exceeds the double range.

    References:
        [EQ-OPT-UNIT-002].

    """
    try:
        return math.ldexp(value, exponent)
    except OverflowError:
        return math.copysign(math.inf, value)


HIDDEN_NOTE: Final = (
    "the gradient meets the tolerance only because of the size of the unknowns; divide "
    "them by about their size"
)


@_equation("EQ-OPT-UNIT-002")
def usual_length(x: Sequence[float]) -> float:
    """Return one, or the size of the largest unknown if it is above 1024.

    References:
        [EQ-OPT-UNIT-002].

    """
    top = max(map(abs, x), default=0.0)
    return 1.0 if top <= _ORDINARY else math.ldexp(1.0, math.frexp(top)[1] - 1)


class CountedValue:
    """An objective that is infinite where it has no value, and counts its calls.

    A place that was looked at before is not evaluated again.

    Args:
        function: The objective.
        limit: Returns how many calls are allowed; above it the value is infinite.

    References:
        [EQ-OPT-UNIT-002].

    """

    @_equation("EQ-OPT-UNIT-002")
    def __init__(
        self,
        function: Callable[[Vector], float],
        limit: Callable[[], float] | None = None,
    ) -> None:
        """Store the function and its limit.

        References:
            [EQ-OPT-UNIT-002]. No equation is evaluated.

        """
        self.function = function
        self.limit = limit
        self.calls = 0
        self._known: dict[Vector, float] = {}

    @_equation("EQ-OPT-UNIT-002")
    def __call__(self, x: Vector) -> float:
        """Return the value at a point.

        References:
            [EQ-OPT-UNIT-002]. No equation is evaluated.

        """
        if x in self._known:
            return self._known[x]
        if self.limit is not None and self.calls >= self.limit():
            return math.inf
        self.calls += 1
        try:
            found = float(self.function(x))
        except (ValueError, ArithmeticError):
            found = math.inf
        self._known[x] = found if math.isfinite(found) else math.inf
        return self._known[x]


@dataclass(frozen=True, slots=True)
class RunSlopes:
    """The start of a run, which says if the slopes at its end are small for a reason.

    The slope of an unknown that is far larger than its unit is small from the start and
    does not fall, while that of an unknown that has found its minimum falls by many
    digits. It can also fall because other unknowns have moved. The unknown itself then
    has no share in the change of the objective. A slope of zero at the start can come
    from steps that are too short to change anything.

    Attributes:
        point: The start.
        value: The objective there.
        gradient: Its gradient there.

    References:
        [EQ-OPT-UNIT-002].

    """

    point: Vector
    value: float
    gradient: Vector

    @_equation("EQ-OPT-UNIT-002")
    def unsettled(
        self, x: Vector, value: float, slopes: Sequence[Sequence[float]]
    ) -> set[int]:
        """Return the unknowns whose slopes can be small only because of their unit.

        Args:
            x: The last point.
            value: The objective there.
            slopes: The terms of every slope there. A slope whose terms cancel has
                settled.

        References:
            [EQ-OPT-UNIT-002].

        """
        change = abs(self.value - value)
        found = set()
        for i, (terms, begun) in enumerate(zip(slopes, self.gradient, strict=True)):
            now, largest = abs(math.fsum(terms)), max(map(abs, terms))
            if largest > 0.0 and now <= _SETTLED * largest:
                continue
            share = abs(begun * (x[i] - self.point[i]))
            fell = begun != 0.0 and now <= _SETTLED * abs(begun)
            if not fell or share < _SETTLED * change:
                found.add(i)
        return found


@dataclass(frozen=True, slots=True)
class Attempt(Generic[_R]):
    """The end of one run.

    Args:
        result: The result in the units of the caller.
        x: Its point.
        relative: Its relative gradient, with the objective in the unit of the run.
        converged: Whether the run met its own test.
        stalled: Whether the run ended because no step lowered the objective, or where
            its differences can be too coarse.
        gradient: The gradient in the units of the caller, if the unknowns shall be
            looked at one by one.
        sizes: Typical sizes of the unknowns that the solver measured at the end; those
            of the start if missing.
        first: The start of the run and the slopes there, in the units of the caller.
        value: The objective at its end.
        differences: Whether the gradient comes from differences. Their steps can be too
            short to see a slope.

    References:
        [EQ-OPT-UNIT-002].

    """

    result: _R
    x: Vector
    relative: float
    converged: bool
    stalled: bool
    gradient: Vector = ()
    sizes: Vector = ()
    first: RunSlopes | None = None
    value: float = math.nan
    differences: bool = False


@_equation("EQ-OPT-UNIT-002")
def lower_place(
    value: Callable[[Vector], float],
    g: Vector,
    x: Vector,
    units: VariableUnits,
    watched: Sequence[int],
    *,
    start: Vector,
    differences: bool = False,
    tolerance: float = 0.0,
) -> Vector | None:
    """Return a lower place far away for some unknowns, or none.

    Every unknown is moved down its slope by 10 units, 1000, and so on, until the
    objective rises visibly. If it stays flat and the unit is below that of the caller,
    distances in the caller's unit follow. An unknown without a slope is moved to both
    sides: differences do not see a slope of ``1e-12``. The first move must change the
    objective by no more than the slope says. Otherwise the function has a shape at this
    distance, the unit is right, and a lower place would only be another minimum.

    A change is visible if it is above ``eps^(1/3)`` of the value there, or of the
    change since the start if this is larger, but not of more than one. So a function
    that falls to zero at infinity is not followed for ever. A thousandth of the change
    since the start is visible as well, unless rounding errors are as large: next to a
    constant in the objective it can be small.

    One common move of all unknowns is enough if the objective does not depend on them,
    and it is all that is done for more than a few.

    Args:
        value: The objective, infinite where it has no value.
        g: Gradient in the units of the caller.
        x: The point.
        units: Units of the run that ended at ``x``.
        watched: Indices of the unknowns whose units are in doubt.
        start: The start of the run.
        differences: Whether the slopes come from differences. Where they are zero, a
            difference over 10 units takes their place.
        tolerance: Tolerance on the gradient norm. A decrease before the rise counts if
            it is above what this slope gives over 10 units.

    References:
        [EQ-OPT-UNIT-002].

    """
    if not watched:
        return None
    unit = units.outer((1.0,) * len(x))
    place, now = x, value(x)
    energy = typical_change(now, value(start))
    size = max(abs(now), min(1.0, energy))
    visible = max(_VISIBLE * size, min(_RELATIVE_GRADIENT * size, _SETTLED * energy))
    limits = visible, max(visible, 10.0 * tolerance * min(1.0, size))
    if differences:
        unseen = [i for i in watched if g[i] == 0.0]
        g = _longer_differences(value, g, x, unit, unseen, visible)
    still = [i for i in watched if g[i] == 0.0]
    slopes = {i: g[i] * unit[i] for i in watched if g[i] != 0.0}
    steepest = max(map(abs, slopes.values()), default=0.0) or 1.0
    for way in (
        {i: -v / steepest for i, v in slopes.items()},
        dict.fromkeys(still, 1.0),
        dict.fromkeys(still, -1.0),
    ):
        if not way:
            continue
        felt = True
        if len(way) == 1 or len(way) > FEW or not slopes.keys() & way.keys():
            ladder = _ladder(way, units)
            place, now, felt = _walk_down(value, g, place, now, limits, ladder)
        if felt and 1 < len(way) <= FEW:
            for i, move in way.items():
                ladder = _ladder({i: math.copysign(1.0, move)}, units)
                place, now, _ = _walk_down(value, g, place, now, limits, ladder)
    return None if place is x else place


@_equation("EQ-OPT-UNIT-002")
def _longer_differences(
    value: Callable[[Vector], float],
    g: Vector,
    x: Vector,
    unit: Vector,
    unseen: Sequence[int],
    visible: float,
) -> Vector:
    """Return slopes, a few of them from differences over ten units or less.

    A difference is used if the objective rises on one side and falls on the other, and
    if it has fallen by a smaller part after a tenth of the way. Otherwise the function
    has a shape at this distance, for example its minimum. A shorter distance follows
    then, until no change is visible.

    References:
        [EQ-OPT-UNIT-002].

    """
    slopes, here = list(g), value(x)
    for i in unseen:
        for power in range(1, -15, -1):
            length = 10.0**power * unit[i]
            up, down = (value(_moved(x, {i: v}, length)) for v in (1.0, -1.0))
            if max(abs(up - here), abs(down - here)) <= visible:
                break
            if not min(up, down) < here < max(up, down) < math.inf:
                continue
            side = math.copysign(0.1, down - up)
            near = here - value(_moved(x, {i: side}, length))
            if 0.0 <= near <= 0.5 * (here - min(up, down)):
                slopes[i] = (up - down) / (2.0 * length)
                break
    return tuple(slopes)


@_equation("EQ-OPT-UNIT-002")
def _ladder(
    way: Mapping[int, float], units: VariableUnits
) -> list[tuple[dict[int, float], float]]:
    """Return moves by 10 units to ``1e15`` units, then those in the caller's unit.

    References:
        [EQ-OPT-UNIT-002].

    """
    step = {i: _power(move, units.exponents[i]) for i, move in way.items()}
    ladder = [(step, 10.0**k) for k in range(1, 16, 2)]
    if any(units.exponents[i] < 0 for i in way):
        ladder += [(dict(way), 10.0**k) for k in range(-9, 4, 2)]
    return ladder


@_equation("EQ-OPT-UNIT-002")
def _walk_down(
    value: Callable[[Vector], float],
    g: Vector,
    x: Vector,
    first: float,
    limits: tuple[float, float],
    ladder: Sequence[tuple[Mapping[int, float], float]],
) -> tuple[Vector, float, bool]:
    """Return the lowest place on a ladder of moves, its value, and if the value moved.

    This is the point itself if no place is visibly lower. Before the first place at
    which the objective rises a lower one is looked for as well, see
    :func:`_before_the_rise`.

    Args:
        value: The objective.
        g: Gradient in the units of the caller.
        x: The point.
        first: The objective there.
        limits: The change of the objective that is visible, and the decrease that
            counts before a rise.
        ladder: The moves with their lengths.

    References:
        [EQ-OPT-UNIT-002].

    """
    visible, near = limits
    best, place, felt = first, x, False
    for rung, (step, length) in enumerate(ladder):
        trial = _moved(x, step, length)
        found = value(trial)
        felt = felt or found != first
        rate = -sum(g[i] * move for i, move in step.items())
        shaped = rung == 0 and first - found > 10.0 * rate * length + visible
        if shaped:
            break
        if found <= first + visible:
            if found < best:
                best, place = found, trial
            continue

        def along(t: float, step: Mapping[int, float] = step) -> float:
            """Return the objective after a part of this move.

            References:
                [EQ-OPT-UNIT-002].

            """
            return value(_moved(x, step, t))

        nearer = _before_the_rise(along, first, rate, (length, found), near)
        if along(nearer) < best:
            best, place = along(nearer), _moved(x, step, nearer)
        break
    return (place, best, felt) if first - best > visible else (x, first, felt)


@_equation("EQ-OPT-UNIT-002")
def _before_the_rise(
    along: Callable[[float], float],
    first: float,
    rate: float,
    rise: tuple[float, float],
    visible: float,
) -> float:
    """Return a distance at which the objective is visibly lower, or zero.

    The objective is higher at a known distance. A convex function falls by at most the
    slope times this distance before it, so that nothing is evaluated if this is not
    visible. Otherwise the parabola through the slope and the rise gives a distance.
    Where it is not lower there, the known interval gets smaller.

    Args:
        along: The objective after a distance.
        first: The objective at zero.
        rate: Its slope there, positive for a decrease.
        rise: Distance of the rise, and the objective there.
        visible: The least decrease that counts.

    References:
        [EQ-OPT-UNIT-002].

    """
    short, (long, high) = 0.0, rise
    for _ in range(8):
        drop = rate * long
        if not drop > visible or long < 2.0 * short:
            break
        t = long * (drop / (2.0 * (high - first + drop)))
        if not short < t < long:
            t = math.sqrt(short) * math.sqrt(long) if short > 0.0 else 0.01 * long
        found = along(t)
        if first - found > 10.0 * rate * t + visible:
            break
        if first - found > visible:
            return t
        if found <= first:
            short = t
        else:
            long, high = t, found
    return 0.0


@_equation("EQ-OPT-UNIT-002")
def _moved(x: Vector, step: Mapping[int, float], length: float) -> Vector:
    """Return a point after a move of a few unknowns.

    References:
        [EQ-OPT-UNIT-002]. No equation is evaluated.

    """
    moved = list(x)
    for i, move in step.items():
        moved[i] += length * move
    return tuple(moved)


@_equation("EQ-OPT-UNIT-002")
@_source("REF-DENNIS-SCHNABEL-1996", where="Section 7.1", relation="background")
def solve_in_fitting_units(
    solve: Callable[[VariableUnits, Vector], Attempt[_R] | None],
    start: Vector,
    typical: Vector,
    tolerance: float,
    merge: Callable[[_R, _R | None], _R],
    *,
    common: bool = False,
    separable: bool = False,
    first: VariableUnits | None = None,
    value: Callable[[Vector], float] | None = None,
) -> _R:
    """Run a solver, and again in the units of the unknowns where they matter.

    Args:
        solve: Runs the solver from a point in the caller's units with given units;
            returns nothing if its budget is spent.
        start: Starting point.
        typical: Typical sizes of the unknowns.
        tolerance: Tolerance on the gradient norm.
        merge: Adds the counts of an earlier run to a later one; with no later one it
            says that the budget ended before the answer could be confirmed.
        common: Use one unit for all unknowns, that of the largest one.
        separable: Give each of a few unknowns its own unit where a common one is not
            enough.
        first: Units of the first run, those of the caller if missing.
        value: The objective in the caller's units, infinite where it has no value.

    Returns:
        The last result, with the counts of all runs.

    References:
        [EQ-OPT-UNIT-002], [REF-DENNIS-SCHNABEL-1996, Section 7.1].

    """
    units = VariableUnits((0,) * len(start)) if first is None else first
    attempt = solve(units, start)
    assert attempt is not None
    result = attempt.result
    begin = attempt.first
    for change in range(_CHANGES + 1):
        point, typical = attempt.x, attempt.sizes or typical
        hidden = attempt.converged and hides_the_gradient(attempt.relative, tolerance)
        checked = value is not None and len(attempt.gradient) == len(point)
        looked = checked and attempt.converged and not hidden
        if looked and value is not None and begin is not None:
            slopes = [(v,) for v in attempt.gradient]
            place = lower_place(
                value,
                attempt.gradient,
                point,
                units,
                sorted(begin.unsettled(point, attempt.value, slopes)),
                start=start,
                differences=attempt.differences,
                tolerance=tolerance,
            )
            if place is not None:
                hidden = True
                typical = tuple(map(max, typical, map(abs, place)))
                point = place
        if change == _CHANGES:
            break
        felt: Vector = ()
        if (hidden or attempt.stalled) and value is not None and checked:
            felt = felt_sizes(value, start, point, attempt.gradient)
        sizes = felt or tuple(
            max(abs(v), scale) for v, scale in zip(point, typical, strict=True)
        )
        if not all(0.0 < v < math.inf for v in sizes):
            return result
        better = own = VariableUnits.of(sizes)
        if common and not (separable and felt):
            better = VariableUnits.of((max(sizes),) * len(sizes))
            if separable and better == units and len(sizes) <= FEW:
                better = own if own.apart(units) >= 10 else units
        # A gradient that is small only next to that of the start is hidden as well. The
        # run then goes on in the same units, with its last point as the start.
        used = units if units.chosen else VariableUnits.of(typical)
        apart = max(better.apart(units), better.apart(used) if felt else 0)
        if not (hidden or (attempt.stalled and apart >= 10)):
            return result
        # Smaller units make every gradient small, so that the end has to be checked.
        if better.below(units) and not (hidden or checked or attempt.sizes):
            return result
        units = better
        following = solve(units, point)
        if following is None:
            return merge(result, None) if hidden else result
        attempt, result = following, merge(result, following.result)
    return merge(result, None) if hidden else result


@_equation("EQ-OPT-UNIT-004")
def felt_sizes(
    value: Callable[[Vector], float], start: Vector, x: Vector, g: Vector
) -> Vector:
    """Return the lengths over which an objective changes by its own size.

    This size is the change from the start to the point, or the value itself if the
    objective has not changed visibly.

    Args:
        value: The objective, infinite where it has no value.
        start: The starting point, which says how large the objective is.
        x: The point.
        g: Gradient there. Every unknown is first moved up its slope.

    Returns:
        One length per unknown, or nothing for many unknowns.

    References:
        [EQ-OPT-UNIT-004].

    """
    if len(x) > FEW:
        return ()
    now = value(x)
    energy = local_change(now, now if start == x else value(start))
    return tuple(
        felt_size(lambda point: abs(value(point) - now) / energy, x, i, g[i], start[i])
        for i in range(len(x))
    )


@_equation("EQ-OPT-UNIT-004")
def typical_change(now: float, before: float) -> float:
    """Return the size of a function from its values at the end and at the start.

    A constant in the function says nothing about its changes.

    References:
        [EQ-OPT-UNIT-004].

    """
    size = max((abs(v) for v in (now, before) if math.isfinite(v)), default=0.0)
    change = abs(before - now)
    return change if _VISIBLE * size < change < math.inf else size or 1.0


@_equation("EQ-OPT-UNIT-004")
def local_change(now: float, before: float) -> float:
    """Return the size of a function near the end of a run.

    From a start far away it has fallen by many orders. This change belongs to lengths
    as large as the way, and not to the unknowns.

    References:
        [EQ-OPT-UNIT-004].

    """
    return min(typical_change(now, before), max(abs(now), 1.0))


@_equation("EQ-OPT-UNIT-004")
def felt_size(
    change: Callable[[Vector], float],
    x: Vector,
    index: int,
    slope: float,
    start: float,
) -> float:
    """Return the length over which one unknown changes a function by its size.

    The unknown is moved by its size at first, and then by a length that a parabola
    suggests, until the relative change lies between ``0.01`` and ``100``. An unknown
    that changes nothing keeps its size. One that has moved by ``1e-37`` from zero has
    no size yet, and is moved by one at first.

    Args:
        change: The change of the function from its value at ``x``, over its size.
        x: The point.
        index: Index of the unknown.
        slope: Its slope, for the side that is looked at first.
        start: The unknown at the start of the run.

    References:
        [EQ-OPT-UNIT-004].

    """
    side, usual = math.copysign(1.0, slope), max(abs(x[index]), size_of(start))
    return (
        _length(change, x, index, side * usual)
        or _length(change, x, index, -side * usual)
        or usual
    )


@_equation("EQ-OPT-UNIT-004")
def _length(
    change: Callable[[Vector], float], x: Vector, index: int, first: float
) -> float:
    """Return the length for a relative change of one on one side, zero for none.

    The sign of the first move says which side this is.

    References:
        [EQ-OPT-UNIT-004].

    """
    length, short, long = abs(first), 0.0, math.inf
    side = math.copysign(1.0, first)
    for _ in range(12):
        found = change(
            tuple(v + side * length if i == index else v for i, v in enumerate(x))
        )
        if 0.01 <= found <= 100.0:
            return length / math.sqrt(found)
        if found > 100.0:
            long = length
            wanted = length * max(1.0 / math.sqrt(found), 1e-4)
        else:
            short = length
            seen = found > _VISIBLE
            wanted = length * (1.0 / math.sqrt(found) if seen else 1e3)
        if not short < wanted < long:
            wanted = math.sqrt(short) * math.sqrt(long)
        if not 0.0 < wanted < math.inf or wanted == length:
            return 0.0
        length = wanted
    return 0.0
