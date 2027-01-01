"""Several goals at once: the front of all sensible compromises.

Light and stiff, fast and safe: no design is the best in everything. An answer is
sensible if no other one is at least as good in all goals and better in one. The set of
the sensible answers is the front ([EQ-OPT-GOALS-001]). Its quality is one number, the
volume of the goals that it dominates ([EQ-OPT-GOALS-002]), and a population of designs
that is selected by this number spreads over the front by itself ([EQ-OPT-GOALS-003]).

Main entry points:
    ``front``: the sensible answers among some points.
    ``dominated_volume``: the volume that they dominate, exact for numbers of any kind.
    ``minimize_goals``: designs along the front of some functions.

Assumptions:
    All goals are to be minimized. Unknowns have bounds.

Common pitfalls:
    - The volume depends on the reference point. Compare fronts with the same one.
    - A population does not prove that it has reached the front. Run it again with
      another seed and compare the volumes.
    - With more than four goals nearly every design is sensible, and the front says
      little.

Guide: docs/foundations/whole-numbers-and-several-goals.md

References:
    [EQ-OPT-GOALS-001], [EQ-OPT-GOALS-002], [EQ-OPT-GOALS-003], [REF-DEB-ETAL-2002],
    [REF-BEUME-NAUJOKS-EMMERICH-2007].

"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right, insort
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from random import Random
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, known_labels
from uncertis.core.random_streams import RandomStream, resolve_stream

__all__ = ["GoalFront", "dominated_volume", "front", "minimize_goals"]

Vector = tuple[float, ...]


@_equation("EQ-OPT-GOALS-001")
def _beats(a: Sequence[Any], b: Sequence[Any]) -> bool:
    """Return whether one point is at least as good in all goals and not the same.

    References:
        [EQ-OPT-GOALS-001].

    """
    return all(x <= y for x, y in zip(a, b, strict=True)) and tuple(a) != tuple(b)


@_equation("EQ-OPT-GOALS-001")
@_source("REF-DEB-ETAL-2002", where=None, relation="background")
@_scientific_method("uncertis.front", operation="numerics.optimize.front")
def front(points: Sequence[Sequence[Any]]) -> tuple[int, ...]:
    """Return the positions of the points that no other point beats.

    Equal points are all returned.

    References:
        [EQ-OPT-GOALS-001], [REF-DEB-ETAL-2002].

    """
    if points and any(len(p) != len(points[0]) for p in points):
        raise ValueError("all points need the same number of goals")
    # Numbers of any kind are allowed, but none that is missing.
    known_labels(map(tuple, points), "points")
    # In the order of the first goals a point can only be beaten by an earlier one.
    order = sorted(range(len(points)), key=lambda i: tuple(points[i]))
    kept: list[int] = []
    if points and len(points[0]) == 2:
        for i in order:
            last = points[kept[-1]] if kept else None
            if (
                last is None
                or points[i][1] < last[1]
                or tuple(points[i]) == tuple(last)
            ):
                kept.append(i)
        return tuple(sorted(kept))
    if points and len(points[0]) == 3:
        # Steps with rising second and falling third goals cover what is beaten so far.
        steps: list[int] = []
        seconds: list[Any] = []
        for i in order:
            _, second, third = points[i]
            end = bisect_right(seconds, second)
            if end and points[steps[end - 1]][2] <= third:
                if tuple(points[steps[end - 1]]) == tuple(points[i]):
                    kept.append(i)
                continue
            kept.append(i)
            begin = bisect_left(seconds, second)
            while end < len(steps) and points[steps[end]][2] >= third:
                end += 1
            steps[begin:end], seconds[begin:end] = [i], [second]
        return tuple(sorted(kept))
    for i in order:
        if not any(_beats(points[k], points[i]) for k in reversed(kept)):
            kept.append(i)
    return tuple(sorted(kept))


@_equation("EQ-OPT-GOALS-002")
@_scientific_method(
    "uncertis.dominated_volume", operation="numerics.optimize.dominated_volume"
)
def dominated_volume(points: Sequence[Sequence[Any]], reference: Sequence[Any]) -> Any:
    """Return the volume between a set of points and a reference point.

    Args:
        points: Goals of some answers. Those beyond the reference do not count.
        reference: A point that is worse than all interesting answers.

    Raises:
        ValueError: If the numbers of goals differ, one is missing, or a point that
            counts is infinite.

    Returns:
        The volume of all points that are beaten by at least one of the set and beat the
        reference. For fractions it is exact.

    Equation:
        [EQ-OPT-GOALS-002].

    References:
        [EQ-OPT-GOALS-002]. The last goal cuts the volume into slices.

    """
    if any(len(p) != len(reference) for p in points):
        raise ValueError("points and reference need the same number of goals")
    known_labels(map(tuple, points), "points")
    finite_entries(reference, "reference")
    inside = [
        tuple(p)
        for p in points
        if all(x < r for x, r in zip(p, reference, strict=True))
    ]
    finite_entries(inside, "points")
    return _volume(inside, tuple(reference))


@_equation("EQ-OPT-GOALS-002")
def _volume(points: list[tuple[Any, ...]], reference: tuple[Any, ...]) -> Any:
    """Return the volume for points that all lie before the reference.

    References:
        [EQ-OPT-GOALS-002].

    """
    if not points:
        return 0
    if len(reference) == 1:
        return reference[0] - min(p[0] for p in points)
    if len(reference) == 2:
        total: Any = 0
        lowest = reference[1]
        for x, y in sorted(points):
            if y < lowest:
                total += (reference[0] - x) * (lowest - y)
                lowest = y
        return total
    total = 0
    order = sorted(points, key=lambda p: p[-1])
    active: list[tuple[Any, ...]] = []
    for k, point in enumerate(order):
        flat = point[:-1]
        if not any(_beats(a, flat) or a == flat for a in active):
            active = [a for a in active if not _beats(flat, a)]
            active.append(flat)
        above = order[k + 1][-1] if k + 1 < len(order) else reference[-1]
        if above > point[-1]:
            total += (above - point[-1]) * _volume(active, reference[:-1])
    return total


@dataclass(frozen=True, slots=True)
class GoalFront:
    """Designs along a front.

    Attributes:
        designs: The designs, in the order of the first goal.
        goals: Their goals.
        evaluations: Number of evaluations of the goals.

    References:
        [EQ-OPT-GOALS-003].

    """

    designs: tuple[Vector, ...]
    goals: tuple[Vector, ...]
    evaluations: int


@_equation("EQ-OPT-GOALS-001")
def _last_layer(goals: Sequence[Vector]) -> list[int]:
    """Return the points that are left when better fronts are taken away.

    References:
        [EQ-OPT-GOALS-001].

    """
    left = list(range(len(goals)))
    while True:
        best = front([goals[i] for i in left])
        if len(best) == len(left):
            return left
        chosen = set(best)
        left = [i for k, i in enumerate(left) if k not in chosen]


@_equation("EQ-OPT-GOALS-002")
def _alone(points: Sequence[Vector], reference: Vector) -> list[float]:
    """Return the volume that every point dominates without any other one.

    References:
        [EQ-OPT-GOALS-002]. In a slice between two values of the last goal the same
        question has one goal less. With two goals left, the part of a strip between
        the lowest and the second lowest point belongs to the lowest one alone.

    """
    shares = [0.0] * len(points)

    @_equation("EQ-OPT-GOALS-002")
    def collect(chosen: Sequence[int], goals: int, factor: float) -> None:
        """Add the shares of some points, in the order of their first goal.

        References:
            [EQ-OPT-GOALS-002].

        """
        if goals == 2:
            lowest = second = reference[1]
            owner, last = chosen[0], 0.0
            for i in chosen:
                x, y = points[i][0], points[i][1]
                if second > lowest:
                    shares[owner] += factor * (x - last) * (second - lowest)
                last = x
                if y < lowest:
                    lowest, second, owner = y, lowest, i
                elif y < second:
                    second = y
            shares[owner] += factor * (reference[0] - last) * (second - lowest)
            return
        rising = sorted(chosen, key=lambda i: points[i][goals - 1])
        ends = [points[i][goals - 1] for i in rising[1:]] + [reference[goals - 1]]
        inside: list[int] = []
        for i, end in zip(rising, ends, strict=True):
            insort(inside, i, key=places.__getitem__)
            height = end - points[i][goals - 1]
            if height > 0.0:
                collect(inside, goals - 1, factor * height)

    order = sorted(range(len(points)), key=points.__getitem__)
    places = {i: place for place, i in enumerate(order)}
    collect(order, len(reference), 1.0)
    return shares


@_equation("EQ-OPT-GOALS-003")
def _least(goals: Sequence[Vector], layer: Sequence[int]) -> int:
    """Return the point of a layer whose loss costs the smallest volume.

    References:
        [EQ-OPT-GOALS-003]. The reference is one unit beyond the worst goals, in units
        of the spread of the layer.

    """
    size = len(goals[0])
    low = [min(goals[i][k] for i in layer) for k in range(size)]
    high = [max(goals[i][k] for i in layer) for k in range(size)]
    widths = [(b - a) or 1.0 for a, b in zip(low, high, strict=True)]
    points = [
        tuple((goals[i][k] - low[k]) / widths[k] for k in range(size)) for i in layer
    ]
    shares = _alone(points, (2.0,) * size)
    return layer[min(range(len(layer)), key=lambda k: (shares[k], points[k]))]


@_equation("EQ-OPT-GOALS-003")
@_source("REF-DEB-ETAL-2002", where=None, relation="background")
def _worst(excess: Sequence[Vector]) -> int | None:
    """Return the member that is farthest beyond the limits, if one is beyond them.

    References:
        [EQ-OPT-GOALS-003], [REF-DEB-ETAL-2002]. Every limit is measured in units of
        its largest violation.

    """
    units = [max(column) for column in zip(*excess, strict=True)]
    if not any(units):
        return None
    sums = [
        math.fsum(v / unit for v, unit in zip(e, units, strict=True) if unit)
        for e in excess
    ]
    return max(range(len(sums)), key=sums.__getitem__)


@_equation("EQ-OPT-GOALS-003")
@_source("REF-DEB-ETAL-2002", where=None, relation="background")
def _descendant(
    rng: Random, one: Vector, two: Vector, bounds: Sequence[tuple[float, float]]
) -> Vector:
    """Return a design between and around two others, with small random changes.

    References:
        [EQ-OPT-GOALS-003], [REF-DEB-ETAL-2002].

    """
    found = []
    crossed = rng.random() < 0.9
    for a, b, (low, high) in zip(one, two, bounds, strict=True):
        x = a
        if crossed and rng.random() < 0.5 and a != b:
            u = rng.random()
            spread = (2.0 * u) ** (1 / 16) if u < 0.5 else (0.5 / (1.0 - u)) ** (1 / 16)
            sign = 1.0 if rng.random() < 0.5 else -1.0
            x = 0.5 * (a + b) + 0.5 * sign * spread * abs(a - b)
        if rng.random() < 1.0 / len(bounds):
            u = rng.random()
            move = (2 * u) ** (1 / 21) - 1 if u < 0.5 else 1 - (2 - 2 * u) ** (1 / 21)
            x += move * (high - low)
        found.append(min(max(x, low), high))
    return tuple(found)


@_equation("EQ-OPT-GOALS-003")
@_source("REF-BEUME-NAUJOKS-EMMERICH-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.minimize_goals", operation="numerics.optimize.several_goals"
)
def minimize_goals(
    goals: Callable[[Vector], Sequence[float]],
    bounds: Sequence[tuple[float, float]],
    *,
    limits: Callable[[Vector], Sequence[float]] | None = None,
    designs: int = 60,
    evaluations: int = 10_000,
    start: Sequence[Sequence[float]] = (),
    seed: int | RandomStream | None = None,
) -> GoalFront:
    """Return designs along the front of several functions.

    A population makes one new design at a time, from two of its members. Then a member
    goes. As long as some violate the limits, it is the one that does so most.
    Otherwise it is the one whose loss costs the least: from the worst front the one
    with the smallest volume of its own.

    Args:
        goals: Function of a design that returns all goals.
        bounds: Lowest and highest value of every unknown.
        limits: Function of a design that returns numbers of which none may be above
            zero. Each of them may have its own unit.
        designs: Size of the population.
        evaluations: Number of evaluations of the goals.
        start: Some known designs for the first population.
        seed: Seed of the random numbers.

    Raises:
        ValueError: If bounds are wrong, a goal or limit is not finite, or no design
            within the limits was found. The last one is no proof that none exists.

    Equation:
        [EQ-OPT-GOALS-003].

    References:
        [EQ-OPT-GOALS-003], [REF-BEUME-NAUJOKS-EMMERICH-2007].

    """
    box = [(float(a), float(b)) for a, b in bounds]
    finite_entries(box, "bounds")
    if not box or any(a >= b for a, b in box):
        raise ValueError("every unknown needs a lower bound below its upper bound")
    size = integer_at_least(designs, "designs", 2)
    total = integer_at_least(evaluations, "evaluations", size)
    rng = resolve_stream(seed).generator()

    @_equation("EQ-OPT-GOALS-003")
    def judged(x: Vector) -> tuple[Vector, Vector]:
        """Return the goals of a design and how far it is beyond every limit.

        Raises:
            ValueError: If a number is not finite.

        References:
            [EQ-OPT-GOALS-003]. No equation is evaluated.

        """
        found = tuple(float(v) for v in goals(x))
        finite_entries(found, "goals")
        beyond = tuple(float(v) for v in limits(x)) if limits else ()
        finite_entries(beyond, "limits")
        return found, tuple(max(v, 0.0) for v in beyond)

    known = [tuple(float(v) for v in x) for x in start]
    finite_entries(known, "start")
    members = [
        tuple(min(max(v, a), b) for v, (a, b) in zip(x, box, strict=True))
        for x in known
    ][:size]
    while len(members) < size:
        members.append(tuple(a + (b - a) * rng.random() for a, b in box))
    first = [judged(x) for x in members]
    values, excess = [f[0] for f in first], [f[1] for f in first]
    if any(len(v) != len(values[0]) for v in values) or len(values[0]) < 2:
        raise ValueError("at least two goals are needed, the same number for all")
    for _ in range(total - size):
        one, two = rng.sample(range(size), 2)
        new = _descendant(rng, members[one], members[two], box)
        value, beyond = judged(new)
        members.append(new)
        values.append(value)
        excess.append(beyond)
        gone = _worst(excess)
        if gone is None:
            gone = _least(values, _last_layer(values))
        del members[gone], values[gone], excess[gone]
    allowed = [i for i, e in enumerate(excess) if not any(e)]
    if not allowed:
        raise ValueError("no design within the limits was found")
    inside = [values[i] for i in allowed]
    kept = [allowed[i] for i in sorted(front(inside), key=lambda i: inside[i])]
    return GoalFront(
        tuple(members[i] for i in kept), tuple(values[i] for i in kept), total
    )
