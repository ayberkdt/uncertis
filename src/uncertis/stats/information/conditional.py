"""What two measured quantities know about each other when others are known.

Two temperatures rise together because both follow the sun. The interesting question is
whether one still says something about the other when the sun is taken into account. The
conditional information answers it without a model of the relation: it is zero only if
nothing is left ([EQ-INFO-SAMPLE-001]). With the past of a series as the condition it
tells how much the past of another series adds to the prediction, which is called
transfer entropy ([EQ-INFO-SAMPLE-002]).

The estimate counts neighbours of every point in the space of all quantities and in its
parts. Whether a value differs from zero is decided by exchanging values between points
with nearly the same condition ([EQ-INFO-SAMPLE-003]). For counted categories there are
an estimate without the large negative error of the simple formula, and limits that hold
for every sample size ([EQ-INFO-SAMPLE-004]).

Main entry points:
    ``conditional_information``: the estimate from samples.
    ``conditional_independence_test``: is the information more than chance?
    ``transfer_entropy``: what one series adds to the prediction of another.
    ``count_entropy``: entropy from counts, with limits.

Assumptions:
    The points are independent and come from a continuous law. For series the estimate
    is still useful, but the test is only approximate.

Common pitfalls:
    - With many conditions the points are far apart and the estimate falls towards
      zero. A small value is then no proof of independence.
    - The estimate does not know causes. A hidden quantity that drives both leaves
      information behind.

Guide: docs/foundations/shared-information.md

References:
    [EQ-INFO-SAMPLE-001], [EQ-INFO-SAMPLE-002], [EQ-INFO-SAMPLE-003],
    [EQ-INFO-SAMPLE-004], [REF-FRENZEL-POMPE-2007], [REF-SCHREIBER-2000],
    [REF-RUNGE-2017], [REF-PANINSKI-2003], [REF-ZHANG-2012], [REF-SCHURMANN-2015],
    [REF-KRASKOV-STOGBAUER-GRASSBERGER-2004].

"""

from __future__ import annotations

import math
from array import array
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from operator import itemgetter

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, resolve_stream
from uncertis.core._checks import (
    confidence_probability,
    finite_entries,
    integer_at_least,
)
from uncertis.numerics import digamma
from uncertis.stats.information._units import InformationUnit, unit_factor
from uncertis.stats.information.estimators import _neighbour_count, _points

__all__ = [
    "CountEntropy",
    "IndependenceTest",
    "conditional_independence_test",
    "conditional_information",
    "count_entropy",
    "transfer_entropy",
]

Rows = list["array[float]"]


@_equation("EQ-INFO-SAMPLE-001")
def _distances(samples: Iterable[object], name: str) -> Rows:
    """Return all distances of points, every coordinate in units of its spread.

    References:
        [EQ-INFO-SAMPLE-001].

    """
    points = _points(samples, name=name)
    size = len(points)
    rows = [array("d", bytes(8 * size)) for _ in range(size)]
    for column in zip(*points, strict=True):
        center = math.fsum(column) / size
        spread = math.sqrt(math.fsum((v - center) ** 2 for v in column) / size)
        if spread == 0.0:
            continue
        scaled = [v / spread for v in column]
        for i, value in enumerate(scaled):
            rows[i] = array(
                "d", map(max, rows[i], [abs(value - other) for other in scaled])
            )
    return rows


class _Neighbours:
    """Counts of neighbours for one pair of quantities and one condition.

    The order of the first quantity can be changed without computing anything twice.

    References:
        [EQ-INFO-SAMPLE-001], [EQ-INFO-SAMPLE-003].

    """

    @_equation("EQ-INFO-SAMPLE-001")
    def __init__(self, x: Rows, y: Rows, z: Rows | None, k: int) -> None:
        """Store the distances and sort those that never change.

        References:
            [EQ-INFO-SAMPLE-001].

        """
        self.size, self.k = len(x), k
        if len(y) != self.size or (z is not None and len(z) != self.size):
            raise ValueError("all quantities need the same number of points")
        self.x, self.z = x, z
        self.rest = (
            y
            if z is None
            else [array("d", map(max, a, b)) for a, b in zip(y, z, strict=True)]
        )
        self.sorted_rest = [array("d", sorted(row)) for row in self.rest]
        self.sorted_z = None if z is None else [array("d", sorted(row)) for row in z]
        self.table = [0.0, *(digamma(m) for m in range(1, self.size + 1))]

    @_equation("EQ-INFO-SAMPLE-001")
    @_source("REF-FRENZEL-POMPE-2007", where=None, relation="background")
    def information(self, order: Sequence[int] | None = None) -> float:
        """Return the estimate, with the first quantity in another order if wanted.

        Raises:
            ValueError: If several points coincide.

        References:
            [EQ-INFO-SAMPLE-001], [REF-FRENZEL-POMPE-2007].

        """
        psi, total = self.table, []
        pick = None if order is None else itemgetter(*order)
        for i in range(self.size):
            if pick is None or order is None:
                x: Sequence[float] = self.x[i]
            else:
                x = pick(self.x[order[i]])
            # The point itself has the distance zero and stands first.
            radius = sorted(map(max, x, self.rest[i]))[self.k]
            if radius <= 0.0:
                raise ValueError("points that coincide have no distance to neighbours")
            within = radius.__gt__
            with_y = bisect_left(self.sorted_rest[i], radius)
            if self.z is None or self.sorted_z is None:
                with_x, alone = sum(map(within, x)), self.size
            else:
                with_x = sum(map(within, map(max, x, self.z[i])))
                alone = bisect_left(self.sorted_z[i], radius)
            # Every count contains the point itself: psi(n + 1) of the others.
            total.append(psi[alone] - psi[with_x] - psi[with_y])
        return psi[self.k] + math.fsum(total) / self.size


@_equation("EQ-INFO-SAMPLE-001")
@_source("REF-FRENZEL-POMPE-2007", where=None, relation="background")
@_source("REF-KRASKOV-STOGBAUER-GRASSBERGER-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.conditional_information",
    operation="stats.information.conditional_information",
)
def conditional_information(
    x: Iterable[object],
    y: Iterable[object],
    given: Iterable[object] | None = None,
    *,
    k: int = 5,
    unit: InformationUnit = "nats",
) -> float:
    """Estimate what two quantities know about each other when a third is known.

    Args:
        x: Numbers or vectors of equal length, one for every point.
        y: The same for the second quantity.
        given: The same for the condition; without it the plain information.
        k: Number of neighbours. A small one has little bias and much noise.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the numbers of points differ, ``k`` is too large or points
            coincide.

    Equation:
        [EQ-INFO-SAMPLE-001].

    References:
        [EQ-INFO-SAMPLE-001], [REF-FRENZEL-POMPE-2007],
        [REF-KRASKOV-STOGBAUER-GRASSBERGER-2004].

    """
    first, second = _distances(x, "x"), _distances(y, "y")
    third = None if given is None else _distances(given, "given")
    order = _neighbour_count(k, len(first))
    return _Neighbours(first, second, third, order).information() * unit_factor(unit)


@dataclass(frozen=True, slots=True)
class IndependenceTest:
    """Result of a test for independence under a condition.

    Attributes:
        information: The estimate from the data.
        p_value: Share of the exchanged samples with at least this estimate.
        level: Mean estimate of the exchanged samples: what chance alone gives.
        permutations: Number of exchanged samples.
        unit: Unit of the estimates.

    References:
        [EQ-INFO-SAMPLE-003].

    """

    information: float
    p_value: float
    level: float
    permutations: int
    unit: InformationUnit


@_equation("EQ-INFO-SAMPLE-003")
@_source("REF-RUNGE-2017", where=None, relation="background")
@_scientific_method(
    "uncertis.conditional_independence_test",
    operation="stats.information.independence_test",
)
def conditional_independence_test(
    x: Iterable[object],
    y: Iterable[object],
    given: Iterable[object] | None = None,
    *,
    k: int = 5,
    neighbours: int = 5,
    permutations: int = 199,
    seed: int | RandomStream,
    unit: InformationUnit = "nats",
) -> IndependenceTest:
    """Test whether two quantities are independent when a third one is known.

    The values of ``x`` are exchanged between points whose condition is nearly the
    same, so that only the relation to ``y`` is lost. Without a condition the test is
    exact. With one it is approximate, because "nearly the same" is not "the same".

    Args:
        x: Numbers or vectors of equal length, one for every point.
        y: The same for the second quantity.
        given: The same for the condition.
        k: Number of neighbours of the estimate.
        neighbours: Number of points among which values are exchanged.
        permutations: Number of exchanged samples.
        seed: Seed or stream of random numbers.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the numbers of points differ or a number is too large.

    Equation:
        [EQ-INFO-SAMPLE-003].

    References:
        [EQ-INFO-SAMPLE-003], [REF-RUNGE-2017].

    """
    integer_at_least(permutations, "permutations", 1)
    first, second = _distances(x, "x"), _distances(y, "y")
    third = None if given is None else _distances(given, "given")
    size = len(first)
    counts = _Neighbours(first, second, third, _neighbour_count(k, size))
    close = _neighbour_count(neighbours, size)
    value = counts.information()
    generator = resolve_stream(seed).generator()
    near = (
        None
        if third is None
        else [sorted(range(size), key=row.__getitem__)[: close + 1] for row in third]
    )
    found = []
    for _ in range(permutations):
        order = list(range(size))
        generator.shuffle(order)
        if near is not None:
            order = _exchanged(near, order, generator.shuffle)
        found.append(counts.information(order))
    # A tie counts against the hypothesis of dependence.
    above = sum(v >= value - 1e-12 for v in found)
    factor = unit_factor(unit)
    return IndependenceTest(
        value * factor,
        (1 + above) / (1 + permutations),
        math.fsum(found) / permutations * factor,
        permutations,
        unit,
    )


@_equation("EQ-INFO-SAMPLE-003")
@_source("REF-RUNGE-2017", where=None, relation="background")
def _exchanged(
    near: Sequence[Sequence[int]], order: Sequence[int], shuffle: object
) -> list[int]:
    """Return a point with a similar condition for every point.

    The points choose one after the other in random order. A point that nobody took yet
    is preferred, so that few values appear twice.

    References:
        [EQ-INFO-SAMPLE-003], [REF-RUNGE-2017].

    """
    used: set[int] = set()
    result = [0] * len(near)
    for i in order:
        options = list(near[i])
        shuffle(options)  # type: ignore[operator]
        chosen = next((j for j in options if j not in used), options[-1])
        used.add(chosen)
        result[i] = chosen
    return result


@_equation("EQ-INFO-SAMPLE-002")
@_source("REF-SCHREIBER-2000", where=None, relation="background")
def _past(
    source: Sequence[float],
    target: Sequence[float],
    history: int,
    source_history: int,
    lag: int,
) -> tuple[list[float], list[tuple[float, ...]], list[tuple[float, ...]]]:
    """Return the present of the target and the past of both series.

    References:
        [EQ-INFO-SAMPLE-002], [REF-SCHREIBER-2000].

    """
    a, b = list(map(float, source)), list(map(float, target))
    finite_entries(a, "source")
    finite_entries(b, "target")
    if len(a) != len(b):
        raise ValueError("both series need the same length")
    for name, value in (
        ("history", history),
        ("source_history", source_history),
        ("lag", lag),
    ):
        integer_at_least(value, name, 1)
    first = max(history, lag + source_history - 1)
    times = range(first, len(b))
    return (
        [b[t] for t in times],
        [tuple(a[t - lag - i] for i in range(source_history)) for t in times],
        [tuple(b[t - 1 - i] for i in range(history)) for t in times],
    )


@_equation("EQ-INFO-SAMPLE-002")
@_source("REF-SCHREIBER-2000", where=None, relation="background")
@_scientific_method(
    "uncertis.transfer_entropy", operation="stats.information.transfer_entropy"
)
def transfer_entropy(
    source: Sequence[float],
    target: Sequence[float],
    *,
    history: int = 1,
    source_history: int = 1,
    lag: int = 1,
    k: int = 5,
    permutations: int = 0,
    seed: int | RandomStream | None = None,
    unit: InformationUnit = "nats",
) -> IndependenceTest:
    """Estimate what the past of one series adds to the prediction of another.

    Args:
        source: The series that may help.
        target: The series to predict.
        history: Number of past values of the target that are known.
        source_history: Number of past values of the source.
        lag: Distance of the newest used value of the source from the present.
        k: Number of neighbours of the estimate.
        permutations: Number of exchanged samples for the test; none by default, and
            the share is then not a number.
        seed: Seed or stream of random numbers for the test.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the series differ in length or are too short.

    Equation:
        [EQ-INFO-SAMPLE-002].

    References:
        [EQ-INFO-SAMPLE-002], [REF-SCHREIBER-2000].

    """
    now, other, own = _past(source, target, history, source_history, lag)
    if permutations == 0:
        resolve_stream(seed)  # a wrong seed is an error, also where it is not used
        value = conditional_information(other, now, own, k=k, unit=unit)
        return IndependenceTest(value, math.nan, math.nan, 0, unit)
    if seed is None:
        raise ValueError("the test needs a seed")
    return conditional_independence_test(
        other, now, own, k=k, permutations=permutations, seed=seed, unit=unit
    )


@dataclass(frozen=True, slots=True)
class CountEntropy:
    """Entropy of categories from counts.

    Attributes:
        value: The estimate.
        standard_error: Its estimated standard error.
        lower: Lower limit that holds with the wanted confidence for every law.
        upper: Upper limit of the same kind.
        plug_in: Entropy of the observed shares, on average too small.
        unseen: Estimated probability that the next observation is of a new category.
        unit: Unit of the entropies.

    References:
        [EQ-INFO-SAMPLE-004].

    """

    value: float
    standard_error: float
    lower: float
    upper: float
    plug_in: float
    unseen: float
    unit: InformationUnit


@_equation("EQ-INFO-SAMPLE-004")
@_source("REF-PANINSKI-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.count_entropy", operation="stats.information.entropy_from_counts"
)
def count_entropy(
    counts: Sequence[int],
    *,
    classes: int | None = None,
    confidence: float = 0.95,
    unit: InformationUnit = "nats",
) -> CountEntropy:
    """Estimate the entropy of categories from counts.

    Args:
        counts: How often every category was seen.
        classes: Number of possible categories; by default those listed.
        confidence: Probability with which the limits hold.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If nothing was counted, or more categories were seen than there
            can be.

    Equation:
        [EQ-INFO-SAMPLE-004].

    References:
        [EQ-INFO-SAMPLE-004], [REF-PANINSKI-2003].

    """
    numbers = [integer_at_least(c, "a count", 0) for c in counts]
    size = sum(numbers)
    if size < 1:
        raise ValueError("at least one observation is needed")
    possible = len(numbers) if classes is None else integer_at_least(classes, "classes")
    seen = [c for c in numbers if c]
    if len(seen) > possible:
        raise ValueError("more categories were seen than there can be")
    level = confidence_probability(confidence)
    simple = -math.fsum(c / size * math.log(c / size) for c in seen)
    value = math.fsum(c / size * (digamma(size) - digamma(c)) for c in seen)
    second = math.fsum(c / size * math.log(c / size) ** 2 for c in seen)
    step = math.log(size) + (size - 1) * math.log(size / max(size - 1, 1))
    swing = step / size * math.sqrt(0.5 * size * math.log(2.0 / (1.0 - level)))
    top = math.log(possible)
    factor = unit_factor(unit)
    return CountEntropy(
        min(value, top) * factor,
        math.sqrt(max(second - simple**2, 0.0) / size) * factor,
        max(simple - swing, 0.0) * factor,
        min(simple + swing + math.log1p((possible - 1) / size), top) * factor,
        simple * factor,
        sum(c == 1 for c in seen) / size,
        unit,
    )
