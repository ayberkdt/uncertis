"""The shortest description of data, and what it says about models.

A model that knows more about the data describes them with fewer digits, but the model
itself has to be described too. The normalized maximum likelihood gives every set of
data the shortest code length that is fair to all of them, and the price of a model
class becomes one number: the logarithm of the sum of the largest likelihoods over all
data that could have been seen ([EQ-INFO-NML-001]). It holds for the actual number of
observations and not only for many of them.

For counts in classes the price is found with a short recursion. With it the histogram
with the shortest description can be found among all histograms of a grid, with bins of
different widths ([EQ-INFO-NML-002]).

Main entry points:
    ``multinomial_regret``: the price of a law of ``k`` classes for ``n`` observations.
    ``description_length``: data length and price together, from counts.
    ``shortest_histogram``: the best histogram, by dynamic programming.
    ``parametric_complexity``: the price of a smooth family, for many observations.

Assumptions:
    Independent observations from one law.

Common pitfalls:
    - Description lengths may be compared for the same data only, given with the same
      number of digits.
    - The price of a smooth family is an approximation for many observations.

Guide: docs/foundations/information-limits.md

References:
    [EQ-INFO-NML-001], [EQ-INFO-NML-002], [EQ-INFO-NML-003], [REF-RISSANEN-1996],
    [REF-KONTKANEN-MYLLYMAKI-2007], [REF-KONTKANEN-MYLLYMAKI-2007B].

"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number, positive_real
from uncertis.stats.information._units import InformationUnit, unit_factor
from uncertis.stats.information.channels import _numbers

__all__ = [
    "ShortestHistogram",
    "description_length",
    "multinomial_regret",
    "parametric_complexity",
    "shortest_histogram",
]


@_equation("EQ-INFO-NML-001")
def _two_classes(observations: int) -> float:
    """Return the sum of the largest likelihoods for two classes.

    References:
        [EQ-INFO-NML-001].

    """
    n = observations
    if n == 0:
        return 1.0
    whole = math.lgamma(n + 1.0)
    terms = [2.0]
    for h in range(1, (n + 1) // 2):
        k = n - h
        value = math.exp(
            whole
            - math.lgamma(h + 1.0)
            - math.lgamma(k + 1.0)
            + h * math.log(h / n)
            + k * math.log(k / n)
        )
        terms.append(2.0 * value)
    if n % 2 == 0:
        h = n // 2
        terms.append(math.exp(whole - 2.0 * math.lgamma(h + 1.0) - n * math.log(2.0)))
    return math.fsum(terms)


@_equation("EQ-INFO-NML-001")
def _regrets(observations: int, classes: int) -> list[float]:
    """Return the logarithms of the sums for one up to ``classes`` classes.

    References:
        [EQ-INFO-NML-001].

    """
    n = observations
    logs = [0.0]
    if classes == 1:
        return logs
    logs.append(math.log(_two_classes(n)))
    for k in range(1, classes - 1):
        ratio = math.exp(logs[-2] - logs[-1]) * n / k
        logs.append(logs[-1] + math.log1p(ratio))
    return logs


@_equation("EQ-INFO-NML-001")
@_source("REF-KONTKANEN-MYLLYMAKI-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.multinomial_regret", operation="stats.information.multinomial_regret"
)
def multinomial_regret(
    observations: int, classes: int, *, unit: InformationUnit = "nats"
) -> float:
    """Return the price of an unknown law of some classes.

    It is the logarithm of the sum of the largest likelihoods of all sequences of this
    length, and by how much the code of the data is longer than with the best law.

    Args:
        observations: Number of observations.
        classes: Number of classes.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If a number is too small.

    Equation:
        [EQ-INFO-NML-001].

    References:
        [EQ-INFO-NML-001], [REF-KONTKANEN-MYLLYMAKI-2007].

    """
    n = integer_at_least(observations, "observations", 0)
    k = integer_at_least(classes, "classes")
    return _regrets(n, k)[-1] * unit_factor(unit)


@_equation("EQ-INFO-NML-001")
@_source("REF-KONTKANEN-MYLLYMAKI-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.description_length", operation="stats.information.description_length"
)
def description_length(
    counts: Sequence[int], *, unit: InformationUnit = "nats"
) -> float:
    """Return the length of the shortest fair code for data with these counts.

    The first part describes the data with their own frequencies, the second one is the
    price for not knowing the law before.

    Args:
        counts: Number of observations in every class; zeros count as classes.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If there is no class or a count is negative.

    Equation:
        [EQ-INFO-NML-001].

    References:
        [EQ-INFO-NML-001], [REF-KONTKANEN-MYLLYMAKI-2007].

    """
    numbers = [integer_at_least(c, "a count", 0) for c in counts]
    if not numbers:
        raise ValueError("at least one class is needed")
    n = sum(numbers)
    data = math.fsum(-c * math.log(c / n) for c in numbers if c)
    return (data + _regrets(n, len(numbers))[-1]) * unit_factor(unit)


@_equation("EQ-INFO-NML-003")
@_source("REF-RISSANEN-1996", where=None, relation="background")
@_scientific_method(
    "uncertis.parametric_complexity",
    operation="stats.information.parametric_complexity",
)
def parametric_complexity(
    observations: int,
    parameters: int,
    volume: float,
    *,
    unit: InformationUnit = "nats",
) -> float:
    """Return the price of a smooth family for many observations.

    ``volume`` is the integral of the root of the determinant of the Fisher information
    of one observation over all parameters, which is the volume of the family in its
    own geometry. A family with a large volume contains many laws that can be told
    apart.

    Args:
        observations: Number of observations.
        parameters: Number of parameters.
        volume: Volume of the family.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If a number is too small.

    Equation:
        [EQ-INFO-NML-003].

    References:
        [EQ-INFO-NML-003], [REF-RISSANEN-1996].

    """
    n = integer_at_least(observations, "observations")
    k = integer_at_least(parameters, "parameters")
    size = positive_real(volume, "the volume")
    price = 0.5 * k * math.log(n / (2.0 * math.pi)) + math.log(size)
    return price * unit_factor(unit)


@dataclass(frozen=True, slots=True)
class ShortestHistogram:
    """The histogram with the shortest description of a sample.

    Attributes:
        edges: Ends of the bins.
        counts: Number of values in every bin.
        densities: Height of every bin.
        length: Length of the description of the histogram and of the data, given to the
            accuracy of one cell.
        single: The same for one bin over the whole range. The difference says how much
            the bins explain.
        unit: Unit of both lengths.

    References:
        [EQ-INFO-NML-002].

    """

    edges: tuple[float, ...]
    counts: tuple[int, ...]
    densities: tuple[float, ...]
    length: float
    single: float
    unit: str

    @_equation("EQ-INFO-NML-002")
    def density(self, value: float) -> float:
        """Return the height of the histogram at a value.

        References:
            [EQ-INFO-NML-002].

        """
        if not self.edges[0] <= known_number(value, "value") <= self.edges[-1]:
            return 0.0
        place = bisect_left(self.edges, value)
        return self.densities[min(max(place - 1, 0), len(self.densities) - 1)]


@_equation("EQ-INFO-NML-002")
@_source("REF-KONTKANEN-MYLLYMAKI-2007B", where=None, relation="background")
@_scientific_method(
    "uncertis.shortest_histogram", operation="stats.information.shortest_histogram"
)
def shortest_histogram(
    sample: Sequence[float],
    *,
    cells: int = 128,
    max_bins: int = 30,
    limits: tuple[float, float] | None = None,
    unit: InformationUnit = "nats",
) -> ShortestHistogram:
    """Return the histogram that describes a sample with the fewest digits.

    The range is divided into equal cells, and a bin consists of neighbouring cells. All
    such histograms with up to ``max_bins`` bins are compared by dynamic programming.
    Bins are narrow where the density changes and wide where it does not, and their
    number follows from the data.

    Args:
        sample: The values.
        cells: Number of cells of the grid.
        max_bins: Largest number of bins.
        limits: Ends of the range; by default those of the sample.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the sample is empty, a value is not finite or lies outside of the
            limits, or all values agree.

    Equation:
        [EQ-INFO-NML-002].

    References:
        [EQ-INFO-NML-002], [REF-KONTKANEN-MYLLYMAKI-2007B].

    """
    values = sorted(_numbers(sample, "the sample"))
    size = integer_at_least(cells, "cells")
    most = min(integer_at_least(max_bins, "max_bins"), size)
    factor = unit_factor(unit)
    if not values:
        raise ValueError("the sample must not be empty")
    low, high = limits if limits is not None else (values[0], values[-1])
    if not -math.inf < low < high < math.inf:
        raise ValueError("the range must have a positive finite length")
    if values[0] < low or values[-1] > high:
        raise ValueError("a value lies outside of the limits")
    n, width = len(values), (high - low) / size
    grid = [low + (high - low) * i / size for i in range(size + 1)]
    ahead = [0]
    for edge in grid[1:-1]:
        ahead.append(bisect_left(values, edge))
    ahead.append(n)
    prices = _regrets(n, most)
    logs = [0.0] + [math.log(k / n) for k in range(1, n + 1)]
    spans = [0.0] + [math.log(k) for k in range(1, size + 1)]
    # Length of the data in one bin: -h log(h / (n w)), w in cells. The term that all
    # histograms of the grid share, n log(1 / cells), is left out.
    best = [
        -ahead[j] * (logs[ahead[j]] - spans[j]) if ahead[j] else 0.0
        for j in range(size + 1)
    ]
    best[0] = math.inf
    single = best[size]
    totals = [single]
    cuts: list[list[int]] = [[0] * (size + 1)]
    for k in range(1, most):
        fresh, places = [math.inf] * (size + 1), [0] * (size + 1)
        for j in range(k + 1, size + 1):
            inside = ahead[j]
            least, place = math.inf, 0
            for i in range(k, j):
                h = inside - ahead[i]
                value = best[i]
                if h:
                    value -= h * (logs[h] - spans[j - i])
                if value < least:
                    least, place = value, i
            fresh[j], places[j] = least, place
        best = fresh
        cuts.append(places)
        totals.append(
            best[size]
            + prices[k]
            + math.lgamma(size)
            - math.lgamma(k + 1.0)
            - math.lgamma(size - k)
        )
    number = min(range(most), key=totals.__getitem__)
    ends, place = [size], size
    for k in range(number, 0, -1):
        place = cuts[k][place]
        ends.append(place)
    ends.append(0)
    ends.reverse()
    counts = tuple(
        ahead[b] - ahead[a] for a, b in zip(ends[:-1], ends[1:], strict=True)
    )
    densities = tuple(
        h / (n * width * (b - a))
        for h, a, b in zip(counts, ends[:-1], ends[1:], strict=True)
    )
    return ShortestHistogram(
        tuple(grid[i] for i in ends),
        counts,
        densities,
        totals[number] * factor,
        single * factor,
        unit,
    )
