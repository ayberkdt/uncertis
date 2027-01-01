"""What no test and no estimator can do better, however clever it is.

How many observations are needed to tell two laws apart? How exactly can a quantity be
known after a hundred readings? Before one looks for a better method, it helps to know
whether a better one can exist. The bounds here hold for every method and every number
of observations, not only for many.

For two hypotheses the smallest possible error lies between two powers of the number of
observations ([EQ-INFO-LIMIT-001]). For many hypotheses it follows from the information
that the data carry ([EQ-INFO-LIMIT-002]). The error of an estimate is bounded in two
ways: by two neighbouring laws that the data can hardly tell apart, which also works
for laws without a derivative ([EQ-INFO-LIMIT-003]), and by the information of Fisher
over an interval ([EQ-INFO-LIMIT-004]).

Main entry points:
    ``test_error_limits``, ``observations_needed``: two hypotheses.
    ``chernoff_information``: the exact rate at which the error falls.
    ``fano_bound``: many hypotheses.
    ``two_point_bound``, ``interval_risk_bound``: the mean squared error of estimates.

Assumptions:
    The observations are independent and follow one of the named laws.

Common pitfalls:
    - A lower bound is no promise. There may be no method that reaches it.
    - The bounds for estimates concern the worst value of the quantity in a range. An
      estimator can be better at one point, and is then worse at another.

Guide: docs/foundations/shared-information.md

References:
    [EQ-INFO-LIMIT-001], [EQ-INFO-LIMIT-002], [EQ-INFO-LIMIT-003],
    [EQ-INFO-LIMIT-004], [REF-CHERNOFF-1952], [REF-TSYBAKOV-2009],
    [REF-GILL-LEVIT-1995], [REF-DONOHO-LIU-1991], [REF-COVER-THOMAS-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    finite_real,
    integer_at_least,
    non_negative_real,
    open_level,
    positive_real,
)
from uncertis.stats.information.channels import _checked_rows

__all__ = [
    "ErrorLimits",
    "EstimateBound",
    "chernoff_information",
    "fano_bound",
    "interval_risk_bound",
    "observations_needed",
    "test_error_limits",
    "two_point_bound",
]


@_equation("EQ-INFO-LIMIT-001")
@_source("REF-CHERNOFF-1952", where=None, relation="background")
@_scientific_method(
    "uncertis.chernoff_information", operation="stats.information.chernoff_information"
)
def chernoff_information(p: Sequence[float], q: Sequence[float]) -> tuple[float, float]:
    """Return the rate at which the best test error falls, and where it is found.

    The rate is ``-log min_s sum p^s q^(1-s)``. The second number is the ``s`` of the
    minimum. The rate is infinite if the laws share no state.

    Raises:
        ValueError: If the laws differ in length or are none.

    References:
        [EQ-INFO-LIMIT-001], [REF-CHERNOFF-1952].

    """
    first, second = _checked_rows((p, q))
    pairs = [
        (math.log(a), math.log(b))
        for a, b in zip(first, second, strict=True)
        if a > 0.0 and b > 0.0
    ]
    if not pairs:
        return math.inf, 0.5

    @_equation("EQ-INFO-LIMIT-001")
    def slope(s: float) -> tuple[float, float]:
        """Return the logarithm of the sum and its derivative.

        References:
            [EQ-INFO-LIMIT-001].

        """
        powers = [s * a + (1.0 - s) * b for a, b in pairs]
        top = max(powers)
        weights = [math.exp(v - top) for v in powers]
        total = math.fsum(weights)
        moved = math.fsum(w * (a - b) for w, (a, b) in zip(weights, pairs, strict=True))
        return top + math.log(total), moved / total

    low, high = 0.0, 1.0
    if slope(0.0)[1] >= 0.0:
        high = 0.0
    elif slope(1.0)[1] <= 0.0:
        low = 1.0
    while high - low > 1e-15:
        middle = 0.5 * (low + high)
        if middle in {low, high}:
            break
        if slope(middle)[1] < 0.0:
            low = middle
        else:
            high = middle
    best = 0.5 * (low + high)
    return max(-slope(best)[0], 0.0), best


@dataclass(frozen=True, slots=True)
class ErrorLimits:
    """Limits of the smallest probability of a wrong decision.

    Attributes:
        lower: No test has a smaller error.
        upper: The likelihood ratio test has at most this error.
        observations: Number of observations.

    References:
        [EQ-INFO-LIMIT-001].

    """

    lower: float
    upper: float
    observations: int


@_equation("EQ-INFO-LIMIT-001")
@_source("REF-TSYBAKOV-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.test_error_limits", operation="stats.information.test_error_limits"
)
def test_error_limits(
    affinity: float,
    observations: int = 1,
    *,
    prior: float = 0.5,
    chernoff: tuple[float, float] | None = None,
) -> ErrorLimits:
    """Return limits of the error with which two laws can be told apart.

    Args:
        affinity: The sum or integral of ``sqrt(p q)`` for one observation; see
            ``bhattacharyya_coefficient`` and ``bhattacharyya_distance_gaussian``.
        observations: Number of independent observations.
        prior: Probability of the first law.
        chernoff: Result of ``chernoff_information``, which makes the upper limit
            smaller.

    Raises:
        ValueError: If a number is out of its range.

    Equation:
        [EQ-INFO-LIMIT-001].

    References:
        [EQ-INFO-LIMIT-001], [REF-TSYBAKOV-2009].

    """
    size = integer_at_least(observations, "observations")
    overlap = finite_real(affinity, "affinity")
    if not 0.0 <= overlap <= 1.0 + 1e-12:
        raise ValueError("the affinity lies between zero and one")
    first = open_level(prior, "prior")
    second = 1.0 - first
    both = first * second * min(overlap, 1.0) ** (2 * size)
    # (1 - sqrt(1 - 4 b)) / 2 without the loss of digits for small b.
    lower = 2.0 * both / (1.0 + math.sqrt(max(1.0 - 4.0 * both, 0.0)))
    upper = min(math.sqrt(both), first, second)
    if chernoff is not None:
        rate, s = chernoff
        finite_entries((rate, s), "chernoff")
        upper = min(upper, first**s * second ** (1.0 - s) * math.exp(-size * rate))
    return ErrorLimits(lower, max(upper, lower), size)


test_error_limits.__test__ = False  # type: ignore[attr-defined]


@_equation("EQ-INFO-LIMIT-001")
@_scientific_method(
    "uncertis.observations_needed", operation="stats.information.observations_needed"
)
def observations_needed(
    affinity: float,
    error: float,
    *,
    prior: float = 0.5,
    chernoff: tuple[float, float] | None = None,
) -> tuple[int, int]:
    """Return a number of observations that is needed, and one that is enough.

    With fewer observations than the first number no test has the wanted error. With the
    second number the likelihood ratio test has it.

    Args:
        affinity: The sum or integral of ``sqrt(p q)`` for one observation.
        error: Wanted probability of a wrong decision.
        prior: Probability of the first law.
        chernoff: Result of ``chernoff_information``.

    Raises:
        ValueError: If the laws are equal, or a number is out of its range.

    Equation:
        [EQ-INFO-LIMIT-001].

    References:
        [EQ-INFO-LIMIT-001].

    """
    wanted = open_level(error, "error")
    if finite_real(affinity, "affinity") >= 1.0:
        raise ValueError("equal laws cannot be told apart")
    share = open_level(prior, "prior")
    if min(share, 1.0 - share) <= wanted:
        return 0, 0

    @_equation("EQ-INFO-LIMIT-001")
    def first(reached: Callable[[ErrorLimits], bool]) -> int:
        """Return the smallest number of observations with a property.

        References:
            [EQ-INFO-LIMIT-001].

        """
        high = 1
        while not reached(
            test_error_limits(affinity, high, prior=prior, chernoff=chernoff)
        ):
            high *= 2
        low = high // 2
        while high - low > 1:
            middle = (low + high) // 2
            limits = test_error_limits(affinity, middle, prior=prior, chernoff=chernoff)
            if reached(limits):
                high = middle
            else:
                low = middle
        return high

    return (
        first(lambda limits: limits.lower <= wanted),
        first(lambda limits: limits.upper <= wanted),
    )


@_equation("EQ-INFO-LIMIT-002")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_scientific_method("uncertis.fano_bound", operation="stats.information.fano_bound")
def fano_bound(information: float, hypotheses: int) -> float:
    """Return the smallest possible error when one of many hypotheses is chosen.

    All hypotheses are equally likely before the data. An upper limit of the information
    is enough, for example the mean divergence between all pairs of laws times the
    number of observations.

    Args:
        information: Information in nats of the data about the true hypothesis.
        hypotheses: Number of hypotheses, at least two.

    Raises:
        ValueError: If a number is out of its range.

    Equation:
        [EQ-INFO-LIMIT-002].

    References:
        [EQ-INFO-LIMIT-002], [REF-COVER-THOMAS-2006].

    """
    known = non_negative_real(information, "the information")
    count = integer_at_least(hypotheses, "hypotheses", 2)
    missing = math.log(count) - known
    if missing <= 0.0:
        return 0.0

    @_equation("EQ-INFO-LIMIT-002")
    def doubt(error: float) -> float:
        """Return the largest uncertainty that an error allows.

        References:
            [EQ-INFO-LIMIT-002].

        """
        value = error * math.log(count - 1)
        for part in (error, 1.0 - error):
            if part > 0.0:
                value -= part * math.log(part)
        return value

    low, high = 0.0, 1.0 - 1.0 / count
    while True:
        middle = 0.5 * (low + high)
        if middle in {low, high}:
            return low
        if doubt(middle) < missing:
            low = middle
        else:
            high = middle


@dataclass(frozen=True, slots=True)
class EstimateBound:
    """A lower bound for the mean squared error of every estimator.

    Attributes:
        risk: The largest mean squared error over the range is at least this large.
        step: Distance of the two laws that give the bound, or the width of the range.
        observations: Number of observations.

    References:
        [EQ-INFO-LIMIT-003], [EQ-INFO-LIMIT-004].

    """

    risk: float
    step: float
    observations: int

    @property
    @_equation("EQ-INFO-LIMIT-003")
    def error(self) -> float:
        """Return the square root of the bound, in the unit of the quantity.

        References:
            [EQ-INFO-LIMIT-003].

        """
        return math.sqrt(self.risk)


@_equation("EQ-INFO-LIMIT-003")
@_source("REF-DONOHO-LIU-1991", where=None, relation="background")
@_source("REF-TSYBAKOV-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.two_point_bound", operation="stats.information.two_point_bound"
)
def two_point_bound(
    affinity: Callable[[float], float],
    observations: int,
    *,
    largest: float,
    change: Callable[[float], float] | None = None,
) -> EstimateBound:
    """Bound the squared error of every estimator by two laws that look alike.

    If the data can hardly tell the parameters ``a`` and ``a + h`` apart, no estimator
    is good at both. The best ``h`` is searched; the bound holds for every one.

    Args:
        affinity: The sum or integral of ``sqrt(p q)`` of the laws at the distance
            ``h``, for one observation.
        observations: Number of independent observations.
        largest: Largest distance ``h``.
        change: Difference of the wanted quantity at the distance ``h``; by default
            ``h`` itself.

    Raises:
        ValueError: If an affinity is not between zero and one.

    Equation:
        [EQ-INFO-LIMIT-003].

    References:
        [EQ-INFO-LIMIT-003], [REF-DONOHO-LIU-1991], [REF-TSYBAKOV-2009].

    """
    size = integer_at_least(observations, "observations")
    top = positive_real(largest, "largest")

    @_equation("EQ-INFO-LIMIT-003")
    def bound(logarithm: float) -> float:
        """Return the bound for the logarithm of a distance.

        References:
            [EQ-INFO-LIMIT-003].

        """
        step = top * math.exp(logarithm)
        overlap = finite_real(affinity(step), "an affinity")
        if not -1e-12 <= overlap <= 1.0 + 1e-12:
            raise ValueError("an affinity lies between zero and one")
        gain = step if change is None else finite_real(change(step), "a change")
        return 0.25 * gain * gain * min(max(overlap, 0.0), 1.0) ** (2 * size)

    grid = [-0.25 * i for i in range(121)]
    best = max(grid, key=bound)
    low, high = best - 0.25, min(best + 0.25, 0.0)
    ratio = 0.5 * (math.sqrt(5.0) - 1.0)
    while high - low > 1e-7:
        left, right = high - ratio * (high - low), low + ratio * (high - low)
        if bound(left) < bound(right):
            low = left
        else:
            high = right
    best = max((best, 0.5 * (low + high)), key=bound)
    return EstimateBound(bound(best), top * math.exp(best), size)


@_equation("EQ-INFO-LIMIT-004")
@_source("REF-GILL-LEVIT-1995", where=None, relation="background")
@_source("REF-TSYBAKOV-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.interval_risk_bound", operation="stats.information.interval_risk_bound"
)
def interval_risk_bound(
    information: Callable[[float], float] | float,
    low: float,
    high: float,
    observations: int,
) -> EstimateBound:
    """Bound the squared error of every estimator over an interval of values.

    The bound is a mean over the interval with weights that vanish at its ends. The
    weights that spread as little information as possible are those of a squared cosine.

    Args:
        information: Fisher information of one observation, as a function or number.
        low: Smallest value.
        high: Largest value.
        observations: Number of independent observations.

    Raises:
        ValueError: If the interval is empty or an information is negative.

    Equation:
        [EQ-INFO-LIMIT-004].

    References:
        [EQ-INFO-LIMIT-004], [REF-GILL-LEVIT-1995], [REF-TSYBAKOV-2009].

    """
    size = integer_at_least(observations, "observations")
    begin, end = finite_real(low, "low"), finite_real(high, "high")
    width = positive_real(end - begin, "the width of the interval")
    if callable(information):
        # The weight is periodic together with its slope: equal steps converge fast.
        mean, points = math.nan, 64
        while True:
            values = [
                non_negative_real(information(begin + width * t), "an information")
                * 2.0
                * math.sin(math.pi * t) ** 2
                for t in (i / points for i in range(1, points))
            ]
            fresh = math.fsum(values) / points
            if abs(fresh - mean) <= 1e-12 * abs(fresh) or points >= 65536:
                mean = fresh
                break
            mean, points = fresh, 2 * points
    else:
        mean = non_negative_real(information, "the information")
    risk = 1.0 / (size * mean + (2.0 * math.pi / width) ** 2)
    return EstimateBound(risk, width, size)
