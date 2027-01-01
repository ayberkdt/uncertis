"""Cracks that are looked for: probabilities of failure with inspections.

A part may start with a crack. Nobody knows its size, and equal cracks do not grow
equally fast. Inspections find large cracks and miss small ones. How often must one look
so that a crack is found before it breaks the part ([EQ-FATIGUE-INSPECT-001])?

Main entry points:
    ``DetectionCurve``: how probable it is to find a crack of a given size.
    ``inspection_risk``: probabilities of failure and of repair for a plan.

Assumptions:
    The size at the begin and the factor of the growth are independent. The factor is
    log-normal and stays the same for the life of a part. Inspections miss cracks
    independently of each other. A part whose crack was found is taken out of service.
    Cracks below the threshold of the law rest for ever.

Common pitfalls:
    - The second look at the same crack by the same person is not independent of the
      first one. The computed risk is then too small.
    - Everything depends on the largest cracks at the begin. Their law is the least
      known part of the input.

Guide: docs/foundations/fatigue-and-cracks.md

References:
    [EQ-FATIGUE-INSPECT-001].

"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import finite_entries, positive_real
from uncertis.engineering.fatigue.cracks import Crack
from uncertis.engineering.fatigue.cycles import LoadCycle
from uncertis.stats.processes import gauss_legendre
from uncertis.uq.modeling import standard_normal_cdf

__all__ = ["DetectionCurve", "InspectionRisk", "inspection_risk"]


@dataclass(frozen=True, slots=True)
class DetectionCurve:
    """Probability to find a crack, as a function of its size.

    Attributes:
        median: Size that is found in half of all inspections.
        width: Standard deviation of the logarithm of the size that is just found.
        ceiling: Probability to find a very large crack.

    References:
        [EQ-FATIGUE-INSPECT-001].

    """

    median: float
    width: float
    ceiling: float = 1.0

    @_equation("EQ-FATIGUE-INSPECT-001")
    def __post_init__(self) -> None:
        """Check the numbers.

        References:
            [EQ-FATIGUE-INSPECT-001]. No equation is evaluated.

        """
        positive_real(self.median, "median")
        positive_real(self.width, "width")
        if not 0.0 < self.ceiling <= 1.0:
            raise ValueError("ceiling must be in (0, 1]")

    @_equation("EQ-FATIGUE-INSPECT-001")
    def probability(self, size: float) -> float:
        """Return the probability to find a crack.

        References:
            [EQ-FATIGUE-INSPECT-001].

        """
        if size <= 0.0:
            return 0.0
        return self.ceiling * standard_normal_cdf(
            math.log(size / self.median) / self.width
        )


@dataclass(frozen=True, slots=True)
class InspectionRisk:
    """What happens to a part with a plan of inspections.

    Attributes:
        failures: Probability of a failure before the first inspection, between the
            inspections, and between the last one and the end.
        found: Probability that a crack is found, for every inspection.
        survival: Probability that the part reaches the end without a finding.
        total: Probability of a failure until the end.

    References:
        [EQ-FATIGUE-INSPECT-001].

    """

    failures: tuple[float, ...]
    found: tuple[float, ...]
    survival: float
    total: float


class _Clock:
    """Life until failure as a function of the size, on a fine net.

    References:
        [EQ-FATIGUE-INSPECT-001].

    """

    @_equation("EQ-FATIGUE-INSPECT-001")
    def __init__(
        self, crack: Crack, loads: Sequence[LoadCycle], low: float, limit: float
    ) -> None:
        """Integrate the life over the parts of a net.

        Raises:
            ValueError: If a crack stops growing at a size that a smaller one reaches.

        References:
            [EQ-FATIGUE-INSPECT-001].

        """
        count = 400
        self.last = math.log(limit)
        first = math.log(low)
        # Below a threshold cracks rest. The net begins where the growth begins.
        self.rests = self._still(crack, loads, first)
        if self.rests:
            high = self.last
            for _ in range(200):
                middle = 0.5 * (first + high)
                if middle in (first, high):
                    break
                if self._still(crack, loads, middle):
                    first = middle
                else:
                    high = middle
            first = high
        self.first, self.width = first, self.last - first
        # Close to a threshold the life changes fast, so the points lie closer there.
        self.power = 3.0 if self.rests else 1.0
        self.s = [k / count for k in range(count + 1)]
        nodes, weights = gauss_legendre(12)

        @_equation("EQ-FATIGUE-INSPECT-001")
        def slowness(s: float) -> float:
            """Return the life that passes per part of the net.

            References:
                [EQ-FATIGUE-INSPECT-001].

            """
            size = math.exp(self.first + self.width * s**self.power)
            rate = float(crack.growth(size, loads))
            if rate <= 0.0:
                if s <= 1e-9:
                    return 0.0
                raise ValueError(f"a crack stops growing at the size {size:.3g}")
            change = self.width * self.power * math.pow(s, self.power - 1.0)
            return size / rate * change

        @_equation("EQ-FATIGUE-INSPECT-001")
        def part(a: float, b: float) -> float:
            """Return the life between two parts by the rule of Gauss.

            References:
                [EQ-FATIGUE-INSPECT-001].

            """
            return (
                0.5
                * (b - a)
                * math.fsum(
                    w * slowness(0.5 * (a + b) + 0.5 * (b - a) * y)
                    for y, w in zip(nodes, weights, strict=True)
                )
            )

        pairs = list(zip(self.s, self.s[1:], strict=False))
        rough = [part(a, b) for a, b in pairs]
        allowed = 1e-11 * math.fsum(rough)

        @_equation("EQ-FATIGUE-INSPECT-001")
        def halved(a: float, b: float, value: float, depth: int) -> float:
            """Return a life after halving where a threshold makes it rough.

            References:
                [EQ-FATIGUE-INSPECT-001].

            """
            middle = 0.5 * (a + b)
            one, two = part(a, middle), part(middle, b)
            if abs(one + two - value) <= allowed or depth == 0:
                return float(one + two)
            left = halved(a, middle, one, depth - 1)
            return float(left + halved(middle, b, two, depth - 1))

        lives = [0.0]
        for (a, b), value in zip(reversed(pairs), reversed(rough), strict=True):
            lives.append(lives[-1] + halved(a, b, value, 12))
        self.life = lives[::-1]
        self._turned = [-v for v in self.life]
        self.slope = [-slowness(s) for s in self.s]

    @staticmethod
    @_equation("EQ-FATIGUE-INSPECT-001")
    def _still(crack: Crack, loads: Sequence[LoadCycle], x: float) -> bool:
        """Return whether a crack does not grow at a logarithm of the size.

        References:
            [EQ-FATIGUE-INSPECT-001].

        """
        return float(crack.growth(math.exp(x), loads)) <= 0.0

    @_equation("EQ-FATIGUE-INSPECT-001")
    def _between(self, k: int, s: float) -> float:
        """Return the life in one part of the net.

        References:
            [EQ-FATIGUE-INSPECT-001]. A polynomial of the degree three.

        """
        width = self.s[k + 1] - self.s[k]
        t = (s - self.s[k]) / width
        a, gap = self.life[k], self.life[k + 1] - self.life[k]
        p, q = self.slope[k] * width, self.slope[k + 1] * width
        return a + t * (p + t * (3 * gap - 2 * p - q + t * (p + q - 2 * gap)))

    @_equation("EQ-FATIGUE-INSPECT-001")
    def left(self, x: float) -> float:
        """Return the life that is left at a logarithm of the size.

        References:
            [EQ-FATIGUE-INSPECT-001].

        """
        if x >= self.last:
            return 0.0
        if x <= self.first:
            return math.inf if self.rests else self.life[0]
        s = ((x - self.first) / self.width) ** (1.0 / self.power)
        k = min(int(s * (len(self.s) - 1)), len(self.s) - 2)
        return self._between(k, s)

    @_equation("EQ-FATIGUE-INSPECT-001")
    def size(self, left: float) -> float:
        """Return the logarithm of the size for a life that is left.

        References:
            [EQ-FATIGUE-INSPECT-001]. The interval is halved.

        """
        if left <= 0.0:
            return self.last
        if left >= self.life[0]:
            return self.first
        k = max(bisect.bisect_right(self._turned, -left) - 1, 0)
        k = min(k, len(self.s) - 2)
        low, high = self.s[k], self.s[k + 1]
        for _ in range(40):
            middle = 0.5 * (low + high)
            if self._between(k, middle) > left:
                low = middle
            else:
                high = middle
        return self.first + self.width * math.pow(0.5 * (low + high), self.power)


@_equation("EQ-FATIGUE-INSPECT-001")
@_scientific_method(
    "uncertis.inspection_risk", operation="engineering.fatigue.inspection_plan_risk"
)
def inspection_risk(
    crack: Crack,
    loads: LoadCycle | Sequence[LoadCycle],
    begin: Callable[[float], float],
    limit: float,
    detection: DetectionCurve,
    inspections: Sequence[float],
    end: float,
    *,
    scatter: float,
) -> InspectionRisk:
    """Return the probabilities of failure and of findings for a plan.

    Args:
        crack: Law and shape.
        loads: One cycle or the cycles of a block; times are numbers of repetitions.
        begin: Quantile function of the size at the begin, for example the method
            ``quantile`` of a distribution.
        limit: Size at which the part fails.
        detection: Probability to find a crack.
        inspections: Times of the inspections, in ascending order.
        end: End of the service.
        scatter: Standard deviation of the logarithm of the factor of the growth.

    Raises:
        ValueError: If the times are not in order, or a crack stops on its way.

    Equation:
        [EQ-FATIGUE-INSPECT-001].

    References:
        [EQ-FATIGUE-INSPECT-001]. Both integrals use the rule of Gauss on parts whose
        borders are the times of the plan, so nothing is cut.

    """
    block = (loads,) if isinstance(loads, LoadCycle) else tuple(loads)
    times = [float(v) for v in inspections]
    finite_entries(times, "inspections")
    last, spread = positive_real(end, "end"), positive_real(scatter, "scatter")
    borders = [0.0, *times, last]
    if any(b <= a for a, b in zip(borders, borders[1:], strict=False)):
        raise ValueError("the times must be positive, ascending and before the end")
    # All sizes between the normal scores -7.5 and 7.5, and larger growth beyond.
    scores = 7.5
    nodes, weights = gauss_legendre(24)
    cuts = [-scores + 2 * scores * k / 12 for k in range(13)]
    smallest = positive_real(
        begin(standard_normal_cdf(-scores)), "the size at the begin"
    )
    positive_real(limit, "limit")
    clock = _Clock(crack, block, 0.999 * min(smallest, 0.5 * limit), limit)
    failures: list[list[float]] = [[] for _ in range(len(borders) - 1)]
    found: list[list[float]] = [[] for _ in times]
    survival: list[float] = []
    density = 1.0 / math.sqrt(math.tau)

    @_equation("EQ-FATIGUE-INSPECT-001")
    def missed(whole: float, factor: float, count: int) -> list[float]:
        """Return the probabilities that the first inspections all find nothing.

        References:
            [EQ-FATIGUE-INSPECT-001].

        """
        shares = [1.0]
        for time in times[:count]:
            size = math.exp(clock.size(whole - factor * time))
            shares.append(shares[-1] * (1.0 - detection.probability(size)))
        return shares

    if clock.rests:
        # A cut at the size at which cracks begin to grow.
        low, high = -scores, scores
        for _ in range(80):
            middle = 0.5 * (low + high)
            if math.log(begin(standard_normal_cdf(middle))) <= clock.first:
                low = middle
            else:
                high = middle
        cuts = sorted({*cuts, high})
    for low, high in zip(cuts, cuts[1:], strict=False):
        for x, w in zip(nodes, weights, strict=True):
            u = 0.5 * (low + high) + 0.5 * (high - low) * x
            outer = 0.5 * (high - low) * w * density * math.exp(-0.5 * u * u)
            size = begin(standard_normal_cdf(u))
            if size >= limit:
                failures[0].append(outer)
                continue
            whole = clock.left(math.log(size))
            if math.isinf(whole):
                # The crack rests. It can be found but does not break the part.
                chance = detection.probability(size)
                for j in range(len(times)):
                    found[j].append(outer * chance * (1.0 - chance) ** j)
                survival.append(outer * (1.0 - chance) ** len(times))
                continue
            # The part fails at the time whole / factor; scores of the factor at which
            # this is one of the times of the plan, from the latest to the first.
            marks = [math.log(whole / t) / spread for t in reversed(borders[1:])]
            edges = [-max(scores, 1.0 - marks[0]), *marks, max(scores, marks[-1] + 1.0)]
            for k, (a, b) in enumerate(zip(edges, edges[1:], strict=False)):
                # Interval of the plan in which the part fails; none for the first.
                interval = len(borders) - 1 - k
                a, b = max(a, -scores - 1.0), min(b, scores + 1.0)
                if b <= a:
                    continue
                pieces = max(1, math.ceil((b - a) / 1.5))
                for n in range(pieces):
                    start = a + (b - a) * n / pieces
                    stop = a + (b - a) * (n + 1) / pieces
                    for y, v in zip(nodes, weights, strict=True):
                        z = 0.5 * (start + stop) + 0.5 * (stop - start) * y
                        mass = (
                            outer
                            * 0.5
                            * (stop - start)
                            * v
                            * density
                            * math.exp(-0.5 * z * z)
                        )
                        if mass < 1e-22:
                            continue
                        seen = min(interval, len(times))
                        shares = missed(whole, math.exp(spread * z), seen)
                        for j in range(seen):
                            found[j].append(mass * (shares[j] - shares[j + 1]))
                        if interval == len(borders) - 1:
                            survival.append(mass * shares[-1])
                        else:
                            failures[interval].append(mass * shares[-1])
    parts = tuple(map(math.fsum, failures))
    return InspectionRisk(
        parts,
        tuple(map(math.fsum, found)),
        math.fsum(survival),
        math.fsum(parts),
    )
