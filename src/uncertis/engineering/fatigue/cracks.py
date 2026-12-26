"""Growth of cracks under repeated loads.

At the tip of a crack the stress has no limit, but its strength has: the stress
intensity ``K = S (pi a)^(1/2) Y(a)`` for the stress ``S`` far away, the size ``a`` and
a factor ``Y`` for the shape of the part. Every cycle makes the crack longer by an
amount that depends on the range of ``K`` ([EQ-FATIGUE-GROWTH-001]). The life is the sum
of all these small steps, an integral over the size ([EQ-FATIGUE-GROWTH-002]).

Main entry points:
    ``GrowthLaw``: the laws of Paris, Walker, Forman, and one with closure.
    ``Crack``: life, critical size and size after a number of cycles.

Assumptions:
    One size describes the crack. The plastic zone at the tip is small. The order of
    large and small cycles does not matter: a large one does not slow down the next.

Common pitfalls:
    - The coefficient of a law depends on the units. MPa and metres give another number
      than MPa and millimetres.
    - Below the threshold a crack does not grow in these laws. Small cracks do.
    - The life hardly depends on the final size and strongly on the first one.

Guide: docs/foundations/fatigue-and-cracks.md

References:
    [EQ-FATIGUE-GROWTH-001], [EQ-FATIGUE-GROWTH-002], [REF-PARIS-ERDOGAN-1963],
    [REF-FORMAN-KEARNEY-ENGLE-1967], [REF-NEWMAN-1984].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real, non_negative_real, positive_real
from uncertis.engineering.fatigue.cycles import LoadCycle
from uncertis.numerics import admath
from uncertis.numerics.optimize import brent_root
from uncertis.stats.processes import gauss_legendre

__all__ = ["Crack", "GrowthLaw"]

_X, _W = gauss_legendre(12)


@dataclass(frozen=True, slots=True)
class GrowthLaw:
    """Growth per cycle as a function of the range and the ratio of ``K``.

    Use one of the constructors.

    Attributes:
        coefficient: Growth per cycle at the range one, in the units of the size.
        exponent: Exponent of the range.
        walker: Exponent of ``1 - R``; one means that the ratio has no influence.
        toughness: Value of ``K`` at which the part breaks, or infinity.
        forman: Whether the growth has no limit when ``K`` reaches the toughness.
        threshold: Range below which nothing grows.
        powers: Exponents of the approach to threshold and toughness, for the law with
            closure.
        closure: State of stress between one (thin) and three (thick) and the share of
            the strength that the highest load uses, for the law with closure.

    References:
        [EQ-FATIGUE-GROWTH-001].

    """

    coefficient: float
    exponent: float
    walker: float = 1.0
    toughness: float = math.inf
    forman: bool = False
    threshold: float = 0.0
    powers: tuple[float, float] = (0.0, 0.0)
    closure: tuple[float, float] | None = None

    @classmethod
    @_equation("EQ-FATIGUE-GROWTH-001")
    @_source("REF-PARIS-ERDOGAN-1963", where=None, relation="background")
    def paris(
        cls, coefficient: float, exponent: float, *, walker: float = 1.0
    ) -> GrowthLaw:
        """Return ``da/dN = C (dK / (1 - R)^(1 - w))^m``, with ``w = 1`` that of Paris.

        References:
            [EQ-FATIGUE-GROWTH-001], [REF-PARIS-ERDOGAN-1963].

        """
        return cls(
            positive_real(coefficient, "coefficient"),
            positive_real(exponent, "exponent"),
            finite_real(walker, "walker"),
        )

    @classmethod
    @_equation("EQ-FATIGUE-GROWTH-001")
    @_source("REF-FORMAN-KEARNEY-ENGLE-1967", where=None, relation="background")
    def with_fracture(
        cls, coefficient: float, exponent: float, toughness: float
    ) -> GrowthLaw:
        """Return ``da/dN = C dK^m / ((1 - R) Kc - dK)``, the law of Forman.

        References:
            [EQ-FATIGUE-GROWTH-001], [REF-FORMAN-KEARNEY-ENGLE-1967].

        """
        return cls(
            positive_real(coefficient, "coefficient"),
            positive_real(exponent, "exponent"),
            toughness=positive_real(toughness, "toughness"),
            forman=True,
        )

    @classmethod
    @_equation("EQ-FATIGUE-GROWTH-001")
    @_source("REF-NEWMAN-1984", where=None, relation="background")
    def with_closure(
        cls,
        coefficient: float,
        exponent: float,
        *,
        threshold: float,
        toughness: float,
        powers: tuple[float, float] = (0.5, 0.5),
        constraint: float = 2.5,
        load_share: float = 0.3,
    ) -> GrowthLaw:
        """Return a law in which a crack is closed for a part of every cycle.

        ``da/dN = C ((1 - f) / (1 - R) dK)^n (1 - dKth / dK)^p / (1 - Kmax / Kc)^q``.

        Args:
            coefficient: Growth per cycle for the effective range one.
            exponent: Exponent ``n`` of the effective range.
            threshold: Range ``dKth`` below which nothing grows.
            toughness: Value ``Kc`` at which the part breaks.
            powers: Exponents ``p`` and ``q``.
            constraint: One for a thin sheet, three for a thick part.
            load_share: Highest load over the strength of the material.

        References:
            [EQ-FATIGUE-GROWTH-001], [REF-NEWMAN-1984].

        """
        if not 1.0 <= constraint <= 3.0 or not 0.0 <= load_share < 1.0:
            raise ValueError("constraint must be in [1, 3] and load_share in [0, 1)")
        return cls(
            positive_real(coefficient, "coefficient"),
            positive_real(exponent, "exponent"),
            toughness=positive_real(toughness, "toughness"),
            threshold=non_negative_real(threshold, "threshold"),
            powers=(
                non_negative_real(powers[0], "powers"),
                non_negative_real(powers[1], "powers"),
            ),
            closure=(float(constraint), float(load_share)),
        )

    @_equation("EQ-FATIGUE-GROWTH-001")
    @_source("REF-NEWMAN-1984", where=None, relation="background")
    def opening(self, ratio: float) -> float:
        """Return the part of the highest ``K`` at which the crack opens.

        References:
            [EQ-FATIGUE-GROWTH-001], [REF-NEWMAN-1984].

        """
        if self.closure is None:
            return ratio
        thick, share = self.closure
        first = (0.825 - 0.34 * thick + 0.05 * thick**2) * math.pow(
            math.cos(0.5 * math.pi * share), 1.0 / thick
        )
        second = (0.415 - 0.071 * thick) * share
        if ratio < 0.0:
            return first + second * max(ratio, -2.0)
        fourth = 2.0 * first + second - 1.0
        third = 1.0 - first - second - fourth
        return max(ratio, first + ratio * (second + ratio * (third + ratio * fourth)))

    @_equation("EQ-FATIGUE-GROWTH-001")
    def rate(self, change: Any, ratio: float = 0.0) -> Any:
        """Return the growth in one cycle.

        Args:
            change: Range of ``K``; may be a number with derivatives.
            ratio: Lowest over highest ``K``.

        Returns:
            The growth: zero below the threshold, infinity from the toughness on.

        Raises:
            ValueError: If the ratio is one or larger.

        Equation:
            [EQ-FATIGUE-GROWTH-001].

        References:
            [EQ-FATIGUE-GROWTH-001].

        """
        if not ratio < 1.0:
            raise ValueError("the ratio of the loads must be below one")
        highest = change / (1.0 - ratio)
        if not change > self.threshold:
            return 0.0 * change
        if self.toughness < math.inf and not highest < self.toughness:
            return math.inf
        if self.closure is not None:
            effective = (1.0 - self.opening(ratio)) / (1.0 - ratio) * change
            return (
                self.coefficient
                * effective**self.exponent
                * (1.0 - self.threshold / change) ** self.powers[0]
                / (1.0 - highest / self.toughness) ** self.powers[1]
            )
        if self.forman:
            left = (1.0 - ratio) * self.toughness - change
            return self.coefficient * change**self.exponent / left
        turned = change / (1.0 - ratio) ** (1.0 - self.walker)
        return self.coefficient * turned**self.exponent


class Crack:
    """A crack in a part.

    Args:
        law: Growth per cycle.
        shape: The factor ``Y`` as a function of the size, written with ``admath``. One
            is a crack through a wide sheet, whose size is half of its length.

    References:
        [EQ-FATIGUE-GROWTH-001], [EQ-FATIGUE-GROWTH-002].

    """

    @_equation("EQ-FATIGUE-GROWTH-002")
    def __init__(
        self, law: GrowthLaw, shape: Callable[[Any], Any] | None = None
    ) -> None:
        """Store law and shape.

        References:
            [EQ-FATIGUE-GROWTH-002]. No equation is evaluated.

        """
        self.law = law
        self.shape = shape if shape is not None else lambda size: 1.0

    @_equation("EQ-FATIGUE-GROWTH-001")
    def intensity(self, stress: Any, size: Any) -> Any:
        """Return ``K`` for a stress and a size.

        References:
            [EQ-FATIGUE-GROWTH-001].

        """
        return stress * admath.sqrt(math.pi * size) * self.shape(size)

    @_equation("EQ-FATIGUE-GROWTH-002")
    def growth(self, size: Any, loads: Sequence[LoadCycle], scale: Any = 1.0) -> Any:
        """Return the growth of a crack while some cycles happen once.

        A load that presses the crack together does not contribute.

        References:
            [EQ-FATIGUE-GROWTH-002].

        """
        total = 0.0 * size
        one = self.intensity(scale, size)
        for load in loads:
            if load.high <= 0.0 or load.count == 0.0:
                continue
            ratio = load.low / load.high
            total = total + load.count * self.law.rate(load.range * one, ratio)
        return total

    @_equation("EQ-FATIGUE-GROWTH-002")
    def _panels(
        self, begin: float, end: float, loads: Sequence[LoadCycle]
    ) -> list[tuple[float, float]] | None:
        """Return parts of the logarithm of the size with an accurate integral each.

        Returns:
            None if the crack stops growing on the way.

        References:
            [EQ-FATIGUE-GROWTH-002]. Parts are halved until nothing changes.

        """

        @_equation("EQ-FATIGUE-GROWTH-002")
        def part(low: float, high: float) -> float:
            """Return the integral over one part.

            References:
                [EQ-FATIGUE-GROWTH-002].

            """
            half, middle = 0.5 * (high - low), 0.5 * (high + low)
            total = []
            for x, w in zip(_X, _W, strict=True):
                size = math.exp(middle + half * x)
                rate = float(self.growth(size, loads))
                if rate <= 0.0:
                    return math.inf
                total.append(w * size / rate)
            return half * math.fsum(total)

        low, high = math.log(begin), math.log(end)
        cut = [low + (high - low) * k / 4 for k in range(5)]
        waiting = [(a, b, part(a, b), 0) for a, b in zip(cut, cut[1:], strict=False)]
        whole = math.fsum(v for _, _, v, _ in waiting)
        found = []
        while waiting:
            a, b, value, depth = waiting.pop()
            if math.isinf(value):
                return None
            middle = 0.5 * (a + b)
            one, two = part(a, middle), part(middle, b)
            if math.isinf(one + two):
                return None
            if abs(one + two - value) <= 1e-13 * whole or depth > 40:
                found += [(a, middle), (middle, b)]
            else:
                waiting += [(a, middle, one, depth + 1), (middle, b, two, depth + 1)]
        return sorted(found)

    @_equation("EQ-FATIGUE-GROWTH-002")
    def life(
        self,
        begin: Any,
        end: Any,
        loads: LoadCycle | Sequence[LoadCycle],
        *,
        scale: Any = 1.0,
    ) -> Any:
        """Return how often some loads have to be repeated until a crack has a size.

        Args:
            begin: Size at the begin; may be a number with derivatives.
            end: Size at the end; may be a number with derivatives.
            loads: One cycle, then the result is a number of cycles, or the cycles of a
                block, then it is a number of blocks.
            scale: Factor of all loads; may be a number with derivatives.

        Returns:
            The life, infinite if the crack stops growing.

        Raises:
            ValueError: If the sizes are not positive or in the wrong order.

        Equation:
            [EQ-FATIGUE-GROWTH-002].

        References:
            [EQ-FATIGUE-GROWTH-002].

        """
        block = (loads,) if isinstance(loads, LoadCycle) else tuple(loads)
        first, last = (float(getattr(v, "value", v)) for v in (begin, end))
        positive_real(first, "begin")
        if not first < last < math.inf:
            raise ValueError("the size at the end must be larger than at the begin")
        factor = float(getattr(scale, "value", scale))
        moved = [LoadCycle(factor * c.low, factor * c.high, c.count) for c in block]
        panels = self._panels(first, last, moved)
        if panels is None:
            return math.inf
        low, high = admath.log(begin), admath.log(end)
        start, whole = math.log(first), math.log(last) - math.log(first)
        total = []
        for a, b in panels:
            for x, w in zip(_X, _W, strict=True):
                # The same share of the way, for numbers with derivatives.
                share = (0.5 * (a + b) + 0.5 * (b - a) * x - start) / whole
                size = admath.exp(low + (high - low) * share)
                rate = self.growth(size, block, scale)
                total.append(0.5 * (b - a) * w / whole * size / rate)
        return admath.fsum(total) * (high - low)

    @_equation("EQ-FATIGUE-GROWTH-002")
    def critical(self, stress: float, toughness: float, largest: float) -> float:
        """Return the size at which the highest load breaks the part.

        Args:
            stress: The highest load.
            toughness: The value of ``K`` at which the material breaks.
            largest: Largest size that is possible, returned if nothing breaks before.

        References:
            [EQ-FATIGUE-GROWTH-002]. The smallest size with this ``K``.

        """
        high, limit = (
            positive_real(stress, "stress"),
            positive_real(toughness, "toughness"),
        )
        end = positive_real(largest, "largest")

        @_equation("EQ-FATIGUE-GROWTH-002")
        def above(x: float) -> float:
            """Return how far ``K`` is above the toughness.

            References:
                [EQ-FATIGUE-GROWTH-002].

            """
            return float(self.intensity(high, math.exp(x))) / limit - 1.0

        last = math.log(end)
        # The factor may bend, so the first crossing is looked for from below.
        steps = [last - 30.0 * (1.0 - k / 600) for k in range(601)]
        before = steps[0]
        if above(before) >= 0.0:
            raise ValueError("the part breaks without a crack")
        for x in steps[1:]:
            if above(x) >= 0.0:
                return math.exp(brent_root(above, before, x).root)
            before = x
        return end

    @_equation("EQ-FATIGUE-GROWTH-002")
    def grown(
        self,
        begin: float,
        repeats: float,
        loads: LoadCycle | Sequence[LoadCycle],
        limit: float,
    ) -> float:
        """Return the size of a crack after some loads were repeated.

        Args:
            begin: Size at the begin.
            repeats: Number of repetitions of the loads.
            loads: One cycle or the cycles of a block.
            limit: Size at which the part is lost.

        Returns:
            The size, or infinity if the limit was reached before.

        References:
            [EQ-FATIGUE-GROWTH-002]. The life is solved for the size at its end.

        """
        number = non_negative_real(repeats, "repeats")
        block = (loads,) if isinstance(loads, LoadCycle) else tuple(loads)
        size = positive_real(begin, "begin")
        end = positive_real(limit, "limit")
        if number == 0.0:
            return size
        low, high = math.log(size), math.log(end)
        spent, here = 0.0, low
        # Steps of a twentieth of the way until the number is passed, then a root.
        for k in range(1, 21):
            following = low + (high - low) * k / 20
            more = float(self.life(math.exp(here), math.exp(following), block))
            if spent + more >= number:
                begin_part, left = math.exp(here), number - spent

                @_equation("EQ-FATIGUE-GROWTH-002")
                def rest(
                    x: float, first: float = begin_part, wanted: float = left
                ) -> float:
                    """Return the repetitions beyond the wanted number.

                    References:
                        [EQ-FATIGUE-GROWTH-002].

                    """
                    if math.exp(x) <= first:
                        return -wanted
                    return float(self.life(first, math.exp(x), block)) - wanted

                if math.isinf(more):
                    return self._stopped(here, following, block, rest)
                return math.exp(brent_root(rest, here, following).root)
            spent, here = spent + more, following
        return math.inf

    @_equation("EQ-FATIGUE-GROWTH-002")
    def _stopped(
        self,
        here: float,
        following: float,
        block: Sequence[LoadCycle],
        rest: Callable[[float], float],
    ) -> float:
        """Return the size if the crack stops growing within a part of the way.

        References:
            [EQ-FATIGUE-GROWTH-002]. The interval is halved.

        """
        low, high = here, following
        for _ in range(80):
            middle = 0.5 * (low + high)
            if middle in (low, high):
                break
            if rest(middle) >= 0.0:
                high = middle
            else:
                low = middle
        return math.exp(low)
