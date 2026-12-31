"""Tails of quadratic forms in normal variables from one contour integral (ADR-0726).

A quadratic function of normal variables is a sum of independent parts. Each of them is
described by three numbers: a weight ``w``, degrees of freedom ``n`` and a squared slope
``G``. The part is ``w V + sqrt(G) Z`` with ``V = chi2_(n - 1) + Z^2``, so ``G = 0``
gives a weighted chi-square variable, ``G = 4 w^2 lambda`` one with the noncentrality
``lambda`` (up to a constant), and ``w = 0`` a normal one. Nothing is singular between
these cases.

:func:`upper_tail` returns ``P(Q > x)`` for a point above the mean. It integrates the
moment generating function along a path in the complex plane through its saddle point.
Every quantity that is large for many degrees of freedom has been cancelled by hand, so
the relative error is small for any number of them and however small the probability is.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.stats.distributions._special import log1pmx

#: Weight, degrees of freedom and squared slope of a part.
Part = tuple[float, float, float]

#: The scale of the path in standard deviations of the integrand at the saddle point.
_WIDTH = 3.0
#: Slope of the path against a vertical line far from the saddle point, for forms
#: without and with a part that is nearly normal. The integrand of a normal part grows
#: beyond a slope of one.
_LEANS = (0.6, 0.4)
#: First distance of the points. Every further step divides it by three.
_FIRST_STEP = 0.24
_LEVELS = 5
#: Two sums that agree to this number: the finer one is right to rounding. The error of
#: the rule falls like ``exp(-c/step)`` with ``c`` above 2.5 for these paths.
_AGREEMENT = 1e-6
#: The integrand is analytic at least to this distance on both sides of the path.
_STRIP = 0.25 * math.pi
#: At the vertex of a form with ``n`` degrees of freedom the integrand falls like
#: ``exp(-n v/2)`` only. Here the numbers come near the end of the range of floats.
_LAST_PARAMETER = 600.0
_THIRD, _SEVENTH, _NINTH, _ELEVENTH = 1.0 / 3.0, 1.0 / 7.0, 1.0 / 9.0, 1.0 / 11.0
_THIRTEENTH, _FIFTEENTH = 1.0 / 13.0, 1.0 / 15.0
_SEVENTEENTH, _NINETEENTH = 1.0 / 17.0, 1.0 / 19.0
#: Where two paths are compared.
_LOOKOUTS = (1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0, 89.0)


class Tail(NamedTuple):
    """A tail probability and the density at the same point.

    Both are ``exp(exponent)`` times a number of moderate size, so they exist where the
    probability itself is below the range of floats.

    References:
        [EQ-MVN-QUAD-002]. No equation is evaluated.

    """

    exponent: float
    factor: float
    density_factor: float
    points: int

    @property
    @_equation("EQ-MVN-QUAD-002")
    def probability(self) -> float:
        """Return the probability, zero below the range of floats.

        References:
            [EQ-MVN-QUAD-002]. No other equation is evaluated.

        """
        return min(1.0, max(0.0, self.factor * math.exp(self.exponent)))

    @property
    @_equation("EQ-MVN-QUAD-002")
    def log_probability(self) -> float:
        """Return the logarithm of the probability.

        References:
            [EQ-MVN-QUAD-002]. No other equation is evaluated.

        """
        if self.factor <= 0.0:
            return -math.inf
        return min(0.0, self.exponent + math.log(self.factor))


@_equation("EQ-MVN-QUAD-003")
def _complex_rest(z: complex) -> complex:
    """Return ``log(1 - z) + z`` without cancellation for small ``z``.

    With ``q = z/(2 - z)`` it is ``-q z - 2 (q^3/3 + q^5/5 + ...)``.

    References:
        [EQ-MVN-QUAD-003]. No outside source is needed.

    """
    q = z / (2.0 - z)
    size = abs(q)
    if size >= 0.15:
        return cmath.log(1.0 - z) + z
    s = q * q
    tail = _THIRD + s * (0.2 + s * (_SEVENTH + s * _NINTH))
    if size > 0.02:
        high = _ELEVENTH + s * (_THIRTEENTH + s * (_FIFTEENTH + s * _SEVENTEENTH))
        square = s * s
        tail += square * square * (high + square * square * (_NINETEENTH + s / 21.0))
    return -q * (z + 2.0 * s * tail)


@_equation("EQ-MVN-QUAD-001")
def _reciprocals(parts: Sequence[Part], t: float, left: float) -> list[float]:
    """Return ``1/(1 - 2 w t)`` for every part.

    Args:
        parts: Parts of the form.
        t: Argument of the generating function.
        left: Its distance to the point where the function ends, or ``inf``. Close to
            that point it is the more accurate of the two.

    References:
        [EQ-MVN-QUAD-001]. No other equation is evaluated.

    """
    if left >= t:
        return [1.0 / (1.0 - 2.0 * w * t) for w, _, _ in parts]
    top = max(w for w, _, _ in parts)
    return [1.0 / ((top - w) / top + 2.0 * w * left) for w, _, _ in parts]


@_equation("EQ-MVN-QUAD-001")
def slopes(parts: Sequence[Part], t: float, left: float) -> tuple[float, float]:
    """Return ``K'(t) - K'(0)`` and ``K''(t)`` of the cumulant generating function.

    Args:
        parts: Parts of the form.
        t: Argument, not negative.
        left: Distance to the end of the domain, or ``inf``.

    References:
        [EQ-MVN-QUAD-001]. No other equation is evaluated.

    """
    first = second = 0.0
    for (w, n, g), r in zip(parts, _reciprocals(parts, t, left), strict=True):
        first += t * r * (2.0 * n * w * w + 0.5 * g * (1.0 + r))
        second += r * r * (2.0 * n * w * w + g * r)
    return first, second


@_equation("EQ-MVN-QUAD-002")
def _placed(position: float, end: float) -> tuple[float, float]:
    """Return ``t`` and ``end - t`` from ``log(t/(end - t))``, or from ``log t``.

    Args:
        position: The logarithm.
        end: End of the domain, or ``inf``.

    References:
        [EQ-MVN-QUAD-002]. No other equation is evaluated.

    """
    odds = math.exp(position)
    if end == math.inf:
        return odds, math.inf
    return end * (odds / (1.0 + odds)), end / (1.0 + odds)


@_equation("EQ-MVN-QUAD-002")
def _following(position: float, change: float, low: float, high: float) -> float:
    """Return the next logarithm of a search, inside of its bracket.

    Args:
        position: Logarithm at hand.
        change: What the iteration of Newton adds.
        low: Largest logarithm that is known to be too small.
        high: Smallest logarithm that is known to be too large.

    References:
        [EQ-MVN-QUAD-002]. No other equation is evaluated.

    """
    following = position + min(6.0, max(-6.0, change))
    if low < following < high:
        return following
    return 0.5 * (low + high)


@_equation("EQ-MVN-QUAD-002")
@_source("REF-IMHOF-1961", where=None, relation="background")
def _saddle_above(parts: Sequence[Part], excess: float) -> tuple[float, float]:
    """Solve ``K'(t) = E Q + excess``.

    The unknown is ``log(t/(end - t))`` and the equation is taken in logarithms. Both
    sides are then nearly straight lines for small and for large values, where the
    iteration of Newton converges at once.

    Args:
        parts: Parts of the form.
        excess: Distance of the point from the mean, not negative.

    Returns:
        The solution and its distance to the end of the domain, or ``inf``.

    References:
        [EQ-MVN-QUAD-002]. No other equation is evaluated.

    """
    top = max(w for w, _, _ in parts)
    end = 0.5 / top if top > 0.0 else math.inf
    if excess == 0.0:
        return 0.0, end
    goal = math.log(excess)
    position = goal - math.log(slopes(parts, 0.0, end)[1])
    if end < math.inf:
        position -= math.log(end)
    low, high = -math.inf, math.inf
    for _ in range(300):
        t, left = _placed(position, end)
        first, second = slopes(parts, t, left)
        miss = math.log(first) - goal
        if miss < 0.0:
            low = position
        else:
            high = position
        rate = t / (1.0 + t / left) if left < math.inf else t
        change = miss * first / (second * rate)
        if abs(change) <= 1e-9:
            return _placed(position - change, end)
        position = _following(position, -change, low, high)
    raise ArithmeticError("the saddle point of a quadratic form was not found")


@_equation("EQ-MVN-QUAD-002")
def _saddle_beside_the_vertex(
    parts: Sequence[Part], aside: float
) -> tuple[float, float, float, float]:
    """Solve ``K'(t) = vertex + aside`` for a point close to the vertex.

    ``K'(t) - vertex`` is ``sum [n w r + G r^2/(4 w)]`` over the weights and ``G t``
    over the normal parts. The terms of each sign are positive and monotone, so the
    equation is solved for the logarithms of the two sums, and nothing is lost however
    small the distance is. With negative weights only, the vertex is the end of the
    support.

    Args:
        parts: Parts of the form, one of them with a negative weight.
        aside: The point minus the vertex. It is negative if there is neither a positive
            weight nor a normal part.

    Returns:
        The solution ``t``, its distance to the end of the domain or ``inf``, what is
        left of the equation, ``vertex + aside - K'(t)``, and ``t^2 K''(t)``, which
        stays in the range of floats where ``t`` is very large.

    Raises:
        ArithmeticError: If the search does not end.

    References:
        [EQ-MVN-QUAD-002]. No other equation is evaluated.

    """
    top = max(w for w, _, _ in parts)
    end = 0.5 / top if top > 0.0 else math.inf
    start = 0.5 * math.fsum(n for w, n, _ in parts if w < 0.0)
    start /= abs(aside) + math.fsum(n * w for w, n, _ in parts if w > 0.0)
    position = math.log(start)
    if end < math.inf:
        position = math.log(start / end) if start < 0.5 * end else 0.0
    low, high = -math.inf, math.inf
    for _ in range(300):
        t, left = _placed(position, end)
        rising, falling = max(-aside, 0.0), max(aside, 0.0)
        up = down = 0.0
        for (w, n, g), r in zip(parts, _reciprocals(parts, t, left), strict=True):
            bend = (t * r) * (t * r) * (2.0 * n * w * w + g * r)
            if w < 0.0:
                falling -= r * (n * w + 0.25 * g * r / w)
                down += bend
            else:
                rising += r * (n * w + 0.25 * g * r / w) if w else g * t
                up += bend
        miss = math.log(rising) - math.log(falling)
        if miss < 0.0:
            low = position
        else:
            high = position
        share = 1.0 / (1.0 + t / left)
        change = -miss * t / ((up / rising + down / falling) * share)
        if abs(change) <= 1e-9:
            # Exact to second order: K' moves with the slope K''.
            rest = falling - rising - (up + down) * share * change / t
            return *_placed(position + change, end), rest, up + down
        position = _following(position, change, low, high)
    raise ArithmeticError("the saddle point of a quadratic form was not found")


class _Path(NamedTuple):
    """The hyperbola ``t = saddle + lean (sqrt(bend^2 + y^2) - bend) + i y``.

    With ``y = size sinh v`` the points of the midpoint rule lie closer together near
    the saddle point. ``bend`` is the distance to the nearest singularity on the side to
    which the path leans, and ``inf`` for a vertical line.

    References:
        [EQ-MVN-QUAD-003]. No equation is evaluated.

    """

    saddle: float
    size: float
    lean: float
    bend: float

    @_equation("EQ-MVN-QUAD-003")
    def point(self, v: float) -> tuple[complex, complex]:
        """Return the distance from the saddle point and its derivative over ``i``.

        References:
            [EQ-MVN-QUAD-003]. No other equation is evaluated.

        """
        height, speed = self.size * math.sinh(v), self.size * math.cosh(v)
        if self.bend == math.inf:
            return complex(0.0, height), complex(speed, 0.0)
        radius = math.hypot(self.bend, height)
        aside = self.lean * height * (height / (radius + self.bend))
        return complex(aside, height), speed * complex(
            1.0, -self.lean * height / radius
        )

    @_equation("EQ-MVN-QUAD-003")
    def pole(self) -> float:
        """Return ``eta`` where the path, continued to ``v = i eta``, meets zero.

        It is ``inf`` if there is none in reach of the strip around the path.

        References:
            [EQ-MVN-QUAD-003]. No other equation is evaluated.

        """
        height = self.saddle
        if self.bend < math.inf:
            square = self.lean * self.lean
            half = self.lean * self.bend + square * height
            root = half * half - (1.0 + square) * square * height * height
            if root < 0.0:
                return math.inf
            height -= (
                square * height * height / (half + math.copysign(math.sqrt(root), half))
            )
        sine = height / self.size
        return math.asin(sine) if -1.0 < sine < 1.0 else math.inf


@_equation("EQ-MVN-QUAD-003")
@_source("REF-WEIDEMAN-TREFETHEN-2007", where=None, relation="background")
def _path(
    rate: Callable[[complex], complex],
    saddle: float,
    size: float,
    lean: float,
    right: float,
    left: float,
) -> _Path:
    """Return the path that leans to the side where the integrand decreases.

    With weights of one sign that is the side of their singularities. With both signs it
    depends on the point, and the integrand is compared.

    Args:
        rate: Exponent of the integrand at a distance from the saddle point.
        saddle: Saddle point.
        size: Scale of the path.
        lean: Slope of the path far from the saddle point.
        right: Distance to the nearest singularity on the right, or ``inf``.
        left: The same on the left.

    References:
        [EQ-MVN-QUAD-003]. No other equation is evaluated.

    """
    if left == math.inf:
        return _Path(saddle, size, lean, right)
    if right == math.inf:
        return _Path(saddle, size, -lean, left)
    ways = (
        _Path(saddle, size, lean, right),
        _Path(saddle, size, -lean, left),
    )
    heights = [0.0, 0.0]
    for v in _LOOKOUTS:
        heights = [rate(path.point(v)[0]).real for path in ways]
        if min(heights) < -40.0:
            break
    return ways[int(heights[1] < heights[0])]


@_equation("EQ-MVN-QUAD-002")
@_equation("EQ-MVN-QUAD-003")
@_source("REF-RICE-1980", where=None, relation="background")
@_source(
    "REF-TREFETHEN-WEIDEMAN-2014",
    where="Section 5, Theorem 5.1, Eq. (5.6)",
    review="locator_checked",
    relation="background",
    note="Error of the trapezoidal rule for a function that is analytic in a strip.",
)
def upper_tail(
    parts: Sequence[Part],
    excess: float,
    aside: float = -math.inf,
    *,
    density: bool = False,
) -> Tail:
    """Return ``P(Q > x)`` for a point that is not below the mean.

    Args:
        parts: Parts of the form, none of them zero. The largest weight or root of a
            squared slope should be close to one; weights below ``1e-150`` can end in
            an ``OverflowError``.
        excess: ``x - E Q``, not negative, formed by the caller without cancellation.
        aside: ``x`` minus the vertex, the value of the form without its normal parts
            where its gradient vanishes, or ``-inf`` if there is none. With negative
            weights only and no normal part the vertex is the end of the support, and
            ``aside`` must be negative.
        density: Whether the density is needed. It can take more points.

    Returns:
        The tail. Its density factor is ``nan`` if it was not asked for.

    Raises:
        ArithmeticError: If the sums do not settle, for instance for a density that is
            not bounded.

    Equation:
        [EQ-MVN-QUAD-002], [EQ-MVN-QUAD-003].

    References:
        [REF-RICE-1980], [REF-TREFETHEN-WEIDEMAN-2014, Theorem 5.1].

    """
    if abs(aside) < 0.5 * excess or (aside < 0.0 and -aside < excess):
        saddle, right, miss, curvature = _saddle_beside_the_vertex(parts, aside)
        width = saddle / math.sqrt(curvature)
    else:
        saddle, right = _saddle_above(parts, excess)
        first, second = slopes(parts, saddle, right)
        miss = excess - first
        width = 1.0 / math.sqrt(second)
    exponent = -saddle * miss
    terms = []
    for (w, n, g), r in zip(parts, _reciprocals(parts, saddle, right), strict=True):
        u = 2.0 * w * saddle * r
        change = log1pmx(u) if u > -0.5 else math.log(r) - u
        exponent += 0.5 * n * change - 0.5 * g * (saddle * r) ** 2
        terms.append((2.0 * w * r, 0.5 * n, 0.5 * g * r * r * r))
    low = min(w for w, _, _ in parts)
    left = saddle - 0.5 / low if low < 0.0 else math.inf
    size = min(_WIDTH * width, right, left)

    # Far from the saddle point only the distance to the vertex remains of the linear
    # terms. It may be zero, so there it must not come from their difference.
    curved = [abs(scale) for scale, _, _ in terms if scale]
    far = 1.0 / min(curved) if curved and aside > -math.inf else math.inf
    pull = aside - saddle * math.fsum(g for w, _, g in parts if not w)

    @_equation("EQ-MVN-QUAD-002")
    def rate(d: complex) -> complex:
        """Return the exponent at a distance ``d`` from the saddle point.

        References:
            [EQ-MVN-QUAD-002]. No other equation is evaluated.

        """
        if abs(d) > far:
            total = -d * pull
            for scale, half, bend in terms:
                if scale:
                    rest = 1.0 - scale * d
                    total -= half * cmath.log(rest)
                    total += bend * d / (scale * rest)
                else:
                    total += bend * d * d
            return total
        total = -d * miss
        for scale, half, bend in terms:
            z = scale * d
            total -= half * _complex_rest(z)
            if bend:
                total += bend * d * d / (1.0 - z)
        return total

    normal = any(
        bend * size * size > 1e-3 and abs(scale) * size < 0.1
        for scale, _, bend in terms
    )
    path = _path(rate, saddle, size, _LEANS[normal], right, left)
    pole = path.pole()
    tails: list[float] = []
    heights: list[float] = []
    step = _FIRST_STEP
    before = (math.nan, math.nan)
    for level in range(_LEVELS):
        _add_points(tails, heights, rate, path, step, level, density)
        share = 0.0
        if pole < _STRIP:
            share = 1.0 / (1.0 + math.exp(min(700.0, 2.0 * math.pi * pole / step)))
        factor = math.fsum(tails) * step / math.pi
        height = math.fsum(heights) * step / math.pi
        value = factor + (share * math.exp(-exponent) if share else 0.0)
        settled = abs(value - before[0]) <= _AGREEMENT * abs(value)
        if density:
            settled = settled and abs(height - before[1]) <= _AGREEMENT * abs(height)
        if settled:
            break
        before = value, height
        step /= 3.0
    else:
        raise ArithmeticError("the integral for a quadratic form did not settle")
    if not density:
        height = math.nan
    return Tail(exponent, value, height, len(tails))


@_equation("EQ-MVN-QUAD-003")
@_source("REF-WEIDEMAN-TREFETHEN-2007", where=None, relation="background")
def _add_points(
    tails: list[float],
    heights: list[float],
    rate: Callable[[complex], complex],
    path: _Path,
    step: float,
    level: int,
    density: bool,
) -> None:
    """Add the points of the midpoint rule that a coarser one did not have.

    Args:
        tails: Values of the integrand of the probability so far.
        heights: Values of the integrand of the density so far.
        rate: Exponent of the integrand at a distance from the saddle point.
        path: Path of the integral.
        step: Distance of the points in the parameter of the path.
        level: How often the first step was divided by three.
        density: Whether the density decides about the last point too.

    Raises:
        ArithmeticError: If the integrand does not vanish along the path.

    References:
        [EQ-MVN-QUAD-003], [REF-WEIDEMAN-TREFETHEN-2007].

    """
    index = quiet = 0
    whole, total = math.fsum(tails), math.fsum(heights)
    while quiet < 3:
        if level and index % 3 == 1:
            index += 1
            continue
        v = (index + 0.5) * step
        if v > _LAST_PARAMETER:
            raise ArithmeticError("the integrand of a quadratic form does not vanish")
        d, speed = path.point(v)
        exponent = rate(d)
        tail = height = 0.0
        if exponent.real > -745.0:
            weight = cmath.exp(exponent) * speed
            tail, height = (weight / (path.saddle + d)).real, weight.real
        tails.append(tail)
        heights.append(height)
        whole += tail
        total += height
        small = abs(tail) <= 1e-19 * abs(whole)
        if density:
            small = small and abs(height) <= 1e-19 * abs(total)
        quiet = quiet + 1 if small else 0
        index += 1
