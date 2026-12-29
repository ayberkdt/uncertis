"""Measure the errors of special functions and laws against ball arithmetic (ADR-0724).

Usage (from the repository root; needs ``python-flint``, which holds the library Arb)::

    python tools/special_function_errors.py --points 100000 --out errors.json
    python tools/special_function_errors.py --only beta --points 5000
    python tools/special_function_errors.py --page errors.json

Every reference is a ball: a number with a bound that is proved to hold the exact value.
Its precision is raised until the radius is below ``1e-22`` of the value. The arguments
of the library function are doubles, and the reference is formed for these doubles.

The error of a value is counted in units of ``2^-53`` of the exact one. A second number
divides it by ``1 + c``, where ``c`` is the condition number at this point: the relative
change of the value for a relative change of the argument. A value with an error of
``k (1 + c)`` units is within ``k`` units of the exact value for an argument that
differs from the given one by ``k`` units. Near a root and far out in a tail ``c`` is
large, and an argument that was itself rounded has an error of this size already.

``--page`` writes the table of the results into the document that explains them.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "research" / "computing-core" / "special-functions.md"
BEGIN, END = "<!-- table: begin -->\n", "<!-- table: end -->\n"
UNIT = 2.0**-53
#: Bytes that the process may use: some references ask for far more than there is.
MEMORY = 2_000 << 20
PRECISIONS = (128, 256, 512)
#: Below this size of a point or a shape the library forms some exponents in doubles.
SMALL = 1e-280
#: The relative step of the difference that gives the condition number
STEP = 2.0**-40

Stream = random.Random
Ball = Any
Drawn = tuple[str, tuple[float, ...]] | None


@dataclass(frozen=True, slots=True)
class Function:
    """A function with its references.

    Args:
        name: Name in the table.
        draw: Draws a region and arguments; the first argument is the point.
        value: The function of the library.
        reference: The same for a ball in place of the point.
        plain: The largest error in units that the documents allow, or infinity.
        limit: The same for the error divided by ``1 + condition``.
        solves: Whether the value is a quantile. Then ``reference`` returns the exact
            quantile near the value and the condition number.
        floor: Errors are divided by this number where the value is smaller. It is one
            for an entropy, a skewness and an excess kurtosis, whose zeros mean nothing.
        exponential: Whether the value is ``exp`` of a number that is formed in doubles.
            One unit of a logarithm of 400 is 400 units of the value, so ``c`` is then
            at least the size of the logarithm. For a quantile the logarithm of the
            probability counts in the same way.

    """

    name: str
    draw: Callable[[Stream], Drawn]
    value: Callable[..., float]
    reference: Callable[..., Any]
    plain: float
    limit: float
    solves: bool = False
    floor: float = 0.0
    exponential: bool = False


@dataclass(slots=True)
class Found:
    """The errors in one region."""

    points: int = 0
    without: int = 0
    total: float = 0.0
    largest: float = 0.0
    conditioned: float = 0.0
    at: tuple[float, ...] = ()
    exact: str = ""
    hardest: tuple[float, ...] = field(default=())
    exact_there: str = ""
    condition_there: float = 0.0


# -- Drawing arguments -----------------------------------------------------------------


def power(stream: Stream, low: float, high: float) -> float:
    """Return a power of ten with an exponent between two numbers."""
    return float(10.0 ** stream.uniform(low, high))


def shape(stream: Stream, most: float = 5.0) -> float:
    """Return a shape: a common one, one of any moderate size, or a far one."""
    kind = stream.random()
    if kind < 0.4:
        return power(stream, -3.0, 3.0)
    if kind < 0.75:
        return power(stream, -1.0, most)
    if kind < 0.85:
        return power(stream, -12.0, -1.0)
    if kind < 0.87:
        return power(stream, -275.0, -12.0)
    return stream.choice((0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1e3))


def span(value: float, edges: Sequence[float]) -> str:
    """Return the name of the interval that holds a number."""
    for low, high in zip(edges, edges[1:], strict=False):
        if low <= value < high:
            return f"{low:g} to {high:g}"
    return f"from {edges[-1]:g}" if value >= edges[-1] else f"below {edges[0]:g}"


SHAPES = (0.0, 0.05, 1.0, 20.0, 1e3, 1e5, 1e10)


def near(stream: Stream, center: float, width: float) -> float:
    """Return a point near the middle of a law, or one at any distance from it."""
    kind = stream.random()
    if kind < 0.6:
        return center + stream.gauss(0.0, 3.0) * width
    if kind < 0.8:
        return center * power(stream, -1.0, 1.0)
    if kind < 0.95:
        return center * (1.0 + stream.uniform(-0.5, 0.5))
    return center * power(stream, -250.0, 0.0)


def gamma_point(stream: Stream) -> Drawn:
    """Return a point and the shape of a gamma law."""
    a = shape(stream, 12.0)
    x = near(stream, a, math.sqrt(a)) if stream.random() < 0.8 else power(stream, -6, 4)
    if not SMALL < x < 1e300 or a * math.log(x / a) + a - x < -650.0:
        return None
    return f"a {span(a, SHAPES)}, x {'<' if x < a else '>='} a", (x, a)


def exponent(x: float, rest: float, a: float, b: float) -> float:
    """Return about the logarithm of a tail of the beta law, or zero at an end."""
    first, second = x / (a / (a + b)), rest / (b / (a + b))
    return a * math.log(first) + b * math.log(second) if first * second > 0.0 else 0.0


def beta_point(stream: Stream) -> Drawn:
    """Return the smaller one of ``x`` and ``1 - x``, its side, and two shapes."""
    a, b = shape(stream, 12.0), shape(stream, 12.0)
    if min(a, b) > 100.0 and (max(a, b) > 1e6 or stream.random() < 0.8):
        return None  # a reference takes a twentieth of a second, or minutes
    mean = a / (a + b)
    x = near(stream, mean, math.sqrt(mean * b / (a + b) / (a + b + 1.0)))
    if stream.random() < 0.2:
        x = stream.random()
    side = 0.0
    if x > 0.5:
        x, side = 1.0 - x, 1.0
    if stream.random() < 0.05:
        x, side = 0.5 * power(stream, -250.0, 0.0), float(stream.randrange(2))
    one, other = (a, b) if side == 0.0 else (b, a)
    if not SMALL < x <= 0.5 or exponent(x, 1.0 - x, one, other) < -600.0:
        return None
    region = f"{span(min(a, b), SHAPES)}, {span(max(a, b), SHAPES)}"
    return region, (x, side, a, b)


def normal_point(stream: Stream) -> Drawn:
    """Return a point of the normal law."""
    kind = stream.random()
    z = stream.gauss(0.0, 3.0) if kind < 0.5 else stream.uniform(-37.0, 37.0)
    if kind > 0.8:
        z = stream.choice((-1.0, 1.0)) * power(stream, -12.0, 1.5)
    if z == 0.0 or z > 37.0:
        return None
    return f"z {'below' if z < 0.0 else 'above'} 0", (z,)


def positive(low: float, high: float, edges: Sequence[float]) -> Any:
    """Return a maker of positive numbers of any size."""

    def draw(stream: Stream) -> Drawn:
        """Return one number."""
        x = power(stream, low, high)
        if stream.random() < 0.4:
            x = stream.uniform(0.0, 20.0) or 1.0
        return f"x {span(x, edges)}", (x,)

    return draw


def polygamma_point(stream: Stream) -> Drawn:
    """Return a point and the order of a derivative."""
    order = stream.choice((2, 3, 4, 6, 10, 20))
    return f"order {order}", (power(stream, -3.0, 6.0), float(order))


def airy_point(stream: Stream) -> Drawn:
    """Return an argument from both sides of zero."""
    x = (
        stream.uniform(-60.0, 100.0)
        if stream.random() < 0.5
        else stream.gauss(0.0, 5.0)
    )
    return f"x {span(x, (-60.0, -5.0, 0.0, 5.0, 100.0))}", (x,)


def signed(low: float, high: float) -> Any:
    """Return a maker of numbers above minus one."""

    def draw(stream: Stream) -> Drawn:
        """Return one number."""
        t = stream.choice((-1.0, 1.0)) * power(stream, low, high)
        if t <= -1.0:
            return None
        return f"t {'below' if t < 0.0 else 'above'} 0", (t,)

    return draw


def student_point(stream: Stream) -> Drawn:
    """Return a point and the degrees of freedom."""
    v = shape(stream, 8.0)
    t = stream.gauss(0.0, 3.0) if stream.random() < 0.5 else power(stream, -3.0, 4.0)
    size = 0.5 * (v + 1.0) * math.log1p(t * t / v) if v > 1e-150 else 0.0
    if v < 1e-10 or t == 0.0 or size > 600.0:
        return None
    return f"degrees {span(v, SHAPES)}", (t, v)


def fisher_point(stream: Stream) -> Drawn:
    """Return a point and two numbers of degrees of freedom."""
    a, b = shape(stream, 5.0), shape(stream, 5.0)
    f = math.exp(stream.gauss(0.0, 1.0))
    if stream.random() < 0.4:
        f = power(stream, -6.0, 6.0)
    if min(a, b) < 1e-8 or (min(a, b) > 100.0 and stream.random() < 0.8):
        return None
    if exponent(a * f / (b + a * f), b / (b + a * f), a, b) < -1200.0:
        return None
    return f"{span(min(a, b), SHAPES)}, {span(max(a, b), SHAPES)}", (f, a, b)


def poisson_point(stream: Stream) -> Drawn:
    """Return a mean and a count."""
    mean = power(stream, -3.0, 6.0)
    k = max(0, int(mean + stream.gauss(0.0, 4.0) * math.sqrt(mean)))
    return f"mean {span(mean, (0.0, 1.0, 20.0, 1e3, 1e6))}", (mean, float(k))


def binomial_point(stream: Stream) -> Drawn:
    """Return a probability, a number of trials and a count."""
    n = int(power(stream, 0.0, 6.0))
    p = stream.random() if stream.random() < 0.5 else power(stream, -6.0, 0.0)
    if not 0.0 < p < 1.0:
        return None
    k = int(n * p + stream.gauss(0.0, 4.0) * math.sqrt(n * p * (1.0 - p)))
    k = min(max(k, 0), n - 1)
    return f"trials {span(n, (1.0, 20.0, 1e3, 1e6))}", (p, float(n), float(k))


def far_gamma(upper: bool) -> Any:
    """Return a maker of points near the middle of a gamma law and in one far tail."""

    def draw(stream: Stream) -> Drawn:
        """Return a point and a shape."""
        a, kind = shape(stream, 5.0), stream.random()
        x = near(stream, a, math.sqrt(a))
        if kind < 0.6 and upper:
            x = a * (1.0 + power(stream, -3.0, 3.0)) + power(stream, -3.0, 5.0)
        elif kind < 0.6:
            x = a * power(stream, -6.0 if kind < 0.4 else -250.0, 0.0)
        size = a * math.log(x / a) + a - x if x > SMALL else -math.inf
        if a < 1e-8 or x > 1e8 or size < (-600.0 if (x > a) != upper else -1e7):
            return None
        return f"a {span(a, SHAPES)}, {depth(size)}", (x, a)

    return draw


def far_beta(upper: bool) -> Any:
    """Return a maker of points near the middle of a beta law and in one far tail."""

    def draw(stream: Stream) -> Drawn:
        """Return a point and two shapes."""
        a, b = shape(stream, 5.0), shape(stream, 5.0)
        mean = a / (a + b)
        x = near(stream, mean, math.sqrt(mean * b / (a + b) / (a + b + 1.0)))
        if stream.random() < 0.3:
            x = stream.random()
        elif stream.random() < 0.3:
            x = power(stream, -200.0 if stream.random() < 0.3 else -5.0, 0.0)
        if min(a, b) < 1e-8 or min(a, b) > 100.0 or not SMALL < x < 1.0 - 1e-12:
            return None
        size = exponent(x, 1.0 - x, a, b)
        if size < (-600.0 if (x > mean) != upper else -1e7):
            return None
        region = f"{span(min(a, b), SHAPES)}, {span(max(a, b), SHAPES)}"
        return f"{region}, {depth(size)}", (x, a, b)

    return draw


def depth(size: float) -> str:
    """Return whether a tail with this logarithm is a normal double."""
    return "above 1e-308" if size > -708.0 else "below 1e-308"


def far_student(stream: Stream) -> Drawn:
    """Return a point of either sign and the degrees of freedom."""
    v = shape(stream, 8.0)
    t = stream.gauss(0.0, 5.0)
    if stream.random() < 0.5:
        t = power(stream, -3.0, 130.0 if stream.random() < 0.3 else 6.0)
    if v < 1e-6 or t == 0.0:
        return None
    size = -0.5 * (v + 1.0) * math.log1p(t * t / v)
    if size < (-600.0 if t < 0.0 else -1e7) or v / (v + t * t) < SMALL:
        return None
    return f"degrees {span(v, SHAPES)}, {depth(size)}", (t, v)


def exponent_point(low: float) -> Any:
    """Return a maker of exponents ``h`` above a bound, also of tiny ones."""

    def draw(stream: Stream) -> Drawn:
        """Return one exponent; its sign and size are the region."""
        kind = stream.random()
        h = stream.uniform(max(low, -0.5), 1.0)
        if kind < 0.4:
            h = stream.choice((-1.0, 1.0)) * power(stream, -30.0, -1.0)
        elif kind < 0.6:
            h = power(stream, -1.0, 1.7)
        if h == 0.0 or h <= low + 1e-9:
            return None
        return f"h {'below' if h < 0.0 else 'above'} 0, {size_of(h)}", (h,)

    return draw


def size_of(h: float) -> str:
    """Return whether a number is small, and so whether a series serves it."""
    return "up to 1/8" if abs(h) <= 0.125 else "beyond"


def shapes_of(most: float, *lowest: float) -> Any:
    """Return a maker of shapes above their bounds."""

    def draw(stream: Stream) -> Drawn:
        """Return the shapes."""
        found = tuple(low + shape(stream, most) for low in lowest)
        if min(found) < 1e-12:
            return None
        spread = ", ".join(span(value, SHAPES) for value in found)
        return spread, found

    return draw


def weibull_shape(stream: Stream) -> Drawn:
    """Return a shape between 1/50 and very large."""
    k = power(stream, -1.7, 2.0 if stream.random() < 0.7 else 30.0)
    return f"shape {span(k, (0.0, 1.0, 8.0, 1e4))}", (k,)


def interval(stream: Stream) -> Drawn:
    """Return the ends of a truncated normal law, also of a one-sided one."""
    lower = stream.gauss(0.0, 3.0)
    if stream.random() < 0.4:
        lower = stream.choice((-1.0, 1.0)) * power(stream, -3.0, 4.0)
    upper = lower + power(stream, -4.0, 1.5) if stream.random() < 0.7 else math.inf
    if lower == 0.0 or upper == 0.0 or not lower < upper or upper < -1e4:
        return None
    side = "in one tail" if lower > 0.0 or upper < 0.0 else "around the middle"
    return f"{side}, {'one end' if upper == math.inf else 'two ends'}", (lower, upper)


def triangle(stream: Stream) -> Drawn:
    """Return a point on a triangular law on the unit interval, and its mode."""
    mode = stream.choice((0.0, 1.0, stream.random(), power(stream, -12.0, 0.0)))
    x = stream.random() if stream.random() < 0.5 else power(stream, -14.0, 0.0)
    if not 0.0 < x < 1.0 or x == mode:
        return None
    where = {0.0: "at 0", 1.0: "at 1"}.get(mode, "between")
    return f"mode {where}", (x, mode)


#: Edges of the noncentralities in the table
SHIFTS = (0.0, 1.0, 100.0)


def shift_of(stream: Stream) -> float:
    """Return a noncentrality; the mixture that serves as reference limits it."""
    return power(stream, -6.0, 3.3) if stream.random() < 0.8 else 0.0


def shifted_square(stream: Stream) -> Drawn:
    """Return a point, degrees of freedom and noncentrality of a chi-square law."""
    n = float(stream.randint(1, 9)) if stream.random() < 0.5 else power(stream, -1, 6)
    shift = shift_of(stream)
    mean, spread = n + shift, math.sqrt(2.0 * (n + 2.0 * shift))
    x = mean + stream.uniform(-20.0, 30.0) * spread
    if stream.random() < 0.2:
        x = mean * power(stream, -12.0, 0.0)
    if x <= 0.0:
        return None
    side = "below" if x < mean else "above"
    return f"{side} the mean, shift {span(shift, SHIFTS)}", (x, n, shift)


def shifted_ratio(stream: Stream) -> Drawn:
    """Return a point, degrees of freedom and noncentrality of an F law."""
    a, b = power(stream, -0.3, 3.0), power(stream, -0.3, 3.0)
    if stream.random() < 0.5:
        a, b = float(stream.randint(1, 30)), float(stream.randint(1, 200))
    shift = shift_of(stream)
    x = (1.0 + shift / a) * math.exp(stream.gauss(0.0, 1.5))
    if stream.random() < 0.2:
        x = power(stream, -20.0, 60.0)
    return f"shift {span(shift, SHIFTS)}", (x, a, b, shift)


def exponentials(stream: Stream) -> Drawn:
    """Return a point and the weights of a sum of exponential variables."""
    signs = stream.choice(((1.0,), (1.0, -1.0)))
    count = stream.randint(2, 6)
    weights = [stream.choice(signs) * power(stream, -2, 1) for _ in range(count)]
    spread = math.sqrt(sum(4.0 * w * w for w in weights))
    x = 2.0 * sum(weights) + stream.uniform(-10.0, 30.0) * spread
    if stream.random() < 0.3:
        x = stream.choice((-1.0, 1.0)) * spread * power(stream, -9.0, 0.0)
    if min(weights) > 0.0 >= x:
        return None
    return f"weights of {'one sign' if min(weights) > 0.0 else 'both signs'}", (
        x,
        *weights,
    )


def with_normal(stream: Stream) -> Drawn:
    """Return a point, the weight of an exponential part and a normal scale."""
    w, scale = power(stream, -2.0, 1.0), power(stream, -3.0, 2.0)
    x = 2.0 * w + stream.uniform(-15.0, 30.0) * math.hypot(2.0 * w, scale)
    return f"scale {'below' if scale < 2.0 * w else 'above'} 2 w", (x, w, scale)


def shifted_share(stream: Stream) -> Drawn:
    """Return a probability, degrees of freedom and a noncentrality."""
    n, shift = float(stream.randint(1, 30)), power(stream, -3.0, 3.0)
    return f"shift {span(shift, SHIFTS)}", (probability(stream), n, shift)


def probability(stream: Stream) -> float:
    """Return a probability from the middle or from a tail."""
    kind = stream.random()
    if kind < 0.4:
        return stream.random() or 0.5
    return power(stream, -12.0, -0.3) if kind < 0.8 else power(stream, -200.0, -3.0)


def one_shape(stream: Stream) -> Drawn:
    """Return a probability and a shape."""
    a = shape(stream, 5.0)
    return (f"shape {span(a, SHAPES)}", (probability(stream), a)) if a > 1e-3 else None


def two_shapes(stream: Stream) -> Drawn:
    """Return a probability and two shapes."""
    a, b = shape(stream, 5.0), shape(stream, 5.0)
    if min(a, b) < 1e-3 or max(a, b) > 1e4 or min(a, b) > 100.0:
        return None
    region = f"{span(min(a, b), SHAPES)}, {span(max(a, b), SHAPES)}"
    return region, (probability(stream), a, b)


# -- References ------------------------------------------------------------------------


def upper_gamma(x: Ball, a: float) -> Ball:
    """Return ``Q(a, x)``."""
    return x.gamma_upper(arb(a), regularized=1)


def lower_gamma(x: Ball, a: float) -> Ball:
    """Return ``P(a, x)``, for a small ``x`` from a sum of positive terms."""
    point = float(x.mid())
    if point > 0.5 * a and max(point, a) > 1.0:
        return 1 - upper_gamma(x, a)
    return gamma_series(x, arb(a))


def gamma_series(x: Ball, a: Ball) -> Ball:
    """Return ``P(a, x)`` as a sum of positive terms, for ``x`` below ``a``."""
    term = total = arb(1)
    n = 0
    while float(term.mid()) >= float(total.mid()) * 2.0 ** (10 - ctx.prec):
        n += 1
        term = term * x / (a + n)
        total += term
    # From here on the terms fall faster than a geometric sequence.
    ratio = x / (a + n + 1)
    total += arb(0, float((term * ratio / (1 - ratio)).upper()))
    return total * (a * x.log() - x - (a + 1).lgamma()).exp()


def gamma_steps(x: Ball, a: Ball) -> Ball:
    """Return ``Q(a, x)`` as a sum of positive terms, for ``x`` above ``a``.

    ``Q(a, x) = Q(a - 1, x) + x^(a - 1) exp(-x)/Gamma(a)`` lowers the shape. The part
    that is left is below ``x^(b - 1) exp(-x)/(Gamma(b) (1 - (b - 1)/x))`` for a shape
    ``b`` above one, because the integrand falls at least at the rate ``1 - (b - 1)/x``.
    """
    if float(a.mid()) <= 1.0:
        return x.gamma_upper(a, regularized=1)
    term = ((a - 1) * x.log() - x - a.lgamma()).exp()
    total = arb(0)
    while float(a.mid()) > 2.0:
        total += term
        a = a - 1
        term = term * a / x
        left = term / (1 - (a - 1) / x)
        if float((left / total).upper()) < 2.0 ** (10 - ctx.prec):
            return total + arb(0, float(left.upper()))
    return total + x.gamma_upper(a, regularized=1)


def beta_ratio(y: Ball, rest: Ball, a: Ball, b: Ball) -> Ball:
    """Return ``I_y(a, b)`` for ``y + rest = 1``.

    For a point near one the smaller complement gives the value at once, unless the
    value is so small that the difference from one has lost its digits.
    """
    if float(y.mid()) > 0.5:
        value = 1 - rest.beta_lower(b, a, regularized=1)
        if value.is_finite() and float(value.rad()) < 1e-23 * abs(float(value.mid())):
            return value
    return y.beta_lower(a, b, regularized=1)


def lower_beta(x: Ball, side: float, a: float, b: float) -> Ball:
    """Return ``I_x(a, b)``, or ``I_(1 - x)(a, b)`` for the other side."""
    y, rest = (x, 1 - x) if side == 0.0 else (1 - x, x)
    return beta_ratio(y, rest, arb(a), arb(b))


def sorted_shapes(side: float, a: float, b: float) -> tuple[float, float]:
    """Return the shapes of the law of the smaller complement."""
    return (a, b) if side == 0.0 else (b, a)


def normal_sf(z: Ball) -> Ball:
    """Return the upper tail of the normal law."""
    return (z / arb(2).sqrt()).erfc() / 2


def stirling_rest(a: Ball) -> Ball:
    """Return the remainder of the formula of Stirling."""
    constant = (2 * arb.pi()).log() / 2
    return a.lgamma() - (a - arb(1) / 2) * a.log() + a - constant


def polygamma_value(x: Ball, order: float) -> Ball:
    """Return a derivative of the digamma function."""
    n = int(order)
    value = arb(n + 1).zeta(x) * arb(n).fac()
    return value if n % 2 else -value


def student_sf(t: Ball, v: float) -> Ball:
    """Return the upper tail of a Student law for a point of either sign."""
    whole = arb(v) + t * t
    tail = beta_ratio(arb(v) / whole, t * t / whole, arb(v) / 2, arb(1) / 2) / 2
    return tail if float(t.mid()) > 0.0 else 1 - tail


def fisher_sf(f: Ball, a: float, b: float) -> Ball:
    """Return the upper tail of a Fisher law."""
    first, second = arb(a) * f, arb(b)
    whole = first + second
    return beta_ratio(second / whole, first / whole, arb(b) / 2, arb(a) / 2)


def poisson_cdf(mean: Ball, k: float) -> Ball:
    """Return the probability of at most ``k`` events."""
    return mean.gamma_upper(arb(k) + 1, regularized=1)


def binomial_cdf(p: Ball, n: float, k: float) -> Ball:
    """Return the probability of at most ``k`` successes."""
    return beta_ratio(1 - p, p, arb(n) - arb(k), arb(k) + 1)


def gamma_density(x: Ball, a: float) -> Ball:
    """Return the density of a gamma law."""
    return ((arb(a) - 1) * x.log() - x - arb(a).lgamma()).exp()


def beta_density(x: Ball, a: float, b: float) -> Ball:
    """Return the density of a beta law."""
    first, second = arb(a), arb(b)
    shapes = (first + second).lgamma() - first.lgamma() - second.lgamma()
    return ((first - 1) * x.log() + (second - 1) * (1 - x).log() + shapes).exp()


def student_density(t: Ball, v: float) -> Ball:
    """Return the density of a Student law."""
    n = arb(v)
    size = ((n + 1) / 2).lgamma() - (n / 2).lgamma()
    size -= (n + 1) / 2 * (1 + t * t / n).log()
    return size.exp() / (n * arb.pi()).sqrt()


def fisher_density(f: Ball, a: float, b: float) -> Ball:
    """Return the density of a Fisher law."""
    y = arb(a) * f / (arb(b) + arb(a) * f)
    return beta_density(y, 0.5 * a, 0.5 * b) * y * (1 - y) / f


def powers(h: Ball) -> tuple[Ball, Ball, Ball, Ball]:
    """Return the moments of ``(Y^h - 1)/h`` for a standard exponential ``Y``.

    They are the mean, the standard deviation, the skewness and the excess kurtosis.
    """
    g = [(1 + j * h).gamma() for j in range(1, 5)]
    mean, second = g[0], g[1] - g[0] ** 2
    third = g[2] - 3 * g[0] * g[1] + 2 * g[0] ** 3
    fourth = g[3] - 4 * g[0] * g[2] + 6 * g[0] ** 2 * g[1] - 3 * g[0] ** 4
    sign = 1 if float(h.mid()) > 0.0 else -1
    spread = second.sqrt()
    return (
        (mean - 1) / h,
        spread / abs(h),
        sign * third / spread**3,
        fourth / second**2 - 3,
    )


def beta_shape(a: Ball, b: Ball) -> tuple[Ball, Ball]:
    """Return the skewness and the excess kurtosis of a beta law."""
    total = a + b
    skewness = 2 * (b - a) * (total + 1).sqrt() / ((total + 2) * (a * b).sqrt())
    lead = 6 * ((a - b) ** 2 * (total + 1) - a * b * (total + 2))
    return skewness, lead / (a * b * (total + 2) * (total + 3))


def beta_entropy(a: Ball, b: Ball) -> Ball:
    """Return the entropy of a beta law."""
    total = a + b
    value = a.lgamma() + b.lgamma() - total.lgamma() + (total - 2) * total.digamma()
    return value - (a - 1) * a.digamma() - (b - 1) * b.digamma()


def fisher_entropy(a: Ball, b: float) -> Ball:
    """Return the entropy of a Fisher law from the expectations of two logarithms."""
    p, q = a / 2, arb(b) / 2
    total = p + q
    value = p.lgamma() + q.lgamma() - total.lgamma() - p * (p / q).log()
    value -= (p - 1) * ((q / p).log() + p.digamma() - q.digamma())
    return value + total * (total.digamma() - q.digamma())


def student_entropy(v: Ball) -> Ball:
    """Return the entropy of a Student law."""
    h, half = v / 2, arb(1) / 2
    value = (h + half) * ((h + half).digamma() - h.digamma())
    return value + v.log() / 2 + h.lgamma() + half.lgamma() - (h + half).lgamma()


def truncated(lower: Ball, upper: float) -> tuple[Ball, Ball, Ball, Ball, Ball]:
    """Return mean, deviation, skewness, excess kurtosis and entropy."""
    ends = [(lower, 1)] + ([(arb(upper), -1)] if math.isfinite(upper) else [])
    root = (2 * arb.pi()).sqrt()
    heights = [(z, sign * (-z * z / 2).exp() / root) for z, sign in ends]
    if float(lower.mid()) > 0.0:
        mass = normal_sf(lower) - (normal_sf(arb(upper)) if len(ends) > 1 else 0)
    else:
        mass = normal_sf(-arb(upper)) if len(ends) > 1 else arb(1)
        mass -= normal_sf(-lower)
    raw = [arb(0), arb(1)]  # the moments of the orders -1 and 0
    for k in range(1, 5):
        edge = sum((z ** (k - 1) * height for z, height in heights), arb(0)) / mass
        raw.append((k - 1) * raw[k - 1] + edge)
    m1, m2, m3, m4 = raw[2:]
    second = m2 - m1**2
    third = m3 - 3 * m1 * m2 + 2 * m1**3
    fourth = m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4
    entropy = (mass * root).log() + m2 / 2
    return (
        m1,
        second.sqrt(),
        third / second.sqrt() ** 3,
        fourth / second**2 - 3,
        entropy,
    )


def triangular_cdf(x: Ball, mode: float) -> Ball:
    """Return the distribution function of a triangular law on ``[0, 1]``."""
    if float(x.mid()) < mode:
        return x * x / arb(mode)
    return 1 - (1 - x) ** 2 / (1 - arb(mode))


def rising_mixture(shift: float, term: Ball, rise: Ball, ratio: Any) -> Ball:
    """Return the mean over a Poisson law of a sequence that rises to one.

    Args:
        shift: Twice the mean of the Poisson law, a noncentrality.
        term: The sequence at zero.
        rise: What it has more at one than at zero.
        ratio: Function that returns the rise after ``j + 1`` over that after ``j``.

    """
    mean = arb(shift) / 2
    mass, total = (-mean).exp(), arb(0)
    for j in range(100_000):
        total += mass * term
        term, rise = term + rise, rise * ratio(j)
        mass = mass * mean / (j + 1)
        if j + 2 > shift:
            # The masses to come fall faster than a geometric sequence.
            left = mass / (1 - mean / (j + 2))
            if float((left / total).upper()) < 1e-26:
                return total + arb(0, float(left.upper()))
    return arb("nan")


def square_tail(x: Ball, n: float, shift: float, *, above: bool) -> Ball:
    """Return a tail of a noncentral chi-square law."""
    y, a, mean = x / 2, arb(n) / 2, arb(shift) / 2
    if above:
        rise = (a * y.log() - y - (a + 1).lgamma()).exp()
        low = float(y.mid()) < float(a.mid())
        first = 1 - gamma_series(y, a) if low else gamma_steps(y, a)
        return rising_mixture(shift, first, rise, lambda j: y / (a + j + 1))
    # P(a + j, y) falls with j. From the last term on every other one is a sum.
    count = int(shift / 2 + 12 * math.sqrt(shift / 2 + 1) + 60) if shift else 0
    masses = [(-mean).exp()]
    for j in range(count + 1):
        masses.append(masses[-1] * mean / (j + 1))
    term = gamma_series(y, a + count)
    top = term * masses.pop() / (1 - mean / (count + 2))
    fall = ((a + count) * y.log() - y - (a + count + 1).lgamma()).exp()
    total = masses[count] * term
    for j in range(count - 1, -1, -1):
        fall = fall * (a + j + 1) / y
        term = term + fall
        total += masses[j] * term
    return total + arb(0, float(top.upper()))


def square_side(x: Ball, n: float, shift: float) -> Ball:
    """Return the tail on the side of the mean where the point lies."""
    return square_tail(x, n, shift, above=float(x.mid()) > n + shift)


def square_density(x: Ball, n: float, shift: float) -> Ball:
    """Return the density of a noncentral chi-square law."""
    y, a, mean = x / 2, arb(n) / 2, arb(shift) / 2
    level = (a - 1) * y.log() - y - a.lgamma() - mean
    return level.exp() / 2 * (mean * y).hypgeom_0f1(a)


def ratio_tail(x: Ball, a: float, b: float, shift: float) -> Ball:
    """Return the upper tail of a noncentral F law."""
    p, q = arb(a) / 2, arb(b) / 2
    y, rest = p * x / (p * x + q), q / (p * x + q)
    rise = q * rest.log() + p * y.log() - q.lgamma()
    rise = (rise + (p + q).lgamma() - (p + 1).lgamma()).exp()
    first = rest.beta_lower(q, p, regularized=1)
    return rising_mixture(shift, first, rise, lambda j: y * (p + q + j) / (p + j + 1))


def exponential_side(x: Ball, *weights: float) -> Ball:
    """Return the tail of ``sum w_j chi2_2`` on the side of the mean of a point."""
    found = [arb(w) for w in weights]
    beyond = float(x.mid()) > 0.0
    total = arb(0)
    for j, w in enumerate(found):
        if (float(w) > 0.0) != beyond:
            continue
        share = arb(1)
        for k, v in enumerate(found):
            if k != j:
                share *= w / (w - v)
        total += share * (-x / (2 * w)).exp()
    above = float(x.mid()) >= 2.0 * sum(weights)
    return total if above == beyond else 1 - total


def normal_side(x: Ball, w: float, scale: float) -> Ball:
    """Return the tail of ``w chi2_2 + scale Z`` on the side of the mean of a point."""
    rate, s = 1 / (2 * arb(w)), arb(scale)
    above = normal_sf(x / s)
    above += (rate * rate * s * s / 2 - rate * x).exp() * normal_sf(rate * s - x / s)
    if float(x.mid()) >= 2.0 * w:
        return above
    return 1 - above


def logarithm(tail: Any) -> Any:
    """Return the reference for the logarithm of a tail."""
    return lambda x, *shapes: tail(x, *shapes).log()


def solved(tail: Any, density: Any, sign: int = 1) -> Any:
    """Return the exact quantile near a value, and its condition number.

    One step of Newton's method from the value is exact to the square of its error.
    """

    def reference(p: Ball, *shapes: float, found: float) -> tuple[Ball, float]:
        """Return the quantile and the condition number for one probability."""
        x = arb(found)
        slope = density(x, *shapes)
        condition = abs(float((p / (x * slope)).mid()))
        return x - sign * (tail(x, *shapes) - p) / slope, condition

    return reference


def student_tail(t: Ball, v: float) -> Ball:
    """Return the lower tail of a Student law."""
    return student_sf(-t, v)


def beta_tail(x: Ball, a: float, b: float) -> Ball:
    """Return the lower tail of a beta law."""
    return beta_ratio(x, 1 - x, arb(a), arb(b))


def fisher_tail(f: Ball, a: float, b: float) -> Ball:
    """Return the lower tail of a Fisher law."""
    first, second = arb(a) * f, arb(b)
    whole = first + second
    return beta_ratio(first / whole, second / whole, arb(a) / 2, arb(b) / 2)


# -- The functions ---------------------------------------------------------------------


def functions() -> tuple[Function, ...]:
    """Return all functions of the table."""
    sys.path.insert(0, str(ROOT / "src"))
    from uncertis.measurement.design.power.sample_size import noncentral_f_sf
    from uncertis.numerics.special import airy as waves
    from uncertis.numerics.special import polygamma as psi
    from uncertis.stats import distributions as d
    from uncertis.stats.distributions import _continuous as normal
    from uncertis.stats.distributions import _special as special
    from uncertis.stats.multivariate import NormalQuadraticForm

    def beta(x: float, side: float, a: float, b: float) -> float:
        """Return the incomplete beta function for one of two complements."""
        point, rest = (x, 1.0 - x) if side == 0.0 else (1.0 - x, x)
        return special.regularized_beta_pair(point, rest, a, b)

    def side(law: Any, x: float) -> float:
        """Return the tail of a law on the side of its mean where the point lies."""
        return law.side(x)[1].probability

    def square(n: float, shift: float) -> Any:
        """Return a noncentral chi-square law."""
        return NormalQuadraticForm((1.0,), (n,), (shift,))

    def cut(lower: float, upper: float) -> Any:
        """Return a truncated standard normal law."""
        end = upper if math.isfinite(upper) else None
        return d.TruncatedNormal(0.0, 1.0, lower, end)

    sizes = (0.0, 0.1, 1.0, 10.0, 100.0, 1e8)
    return (
        Function(
            "regularized_gamma_p",
            gamma_point,
            lambda x, a: special.regularized_gamma_p(a, x),
            lower_gamma,
            30.0,
            30.0,
        ),
        Function(
            "regularized_gamma_q",
            gamma_point,
            lambda x, a: special.regularized_gamma_q(a, x),
            upper_gamma,
            150.0,
            50.0,
        ),
        Function("regularized_beta", beta_point, beta, lower_beta, 120.0, 40.0),
        Function(
            "normal tail",
            normal_point,
            lambda z: normal.normal_tail(z, 0.0, 1.0, True),
            normal_sf,
            8.0,
            8.0,
        ),
        Function(
            "log of the normal tail",
            normal_point,
            normal.log_standard_normal_sf,
            lambda z: normal_sf(z).log(),
            8.0,
            8.0,
        ),
        Function(
            "digamma",
            positive(-8.0, 8.0, sizes),
            psi.digamma,
            lambda x: x.digamma(),
            math.inf,
            10.0,
        ),
        Function(
            "log_minus_digamma",
            positive(-8.0, 12.0, sizes),
            psi.log_minus_digamma,
            lambda x: x.log() - x.digamma(),
            30.0,
            30.0,
        ),
        Function(
            "trigamma",
            positive(-8.0, 8.0, sizes),
            psi.trigamma,
            lambda x: polygamma_value(x, 1.0),
            15.0,
            15.0,
        ),
        Function(
            "polygamma",
            polygamma_point,
            lambda x, order: psi.polygamma(int(order), x),
            polygamma_value,
            20.0,
            15.0,
        ),
        Function(
            "airy, value",
            airy_point,
            lambda x: waves.airy(x)[0],
            lambda x: x.airy()[0],
            math.inf,
            20.0,
        ),
        Function(
            "airy, slope",
            airy_point,
            lambda x: waves.airy(x)[1],
            lambda x: x.airy()[1],
            math.inf,
            20.0,
        ),
        Function(
            "stirling_error",
            positive(-6.0, 12.0, (0.0, 1.0, 15.0, 1e12)),
            special.stirling_error,
            stirling_rest,
            math.inf,
            math.inf,
        ),
        Function(
            "log1pmx",
            signed(-9.0, 1.0),
            special.log1pmx,
            lambda t: t.log1p() - t,
            6.0,
            6.0,
        ),
        Function(
            "StudentT.sf",
            student_point,
            lambda t, v: d.StudentT(v).sf(t),
            student_sf,
            math.inf,
            40.0,
        ),
        Function(
            "FisherF.sf",
            fisher_point,
            lambda f, a, b: d.FisherF(a, b).sf(f),
            fisher_sf,
            math.inf,
            40.0,
        ),
        Function(
            "Poisson.cdf",
            poisson_point,
            lambda mean, k: d.Poisson(mean).cdf(int(k)),
            poisson_cdf,
            math.inf,
            60.0,
        ),
        Function(
            "Binomial.cdf",
            binomial_point,
            lambda p, n, k: d.Binomial(int(n), p).cdf(int(k)),
            binomial_cdf,
            math.inf,
            60.0,
        ),
        Function(
            "Gamma.log_cdf",
            far_gamma(False),
            lambda x, a: d.Gamma(a, 1.0).log_cdf(x),
            logarithm(lower_gamma),
            math.inf,
            40.0,
        ),
        Function(
            "Gamma.log_sf",
            far_gamma(True),
            lambda x, a: d.Gamma(a, 1.0).log_sf(x),
            logarithm(upper_gamma),
            math.inf,
            40.0,
        ),
        Function(
            "Beta.log_cdf",
            far_beta(False),
            lambda x, a, b: d.Beta(a, b).log_cdf(x),
            logarithm(beta_tail),
            math.inf,
            40.0,
        ),
        Function(
            "Beta.log_sf",
            far_beta(True),
            lambda x, a, b: d.Beta(a, b).log_sf(x),
            logarithm(lambda x, a, b: beta_ratio(1 - x, x, arb(b), arb(a))),
            math.inf,
            40.0,
        ),
        Function(
            "StudentT.log_sf",
            far_student,
            lambda t, v: d.StudentT(v).log_sf(t),
            logarithm(student_sf),
            math.inf,
            40.0,
        ),
        Function(
            "Gamma.pdf",
            gamma_point,
            lambda x, a: d.Gamma(a, 1.0).pdf(x),
            gamma_density,
            math.inf,
            4000.0,
        ),
        Function(
            "Beta.pdf",
            beta_point,
            lambda x, side, a, b: d.Beta(*sorted_shapes(side, a, b)).pdf(x),
            lambda x, side, a, b: beta_density(x, *sorted_shapes(side, a, b)),
            math.inf,
            4000.0,
        ),
        Function(
            "StudentT.pdf",
            student_point,
            lambda t, v: d.StudentT(v).pdf(t),
            student_density,
            math.inf,
            4000.0,
        ),
        Function(
            "Gamma.quantile",
            one_shape,
            lambda p, a: d.Gamma(a, 1.0).quantile(p),
            solved(lower_gamma, gamma_density),
            math.inf,
            2000.0,
            solves=True,
        ),
        Function(
            "Beta.quantile",
            two_shapes,
            lambda p, a, b: d.Beta(a, b).quantile(p),
            solved(beta_tail, beta_density),
            math.inf,
            2000.0,
            solves=True,
        ),
        Function(
            "StudentT.quantile",
            one_shape,
            lambda p, v: d.StudentT(v).quantile(p),
            solved(student_tail, student_density),
            math.inf,
            2000.0,
            solves=True,
        ),
        Function(
            "FisherF.quantile",
            two_shapes,
            lambda p, a, b: d.FisherF(a, b).quantile(p),
            solved(fisher_tail, fisher_density),
            math.inf,
            2000.0,
            solves=True,
        ),
        Function(
            "Weibull.std",
            weibull_shape,
            lambda k: d.Weibull(k, 1.0).std,
            lambda k: powers(1 / k)[1] / k,
            math.inf,
            40.0,
        ),
        Function(
            "Weibull.skewness",
            weibull_shape,
            lambda k: d.Weibull(k, 1.0).skewness,
            lambda k: powers(1 / k)[2],
            math.inf,
            40.0,
            floor=1.0,
        ),
        Function(
            "Weibull.kurtosis",
            weibull_shape,
            lambda k: d.Weibull(k, 1.0).kurtosis,
            lambda k: powers(1 / k)[3],
            math.inf,
            200.0,
            floor=1.0,
        ),
        Function(
            "GeneralizedExtremeValue.mean",
            exponent_point(-1.0),
            lambda h: d.GeneralizedExtremeValue(0.0, 1.0, -h).mean,
            lambda h: -powers(h)[0],
            math.inf,
            40.0,
        ),
        Function(
            "GeneralizedExtremeValue.std",
            exponent_point(-0.5),
            lambda h: d.GeneralizedExtremeValue(0.0, 1.0, -h).std,
            lambda h: powers(h)[1],
            math.inf,
            40.0,
        ),
        Function(
            "GeneralizedExtremeValue.skewness",
            exponent_point(-1.0 / 3.0),
            lambda h: d.GeneralizedExtremeValue(0.0, 1.0, -h).skewness,
            lambda h: -powers(h)[2],
            math.inf,
            40.0,
            floor=1.0,
        ),
        Function(
            "GeneralizedExtremeValue.kurtosis",
            exponent_point(-0.25),
            lambda h: d.GeneralizedExtremeValue(0.0, 1.0, -h).kurtosis,
            lambda h: powers(h)[3],
            math.inf,
            200.0,
            floor=1.0,
        ),
        Function(
            "Beta.skewness",
            shapes_of(12.0, 0.0, 0.0),
            lambda a, b: d.Beta(a, b).skewness,
            lambda a, b: beta_shape(a, arb(b))[0],
            math.inf,
            40.0,
        ),
        Function(
            "Beta.kurtosis",
            shapes_of(12.0, 0.0, 0.0),
            lambda a, b: d.Beta(a, b).kurtosis,
            lambda a, b: beta_shape(a, arb(b))[1],
            math.inf,
            40.0,
        ),
        Function(
            "Beta.entropy",
            shapes_of(12.0, 0.0, 0.0),
            lambda a, b: d.Beta(a, b).entropy,
            lambda a, b: beta_entropy(a, arb(b)),
            math.inf,
            40.0,
            floor=1.0,
        ),
        Function(
            "Gamma.entropy",
            shapes_of(12.0, 0.0),
            lambda a: d.Gamma(a, 1.0).entropy,
            lambda a: a + a.lgamma() + (1 - a) * a.digamma(),
            math.inf,
            40.0,
            floor=1.0,
        ),
        Function(
            "FisherF.entropy",
            shapes_of(12.0, 0.0, 0.0),
            lambda a, b: d.FisherF(a, b).entropy,
            fisher_entropy,
            math.inf,
            40.0,
            floor=1.0,
        ),
        Function(
            "StudentT.entropy",
            shapes_of(12.0, 0.0),
            lambda v: d.StudentT(v).entropy,
            student_entropy,
            math.inf,
            40.0,
            floor=1.0,
        ),
        Function(
            "TruncatedNormal.mean",
            interval,
            lambda a, b: cut(a, b).mean,
            lambda a, b: truncated(a, b)[0],
            math.inf,
            200.0,
        ),
        Function(
            "TruncatedNormal.std",
            interval,
            lambda a, b: cut(a, b).std,
            lambda a, b: truncated(a, b)[1],
            math.inf,
            100.0,
        ),
        Function(
            "TruncatedNormal.skewness",
            interval,
            lambda a, b: cut(a, b).skewness,
            lambda a, b: truncated(a, b)[2],
            math.inf,
            60.0,
            floor=1.0,
        ),
        Function(
            "TruncatedNormal.kurtosis",
            interval,
            lambda a, b: cut(a, b).kurtosis,
            lambda a, b: truncated(a, b)[3],
            math.inf,
            120.0,
            floor=1.0,
        ),
        Function(
            "TruncatedNormal.entropy",
            interval,
            lambda a, b: cut(a, b).entropy,
            lambda a, b: truncated(a, b)[4],
            math.inf,
            40.0,
            floor=1.0,
        ),
        Function(
            "Triangular.cdf",
            triangle,
            lambda x, m: d.Triangular(0.0, m, 1.0).cdf(x),
            triangular_cdf,
            math.inf,
            10.0,
        ),
        Function(
            "noncentral chi-square tail",
            shifted_square,
            lambda x, n, shift: side(square(n, shift), x),
            square_side,
            math.inf,
            25.0,
            exponential=True,
        ),
        Function(
            "noncentral chi-square density",
            shifted_square,
            lambda x, n, shift: square(n, shift).pdf(x),
            square_density,
            math.inf,
            80.0,
            exponential=True,
        ),
        Function(
            "noncentral chi-square quantile",
            shifted_share,
            lambda p, n, shift: square(n, shift).quantile(p),
            solved(
                lambda x, n, shift: square_tail(x, n, shift, above=False),
                square_density,
            ),
            math.inf,
            40.0,
            solves=True,
            exponential=True,
        ),
        Function(
            "noncentral_f_sf",
            shifted_ratio,
            noncentral_f_sf,
            ratio_tail,
            math.inf,
            25.0,
            exponential=True,
        ),
        Function(
            "tail of a sum of exponentials",
            exponentials,
            lambda x, *w: side(NormalQuadraticForm(w, [2.0] * len(w)), x),
            exponential_side,
            math.inf,
            25.0,
            exponential=True,
        ),
        Function(
            "tail of exponential plus normal",
            with_normal,
            lambda x, w, s: side(NormalQuadraticForm((w,), (2.0,), normal_scale=s), x),
            normal_side,
            math.inf,
            25.0,
            exponential=True,
        ),
    )


# -- Measuring -------------------------------------------------------------------------


def enclosed(call: Callable[[], Any], floor: float = 0.0) -> Any | None:
    """Return a result whose ball is small, or ``None``."""
    for precision in PRECISIONS:
        ctx.prec = precision
        try:
            found = call()
        except (ArithmeticError, ValueError, MemoryError):
            continue
        ball = found[0] if isinstance(found, tuple) else found
        size = max(abs(float(ball.mid())), floor)
        if ball.is_finite() and float(ball.rad()) < 1e-22 * size and size > 1e-290:
            return found
    return None


def measured(function: Function, arguments: tuple[float, ...]) -> Any | None:
    """Return the error, the condition number and the exact value at one point."""
    point, *rest = arguments
    value = function.value(*arguments)
    if function.solves:
        if not 1e-290 < abs(value) < 1e290:
            return None
        found = enclosed(lambda: function.reference(arb(point), *rest, found=value))
        if found is None:
            return None
        exact, condition = found
    else:
        exact = enclosed(lambda: function.reference(arb(point), *rest), function.floor)
        if exact is None:
            return None
        moved = function.reference(arb(point) * (1 + arb(STEP)), *rest)
        size = max(abs(float(exact.mid())), function.floor)
        condition = abs(float((moved - exact).mid())) / size / STEP
        if not math.isfinite(condition):
            return None
    size = max(abs(float(exact.mid())), function.floor)
    if function.exponential:
        if function.solves:  # The logarithm of the probability has such an error too.
            condition *= 1.0 + abs(math.log(point))
        condition = max(condition, abs(math.log(size)))
    return float(abs(arb(value) - exact).upper()) / size / UNIT, condition, exact


def errors(function: Function, points: int, seed: int) -> dict[str, Found]:
    """Return the errors of a function at random points, for each region."""
    stream = random.Random(f"{function.name} {seed}")
    regions: dict[str, Found] = {}
    done = 0
    while done < points:
        drawn = function.draw(stream)
        if drawn is None:
            continue
        done += 1
        region, arguments = drawn
        found = regions.setdefault(region, Found())
        result = measured(function, arguments)
        if result is None:
            found.without += 1
            continue
        error, condition, exact = result
        found.points += 1
        found.total += error
        if error > found.largest:
            found.largest, found.at = error, arguments
            found.exact = exact.str(25, radius=False)
        if error / (1.0 + condition) > found.conditioned:
            found.conditioned = error / (1.0 + condition)
            found.hardest, found.condition_there = arguments, condition
            found.exact_there = exact.str(25, radius=False)
    return regions


def finite(limit: float) -> float | None:
    """Return a limit, or ``None`` if there is none."""
    return None if math.isinf(limit) else limit


def as_data(function: Function, regions: dict[str, Found]) -> dict[str, Any]:
    """Return the errors of a function for a JSON file, with points in hexadecimal."""
    return {
        "floor": function.floor,
        "plain_limit": finite(function.plain),
        "limit": finite(function.limit),
        "regions": {
            name: {
                "points": found.points,
                "without_reference": found.without,
                "mean": round(found.total / max(found.points, 1), 3),
                "largest": round(found.largest, 2),
                "at": [v.hex() for v in found.at],
                "exact": found.exact,
                "largest_conditioned": round(found.conditioned, 2),
                "condition": found.condition_there,
                "hardest": [v.hex() for v in found.hardest],
                "exact_there": found.exact_there,
            }
            for name, found in sorted(regions.items())
        },
    }


# -- The page --------------------------------------------------------------------------


def lines(data: dict[str, Any]) -> Iterable[str]:
    """Yield the lines of the table."""
    yield "| Function | Points | Largest error | The same per `1 + c` | Mean |"
    yield "|---|---:|---:|---:|---:|"
    for name, found in data["functions"].items():
        regions = found["regions"].values()
        points = sum(r["points"] for r in regions)
        mean = sum(r["points"] * r["mean"] for r in regions) / max(points, 1)
        largest = max(r["largest"] for r in regions)
        hardest = max(r["largest_conditioned"] for r in regions)
        shown = f"`{name}`" if "_" in name or "." in name else name
        yield (
            f"| {shown} | {points:,} | {largest:,.0f} | {hardest:,.1f} | {mean:,.1f} |"
        )


def page(data: dict[str, Any], text: str) -> str:
    """Return the document with a new table."""
    head, _, rest = text.partition(BEGIN)
    _, _, tail = rest.partition(END)
    return head + BEGIN + "\n".join(lines(data)) + "\n" + END + tail


def main(arguments: list[str] | None = None) -> int:
    """Measure, print and write the errors."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--points", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--only", default="", help="functions whose name contains this")
    parser.add_argument("--out", type=Path, help="write the results to this JSON file")
    parser.add_argument("--page", type=Path, help="write the table of this JSON file")
    options = parser.parse_args(arguments)
    if options.page:
        data = json.loads(options.page.read_text(encoding="utf-8"))
        PAGE.write_text(page(data, PAGE.read_text(encoding="utf-8")), encoding="utf-8")
        return 0
    global arb, ctx  # the reference functions above use them
    import resource

    from flint import arb, ctx

    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    data = {"schema": 1, "unit": "2^-53", "points": options.points, "functions": {}}
    for function in functions():
        if options.only not in function.name:
            continue
        start = time.perf_counter()
        regions = errors(function, options.points, options.seed)
        found = as_data(function, regions)
        data["functions"][function.name] = found
        print(f"{function.name}: {time.perf_counter() - start:.0f} s")
        for name, r in found["regions"].items():
            print(
                f"  {name:36s} {r['points']:7d} -{r['without_reference']:<5d}"
                f" mean {r['mean']:9.2f} largest {r['largest']:10.1f}"
                f" conditioned {r['largest_conditioned']:8.1f}"
                f" at {[float.fromhex(v) for v in r['at']]}"
            )
        sys.stdout.flush()
        if options.out:
            options.out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
