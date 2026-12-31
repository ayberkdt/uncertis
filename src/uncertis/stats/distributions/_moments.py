"""Higher moments of the laws without differences of nearly equal numbers (ADR-0725).

The moments of a Weibull law and of an extreme-value law are differences of values of
the gamma function, which agree in most digits when the law is narrow. Here such
differences are finite differences of ``log Gamma``. They are formed from a power series
whose leading terms have been cancelled by hand, or in double-double arithmetic. The
moments of a truncated normal law come from a quadrature about the end of the interval
where the density is largest, because the closed form subtracts squares of the distance
from the middle of the untruncated law.
"""

from __future__ import annotations

import math
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.special._double_double import (
    LOG_SQRT_TWO_PI,
    DoubleDouble,
    dd_add,
    dd_exp,
    dd_log,
    dd_mul,
    dd_stirling_error,
)
from uncertis.stats.distributions._special import (
    _LOG_GAMMA_SERIES,
    _ONE_MINUS_EULER_GAMMA,
    _gauss_legendre_rule,
    _log_gamma_near_two,
)

#: Up to this step the differences come from the power series, whose last term is below
#: 1e-17 of the sum at four times the step.
_SERIES_STEP = 0.125
#: Above this logarithm of the second moment the moments are formed from exponentials.
_LARGE_LOGARITHM = 1.0


@_equation("EQ-NUM-GAMMA-005")
@_equation("EQ-DIST-BASE-008")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="Section 5.7(i), Eq. (5.7.3)",
    relation="background",
)
def _series_tail(z: float) -> float:
    """Return ``sum_(k>=4) c_k z^(k-4)`` of the series of ``log Gamma(2 + z)``.

    Args:
        z: Argument with ``|z| <= 1/2``.

    Returns:
        The sum with ``c_k = (-1)^k (zeta(k) - 1)/k``.

    Equation:
        [EQ-NUM-GAMMA-005], [EQ-DIST-BASE-008].

    References:
        [REF-NIST-DLMF-GAMMA, Section 5.7(i), Eq. (5.7.3)].

    """
    total = 0.0
    for coefficient in reversed(_LOG_GAMMA_SERIES[2:]):
        total = coefficient + z * total
    return total


@_equation("EQ-DIST-BASE-008")
def _log_slope(x: float) -> float:
    """Return ``log(1 + x) / x``, which is one at zero.

    Equation:
        [EQ-DIST-BASE-008].

    References:
        [EQ-DIST-BASE-008]. No outside source is needed.

    """
    return math.log1p(x) / x if x else 1.0


@_equation("EQ-DIST-BASE-008")
def exp_slope(x: float) -> float:
    """Return ``(exp(x) - 1) / x``, which is one at zero.

    Equation:
        [EQ-DIST-BASE-008].

    References:
        [EQ-DIST-BASE-008]. No outside source is needed.

    """
    return math.expm1(x) / x if x else 1.0


@_equation("EQ-DIST-BASE-008")
def _exp_rest(x: float) -> float:
    """Return ``(exp(x) - 1 - x - x^2/2) / x^3``, which is 1/6 at zero.

    Args:
        x: Argument of moderate size.

    Returns:
        The rest behind the square, from its own series for ``|x| < 1``.

    Equation:
        [EQ-DIST-BASE-008].

    References:
        [EQ-DIST-BASE-008]. No outside source is needed.

    """
    if abs(x) >= 1.0:
        return (math.expm1(x) - x - 0.5 * x * x) / (x * x * x)
    total = 0.0
    for k in range(20, 2, -1):
        total = (1.0 + x * total) / k if k > 3 else (1.0 + x * total) / 6.0
    return total


@_equation("EQ-DIST-BASE-008")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="Section 5.7(i), Eq. (5.7.3)",
    relation="background",
)
def _series_differences(h: float) -> tuple[float, float, float]:
    """Return the scaled differences of ``log Gamma(1 + t)`` at 0, h, ..., 4h.

    With ``K(t) = log Gamma(1 + t)`` they are ``[K(2h) - 2 K(h)]/h^2``,
    ``[K(3h) - 3 K(2h) + 3 K(h)]/h^3`` and
    ``[K(4h) - 4 K(3h) + 6 K(2h) - 4 K(h)]/h^4``. The parts of the series of
    ``log Gamma(2 + t)`` and of ``log(1 + t)`` that cancel have been left out.

    Args:
        h: Step with ``|h| <= 1/8``.

    Returns:
        The second, third and fourth difference.

    Equation:
        [EQ-DIST-BASE-008].

    References:
        [REF-NIST-DLMF-GAMMA, Section 5.7(i), Eq. (5.7.3)].

    """
    square, cube = _LOG_GAMMA_SERIES[0], _LOG_GAMMA_SERIES[1]
    tails = [_series_tail(j * h) for j in (1, 2, 3, 4)]
    thirds = [cube + j * h * tails[j - 1] for j in (1, 2, 3)]
    seconds = [square + j * h * thirds[j - 1] for j in (1, 2)]
    power = h * h
    part = 1.0 / ((1.0 + h) * (1.0 + h))
    second = 4.0 * seconds[1] - 2.0 * seconds[0] + _log_slope(-power * part) * part
    base = 1.0 + 2.0 * h
    part = (2.0 + 3.0 * h) / (base * base * base)
    third = 27.0 * thirds[2] - 24.0 * thirds[1] + 3.0 * thirds[0]
    third -= _log_slope(power * h * part) * part
    base = 1.0 + h * (4.0 + 3.0 * h)
    base *= base
    part = 6.0 + h * (48.0 + h * (140.0 + h * (176.0 + 81.0 * h)))
    part /= base * base
    fourth = 256.0 * tails[3] - 324.0 * tails[2] + 96.0 * tails[1] - 4.0 * tails[0]
    fourth += _log_slope(-power * power * part) * part
    return second, third, fourth


@_equation("EQ-NUM-DD-002")
@_equation("EQ-NUM-STIRLING-001")
@_source("REF-DEKKER-1971", where=None, relation="background")
@_source("REF-NIST-DLMF-GAMMA", where="Section 5.11", relation="background")
def _log_gamma(x: Fraction) -> DoubleDouble:
    """Return ``log Gamma(x)`` in double-double arithmetic.

    Args:
        x: Positive argument, a multiple of a double plus one.

    Returns:
        ``(x - 1/2) log x - x + log sqrt(2 pi) + sigma(x)``.

    Equation:
        [EQ-NUM-STIRLING-001], [EQ-NUM-DD-002].

    References:
        [REF-DEKKER-1971], [REF-NIST-DLMF-GAMMA, Section 5.11].

    """
    head = float(x)
    point = head, float(x - Fraction(head))
    total = dd_mul(dd_add(point, (-0.5, 0.0)), dd_log(point))
    total = dd_add(total, (-point[0], -point[1]))
    return dd_add(dd_add(total, LOG_SQRT_TWO_PI), dd_stirling_error(point))


@_equation("EQ-DIST-BASE-008")
def _differences(h: float, order: int) -> list[DoubleDouble]:
    """Return the differences of ``log Gamma(1 + t)`` at 0, h, 2h, ... to an order.

    Args:
        h: Step with ``order h > -1``.
        order: Largest order, 2, 3 or 4.

    Returns:
        ``K(2h) - 2 K(h)``, ``K(3h) - 3 K(2h) + 3 K(h)`` and so on.

    Equation:
        [EQ-DIST-BASE-008].

    References:
        [EQ-DIST-BASE-008]. No outside source is needed.

    """
    step = Fraction(h)
    row = [_log_gamma(1 + j * step) for j in range(1, order + 1)]
    row.insert(0, (0.0, 0.0))
    found = []
    for level in range(1, order + 1):
        row = [
            dd_add(high, (-low[0], -low[1]))
            for low, high in zip(row, row[1:], strict=False)
        ]
        if level > 1:
            found.append(row[0])
    return found


@_equation("EQ-DIST-BASE-008")
@_source("REF-NIST-DLMF-GAMMA", where="Section 5.7(i)", relation="background")
def log_gamma_shift(t: float) -> float:
    """Return ``log Gamma(1 + t)`` with a small relative error, also near zero.

    Args:
        t: Argument above minus one.

    Returns:
        The logarithm; ``-gamma_E t`` to first order.

    Equation:
        [EQ-DIST-BASE-008], [EQ-NUM-GAMMA-005].

    References:
        [REF-NIST-DLMF-GAMMA, Section 5.7(i)].

    """
    if t > 1.5:
        return math.lgamma(1.0 + t)
    if t > 0.5:
        return _log_gamma_near_two(t - 1.0)
    if t < -0.5:
        base = 1.0 + t
        return _log_gamma_near_two(base) - math.log(base) - math.log1p(base)
    square, cube = _LOG_GAMMA_SERIES[0], _LOG_GAMMA_SERIES[1]
    tail = t * t * (square + t * (cube + t * _series_tail(t)))
    # log(1 + t) = t + rest: the linear terms leave -gamma_E t.
    return tail + (_ONE_MINUS_EULER_GAMMA * t - math.log1p(t))


@_equation("EQ-DIST-BASE-008")
@_source("REF-NIST-DLMF-GAMMA", where="Section 5.4(i)", relation="background")
def _whole_moments(h: float) -> tuple[int, int, int, int] | None:
    """Return the central moments of ``Y^h`` for a standard exponential ``Y``.

    ``E Y^(k h)`` is ``(k h)!`` for a whole ``h``, so everything is exact: a Weibull law
    with the shape one has the variance of an exponential law and not a neighbour of it.

    Args:
        h: The exponent.

    Returns:
        The mean and the central moments of the orders two to four, or ``None`` if ``h``
        is not one of the numbers from 1 to 32.

    Equation:
        [EQ-DIST-BASE-008].

    References:
        [REF-NIST-DLMF-GAMMA, Section 5.4(i)].

    """
    if not 1.0 <= h <= 32.0 or h != int(h):
        return None
    n = int(h)
    m, two, three, four = (math.factorial(k * n) for k in range(1, 5))
    return (
        m,
        two - m * m,
        three - 3 * m * two + 2 * m**3,
        four - 4 * m * three + 6 * m * m * two - 3 * m**4,
    )


@_equation("EQ-DIST-BASE-008")
@_source("REF-NIST-DLMF-GAMMA", where="Section 5.7(i)", relation="background")
def power_variance(h: float) -> float:
    """Return ``[Gamma(1 + 2h)/Gamma(1 + h)^2 - 1] / h^2``.

    It is the squared coefficient of variation of ``Y^h`` over ``h^2`` for a
    standard exponential ``Y``, and ``pi^2/6`` at ``h = 0``.

    Args:
        h: Exponent above ``-1/2``.

    Returns:
        The scaled variance.

    Raises:
        OverflowError: If it exceeds the range of floats.

    Equation:
        [EQ-DIST-BASE-008].

    References:
        [REF-NIST-DLMF-GAMMA, Section 5.7(i)].

    """
    whole = _whole_moments(h)
    if whole is not None:
        return whole[1] / (whole[0] * int(h)) ** 2
    if abs(h) <= 2.0 * _SERIES_STEP:
        square, cube = _LOG_GAMMA_SERIES[0], _LOG_GAMMA_SERIES[1]
        first = square + h * (cube + h * _series_tail(h))
        twice = square + 2.0 * h * (cube + 2.0 * h * _series_tail(2.0 * h))
        part = 1.0 / ((1.0 + h) * (1.0 + h))
        second = 4.0 * twice - 2.0 * first + _log_slope(-h * h * part) * part
        return second * exp_slope(second * h * h)
    if h <= 1.0:
        return math.expm1(log_gamma_shift(2.0 * h) - 2.0 * log_gamma_shift(h)) / (h * h)
    if h <= 85.0:
        mean = math.gamma(1.0 + h)
        return (math.gamma(1.0 + 2.0 * h) / mean / mean - 1.0) / (h * h)
    logarithm = _differences(h, 2)[0]
    if logarithm[0] > 709.0:
        raise OverflowError("a variance exceeds float range")
    return math.expm1(logarithm[0] + logarithm[1]) / (h * h)


@_equation("EQ-DIST-BASE-008")
@_source("REF-NIST-DLMF-GAMMA", where="Section 5.7(i)", relation="background")
def power_skewness(h: float) -> float:
    """Return the skewness of ``(Y^h - 1)/h`` for a standard exponential ``Y``.

    At ``h = 0`` this is the skewness of ``log Y``, ``-1.1395``.

    Args:
        h: Exponent above ``-1/3``.

    Returns:
        The skewness.

    Raises:
        OverflowError: If it exceeds the range of floats.

    Equation:
        [EQ-DIST-BASE-008].

    References:
        [REF-NIST-DLMF-GAMMA, Section 5.7(i)].

    """
    whole = _whole_moments(h)
    if whole is not None:
        return math.sqrt(whole[2] ** 2 / whole[1] ** 3)
    if abs(h) <= _SERIES_STEP:
        second, third, _ = _series_differences(h)
    else:
        two, three = _differences(h, 3)
        if two[0] > _LARGE_LOGARITHM:
            # B = K(3h) - 3 K(h) is the third difference and three times the second.
            b = dd_add(three, dd_mul((3.0, 0.0), two))
            lead = dd_add(b, dd_mul((-1.5, 0.0), two))
            if lead[0] > 709.0:
                raise OverflowError("a skewness exceeds float range")
            value = 1.0 - 3.0 * math.exp(two[0] - b[0]) + 2.0 * math.exp(-b[0])
            size = -math.expm1(-two[0])
            return math.copysign(dd_exp(lead) * value / (size * math.sqrt(size)), h)
        second, third = two[0] / (h * h), three[0] / (h * h * h)
    power = h * h
    beside = 3.0 * second + h * third
    small, large = second * power, beside * power
    # exp(B) - 3 exp(A) + 2 over h^3, with B = 3 A + h^3 third
    moment = (
        third
        + h * (3.0 * second * second + h * third * (3.0 * second + 0.5 * h * third))
        + h
        * power
        * (
            beside * beside * beside * _exp_rest(large)
            - 3.0 * second * second * second * _exp_rest(small)
        )
    )
    size = second * exp_slope(small)
    return moment / (size * math.sqrt(size))


@_equation("EQ-DIST-BASE-008")
@_source("REF-NIST-DLMF-GAMMA", where="Section 5.7(i)", relation="background")
def power_kurtosis(h: float) -> float:
    """Return the excess kurtosis of ``(Y^h - 1)/h`` for a standard exponential ``Y``.

    At ``h = 0`` this is the excess kurtosis of ``log Y``, 2.4.

    Args:
        h: Exponent above ``-1/4``.

    Returns:
        The excess kurtosis.

    Raises:
        OverflowError: If it exceeds the range of floats.

    Equation:
        [EQ-DIST-BASE-008].

    References:
        [REF-NIST-DLMF-GAMMA, Section 5.7(i)].

    """
    whole = _whole_moments(h)
    if whole is not None:
        return (whole[3] - 3 * whole[1] ** 2) / whole[1] ** 2
    if abs(h) <= _SERIES_STEP:
        second, third, fourth = _series_differences(h)
    else:
        two, three, four = _differences(h, 4)
        if two[0] > _LARGE_LOGARITHM:
            b = dd_add(three, dd_mul((3.0, 0.0), two))
            c = dd_add(dd_add(four, dd_mul((4.0, 0.0), three)), dd_mul((6.0, 0.0), two))
            lead = dd_add(c, dd_mul((-2.0, 0.0), two))
            if lead[0] > 709.0:
                raise OverflowError("a kurtosis exceeds float range")
            value = 1.0 - 4.0 * math.exp(b[0] - c[0]) + 6.0 * math.exp(two[0] - c[0])
            value -= 3.0 * math.exp(-c[0])
            size = -math.expm1(-two[0])
            return dd_exp(lead) * value / (size * size) - 3.0
        power = h * h
        second, third = two[0] / power, three[0] / (h * power)
        fourth = four[0] / (power * power)
    power = h * h
    beside = 3.0 * second + h * third
    behind = 6.0 * second + h * (4.0 * third + h * fourth)
    small = second * power
    # exp(C) - 4 exp(B) + 6 exp(A) - 3 - 3 (exp(A) - 1)^2 over h^4, with the
    # squares of A, B and C combined: those of A cancel.
    squares = (
        12.0 * second * third
        + h * (6.0 * third * third + 6.0 * second * fourth)
        + power * (4.0 * third * fourth + 0.5 * h * fourth * fourth)
    )
    growth = exp_slope(small)
    rest = 0.5 + small * _exp_rest(small)
    cubes = (
        behind * behind * behind * _exp_rest(behind * power)
        - 4.0 * beside * beside * beside * _exp_rest(beside * power)
        + 6.0 * second * second * second * _exp_rest(small)
        - 3.0 * second * second * second * rest * (1.0 + growth)
    )
    size = second * growth
    return (fourth + h * squares + power * cubes) / (size * size)


#: Beyond this exponent a density is below 2e-22 of its largest value.
_NEGLIGIBLE_EXPONENT = 50.0
_TRUNCATED_NODES = 64


@_equation("EQ-DIST-TN-007")
@_source("REF-JKB-1994", where="Chapter 13", relation="background")
def truncated_normal_moments(
    lower: float, upper: float, width: float
) -> tuple[float, float, float, float, float, float]:
    """Return the moments of a standard normal law between two points.

    The density is largest at the point ``p`` of the interval next to zero, where
    it is written as ``exp(-p t - t^2/2)`` with ``t = z - p``. A Gauss-Legendre
    rule over the part where this exceeds ``exp(-50)`` gives the mass and the mean
    of ``t``, and a second pass the central moments about this mean. All sums have
    positive terms except the odd ones.

    Args:
        lower: Lower end, or ``-inf``.
        upper: Upper end, or ``inf``.
        width: ``upper - lower``, formed by the caller without cancellation.

    Returns:
        ``p``, the integral of ``exp(-p t - t^2/2)``, the mean of ``t``, and the
        second, third and fourth central moment.

    Equation:
        [EQ-DIST-TN-007].

    References:
        [REF-JKB-1994, Chapter 13].

    """
    peak = min(max(lower, 0.0), upper)
    # The reach of the density on each side: p t + t^2/2 = 50.
    reach = math.sqrt(peak * peak + 2.0 * _NEGLIGIBLE_EXPONENT) + abs(peak)
    reach = 2.0 * _NEGLIGIBLE_EXPONENT / reach
    if peak == lower:
        first, last = 0.0, min(width, reach)
    elif peak == upper:
        first, last = -min(width, reach), 0.0
    else:
        first, last = max(lower, -reach), min(upper, reach)
    nodes, weights = _gauss_legendre_rule(_TRUNCATED_NODES)
    half = 0.5 * (last - first)
    middle = 0.5 * (last + first)
    points = [middle + half * node for node in nodes]
    masses = [
        weight * math.exp(-t * (peak + 0.5 * t))
        for weight, t in zip(weights, points, strict=True)
    ]
    mass = math.fsum(masses)
    mean = math.fsum(m * t for m, t in zip(masses, points, strict=True)) / mass
    offsets = [t - mean for t in points]
    squares = [m * u * u for m, u in zip(masses, offsets, strict=True)]
    second = math.fsum(squares) / mass
    third = math.fsum(s * u for s, u in zip(squares, offsets, strict=True)) / mass
    fourth = math.fsum(s * u * u for s, u in zip(squares, offsets, strict=True)) / mass
    return peak, half * mass, mean, second, third, fourth


@_equation("EQ-DIST-SHAPE-001")
@_source("REF-JKB-1995", where="Chapter 25", relation="background")
def beta_skewness(a: float, b: float, difference: float) -> float:
    """Return ``2 (b - a) sqrt(a + b + 1) / ((a + b + 2) sqrt(a b))``.

    Args:
        a: Positive first shape.
        b: Positive second shape.
        difference: ``b - a``; a caller that knows it better than the two
            rounded shapes do passes it on.

    Returns:
        Skewness of the beta law.

    Equation:
        [EQ-DIST-SHAPE-001].

    References:
        [REF-JKB-1995, Chapter 25].

    """
    small, large = min(a, b), max(a, b)
    root = math.sqrt((small + large + 1.0) / large) / math.sqrt(small)
    return 2.0 * difference / (small + large + 2.0) * root


@_equation("EQ-DIST-SHAPE-001")
@_source("REF-JKB-1995", where="Chapter 25", relation="background")
def beta_kurtosis(a: Fraction, b: Fraction) -> float:
    """Return the excess kurtosis of a beta law, rounded once.

    Args:
        a: Positive first shape.
        b: Positive second shape.

    Returns:
        ``6 [(a - b)^2 (a + b + 1) - a b (a + b + 2)] / (a b (a + b + 2)
        (a + b + 3))``.

    Raises:
        OverflowError: If the value exceeds float range.

    Equation:
        [EQ-DIST-SHAPE-001].

    References:
        [REF-JKB-1995, Chapter 25].

    """
    total, product = a + b, a * b
    lead = 6 * ((a - b) ** 2 * (total + 1) - product * (total + 2))
    return quotient(
        lead, product * (total + 2) * (total + 3), "the excess kurtosis of a beta law"
    )


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def quotient(numerator: Fraction, denominator: Fraction, name: str) -> float:
    """Return a ratio of rational numbers as the nearest double.

    Args:
        numerator: Rational number.
        denominator: Rational number that is not zero.
        name: What the ratio is, for the message.

    Returns:
        The ratio.

    Raises:
        OverflowError: If it exceeds the range of floats.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    try:
        return float(numerator / denominator)
    except OverflowError as error:
        raise OverflowError(f"{name} exceeds float range") from error


@_equation("EQ-DIST-SHAPE-003")
@_source("REF-COVER-THOMAS-2006", where="Section 2.1", relation="background")
def binary_entropy(p: float) -> float:
    """Return ``-p log p - (1 - p) log(1 - p)`` in nats.

    The logarithm of the larger probability is formed from the smaller one, so
    the result keeps its digits near zero and near one.

    Args:
        p: Probability in ``[0, 1]``.

    Returns:
        Entropy of a Bernoulli law, zero at both ends.

    Equation:
        [EQ-DIST-SHAPE-003].

    References:
        [REF-COVER-THOMAS-2006, Section 2.1].

    """
    q = 1.0 - p
    if p <= 0.0 or q <= 0.0:
        return 0.0
    if p < 0.5:
        return -p * math.log(p) - q * math.log1p(-p)
    return -p * math.log1p(-q) - q * math.log(q)


@_equation("EQ-DIST-SHAPE-003")
@_source("REF-COVER-THOMAS-2006", where="Chapter 2", relation="background")
def waiting_time_entropy(r: int, p: float) -> float:
    """Return the entropy of a negative binomial law from its generating function.

    ``-log P(K)`` is ``-r log p - K log q - log C(K + r - 1, r - 1)``, and the last
    term needs ``E log(K + j)`` for ``j < r``. With ``log x = int_0^inf (exp(-t) -
    exp(-x t)) dt/t`` this is an integral over ``E exp(-K t) = (p/(1 - q exp(-t)))^r``.
    In ``y = log t`` its integrand is analytic and bounded in every strip of a
    half-width below ``pi/2``, so the trapezoidal rule with the step 0.2 leaves about
    ``1e-21`` of it.

    Args:
        r: Number of successes, at most some dozens: the terms cancel to about
            ``log(r)/r`` of their size.
        p: Probability of success, strictly between zero and one.

    Returns:
        Entropy of the number of failures in nats.

    Equation:
        [EQ-DIST-SHAPE-003].

    References:
        [REF-COVER-THOMAS-2006, Chapter 2].

    """
    q = 1.0 - p
    step = 0.2
    low = math.log(p) - 40.0
    terms = []
    for index in range(int((4.0 - low) / step) + 1):
        t = math.exp(low + index * step)
        fall = -math.expm1(-t)
        transform = math.exp(-r * math.log1p(q * fall / p))
        # sum_(j=1..r-1) exp(-j t), and the same for t = 0
        waves = math.exp(-t) * math.expm1(-(r - 1) * t) / -fall
        terms.append((r - 1) * math.exp(-t) - transform * waves)
    logarithms = step * math.fsum(terms)
    return math.fsum(
        (
            -r * math.log(p),
            -r * (q / p) * math.log1p(-p),
            math.lgamma(r),
            -logarithms,
        )
    )


@_equation("EQ-DIST-BASE-009")
def indicator_counts(
    mean: float, deviation: float, lower: int, upper: int | None
) -> range:
    """Return the counts that carry the entropy of a sum of independent indicators.

    By Bernstein's inequality the range leaves out less than ``1e-17`` on each side.
    Its step is a quarter of the standard deviation: the part of the characteristic
    function that such a sum folds back is below ``exp(-300)``.

    Args:
        mean: Mean of the law.
        deviation: Its standard deviation.
        lower: Smallest count of the support.
        upper: Largest count, or ``None``.

    Returns:
        Counts with a step of at least one.

    Equation:
        [EQ-DIST-BASE-009].

    References:
        [EQ-DIST-BASE-009]. No outside source is needed.

    """
    reach = 40.0 / 3.0
    reach += math.sqrt(reach * reach + 80.0 * deviation * deviation)
    first = max(lower, math.floor(mean - reach))
    last = math.ceil(mean + reach)
    if upper is not None:
        last = min(last, upper)
    return range(first, last + 1, max(1, int(0.25 * deviation)))
