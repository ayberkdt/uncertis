"""Derivatives of the logarithm of the gamma function for positive real arguments.

The module also holds the Euler-Mascheroni constant ``EULER_GAMMA``, the one
definition shared by every package that needs it (ADR-0089).
"""

from __future__ import annotations

import math
import sys

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.core._checks import positive_real as _validated_positive

#: The Euler-Mascheroni constant ``gamma = lim_(n->inf) (1 + 1/2 + ... + 1/n
#: - log n) = -psi(1)`` (DLMF 5.2.3), correctly rounded to a float.
#: [REF-NIST-DLMF-GAMMA, Section 5.2]
EULER_GAMMA = 0.57721566490153286060651209008240243
_ASYMPTOTIC_START = 10.0
# B_(2k) for k = 1..12.
_BERNOULLI = (
    1.0 / 6.0,
    -1.0 / 30.0,
    1.0 / 42.0,
    -1.0 / 30.0,
    5.0 / 66.0,
    -691.0 / 2730.0,
    7.0 / 6.0,
    -3617.0 / 510.0,
    43867.0 / 798.0,
    -174611.0 / 330.0,
    854513.0 / 138.0,
    -236364091.0 / 2730.0,
)
# Ten terms leave less than 1e-18 of the value at x = 10; six left 1.6e-14.
# Coefficients of x^(-2k-1) in psi'(x) - 1/x - 1/(2x^2):
_TRIGAMMA_COEFFICIENTS = _BERNOULLI[:10]
# B_(2k) / (2k), coefficients of x^(-2k) in log x - psi(x) - 1/(2x):
_DIGAMMA_COEFFICIENTS = (
    1.0 / 12.0,
    -1.0 / 120.0,
    1.0 / 252.0,
    -1.0 / 240.0,
    1.0 / 132.0,
    -691.0 / 32760.0,
    1.0 / 12.0,
    -3617.0 / 8160.0,
    43867.0 / 14364.0,
    -174611.0 / 6600.0,
)


@_source("REF-NIST-DLMF-GAMMA", where="Section 5.11", relation="background")
def _even_power_series(coefficients: tuple[float, ...], inverse_square: float) -> float:
    """Return ``sum_k c_k u^k`` for ``u = x^-2`` by Horner's rule (``k >= 1``).

    Args:
        coefficients: Series coefficients ``c_1, c_2, ...``.
        inverse_square: ``u = 1/x^2``.

    Returns:
        Truncated series value.

    References:
        [REF-NIST-DLMF-GAMMA, Section 5.11].

    """
    total = 0.0
    for coefficient in reversed(coefficients):
        total = (total + coefficient) * inverse_square
    return total


@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="Sections 5.5(i) and 5.11(i), Eqs. (5.5.2), (5.11.2)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the digamma recurrence and the Bernoulli asymptotic expansion, "
        "which can be evaluated after cancelling the leading logarithm."
    ),
)
@_scientific_method(
    "uncertis.log_minus_digamma", operation="numerics.special.digamma_difference"
)
def log_minus_digamma(x: float) -> float:
    """Return ``log x - psi(x)`` without cancellation for large ``x``.

    For ``x >= 10`` the asymptotic series
    ``1/(2x) + sum_(k=1..10) B_(2k)/(2k x^(2k))`` is summed directly. For
    smaller arguments ``psi(x) = psi(x + n) - sum_(j<n) 1/(x + j)`` gives
    ``log x - psi(x) = [log(x + n) - psi(x + n)] + sum 1/(x + j) - log1p(n/x)``.

    Args:
        x: Finite positive argument.

    Returns:
        Positive value ``log x - psi(x)``.

    Raises:
        TypeError: If ``x`` is not real.
        ValueError: If ``x`` is non-finite or not positive.

    Equation:
        [EQ-NUM-DIGAMMA-001].

    References:
        [REF-NIST-DLMF-GAMMA, Sections 5.5 and 5.11].

    """
    value = _validated_positive(x, name="x")
    if value < _ASYMPTOTIC_START:
        steps = math.ceil(_ASYMPTOTIC_START - value)
        lifted = log_minus_digamma(value + steps)
        parts = [1.0 / (value + j) for j in range(steps)]
        return math.fsum([lifted, -math.log1p(steps / value), *parts])
    return 0.5 / value + _even_power_series(
        _DIGAMMA_COEFFICIENTS, 1.0 / (value * value)
    )


@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF 5.2.2, 5.5.2 and 5.11.2",
    review="equation_read",
    relation="background",
    note="Definition, shift recurrence and asymptotic form.",
)
@_scientific_method(
    "uncertis.digamma", operation="numerics.special.log_gamma_derivative"
)
def digamma(x: float) -> float:
    """Return ``psi(x) = d/dx log Gamma(x)`` for ``x > 0``.

    The recurrence ``psi(x) = psi(x + 1) - 1/x`` lifts the argument to at
    least 10, where the asymptotic series
    ``log x - 1/(2x) - sum B_(2k)/(2k x^(2k))`` is truncated after ``k = 10``.
    Near the root 1.4616 the absolute error stays near one unit in the last
    place of one, so the relative error grows there.

    Args:
        x: Finite positive argument.

    Returns:
        Digamma value.

    Raises:
        TypeError: If ``x`` is not real.
        ValueError: If ``x`` is non-finite or not positive.

    Equation:
        [EQ-NUM-DIGAMMA-001].

    References:
        [REF-NIST-DLMF-GAMMA, Sections 5.5 and 5.11].

    """
    value = _validated_positive(x, name="x")
    steps = max(math.ceil(_ASYMPTOTIC_START - value), 0)
    lifted = value + steps
    parts = [-1.0 / (value + j) for j in range(steps)]
    return math.fsum([math.log(lifted), -log_minus_digamma(lifted), *parts])


@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF 5.15.5 and 5.15.8",
    review="equation_read",
    relation="background",
    note="Shift recurrence and asymptotic form.",
)
@_scientific_method(
    "uncertis.trigamma", operation="numerics.special.polygamma_function"
)
def trigamma(x: float) -> float:
    """Return ``psi'(x)`` for ``x > 0``.

    The recurrence ``psi'(x) = psi'(x + 1) + 1/x^2`` lifts the argument to at
    least 10, where ``1/x + 1/(2x^2) + sum B_(2k)/x^(2k+1)`` is truncated
    after ``k = 10``.

    Args:
        x: Finite positive argument.

    Returns:
        Trigamma value.

    Raises:
        TypeError: If ``x`` is not real.
        ValueError: If ``x`` is non-finite or not positive.
        OverflowError: If ``psi'(x) ~ 1/x^2`` exceeds the largest float,
            which happens for ``x`` below about ``7.5e-155``. (Squaring ``x``
            first used to underflow to zero and raise ``ZeroDivisionError``.)

    Equation:
        [EQ-NUM-DIGAMMA-001].

    References:
        [REF-NIST-DLMF-GAMMA, Sections 5.11 and 5.15].

    """
    value = _validated_positive(x, name="x")
    shift = 0.0
    while value < _ASYMPTOTIC_START:
        square = value * value
        if square >= sys.float_info.min:
            shift += 1.0 / square
        else:
            # x^2 is subnormal or zero: square the reciprocal instead.
            reciprocal = 1.0 / value
            shift += reciprocal * reciprocal
        if shift == math.inf:
            raise OverflowError(
                "trigamma(x) exceeds the floating-point range for x < ~7.5e-155"
            )
        value += 1.0
    inverse = 1.0 / value
    inverse_square = inverse * inverse
    series = inverse * _even_power_series(_TRIGAMMA_COEFFICIENTS, inverse_square)
    return inverse + 0.5 * inverse_square + series + shift


@_equation("EQ-NUM-POLYGAMMA-001")
@_source("REF-NIST-DLMF-GAMMA", where="Section 5.15", relation="background")
@_scientific_method("uncertis.polygamma", operation="numerics.special.polygamma")
def polygamma(order: int, x: float) -> float:
    """Return the derivative of ``psi(x)`` of an order for ``x > 0``.

    The order zero is :func:`digamma`, the order one :func:`trigamma`. The argument is
    raised by the recurrence until twelve terms of the asymptotic series are exact.

    Args:
        order: Order of the derivative, zero or larger.
        x: Finite positive argument.

    Raises:
        OverflowError: If the value is too large for a float.
        ValueError: If ``x`` is not positive or the order negative.

    Equation:
        [EQ-NUM-POLYGAMMA-001].

    References:
        [EQ-NUM-POLYGAMMA-001], [REF-NIST-DLMF-GAMMA, Section 5.15].

    """
    m = integer_at_least(order, "the order", 0)
    if m == 0:
        return digamma(x)
    if m == 1:
        return trigamma(x)
    value = _validated_positive(x, name="x")
    # With the factor (m - 1)! taken out, all numbers stay near the size of the result.
    start, terms = 18.0 + m, []
    while value < start:
        terms.append(m * value ** -(m + 1))
        value += 1.0
    square = value * value
    share = 1.0 + 0.5 * m / value
    weight = 0.5 * m * (m + 1) / square
    for k, bernoulli in enumerate(_BERNOULLI, 1):
        share += bernoulli * weight
        weight *= (m + 2 * k) * (m + 2 * k + 1) / ((2 * k + 1) * (2 * k + 2)) / square
    terms.append(share * value**-m)
    total = math.factorial(m - 1) * math.fsum(terms)
    if math.isinf(total):
        raise OverflowError("the value is too large for a float")
    return total if m % 2 else -total
