"""Logarithm and exponential of intervals, for the proofs of the bounds.

References:
    [EQ-INFO-CAP-001].

"""

from __future__ import annotations

from uncertis._scimeta import equation as _equation
from uncertis.numerics import admath
from uncertis.numerics.verified import Interval


@_equation("EQ-INFO-CAP-001")
def log(value: Interval) -> Interval:
    """Return an interval that contains the logarithms of all numbers of another one.

    References:
        [EQ-INFO-CAP-001].

    """
    result: object = admath.log(value)  # type: ignore[arg-type]
    if not isinstance(result, Interval):
        raise TypeError("an interval was expected")
    return result


@_equation("EQ-INFO-CAP-001")
def exp(value: Interval) -> Interval:
    """Return an interval that contains the exponentials of all numbers of another one.

    References:
        [EQ-INFO-CAP-001].

    """
    result: object = admath.exp(value)  # type: ignore[arg-type]
    if not isinstance(result, Interval):
        raise TypeError("an interval was expected")
    return result
