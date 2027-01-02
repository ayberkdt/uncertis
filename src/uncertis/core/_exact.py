"""The sum and the product of two floats with their exact rounding errors.

The rounding error of one addition or one multiplication is itself a float. ``two_sum``
(Knuth) and ``two_product`` (Dekker, with the splitting of Veltkamp) return it. Numbers
of twice the precision and sums of products that are rounded only once are built on them
([EQ-NUM-DD-001]).

References:
    [EQ-NUM-DD-001], [REF-DEKKER-1971], [REF-HIGHAM-2002].

"""

from __future__ import annotations

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

DoubleDouble = tuple[float, float]

_SPLITTER = 134217729.0  # 2^27 + 1
_SPLIT_LIMIT = 1e300


@_equation("EQ-NUM-DD-001")
@_source(
    "REF-DEKKER-1971",
    where="Section 4, Eq. (4.14)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (ir.cwi.nl).",
)
@_source("REF-HIGHAM-2002", where="Section 4.3", relation="background")
def two_sum(a: float, b: float) -> DoubleDouble:
    """Return ``(s, e)`` with ``s = fl(a + b)`` and ``s + e = a + b`` exactly.

    Args:
        a: Finite float.
        b: Finite float.

    Returns:
        The rounded sum and its exact rounding error.

    Equation:
        [EQ-NUM-DD-001].

    References:
        [REF-HIGHAM-2002, Section 4.3], [REF-DEKKER-1971, Section 4, Eq. (4.14)].

    """
    total = a + b
    virtual = total - a
    return total, (a - (total - virtual)) + (b - virtual)


@_equation("EQ-NUM-DD-001")
@_source(
    "REF-DEKKER-1971",
    where="Section 5",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (ir.cwi.nl).",
)
def two_product(a: float, b: float) -> DoubleDouble:
    """Return ``(p, e)`` with ``p = fl(a b)`` and ``p + e = a b`` exactly.

    Veltkamp's splitting divides each factor into halves of at most 26
    significant bits, whose products are exact.

    Args:
        a: Finite float.
        b: Finite float.

    Returns:
        The rounded product and its exact rounding error. The error part is
        zero when a factor exceeds ``1e300`` (where splitting would
        overflow) or the product is not finite; it is inexact only when
        partial products underflow, below ``1e-290``.

    Equation:
        [EQ-NUM-DD-001].

    References:
        [REF-DEKKER-1971, Section 5].

    """
    product = a * b
    if (
        not (-_SPLIT_LIMIT <= a <= _SPLIT_LIMIT and -_SPLIT_LIMIT <= b <= _SPLIT_LIMIT)
        or product - product != 0.0
    ):
        return product, 0.0
    scaled = _SPLITTER * a
    a_high = scaled - (scaled - a)
    a_low = a - a_high
    scaled = _SPLITTER * b
    b_high = scaled - (scaled - b)
    b_low = b - b_high
    error = ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + (
        a_low * b_low
    )
    return product, error
