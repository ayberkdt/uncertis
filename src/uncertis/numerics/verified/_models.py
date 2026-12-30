"""The arithmetic of Taylor models on their numbers.

A model consists of a polynomial in variables between -1 and 1 and of an interval for
the rest ([EQ-VER-TM-001]). Here it is a tuple: the positions of the monomials in their
basis, the coefficients, and both bounds of the rest. The functions are the definition
of the arithmetic, and each of them has a kernel with the same bits. The class
:class:`~uncertis.numerics.verified.taylor_model.TaylorModel` uses them.

Decision record: docs/adr/ADR-0745-taylor-models-in-compiled-code.md

References:
    [EQ-VER-TM-001], [EQ-VER-TM-002], [REF-MAKINO-BERZ-1999].

"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled
from uncertis.numerics.differential_algebra.monomials import MonomialBasis
from uncertis.numerics.differential_algebra.series import truncated_product
from uncertis.numerics.verified.interval import Interval, _make

__all__ = [
    "Model",
    "bound_of_polynomial",
    "product_of_models",
    "scaled_model",
    "shifted_model",
    "sum_of_models",
]

#: Positions, coefficients, and the lower and the upper bound of the rest
Model = tuple[tuple[int, ...], tuple[float, ...], float, float]

UNIT: Final = 2.0**-53


@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def size_of(values: Sequence[float]) -> float:
    """Return an upper bound of the sum of the absolute values.

    References:
        [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

    """
    return sum(map(abs, values)) * (1.0 + (len(values) + 2) * 2.0 * UNIT)


@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def around_zero(radius: float) -> Interval:
    """Return ``[-r, r]``.

    References:
        [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

    """
    return _make(-radius, radius)


@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def sizes_of_degrees(
    basis: MonomialBasis, positions: Sequence[int], values: Sequence[float]
) -> list[float]:
    """Return upper bounds of the sums of the absolute coefficients of each degree.

    References:
        [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

    """
    sums: list[list[float]] = [[] for _ in range(basis.order + 1)]
    degrees = basis.degrees
    for position, c in zip(positions, values, strict=True):
        sums[degrees[position]].append(c)
    return [size_of(s) if s else 0.0 for s in sums]


@_compiled("model_bound")
@_equation("EQ-VER-TM-002")
@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def bound_of_polynomial(
    positions: Sequence[int], values: Sequence[float], basis: MonomialBasis
) -> tuple[float, float]:
    """Return bounds of the values of a polynomial for variables between -1 and 1.

    For each variable the terms ``a s + b s^2`` are bounded together and exactly; every
    other monomial has values in ``[-1, 1]``, or ``[0, 1]`` when all its exponents are
    even.

    Args:
        positions: Positions of the monomials that occur.
        values: Their coefficients.
        basis: The monomials.

    Equation:
        [EQ-VER-TM-002].

    References:
        [EQ-VER-TM-002], [REF-MAKINO-BERZ-1999].

    """
    total, kinds = _make(0.0, 0.0), basis.kinds
    linear: dict[int, float] = {}
    square: dict[int, float] = {}
    for position, value in zip(positions, values, strict=True):
        kind = kinds[position]
        if kind > 2:
            (linear if kind % 2 else square)[(kind - 3) // 2] = value
        elif kind == 0:
            total = total + value
        elif kind == 2:
            total = total + _make(min(value, 0.0), max(value, 0.0))
        else:
            total = total + around_zero(abs(value))
    for i in sorted(linear.keys() | square.keys()):
        a, b = linear.get(i, 0.0), square.get(i, 0.0)
        ends = Interval(b) + around_zero(abs(a))
        if abs(a) < 2.0 * abs(b):
            # The vertex -a/(2 b) lies inside; its value is -a^2/(4 b).
            ends = ends.hull(-(Interval(a).square() / (4.0 * Interval(b))))
        total = total + ends
    return total.lo, total.hi


@_compiled("model_product")
@_equation("EQ-VER-TM-001")
@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def product_of_models(left: Model, right: Model, basis: MonomialBasis) -> Model:
    """Return the product of two models with the same basis.

    The products of terms above the order are bounded degree by degree and go to the
    rest, together with the rounding error of the coefficients: each is a sum of at most
    ``m`` products, so its error is at most ``m 2**-53 / (1 - m 2**-53)`` of the sum of
    their sizes.

    Args:
        left: The first model.
        right: The second model.
        basis: The monomials.

    Equation:
        [EQ-VER-TM-001].

    References:
        [EQ-VER-TM-001], [REF-MAKINO-BERZ-1999].

    """
    (a, u, *first), (b, v, *second) = left, right
    small, large = ((b, v), (a, u)) if len(a) > len(b) else ((a, u), (b, v))
    positions, values = truncated_product(*small, *large, basis)
    sizes, others = sizes_of_degrees(basis, a, u), sizes_of_degrees(basis, b, v)
    top = basis.order
    beyond = 0.0
    for i, size in enumerate(sizes):
        if size:
            beyond += size * sum(others[max(top - i + 1, 0) :])
    count = min(len(a), len(b)) + 2
    rounding = 2.0 * count * UNIT * sum(sizes) * sum(others)
    slack = 1.0 + (4.0 * top + 64.0) * UNIT
    rest = around_zero((beyond + rounding) * slack + 1e-300)
    one, two = _make(*first), _make(*second)
    if two.hi != 0.0 or two.lo != 0.0:
        rest = rest + _make(*bound_of_polynomial(a, u, basis)) * two
    if one.hi != 0.0 or one.lo != 0.0:
        rest = rest + _make(*bound_of_polynomial(b, v, basis)) * one
        rest = rest + one * two
    return positions, values, rest.lo, rest.hi


@_compiled("model_sum")
@_equation("EQ-VER-TM-001")
@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def sum_of_models(left: Model, right: Model, sign: float) -> Model:
    """Return ``left + sign right`` for two models with the same basis.

    A sum of two coefficients has an error of at most ``2**-53`` of its size.

    Args:
        left: The first model.
        right: The second model.
        sign: One, or minus one.

    Equation:
        [EQ-VER-TM-001].

    References:
        [EQ-VER-TM-001], [REF-MAKINO-BERZ-1999].

    """
    (a, u, *first), (b, v, *second) = left, right
    terms = dict(zip(a, u, strict=True))
    for position, value in zip(b, v, strict=True):
        terms[position] = terms.get(position, 0.0) + sign * value
    positions = tuple(sorted(k for k, value in terms.items() if value != 0.0))
    values = tuple([terms[k] for k in positions])
    lost = UNIT * size_of(values)
    rest = _make(*first) + _make(*second) * sign
    rest = rest + around_zero(lost * (1.0 + 4.0 * UNIT))
    return positions, values, rest.lo, rest.hi


@_compiled("model_scaled")
@_equation("EQ-VER-TM-001")
@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def scaled_model(model: Model, lo: float, hi: float, basis: MonomialBasis) -> Model:
    """Return the product of a model with all numbers of an interval.

    The polynomial is multiplied by a number in the middle.

    Args:
        model: The model.
        lo: Lower bound of the interval.
        hi: Upper bound of the interval.
        basis: The monomials.

    Equation:
        [EQ-VER-TM-001].

    References:
        [EQ-VER-TM-001], [REF-MAKINO-BERZ-1999].

    """
    positions, values, *bounds = model
    operand = _make(lo, hi)
    middle = operand.midpoint
    products = [value * middle for value in values]
    rest = _make(*bounds) * operand
    if middle not in (0.0, 1.0, -1.0):
        size = sum(sizes_of_degrees(basis, positions, values))
        rest = rest + around_zero(size * abs(middle) * UNIT * 1.000001 + 1e-300)
    if lo < hi:
        rest = rest + _make(*bound_of_polynomial(positions, values, basis)) * (
            operand - middle
        )
    if not all(products):
        kept = [k for k, value in enumerate(products) if value != 0.0]
        positions = tuple([positions[k] for k in kept])
        products = [products[k] for k in kept]
    return positions, tuple(products), rest.lo, rest.hi


@_compiled("model_shifted")
@_equation("EQ-VER-TM-001")
@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def shifted_model(model: Model, lo: float, hi: float, sign: float) -> Model:
    """Return ``model + sign x`` for all numbers ``x`` of an interval.

    Args:
        model: The model.
        lo: Lower bound of the interval.
        hi: Upper bound of the interval.
        sign: One, or minus one.

    Equation:
        [EQ-VER-TM-001].

    References:
        [EQ-VER-TM-001], [REF-MAKINO-BERZ-1999].

    """
    positions, values, *bounds = model
    begins = bool(positions) and positions[0] == 0
    before = values[0] if begins else 0.0
    operand = _make(lo, hi)
    middle = operand.midpoint
    shifted = Interval(before) + sign * Interval(middle)
    change = shifted.midpoint - before
    constant = before + change
    if change != 0.0:
        rest_of_places = positions[1:] if begins else positions
        rest_of_values = values[1:] if begins else values
        positions = (0, *rest_of_places) if constant != 0.0 else rest_of_places
        values = (constant, *rest_of_values) if constant != 0.0 else rest_of_values
    # Whatever constant the sum holds, the rest covers it.
    rest = _make(*bounds) + (shifted - constant + (operand - middle) * sign)
    return positions, values, rest.lo, rest.hi
