"""Exponentials of matrices of floats.

The usual way divides the matrix by a power of two, sums the series and squares the
result. If the exponential is much smaller than the matrices on the way, as for stable
matrices far from normal ones, large numbers cancel in the squares and their digits are
lost. The sizes of the squares show this. Then a triangular form is squared, where the
diagonal shows how everything falls and nothing cancels.

References:
    [EQ-LINALG-LTI-001], [EQ-LINALG-LTI-004], [REF-MOLER-VAN-LOAN-2003].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import chain
from operator import mul
from typing import TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled
from uncertis.numerics.linalg._complex_rows import product
from uncertis.numerics.linalg._real_schur import complex_triangle, real_schur
from uncertis.numerics.linalg.nonsymmetric import _prepared

Matrix = tuple[tuple[float, ...], ...]
Table = list[list[float]]
_N = TypeVar("_N", float, complex)

_TERMS = 19
# The triangular form is used if the squares make relative errors larger than this.
_MOST_LOST = 2.0**16


@_equation("EQ-LINALG-LTI-001")
def exponential(matrix: Matrix) -> Matrix:
    """Return ``exp(M)``, with entries that are not finite if it is out of range.

    References:
        [EQ-LINALG-LTI-001]. No other equation is evaluated.

    """
    balanced, units, size = _prepared(matrix)
    found, lost = squared_series(balanced, units, size, _TERMS, _MOST_LOST)
    if lost <= _MOST_LOST:
        return found
    return exponential_by_triangle(balanced, units, size)


@_compiled("exponential_series")
@_equation("EQ-LINALG-LTI-001")
@_source("REF-MOLER-VAN-LOAN-2003", where=None, relation="background")
def squared_series(
    balanced: Matrix, units: Sequence[int], size: int, terms: int, most: float
) -> tuple[Matrix, float]:
    """Return ``exp(M)`` from squares of a Taylor polynomial, and their loss.

    The loss is the product of ``r(X)^2 / r(X^2)`` over all squares, without factors
    below one, where ``r`` is the root mean square of the singular values. Relative
    errors grow by this factor, beside the doubling that belongs to the longer time. It
    is one for normal matrices. The squares end when it is above ``most``.

    Args:
        balanced: ``A`` in ``M = 2^size D A D^(-1)``.
        units: The exponents of the powers of two on the diagonal of ``D``.
        size: Exponent of the common factor.
        terms: Degree of the polynomial.
        most: The largest loss.

    References:
        [EQ-LINALG-LTI-001], [REF-MOLER-VAN-LOAN-2003].

    """
    squarings = _squarings(balanced, size)
    factor = math.ldexp(1.0, size - squarings)
    small = [[factor * v for v in row] for row in balanced]
    result = _polynomial(small, terms, _multiplied, 1.0)
    lost = 1.0
    before, exponent = _square_sum(result)
    try:
        for _ in range(squarings):
            result = _multiplied(result, result)
            after, later = _square_sum(result)
            if after > 0.0:
                share = before / math.sqrt(len(result) * after)
                share = math.ldexp(share, min(2 * exponent - later, 900))
                lost = lost * share if share > 1.0 else lost
            if not lost <= most:
                break
            before, exponent = after, later
        return _with_units(result, units), lost
    except (OverflowError, ValueError):  # Sums of numbers that are not finite.
        return ((math.inf,),), lost


@_equation("EQ-LINALG-LTI-001")
def _squarings(rows: Sequence[Sequence[complex]], size: int) -> int:
    """Return the smallest ``s`` for which the norm of ``2^(size - s) A`` is below 1/2.

    References:
        [EQ-LINALG-LTI-001]. The norm is the largest sum of a row.

    """
    norm = 0.0
    for row in rows:
        total = 0.0
        for v in row:
            total += abs(v)
        norm = total if total > norm else norm
    return max(0, math.frexp(norm)[1] + size + 1)


@_equation("EQ-LINALG-BAL-001")
def _with_units(rows: Sequence[Sequence[float]], units: Sequence[int]) -> Matrix:
    """Return ``D X D^(-1)`` for the powers of two in ``D``.

    References:
        [EQ-LINALG-BAL-001]. No other equation is evaluated.

    """
    if not any(units):
        return tuple(map(tuple, rows))
    return tuple(
        tuple([math.ldexp(v, a - b) for v, b in zip(row, units, strict=True)])
        for row, a in zip(rows, units, strict=True)
    )


@_equation("EQ-LINALG-LTI-001")
def _polynomial(
    first: list[list[_N]],
    terms: int,
    times: Callable[[list[list[_N]], list[list[_N]]], list[list[_N]]],
    one: _N,
) -> list[list[_N]]:
    """Return ``I + X + X^2 / 2 + ... + X^m / m!`` as a polynomial in ``X^4``.

    Args:
        first: ``X``.
        terms: The number ``m``.
        times: Product of two matrices.
        one: The number one, as a float or as a complex number.

    References:
        [EQ-LINALG-LTI-001]. No other equation is evaluated.

    """
    size = len(first)
    zero = 0.0 * one
    unit = [[one if i == j else zero for j in range(size)] for i in range(size)]
    second = times(first, first)
    third = times(second, first)
    fourth = times(second, second)
    result = [[zero] * size for _ in range(size)]
    for block in range(terms // 4, -1, -1):
        a, b, c, d = (
            1.0 / math.factorial(k) if k <= terms else 0.0
            for k in range(4 * block, 4 * block + 4)
        )
        if 4 * block + 4 <= terms:
            result = times(result, fourth)
        result = [
            [
                v + d * z + c * y + b * x + a * w
                for v, w, x, y, z in zip(*rows, strict=True)
            ]
            for rows in zip(result, unit, first, second, third, strict=True)
        ]
    return result


@_equation("EQ-LINALG-LTI-001")
def _multiplied(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Table:
    """Return ``A B``, every entry rounded once.

    References:
        [EQ-LINALG-LTI-001]. No other equation is evaluated.

    """
    columns = list(zip(*b, strict=True))
    return [[math.fsum(map(mul, row, c)) for c in columns] for row in a]


@_equation("EQ-LINALG-LTI-001")
def _square_sum(rows: Table) -> tuple[float, int]:
    """Return ``(m, e)`` such that the sum of all squares is ``m 4^e``.

    The squares can be too large or too small for a float.

    References:
        [EQ-LINALG-LTI-001]. No other equation is evaluated.

    """
    largest = max(map(abs, chain.from_iterable(rows)))
    exponent = max(math.frexp(largest)[1], -1000)
    scale = math.ldexp(1.0, -exponent)
    total = 0.0
    for v in chain.from_iterable(rows):
        total += (scale * v) * (scale * v)
    return total, exponent


@_equation("EQ-LINALG-LTI-004")
def exponential_by_triangle(
    balanced: Matrix, units: Sequence[int], size: int
) -> Matrix:
    """Return ``exp(M)`` from squares of the triangular form of the balanced matrix.

    Args:
        balanced: ``A`` in ``M = 2^size D A D^(-1)``.
        units: The exponents of the powers of two on the diagonal of ``D``.
        size: Exponent of the common factor.

    References:
        [EQ-LINALG-LTI-004]. No other equation is evaluated.

    """
    t, q = complex_triangle(*real_schur(balanced, True))
    squarings = _squarings(t, size)
    factor = math.ldexp(1.0, size - squarings)
    small = [[factor * v for v in row] for row in t]
    found = _polynomial(small, _TERMS, product, 1.0 + 0j)
    for _ in range(squarings):
        found = product(found, found)
    back = [[v.conjugate() for v in column] for column in zip(*q, strict=True)]
    rows = [[v.real for v in row] for row in product(product(q, found), back)]
    try:
        return _with_units(rows, units)
    except OverflowError:
        return ((math.inf,),)
