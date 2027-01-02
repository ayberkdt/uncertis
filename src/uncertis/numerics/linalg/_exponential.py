"""Exponentials of matrices of floats.

The usual way divides the matrix by a power of two, sums the series and squares the
result. If the exponential is much smaller than the matrices on the way, as for stable
matrices far from normal ones, large numbers cancel in the squares and their digits are
lost. The sizes of the squares show this. Then a triangular form is squared, where the
diagonal shows how everything falls and nothing cancels.

If the matrix is so far from normal that its own rounding errors change the result by
more than a part of it, there is no result. This is found with a second matrix, which
differs from the first one by some of these errors.

References:
    [EQ-LINALG-LTI-001], [EQ-LINALG-LTI-004], [REF-MOLER-VAN-LOAN-2003].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Iterator, Sequence
from itertools import chain
from operator import mul
from typing import TypeVar, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled
from uncertis.numerics.linalg._complex_rows import Rows, product
from uncertis.numerics.linalg._real_schur import complex_triangle, real_schur
from uncertis.numerics.linalg.nonsymmetric import _prepared

Matrix = tuple[tuple[float, ...], ...]
Table = list[list[float]]
_N = TypeVar("_N", float, complex)

_TERMS = 19
# The triangular form is used if the squares make relative errors larger than this.
MOST_LOST = 2.0**10
_TOO_LARGE = "the matrix exponential leaves the range of floating point"
#: The second matrix differs by this multiple of the rounding errors. One of them alone
#: could leave the triangular form as it is.
_DISTURBED = 16.0
#: Largest share of a result that rounding errors of the matrix may change
_CHANGED = 0.25
#: Results and changes of this size are nothing beside the unit matrix.
_NOTHING = 2.0**-26


@_equation("EQ-LINALG-LTI-001")
def exponential(matrix: Matrix, *, checked: bool = True) -> Matrix:
    """Return ``exp(M)``.

    Args:
        matrix: ``M``.
        checked: Whether a result without a digit is an error. A caller that estimates
            the effect of rounding errors itself does not need this.

    Raises:
        OverflowError: If it leaves the range of floating point.
        ArithmeticError: If rounding errors of the matrix leave no digit.

    References:
        [EQ-LINALG-LTI-001]. No other equation is evaluated.

    """
    parts = _prepared(matrix)
    found, _, lost = squared_series(*parts, None, _TERMS, MOST_LOST)
    if not lost <= MOST_LOST:
        method = _from_triangle if checked else squared_triangle
        found = method(*parts, None)[0]
    return _in_range(found)


@_equation("EQ-LINALG-LTI-002")
def exponential_and_integral(matrix: Matrix, load: Matrix) -> tuple[Matrix, Matrix]:
    """Return ``exp(M)`` and ``int_0^1 exp(s M) W exp(s M') ds`` for a symmetric ``W``.

    Raises:
        OverflowError: If one of them leaves the range of floating point.
        ArithmeticError: If rounding errors of the matrix leave no digit.

    References:
        [EQ-LINALG-LTI-002]. No other equation is evaluated.

    """
    parts = _prepared(matrix)
    found, noise, lost = squared_series(*parts, load, _TERMS, MOST_LOST)
    if not lost <= MOST_LOST:
        found, noise = _from_triangle(*parts, load)
    return _in_range(found), _in_range(cast(Matrix, noise))


@_equation("EQ-LINALG-LTI-001")
def _in_range(rows: Matrix) -> Matrix:
    """Return the same matrix if all of its entries are finite.

    Raises:
        OverflowError: If one is not.

    References:
        [EQ-LINALG-LTI-001]. No other equation is evaluated.

    """
    if not all(map(math.isfinite, chain.from_iterable(rows))):
        raise OverflowError(_TOO_LARGE)
    return rows


@_compiled("exponential_series")
@_equation("EQ-LINALG-LTI-001")
@_equation("EQ-LINALG-LTI-002")
@_source("REF-MOLER-VAN-LOAN-2003", where=None, relation="background")
def squared_series(
    balanced: Matrix,
    units: Sequence[int],
    size: int,
    load: Matrix | None,
    terms: int,
    most: float,
) -> tuple[Matrix, Matrix | None, float]:
    """Return ``exp(M)`` from squares of a Taylor polynomial, an integral and the loss.

    With ``X = exp(h M)`` and ``N = int_0^h exp(s M) W exp(s M') ds`` the values for
    twice the time are ``X^2`` and ``N + X N X'``.

    The loss is the product of ``r(X)^2 / r(X^2)`` over all squares, without factors
    below one, where ``r`` is the root mean square of the singular values. Relative
    errors grow by this factor, beside the doubling that belongs to the longer time. It
    is one for normal matrices. Without negative entries nothing can cancel, so there is
    no loss. The squares end when it is above ``most``.

    Args:
        balanced: ``A`` in ``M = 2^size D A D^(-1)``.
        units: The exponents of the powers of two on the diagonal of ``D``.
        size: Exponent of the common factor.
        load: ``W``, or ``None`` for the exponential alone.
        terms: Degree of the polynomial.
        most: The largest loss.

    Raises:
        OverflowError: If a matrix leaves the range of floating point.

    References:
        [EQ-LINALG-LTI-001], [EQ-LINALG-LTI-002], [REF-MOLER-VAN-LOAN-2003].

    """
    squarings = _squarings(balanced, size)
    factor = math.ldexp(1.0, size - squarings)
    small = [[factor * v for v in row] for row in balanced]
    result = _polynomial(small, terms, _multiplied, 1.0)
    short = [row[i] for i, row in enumerate(result)]
    for i, v in enumerate(short):
        result[i][i] = 1.0 + v
    noise: Table = []
    top = 0
    if load is not None:
        start, top = _load_in_units(load, units, squarings)
        noise = _first_integral(small, start, terms, _multiplied)
    signed = min(map(min, result)) < 0.0
    lost = 1.0
    before, exponent = _square_sum(result)
    try:
        for _ in range(squarings):
            if noise:
                noise = _for_twice_the_time(noise, result, _multiplied)
            result, short = _squared(result, short)
            after, later = _square_sum(result)
            if signed and after > 0.0:
                share = before / math.sqrt(len(result) * after)
                share = math.ldexp(share, min(2 * exponent - later, 900))
                lost = lost * share if share > 1.0 else lost
            if not lost <= most:
                break
            before, exponent = after, later
        return (
            _with_units(result, units, [-u for u in units], 0),
            _with_units(noise, units, units, top) if noise else None,
            lost,
        )
    except (OverflowError, ValueError) as error:  # Sums that are not finite
        raise OverflowError(_TOO_LARGE) from error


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
def _with_units(
    rows: Sequence[Sequence[float]],
    left: Sequence[int],
    right: Sequence[int],
    common: int,
) -> Matrix:
    """Return the entries times ``2^(left_i + right_j + common)``.

    References:
        [EQ-LINALG-BAL-001]. No other equation is evaluated.

    """
    if common == 0 and not any(left):
        return tuple(map(tuple, rows))
    return tuple(
        tuple([math.ldexp(v, a + b) for v, b in zip(row, right, strict=True)])
        for row, a in zip(rows, [u + common for u in left], strict=True)
    )


@_equation("EQ-LINALG-LTI-002")
def _load_in_units(
    load: Matrix, units: Sequence[int], squarings: int
) -> tuple[Table, int]:
    """Return ``2^(-s - e) D^(-1) W D^(-1)`` with entries below one, and ``e``.

    References:
        [EQ-LINALG-LTI-002]. No other equation is evaluated.

    """
    exponents = [
        [math.frexp(v)[1] - a - b for v, b in zip(row, units, strict=True) if v != 0.0]
        for row, a in zip(load, units, strict=True)
    ]
    top = max(chain.from_iterable(exponents), default=0)
    rows = [
        [
            math.ldexp(v, -a - b - top - squarings)
            for v, b in zip(row, units, strict=True)
        ]
        for row, a in zip(load, units, strict=True)
    ]
    return rows, top


@_equation("EQ-LINALG-LTI-001")
def _polynomial(
    first: list[list[_N]],
    terms: int,
    times: Callable[[list[list[_N]], list[list[_N]]], list[list[_N]]],
    one: _N,
) -> list[list[_N]]:
    """Return ``X + X^2 / 2 + ... + X^m / m!`` as a polynomial in ``X^4``.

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
            1.0 / math.factorial(k) if 0 < k <= terms else 0.0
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


@_equation("EQ-LINALG-LTI-002")
def _first_integral(
    small: list[list[_N]],
    start: list[list[_N]],
    terms: int,
    times: Callable[[list[list[_N]], list[list[_N]]], list[list[_N]]],
) -> list[list[_N]]:
    """Return ``int_0^1 exp(s X) V exp(s X') ds`` as a power series.

    The terms are ``V_1 = V`` and ``V_k = (X V_(k-1) + V_(k-1) X') / k``.

    Args:
        small: ``X``, with a norm below one half.
        start: ``V``, symmetric.
        terms: Number of terms.
        times: Product of two matrices.

    References:
        [EQ-LINALG-LTI-002]. No other equation is evaluated.

    """
    total = term = start
    for k in range(2, terms + 1):
        half = times(small, term)
        term = [
            [(a + b) / k for a, b in zip(*rows, strict=True)]
            for rows in zip(half, _turned(half), strict=True)
        ]
        total = [
            [a + b for a, b in zip(*rows, strict=True)]
            for rows in zip(total, term, strict=True)
        ]
    return total


@_equation("EQ-LINALG-LTI-002")
def _for_twice_the_time(
    noise: list[list[_N]],
    flow: list[list[_N]],
    times: Callable[[list[list[_N]], list[list[_N]]], list[list[_N]]],
) -> list[list[_N]]:
    """Return ``N + X N X'``, with the mean of the two halves of the product.

    References:
        [EQ-LINALG-LTI-002]. No other equation is evaluated.

    """
    moved = times(times(flow, noise), _turned(flow))
    return [
        [v + 0.5 * (a + b) for v, a, b in zip(*rows, strict=True)]
        for rows in zip(noise, moved, _turned(moved), strict=True)
    ]


@_equation("EQ-LINALG-LTI-002")
def _turned(rows: Sequence[Sequence[_N]]) -> list[list[_N]]:
    """Return the transposed matrix, conjugated.

    References:
        [EQ-LINALG-LTI-002]. No other equation is evaluated.

    """
    return [[v.conjugate() for v in column] for column in zip(*rows, strict=True)]


@_equation("EQ-LINALG-LTI-001")
def _squared(rows: Table, short: list[float]) -> tuple[Table, list[float]]:
    """Return ``X^2`` and the numbers ``y_i = x_ii - 1`` of the square.

    A number near one has few digits of its distance from one, and every square doubles
    the error of this distance. So the distance is kept beside the diagonal. It becomes
    ``2 y_i + y_i^2`` and the sum of ``x_ik x_ki`` over the other states. A slow state
    keeps its digits then, however fast the others are.

    References:
        [EQ-LINALG-LTI-001]. No other equation is evaluated.

    """
    found = _multiplied(rows, rows)
    later = []
    for i, (row, column) in enumerate(zip(rows, zip(*rows, strict=True), strict=True)):
        terms = list(map(mul, row, column))
        terms[i] = short[i] * short[i]
        distance = math.fsum([short[i], short[i], *terms])
        if abs(distance) < 0.5:
            found[i][i] = 1.0 + distance
        else:  # Two numbers with errors of their own would drift apart.
            distance = found[i][i] - 1.0
        later.append(distance)
    return found, later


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


@_equation("EQ-LINALG-LTI-002")
@_equation("EQ-LINALG-LTI-004")
def squared_triangle(
    balanced: Matrix, units: Sequence[int], size: int, load: Matrix | None
) -> tuple[Matrix, Matrix | None]:
    """Return the same two matrices from squares of the triangular form.

    Raises:
        OverflowError: If they leave the range of floating point.

    Args:
        balanced: ``A`` in ``M = 2^size D A D^(-1)``.
        units: The exponents of the powers of two on the diagonal of ``D``.
        size: Exponent of the common factor.
        load: ``W``, or ``None`` for the exponential alone.

    References:
        [EQ-LINALG-LTI-002], [EQ-LINALG-LTI-004]. No other equation is evaluated.

    """
    t, q = complex_triangle(*real_schur(balanced, True))
    back = _turned(q)
    squarings = _squarings(t, size)
    factor = math.ldexp(1.0, size - squarings)
    small = [[factor * v for v in row] for row in t]
    flows = _flows(small, squarings)
    found = next(flows)
    noise: list[list[complex]] = []
    top = 0
    if load is not None:
        rows, top = _load_in_units(load, units, squarings)
        start = product(product(back, [[complex(v) for v in row] for row in rows]), q)
        noise = _first_integral(small, start, _TERMS, product)
    for later in flows:
        if noise:
            noise = _for_twice_the_time(noise, found, product)
        found = later
    rows = [[v.real for v in row] for row in product(product(q, found), back)]
    flow = _with_units(rows, units, [-u for u in units], 0)
    if not noise:
        return flow, None
    moved = product(product(q, noise), back)
    rows = [
        [0.5 * (a.real + b.real) for a, b in zip(*pair, strict=True)]
        for pair in zip(moved, _turned(moved), strict=True)
    ]
    return flow, _with_units(rows, units, units, top)


@_equation("EQ-LINALG-LTI-004")
def _from_triangle(
    balanced: Matrix, units: Sequence[int], size: int, load: Matrix | None
) -> tuple[Matrix, Matrix | None]:
    """Return the matrices from the triangular form, if they have a digit.

    Raises:
        OverflowError: If they leave the range of floating point.
        ArithmeticError: If a matrix that differs by rounding errors has another
            exponential.

    References:
        [EQ-LINALG-LTI-002], [EQ-LINALG-LTI-004]. No other equation is evaluated.

    """
    found, noise = squared_triangle(balanced, units, size, load)
    other = squared_triangle(disturbed(balanced), (0,) * len(units), size, None)[0]
    if not have_digits(_with_units(found, [-u for u in units], units, 0), other):
        raise ArithmeticError(
            "rounding errors of the matrix leave no digit of its exponential"
        )
    return found, noise


@_equation("EQ-LINALG-LTI-004")
def disturbed(rows: Sequence[Sequence[_N]]) -> tuple[tuple[_N, ...], ...]:
    """Return ``A + E`` for a fixed matrix ``E`` with the size of some rounding errors.

    The error of the triangular form has the size ``n u |A|`` for ``n`` rows, and ``E``
    is 16 times as large.

    References:
        [EQ-LINALG-LTI-004]. No other equation is evaluated.

    """
    n = len(rows)
    pattern = [[math.cos(1.0 + 3.0 * i + 7.0 * j) for j in range(n)] for i in range(n)]
    whole = math.hypot(*map(abs, chain.from_iterable(rows)))
    share = _DISTURBED * n * 2.0**-53 * whole
    share /= math.hypot(*chain.from_iterable(pattern))
    return tuple(
        tuple([v + share * w for v, w in zip(row, line, strict=True)])
        for row, line in zip(rows, pattern, strict=True)
    )


@_equation("EQ-LINALG-LTI-004")
def have_digits(
    found: Sequence[Sequence[complex]], other: Sequence[Sequence[complex]]
) -> bool:
    """Return whether a result has a digit, or is as good as zero.

    The change by a single rounding error is estimated from the second result. If this
    one is much smaller, the first one has no digit either. The unit matrix is the
    measure for zero, because it is the power and the exponential for the time zero.

    Args:
        found: The result.
        other: The result for the disturbed matrix.

    References:
        [EQ-LINALG-LTI-004]. No other equation is evaluated.

    """
    pairs = zip(chain.from_iterable(found), chain.from_iterable(other), strict=True)
    change = math.hypot(*[abs(v - w) for v, w in pairs])
    sizes = [math.hypot(*map(abs, chain.from_iterable(x))) for x in (found, other)]
    return change <= max(_DISTURBED * _CHANGED * min(sizes), _NOTHING)


@_equation("EQ-LINALG-LTI-004")
def exponential_of_triangle(t: Rows) -> Rows:
    """Return ``exp(T)`` for an upper triangular matrix.

    Raises:
        OverflowError: If a number on the diagonal leaves the range of floating point.

    References:
        [EQ-LINALG-LTI-004]. No other equation is evaluated.

    """
    squarings = _squarings(t, 0)
    factor = math.ldexp(1.0, -squarings)
    *_, found = _flows([[factor * v for v in row] for row in t], squarings)
    return found


@_equation("EQ-LINALG-LTI-004")
def _flows(small: Rows, squarings: int) -> Iterator[Rows]:
    """Yield ``exp(X)`` for a small upper triangle, and as many squares as wanted.

    Every square doubles relative errors on the diagonal, which is known. So the
    exponentials of the numbers on the diagonal of ``X`` replace it.

    References:
        [EQ-LINALG-LTI-004]. No other equation is evaluated.

    """
    found = _polynomial(small, _TERMS, product, 1.0 + 0j)
    for turn in range(squarings + 1):
        if turn:
            found = product(found, found)
        for i, row in enumerate(found):
            row[i] = cmath.exp(2.0**turn * small[i][i])
        yield found
