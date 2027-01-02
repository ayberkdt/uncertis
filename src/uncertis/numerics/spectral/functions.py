"""Functions of matrices: any analytic function, logarithm, root, sign, and conditions.

``exp(A)``, ``log(A)`` or ``cos(A)`` are not the functions of the entries. They are
defined by power series, or by the values and derivatives of the function at the
eigenvalues. The matrix is brought to triangular form. Eigenvalues that are close to
each other are put into one block, whose function is a power series; the rest follows
from ``A F = F A``. No eigenvectors are needed, so matrices without a full set of them
are no special case.

Main entry points:
    ``matrix_function``, ``matrix_function_with_error``: a function written with
        operators and ``admath``.
    ``matrix_logarithm``, ``matrix_square_root``, ``matrix_power``, ``matrix_sign``:
        functions with special methods.
    ``function_derivative``: the change of ``f(A)`` for a small change of ``A``.
    ``function_condition``: how much relative errors of ``A`` can grow in ``f(A)``.

Assumptions:
    The function is analytic near all eigenvalues. Principal branches are used.
    States can have units that differ much, because all functions are formed in balanced
    units.

Common pitfalls:
    - Two eigenvalues on both sides of the cut of ``log`` or ``sqrt``, for example a
      pair near the negative axis, have no common power series there. They are kept in
      two blocks, and the closer they are, the larger are the errors.
      ``matrix_function_with_error`` tells how large, and without a digit left the
      functions raise ``ArithmeticError``.
    - A small residual is not a small error. ``function_condition`` tells the size of
      the error that rounding of ``A`` alone causes.

References:
    [EQ-SPEC-FUN-001], [EQ-SPEC-FUN-002], [EQ-SPEC-FUN-003], [EQ-SPEC-FUN-004],
    [REF-HIGHAM-2008], [REF-DAVIES-HIGHAM-2003].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled
from uncertis.numerics.differential_algebra import complex_expansion
from uncertis.numerics.differential_algebra.complex_series import (
    Places,
    expansion_beside_cuts,
    on_two_sides,
)
from uncertis.numerics.linalg._complex_rows import triangular_sylvester
from uncertis.numerics.linalg._exponential import (
    MOST_LOST,
    disturbed,
    exponential_of_triangle,
    have_digits,
)
from uncertis.numerics.spectral import _digits as digits
from uncertis.numerics.spectral import _matrices as m
from uncertis.numerics.spectral._small import settle_small_eigenvalues
from uncertis.numerics.spectral.schur import ordered, triangularized

__all__ = [
    "BranchCutError",
    "FunctionCondition",
    "function_condition",
    "function_derivative",
    "matrix_function",
    "matrix_function_with_error",
    "matrix_logarithm",
    "matrix_power",
    "matrix_sign",
    "matrix_square_root",
]

Rows = list[list[complex]]
Result = tuple[tuple[Any, ...], ...]
Analytic = Callable[[Any], Any]

_LONGEST = 200


class BranchCutError(ValueError):
    """Eigenvalues lie where the wanted branch of a function has no power series.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """


@dataclass(frozen=True)
class FunctionCondition:
    """How errors of a matrix grow in a function of it.

    Args:
        relative: Estimate of the largest quotient of the relative errors of ``f(A)``
            and ``A`` for small changes, in the norm of Frobenius.
        absolute: The same without dividing by the sizes.
        direction: The change of ``A``, with size one, that has the largest effect.

    References:
        [EQ-SPEC-FUN-004], [REF-HIGHAM-2008].

    """

    relative: float
    absolute: float
    direction: Result


@_equation("EQ-SPEC-FUN-001")
@_source("REF-DAVIES-HIGHAM-2003", where=None, relation="background")
@_source("REF-HIGHAM-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.matrix_function", operation="numerics.spectral.matrix_function"
)
def matrix_function(function: Analytic, matrix: Sequence[Sequence[Any]]) -> Result:
    """Return ``f(A)`` for an analytic function.

    Args:
        function: A program written with operators and ``admath``. It is evaluated on
            complex power series at the eigenvalues.
        matrix: A square matrix.

    Returns:
        The matrix, real if ``matrix`` and the values of the function at real numbers
        are real.

    Raises:
        ArithmeticError: If the rounding errors would leave no digit.

    References:
        [EQ-SPEC-FUN-001], [REF-DAVIES-HIGHAM-2003], [REF-HIGHAM-2008].

    """
    return matrix_function_with_error(function, matrix)[0]


@_equation("EQ-SPEC-FUN-001")
@_source("REF-DAVIES-HIGHAM-2003", where=None, relation="background")
@_source("REF-HIGHAM-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.matrix_function_with_error", operation="numerics.spectral.matrix_function"
)
def matrix_function_with_error(
    function: Analytic, matrix: Sequence[Sequence[Any]]
) -> tuple[Result, float]:
    """Return ``f(A)`` and an estimate of the rounding errors of the method.

    Eigenvalues are grouped in several ways. All rounding errors are followed through
    the computation with their moduli, and the way with the smallest sum is used. The
    error that belongs to the matrix itself, ``function_condition``, comes on top.

    Args:
        function: A program written with operators and ``admath``.
        matrix: A square matrix.

    Returns:
        The matrix and the estimate in the norm of Frobenius. If the matrix was
        balanced, the estimate is the one in balanced units times the largest quotient
        of two units.

    Raises:
        ArithmeticError: If the rounding errors would leave no digit.

    References:
        [EQ-SPEC-FUN-001], [REF-DAVIES-HIGHAM-2003], [REF-HIGHAM-2008].

    """
    rows = m.checked(matrix)
    t, q, units, zeros = _form(rows)
    if zeros:  # They may be other small numbers on the diagonal of the triangle.
        complex_expansion(function, 0.0j, zeros - 1)
    value, error = _with_digits(function, rows, t, q, units)
    found = _realized(value, units, matrix, function)
    return found, error * (max(units) / min(units))


@_equation("EQ-SPEC-FUN-002")
@_source("REF-AL-MOHY-HIGHAM-2012", where=None, relation="background")
@_source("REF-HIGHAM-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.matrix_logarithm", operation="numerics.spectral.matrix_logarithm"
)
def matrix_logarithm(matrix: Sequence[Sequence[Any]]) -> Result:
    """Return the principal logarithm, whose eigenvalues have angles below ``pi``.

    Roots are taken until the matrix is close to the unit matrix. The logarithm of that
    root is an integral that a rule of Gauss computes, and the powers of two bring it
    back.

    Raises:
        BranchCutError: If an eigenvalue is zero or on the negative real axis.
        ArithmeticError: If rounding errors of the matrix leave no digit.

    References:
        [EQ-SPEC-FUN-002], [REF-AL-MOHY-HIGHAM-2012], [REF-HIGHAM-2008].

    """
    rows = m.checked(matrix)
    t, q, units, zeros = _form(rows)
    _off_the_cut(rows, t, zeros, "logarithm")
    value, change = _logarithm(rows, t, q, units)
    return _finished(value, change, q, units, matrix, "logarithm")


@_equation("EQ-SPEC-FUN-002")
def _logarithm(
    rows: Rows, t: Rows, q: Rows, units: Sequence[float]
) -> tuple[Rows, Rows]:
    """Return the logarithm of a triangle, and its error if that may be large.

    Args:
        rows: The matrix.
        t: The triangle of its form.
        q: The unitary matrix of the form.
        units: The units in which the matrix is balanced.

    Returns:
        The logarithm and its change by the errors of the form, which is empty if they
        do not matter.

    References:
        [EQ-SPEC-FUN-002], [EQ-SPEC-DIG-001]. No other equation is evaluated.

    """
    roots = _roots(t)
    found = _triangular_logarithm(t, roots)
    if not roots or not digits.is_exposed(roots[0]):
        return found, []
    rest = digits.residual((_level(rows, units),), t, q)
    return found, digits.change_of_logarithm(roots, rest, _GAUSS)


@_equation("EQ-SPEC-FUN-002")
def _roots(t: Rows) -> list[Rows]:
    """Return the roots of a triangle until one is close to the unit matrix.

    Raises:
        ArithmeticError: If the roots do not approach the unit matrix.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """
    one = m.unit(len(t))
    roots: list[Rows] = []
    while m.size(m.combined(t, one, -1.0)) > 0.25:
        t = _triangular_root(t)
        roots.append(t)
        if len(roots) > 100:
            raise ArithmeticError("the roots do not approach the unit matrix")
    return roots


@_equation("EQ-SPEC-FUN-002")
def _triangular_logarithm(start: Rows, roots: Sequence[Rows]) -> Rows:
    """Return the logarithm of an upper triangular matrix from its roots.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """
    n, count = len(start), len(roots)
    near = m.combined(roots[-1] if roots else start, m.unit(n), -1.0)
    _exact_differences(near, start, count)
    # log(I + X) = integral_0^1 X (I + s X)^(-1) ds with Gauss's rule.
    total = m.scaled(near, 0.0)
    for node, weight in _GAUSS:
        lower = m.combined(m.unit(n), near, node)
        total = m.combined(total, _upper_solved(lower, near), weight)
    total = m.scaled(total, 2.0**count)
    for i in range(n):
        total[i][i] = cmath.log(start[i][i])
    return total


@_equation("EQ-SPEC-FUN-003")
@_source("REF-BJORCK-HAMMARLING-1983", where=None, relation="background")
@_source("REF-HIGHAM-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.matrix_square_root", operation="numerics.spectral.matrix_square_root"
)
def matrix_square_root(matrix: Sequence[Sequence[Any]]) -> Result:
    """Return the principal square root, whose eigenvalues have no negative real part.

    Raises:
        BranchCutError: If an eigenvalue is on the negative real axis, or if zero is an
            eigenvalue more than once.
        ArithmeticError: If rounding errors of the matrix leave no digit.

    References:
        [EQ-SPEC-FUN-003], [REF-BJORCK-HAMMARLING-1983], [REF-HIGHAM-2008].

    """
    rows = m.checked(matrix)
    t, q, units, zeros = _form(rows)
    _off_the_cut(rows, t, zeros, "square root", zero=True)
    root, change = _triangular_root(t), []
    if zeros or digits.is_exposed(root):
        rest = digits.residual((_level(rows, units),), t, q)
        change = digits.change_of_root(root, rest)
    return _finished(root, change, q, units, matrix, "square root")


@_equation("EQ-SPEC-FUN-003")
@_source("REF-HIGHAM-2008", where=None, relation="background")
@_scientific_method("uncertis.matrix_power", operation="numerics.spectral.matrix_power")
def matrix_power(matrix: Sequence[Sequence[Any]], exponent: float) -> Result:
    """Return ``A^p = exp(p log(A))`` on the principal branch.

    Whole exponents use squares and products and allow every matrix with an inverse,
    and every matrix if ``p >= 0``. If large numbers cancel in them, as for matrices far
    from normal ones, the products are formed with the triangular form.

    Raises:
        BranchCutError: If the exponent is not whole and an eigenvalue is zero or on the
            negative real axis.
        ArithmeticError: If the power of a real matrix gets large imaginary parts, or if
            rounding errors of the matrix leave no digit.
        OverflowError: If a power of an eigenvalue leaves the range of floating point.
        ZeroDivisionError: If the exponent is negative and the matrix has no inverse.

    References:
        [EQ-SPEC-FUN-003], [REF-HIGHAM-2008].

    """
    rows = m.checked(matrix)
    if not math.isfinite(exponent):
        raise ValueError("the exponent must be finite")
    if float(exponent).is_integer():
        level, units = m.balanced(rows)
        found = m.in_units(whole_power(level, int(exponent)), units)
        return m.as_result(found, m.is_real(matrix))
    t, q, units, zeros = _form(rows)
    _off_the_cut(rows, t, zeros, "power")
    logarithm, change = _logarithm(rows, t, q, units)
    found = exponential_of_triangle(m.scaled(logarithm, exponent))
    if change:
        change = digits.change_of_power(logarithm, change, exponent)
    return _finished(found, change, q, units, matrix, "power")


@_equation("EQ-SPEC-FUN-003")
def whole_power(rows: Rows, exponent: int, *, checked: bool = True) -> Rows:
    """Return a whole power of a balanced matrix by squares and products.

    If they lose digits, the triangular form of the matrix is multiplied.

    Args:
        rows: The matrix.
        exponent: The exponent.
        checked: Whether a result without a digit is an error. A caller that estimates
            the effect of rounding errors itself does not need this.

    Raises:
        ZeroDivisionError: If the exponent is negative and the matrix has no inverse.
        ArithmeticError: If rounding errors of the matrix leave no digit of the power.

    References:
        [EQ-SPEC-FUN-003]. No other equation is evaluated.

    """
    base = rows
    if exponent < 0:
        t, q = _inverse(rows)
        base = _back(q, t)
    found, lost = _products(base, abs(exponent))
    if lost <= MOST_LOST:
        return found
    found = _power_of_triangle(rows, exponent)
    if checked:
        other = _power_of_triangle(disturbed(rows), exponent)
        if not have_digits(found, other):
            raise ArithmeticError(
                "rounding errors of the matrix leave no digit of its power"
            )
    return found


@_equation("EQ-SPEC-FUN-003")
def _power_of_triangle(rows: Sequence[Sequence[complex]], exponent: int) -> Rows:
    """Return a whole power by squares and products of the triangular form.

    Raises:
        ZeroDivisionError: If the exponent is negative and the matrix has no inverse.

    References:
        [EQ-SPEC-FUN-003]. No other equation is evaluated.

    """
    level = [list(row) for row in rows]
    t, q = triangularized(level) if exponent > 0 else _inverse(level)
    return _back(q, _products(t, abs(exponent))[0])


@_equation("EQ-SPEC-FUN-003")
def _inverse(rows: Rows) -> tuple[Rows, Rows]:
    """Return the triangle ``T^(-1)`` and ``Q`` of the inverse ``Q T^(-1) Q*``.

    Raises:
        ZeroDivisionError: If an eigenvalue is zero.

    References:
        [EQ-SPEC-FUN-003]. No other equation is evaluated.

    """
    t, q = triangularized(rows)
    if settle_small_eigenvalues(rows, t, q):
        raise ZeroDivisionError("the matrix has no inverse")
    return _upper_solved(t, m.unit(len(t))), q


@_equation("EQ-SPEC-FUN-003")
def _products(base: Rows, steps: int) -> tuple[Rows, float]:
    """Return a power from squares and products, and how many digits they lose.

    A product ``X Y`` multiplies relative errors by ``r(X) r(Y) / r(X Y)`` with the root
    mean square ``r`` of the singular values. Without negative or complex entries
    nothing can cancel.

    References:
        [EQ-SPEC-FUN-003], [EQ-LINALG-LTI-001]. No other equation is evaluated.

    """
    signed = any(v.imag != 0.0 or v.real < 0.0 for row in base for v in row)
    root = math.sqrt(len(base))
    found = m.unit(len(base))
    size, strength = root, m.size(base)  # of the result and of the squares
    lost, worn = 1.0, 1.0  # by them
    while steps:
        if steps & 1:
            found = m.product(found, base)
            before, size = size, m.size(found) if signed else 0.0
            lost = max(lost, worn)
            if size > 0.0:
                lost *= max(before / size * strength / root, 1.0)
        steps >>= 1
        if steps:
            base = m.product(base, base)
            before, strength = strength, m.size(base) if signed else 0.0
            if strength > 0.0:
                worn *= max(before / strength * before / root, 1.0)
    return found, lost


@_equation("EQ-SPEC-SCHUR-002")
@_source("REF-HIGHAM-2008", where=None, relation="background")
@_scientific_method("uncertis.matrix_sign", operation="numerics.spectral.matrix_sign")
def matrix_sign(matrix: Sequence[Sequence[Any]]) -> Result:
    """Return the matrix with ``+1`` and ``-1`` for the two halves of the plane.

    ``sign(A)`` has the eigenvectors of ``A``. The eigenvalue is ``1`` where that of
    ``A`` has a positive real part and ``-1`` where it is negative.

    Raises:
        BranchCutError: If an eigenvalue is on the imaginary axis, or if rounding errors
            can move it there.
        ArithmeticError: If rounding errors of the matrix leave no digit.

    References:
        [EQ-SPEC-SCHUR-002], [REF-HIGHAM-2008].

    """
    level, units = m.balanced(m.checked(matrix))
    t, q = triangularized(level)
    n = len(t)
    try:
        right, exposed = digits.sides(t, lambda z: z.real > 0.0)
    except ArithmeticError as error:
        raise BranchCutError(
            "an eigenvalue is on the imaginary axis, or a rounding error of the matrix "
            "can move it there"
        ) from error
    ordered(t, q, list(map(int, right)))
    k = right.count(False)
    found = m.unit(n)
    for i in range(k):
        found[i][i] = -1.0 + 0.0j
    if k in (0, n):
        return m.as_result(found, m.is_real(matrix))
    a = [row[:k] for row in t[:k]]
    b = [row[k:] for row in t[k:]]
    c = [[-2.0 * v for v in row[k:]] for row in t[:k]]
    across = triangular_sylvester(a, b, c)
    for i, row in enumerate(across):
        found[i][k:] = row
    change: Rows = []
    if exposed:  # The sign is I - 2 P with the projection P on the left half.
        rest = digits.residual((level,), t, q)
        change = digits.change_of_projection(t, m.scaled(across, -0.5), rest)
        change = m.scaled(change, -2.0)
    return _finished(found, change, q, units, matrix, "sign")


@_equation("EQ-SPEC-FUN-004")
@_source("REF-HIGHAM-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.function_derivative", operation="numerics.spectral.function_derivative"
)
def function_derivative(
    function: Analytic,
    matrix: Sequence[Sequence[Any]],
    change: Sequence[Sequence[Any]],
) -> Result:
    """Return ``L`` with ``f(A + s E) = f(A) + s L + O(s^2)``.

    Args:
        function: A program written with operators and ``admath``.
        matrix: The matrix ``A``.
        change: The matrix ``E``.

    References:
        [EQ-SPEC-FUN-004], [REF-HIGHAM-2008].

    """
    t, q, units, _ = _form(m.checked(matrix))
    move = m.checked(change, "change")
    if len(move) != len(t):
        raise ValueError("the matrices have different sizes")
    _, _, way = _triangular_function(function, *_copies(t))
    move = m.in_units(move, [1.0 / u for u in units])
    inner = m.product(m.product(m.adjoint(q), move), q)
    found = m.in_units(_back(q, _derivative(function, t, inner, way)), units)
    real = m.is_real(change) and m.is_real(matrix)
    return m.as_result(found, real and _is_real_function(function, t))


@_equation("EQ-SPEC-FUN-004")
@_source("REF-HIGHAM-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.function_condition", operation="numerics.spectral.function_condition"
)
def function_condition(
    function: Analytic, matrix: Sequence[Sequence[Any]], *, steps: int = 12
) -> FunctionCondition:
    """Estimate how much errors of a matrix grow in a function of it.

    The largest factor of the linear map from changes of ``A`` to changes of ``f(A)`` is
    found by powers. The result is a lower bound that is usually right to some digits.

    Args:
        function: A program written with operators and ``admath``.
        matrix: The matrix.
        steps: Largest number of steps.

    References:
        [EQ-SPEC-FUN-004], [REF-HIGHAM-2008].

    """
    if steps < 1:
        raise ValueError("steps must be positive")
    rows = m.checked(matrix)
    t, q, units, _ = _form(rows)
    n = len(t)
    copy, basis = _copies(t)
    value, _, way = _triangular_function(function, copy, basis)
    # Turns by Q keep all sizes, so nothing but different units leads back from them.
    plain = min(units) == max(units)
    inverse = [1.0 / u for u in units]
    # The adjoint map belongs to the conjugate transpose with conjugate coefficients.
    # A turn by the matrix that reverses the order makes it upper triangular again.
    back = [[t[n - 1 - j][n - 1 - i].conjugate() for j in range(n)] for i in range(n)]

    @_equation("EQ-SPEC-FUN-004")
    def turned(x: Rows) -> Rows:
        """Reverse the order of rows and columns.

        References:
            [EQ-SPEC-FUN-004]. No other equation is evaluated.

        """
        return [row[::-1] for row in x[::-1]]

    @_equation("EQ-SPEC-FUN-004")
    def mirrored(x: Any) -> Any:
        """Return the function whose values are conjugate at conjugate numbers.

        References:
            [EQ-SPEC-FUN-004]. No other equation is evaluated.

        """
        terms = complex_expansion(
            function, x.coefficients[0].conjugate(), len(x.coefficients) - 1
        )
        return type(x)([c.conjugate() for c in terms])

    @_equation("EQ-SPEC-FUN-004")
    def inward(x: Rows, scales: Sequence[float]) -> Rows:
        """Return ``Q* D X D^(-1) Q``.

        References:
            [EQ-SPEC-FUN-004]. No other equation is evaluated.

        """
        return m.product(m.product(m.adjoint(q), m.in_units(x, scales)), q)

    @_equation("EQ-SPEC-FUN-004")
    def image_of(x: Rows) -> Rows:
        """Return the change of the function.

        References:
            [EQ-SPEC-FUN-004]. No other equation is evaluated.

        """
        if plain:
            return _derivative(function, t, x, way)
        found = _derivative(function, t, inward(x, inverse), way)
        return m.in_units(_back(q, found), units)

    @_equation("EQ-SPEC-FUN-004")
    def pulled_back(y: Rows) -> Rows:
        """Return the image under the adjoint map.

        References:
            [EQ-SPEC-FUN-004]. No other equation is evaluated.

        """
        x = y if plain else inward(y, units)
        found = turned(_derivative(mirrored, back, turned(x), way[::-1]))
        return found if plain else m.in_units(_back(q, found), inverse)

    move = [
        [complex(math.cos(1.0 + 3.0 * i + 7.0 * j), 0.0) for j in range(n)]
        for i in range(n)
    ]
    # Real changes of a real matrix stay real in the powers of a real map.
    if plain:
        move = inward(move, units)
    move = m.scaled(move, 1.0 / m.size(move))
    best, direction = 0.0, move
    for _ in range(steps):
        image = image_of(move)
        found = m.size(image)
        if found > best:
            gain, best, direction = found - best, found, move
            if gain <= 1e-3 * found and best > 0.0:
                break
        elif best > 0.0:
            break
        if found == 0.0:
            break
        pulled = pulled_back(m.scaled(image, 1.0 / found))
        size = m.size(pulled)
        if size == 0.0:
            break
        move = m.scaled(pulled, 1.0 / size)
    if not plain:
        value = m.in_units(_back(m.product(q, basis), value), units)
    whole = m.size(value)
    relative = best * m.size(rows) / whole if whole else math.inf
    change = _back(q, direction) if plain else direction
    rest = math.hypot(*(v.imag for row in change for v in row))
    return FunctionCondition(relative, best, m.as_result(change, rest <= 1e-9))


# --------------------------------------------------------------------------


@_equation("EQ-SPEC-SCHUR-001")
@_equation("EQ-SPEC-SCHUR-003")
def _form(rows: Rows) -> tuple[Rows, Rows, tuple[float, ...], int]:
    """Return ``T`` and ``Q`` for a balanced matrix, the units and the number of zeros.

    With ``D`` from the units the matrix is ``D Q T Q* D^(-1)``. Its small eigenvalues
    have digits relative to themselves.

    References:
        [EQ-SPEC-SCHUR-001], [EQ-SPEC-SCHUR-003]. No other equation is evaluated.

    """
    level, units = m.balanced(rows)
    t, q = triangularized(level)
    zeros = settle_small_eigenvalues(level, t, q)
    return t, q, units, zeros


@_equation("EQ-LINALG-BAL-001")
def _level(rows: Rows, units: Sequence[float]) -> Rows:
    """Return the balanced matrix again.

    References:
        [EQ-LINALG-BAL-001]. No other equation is evaluated.

    """
    return m.in_units(rows, [1.0 / u for u in units])


@_equation("EQ-SPEC-FUN-001")
def _back(q: Rows, middle: Rows) -> Rows:
    """Return ``Q M Q*``.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    return m.product(m.product(q, middle), m.adjoint(q))


@_equation("EQ-SPEC-FUN-001")
def _with_digits(
    function: Analytic, rows: Rows, t: Rows, q: Rows, units: Sequence[float]
) -> tuple[Rows, float]:
    """Return a function of a matrix in balanced units and an estimate of its errors.

    If rounding errors can move an eigenvalue far, the function is corrected by the
    errors of the triangular form.

    Args:
        function: The function.
        rows: The matrix.
        t: Its triangle; the eigenvalues get another order.
        q: The unitary matrix of the form, which changes with it.
        units: The units in which the matrix is balanced.

    Raises:
        ArithmeticError: If no digit is left.

    References:
        [EQ-SPEC-FUN-001], [EQ-SPEC-DIG-001]. No other equation is evaluated.

    """
    form, turns = ([list(row) for row in x] for x in (t, q))
    wanders = digits.is_worn(t)
    value, error, way = _triangular_function(function, t, q)
    if not math.isfinite(m.size(value)):
        raise ArithmeticError("the function is not finite at an eigenvalue")
    if not error <= 0.1 * m.size(value) and error > 0.0:
        raise ArithmeticError(
            "the eigenvalues are too close and the matrix is too far from normal"
        )
    found = _back(q, value)
    if wanders:
        rest = digits.residual((_level(rows, units),), form, turns)
        change = _back(turns, _derivative(function, form, rest, way))
        found = digits.corrected(found, change, units, "function")
    return found, error


@_equation("EQ-SPEC-FUN-001")
def _is_real_function(function: Analytic, t: Rows) -> bool:
    """Return whether a function has conjugate values at conjugate eigenvalues.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    for i in range(len(t)):
        z = t[i][i]
        first = complex_expansion(function, z, 0)[0]
        second = complex_expansion(function, z.conjugate(), 0)[0]
        if abs(first - second.conjugate()) > 1e-8 * (abs(first) + abs(second)):
            return False
    return True


@_equation("EQ-SPEC-FUN-001")
def _realized(
    found: Rows, units: Sequence[float], matrix: Any, function: Analytic | None
) -> Result:
    """Return a result with real numbers if its imaginary parts are rounding errors.

    Args:
        found: The result in balanced units.
        units: The diagonal matrix ``D`` that leads back to the given units.
        matrix: The matrix that it belongs to.
        function: The function, or ``None`` for one of those here, which are real for
            every real matrix that they accept.

    Raises:
        ArithmeticError: If a real result has large imaginary parts.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    real = m.is_real(matrix)
    if real:
        whole = m.size(found)
        rest = math.hypot(*(v.imag for row in found for v in row))
        limit = 1e-6 if function is not None else 1e-3
        real = rest <= limit * whole
        if not real and function is None:
            raise ArithmeticError(
                "the eigenvalues are too close and the matrix is too far from normal: "
                "a real result has large imaginary parts"
            )
    return m.as_result(m.in_units(found, units), real)


@_equation("EQ-SPEC-DIG-001")
def _finished(
    value: Rows,
    change: Rows,
    q: Rows,
    units: Sequence[float],
    matrix: Any,
    name: str,
) -> Result:
    """Return a function of a matrix from that of its triangle.

    Args:
        value: The function of the triangle.
        change: Its change by the errors of the form, or nothing.
        q: The unitary matrix of the form.
        units: The units in which the matrix is balanced.
        matrix: The matrix.
        name: The function, for messages.

    References:
        [EQ-SPEC-DIG-001]. No other equation is evaluated.

    """
    found = _back(q, value)
    if change:
        found = digits.corrected(found, _back(q, change), units, name)
    return _realized(found, units, matrix, None)


@_equation("EQ-SPEC-FUN-002")
def _off_the_cut(
    rows: Rows, t: Rows, zeros: int, name: str, *, zero: bool = False
) -> None:
    """Refuse eigenvalues on the negative real axis.

    A matrix with complex entries can have one eigenvalue beside the axis, and a
    rounding error can move it to the other side. Those of a real matrix are pairs.

    Args:
        rows: The matrix.
        t: Its triangular form.
        zeros: The number of its eigenvalues that are zero or cannot be told from it.
        name: The function, for the message.
        zero: Whether the eigenvalue zero is allowed once.

    References:
        [EQ-SPEC-FUN-002], [EQ-SPEC-DIG-002]. No other equation is evaluated.

    """
    if zeros and not zero:
        what = "is" if t[0][0] == 0.0 else "cannot be told from"
        raise BranchCutError(
            f"the principal {name} does not exist: an eigenvalue {what} zero"
        )
    if zeros > 1:
        raise BranchCutError(f"the {name} may not exist: zero is a double value")
    limit = digits.rounding(t)
    real = m.is_real(rows)
    for i, v in enumerate(row[i] for i, row in enumerate(t)):
        # The errors of a small eigenvalue are smaller than itself.
        small = min(limit, 1e-3 * abs(v))
        if v.real <= 0.0 and v != 0.0 and abs(v.imag) <= small:
            raise BranchCutError(
                f"the principal {name} does not exist: {v:.3g} is an eigenvalue"
            )
        if v.real < 0.0 and not real:
            try:
                digits.is_inside(t, i, lambda z: z.imag > 0.0)
            except ArithmeticError as error:
                raise BranchCutError(
                    f"the principal {name} has no digit: a rounding error moves the "
                    f"eigenvalue {v:.3g} over the negative real axis"
                ) from error


@_equation("EQ-SPEC-FUN-003")
def _triangular_root(t: Rows) -> Rows:
    """Return the principal root of an upper triangular matrix.

    References:
        [EQ-SPEC-FUN-003]. No other equation is evaluated.

    """
    return _root_above(t, [cmath.sqrt(row[i]) for i, row in enumerate(t)])


@_compiled("triangular_root")
@_equation("EQ-SPEC-FUN-003")
def _root_above(t: Rows, heads: list[complex]) -> Rows:
    """Return a root of an upper triangular matrix, column by column.

    Args:
        t: The matrix.
        heads: Roots of the numbers on its diagonal.

    References:
        [EQ-SPEC-FUN-003]. No other equation is evaluated.

    """
    n = len(t)
    root = [[0.0j] * n for _ in range(n)]
    for j in range(n):
        root[j][j] = heads[j]
        below: list[complex] = []  # The entries of the root under the present one.
        for i in range(j - 1, -1, -1):
            wanted = t[i][j]
            terms = list(map(mul, root[i][i + 1 : j], below))
            if wanted != 0.0 or any(terms):
                if terms:
                    wanted -= sum(terms)
                root[i][j] = wanted / (heads[i] + heads[j])
            below.insert(0, root[i][j])
    return root


@_equation("EQ-SPEC-FUN-002")
def _exact_differences(near: Rows, start: Rows, count: int) -> None:
    """Replace the diagonal of ``T^(1/2^k) - I`` by accurate numbers, in place.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """
    for i, row in enumerate(near):
        turn = cmath.log(start[i][i]) / 2.0**count
        # exp(z) - 1 without cancellation.
        real = math.expm1(turn.real)
        half = math.sin(0.5 * turn.imag)
        row[i] = complex(
            real * math.cos(turn.imag) - 2.0 * half * half,
            (1.0 + real) * math.sin(turn.imag),
        )


@_compiled("upper_solved")
@_equation("EQ-SPEC-FUN-002")
def _upper_solved(t: Rows, right: Rows) -> Rows:
    """Return ``T^(-1) B`` for an upper triangular matrix.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """
    n = len(t)
    found = [list(row) for row in right]
    for i in range(n - 1, -1, -1):
        row = found[i]
        for k in range(i + 1, n):
            share = t[i][k]
            if share:
                row = [a - share * b for a, b in zip(row, found[k], strict=True)]
        head = t[i][i]
        found[i] = [v / head for v in row]
    return found


@_equation("EQ-SPEC-FUN-002")
def _gauss_nodes(count: int) -> tuple[tuple[float, float], ...]:
    """Return nodes and weights of Gauss's rule on the interval from zero to one.

    References:
        [EQ-SPEC-FUN-002]. No other equation is evaluated.

    """
    found = []
    for k in range(count):
        x = math.cos(math.pi * (k + 0.75) / (count + 0.5))
        slope = 1.0
        for _ in range(8):
            low, high = 1.0, x
            for j in range(2, count + 1):
                low, high = high, ((2 * j - 1) * x * high - (j - 1) * low) / j
            slope = count * (x * high - low) / (x * x - 1.0)
            x -= high / slope
        found.append((0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope)))
    return tuple(found)


_GAUSS = _gauss_nodes(9)


@_equation("EQ-SPEC-FUN-001")
def _copies(t: Rows) -> tuple[Rows, Rows]:
    """Return a copy of a matrix and the unit matrix.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    return [list(row) for row in t], m.unit(len(t))


@_equation("EQ-SPEC-FUN-001")
def _reach(terms: Sequence[complex]) -> float:
    """Return about the radius of a power series with 24 terms.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    top = max(abs(c) ** (1.0 / k) if c else 0.0 for k, c in enumerate(terms) if k >= 20)
    return 1.0 / max(top, 1e-6)


@dataclass(frozen=True, slots=True)
class _Germ:
    """The power series of a function at a number, and its position beside the cuts.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """

    center: complex
    terms: tuple[complex, ...]
    places: Places

    @_equation("EQ-SPEC-FUN-001")
    def continues_to(self, other: _Germ) -> bool:
        """Return whether the series has the value of the function at another number.

        It has another value if a branch cut lies between them. A cut that cancels
        later in the program, as in ``sqrt(x) * sqrt(x)``, does no harm.

        References:
            [EQ-SPEC-FUN-001]. No other equation is evaluated.

        """
        if not on_two_sides(self.places, other.places):
            return True
        step = other.center - self.center
        parts = [c * step**k for k, c in enumerate(self.terms)]
        sizes = list(map(abs, parts))
        allowed = 1e-12 * sum(sizes) + 4.0 * max(sizes[-4:])
        return abs(sum(parts) - other.terms[0]) <= allowed


@_equation("EQ-SPEC-FUN-001")
def _germ(function: Analytic, center: complex, order: int) -> _Germ:
    """Return the power series of a function at a number.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    return _Germ(center, *expansion_beside_cuts(function, center, order))


@_equation("EQ-SPEC-FUN-001")
def _groups(germs: Sequence[_Germ], reach: Sequence[float]) -> tuple[int, ...]:
    """Return the number of the group of each eigenvalue; close ones share a group.

    Two eigenvalues are close if their distance is below the reach of both of them and
    no branch cut of the function lies between them.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    n = len(germs)
    parent = list(range(n))

    @_equation("EQ-SPEC-FUN-001")
    def root(i: int) -> int:
        """Return the representative of a group.

        References:
            [EQ-SPEC-FUN-001]. No other equation is evaluated.

        """
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i):
            distance = abs(germs[i].center - germs[j].center)
            if distance <= min(reach[i], reach[j]) and germs[i].continues_to(germs[j]):
                parent[root(i)] = root(j)
    names: dict[int, int] = {}
    return tuple(names.setdefault(root(i), len(names)) for i in range(n))


@_equation("EQ-SPEC-FUN-001")
def _triangular_function(
    function: Analytic, t: Rows, q: Rows
) -> tuple[Rows, float, tuple[int, ...]]:
    """Return a function of an upper triangular matrix, its errors, and the groups.

    The eigenvalues are brought into another order, and ``t`` and ``q`` change in place.
    The groups belong to the order before.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    n = len(t)
    germs = [_germ(function, t[i][i], 24) for i in range(n)]
    reach = [_reach(germ.terms) for germ in germs]
    ways = []
    for share, most in ((0.1, 1.0), (0.1, math.inf), (0.4, math.inf), (0.02, 1.0)):
        way = _groups(germs, [share * min(most, r) for r in reach])
        if way not in ways:
            ways.append(way)
    best: tuple[Rows, Rows, Rows, tuple[int, ...]] | None = None
    least = math.inf
    for way in ways:
        turned = [list(row) for row in t]
        basis = [list(row) for row in q]
        groups = list(way)
        ordered(turned, basis, groups)
        try:
            value, error = _blocked(function, turned, groups)
        except ArithmeticError:
            continue
        if error < least or best is None:
            best, least = (value, turned, basis, way), error
    if best is None:
        raise ArithmeticError("the power series does not converge on close eigenvalues")
    t[:], q[:] = best[1], best[2]
    return best[0], least, best[3]


@_equation("EQ-SPEC-FUN-001")
def _blocked(
    function: Analytic, t: Rows, groups: Sequence[int], *, follow: bool = True
) -> tuple[Rows, float]:
    """Return a function of a triangular matrix whose close eigenvalues are neighbours.

    With ``follow`` the rounding errors are estimated as well.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    n = len(t)
    cuts = [0] + [i for i in range(1, n) if groups[i] != groups[i - 1]] + [n]
    blocks = list(zip(cuts[:-1], cuts[1:], strict=True))
    found = [[0.0j] * n for _ in range(n)]
    errors = [[0.0j] * n for _ in range(n)]
    for a, b in blocks:
        part, rest = _atomic(function, [row[a:b] for row in t[a:b]])
        for i in range(b - a):
            found[a + i][a:b] = part[i]
            errors[a + i][a:b] = rest[i]
    sizes = [[complex(abs(v)) for v in row] for row in t]
    for distance in range(1, len(blocks)):
        for k in range(len(blocks) - distance):
            (a, b), (c, d) = blocks[k], blocks[k + distance]
            first, second = _commutator(t, found, a, b, c, d)
            upper = [row[a:b] for row in t[a:b]]
            lower = [row[c:d] for row in t[c:d]]
            part = triangular_sylvester(upper, lower, m.combined(first, second, -1.0))
            for i, row in enumerate(part):
                found[a + i][c:d] = row
            if not follow:
                continue
            # The same steps with moduli carry the rounding errors along.
            moduli = [[complex(abs(v)) for v in row] for row in found]
            one, two = _commutator(sizes, errors, a, b, c, d)
            three, four = _commutator(sizes, moduli, a, b, c, d)
            total = m.combined(one, two)
            total = m.combined(total, m.combined(three, four), (d - a) * m.UNIT)
            for i, row in enumerate(_grown(upper, lower, total)):
                errors[a + i][c:d] = row
    return found, m.size(errors)


@_equation("EQ-SPEC-FUN-001")
def _commutator(t: Rows, f: Rows, a: int, b: int, c: int, d: int) -> tuple[Rows, Rows]:
    """Return the known parts of ``F T`` and ``T F`` for one block.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    first = m.product([row[a:c] for row in f[a:b]], [row[c:d] for row in t[a:c]])
    second = m.product([row[b:d] for row in t[a:b]], [row[c:d] for row in f[b:d]])
    return first, second


@_equation("EQ-SPEC-FUN-001")
def _grown(a: Rows, b: Rows, c: Rows) -> Rows:
    """Return the errors of the solution of ``A X - X B = C`` for errors of ``C``.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    p, r = len(a), len(b)
    x = [[0.0j] * r for _ in range(p)]
    for j in range(r):
        for i in range(p - 1, -1, -1):
            rest = c[i][j] + sum(abs(a[i][k]) * x[k][j] for k in range(i + 1, p))
            rest += sum(x[i][k] * abs(b[k][j]) for k in range(j))
            x[i][j] = rest / abs(a[i][i] - b[j][j])
    return x


@_equation("EQ-SPEC-FUN-001")
def _atomic(function: Analytic, t: Rows) -> tuple[Rows, Rows]:
    """Return a function of a triangular matrix with close eigenvalues, and errors.

    References:
        [EQ-SPEC-FUN-001]. No other equation is evaluated.

    """
    n = len(t)
    if n == 1:
        value = complex_expansion(function, t[0][0], 0)[0]
        return [[value]], [[complex(m.UNIT * abs(value))]]
    center = sum(t[i][i] for i in range(n)) / n
    rest = [list(row) for row in t]
    for i in range(n):
        rest[i][i] -= center
    sizes = [[complex(abs(v)) for v in row] for row in rest]
    order = n + 8
    germ = _germ(function, center, order)
    terms = germ.terms
    total = m.scaled(m.unit(n), terms[0])
    errors = m.scaled(m.unit(n), abs(terms[0]))
    power, moduli = m.unit(n), m.unit(n)
    quiet = 0
    k = 0
    while quiet < n:
        k += 1
        if k > order:
            order *= 2
            if order > _LONGEST:
                raise ArithmeticError(
                    "the power series does not converge on close eigenvalues"
                )
            germ = _germ(function, center, order)
            terms = germ.terms
        power = m.product(power, rest)
        size = m.size(power)
        if size == 0.0:
            break
        total = m.combined(total, power, terms[k])
        if k < 2 * n:
            moduli = m.product(moduli, sizes)
            errors = m.combined(errors, moduli, abs(terms[k]))
        small = abs(terms[k]) * size <= m.UNIT * m.size(total)
        quiet = quiet + 1 if small else 0
    if germ.places:
        ends = [_germ(function, t[i][i], 0) for i in range(n)]
        if not all(map(germ.continues_to, ends)):
            raise ArithmeticError("a branch cut lies between close eigenvalues")
    return total, m.scaled(errors, n * m.UNIT)


@_equation("EQ-SPEC-FUN-004")
def _derivative(function: Analytic, t: Rows, change: Rows, way: Sequence[int]) -> Rows:
    """Return the derivative of a function at a triangular matrix.

    It is the upper right block of ``f([[A, E], [0, A]])``. The change is scaled to the
    size of the matrix first. The groups ``way`` are those of ``A``.

    References:
        [EQ-SPEC-FUN-004]. No other equation is evaluated.

    """
    n = len(t)
    unit = max(m.size(t), 1e-300) / max(m.size(change), 1e-300)
    whole = [[0.0j] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        whole[i][:n] = t[i]
        whole[n + i][n:] = t[i]
        whole[i][n:] = [unit * v for v in change[i]]
    q = m.unit(2 * n)
    groups = [*way, *way]
    ordered(whole, q, groups)
    value, _ = _blocked(function, whole, groups, follow=False)
    # Only the upper right block of Q V Q* is needed.
    left = m.product(q[:n], value)
    right = m.adjoint(q[n:])
    return m.scaled(m.product(left, right), 1.0 / unit)
