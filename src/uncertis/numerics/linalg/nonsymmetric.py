"""Eigenvalues and eigenvectors of a general real matrix.

The matrix is balanced by powers of two ([EQ-LINALG-BAL-001]) and reduced to
Hessenberg form by reflections. Its eigenvalues are found by QR steps with two
shifts in real arithmetic, so that they are real numbers or exact conjugate pairs,
and the eigenvectors come from the triangular form of the matrix
([EQ-SUR-ROM-012], [EQ-SPEC-SCHUR-001]).
Reduced-order models, stability of periodic orbits and Riccati equations use this
one routine.

A matrix whose states have different units, such as metres and metres per second,
has large and small entries side by side. Without balancing the small ones, and
with them the eigenvalues, would be lost in the rounding errors of the large ones.

Main entry points:
    ``eigen_nonsymmetric``: eigenvalues by decreasing modulus and unit
        eigenvectors.
    ``eigenvalues_nonsymmetric``: the eigenvalues alone, in half the time.
    ``balance``: a similar matrix with rows and columns of similar size.
    ``typical_sizes``: sizes of states for equations without units.

Assumptions:
    A small dense matrix; the cost grows with the cube of its size.

Common pitfalls:
    - The eigenvectors of a repeated eigenvalue of a defective matrix are nearly
      parallel. The routine does not report this.

References:
    [EQ-SUR-ROM-012], [EQ-LINALG-BAL-001], [REF-GOLUB-VANLOAN-2013],
    [REF-WILKINSON-1965], [REF-PARLETT-REINSCH-1969],
    [REF-JAMES-LANGOU-LOWERY-2014].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled
from uncertis.numerics.linalg._real_schur import (
    diagonal_values,
    real_schur,
    schur_vectors,
)
from uncertis.numerics.linalg.dense import as_matrix

__all__ = [
    "balance",
    "eigen_nonsymmetric",
    "eigenvalues_nonsymmetric",
    "typical_sizes",
]

ComplexVector = tuple[complex, ...]
Matrix = tuple[tuple[float, ...], ...]

# Balancing ends when no step reduces the two norms by five percent, as in LAPACK.
_BALANCED = 0.95
_BALANCING_SWEEPS = 100
_BALANCING_EXPONENT = 500


@_source("REF-GOLUB-VANLOAN-2013", where="Chapter 2", relation="background")
def _frobenius(rows: Sequence[Sequence[float]]) -> float:
    """Return the Frobenius norm of a matrix given as rows.

    Args:
        rows: Rows of real numbers.

    Returns:
        ``sqrt(sum_ij a_ij^2)``.

    References:
        [REF-GOLUB-VANLOAN-2013, Chapter 2]. No equation is evaluated.

    """
    top = max((abs(v) for row in rows for v in row), default=0.0)
    if top == 0.0 or not math.isfinite(top):
        return top
    return top * math.sqrt(math.fsum((v / top) ** 2 for row in rows for v in row))


@_equation("EQ-SUR-ROM-012")
def _binary_exponent(values: Sequence[float]) -> int:
    """Return the binary exponent of the largest magnitude in ``values``.

    Args:
        values: Real numbers.

    Returns:
        ``e`` with ``max |v| / 2**e`` in ``[0.5, 1)``, or 0 for all-zero data.

    References:
        [EQ-SUR-ROM-012]. Exact power-of-two scaling.

    """
    top = max((abs(v) for v in values), default=0.0)
    return math.frexp(top)[1] if top > 0.0 else 0


@_equation("EQ-SUR-ROM-012")
def _shift(value: float, exponent: int) -> float:
    """Return ``value * 2**exponent``, saturating to infinity on overflow.

    Args:
        value: Real number.
        exponent: Integer power of two.

    Returns:
        The scaled value; ``+-inf`` if it is not representable as a finite
        float.

    References:
        [EQ-SUR-ROM-012]. Exact power-of-two scaling.

    """
    try:
        return math.ldexp(value, exponent)
    except OverflowError:
        return math.copysign(math.inf, value)


@_equation("EQ-LINALG-BAL-001")
@_source("REF-PARLETT-REINSCH-1969", where=None, relation="background")
@_source("REF-JAMES-LANGOU-LOWERY-2014", where=None, relation="background")
def _balancing_exponents(matrix: list[list[float]]) -> list[int]:
    """Balance a matrix in place and return the exponents of the scaling.

    References:
        [EQ-LINALG-BAL-001], [REF-PARLETT-REINSCH-1969],
        [REF-JAMES-LANGOU-LOWERY-2014].

    """
    n = len(matrix)
    exponents = [0] * n
    for _ in range(_BALANCING_SWEEPS):
        changed = False
        for i, row in enumerate(matrix):
            column = math.hypot(*[line[i] for line in matrix])
            across = math.hypot(*row)
            if column == 0.0 or across == 0.0:
                continue
            # The nearest whole number to half of log2(across / column).
            (one, first), (two, second) = math.frexp(across), math.frexp(column)
            beside = 0.5 if one > two else -0.5 if one < two else 0.0
            k = round(0.5 * (first - second + beside))
            k = min(k, _BALANCING_EXPONENT - exponents[i])
            k = max(k, -_BALANCING_EXPONENT - exponents[i])
            factor = 2.0**k
            smaller = column * factor + across / factor
            if smaller >= _BALANCED * (column + across):
                continue
            exponents[i] += k
            changed = True
            for j in range(n):
                if j != i:
                    matrix[j][i] *= factor
                    row[j] /= factor
        if not changed:
            break
    return exponents


@_equation("EQ-LINALG-BAL-001")
@_source("REF-PARLETT-REINSCH-1969", where=None, relation="background")
@_source("REF-JAMES-LANGOU-LOWERY-2014", where=None, relation="background")
@_scientific_method("uncertis.balance", operation="numerics.linalg.balancing")
def balance(
    matrix: Sequence[Sequence[float]],
) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
    """Return ``D^(-1) A D`` with rows and columns of similar size, and ``D``.

    The entries of the diagonal matrix ``D`` are powers of two, so that the result is
    exact and has the same eigenvalues. If the variables of ``A`` have units, ``D``
    consists of typical sizes of the variables up to a common factor.

    Args:
        matrix: Finite real square matrix.

    Returns:
        The balanced matrix and the diagonal of ``D``.

    Raises:
        ValueError: If the matrix is not square.

    Equation:
        [EQ-LINALG-BAL-001].

    References:
        [EQ-LINALG-BAL-001], [REF-PARLETT-REINSCH-1969],
        [REF-JAMES-LANGOU-LOWERY-2014].

    """
    work, exponents, size = _prepared(as_matrix(matrix, name="matrix", square=True))
    return (
        tuple(tuple(_shift(v, size) for v in row) for row in work),
        tuple(2.0**k for k in exponents),
    )


@_compiled("balanced")
@_equation("EQ-LINALG-BAL-001")
def _prepared(given: Matrix) -> tuple[Matrix, tuple[int, ...], int]:
    """Return a balanced matrix with entries below one and both scalings.

    Returns:
        The matrix, the exponents of the diagonal scaling and the exponent of the
        common factor that was taken out.

    References:
        [EQ-LINALG-BAL-001]. The factor is taken out after balancing, because small
        entries can become important by it.

    """
    first = max(0, _binary_exponent([v for row in given for v in row]) - 1000)
    work = [[math.ldexp(v, -first) for v in row] for row in given]
    exponents = _balancing_exponents(work)
    second = _binary_exponent([v for row in work for v in row])
    return (
        tuple([tuple([math.ldexp(v, -second) for v in row]) for row in work]),
        tuple(exponents),
        first + second,
    )


@_equation("EQ-LINALG-BAL-001")
def typical_sizes(
    known: Sequence[float], coupling: Sequence[Sequence[float]]
) -> list[float]:
    """Return a positive size of every state, for equations without units.

    A tolerance or a step length that is the same number for metres and for
    kilometres would make results depend on the choice. The iterations for states
    with units therefore measure each of them by such a size.

    Args:
        known: Largest magnitude of every state in the problem, or zero for a state
            that is always zero.
        coupling: A matrix that maps states to states or to their rates, such as the
            derivative of a flow. Balancing gives the units of the states with the
            size zero relative to the others.

    Returns:
        The sizes.

    References:
        [EQ-LINALG-BAL-001]. The diagonal matrix of the balancing is used.

    """
    if all(v > 0.0 for v in known):
        return list(known)
    units = balance(coupling)[1]
    ratios = [math.log(a / b) for a, b in zip(known, units, strict=True) if a > 0.0]
    common = math.exp(math.fsum(ratios) / len(ratios)) if ratios else 1.0
    return [a if a > 0.0 else common * b for a, b in zip(known, units, strict=True)]


@_equation("EQ-SUR-ROM-012")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 3.4", relation="background")
def _complex_solve(matrix: list[list[complex]], rhs: list[complex]) -> list[complex]:
    """Solve a complex square system by Gaussian elimination with pivoting.

    Args:
        matrix: Square matrix (copied).
        rhs: Right-hand side.

    Returns:
        The solution vector.

    Raises:
        ValueError: If the matrix is exactly singular.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.4]. Used by [EQ-SUR-ROM-012].

    """
    n = len(rhs)
    a = [[*row, rhs[i]] for i, row in enumerate(matrix)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(a[i][k]))
        if abs(a[pivot][k]) == 0.0:
            raise ValueError("matrix is singular")
        a[k], a[pivot] = a[pivot], a[k]
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            if factor != 0:
                for j in range(k, n + 1):
                    a[i][j] -= factor * a[k][j]
    x = [0j] * n
    for i in range(n - 1, -1, -1):
        tail = sum((a[i][j] * x[j] for j in range(i + 1, n)), 0j)
        x[i] = (a[i][n] - tail) / a[i][i]
    return x


@_equation("EQ-SUR-ROM-012")
@_equation("EQ-LINALG-BAL-001")
@_equation("EQ-SPEC-SCHUR-001")
@_source(
    "REF-GOLUB-VANLOAN-2013", where="Sections 7.4-7.6", relation="background"
)
@_source("REF-PARLETT-REINSCH-1969", where=None, relation="background")
@_scientific_method("uncertis.eigen_nonsymmetric", operation="numerics.linalg.eigen")
def eigen_nonsymmetric(
    matrix: Sequence[Sequence[float]],
) -> tuple[ComplexVector, tuple[ComplexVector, ...]]:
    """Return eigenvalues and unit eigenvectors of a real square matrix.

    The matrix is scaled by a power of two first, so a change of units changes
    the eigenvalues by the same factor exactly. It is then balanced, so that the
    states may have different units. The eigenvectors are solutions of triangular
    systems. The largest component of each is a positive real number.

    Args:
        matrix: Finite real square matrix.

    Returns:
        The eigenvalues by decreasing modulus, ties by argument, and the
        eigenvector of each. Real eigenvalues have the imaginary part zero and real
        eigenvectors, and the others are exact conjugate pairs.

    Raises:
        ValueError: If the matrix is not square, the iteration fails or an
            eigenvalue is not representable.

    Equation:
        [EQ-SUR-ROM-012], [EQ-LINALG-BAL-001], [EQ-SPEC-SCHUR-001].

    References:
        [EQ-SUR-ROM-012], [EQ-LINALG-BAL-001], [EQ-SPEC-SCHUR-001],
        [REF-GOLUB-VANLOAN-2013, Sections 7.4-7.6],
        [REF-PARLETT-REINSCH-1969].

    """
    work, exponents, exponent = _prepared(as_matrix(matrix, name="matrix", square=True))
    try:
        t, turned = real_schur(work, True)
    except ArithmeticError as error:
        raise ValueError(str(error)) from error
    values = diagonal_values(t)
    most = max(exponents)
    vectors = schur_vectors(t, turned, tuple([2.0 ** (k - most) for k in exponents]))
    order = sorted(
        range(len(values)), key=lambda k: (-abs(values[k]), cmath.phase(values[k]))
    )
    return (
        _restored([values[k] for k in order], exponent),
        tuple([vectors[k] for k in order]),
    )


@_equation("EQ-SUR-ROM-012")
@_equation("EQ-LINALG-BAL-001")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 7.5", relation="background")
@_scientific_method(
    "uncertis.eigenvalues_nonsymmetric", operation="numerics.linalg.eigenvalues"
)
def eigenvalues_nonsymmetric(matrix: Sequence[Sequence[float]]) -> ComplexVector:
    """Return the eigenvalues of a real square matrix.

    They are those of :func:`eigen_nonsymmetric`, bit for bit, in half the time.

    Args:
        matrix: Finite real square matrix.

    Returns:
        The eigenvalues by decreasing modulus, ties by argument.

    Raises:
        ValueError: If the matrix is not square, the iteration fails or an
            eigenvalue is not representable.

    Equation:
        [EQ-SUR-ROM-012], [EQ-LINALG-BAL-001].

    References:
        [EQ-SUR-ROM-012], [EQ-LINALG-BAL-001],
        [REF-GOLUB-VANLOAN-2013, Section 7.5].

    """
    work, _, exponent = _prepared(as_matrix(matrix, name="matrix", square=True))
    try:
        t, _ = real_schur(work, False)
    except ArithmeticError as error:
        raise ValueError(str(error)) from error
    values = sorted(diagonal_values(t), key=lambda z: (-abs(z), cmath.phase(z)))
    return _restored(values, exponent)


@_equation("EQ-SUR-ROM-012")
def _restored(values: Sequence[complex], exponent: int) -> ComplexVector:
    """Return eigenvalues multiplied by a power of two.

    Raises:
        ValueError: If one of them is not representable.

    References:
        [EQ-SUR-ROM-012]. Exact power-of-two scaling.

    """
    found = tuple(
        [complex(_shift(z.real, exponent), _shift(z.imag, exponent)) for z in values]
    )
    if not all(map(cmath.isfinite, found)):
        raise ValueError(
            "an eigenvalue of the matrix is not representable as a finite float"
        )
    return found
