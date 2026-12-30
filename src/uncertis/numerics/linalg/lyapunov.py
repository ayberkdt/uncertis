"""Linear time-invariant stochastic systems: exponential, Lyapunov, discretization.

For the linear stochastic differential equation ``dx = F x dt + dw`` with
``E[dw dw'] = Q_c dt`` three objects connect the continuous model with its
values at discrete times:

- the transition matrix over a step ``h``, ``A(h) = exp(F h)``
  ([EQ-LINALG-LTI-001]);
- the covariance of the noise accumulated over the step,
  ``Q(h) = int_0^h exp(F s) Q_c exp(F' s) ds``, obtained from one exponential
  of a block matrix ([EQ-LINALG-LTI-002]);
- the stationary covariance ``P`` of a stable system, the solution of the
  Lyapunov equation ``F P + P F' + Q_c = 0`` ([EQ-LINALG-LTI-003]). For a
  stationary system ``Q(h) = P - A(h) P A(h)'``.

The matrices meant here are small (the state dimension of a model, not the
number of observations): the Lyapunov equation is solved in the coordinates in
which ``F`` is triangular, at a cost that grows with ``n^3``.

With ``exact=True`` the Lyapunov equation is solved in rational arithmetic, as a
linear system for the ``n (n + 1) / 2`` entries of the symmetric unknown.
The exponential of a rational matrix is rational only in special cases; the
exact route covers nilpotent matrices, whose exponential is a finite sum,
and refuses the others.

Main entry points:
    ``matrix_exponential``: ``exp(M)``.
    ``discretize_linear_sde``: ``A(h)`` and ``Q(h)``.
    ``solve_continuous_lyapunov``: the solution of ``F P + P F' + Q_c = 0``.
    ``stationary_covariance``: the same, refused unless positive
        semidefinite.
    ``lyapunov_residual``: the largest entry of ``F P + P F' + Q_c``.

Assumptions:
    ``Q_c`` is symmetric. A unique solution of the Lyapunov equation exists
    exactly when no two eigenvalues of ``F`` sum to zero; it is a covariance
    when ``F`` is stable and ``Q_c`` is positive semidefinite.

Common pitfalls:
    - The floating-point exponential scales the matrix, sums a Taylor
      polynomial and squares the result. No error bound is returned; for a
      strongly nonnormal matrix the squaring can amplify rounding.
    - ``Q(h)`` from the block exponential and ``P - A P A'`` agree in exact
      arithmetic. For a small step the second loses digits by cancellation
      and the first does not.
    - ``solve_continuous_lyapunov`` returns a solution whenever one exists;
      for an unstable ``F`` it is not a covariance. Use
      ``stationary_covariance`` when a covariance is meant.

Experimental (unreleased; ADR-0562).

References:
    [EQ-LINALG-LTI-001], [EQ-LINALG-LTI-002], [EQ-LINALG-LTI-003],
    [REF-MOLER-VAN-LOAN-2003], [REF-VAN-LOAN-1978], [REF-SARKKA-2013],
    [REF-BARTELS-STEWART-1972].

"""

from __future__ import annotations

import math
import random
import sys
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from numbers import Real
from operator import mul
from typing import Any, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled
from uncertis.numerics.linalg._complex_rows import product, triangular_sylvester
from uncertis.numerics.linalg._real_schur import complex_triangle, real_schur
from uncertis.numerics.linalg._rounded_products import rounded_products
from uncertis.numerics.linalg.dense import as_matrix, matmul
from uncertis.numerics.linalg.nonsymmetric import _prepared

__all__ = [
    "discretize_linear_sde",
    "lyapunov_residual",
    "matrix_exponential",
    "solve_continuous_lyapunov",
    "stationary_covariance",
]

Number = float | Fraction
_Rows = list[list[Number]]
_Table = Sequence[Sequence[Number]]
_Floats = tuple[tuple[float, ...], ...]
_Complex = Sequence[Sequence[complex]]
MatrixResult = tuple[tuple[Number, ...], ...]

_TAYLOR_TERMS = 18
_EPSILON = sys.float_info.epsilon
# The corrections of a solution end when the last one is this small, relative to the
# sizes of its two states, or when it is nothing beside the largest variance.
_SETTLED = 2.0**-40
_NOTHING = 2.0**-80
_MOST_CORRECTIONS = 20


@_source("REF-PYTHON-FRACTIONS", where=None, relation="background")
def _magnitude(value: Number) -> Number:
    """Return ``|value|`` with the type of the value kept.

    References:
        [REF-PYTHON-FRACTIONS]. No equation is evaluated.

    """
    return -value if value < 0 else value


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _square(matrix: Any, exact: bool, name: str) -> _Table:
    """Validate a square matrix and return it in the requested arithmetic.

    For floats an array will do as well.

    Raises:
        TypeError: If ``matrix`` is not a sequence of rows of real numbers.
        ValueError: If it is empty, not square or holds a nonfinite entry.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if not exact:
        # Ordinary matrices are checked at once. For the others the reason follows.
        with suppress(TypeError, ValueError):
            return as_matrix(matrix, name=name, square=True)
    if isinstance(matrix, str | bytes) or not isinstance(matrix, Sequence):
        raise TypeError(f"{name} must be a sequence of rows")
    size = len(matrix)
    if size == 0:
        raise ValueError(f"{name} must not be empty")
    rows: _Rows = []
    for i, row in enumerate(matrix):
        if isinstance(row, str | bytes) or not isinstance(row, Sequence):
            raise TypeError(f"{name}[{i}] must be a sequence of real numbers")
        if len(row) != size:
            raise ValueError(
                f"{name} must be square: row {i} has {len(row)} entries for {size} rows"
            )
        converted: list[Number] = []
        for j, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{name}[{i}][{j}] must be a real number, got "
                    f"{type(value).__name__}"
                )
            if exact:
                if isinstance(value, Fraction):
                    converted.append(value)
                    continue
                if isinstance(value, int):
                    converted.append(Fraction(value))
                    continue
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{name}[{i}][{j}] must be finite, got {number}")
            converted.append(Fraction(number) if exact else number)
        rows.append(converted)
    return rows


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.fsum",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _total(terms: list[Number], exact: bool) -> Number:
    """Sum exactly, or with a compensated sum in floating point.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    if exact:
        return sum(terms, Fraction(0))
    return math.fsum(cast(list[float], terms))


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.12, Algorithm 1.1.6",
    review="locator_checked",
    relation="background",
)
def _matmul(left: _Table, right: _Table, exact: bool) -> _Table:
    """Return the product of two square matrices of one size.

    References:
        [REF-GOLUB-VANLOAN-2013]. No equation of the registry is evaluated.

    """
    if not exact:
        return matmul(cast(_Floats, left), cast(_Floats, right))
    columns = list(zip(*right, strict=True))
    return [[sum(map(mul, row, c), Fraction(0)) for c in columns] for row in left]


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _freeze(matrix: _Table) -> MatrixResult:
    """Return the matrix as a tuple of tuples.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    return tuple(tuple(row) for row in matrix)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_symmetric(matrix: _Table, name: str) -> None:
    """Raise unless the matrix equals its transpose exactly.

    Raises:
        ValueError: Naming the first pair of unequal entries.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    for i in range(len(matrix)):
        for j in range(i):
            if matrix[i][j] != matrix[j][i]:
                raise ValueError(
                    f"{name} is not symmetric: entry ({i}, {j}) is "
                    f"{matrix[i][j]!r} and entry ({j}, {i}) is {matrix[j][i]!r}"
                )


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _checked_equation(
    drift: Any, diffusion: Any, use_exact: bool
) -> tuple[_Table, _Table]:
    """Return the two matrices of a linear stochastic system in one arithmetic.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the shapes do not fit or the diffusion is not symmetric.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    f = _square(drift, use_exact, "drift")
    q = _square(diffusion, use_exact, "diffusion")
    size = len(f)
    if len(q) != size:
        raise ValueError(
            f"diffusion has {len(q)} rows, drift has {size}; the sizes must agree"
        )
    _check_symmetric(q, "diffusion")
    return f, q


@_compiled("exponential_series")
@_equation("EQ-LINALG-LTI-001")
@_source("REF-MOLER-VAN-LOAN-2003", where=None, relation="background")
def _exponential(matrix: _Floats, terms: int, squarings: int) -> _Floats:
    """Return the Taylor polynomial of ``M / 2^s``, squared ``s`` times.

    Args:
        matrix: ``M``.
        terms: Degree of the polynomial.
        squarings: The number ``s``.

    References:
        [EQ-LINALG-LTI-001], [REF-MOLER-VAN-LOAN-2003].

    """
    size = len(matrix)
    factor = math.ldexp(1.0, -squarings)
    result = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
    term = result
    columns = list(zip(*[[v * factor for v in row] for row in matrix], strict=True))
    for k in range(1, terms + 1):
        term = [[math.fsum(map(mul, row, c)) / k for c in columns] for row in term]
        result = [
            [a + b for a, b in zip(row, extra, strict=True)]
            for row, extra in zip(result, term, strict=True)
        ]
    for _ in range(squarings):
        columns = list(zip(*result, strict=True))
        result = [[math.fsum(map(mul, row, c)) for c in columns] for row in result]
    return tuple(map(tuple, result))


@_equation("EQ-LINALG-LTI-001")
@_source("REF-MOLER-VAN-LOAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.matrix_exponential", operation="numerics.linalg.exponential_evaluation"
)
def matrix_exponential(
    matrix: Sequence[Sequence[float | Fraction]], *, exact: bool = False
) -> MatrixResult:
    """Return ``exp(M)`` of a small square matrix.

    In floating point the matrix is divided by a power of two that brings
    its infinity norm to at most one half, the Taylor polynomial of degree
    18 is summed (relative truncation below ``1e-22`` at that norm) and the
    result is squared back. In rational arithmetic the Taylor series is
    summed until a power of the matrix vanishes, which happens exactly for a
    nilpotent matrix.

    Args:
        matrix: ``M``, square.
        exact: Use rational arithmetic; the matrix must be nilpotent.

    Returns:
        ``exp(M)`` as rows. The floating-point result carries no error
        bound.

    Raises:
        TypeError: If ``matrix`` is not a sequence of rows of real numbers.
        ValueError: If it is not square, holds a nonfinite entry, or
            ``exact`` is set for a matrix that is not nilpotent.
        OverflowError: If the result leaves the range of floating point.

    Equation:
        [EQ-LINALG-LTI-001].

    References:
        [REF-MOLER-VAN-LOAN-2003].

    """
    use_exact = bool(exact)
    base = _square(matrix, use_exact, "matrix")
    size = len(base)
    if use_exact:
        one = Fraction(1)
        result: _Rows = [
            [one if i == j else Fraction(0) for j in range(size)] for i in range(size)
        ]
        term = [row[:] for row in result]
        for k in range(1, size + 1):
            term = [[value / k for value in row] for row in _matmul(term, base, True)]
            if all(value == 0 for row in term for value in row):
                return _freeze(result)
            result = [
                [a + b for a, b in zip(row, extra, strict=True)]
                for row, extra in zip(result, term, strict=True)
            ]
        raise ValueError(
            "the matrix is not nilpotent; its exponential is not computed in "
            "rational arithmetic"
        )
    floats = cast(_Floats, tuple(map(tuple, base)))
    norm = max([math.fsum(map(abs, row)) for row in floats])
    squarings = 0
    if norm > 0.5:
        squarings = max(0, math.frexp(norm)[1] + 1)
    found = _exponential(floats, _TAYLOR_TERMS, squarings)
    if not all(map(math.isfinite, chain.from_iterable(found))):
        raise OverflowError("the matrix exponential leaves the range of floating point")
    return found


@_equation("EQ-LINALG-LTI-002")
@_source(
    "REF-SARKKA-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The cited edition formulates discrete-time transitions. No matching "
        "exponential-integral discretization for the continuous-time SDE was "
        "located."
    ),
)
@_source("REF-VAN-LOAN-1978", where=None, relation="background")
@_scientific_method(
    "uncertis.discretize_linear_sde", operation="numerics.lti.sde_discretization"
)
def discretize_linear_sde(
    drift: Sequence[Sequence[float | Fraction]],
    diffusion: Sequence[Sequence[float | Fraction]],
    step: float | Fraction,
    *,
    exact: bool = False,
) -> tuple[MatrixResult, MatrixResult]:
    """Return the transition matrix and the noise covariance over one step.

    The exponential of the block matrix ``[[F, Q_c], [0, -F']] h`` has the
    blocks ``[[A, B], [0, .]]`` with ``A = exp(F h)`` and
    ``B A' = int_0^h exp(F s) Q_c exp(F' s) ds``.

    Args:
        drift: ``F``, square.
        diffusion: ``Q_c``, symmetric, of the same size.
        step: ``h > 0``.
        exact: Use rational arithmetic; ``F`` must be nilpotent.

    Returns:
        ``(A, Q)``. In floating point ``Q`` is the mean of ``B A'`` and its
        transpose, which differ by rounding only.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the shapes do not fit, ``diffusion`` is not
            symmetric, ``step`` is not positive and finite, or ``exact`` is
            set for a drift that is not nilpotent.

    Equation:
        [EQ-LINALG-LTI-002].

    References:
        [REF-VAN-LOAN-1978], [REF-SARKKA-2013].

    """
    use_exact = bool(exact)
    f, q = _checked_equation(drift, diffusion, use_exact)
    size = len(f)
    if isinstance(step, bool) or not isinstance(step, Real):
        raise TypeError("step must be a real number")
    h: Number = (
        (step if isinstance(step, Fraction) else Fraction(step))
        if use_exact
        else float(step)
    )
    if not (h > 0 and (use_exact or math.isfinite(cast(float, h)))):
        raise ValueError(f"step must be positive and finite, got {step!r}")
    zero: Number = Fraction(0) if use_exact else 0.0
    block: _Rows = [[zero] * (2 * size) for _ in range(2 * size)]
    for i in range(size):
        for j in range(size):
            block[i][j] = f[i][j] * h
            block[i][size + j] = q[i][j] * h
            block[size + i][size + j] = -f[j][i] * h
    exponential = matrix_exponential(block, exact=use_exact)
    transition: _Rows = [list(row[:size]) for row in exponential[:size]]
    upper: _Rows = [list(row[size:]) for row in exponential[:size]]
    transposed: _Rows = [[transition[j][i] for j in range(size)] for i in range(size)]
    product = _matmul(upper, transposed, use_exact)
    noise: _Table
    if use_exact:
        noise = product
    else:
        noise = [
            [
                0.5 * (cast(float, product[i][j]) + cast(float, product[j][i]))
                for j in range(size)
            ]
            for i in range(size)
        ]
    return _freeze(transition), _freeze(noise)


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _solve_linear(system: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve a square linear system of rational numbers by elimination.

    Raises:
        ArithmeticError: If the system is singular.

    References:
        [REF-GOLUB-VANLOAN-2013]. No equation of the registry is evaluated.

    """
    size = len(system)
    rows = [row[:] + [value] for row, value in zip(system, rhs, strict=True)]
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda r: abs(rows[r][column]))
        if rows[pivot_row][column] == 0:
            raise ArithmeticError("the linear system is singular")
        if pivot_row != column:
            rows[column], rows[pivot_row] = rows[pivot_row], rows[column]
        pivot = rows[column][column]
        for r in range(column + 1, size):
            if rows[r][column] == 0:
                continue
            ratio = rows[r][column] / pivot
            for k in range(column, size + 1):
                rows[r][k] = rows[r][k] - ratio * rows[column][k]
    solution = [Fraction(0)] * size
    for index in range(size - 1, -1, -1):
        row = rows[index]
        tail = sum(map(mul, row[index + 1 : size], solution[index + 1 :]), Fraction(0))
        solution[index] = (row[size] - tail) / row[index]
    return solution


@_equation("EQ-LINALG-LTI-003")
@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _rational_lyapunov(f: _Table, q: _Table) -> _Rows:
    """Solve the Lyapunov equation in rational arithmetic, entry by entry.

    Raises:
        ArithmeticError: If the equation has no unique solution.

    References:
        [EQ-LINALG-LTI-003], [REF-GOLUB-VANLOAN-2013].

    """
    size = len(f)
    pairs = [(i, j) for i in range(size) for j in range(i, size)]
    position = {pair: index for index, pair in enumerate(pairs)}
    system = [[Fraction(0)] * len(pairs) for _ in pairs]
    for row, (i, j) in zip(system, pairs, strict=True):
        # (F P)_ij = sum_k F_ik P_kj and (P F')_ij = sum_k P_ik F_jk.
        for k in range(size):
            row[position[(k, j) if k <= j else (j, k)]] += Fraction(f[i][k])
            row[position[(i, k) if i <= k else (k, i)]] += Fraction(f[j][k])
    entries = _solve_linear(system, [-Fraction(q[i][j]) for i, j in pairs])
    solution: _Rows = [[Fraction(0)] * size for _ in range(size)]
    for (i, j), value in zip(pairs, entries, strict=True):
        solution[i][j] = solution[j][i] = value
    return solution


@dataclass(frozen=True, slots=True)
class _Triangle:
    """The equation ``A P + P A' = C`` for a fixed matrix ``A = U T U*``.

    Attributes:
        matrix: ``A``.
        t: The upper triangular matrix ``T``.
        turned: ``-T*`` with rows and columns in reversed order, which makes it upper
            triangular again.
        u: ``U``.
        adjoint: ``U*``.
        doubtful: Whether two eigenvalues sum to zero up to rounding errors of ``A``.

    References:
        [EQ-LINALG-LTI-003], [EQ-SPEC-SCHUR-002], [REF-BARTELS-STEWART-1972].

    """

    matrix: _Floats
    t: _Complex
    turned: _Complex
    u: _Complex
    adjoint: _Complex
    doubtful: bool

    @classmethod
    @_equation("EQ-LINALG-LTI-003")
    @_equation("EQ-SPEC-SCHUR-001")
    def of(cls, a: _Floats) -> _Triangle:
        """Return the triangular form of an equation.

        Raises:
            ArithmeticError: If two eigenvalues sum to zero.

        References:
            [EQ-LINALG-LTI-003], [EQ-SPEC-SCHUR-001].

        """
        n = len(a)
        t, u = complex_triangle(*real_schur(a, True))
        heads = [row[i] for i, row in enumerate(t)]
        least = min([abs(v + w.conjugate()) for v in heads for w in heads])
        if least == 0.0:
            raise ArithmeticError("two eigenvalues of the drift sum to zero")
        backwards = range(n - 1, -1, -1)
        turned = [[-t[j][i].conjugate() for j in backwards] for i in backwards]
        adjoint = [[v.conjugate() for v in column] for column in zip(*u, strict=True)]
        return cls(a, t, turned, u, adjoint, least <= 4.0 * n * _EPSILON * _largest(a))

    @_equation("EQ-SPEC-SCHUR-002")
    @_source("REF-BARTELS-STEWART-1972", where=None, relation="background")
    def solved(self, goal: _Floats) -> _Floats:
        """Return the symmetric solution, with the errors of the triangular form.

        ``Y = U* P U`` solves ``T Y + Y T* = U* C U``, one entry after the other.

        References:
            [EQ-SPEC-SCHUR-002], [REF-BARTELS-STEWART-1972].

        """
        rows = [list(map(complex, row)) for row in goal]
        inside = product(product(self.adjoint, rows), self.u)
        y = triangular_sylvester(self.t, self.turned, [row[::-1] for row in inside])
        x = product(product(self.u, [row[::-1] for row in y]), self.adjoint)
        return tuple(
            [
                tuple(
                    [0.5 * (a.real + b.real) for a, b in zip(row, other, strict=True)]
                )
                for row, other in zip(x, zip(*x, strict=True), strict=True)
            ]
        )

    @_equation("EQ-LINALG-LTI-003")
    @_equation("EQ-LINALG-EXACT-001")
    def refined(self, goal: _Floats, careful: bool) -> _Floats:
        """Return the solution, corrected with its residual until it is settled.

        Args:
            goal: ``C``.
            careful: Whether the last residual must be one with exact products.

        Raises:
            ArithmeticError: If the corrections do not become small. The equation is
                singular then, or too close to it for the triangular form.

        References:
            [EQ-LINALG-LTI-003], [EQ-LINALG-EXACT-001]. If ``T`` belongs to ``A + E``,
            a correction is the error times the relative size of ``E``.

        """
        found = self.solved(goal)
        minus = tuple([tuple([-v for v in row]) for row in self.matrix])
        factors = (minus, tuple(zip(*minus, strict=True)))
        for step in range(_MOST_CORRECTIONS):
            if not all(map(math.isfinite, chain.from_iterable(found))):
                break
            if step == 0 and not careful:
                image = matmul(self.matrix, found)
                rest = tuple(
                    [
                        tuple([c - (x + y) for c, x, y in zip(*rows, strict=True)])
                        for rows in zip(
                            goal, image, zip(*image, strict=True), strict=True
                        )
                    ]
                )
            else:
                rest = rounded_products(
                    goal, ((factors[0], found), (found, factors[1]))
                )
            more = self.solved(rest)
            settled = _is_settled(found, more)
            found = tuple(
                [
                    tuple([a + b for a, b in zip(row, extra, strict=True)])
                    for row, extra in zip(found, more, strict=True)
                ]
            )
            if settled:
                return found
        raise ArithmeticError("the solution has no certain digits")


@_equation("EQ-LINALG-LTI-003")
def _is_settled(found: _Floats, more: _Floats) -> bool:
    """Return whether a correction is small beside the sizes of the states.

    The size of a state is the root of its entry on the diagonal, as for a covariance,
    or the share of its row in the largest entry. States with small variances therefore
    get their digits as well.

    References:
        [EQ-LINALG-LTI-003]. No equation is evaluated.

    """
    rows = [max(map(abs, row)) for row in found]
    root = math.sqrt(max(rows))
    if root == 0.0:
        return _largest(more) == 0.0
    sizes = [
        max(math.sqrt(abs(row[i])), top / root)
        for i, (row, top) in enumerate(zip(found, rows, strict=True))
    ]
    least = _NOTHING * root * root
    return all(
        abs(v) <= _SETTLED * max(one * two, abs(p)) + least
        for row, extra, one in zip(found, more, sizes, strict=True)
        for p, v, two in zip(row, extra, sizes, strict=True)
    )


@_equation("EQ-LINALG-LTI-003")
@_equation("EQ-LINALG-BAL-001")
@_source("REF-BARTELS-STEWART-1972", where=None, relation="background")
def _by_triangles(
    f: _Floats, q: _Floats, *, careful: bool = False
) -> tuple[_Floats, list[int], int]:
    """Solve the Lyapunov equation in the coordinates in which ``F`` is triangular.

    The states get units in which the numbers of ``F`` are comparable, all of them
    powers of two, and those with large numbers come first: what is small stands at the
    end of the triangular form, where the rounding errors are small as well.

    If two eigenvalues sum nearly to zero, the equation is solved for a second
    right-hand side in which no direction is missing. The corrections become small for
    it only if the equation has a unique solution.

    Args:
        f: The drift.
        q: The diffusion.
        careful: Whether every solution must pass a test with exact products.

    Returns:
        ``Y``, the exponents ``k`` of the units and a common exponent ``e``:
        ``P_ij = Y_ij 2^(k_i + k_j + e)``.

    Raises:
        ArithmeticError: If the equation has no unique solution up to rounding errors.

    References:
        [EQ-LINALG-LTI-003], [EQ-LINALG-BAL-001], [REF-BARTELS-STEWART-1972].

    """
    n = len(f)
    balanced, units, common = _prepared(f)
    order = sorted(range(n), key=lambda i: -max(map(abs, balanced[i])))
    equation = _Triangle.of(
        tuple([tuple([balanced[i][j] for j in order]) for i in order])
    )
    if equation.doubtful:
        equation.refined(_any_symmetric(n), True)
    # Very small numbers of the diffusion are not lost in the new units.
    tops = [
        math.frexp(v)[1] - i - j
        for row, i in zip(q, units, strict=True)
        for v, j in zip(row, units, strict=True)
        if v
    ]
    top = max(tops, default=0)
    goal = tuple(
        [
            tuple([-math.ldexp(q[i][j], -units[i] - units[j] - top) for j in order])
            for i in order
        ]
    )
    found = equation.refined(goal, careful)
    back = sorted(range(n), key=order.__getitem__)
    return (
        tuple([tuple([found[i][j] for j in back]) for i in back]),
        list(units),
        top - common,
    )


@_equation("EQ-LINALG-LTI-003")
def _any_symmetric(size: int) -> _Floats:
    """Return a symmetric matrix that has a part in every direction.

    Its numbers are random, but always the same ones. Numbers with a rule are not good
    enough: a matrix of whole numbers can have an eigenvector that the rule gives zero.

    References:
        [EQ-LINALG-LTI-003]. No equation is evaluated.

    """
    stream = random.Random(1)
    rows = [[stream.uniform(0.5, 1.5) for _ in range(size)] for _ in range(size)]
    return tuple(
        [tuple([rows[min(i, j)][max(i, j)] for j in range(size)]) for i in range(size)]
    )


@_equation("EQ-LINALG-LTI-003")
def _in_units(y: _Floats, units: Sequence[int], common: int) -> _Floats:
    """Return ``y_ij 2^(k_i + k_j + e)``.

    Raises:
        OverflowError: If a number is too large.

    References:
        [EQ-LINALG-LTI-003]. No equation is evaluated.

    """
    return tuple(
        [
            tuple(
                [math.ldexp(v, i + j + common) for v, j in zip(row, units, strict=True)]
            )
            for row, i in zip(y, units, strict=True)
        ]
    )


@_equation("EQ-LINALG-LTI-003")
def _largest(rows: Sequence[Sequence[float]]) -> float:
    """Return the largest absolute entry of a matrix.

    References:
        [EQ-LINALG-LTI-003]. No equation is evaluated.

    """
    return max([abs(v) for row in rows for v in row])


@_equation("EQ-LINALG-LTI-003")
def _solution(
    f: _Table, q: _Table, exact: bool, careful: bool
) -> tuple[_Table, _Table]:
    """Return the solution, and the same in units in which its numbers are comparable.

    Raises:
        ValueError: If the equation has no unique solution.
        OverflowError: If an entry of the solution is too large for a float.

    References:
        [EQ-LINALG-LTI-003]. The equation is solved by one of the two ways.

    """
    try:
        if exact:
            found = _rational_lyapunov(f, q)
            return found, found
        y, units, common = _by_triangles(
            cast(_Floats, tuple(map(tuple, f))),
            cast(_Floats, tuple(map(tuple, q))),
            careful=careful,
        )
        return _in_units(y, units, common), y
    except OverflowError:
        raise OverflowError(
            "the solution of the Lyapunov equation leaves the range of floating point"
        ) from None
    except ArithmeticError as error:
        limit = "" if exact else " up to rounding errors"
        raise ValueError(
            "the Lyapunov equation has no unique solution: two eigenvalues of "
            f"the drift sum to zero{limit}"
        ) from error


@_equation("EQ-LINALG-LTI-003")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 7.6, Algorithm 7.6.2 and pp. 398-400",
    review="locator_checked",
    relation="background",
    note=(
        "Discusses the Lyapunov equation as a special case of the Sylvester "
        "equation, which the library solves with triangular matrices as well."
    ),
)
@_source("REF-BARTELS-STEWART-1972", where=None, relation="background")
@_source(
    "REF-SARKKA-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "No continuous-time Lyapunov solver or matching equation-based "
        "algorithm was located in this edition."
    ),
)
@_scientific_method(
    "uncertis.solve_continuous_lyapunov",
    operation="numerics.lti.continuous_lyapunov_solve",
)
def solve_continuous_lyapunov(
    drift: Sequence[Sequence[float | Fraction]],
    diffusion: Sequence[Sequence[float | Fraction]],
    *,
    exact: bool = False,
) -> MatrixResult:
    """Return the symmetric solution ``P`` of ``F P + P F' + Q_c = 0``.

    In floating point the equation is solved in the coordinates in which ``F`` is
    triangular, and the solution is corrected once with its residual. In rational
    arithmetic it is a linear system for the entries ``P_ij`` with ``i <= j``.

    Args:
        drift: ``F``, square.
        diffusion: ``Q_c``, symmetric, of the same size.
        exact: Use rational arithmetic.

    Returns:
        ``P`` as rows, symmetric by construction. It is a covariance only
        for a stable ``F`` and a positive semidefinite ``Q_c``; that is not
        checked here.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the shapes do not fit, ``diffusion`` is not
            symmetric, or the equation has no unique solution (two
            eigenvalues of ``F`` sum to zero, in floating point up to rounding
            errors).
        OverflowError: If an entry of the solution is too large for a float.

    Equation:
        [EQ-LINALG-LTI-003].

    References:
        [REF-SARKKA-2013], [REF-GOLUB-VANLOAN-2013], [REF-BARTELS-STEWART-1972].

    """
    use_exact = bool(exact)
    f, q = _checked_equation(drift, diffusion, use_exact)
    return _freeze(_solution(f, q, use_exact, False)[0])


@_equation("EQ-LINALG-LTI-003")
@_source(
    "REF-SARKKA-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The cited edition's discrete-time treatment does not establish this "
        "continuous-time Lyapunov residual."
    ),
)
@_scientific_method(
    "uncertis.lyapunov_residual", operation="numerics.lti.lyapunov_equation_residual"
)
def lyapunov_residual(
    drift: Sequence[Sequence[float | Fraction]],
    diffusion: Sequence[Sequence[float | Fraction]],
    solution: Sequence[Sequence[float | Fraction]],
    *,
    exact: bool = False,
) -> Number:
    """Return the largest absolute entry of ``F P + P F' + Q_c``.

    Args:
        drift: ``F``.
        diffusion: ``Q_c``.
        solution: ``P``.
        exact: Use rational arithmetic.

    Returns:
        The residual; zero for an exact solution in rational arithmetic.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the shapes do not fit.

    Equation:
        [EQ-LINALG-LTI-003].

    References:
        [REF-SARKKA-2013].

    """
    use_exact = bool(exact)
    f = _square(drift, use_exact, "drift")
    q = _square(diffusion, use_exact, "diffusion")
    p = _square(solution, use_exact, "solution")
    size = len(f)
    if len(q) != size or len(p) != size:
        raise ValueError("drift, diffusion and solution must have one size")
    worst: Number = Fraction(0) if use_exact else 0.0
    for i in range(size):
        for j in range(size):
            value = _total(
                [f[i][k] * p[k][j] for k in range(size)]
                + [p[i][k] * f[j][k] for k in range(size)]
                + [q[i][j]],
                use_exact,
            )
            worst = max(worst, _magnitude(value))
    return worst


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
@_source("REF-HIGHAM-2002", where=None, relation="background")
def _semidefinite_defect(matrix: _Table, exact: bool) -> Number:
    """Return how far a symmetric matrix is from positive semidefinite.

    Symmetric elimination with the largest remaining diagonal entry as the
    pivot. The value returned is zero when every pivot is nonnegative and
    the block left after the last positive pivot vanishes, and otherwise the
    size of the violation found. In floating point every state is measured by
    the root of its own variance, so that a negative one cannot hide behind a
    large one of another state, and the tolerance is ``64 n eps``. A state
    whose variance is nothing beside the largest one must have covariances to
    match.

    References:
        [REF-GOLUB-VANLOAN-2013], [REF-HIGHAM-2002]. No equation of the
        registry is evaluated.

    """
    if exact:
        return _elimination_defect([list(row) for row in matrix], 0)
    floats = cast(_Floats, matrix)
    top = _largest(floats)
    if top == 0.0:
        return 0.0
    least = _NOTHING * top
    roots = [math.sqrt(max(abs(row[i]), least)) for i, row in enumerate(floats)]
    scaled = [
        [v / a / b for v, b in zip(row, roots, strict=True)]
        for row, a in zip(floats, roots, strict=True)
    ]
    seen = [i for i, row in enumerate(floats) if abs(row[i]) > least]
    for i, row in enumerate(scaled):
        if i not in seen and max(map(abs, row)) > 1.0:
            return max(map(abs, row))
    work: _Rows = [[scaled[i][j] for j in seen] for i in seen]
    return _elimination_defect(work, 64 * len(matrix) * _EPSILON)


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
@_source("REF-HIGHAM-2002", where=None, relation="background")
def _elimination_defect(work: _Rows, tolerance: Number) -> Number:
    """Return the first negative pivot of an elimination, or what is left at its end.

    Args:
        work: A symmetric matrix; it is changed.
        tolerance: Size of a number that counts as zero.

    References:
        [REF-GOLUB-VANLOAN-2013], [REF-HIGHAM-2002]. No equation of the
        registry is evaluated.

    """
    remaining = list(range(len(work)))
    while remaining:
        best = max(remaining, key=lambda index: work[index][index])
        pivot = work[best][best]
        if pivot < -tolerance:
            return -pivot
        if pivot <= tolerance:
            worst = max(_magnitude(work[i][j]) for i in remaining for j in remaining)
            return worst if worst > tolerance else 0
        remaining.remove(best)
        for i in remaining:
            ratio = work[i][best] / pivot
            for j in remaining:
                work[i][j] = work[i][j] - ratio * work[best][j]
    return 0


@_equation("EQ-LINALG-LTI-003")
@_source(
    "REF-SARKKA-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The cited edition does not give the stationary covariance equation for "
        "the continuous-time diffusion used by this function."
    ),
)
@_scientific_method(
    "uncertis.stationary_covariance",
    operation="numerics.linalg.stationary_covariance_solve",
)
def stationary_covariance(
    drift: Sequence[Sequence[float | Fraction]],
    diffusion: Sequence[Sequence[float | Fraction]],
    *,
    exact: bool = False,
) -> MatrixResult:
    """Return the stationary covariance of ``dx = F x dt + dw``.

    The Lyapunov equation is solved and the solution is accepted only when
    it is positive semidefinite: exactly in rational arithmetic, and to the
    tolerance ``64 n eps`` in floating point, where every state is measured by the
    root of its own variance. A solution that is not is refused, never repaired.

    Args:
        drift: ``F``, square.
        diffusion: ``Q_c``, symmetric, of the same size.
        exact: Use rational arithmetic.

    Returns:
        ``P`` as rows.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the equation has no unique solution, or its solution
            is not positive semidefinite (the drift is not stable or the
            diffusion is not positive semidefinite).
        OverflowError: If an entry of the solution is too large for a float.

    Equation:
        [EQ-LINALG-LTI-003].

    References:
        [REF-SARKKA-2013].

    """
    use_exact = bool(exact)
    f, q = _checked_equation(drift, diffusion, use_exact)
    solution, comparable = _solution(f, q, use_exact, True)
    defect = _semidefinite_defect(comparable, use_exact)
    if defect > 0:
        raise ValueError(
            "the solution of the Lyapunov equation is not positive "
            f"semidefinite (violation {defect!r}): the drift is not stable or "
            "the diffusion is not positive semidefinite, so the system has no "
            "stationary covariance"
        )
    return _freeze(solution)
