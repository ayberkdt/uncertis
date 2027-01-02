"""Products of complex matrices, given as lists of rows, and triangular equations.

The Lyapunov equation and the functions of matrices are both solved in coordinates in
which a matrix is triangular.

References:
    [EQ-SPEC-SCHUR-001], [EQ-SPEC-SCHUR-002], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

from collections.abc import Sequence
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis.core.kernels import compiled as _compiled

Rows = list[list[complex]]


@_compiled("complex_product")
@_equation("EQ-SPEC-SCHUR-001")
def product(a: Sequence[Sequence[complex]], b: Sequence[Sequence[complex]]) -> Rows:
    """Return ``A B``.

    References:
        [EQ-SPEC-SCHUR-001]. No other equation is evaluated.

    """
    columns = list(zip(*b, strict=True))
    return [[sum(map(mul, row, c)) for c in columns] for row in a]


@_compiled("triangular_sylvester")
@_equation("EQ-SPEC-SCHUR-002")
def triangular_sylvester(
    a: Sequence[Sequence[complex]],
    b: Sequence[Sequence[complex]],
    c: Sequence[Sequence[complex]],
) -> Rows:
    """Return ``X`` with ``A X - X B = C`` for upper triangular ``A`` and ``B``.

    References:
        [EQ-SPEC-SCHUR-002]. No other equation is evaluated.

    """
    p, r = len(a), len(b)
    x: Rows = [[] for _ in range(p)]
    for j in range(r):
        column = [b[k][j] for k in range(j)]
        pole = b[j][j]
        below: list[complex] = []  # The entries of X under the present one.
        for i in range(p - 1, -1, -1):
            rest = c[i][j]
            if below:
                rest -= sum(map(mul, a[i][i + 1 :], below))
            if column:
                rest += sum(map(mul, x[i], column))
            gap = a[i][i] - pole
            if gap == 0.0:
                raise ArithmeticError("two eigenvalues that must differ are equal")
            below.insert(0, rest / gap)
        for row, v in zip(x, below, strict=True):
            row.append(v)
    return x
