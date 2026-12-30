"""Sums of products of matrices whose entries are rounded only once.

The residual of a nearly correct solution of a matrix equation is a small difference of
large products. Only without their rounding errors can it improve the solution.

References:
    [EQ-LINALG-EXACT-001], [EQ-NUM-DD-001], [REF-DEKKER-1971].

"""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._exact import two_product
from uncertis.core.kernels import compiled as _compiled

Matrix = tuple[tuple[float, ...], ...]


@_compiled("rounded_products")
@_equation("EQ-LINALG-EXACT-001")
@_equation("EQ-NUM-DD-001")
@_source("REF-DEKKER-1971", where=None, relation="background")
def rounded_products(
    start: Matrix, factors: tuple[tuple[Matrix, Matrix], ...]
) -> Matrix:
    """Return ``S + A_1 B_1 + A_2 B_2 + ...`` with a single rounding of every entry.

    Every product is split into its rounded value and its error, and the sum of all of
    them is formed exactly. The error of a product below ``1e-290`` is no float, so
    such a product is rounded twice.

    Args:
        start: The matrix ``S``.
        factors: Pairs of matrices whose products have the shape of ``S``.

    References:
        [EQ-LINALG-EXACT-001], [EQ-NUM-DD-001], [REF-DEKKER-1971].

    """
    pairs = [(a, tuple(zip(*b, strict=True))) for a, b in factors]
    found = []
    for i, line in enumerate(start):
        row = []
        for j, value in enumerate(line):
            terms = [value]
            for a, columns in pairs:
                for x, y in zip(a[i], columns[j], strict=True):
                    terms += two_product(x, y)
            row.append(math.fsum(terms))
        found.append(tuple(row))
    return tuple(found)
