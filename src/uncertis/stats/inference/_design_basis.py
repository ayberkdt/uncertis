"""A design in orthogonal columns, and the way back to the columns of the caller.

The fitted values of a regression do not depend on the origin of a covariate, but the
coordinates in which it is computed do. With the calendar year as a covariate a change
of the slope can be undone by the intercept within one part in a hundred thousand. A
numerical second derivative in these two numbers says nothing about either of them, and
an optimizer goes along a narrow valley.

The fits that need derivatives therefore work with orthogonal combinations of the
columns, and give coefficients and covariances in the columns of the caller.

References:
    [EQ-LINALG-009], [EQ-REG-BASIS-001].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    householder_qr,
    identity,
    matvec,
    sandwich,
)


@dataclass(frozen=True, slots=True)
class DesignBasis:
    """A design ``X = Z R`` with orthogonal columns of ``Z`` of mean square one.

    Attributes:
        rows: ``Z``, empty for several designs together.
        triangle: ``R``.
        back: Its inverse.

    References:
        [EQ-REG-BASIS-001].

    """

    rows: Matrix
    triangle: Matrix
    back: Matrix

    @classmethod
    @_equation("EQ-LINALG-009")
    @_equation("EQ-REG-BASIS-001")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 5.2", relation="background")
    def of(cls, design: Matrix) -> DesignBasis:
        """Return the basis of a design, the design itself if it has no full rank.

        References:
            [EQ-LINALG-009], [EQ-REG-BASIS-001], [REF-GOLUB-VANLOAN-2013, Section 5.2].

        """
        unit = identity(len(design[0]))
        if len(design) < len(design[0]):
            return cls(design, unit, unit)
        factor = householder_qr(design)
        if not factor.full_rank:
            return cls(design, unit, unit)
        size = math.sqrt(len(design))
        return cls(
            tuple(tuple(size * v for v in row) for row in factor.q),
            tuple(tuple(v / size for v in row) for row in factor.r),
            tuple(tuple(v * size for v in row) for row in factor.r_inverse()),
        )

    @classmethod
    @_equation("EQ-REG-BASIS-001")
    def joined(cls, parts: Sequence[DesignBasis], others: int = 0) -> DesignBasis:
        """Return the basis of the coefficients of several designs, one after the other.

        Args:
            parts: The designs.
            others: Number of further parameters at the end, which stay as they are.

        References:
            [EQ-REG-BASIS-001].

        """
        return cls(
            (),
            _diagonal([part.triangle for part in parts], others),
            _diagonal([part.back for part in parts], others),
        )

    @_equation("EQ-REG-BASIS-001")
    def inner(self, coefficients: Sequence[float]) -> Vector:
        """Return ``R beta``, the coefficients of the orthogonal columns.

        References:
            [EQ-REG-BASIS-001].

        """
        return matvec(self.triangle, tuple(coefficients))

    @_equation("EQ-REG-BASIS-001")
    def outer(self, coefficients: Sequence[float]) -> Vector:
        """Return ``R^-1 gamma``, the coefficients of the columns of the caller.

        References:
            [EQ-REG-BASIS-001].

        """
        return matvec(self.back, tuple(coefficients))

    @_equation("EQ-REG-BASIS-001")
    def covariance(self, inner: Matrix) -> Matrix:
        """Return ``R^-1 C R^-T``.

        References:
            [EQ-LINALG-007], [EQ-REG-BASIS-001].

        """
        return sandwich(self.back, inner)


@_equation("EQ-REG-BASIS-001")
def _diagonal(blocks: Sequence[Matrix], others: int) -> Matrix:
    """Return a matrix with these blocks and further ones on its diagonal.

    References:
        [EQ-REG-BASIS-001]. No equation is evaluated.

    """
    whole = [*blocks, *[((1.0,),)] * others]
    size = sum(map(len, whole))
    rows: list[Vector] = []
    for block in whole:
        before = len(rows)
        rows += [
            (0.0,) * before + row + (0.0,) * (size - before - len(row)) for row in block
        ]
    return tuple(rows)
