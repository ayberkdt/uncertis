"""Functions on a surface: the Laplace operator, its spectrum, and heat in balance.

A function that is given at the points of a surface and linear in every triangle has a
gradient in every triangle. The products of the gradients give a sparse matrix with the
cotangents of the angles as entries ([EQ-NUM-SURFLAP-001]). It is the Laplace operator
of the surface: it does not see how the surface lies in space, only its lengths.

Its eigenfunctions are the tones of the surface, on a sphere the spherical harmonics
([EQ-NUM-SURFLAP-002]). They are used for smoothing, for comparing shapes, and as basis
functions.

Main entry points:
    ``stiffness``, ``mass_matrix``, ``masses``: the matrices of the finite element
        method.
    ``surface_spectrum``: the lowest eigenvalues with their functions.
    ``balanced``: the state of balance for given sources (the equation of Poisson).
    ``surface_gradient``: gradients in the triangles.

Assumptions:
    A checked :class:`~uncertis.numerics.surfaces.TriangleSurface`. At a border nothing
    flows out.

Common pitfalls:
    - The error falls with the square of the size of the triangles. Angles near a half
      turn spoil the results.
    - The operator is positive: it is minus the usual Laplace operator.
    - Eigenvalues that belong together, like three times two on a sphere, are only
      nearly equal, and their functions are some basis of the same space.

Guide: docs/foundations/triangle-surfaces.md

References:
    [EQ-NUM-SURFLAP-001], [EQ-NUM-SURFLAP-002], [EQ-NUM-SURFLAP-003], [REF-DZIUK-1988],
    [REF-MEYER-ETAL-2003].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    finite_real,
    integer_at_least,
    positive_real,
)
from uncertis.numerics.linalg.dense import symmetric_eigen
from uncertis.numerics.linalg.sparse import COOBuilder, CSRMatrix
from uncertis.numerics.linalg.sparse_factorization import (
    SparseCholeskyFactorization,
    sparse_cholesky,
)
from uncertis.numerics.surfaces.mesh import Point3, TriangleSurface, _cross, _minus

__all__ = [
    "SurfaceSpectrum",
    "balanced",
    "mass_matrix",
    "masses",
    "stiffness",
    "surface_gradient",
    "surface_spectrum",
]


@_equation("EQ-NUM-SURFLAP-001")
@_source("REF-DZIUK-1988", where=None, relation="background")
@_scientific_method("uncertis.stiffness", operation="numerics.surfaces.stiffness")
def stiffness(surface: TriangleSurface) -> CSRMatrix:
    """Return the matrix of the products of the gradients.

    Every edge has half of the sum of the cotangents of the angles that lie opposite to
    it. The rows add up to zero.

    Equation:
        [EQ-NUM-SURFLAP-001].

    References:
        [EQ-NUM-SURFLAP-001], [REF-DZIUK-1988].

    """
    weights: dict[tuple[int, int], list[float]] = {e: [] for e in surface.edges}
    for triangle, corners in zip(surface.triangles, surface.cotangents, strict=True):
        for k in range(3):
            i, j = triangle[(k + 1) % 3], triangle[(k + 2) % 3]
            weights[min(i, j), max(i, j)].append(0.5 * corners[k])
    size = len(surface.points)
    diagonal: list[list[float]] = [[] for _ in range(size)]
    builder = COOBuilder((size, size))
    for (i, j), shares in weights.items():
        weight = math.fsum(shares)
        builder.add(i, j, -weight)
        builder.add(j, i, -weight)
        diagonal[i].append(weight)
        diagonal[j].append(weight)
    for i, row in enumerate(diagonal):
        builder.add(i, i, math.fsum(row))
    return builder.to_csr()


@_equation("EQ-NUM-SURFLAP-001")
@_source("REF-DZIUK-1988", where=None, relation="background")
@_scientific_method("uncertis.masses", operation="numerics.surfaces.masses")
def masses(surface: TriangleSurface) -> tuple[float, ...]:
    """Return a third of the area of the neighbouring triangles for every point.

    These are the row sums of the products of the hat functions.

    References:
        [EQ-NUM-SURFLAP-001], [REF-DZIUK-1988].

    """
    shares: list[list[float]] = [[] for _ in surface.points]
    for triangle, area in zip(surface.triangles, surface.areas, strict=True):
        for point in triangle:
            shares[point].append(area / 3.0)
    return tuple(map(math.fsum, shares))


@_equation("EQ-NUM-SURFLAP-001")
@_source("REF-DZIUK-1988", where=None, relation="background")
@_scientific_method("uncertis.mass_matrix", operation="numerics.surfaces.mass_matrix")
def mass_matrix(surface: TriangleSurface, spread: float = 0.5) -> CSRMatrix:
    """Return the matrix of the products of functions on the surface.

    With ``spread=1`` the entries are the integrals of the products of the hat
    functions, with ``spread=0`` they are the :func:`masses` on the diagonal. The mean
    of both is the best partner of :func:`stiffness`: on an even mesh the largest errors
    of the two matrices cancel.

    Raises:
        ValueError: If the spread is not between zero and one.

    Equation:
        [EQ-NUM-SURFLAP-001].

    References:
        [EQ-NUM-SURFLAP-001], [REF-DZIUK-1988]. The mean is explained in section 24 of
        docs/research/information-and-geometry/derivations.md.

    """
    share = finite_real(spread, "spread")
    if not 0.0 <= share <= 1.0:
        raise ValueError("spread must be between zero and one")
    weights: dict[tuple[int, int], list[float]] = {}
    for triangle, area in zip(surface.triangles, surface.areas, strict=True):
        for i in triangle:
            own = area * (4.0 - 2.0 * share) / 12.0
            weights.setdefault((i, i), []).append(own)
            for j in triangle:
                if i != j and share > 0.0:
                    weights.setdefault((i, j), []).append(area * share / 12.0)
    builder = COOBuilder((len(surface.points),) * 2)
    for (i, j), shares in weights.items():
        builder.add(i, j, math.fsum(shares))
    return builder.to_csr()


@dataclass(frozen=True, slots=True)
class SurfaceSpectrum:
    """The lowest tones of a surface.

    Attributes:
        values: Eigenvalues in ascending order.
        functions: For every eigenvalue the function at the points. They are
            orthonormal with :func:`mass_matrix`.
        errors: Bounds of the distance from every value to an eigenvalue of the
            matrices, up to rounding. The error of the mesh is not included.

    References:
        [EQ-NUM-SURFLAP-002].

    """

    values: tuple[float, ...]
    functions: tuple[tuple[float, ...], ...]
    errors: tuple[float, ...]


@_equation("EQ-NUM-SURFLAP-001")
def _shifted(matrix: CSRMatrix, weights: CSRMatrix, shift: float) -> CSRMatrix:
    """Return ``matrix + shift * weights``.

    References:
        [EQ-NUM-SURFLAP-001].

    """
    builder = COOBuilder(matrix.shape)
    builder.extend(matrix.to_triplets())
    builder.extend((i, j, shift * v) for i, j, v in weights.to_triplets())
    return builder.to_csr()


@_equation("EQ-NUM-SURFLAP-002")
def _factored(matrix: CSRMatrix) -> SparseCholeskyFactorization:
    """Return the factorization of a positive definite matrix of a surface.

    Raises:
        ArithmeticError: If the matrix is not positive definite.

    References:
        [EQ-NUM-SURFLAP-002]. No equation is evaluated.

    """
    found = sparse_cholesky(matrix, "min_degree")
    if not found.converged:
        raise ArithmeticError("the matrix of the surface is not positive definite")
    return found


@_equation("EQ-NUM-SURFLAP-002")
@_source("REF-DZIUK-1988", where=None, relation="background")
@_scientific_method("uncertis.surface_spectrum", operation="numerics.surfaces.spectrum")
def surface_spectrum(
    surface: TriangleSurface, count: int, *, tolerance: float = 1e-8
) -> SurfaceSpectrum:
    """Return the lowest eigenvalues of the Laplace operator with their functions.

    The first one is zero for every connected part. The space of the lowest functions is
    found by repeated solutions with a shifted matrix, a block of functions at a time,
    so values that belong together are not missed.

    Args:
        surface: The surface.
        count: Number of eigenvalues.
        tolerance: Allowed error of the values, relative to the largest one.

    Raises:
        ArithmeticError: If the tolerance is not reached.
        ValueError: If there are fewer points than eigenvalues wanted.

    Equation:
        [EQ-NUM-SURFLAP-002].

    References:
        [EQ-NUM-SURFLAP-002], [REF-DZIUK-1988].

    """
    size = len(surface.points)
    wanted = integer_at_least(count, "count")
    positive_real(tolerance, "tolerance")
    if wanted > size:
        raise ValueError("a surface has not more eigenvalues than points")
    matrix, weights = stiffness(surface), mass_matrix(surface)
    width = min(size, 2 * wanted + 8)
    # A small part of the lowest eigenvalue that is not zero, by the law of Weyl.
    shift = 0.4 * math.pi / surface.area
    factor = _factored(_shifted(matrix, weights, shift))
    # Starting functions that no symmetry of the surface makes zero.
    block = [
        [math.sin((k + 1.0) * (i + 1.0) * 0.7390851332151607 + k) for i in range(size)]
        for k in range(width)
    ]
    for _ in range(300):
        block, loads = _orthonormal(block, weights)
        images = [list(factor.solve(load)) for load in loads]
        table = [[sum(map(mul, a, b)) for b in images] for a in loads]
        values, vectors = symmetric_eigen(
            tuple(
                tuple(0.5 * (table[i][j] + table[j][i]) for j in range(width))
                for i in range(width)
            )
        )
        order = sorted(range(width), key=values.__getitem__, reverse=True)
        mixes = [[row[k] for row in vectors] for k in order]
        turned = _mixed(mixes[:wanted], block)
        moved = _mixed(mixes, images)
        tops = [values[k] for k in order]
        found = [1.0 / v - shift for v in tops[:wanted]]
        # |B u - v u| bounds the distance of v to an eigenvalue of B.
        rests = [
            [b - v * a for a, b in zip(u, w, strict=True)]
            for u, w, v in zip(turned, moved, tops, strict=False)
        ]
        sizes = [
            math.sqrt(max(sum(map(mul, r, weights.matvec(r))), 0.0)) for r in rests
        ]
        errors = [
            r / v / (v - r) if r < v else math.inf
            for r, v in zip(sizes, tops, strict=False)
        ]
        if max(errors) <= tolerance * (found[-1] + shift):
            return SurfaceSpectrum(
                tuple(max(v, 0.0) for v in found),
                tuple(map(tuple, turned)),
                tuple(errors),
            )
        block = moved
    raise ArithmeticError("the eigenvalues did not reach the tolerance")


@_equation("EQ-NUM-SURFLAP-002")
def _mixed(mixes: list[list[float]], rows: list[list[float]]) -> list[list[float]]:
    """Return combinations of functions.

    References:
        [EQ-NUM-SURFLAP-002].

    """
    columns = list(zip(*rows, strict=True))
    return [[sum(map(mul, mix, column)) for column in columns] for mix in mixes]


@_equation("EQ-NUM-SURFLAP-002")
def _orthonormal(
    rows: list[list[float]], weights: CSRMatrix
) -> tuple[list[list[float]], list[list[float]]]:
    """Return an orthonormal basis of some functions, and the matrix times the basis.

    References:
        [EQ-NUM-SURFLAP-002]. Every function is projected twice.

    """
    found: list[list[float]] = []
    loads: list[list[float]] = []
    for row in rows:
        rest = row
        for _ in range(2):
            for basis, load in zip(found, loads, strict=True):
                share = sum(map(mul, load, rest))
                rest = [r - share * b for r, b in zip(rest, basis, strict=True)]
        image = weights.matvec(rest)
        length = math.sqrt(max(sum(map(mul, rest, image)), 0.0))
        if length == 0.0:
            raise ArithmeticError("the starting functions are not independent")
        found.append([v / length for v in rest])
        loads.append([v / length for v in image])
    return found, loads


@_equation("EQ-NUM-SURFLAP-003")
@_source("REF-DZIUK-1988", where=None, relation="background")
@_scientific_method("uncertis.balanced", operation="numerics.surfaces.balance")
def balanced(surface: TriangleSurface, sources: Sequence[float]) -> tuple[float, ...]:
    """Return the state of balance for sources and sinks at the points.

    The result ``u`` solves ``stiffness . u = sources``. It is a temperature if the
    sources are powers over the conductivity. Its mean over every part is zero.

    Args:
        surface: The surface.
        sources: What enters at every point. The sum over every connected part must be
            zero, because nothing leaves the surface.

    Raises:
        ValueError: If the sources do not cancel or have the wrong length.

    Equation:
        [EQ-NUM-SURFLAP-003].

    References:
        [EQ-NUM-SURFLAP-003], [REF-DZIUK-1988].

    """
    given = list(map(float, sources))
    finite_entries(given, "sources")
    if len(given) != len(surface.points):
        raise ValueError("one source is needed for every point")
    weights = masses(surface)
    for part in surface.parts:
        left = math.fsum(given[p] for p in part)
        if abs(left) > 1e-9 * math.fsum(abs(given[p]) for p in part):
            raise ValueError("the sources of a part must add up to zero")
    # One point of every part is held at zero; the balance there follows from the sum.
    held = {part[0] for part in surface.parts}
    matrix = stiffness(surface)
    free = [p for p in range(len(given)) if p not in held]
    found = [0.0] * len(given)
    if free:
        solved = _factored(matrix.submatrix(free, free)).solve([given[p] for p in free])
        for p, value in zip(free, solved, strict=True):
            found[p] = value
    for part in surface.parts:
        mean = math.fsum(weights[p] * found[p] for p in part)
        mean /= math.fsum(weights[p] for p in part)
        for p in part:
            found[p] -= mean
    return tuple(found)


@_equation("EQ-NUM-SURFLAP-001")
@_scientific_method("uncertis.surface_gradient", operation="numerics.surfaces.gradient")
def surface_gradient(
    surface: TriangleSurface, values: Sequence[float]
) -> tuple[Point3, ...]:
    """Return the gradient of a function in every triangle.

    References:
        [EQ-NUM-SURFLAP-001].

    """
    if len(values) != len(surface.points):
        raise ValueError("one value is needed for every point")
    found = []
    for (a, b, c), normal, area in zip(
        surface.triangles, surface.normals, surface.areas, strict=True
    ):
        p, q, r = surface.points[a], surface.points[b], surface.points[c]
        total = [0.0, 0.0, 0.0]
        for value, side in (
            (values[a], _minus(r, q)),
            (values[b], _minus(p, r)),
            (values[c], _minus(q, p)),
        ):
            turned = _cross(normal, side)
            for k in range(3):
                total[k] += value * turned[k] / (2.0 * area)
        found.append((total[0], total[1], total[2]))
    return tuple(found)
