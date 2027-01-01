"""Flows along a surface: sources, whirls, and circulation around handles.

A flow is given by one number for every edge: the work along it. Every such flow has
exactly three parts that are orthogonal to each other ([EQ-NUM-SURFHODGE-001]):

- the slope of a potential, which runs from sources to sinks,
- a whirling part without sources, and
- a circulation without sources and without whirls. It exists only if the surface has
  handles or several borders, and there are as many independent ones as such loops.

A closed table of differences, like height differences or exchange rates around loops,
has the same parts: the first one is the consistent table that fits best.

Main entry points:
    ``edge_flow``: the work of a field of vectors along the edges.
    ``flow_parts``: the three parts of a flow.
    ``circulations``: a basis of the third part.

Assumptions:
    A checked :class:`~uncertis.numerics.surfaces.TriangleSurface`. Nothing flows
    through a border.

Common pitfalls:
    - The numbers belong to the edges in the order of ``surface.edges`` and are positive
      from the smaller to the larger point number.
    - The parts are orthogonal in the product of flows, not edge by edge.

Guide: docs/foundations/triangle-surfaces.md

References:
    [EQ-NUM-SURFHODGE-001], [EQ-NUM-SURFHODGE-002], [REF-MEYER-ETAL-2003].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import finite_entries
from uncertis.numerics.linalg.sparse import CSRMatrix
from uncertis.numerics.surfaces.mesh import TriangleSurface, _dot, _minus
from uncertis.numerics.surfaces.operators import _factored, stiffness

__all__ = ["FlowParts", "circulations", "edge_flow", "flow_parts"]

Flow = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class FlowParts:
    """The three parts of a flow along a surface.

    Attributes:
        potential: Potential at the points; its mean over every connected part is zero.
        slope: The part that is the slope of the potential.
        whirl: The part that has whirls but no sources.
        circulation: The part around handles and between borders.
        shares: Shares of the energy of the flow in the three parts.

    References:
        [EQ-NUM-SURFHODGE-001].

    """

    potential: Flow
    slope: Flow
    whirl: Flow
    circulation: Flow
    shares: tuple[float, float, float]


@_equation("EQ-NUM-SURFHODGE-001")
@_scientific_method("uncertis.edge_flow", operation="numerics.surfaces.edge_flow")
def edge_flow(surface: TriangleSurface, field: Sequence[Sequence[float]]) -> Flow:
    """Return the work of a field of vectors along every edge.

    Args:
        surface: The surface.
        field: A vector at every point.

    References:
        [EQ-NUM-SURFHODGE-001]. The mean of the vectors at both ends times the edge.

    """
    if len(field) != len(surface.points):
        raise ValueError("one vector is needed for every point")
    vectors = [(float(v[0]), float(v[1]), float(v[2])) for v in field]
    finite_entries(vectors, "the field")
    found = []
    for a, b in surface.edges:
        step = _minus(surface.points[b], surface.points[a])
        found.append(0.5 * (_dot(vectors[a], step) + _dot(vectors[b], step)))
    return tuple(found)


@_equation("EQ-NUM-SURFHODGE-001")
def _products(surface: TriangleSurface, flow: Sequence[float]) -> Flow:
    """Return the products of a flow with the unit flows of all edges.

    In every triangle a flow is a field that is linear in the coordinates and has the
    given work along the three sides.

    References:
        [EQ-NUM-SURFHODGE-001].

    """
    place = {edge: k for k, edge in enumerate(surface.edges)}
    shares: list[list[float]] = [[] for _ in surface.edges]
    for triangle, corners in zip(surface.triangles, surface.cotangents, strict=True):
        # Side k runs from the corner k to the corner k + 1.
        numbers, signs = [], []
        for k in range(3):
            i, j = triangle[k], triangle[(k + 1) % 3]
            numbers.append(place[min(i, j), max(i, j)])
            signs.append(1.0 if i < j else -1.0)
        values = [s * flow[n] for s, n in zip(signs, numbers, strict=True)]
        a, b, c = corners
        # Products of the unit fields of the sides, by exact integration.
        table = (
            ((a + b + 3 * c) / 12, (b - a - c) / 12, (a - b - c) / 12),
            ((b - a - c) / 12, (b + c + 3 * a) / 12, (c - a - b) / 12),
            ((a - b - c) / 12, (c - a - b) / 12, (c + a + 3 * b) / 12),
        )
        for k in range(3):
            value = math.fsum(map(mul, table[k], values))
            shares[numbers[k]].append(signs[k] * value)
    return tuple(map(math.fsum, shares))


@_equation("EQ-NUM-SURFHODGE-001")
def _potential(
    surface: TriangleSurface, matrix: CSRMatrix, products: Sequence[float]
) -> tuple[Flow, Flow]:
    """Return the potential whose slope is nearest to a flow, and this slope.

    References:
        [EQ-NUM-SURFHODGE-001].

    """
    size = len(surface.points)
    shares: list[list[float]] = [[] for _ in range(size)]
    for (a, b), value in zip(surface.edges, products, strict=True):
        shares[a].append(-value)
        shares[b].append(value)
    right = [math.fsum(row) for row in shares]
    held = {part[0] for part in surface.parts}
    free = [p for p in range(size) if p not in held]
    found = [0.0] * size
    solved = _factored(matrix.submatrix(free, free)).solve([right[p] for p in free])
    for p, value in zip(free, solved, strict=True):
        found[p] = value
    for part in surface.parts:
        mean = math.fsum(found[p] for p in part) / len(part)
        for p in part:
            found[p] -= mean
    return tuple(found), tuple(found[b] - found[a] for a, b in surface.edges)


@_equation("EQ-NUM-SURFHODGE-002")
@_scientific_method("uncertis.circulations", operation="numerics.surfaces.circulations")
def circulations(surface: TriangleSurface) -> tuple[Flow, ...]:
    """Return a basis of the flows without sources and without whirls.

    There are two for every handle, and one for every border of a part after its first
    one. The result is orthonormal in the product of flows.

    References:
        [EQ-NUM-SURFHODGE-002].

    """
    count = len(surface.edges)
    place = {edge: k for k, edge in enumerate(surface.edges)}
    # A tree of points; its edges carry nothing.
    beside: list[list[tuple[int, int]]] = [[] for _ in surface.points]
    for k, (a, b) in enumerate(surface.edges):
        beside[a].append((b, k))
        beside[b].append((a, k))
    seen, inside = [False] * len(surface.points), [False] * count
    for part in surface.parts:
        seen[part[0]], waiting = True, [part[0]]
        while waiting:
            here = waiting.pop()
            for other, k in beside[here]:
                if not seen[other]:
                    seen[other] = inside[k] = True
                    waiting.append(other)
    # A tree of triangles over the other edges. With a border it starts outside.
    sides: list[list[int]] = [[] for _ in range(count)]
    for t, triangle in enumerate(surface.triangles):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = triangle[i], triangle[j]
            sides[place[min(a, b), max(a, b)]].append(t)
    entered = [False] * len(surface.triangles)
    order: list[tuple[int, int]] = []
    used = [False] * count
    owner = [0] * len(surface.triangles)
    label = {p: n for n, part in enumerate(surface.parts) for p in part}
    for t, triangle in enumerate(surface.triangles):
        owner[t] = label[triangle[0]]
    for n in range(len(surface.parts)):
        waiting = []
        for k in range(count):
            # The outside of the borders is the root; every border edge may be a door.
            if len(sides[k]) == 1 and not inside[k] and owner[sides[k][0]] == n:
                first = sides[k][0]
                if not entered[first]:
                    entered[first] = used[k] = True
                    order.append((first, k))
                    waiting.append(first)
        if not waiting:
            first = owner.index(n)
            entered[first] = True
            order.append((first, -1))
            waiting.append(first)
        while waiting:
            here = waiting.pop()
            triangle = surface.triangles[here]
            for i, j in ((0, 1), (1, 2), (2, 0)):
                a, b = triangle[i], triangle[j]
                k = place[min(a, b), max(a, b)]
                if inside[k]:
                    continue
                for other in sides[k]:
                    if not entered[other]:
                        entered[other] = used[k] = True
                        order.append((other, k))
                        waiting.append(other)
    left = [k for k in range(count) if not inside[k] and not used[k]]
    matrix = stiffness(surface)
    found: list[Flow] = []
    for start in left:
        flow = [0.0] * count
        flow[start] = 1.0
        # From the last triangle of the tree to the first one: no whirl in any of them.
        for t, door in reversed(order):
            if door < 0:
                continue
            triangle, total, sign = surface.triangles[t], 0.0, 0.0
            for i, j in ((0, 1), (1, 2), (2, 0)):
                a, b = triangle[i], triangle[j]
                k, way = place[min(a, b), max(a, b)], 1.0 if a < b else -1.0
                if k == door:
                    sign = way
                else:
                    total += way * flow[k]
            flow[door] = -sign * total
        _, slope = _potential(surface, matrix, _products(surface, flow))
        rest: Flow = tuple(a - b for a, b in zip(flow, slope, strict=True))
        for _ in range(2):
            products = _products(surface, rest)
            for basis in found:
                share = math.fsum(map(mul, products, basis))
                rest = tuple(r - share * b for r, b in zip(rest, basis, strict=True))
        length = math.sqrt(math.fsum(map(mul, _products(surface, rest), rest)))
        found.append(tuple(r / length for r in rest))
    return tuple(found)


@_equation("EQ-NUM-SURFHODGE-002")
@_equation("EQ-NUM-SURFHODGE-001")
@_scientific_method("uncertis.flow_parts", operation="numerics.surfaces.flow_parts")
def flow_parts(surface: TriangleSurface, flow: Sequence[float]) -> FlowParts:
    """Return the slope of a potential, the whirls and the circulation of a flow.

    Args:
        surface: The surface.
        flow: One number for every edge of ``surface.edges``, positive from the smaller
            to the larger point number.

    Raises:
        ValueError: If a number is missing or not finite.

    Equation:
        [EQ-NUM-SURFHODGE-001], [EQ-NUM-SURFHODGE-002].

    References:
        [EQ-NUM-SURFHODGE-001], [EQ-NUM-SURFHODGE-002].

    """
    given = tuple(map(float, flow))
    finite_entries(given, "the flow")
    if len(given) != len(surface.edges):
        raise ValueError("one number is needed for every edge")
    products = _products(surface, given)
    potential, slope = _potential(surface, stiffness(surface), products)
    around = [0.0] * len(given)
    for basis in circulations(surface):
        share = math.fsum(map(mul, products, basis))
        around = [a + share * b for a, b in zip(around, basis, strict=True)]
    whirl = tuple(g - s - a for g, s, a in zip(given, slope, around, strict=True))
    energies = [
        max(math.fsum(map(mul, _products(surface, part), part)), 0.0)
        for part in (slope, whirl, around)
    ]
    total = math.fsum(energies)
    one, two, three = (e / total if total > 0.0 else 0.0 for e in energies)
    return FlowParts(potential, slope, whirl, tuple(around), (one, two, three))
