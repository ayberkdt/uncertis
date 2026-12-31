# ADR-0684: Surfaces made of triangles are checked first, and distances on them are exact

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0678

## Context

Surfaces with a formula were covered. Real parts come as triangles from a drawing or a scanner, and nothing in the library could read them, measure curvature or
distances on them, or solve an equation there.

## Decision

1. The new area `numerics.surfaces` owns surfaces made of triangles. `TriangleSurface` checks on construction that they are a surface with an orientation. An error names the edge or the point.
2. The curvature at a point is the missing angle over the area. So the theorem of Gauss and Bonnet holds for every mesh, not only in the limit.
3. The Laplace operator uses the cotangents. For its partner, the matrix of the masses, the default is the mean of the exact integrals and the joined masses, because their largest errors
   cancel. The derivation is written out in the [derivations](../research/information-and-geometry/derivations.md).
4. Distances are exact on the triangles: bundles of straight rays are followed through the unfolded triangles. The ways are returned too.
5. A flow is split into the slope of a potential, whirls and circulation with the products of its field over the triangles. The number of circulations follows from handles and borders
   and is not a tolerance.
6. STL and OBJ files are read and written with the standard library.
7. `TriangleSurface.grid` divides a cell by its shorter diagonal. On a pipe or a ring both have the same length, and at first the last digits of the points decided, so another
   library for sine and cosine gave other triangles. Diagonals that agree to `1e-9` count as equal now, and the one from the first corner is taken.

## Alternatives

- Distances from the flow of heat: faster for very large meshes and only approximate. The method needs a length to be chosen.
- Distances along the edges: wrong by several percent on every mesh, also on fine ones.
- Joined masses alone: the usual choice. On equal triangles their error is of the second order and has always the same sign.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code. Distances agree with a search over all sequences of triangles on 100
surfaces.

## Consequences

- Everything is written in Python. Distances from one point of a mesh with 2,562 points take about one second, 16 tones of 642 points about four.
- Repair of damaged files, remeshing and crossings of a surface with itself are not covered. A surface that crosses itself is accepted.
