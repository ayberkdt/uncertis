# ADR-0685: Random fields on surfaces follow the surface and not the space around it

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0684

## Context

Random fields existed on intervals and in Euclidean space. On a curved surface the usual covariance functions must not be used with the distance along the surface, the matrix may
have negative eigenvalues. With the straight distance through space the two sides of a thin wall are neighbours.

## Decision

1. `SurfaceField` is the answer of the surface to white noise, with the operator of [ADR-0684](ADR-0684-surfaces-made-of-triangles.md). It is valid on every surface, and in a plane it is the field of Matérn.
2. The smoothness is a whole number. Then all equations are sparse.
3. The masses are chosen so that their error cancels that of the stiffness matrix for every smoothness. This costs nothing.
4. The standard deviation is the given one far away from borders. `even=True` makes it equal everywhere for one solution per point; it is not the default because of this price.
5. The map from readings solves one equation for every reading and a small dense one. Its standard deviations and the logarithm of the evidence belong to the result.

## Alternatives

- Eigenfunctions of the surface: a few hundred would be needed for a short length, and the tail is lost.
- The matrix of the values instead of its inverse: dense, and too large for some thousand points.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md). With 2,562 points on the unit sphere the largest error of the covariance fell from 7 % to 2 % for the length 0.6
when the masses were changed, and from 2.5 % to 0.8 % for the length 1.2.

## Consequences

- The length is an input. Several can be compared with the evidence; a search is left to the user.
- Fields that move in time are not covered.
