# ADR-0678: Curves and surfaces in space, and geodesics that meet again

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0615 to ADR-0620

## Context

`numerics.geometry` measures inside of a space: metrics, geodesics, curvature. It could not say how a curve or a surface lies in
another space, although limit states, trajectories and shells are given like this. And a geodesic was returned without a word on
whether it is the shortest way.

## Decision

1. `Curve` returns the frame and the curvatures for any number of dimensions. The method of Gram and Schmidt with a repeated projection
   replaces formulas with vector products, which exist for three dimensions only. The last curvature has a sign.
2. Where a curve is straight, the frame of the curvatures does not exist, and the method says so. `quiet_frame` exists everywhere. It
   uses two reflections per step and two step lengths.
3. `Submanifold` and `level_set_shape` return the same object `Shape`, so a surface may be given by parameters or by an equation. A curvature
   is positive if the surface bends towards the normal. This sign is written in every docstring, because half of the books use the
   other one.
4. `GeodesicSpread` finds conjugate points by counting half turns of a determinant. Looking for zeros of a determinant misses the double ones, and on
   a sphere in four dimensions all of them are double.
5. The class says that a geodesic is not the shortest way behind its first conjugate point. It does not say that a geodesic before it is the
   shortest one. That is not true in general, and the campaign shows such cases.

## Alternatives

- Curvatures from finite differences: rejected, the library has exact derivatives.
- A parallel frame along the geodesic for conjugate points: not needed. The count does not change with the frame, so the factor of Cholesky
  at each point is enough.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- Reliability can use `level_set_shape` for the curvatures of a limit state in standard space.
- The coordinates of the geodesic must cover the whole way. If it runs through a pole of the coordinates, an error is raised.
