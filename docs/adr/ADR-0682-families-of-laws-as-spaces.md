# ADR-0682: Families of laws are spaces, and the way between normal laws is exact

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0679, ADR-0681

## Context

The library had matrices of Fisher for eight laws and closed distances for laws with one parameter and for the normal law of one variable. There was no object for a
family, no connection between its two kinds of coordinates, and no distance between normal laws of several variables with different covariances.

## Decision

1. `ExponentialFamily` needs one function, the potential. Everything else is derived by exact differentiation. Four families are ready-made; the classes of single distributions are
   not touched.
2. The metric is an object of `numerics.geometry`, so geodesics, curvature and conjugate points work without new code.
3. The nearest member of a subfamily and the smallest change under conditions share one convex solver. If the conditions cannot be met, an error is raised.
4. `normal_geodesic` lifts normal laws to positive definite matrices of the size `2 n + 1` and solves for the skew matrix that makes the way horizontal. The derivation is written out in the
   [derivations](../research/information-and-geometry/derivations.md). Setting this matrix to zero is simpler and gives another, longer way.
5. The result contains a proved lower bound. That the way is the shortest one is not claimed for more than one variable. A search with 3,200 starts for 400 pairs found no second one.

## Alternatives

- Shooting with the equation of geodesics: it needs good starts and fails for distant laws.
- The symmetric divergence as a distance: it is no metric, and the library has it already.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- The cost grows like the sixth power of the number of variables: 5 ms for up to five, 2 s for twelve.
- Families whose potential contains Bessel functions, like that of von Mises, are not covered.
