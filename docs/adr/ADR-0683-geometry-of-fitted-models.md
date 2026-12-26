# ADR-0683: A fitted model says how nonlinear it is and which simpler model is near

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0678, ADR-0682

## Context

Standard errors of nonlinear fits were returned without a word on whether the tangent plane is good enough. If a parameter was not determined, the user saw a large number and
no way out.

## Decision

1. `nonlinearity` returns the two curvatures of Bates and Watts, scaled by the radius of the confidence region, with their means over all directions and the bias of the estimates.
2. The largest curvature is searched from fixed starts and comes with an upper limit from an eigenvalue. If both agree, the search was complete.
3. `model_limits` follows the geodesic in the weakest direction to the edge of the model. It returns which parameters run away and in which proportion, the length of the way,
   and the distance of the best model on the edge. It does not write a formula.
4. Two kinds of edges are told apart: parameters that run away, and folds where two parameters become exchangeable. At a fold the parameters are not fitted again, because the fold is
   not a plane.
5. The last piece of the way is not integrated but added from its known form. Near the edge the equation is badly conditioned.

## Alternatives

- Only the matrix of Fisher and its eigenvalues: they say that a direction is weak, but not where it leads.
- Profile likelihoods: they are a good next step and need a fit for every point.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code. The mean curvatures of the enzyme data of Bates and Watts agree with the
published output of another program.

## Consequences

- Both functions need a model that is written with `admath`. Black boxes are not covered.
- The weakest direction is a heuristic for the choice of the edge. The docstring says so.
