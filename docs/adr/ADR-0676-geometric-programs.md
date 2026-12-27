# ADR-0676: Geometric programs with a bound and named contradictions

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0620

## Context

Many formulas of a first design are sums of products of powers. Written in logarithms such a problem is convex, but the
library had only local methods for nonlinear limits. The split of information in ADR-0675 leads to the same problem. The conic
solver of ADR-0620 has no exponential cone.

## Decision

1. `solve_geometric` is a solver of its own. It follows the central path in the logarithms with Newton steps, and all limits
   hold at every step.
2. Slacks are computed from the logarithms and are not iterated. With slacks as variables of their own the method stopped on
   problems with very different probabilities, because a slack became small before its limit was met.
3. The error may grow for up to six steps. A strict decrease forced steps of a thousandth where the valley bends.
4. Every quantity stays within a factor of `1e108` of the start. Then the path exists even if nothing fixes a quantity. A quantity
   that wants to leave is reported as `"unbounded"`.
5. A first problem, in which all limits may be exceeded by the same factor, finds a start. If its bound is larger than the
   possible effect of all errors in the equations, the status is `"infeasible"` and the multipliers name the limits that
   contradict each other. Otherwise the status is `"stalled"` and nothing is claimed.
6. Designs are written as formulas with `positive_variables`. A formula that is no sum of products raises an error when it is
   written, not when it is solved.
7. The bound of the value holds for every end of the search. Errors that are left in the equations of the second problem are moved to
   the multipliers of the intervals of item 4, so that these equations hold exactly. If the limits can only just be satisfied, the
   search stalls and says so, and the bound is zero. The first version returned an infinite bound there.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md).

## Consequences

- The matrices are dense. A problem with 40 quantities and 140 limits takes a tenth of a second, one with several hundred
  quantities takes long.
- The bound of a design is computed in floating point with the accuracy of the solver. It is not rounded outward.
