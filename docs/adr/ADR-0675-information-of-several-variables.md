# ADR-0675: Information of several variables, limits of methods and nearest laws

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0674, ADR-0676

## Context

All measures of dependence in the library were made for two variables. The question whether two sources repeat each other, or say
something only together, had no answer, nor had the question what is left between two quantities when a third one is known. For
tests and estimators there was the bound of Cramér and Rao only: it needs a derivative of the density and says nothing about tests.
A law with known means existed for intervals, not for tables.

## Decision

1. `JointInformation` holds the entropies of all groups of variables. Tables and normal laws share it, so every formula exists once.
2. For shared, unique and joint information the definition of Bertschinger and others is used. It depends only on the pairs with
   the target for the unique parts, and it is a convex problem. Other definitions exist and give other numbers; the guide says so.
3. The problem is solved as a geometric program (ADR-0676). Its general solution gives the lower bound, a repaired law the upper
   one, and the distance is returned as `error`.
4. `conditional_information` uses the nearest-neighbour estimate that generalizes the existing one for two variables. Every
   coordinate is divided by its standard deviation, because the estimate depends on the units and the information does not.
5. `conditional_independence_test` exchanges values among neighbours of the condition. It is called approximate, except without a
   condition.
6. `count_entropy` returns the estimate with the smallest known error for many classes, the entropy of the shares, and limits
   that hold for every law. They are wide; narrower ones would need assumptions.
7. The limits of tests take the affinity of two laws as their argument, not the laws. So they work for every pair for which the
   affinity is known.
8. `information_projection` and `fit_margins` return a lower bound of the divergence with the law. Contradictory conditions are no
   error but a result with a proof. Conditions that can only just be fulfilled are solved on the states that remain possible.
   A linear program proposes these states and the contradiction, and both claims are then checked for all states with the exact
   differences of the quantities. The first version trusted the program and was wrong in 2 % of problems made to break it.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- Distances are computed for all pairs of points. A test with 300 points and 199 exchanges takes three seconds, one with 1,000 points
  about a minute.
- The estimate falls towards zero with many conditions. A small value is no proof of independence.
- `maximum_entropy` in `stats.distributions` stays as it is: it treats densities on an interval.
