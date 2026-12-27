# ADR-0674: Limits of links and descriptions come with two bounds

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0627, ADR-0630

## Context

`stats.information` had entropies, divergences and estimators. Nothing answered the questions that information theory was made for: how
much a noisy link can carry, how little describes a value, and how long the shortest fair description of data is. The usual
algorithms for the first two are fixed-point iterations. They converge slowly when an input is hardly used, and a small
change per step says nothing about the distance from the solution.

## Decision

1. `channel_capacity` and `rate_distortion` return two proved bounds instead of one number. The solver works in floating point. Its
   result is then inserted into the primal and the dual problem, and both are evaluated with outward rounding.
2. The solvers follow a central path with Newton steps. For the rate, the shares and slacks are variables of their own; with slacks
   as differences the bounds stayed `1e-6` to `1e-5` apart. Channels with more than 120 inputs use the classical iteration with
   an acceleration, and the result says whether the bounds have met.
3. Costs of the inputs are part of `channel_capacity` and not a second function. The price of the budget is returned, because it is
   what a designer wants to know.
4. `code_size` gives three numbers with different meanings: a size that some code reaches, the usual estimate, a size that none
   exceeds. Only the first and the last one are statements.
5. `best_quantizer` solves the problem with two inputs exactly. For more inputs the problem is hard, and nothing is offered.
6. `information_bottleneck` is a local method with several starts. The documentation says so, and no bound is returned.
7. The description length uses the normalized maximum likelihood, not an approximation for many observations. `shortest_histogram`
   compares all histograms of a grid. The number of cells is the accuracy of the description and has to be chosen.
8. `fit_context_trees` sums over all trees up to a depth. The prior weight of a short context is at least one half, so contexts
   without data stay short.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- The proof belongs to the table that is given, with every row divided by its sum. Errors of an estimated table are not in it.
- `stats.information` now uses `numerics.verified` for the bounds, which is one layer below.
- Capacity with memory, several users and continuous inputs with a limited amplitude are not covered.
