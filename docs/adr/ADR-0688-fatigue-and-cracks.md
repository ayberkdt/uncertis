# ADR-0688: Fatigue has its own area, from the cycles of a load to the risk between inspections

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0015

## Context

The library computed failure probabilities for limit states and lives of components without a word on loads that repeat. For parts of aircraft and spacecraft this is the most common way to fail. Nothing could count cycles, sum damage or let a crack
grow.

## Decision

1. The new area `engineering.fatigue` contains four steps that can be used alone: counting, life curves, cracks, inspections.
2. Cycles are found by taking out inner loops. The rest is counted as halves, closed by repeating the signal, or returned open; the user decides, and the default is halves.
3. A life curve from tests uses tests that were stopped early in the likelihood. Leaving them out or taking them for failures are the two usual mistakes; both bias the curve.
4. The design curve is exact without stopped tests. With them the same law is used with the precision of the estimates. In simulations it held in 98 % of the cases for a promise of 95 %, so it is careful. The result says that it is not exact.
5. The life of a crack is an integral over the logarithm of its size, with an accuracy near rounding. It takes numbers with derivatives, so it can be part of a limit state for `engineering.reliability`.
6. The risk between inspections is a double integral that is cut at the times of the plan, and not a simulation. Probabilities of 1e-7 cost the same as large ones.

## Alternatives

- Effects of the order of loads (a crack rests after a large load): they need a model with memory and material data that are rarely known. Leaving them out is careful for most load histories, not for all.
- Bayesian updating of the size after an inspection that found nothing: it is contained in the risk of the following intervals, but the law of the size is not returned.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- No material data are delivered. Coefficients depend on units, and wrong ones are worse than none.
- Multiaxial loads and high temperatures are not covered.
