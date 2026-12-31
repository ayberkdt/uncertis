# ADR-0753: Units in the gain of a system

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0645, ADR-0749

## Context

`h_infinity_norm` returns bounds from both sides for the largest gain of a system over all frequencies. The bounds contain an allowance for rounding errors. No broken bound was found in 430 random systems, but the allowance was often far too large:

- For a filter with the poles 0.1, 1, 10, 100 and 1000, whose largest gain is one, the bounds were 0.82 and 1.32. With the poles 0.001, 1,000 and a million the function gave up with an error.
- Of 150 random systems with mixed units and rates, one had bounds that differ by a factor of 700.

The gain does not depend on the units of the states. The allowance did, and it was a product of four norms: that of the inputs, of the outputs and twice that of the resolvent.

## Decision

1. The states are balanced by powers of two before the triangular form is computed.
2. The allowance uses the products of the resolvent with inputs and outputs, `|C R| |E| |R B|`, instead of the norms of all factors.

## Evidence

- Both filters have the bounds 1 and 1.001 now, the tolerance that was asked for.
- 421 of 430 random systems get bounds, and all contain the gain in ball arithmetic. The other nine, seven of them modes with memories whose rates span up to 14 powers of ten, are still refused.
- Two mutants are found.

## Consequences

- Systems that were refused before get a result. Bounds of ordinary systems are the same up to the tolerance.
- `distance_to_instability` and the resolvent keep the units of the caller, because these quantities depend on them.
