# ADR-0680: A band for a whole regression curve with a proved coverage

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0678

## Context

The library gave intervals for the fitted value at one place. Drawn next to each other they look like a band, but the true curve leaves
such a band far more often than the confidence says. The band of Scheffé is correct and too wide.

## Decision

1. `regression_band` uses a bound for the probability that a random curve crosses a limit: the probability at the start plus the mean
   number of crossings, which is the length of a path on a sphere times a known function. This is an inequality for every number of readings.
2. The smallest of three correct bounds is taken at every value: for the open path, for the path that is closed by the shortest way between its ends, and
   for the path that is closed at the opposite point.
3. For two coefficients the part that is counted twice is subtracted. For a straight line the coverage is then exact.
4. If the band of Scheffé is narrower, it is used. The result contains the factors of both and of the interval for one place.
5. The interval of places must be given. A band for all places is the one of Scheffé.

## Alternatives

- The first version left out the start for closed curves, as the volume of a tube around a closed curve suggests. This is wrong for short curves:
  for a very small circle the band became narrower than the interval for a single point. The error was found while the derivation was written, and it is now
  a planted error that a test must find.
- Simulation of the factor: simple, but the result would depend on a seed and have an error of its own.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- The basis functions must be differentiable and be written with `admath`.
- Bands for generalized linear models are not covered. There the statement would hold for many readings only.
