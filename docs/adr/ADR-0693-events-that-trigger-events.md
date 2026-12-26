# ADR-0693: Events that trigger events fade exponentially, and their fit is proved for given decays

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0023, ADR-0691

## Context

The library had events with a constant rate only. Faults, alarms and shocks come in clusters, and whether one causes the next is a question of its own. A constant rate makes the days after a fault look safer than they are.

## Decision

1. Rates rise by a step after every event and fade exponentially. The parameters are the mean numbers of direct followers and the decays, because these are the numbers that a reader asks for.
2. Every kind has its own decay. So the likelihood falls into one problem per kind.
3. For given decays base rates and followers are found with a bound of what is missing. The decays are searched on a grid between the length of the record and the smallest gap. This part is not proved, and the result says which part is.
4. If the likelihood still rises at the end of the grid, the fit says so for this kind. This happens for records with few events.
5. Followers that would be negative are zero. They have no standard error, and asking for an interval is an error.
6. Two events at the same time are refused in a fit, because the likelihood has no upper bound then.
7. Random records are drawn family by family, which is exact.
8. Forecasts are formulas: the probability of no event, and the expected number with all followers.

## Alternatives

- A fall like a power of time, as for earthquakes: it needs all pairs of events. A sum of several exponentials can imitate it and is left for later.
- Bayesian fits: possible with the samplers of the library, since the likelihood is available.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- A changing base rate is not separated from triggering. The guide names this as the first pitfall.
- The check with the clock of the model needs simulated logs for a fair p-value after a fit. The guide shows how.
