# ADR-0677: The least information for control comes with a design and a bound

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0601, ADR-0674

## Context

The library designs regulators and filters for sensors that are given. It had no answer to the question that comes before: how
exact must the sensor be, what should it read, and how many bits per second must a link carry? For unstable plants there is a limit
that no design can beat.

## Decision

1. `least_data_rate` returns the rate of stability. It belongs to `dynamics.control`, because it is a property of the plant.
2. `information_for_control` solves the convex problem of Tanaka, Mohajerin Esfahani and Mitter for the covariance of the error and
   returns the whole design: rows of the sensor, gain of the filter, feedback.
3. The result has a lower bound from the dual problem. For one state both are given by a formula.
4. The solver works in coordinates with unit noise and takes its steps in the metric of the covariance. What is left in the limits is
   carried along with own steps. As a difference it lost its digits when a state was not measured, and the bound was useless.
5. The noise must act on all states. A plant whose noise acts on some states only is refused, not regularized silently.
6. If the allowed cost is more than a million times what matters, the limit is moved, and the lower bound is the rate of stability.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- `dynamics.control` does not depend on `stats.information`. The unit is an argument with two values.
- The information is a limit for a link. The design of codes for single readings is not part of the library.
- Plants with ten or more states take seconds.
