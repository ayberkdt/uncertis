# ADR-0686: Stiff equations and constraints are solved by one implicit method

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0560

## Context

All integrators of the library were explicit. The reaction of Robertson and the oscillator of van der Pol, the two best-known stiff problems, were stopped after a minute or needed more than a million steps. Models with a balance that has no
derivative, like circuits and thermal networks, could not be written at all.

## Decision

1. `integrate_stiff` uses the method of Radau with three stages. It has the order five, damps fast processes at once, and solves `M y' = f` with a singular `M` without a change.
2. The coefficients are computed from the nodes. There is no table to mistype.
3. The estimate of the error has the order three. The allowed estimate is `0.01 R^(2/3)` for the wanted tolerance `R`. The authors of the method use 0.1. With 0.1 the error of a circuit with fast oscillations was 680 times the tolerance, and
   the target was 100. With 0.02 it was 104, with 0.01 it is 46.
4. The derivative of the right-hand side is exact if the function is written with `admath`, and compressed if it has few entries. Otherwise difference quotients are used, and the result says so. They change the number of iterations and not the
   solution.
5. The elimination keeps rows from the first to the last entry, for real and complex numbers. The unknowns are put in an order that makes the rows short.
6. The rank of `M` is found in rational arithmetic, not with a tolerance. A constraint of higher index is refused with a hint. Initial values that violate a constraint are refused too; `consistent_start` repairs them when it is asked to.
7. If rounding errors keep the iteration from its goal, a small part of the allowed error is accepted. Before this rule the steps for a circuit with two transistors shrank to nothing.

8. The first step follows from the slope and the whole time, and starting values are found by steps that are measured in units of every unknown itself. The first version used fixed numbers for both. An unknown of the size `1e-20` came back
   with an error of 25 %, and a clock that runs `1e30` times faster stopped the integration ([ADR-0694](ADR-0694-answers-that-do-not-depend-on-units.md)).

## Alternatives

- Formulas that use several earlier points (BDF): fewer evaluations for loose tolerances, a restart with small steps after every event, and trouble with oscillations.
- Rosenbrock methods: simpler, but the order falls for constraints and for derivatives that are not exact.
- Reduction of the index by the program: it changes the equation of the user. The error message names what to do instead.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- The tolerance limits an estimate for every step. The error at the end is usually below it, but this is not proved. The verified integrators of `numerics.verified` remain for that.
- Matrices with a wide fill, like those of large three-dimensional grids, are too slow in this elimination.
