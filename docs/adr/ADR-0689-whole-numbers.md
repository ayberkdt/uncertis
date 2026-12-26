# ADR-0689: Integer programs are solved by cases with bounds that rounding cannot spoil

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0623

## Context

The library solved linear, conic and geometric programs, and nothing with whole numbers. Choosing parts, tests or sensors was only possible by hand.

## Decision

1. `solve_integer_program` splits the problem at unknowns that are not whole and solves a linear program for every case. A case is a copy of its parent with one changed bound, repaired by a few exchanges.
2. The bound of a case is evaluated from its prices with a formula that is true for all prices of the right sign, and rounding errors are subtracted. So a wrong table can make the search longer but not the answer wrong.
3. A case is called empty only if a row of its table proves it with the original numbers, rounding errors included. The first version trusted the table, and 10 of 4,000 problems with numbers between 1e-9 and 1e10 were called impossible although they had an answer.
4. If the proof fails, or if the rounded point of a case is not allowed, the case is divided further, down to single points. A point is checked with the given numbers. If other unknowns are left, their linear program is solved in rational numbers, with limits that are wider by half of the accepted violation. The second version raised an error instead and
   refused 152 of the 4,000 problems. Now all are answered.
5. Costs, limits and unknowns get units in which the largest terms are about one ([ADR-0694](ADR-0694-answers-that-do-not-depend-on-units.md)). The units are powers of two, so all proofs hold for the given numbers. Before this, costs of `1e-12` and less gave wrong answers that were called optimal.
6. The unknown that is split is the one that raises the bounds most, measured on both cases the first three times and estimated afterwards.
7. All unknowns need finite bounds. Without them the formula has no value.
8. A stopped search returns the best answer with a true bound, and says so.

## Alternatives

- The interior point solver of the library for the cases: its answers lie in the middle of the best face, so more unknowns are not whole, and it cannot start from the parent.
- Cutting planes: they help for large problems and are left for later.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- Made for up to some hundred unknowns and some dozen limits. Fifty yes-or-no questions with twenty limits took 1.5 s.
- Points of mixed problems satisfy the limits within 1e-9, relative.
