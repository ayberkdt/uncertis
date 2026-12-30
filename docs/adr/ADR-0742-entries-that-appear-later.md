# ADR-0742: Entries of a derivative that appear later

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0560, ADR-0686, ADR-0715

## Context

`integrate_stiff` needs the derivative of the right-hand side by the unknowns. In a large system every unknown is coupled with a few others. Then a few directions give all entries, if it is known which
entries there can be. The operations of the function at the first point showed them, and this pattern was kept for the whole run unless an unknown was compared with something.

A comparison of the *time* was not seen. If a valve opens at some time, two tanks are coupled that had nothing to do with each other before. The directions did not know the new entries, so the
matrix of the implicit method was wrong. The results were right, because the stages of a step are iterated with the function itself. But the iteration hardly converged. A stiff system took as many steps as with an
explicit method, or it failed. With constraints a wrong error could follow, for example that the index is higher than one.

## Decision

1. **The entries are compared at every point.** One more direction is followed, and the derivative in this direction has to be the sum of the entries. Otherwise the operations are looked at again,
   and the new entries are added to the known ones. The weights of the direction take the sizes of the unknowns into account, because the unknowns may have different units.
2. **A record of the derivative gets a new path only after a look at its operations.** A recorded path is used at other points as well, where nothing is compared any more. So the pattern of its operations has to be
   complete.
3. A recorded right-hand side keeps what was found for the next integration. If it compares neither the time nor an unknown, its entries are the same everywhere and are looked for once.
4. The order of the unknowns in the elimination still comes from the first point. It has no influence on the result except for rounding.

## Evidence

Six tanks in a ring whose exchange begins at half of the time, with speeds up to 10⁹ times the emptying:

| Exchange | Steps before | Derivatives before | Steps now | Derivatives now |
|---:|---:|---:|---:|---:|
| 3 | 37 | 12 | 36 | 4 |
| 10² | 153 | 127 | 151 | 13 |
| 10⁴ | 1,207 | 1,180 | 191 | 29 |
| 10⁶ | no end after 100,000 | | 203 | 38 |
| 10⁹ | no end after 100,000 | | 215 | 55 |

- The final states agree with the exact solution, which is known because all matrices of the ring commute. All bits agree with those of a run for which the user gives the full derivative.
- A system with five constraints whose sums begin at some time ended with "the steps became too small". It takes 48 steps now.
- At 1,000 random points of 40 random functions with branches the rows are those of the full derivative, in any order of the points, with and without a record.
- 1,500 random problems without a comparison of the time have the bits that they had before.
- Seven planted errors in Python are found.

## Consequences

- The additional direction costs a few percent of a derivative. It is paid for by directions that are no longer chosen again at every point.
- An entry is found if its share of the sum is larger than 10⁻⁹. A smaller one does not disturb the iteration.
- If the terms of a sum cancel, rounding looks like a missing entry. The operations are then looked at again without a result, and the derivative takes twice as long.
- A right-hand side that jumps is still not smooth. The guide says what to do.
