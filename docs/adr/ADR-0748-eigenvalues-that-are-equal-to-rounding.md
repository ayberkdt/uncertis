# ADR-0748: Eigenvalues that are equal up to rounding errors

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0736

## Context

The iteration for the eigenvalues of a real matrix drops an entry below the diagonal if it is one rounding error of the two diagonal entries beside it. If all eigenvalues
are equal except for rounding errors, every step changes the matrix by rounding errors that are larger than this limit, and they change the eigenvalues of its blocks by as much as these differ. The entry
then stays a little above the limit for a long time, until it falls below it by chance. After 100 steps the iteration gave up with an `ArithmeticError`.

The comparison of general matrices with ball arithmetic met such a matrix among 5,428 products `S J S^(-1)` with a Jordan block `J`. Of 40,000 of them three were refused.

## Decision

1. After 30 steps for one eigenvalue the limit doubles every ten steps, up to 16 rounding errors. This is not more than the steps themselves have changed the matrix by that time.
2. The iteration gives up after 300 steps.
3. The compiled steps do the same.

## Evidence

- None of 200,000 matrices with equal eigenvalues is refused now. The largest error of `A = Q T Q'` is `17.7 n 2^-53 |A|`.
- Of 100,000 matrices of ten kinds eight have other bits than before, the refused one among them. All others need less than 30 steps for every eigenvalue.
- Two of the refused matrices are in the tests, with and without kernels. Two mutants and one planted error in C are found.

## Consequences

- Eigenvalues that are equal up to rounding errors are wrong by about the root of a rounding error. That is their sensitivity, and another iteration would not change it.
