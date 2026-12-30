# ADR-0746: Functions of matrices beside a branch cut

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0643

## Context

`matrix_function` puts eigenvalues that are close to each other into one block and evaluates the function there with one power series. The logarithm, roots and powers have a branch cut along the
negative real axis: above it the logarithm of -1 is `πi`, and below it `-πi`. A real matrix that turns some plane by almost half a turn has a pair of eigenvalues like -1 ± 0.05i on both sides of this cut. The
power series around their middle knows only one side, so one of the two values was wrong.

A comparison with ball arithmetic showed it at once. The power 1/3 of a matrix with three rows and the eigenvalues 0.6 and -0.258 ± 0.0095i was a complex matrix that is wrong in the first digit, without a
warning. `matrix_power`, `matrix_function`, `matrix_function_with_error`, `function_derivative` and `function_condition` were affected, for `log`, `sqrt`, powers that are not whole, `asin`, `acos` and `atan`, if two
eigenvalues lie on two sides of a cut and their distance is less than about 0.4 times that from the branch point. `matrix_logarithm` and `matrix_square_root` have other methods and were right.

The documentation said that such matrices are refused. The comparison for ADR-0643 moved all eigenvalues away from the cut and could not notice this. The cube of the wrong third power is the matrix, so the tests with
such identities did not notice it either.

## Decision

1. **A program says where it passes a cut.** While its power series is formed, every operation with a branch cut writes down its argument. If the arguments at two eigenvalues lie on two sides, the
   series of one is compared with the value of the other. Only if they differ do the eigenvalues get different blocks: `sqrt(x) * sqrt(x)` has no cut although `sqrt` has one.
2. **Every block is checked.** If its series does not have the values of the function at its eigenvalues, it is refused, and the next choice of blocks is tried.
3. Powers that are not whole raise `ArithmeticError` if the estimate of their rounding errors leaves no digit, as `matrix_function` does.
4. The logarithm, the root, powers and the sign of a real matrix are real wherever they exist. Large imaginary parts raise `ArithmeticError` and are no longer returned.

## Evidence

- Closed forms for matrices with two eigenvalues at distances from 0.2 to 10⁻⁶ on two sides of the cuts of eleven functions, and for real matrices with six rows and pairs at angles from 0.3 to 10⁻⁵ before half a turn.
- In a comparison with ball arithmetic for matrices of ten kinds the errors of powers are as small as those of roots and logarithms.
- Six mutants are found.

## Consequences

- Close eigenvalues on two sides of a cut are divided by their distance. The error grows with it, and so does the sensitivity of the exact result; `function_condition` tells how much.
- Functions without a cut keep their bits.
