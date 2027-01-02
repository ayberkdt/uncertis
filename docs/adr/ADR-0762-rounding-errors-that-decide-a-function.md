# ADR-0762: Rounding errors that decide a function of a matrix

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0756, ADR-0757, ADR-0758

## Context

The comparison of 10,000 matrices with equal eigenvalues with ball arithmetic found a square root whose error was 46,000 times what a rounding error of the matrix causes. Three faults were behind it and near it:

1. **A group of eigenvalues was taken for zero.** ADR-0757 calls an eigenvalue zero if the errors that are left, times its condition number, reach it. For ten equal eigenvalues the condition number is far too large. One of ten numbers of about 0.013 was replaced by zero, and the triangle belonged to another matrix.
2. **Results without a digit were returned.** ADR-0758 finds them for exponentials and whole powers, but not for roots, logarithms and other functions. The root of a matrix of whole numbers with three rows had an error of 448 times its size. In 12,485 random matrices, many of them beside the branch cut, 8 roots had no correct digit.
3. **The side of an eigenvalue was decided by a rounding error.** The position and the speed of a body belong to an eigenvalue zero with a chain of two vectors. In turned coordinates it is computed as two numbers of about `1e-8`, and the limit for the imaginary axis was `1e-15`. For 181 of 300 such systems `matrix_sign` returned a matrix with entries up to `1e12`, and `spectral_projector` did the same.

## Decision

1. An eigenvalue is only called zero if a change of the size of the errors can make the triangle singular as well, which its inverse tells. It is replaced by zero only if it is a rounding error of the triangle.
2. The residual `M = Q* (A Q - Q T)` is known, so the error of a function is known to first order: it is the derivative of the function for the change `M`. Where rounding errors can matter, `matrix_square_root`, `matrix_logarithm`, `matrix_power` and `matrix_function` add it to the result. If it is more than a quarter of the result, or if the terms of second order can be a quarter of it in the given units, they raise `ArithmeticError`. `matrix_sign` and `spectral_projector` do the same if the condition number of an eigenvalue is above 1000, or if two eigenvalues on both sides are close to each other.
3. How far an eigenvalue moves is estimated with a condition number in which differences to other eigenvalues count as at least this distance. For a chain of `k` vectors this gives the root of the order `k` of a rounding error. If the border is nearer, the resolvent at the border decides whether four rounding errors can move an eigenvalue there. `matrix_sign` raises `BranchCutError` then, and `spectral_projector` `ArithmeticError`. Functions with a cut ask the same for matrices with complex entries.

## Evidence

- The 12,485 matrices: no root has an error above 0.0005 of its size, and 666 are refused instead of 679. No logarithm has an error above 0.001, apart from those of matrices next to the unit matrix, whose logarithm is a rounding error itself.
- 5,988 matrices whose eigenvalues were moved close to the imaginary axis: 42 signs had errors above 0.3 of their size, up to `2e8` times. The largest error is below 0.001 now. 138 more are refused. For all of them at most 17 rounding errors put an eigenvalue on the axis.
- Squares and exponentials of whole numbers, whose roots and logarithms are known exactly: for four families of roots the median of the errors falls from between `7e-10` and `6e-7` to between `5e-15` and `2e-13`, and the largest one from 448 to 0.0001. The largest error of a logarithm falls from 0.44 to 0.005, that of a projection from 0.003 to `6e-6`, and its median from about `3e-7` to `1e-12`.
- All of the 300 systems with a position and a speed are refused for `real part < 0` and answered for `real part < -0.001`.
- Eleven mutants are found.

## Consequences

- Ordinary matrices keep all bits of their roots, logarithms and powers, and take about the same time. A matrix that needs the correction takes about twice as long with kernels and 2 to 3 times as long without them. `matrix_function` takes up to 3 times as long with kernels and 6 times without them for such a matrix, because it needs its derivative.
- `matrix_sign` takes 2 to 3 times as long with kernels, 0.14 ms for eight rows, because the condition number of every eigenvalue is formed in Python. Before the sixth part it took 0.65 ms.
- A sign or a projection of a system that has a position and a speed needs a margin, such as `real part < -0.001`.
- The estimate of `matrix_function_with_error` still contains only the rounding errors of the method.
