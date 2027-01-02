# ADR-0757: Eigenvalues as small as rounding errors

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0643, ADR-0756

## Context

A singular matrix has no logarithm and no inverse. Its eigenvalue zero is computed as a number of the size of a rounding error, with a random sign. The functions of matrices only refused zero itself and negative numbers:

- For 598 singular matrices of whole numbers `matrix_logarithm` returned a matrix in 209 cases and `matrix_power(a, -1)` in 422. The entries were large and had nothing to do with the matrix. `matrix_function` with `log` did the same in 422 cases.
- `matrix_square_root`, which exists for them, refused 215 of the 598, because the computed zero was negative.

Small eigenvalues can also be true ones. For 300 random matrices of covariances with standard deviations between `1e-12` and 1, half of the inverses had less than 13 digits, one in ten less than 7, and the largest error was 7 times the result.

A limit for the size of an eigenvalue cannot repair this. It would refuse the diagonal matrix with 1 and `1e-30`, whose logarithm is known to all digits.

## Decision

1. **The residual tells the difference.** For `A = Q T Q*` the residual `A Q - Q T` is formed with one rounding for every entry. With it the space of the small eigenvalues of `A` itself is found in a few steps, and their errors are of the order `u^2 |A|` instead of `u |A|`. This is repeated for small eigenvalues inside of this space. If the steps do not settle, nothing is changed.
2. **An eigenvalue is zero** if the error that is left can make it zero. The test uses condition numbers that also hold for multiple eigenvalues.
3. Logarithms, inverses and other powers refuse an eigenvalue zero. The square root allows one. `matrix_function` evaluates the function at zero, which raises the error that belongs to the function.
4. Only eigenvalues are formed again whose relative error can be larger than `2^-32`. This is a cheap test of the triangle, so other matrices take about the same time as before.

## Evidence

- 2,975 singular matrices of whole numbers with two to six rows, with one to three eigenvalues zero, also in chains of vectors: the number of zeros is right for all of them. All logarithms and inverses are refused, and all roots with a single zero are returned.
- The 300 matrices of covariances: the largest errors are `1.3e-12` for the logarithm and `7e-11` for the inverse, relative to the result. Before, they were 0.05 and 7. None of them is refused, although their eigenvalues span up to 24 powers of ten.
- Eigenvalues that are small but no zeros are kept for matrices far from normal, where a limit from norms alone had failed in an earlier version: 345 logarithms and 357 roots of ten kinds of matrices have errors of at most 3.1 times what a rounding error causes, in balanced units.
- Five mutants are found.

## Consequences

- Singular matrices raise `BranchCutError`, `ZeroDivisionError` or the error of the function, instead of returning a matrix.
- A logarithm takes about twice as long if the matrix has a small eigenvalue. Other matrices take up to 10 percent longer than after ADR-0756, and less than half of the time before the sixth part with kernels.
- `matrix_sign` and `spectral_projector` keep their limits for eigenvalues near the axis or the border.
