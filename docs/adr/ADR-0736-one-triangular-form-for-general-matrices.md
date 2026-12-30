# ADR-0736: One triangular form for all functions of general matrices

- Status: Accepted
- Date: 2026-12-30
- Builds on: ADR-0628, ADR-0643, ADR-0701

## Context

Three modules found eigenvalues of general real matrices: `numerics.linalg.nonsymmetric` with steps in real arithmetic, `stats.timeseries._eigen` with an older
variant of the same iteration, and `numerics.spectral.schur` with complex numbers. All of them ran in Python. Eigenvalues and eigenvectors of a matrix with
24 rows took 38 to 46 ms, those of one with 100 rows seven seconds.

The eigenvectors came from inverse iteration: a linear system with the matrix minus the eigenvalue. This system is nearly singular on purpose. For a matrix that has no basis of
eigenvectors it can be exactly singular, or its solution grows beyond all floats:

- `eigen_nonsymmetric([[2, -1], [1, 0]])` raised `matrix is singular`, although the eigenvalue one and its vector are easy to find.
- A Jordan block with 20 rows raised `OverflowError`.
- Vectors of eigenvalues that occur more than once were returned with residuals of up to `3e-6` relative to the matrix.

## Decision

1. **`numerics/linalg/_real_schur.py` brings a real matrix to its Schur form** `A = Q T Q'` with reflections and steps with two shifts, all of it in real arithmetic. `T` has
   blocks of two rows for conjugate pairs. A block with two real eigenvalues is made triangular by one rotation.
2. **Eigenvectors are solutions of triangular systems with `T`.** Two equal eigenvalues are taken apart by one rounding error of the matrix, as LAPACK does it, and a vector that
   grows is scaled back. No matrix is refused for its vectors.
3. **Functions of matrices start from the same form.** One rotation per block makes the triangle complex. Matrices with imaginary parts keep the steps with
   complex numbers.
4. **New function `numerics.linalg.eigenvalues_nonsymmetric`** for the eigenvalues alone. It returns the bits of `eigen_nonsymmetric` in half the time. Equilibria, periodic orbits,
   reachable sets, regulators and vector autoregressions use it. The module `stats.timeseries._eigen` is gone.
5. **The arithmetic is written down in every detail**: which sums are rounded once, in which order the others are formed, and that products of a real and a complex number are products of
   two complex ones, because Python 3.14 changed them. The exponents of the balancing come from `frexp` and not from `log2`, whose last digit depends on the C library. So the results have
   the same bits with every version of Python and in compiled code.
6. **Ten kernels**: balancing, the real form, its vectors, the complex triangle; product, combination and size of complex matrices; equations with two triangles, with one, and the
   root of a triangle. The Python functions are the definition.

## Evidence

| Case | Before | Now | Gain | Before, no kernels | Now, no kernels | Gain |
|---|---:|---:|---:|---:|---:|---:|
| `matrices/eigen_24` | 46.2 ms | 0.21 ms | 215 | 38.3 ms | 9.3 ms | 4.1 |
| `matrices/schur_24` | 9.0 ms | 0.25 ms | 36 | 9.6 ms | 9.5 ms | 1.0 |
| `matrices/roots_and_logarithms_16` | 9.7 ms | 0.71 ms | 14 | 9.6 ms | 10.0 ms | 0.96 |

With kernels eigenvalues and vectors of 100 rows take 5.6 ms. `numpy.linalg.eig` takes 4.9 on the same machine.

Residuals `|A x - z x| / (|A| |x|)` in units of `2^-53`, for 1,500 random matrices with 2 to 20 rows, with whole numbers, many zeros, entries between `1e-5` and `1e5`, symmetric ones,
Jordan blocks and ordinary ones:

| | Before | Now |
|---|---:|---:|
| matrices that were refused | 24 | 0 |
| largest residual, whole numbers | 14,034,041 | 11.1 |
| largest residual, many zeros | 26,777,120,659 | 10.1 |
| largest residual, Jordan blocks | 762,148 | 1.6 |
| largest residual, the others | 20.1 | 13.5 |
| typical residual, ordinary matrices | 1.4 | 3.7 |

- The products `Q T` and `A Q`, and `Q'Q`, are formed in rational arithmetic in the tests. Errors stay below `20 (n + 5)` units.
- 8,000 random matrices for the four kernels of the form and 10,000 for those with complex numbers: no difference from the Python functions.
- Thirteen planted errors in C and seven in Python are found.

## Consequences

- Last digits of eigenvalues, vectors, matrix functions and everything built on them change. The typical residual is larger than after inverse iteration, which corrects a
  vector three times, and as small as that of LAPACK.
- Vectors of one repeated eigenvalue are nearly parallel if the matrix has no other ones. The function does not report this.
- `BirkhoffNormalForm.coefficients` lists every power of the actions. Until now a coefficient that came out as exactly zero was missing, and which ones did
  depended on the last digits of the eigenvectors.
- Without kernels roots and logarithms of matrices take 4 percent longer.
- Functions of matrices with imaginary parts and pseudospectra still run in Python.
