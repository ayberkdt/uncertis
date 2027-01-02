# ADR-0752: Powers of matrices

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0643, ADR-0746, ADR-0751

## Context

`matrix_power` used two methods, and a comparison with ball arithmetic found a weakness of each:

- **Whole exponents** were formed by squares and products. For matrices far from normal ones large numbers cancel in them, as in the squares of an exponential (ADR-0750). Of 600 random matrices of ten kinds with a spectral radius near one and
  exponents from 2 to 2,048, 13 results had errors of more than 100 times what rounding errors of the matrix explain, up to `1e59` times, and six were wrong although only the third digit was in doubt. Nothing showed it.
- **Other exponents** came from sums over groups of eigenvalues. If many eigenvalues lie close together without being equal, no grouping is good. For one of 10,000 companion matrices the error was 271 times what rounding explains.

## Decision

1. Powers with other than whole exponents are `exp(p log(T))` in the coordinates in which the matrix is triangular. Logarithm and exponential need no groups of eigenvalues.
2. Whole powers count what their products lose. If it is more than `2^10`, the matrix is balanced, and if this does not help, its triangular form is multiplied.
3. Matrices without negative or complex entries lose nothing, so powers of transition matrices of Markov chains stay products and stay positive.
4. Results of the first way keep their bits. Matrices of whole numbers have exact powers as before.

## Evidence

- The same 600 whole powers: the largest error is 3.7 units.
- Third roots of 813 matrices of the ten kinds: the largest error is 3.4 units instead of 3.6, and the averages are the same. The companion matrix with 271 units has 0.5 now.
- Rational arithmetic in the tests: the cube of a third root, powers of a double eigenvalue with a closed form, and whole numbers. Four mutants are found.

| Rows | Third root, before | Now | Tenth power, before | Now |
|---|---:|---:|---:|---:|
| 2 | 0.20 ms | 0.04 ms | 3.5 us | 5.5 us |
| 10 | 2.4 ms | 0.38 ms | 34 us | 41 us |
| 24 | 27 ms | 2.0 ms | 0.22 ms | 0.23 ms |

Without kernels a third root takes 0.11 instead of 0.34 ms for two rows and 30 instead of 97 ms for 24.

## Consequences

- Whole powers of matrices with two to five rows take 2 us longer.
- `matrix_power` no longer follows its rounding errors for other than whole exponents. `function_condition` tells how sensitive a power is. Functions that are not powers still use groups of eigenvalues, with `matrix_function_with_error`.
