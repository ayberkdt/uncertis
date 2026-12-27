# ADR-0710: One matrix and many right-hand sides are solved together

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0348, ADR-0699, ADR-0701
- Experimental: `solve_lower_many`, `solve_upper_many`, `cholesky_solve_many`, `lu_solve_many`
  in `numerics.linalg`

## Context

The library had functions that solve for one right-hand side. Inverses, gains, projections and
distances of many points need several, so 100 calls stood in a loop over the right-hand sides
with the same matrix ([section 7](../research/computing-core/README.md)). Every call checked
the matrix again, and with the kernels of ADR-0701 it also copied it again. `lu_solve` eliminated
it again: the inverse of a matrix with `n` rows took `n` eliminations.

ADR-0348 has `solve_many` for a retained factor. It was the same loop.

## Decision

1. **Four functions for all right-hand sides at once**, `solve_lower_many`, `solve_upper_many`,
   `cholesky_solve_many` and `lu_solve_many` [EQ-LINALG-002], [EQ-LINALG-003], [EQ-LINALG-004].
   Every solution has the bits of the function for one vector. In an elimination this is so
   because the operations on one column of the right-hand side do not depend on the other
   columns. Errors are those of the function for one vector. `solve_many` and
   `whitened_squared_norms` of a retained factor call them.
2. **One elimination.** `lu_solve` is now the case of one right-hand side of the same function, so
   there is one text of the elimination and not two.
3. **The usual case first.** `solve_lower` and `solve_upper` looked after every row whether a sum
   had left the range of floats. Now they look once at the end. If a number is infinite or
   missing, if a pivot is zero or if an argument is wrong, the careful loop runs from the
   start and decides, as before. The first sum of a factorization or of a system has no terms
   and is not formed.
4. **Points of few dimensions go row by row**: the first component of all points, then the
   second one. This takes less time in Python for more than three points per dimension and up
   to seven dimensions, which is the usual case for densities.
5. **The kernels take eight vectors side by side.** The bound for the rounding errors is the one
   of the matrix product [EQ-LINALG-EXACT-001]: no partial sum is larger than the sum of the
   sizes of the coefficients times the largest component so far. The inverse of a positive
   matrix uses the same loop.
6. **The filter of Kalman does not repeat itself.** `P F'` is the transpose of `F P` in every bit
   if `P` is equal to its transpose, because its entries are sums of the same products and
   every sum is rounded once. The factor of the covariance of the innovation serves for the gain
   and for the likelihood.

## Alternatives

- **An explicit inverse and a product.** Other last digits, and larger errors.
- **An object that keeps a matrix as an array of C.** It would also help where the next
  right-hand side depends on the last solution. It needs an owner and a life time, and the most
  that it can gain is a factor of two for the kernels and nothing for Python.
- **Remember the last matrix that a kernel has seen.** A tuple does not change, but a list does,
  and hidden state is hard to test with several threads.

## Consequences

Microseconds, Python 3.13. "Before" is one call after the other, in Python before ADR-0699 and
with the kernels of ADR-0701.

| Case | Python before | now | | Kernels before | now | |
|---|---:|---:|---:|---:|---:|---:|
| Inverse of 30 rows with `lu_solve` | 22,539 | 2,113 | 10.7 | 210 | 36 | 5.9 |
| Inverse of 6 rows with `lu_solve` | 160 | 43 | 3.7 | 3.3 | 1.3 | 2.6 |
| Triangular system of 4 rows, 500 points | 777 | 475 | 1.6 | 96 | 46 | 2.1 |
| Cholesky factor of 30 rows, 30 vectors | 1,949 | 1,568 | 1.2 | 107 | 38 | 2.9 |
| Cholesky factor of 6 rows, 6 vectors | 41 | 27 | 1.5 | 2.5 | 1.3 | 1.9 |

- 89 calls in 66 modules use the new functions. Loops in which a right-hand side depends on the
  solution before it stay, and so does one that would need all vectors in memory at once
  (`marginal_variances` of a linear Gaussian problem).
- With the changes of ADR-0699 the Kalman filter takes two thirds of the time it took in Python,
  and the fit to incomplete data 72 %. Both had missed their targets before.
- One private copy of a back substitution is gone (`measurement.inference`).
- The functions of the last lines of this record were compared with the older code during the
  tests of the library: every result of every changed function, bit by bit
  ([verification](../research/computing-core/verification.md)).
