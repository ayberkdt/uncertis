# ADR-0737: Fast and slow states in one Lyapunov or Riccati equation

- Status: Accepted
- Date: 2026-12-30
- Builds on: ADR-0562, ADR-0622, ADR-0628, ADR-0736

## Context

`solve_continuous_lyapunov` solved `F P + P F' + Q = 0` as a linear system for the `n (n + 1) / 2` entries of `P`. For 16 states this took 28 ms, and the time grows with the sixth
power of their number. A small pivot was measured by the largest entry of the matrix. This has three consequences for systems whose rates or units are far apart:

- A stable system was refused with the message that two eigenvalues sum to zero, for example with the rates 1 and `1e-18` or with metres beside micrometres. Of 4,000 random
  systems with up to four states, rates between `1e-9` and `1e3` and units between `1e-9` and `1e9`, 796 were refused.
- Small variances lost their digits. The largest error of an entry was `6e-5`, measured by the deviations of its two states.
- `stationary_covariance` compared a negative variance with the largest variance of any state. For the drift `diag(0.5, -5e-15)`, which is not stable, it returned
  a covariance with the variance -1.

The regulators had a similar weakness. The doubling iteration of `solve_continuous_riccati` ended when the largest entry of the cost did not change any more. The cost of a slow mode
grows for a long time after that of a fast one has settled. Rates that differ by a factor of `1e16` or more were met by a stop after four steps, and the cost of the slow mode was too small
by sixteen digits. The residual, `1e-18`, did not show it.

## Decision

1. **The Lyapunov equation is solved in the coordinates in which `F` is triangular** (Bartels and Stewart), after balancing, with the states of large rates first. The time grows with the
   third power.
2. **The residual corrects the solution until it is settled.** If the computed triangle belongs to `F + E`, a correction is the error times the relative size of `E`. The first residual uses
   ordinary products. If its correction is not below `2^-40` of the sizes of the two states of every entry, the next ones use sums that are rounded once. A solution that does not
   settle is refused.
3. **An equation that is close to a singular one is tested with a second right-hand side**, a fixed matrix of random numbers. A singular equation can have solutions, and its residual is zero for each of them. Only a
   right-hand side with a part in every direction shows that there is not one solution.
4. **A covariance is measured state by state.** Every state gets the root of its own variance as its unit before the test for negative directions. The solution for
   `stationary_covariance` must pass the test with exact products.
5. **The doubling iteration ends when no entry changes beside the costs of its two states**, after 120 steps at most.
6. **The Newton steps of `solve_continuous_riccati` use the Lyapunov equation**, and end when the residual is in the last digits of its terms.
7. **Two kernels**: the polynomial and the squarings of `matrix_exponential`, and sums of products that are rounded once. The exact sum and the exact product of
   two floats moved to `core._exact`, so that every package can use them.

## Evidence

| Case | Before | Now | Gain | Before, no kernels | Now, no kernels | Gain |
|---|---:|---:|---:|---:|---:|---:|
| `matrices/lyapunov_16` | 32.4 ms | 0.42 ms | 77 | 28.4 ms | 5.5 ms | 5.2 |
| `matrices/exponential_24`, same bits | 22.9 ms | 0.22 ms | 106 | 19.0 ms | 11.4 ms | 1.7 |
| `matrices/riccati_6` | 4.4 ms | 0.82 ms | 5.4 | 4.6 ms | 4.1 ms | 1.1 |

| 4,000 random systems against their rational solutions | Before | Now |
|---|---:|---:|
| refused | 796 | 0 |
| largest error of an entry, measured by its two states | `6.2e-5` | `6.4e-14` |

- 401 singular equations of whole numbers with a right-hand side for which solutions exist: all are refused. Without point 3 all of them were solved.
- Regulators with the rates 1 and `1e-4` to `1e-24`: cost and gain of the slow mode are right to `1e-12`.
- 4,000 random exponentials and 20,000 random sums of products: no difference between kernels and Python functions.
- Three planted errors in C and seven in Python are found.

## Consequences

- Results of all three functions change in the last digits, and for the systems named above by more.
- A drift whose eigenvalues sum to a number near `1e-17` by its own digits is solved for these digits. `diag(0.1 + 0.2, -0.3)` was refused before.
- In floating point the message says that two eigenvalues sum to zero up to rounding errors.
