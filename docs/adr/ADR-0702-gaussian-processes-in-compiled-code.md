# ADR-0702: The likelihood of a Gaussian process in one kernel

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0701

## Context

The fit of a Gaussian process with 30 points takes 126 ms. The kernels of ADR-0701 do not
change that. The likelihood does not call the functions of `numerics.linalg`. It has loops of
its own, because they form the value and the gradient from one factorization.

Two of these loops add products with `math.sumprod`, which exists since Python 3.12. It takes the
exact error of every product along and keeps the sum in three doubles. Its result is almost always
the exact sum rounded once, but the last digit may depend on the order of the terms. So the
rule of [EQ-LINALG-EXACT-001] does not apply, and eight lanes are not allowed.

## Decision

1. **One kernel for the whole likelihood.** `_likelihood_parts` returns the value and the three
   sums of the gradient. The kernel matrix, its factor and the inverse of the factor never become
   Python objects.
2. **The order of Python, many sums at a time.** The terms of one sum are added in the order in
   which `math.sumprod` gets them, with its own algorithm. But all sums of one row have the same
   second factor, so they advance together, four in one instruction. Before Python 3.12 the
   function uses `math.fsum`, and the kernel follows with the rule for sums that are rounded
   once.
3. **Kernels for the work after the fit**: the kernel matrix, its factor, the inverse of the
   factor, the condition number, and the covariances of a new point.
4. **More is tested when the module is loaded**: sums of products against `math.sumprod`, on terms
   whose digits do not fit into three doubles, and squares against `x ** 2`. If one of them
   differs, the kernels that use it are left out.

## Consequences

One evaluation of the likelihood with its gradient, in microseconds, on the machine of ADR-0701:

| Points, inputs | Python 3.13 | Kernel | | Python 3.11 | Kernel | |
|---|---:|---:|---:|---:|---:|---:|
| 10, 2 | 139 | 9 | 15 | 230 | 9 | 24 |
| 30, 2 | 1,038 | 66 | 16 | 2,051 | 63 | 33 |
| 100, 3 | 39,575 | 1,250 | 32 | 82,217 | 1,024 | 80 |
| 200, 5 | 270,802 | 11,727 | 23 | 600,259 | 10,314 | 58 |

- A fit with 30 points takes 10.7 instead of 126 ms. The rest is the optimizer, in Python.
- A prediction takes a sixth of the time.
- The existing tests that compare this module with frozen copies of older versions pass with
  the kernels and in the checked mode.
