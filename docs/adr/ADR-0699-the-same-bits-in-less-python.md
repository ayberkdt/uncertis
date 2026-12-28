# ADR-0699: The same bits in less Python

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0081, ADR-0348, ADR-0497

## Context

The 58 examples were profiled and every dense kernel was timed
([measurements](../research/computing-core/README.md)). The arithmetic takes a small share of
the time. The rest is spent on calls of functions, on loops over vectors with three or four
components, on names for error messages that never appear, and on products of matrices that
were written out by hand.

A faster version is only useful here if nobody has to check results again. So the rule for
this decision is: the results keep every bit, on every Python version.

## Decision

1. **Products of matrices.** `matvec` and `matmul` check the lengths of the rows and the
   finiteness of the results once per row instead of once per entry. If anything is unusual,
   the old path runs: entry by entry through `dot`, which scales products beyond the range.
   `solve_upper` finds the components from the last one on, which saves a copy per row. The
   sums are rounded once, so the order of their terms does not matter.
2. **Checks of vectors.** `as_vector` and `coerce_finite_sample` look at all types and at one
   sum first. Only if a value is not a plain finite float are the values checked one by one,
   which finds the first offender and names it. Before, a name such as `matrix[3][7]` was
   built for every entry of every matrix.
3. **Formulas for short vectors.** `core._elementwise.Elementwise` writes a formula such as
   `y + h * k` out for the length of the vector. The integrator with event detection, the
   interpolant inside a step and the distance of a Gaussian process use it.
4. **The search for a dip inside a step.** The integrator refuses a step on which the event
   function may dip below zero and return. The full test is skipped if the lowest of the five
   values is above 0.13 times their spread. A dip is impossible then [EQ-NUM-ODE-011].
5. **Functions of plain numbers.** The functions of `admath` and the check of an argument of
   a distribution look for a plain float first and for a derivative afterwards.
   `RealIntervalConstraint.validate` checked every parameter twice and now does so once. A
   plain float between both bounds is accepted by a single condition.
6. **Products written by hand.** Ensemble filters, the particle filter, random fields, Markov
   chains, incomplete data and the emulator of Kennedy and O'Hagan call the products of
   `numerics.linalg` or pair two columns with `map`. The source has 542 inner products that
   are written as a generator. All of them together take 0.4 % of the time of the examples, so
   the others stay.
7. **One point against many.** The posterior that active learning keeps for thousands of points
   forms the covariances of a point with all readings in one pass and solves with
   `solve_lower`, so the kernels of ADR-0701 and ADR-0702 apply to it.
8. **Trouble is looked for once.** `solve_lower` and `solve_upper` looked after every row whether a
   sum had left the range of floats. Now they look once at the end. If a component is infinite
   or missing, if a pivot is zero or if an argument is wrong, the careful loop runs from the
   start and decides, as before. The first entry of a row has nothing to subtract, so
   `cholesky` and the solves form no sum for it. `identity` cuts all rows from one line, `add`
   compares all lengths at once, and `symmetric_eigen` holds the two rows that it rotates.

## Consequences

Times in microseconds, Python 3.13, `benchmarks/computing_core.py`:

| Case | Before | After | |
|---|---:|---:|---:|
| Integration up to an event (then ADR-0708) | 6,345 | 3,290 | 1.9 |
| Ensemble update | 772 | 491 | 1.6 |
| Draws of a random field | 524 | 339 | 1.5 |
| Particle filter | 8,840 | 5,830 | 1.5 |
| Extreme-value law, 200 densities | 314 | 209 | 1.5 |
| Kalman filter, 100 steps (with ADR-0710) | 28,400 | 19,300 | 1.5 |
| Upper triangular system, n = 6 | 3.37 | 2.34 | 1.4 |
| Fit of the extreme-value law | 31,000 | 21,500 | 1.4 |
| A normal law with new parameters | 1.24 | 0.87 | 1.4 |
| Incomplete data (with ADR-0710) | 80,400 | 57,700 | 1.4 |
| Matrix product, n = 6 | 19.1 | 14.2 | 1.3 |
| Normal law, 200 densities | 113 | 84 | 1.3 |
| Posterior at 1,000 points with 30 readings | 60,600 | 46,300 | 1.3 |
| Logistic regression | 12,500 | 10,500 | 1.2 |
| Eigenvalues, n = 30 | 28,100 | 24,100 | 1.2 |
| Matrix product, n = 30 | 1,330 | 1,220 | 1.1 |

Next to nothing was gained for the singular values, a Gaussian process, the Taylor method and
the probabilistic programs. For a product of large matrices `math.fsum` itself takes nearly
all of the time. Python cannot do better there with the same bits; ADR-0701 can.

The digest of every case is unchanged on Python 3.11, 3.12 and 3.13. A digest is one point, so
`tools/same_results.py` compares two versions of the library on random arguments as well. A third
of them is spoiled, and an error has to be the same error with the same message.

Results at the end of the range of floats:

- A step of the integrator whose event function has values beyond `1e154` raised an
  `OverflowError` in the search for a dip. If no dip is possible, it does not any more.
- `matmul` scales sums whose parts overflow, the sums written by hand did not. An ensemble update
  whose sum fits in the end returns it now. Members beyond the range came back as infinite
  numbers in some cases and as an intermediate overflow in others; now they are always an
  `OverflowError`.
