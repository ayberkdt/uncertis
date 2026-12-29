# ADR-0723: Resamples and permutations without loops in Python

- Status: Accepted
- Date: 2026-12-29
- Builds on: ADR-0704, ADR-0705, ADR-0720

## Context

Many answers of the library come with an interval from a bootstrap or with a p-value from a permutation test.
Both draw the same data again some hundred or thousand times. A bootstrap interval for the variance of 500
outputs took 74 ms with 200 resamples, and about half of that went into the random numbers. A test of
independence with `hsic_indices`, 300 points, five inputs and 199 permutations took 0.8 s. There the statistic of
the permuted sample takes the time: it adds a product for every pair of points.

The loops were written in 18 modules, each with its own `shuffle`, `choices` or `randrange`.

## Decision

1. **One place draws the rows.** `uncertis.core._draws` has `resamples`, `picks`, `shuffles` and
   `shuffled_blocks`. They return what `choices`, `randrange` and `shuffle` of the generator would return, one
   call after the other, as tuples. The items can be any objects. 22 public methods use them now.
2. **Rows are drawn in parts** of 65,536 items, so a long test takes no more memory than a short one. The
   generator of such a loop may serve nothing else in the meantime, and methods whose generator does keep their loops:
   the local permutations of `conditional.py`, the swaps of `shapley.py`.
3. **Statistics of permuted samples take all permutations of a part at once.** New kernels form the products of
   the distance correlation, the inner products of Gram matrices, and the sums over pairs behind the energy
   distance and the mean discrepancy. Eight permutations advance side by side. Every sum adds its terms in the
   order of Python, because the built-in `sum`, `math.sumprod` and plain additions have last digits that depend
   on it.
4. **Distances are formed once per pair.** The energy test and the discrepancy test formed each of them twice.
5. **The mean of a sample** is `rounded_sum(sample) / n`. The kernel forms the number of `math.fsum`.

## Evidence

CPython 3.13, against the code before the fifth part of the programme; all results have the same bits:

| | Before | Now | Now, without kernels |
|---|---:|---:|---:|
| Interval for a variance, 200 resamples of 500 numbers | 73.8 ms | 1.8 ms | 39.5 ms |
| Interval for a mean, 500 resamples of 200 numbers | 7.4 ms | 1.6 ms | 9.2 ms |
| Comparison of two means, 999 permutations of 110 numbers | 15.7 ms | 2.2 ms | 15.7 ms |
| Two tests of independence, 199 permutations of 100 points | 161 ms | 11 ms | 133 ms |
| Two tests for equal laws, 499 permutations of 80 vectors | 42 ms | 4.4 ms | 39 ms |
| `hsic_indices`, 300 points, five inputs, 199 permutations | 812 ms | 62 ms | |
| `energy_distance_test`, 300 vectors, 999 permutations | 489 ms | 19 ms | |

A script runs all 22 methods and compares every digit of their results with the code before: without kernels,
with them, and in the checked mode. The tests compare the rows with the methods of `random.Random` for items of all
kinds, and the sums with rational arithmetic, with matrices that are not symmetric, so that a row cannot pass for a
column. Eight errors planted in the C files and four in Python are all found.

## Alternatives

- **Weights instead of rows** for a bootstrap of sums: a row becomes a vector of counts. That is quicker for means
  only, and it has other last digits.
- **Fast distance covariance** in `n log n` steps for one-dimensional data (Huo and Székely 2016). It forms
  another sum, with cancellation, and does not help the other statistics. For 300 points the kernel needs 0.08 ms
  for a permutation.
- **Exact sums** for all statistics, which would make them free of the order. They would change the last digits of
  published results without a gain in the p-values, which are counts.

## Consequences

- A statistic of the user gets the same tuples as before.
- An interrupted or failed method may have drawn more numbers from its own generator than before. No method hands
  such a generator to its caller.
