# ADR-0729: All covariances of a point at once, in every model that rests on them

- Status: Accepted
- Date: 2026-12-30
- Builds on: ADR-0699, ADR-0701, ADR-0711

## Context

A Gaussian process has a function for the covariances of one point with all others since ADR-0699, and a kernel for it since
ADR-0701. Five other modules asked for one covariance after the other: the calibration with an emulator, stochastic kriging,
processes with sampled parameters, the emulators of whole fields and Bayesian quadrature. In the profile of the examples this
were 6 million calls.

## Decision

1. **These modules ask for a row at a time**, with the function that exists. There is no new kernel and no new formula.
2. **The process with sampled parameters forms its matrix and solves its systems with the functions of the Gaussian process
   and of `numerics.linalg`.** Two loops of its own are gone. Its density needs one triangular solve and no longer two.
3. **The covariance of a model discrepancy in `inverse` stays as it is.** `inverse` lies below `uq`, which has the function. Moving
   the function down for one caller would move its equation, its tests and its public name.

## Evidence

| Case, with kernels, without other programs | Before | Now | Gain | Target |
|---|---:|---:|---:|---:|
| `models/calibration` | 3.02 ms | 0.53 ms | 5.7 | 4 |
| `models/stochastic_kriging` | 1.88 ms | 0.38 ms | 5.0 | 4 |
| `models/sampled_process` | 25.1 ms | 4.7 ms | 5.3 | 8, **missed** |

The target of the third case came from a measurement beside other programs, 84 ms. One density takes 25 microseconds now, and 14 of
them are the covariances and the factor of the matrix. Without kernels the first two take 8 to 11 % less than before, and
the third between 1 % less and 4 % more.

The digests are the same. 6,400 random models of these kinds, one in three with a spoiled argument, have the same results and
errors as before, with kernels and without. The tests of the models compare with matrices that are formed from
`kernel_value`, one pair after the other.

## Consequences

- Results, errors and defaults are the same as before.
- `gp_bayes` has no triangular solves of its own any more. They treat numbers beyond the range of a float as those of the library
  do, and a density whose quadratic form is no finite number is zero, as before.
