# ADR-0733: Convergence diagnostics of Markov chains in compiled code

- Status: Accepted
- Date: 2026-12-30
- Builds on: ADR-0701, ADR-0716

## Context

Every sampler looks at its chains at the end: the potential scale reduction of the ranks, the effective sample size of the bulk and of both tails for every
parameter. For two chains of 500 draws and four parameters `convergence_warnings` took 6.4 ms and `MCMCResult.summary` 14.1. Random-walk chains of this
length for a density with 40 data are drawn in 2 ms (ADR-0734), so the look at them was the longer part.

Only the products of a chain with itself had a kernel (ADR-0716). Between the steps the chains were turned from tuples into numbers and back.

## Decision

1. **Three kernels.** `_looked_up` returns the normal scores of the ranks of all draws, `_potential_scale_reduction` works on chains of any kind, and
   `_geyer_size` returns the effective sample size from the chains to the end, also for the indicators of a tail. The Python functions are the definition.
2. **One sort for both tails.** The 5 % and the 95 % quantile come from the same sorted sample.
3. **The scores are a table of the ranks 1, 1.5, 2, ...** Equal draws have the mean of their ranks, which lies between two whole numbers or is
   one. The table belongs to the number of draws and is kept for the four sizes that were used last.
4. **`mcse_quantile` and the summaries share what they have**, and the mean of a parameter is scaled by a power of two without `ldexp`.

## Evidence

| Case | Before | Now | Gain | Before, no kernels | Now, no kernels | Gain |
|---|---:|---:|---:|---:|---:|---:|
| `convergence_warnings`, 2 chains, 500 draws, 4 parameters | 6.4 ms | 1.5 ms | 4.2 | 11.8 ms | 10.9 ms | 1.1 |
| `MCMCResult.summary` of the same | 14.1 ms | 4.8 ms | 2.9 | 33.7 ms | 27.5 ms | 1.2 |
| `loops/effective_sample_size` | 0.55 ms | 0.25 ms | 2.2 | 5.7 ms | 5.4 ms | 1.05 |

Random chains are compared with the Python functions: with equal draws, constant chains, very large and very small numbers, 1 to 5 chains and 2 to 200
draws. Four planted errors and three mutants are found.

## Consequences

- Results and warnings are the same as before.
- Without kernels points 2 to 4 save 10 to 20 percent.
