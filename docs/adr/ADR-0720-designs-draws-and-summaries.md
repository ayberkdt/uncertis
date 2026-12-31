# ADR-0720: Designs, random rows and summaries without a loop in Python

- Status: Accepted
- Date: 2026-12-29
- Builds on: ADR-0704, ADR-0718, ADR-0719

## Context

After ADR-0719 the runs of a cheap model were no longer the expensive part of a study. A study of 4,000 points
took 14 milliseconds, and the runs with the model a fifth of them. Half of the time went into
`statistics.variance`: the module of Python adds fractions, so that its result is the exact variance, rounded once.
Another part was the drawing of the points, one number after the other.

A generator of Python cannot be used from C without a call for every number.

## Decision

1. **A kernel gets the state of the generator and returns the next one.** `random.Random.getstate()` and `setstate()`
   are public. So a kernel that draws is a function without side effects: it can be compared with the
   Python function like any other, and if it steps aside, nothing has been drawn. `uncertis.core._draws.drawn_by`
   puts such a kernel in front of a function that takes a generator. Taking the state out and putting it
   back takes 24 microseconds, so tables below 100 to 256 numbers are drawn in Python. An instance of a
   class of the user that is derived from `random.Random` is always asked in Python.
2. **Rows of numbers are drawn as a table.** Uniform rows, rows of normal variables and rows of both in turns. Eleven
   methods of reliability and sensitivity analysis draw their points in this way. The order of the numbers is
   that of the loops before.
3. **Designs go through kernels.** Latin hypercubes, Halton sequences with their permutations, and digital nets with
   digital shifts or Owen's scrambling. The first point of a net follows from the digits of its number, so
   that points can be left out at no cost; before, all of them were formed. The direction numbers of an
   axis are kept once they are known.
4. **Variances come from exact sums.** `ExactMoments` (ADR-0704) forms the sum and the sum of squares as integers. The
   exact variance follows from them, and rounding it once gives the float of `statistics.variance`. The 58 places
   that called `variance`, `stdev`, `pvariance` or `pstdev` of the module use these sums now. Data
   that are not finite floats go to the module as before, with its errors.
5. **The indices of Saltelli et al. have a kernel**, which also serves the rows of their bootstrap.
6. **Chains of a level use tables.** All noise of a level is drawn at once, and a kernel forms the proposals of all
   chains for a step.
7. **A gradient by differences whose values are all finite is formed directly.** The search for a one-sided formula
   starts only if a value is missing.

When the module is loaded, a permutation and the state behind it are compared with those of Python, next to the
normal variables of ADR-0718. If a later version of Python shuffles in another way, the kernels are left out.

## Evidence

All 211 pairs of a method and a model of ADR-0719 have the same bits, the same counts and the same errors
as before, with kernels, without them and in the checked mode. 504 designs with 1 to 3,000 points in up to 7
dimensions agree with those of the version before. The four functions of `statistics` were compared for 60,000 lists
of 0 to 60 numbers from 5e-324 to 1e300, among them infinite and missing ones, integers and equal numbers: 240,000
results with the same bits or the same kind of error.

| Case | Before this part | Now | |
|---|---:|---:|---:|
| `studies/designs`, four designs with 1,024 points in 6 dimensions | 8.17 ms | 0.78 ms | 10x |
| `studies/propagate`, 4,000 points | 39.4 ms | 4.22 ms | 9.3x |
| `studies/propagate_correlated` | 53.8 ms | 5.38 ms | 10x |
| `studies/propagate_latin` | 45.5 ms | 4.57 ms | 10x |
| `studies/propagate_sobol` | 46.2 ms | 4.41 ms | 10x |
| `studies/bootstrap_variance` | 73.8 ms | 20.9 ms | 3.5x |

The variance of 1,000 numbers takes 20 microseconds instead of 450, and 190 without kernels. Without kernels
the cases above are 1.0 to 1.9 times as fast as before.

## Consequences

- Methods that draw a table need its memory before the first run. They kept the points before as well.
- A generator that serves two threads at the same time gave each of them some numbers of one sequence. Now both can
  get the same numbers. The library gives every task a generator of its own.
- `statistics.variance` of integers can be an integer, and stays so.
