# ADR-0731: Spread and order of a sample in compiled code

- Status: Accepted
- Date: 2026-12-30
- Builds on: ADR-0701, ADR-0720, ADR-0730

## Context

A look at a sample of 5,000 measurements, with mean, variance, median and quantiles, took 5.4 ms with the kernels. The two parts without a kernel
were the sum of squared deviations and the order of the numbers. The documentation of `quantiles` also promised that several quantiles
come from one sort. They did not: each of them sorted the sample again.

## Decision

1. **`_squared_spread` is a kernel for the corrected sum of squared deviations.** The Python function is the definition: deviations from the
   refined mean, scaled by a power of two, and their sum of squares less the square of their sum divided by the count. `variance`, `stdev` and the
   functions that use them ask it, and no longer build a tuple of deviations that nobody reads.
2. **`_sorted_floats` sorts 256 and more floats by their bits** in six rounds of counting, of which it leaves out those in which all
   numbers agree. The result is the one of `sorted`: equal numbers keep their order, which can only be seen at the two zeros. Shorter samples
   and samples with missing numbers go to `sorted`.
3. **All quantiles of one call come from one sorted sample**, as the documentation says.

## Evidence

| Case | Before | Now | Gain | Target |
|---|---:|---:|---:|---:|
| `input/array_sample_5000`, with kernels | 5.42 ms | 0.44 ms | 12 | 10 |
| `input/array_sample_5000`, without | 4.50 ms | 2.36 ms | 1.9 | |

A part of this gain belongs to ADR-0730, because the sample is an array.

Two planted errors, one in the order of the zeros and one in the correction of the mean, are found by the tests of the kernels. The
digests of all cases are the same as before.

## Consequences

- Results and errors are the same as before.
- A sample that is sorted already gains less, because `sorted` recognizes it. With 5,000 numbers in order the kernel is not faster than `sorted`.
