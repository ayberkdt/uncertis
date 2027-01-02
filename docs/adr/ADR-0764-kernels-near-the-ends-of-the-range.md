# ADR-0764: Kernels near the ends of the range

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0710, ADR-0731, ADR-0739

## Context

One test of the whole suite failed with kernels and passed without them: `kde_bandwidth` of four numbers near `2^-1000` that differ in the last place was zero instead of `8.3e-318`. The random arguments with which every kernel is compared had numbers of ordinary size and a few special values. So all kernels were compared once more with whole arguments, or some of their numbers, carried to the ends of the range by a power of two, 1,000 times each. 145 of 151 functions gave the bits of Python or its errors. The other six had three causes:

- **Spread of a sample** (ADR-0731). The deviations are divided by a power of two. If all of them are below `2^-1024`, the factor `2^k` is no float but infinite, and the spread was zero.
- **Products and triangular systems with eight columns side by side** (ADR-0710). Whether the last digit of a sum is certain is decided with the bound `n u R C`, where `R` belongs to the row and `C` to the column. It was formed as `(n u R) C`. For rows below about `2^-1022` the first product is zero or nearly so, however large `C` is, and a doubtful digit counted as certain. In 29 of 3,000 comparisons of triangular systems a last digit differed.
- **Pivots of sparse factors** (ADR-0739). A diagonal entry is preferred if it is at least the threshold times the largest candidate. This product can underflow to zero, and then a zero on the diagonal was the pivot. The Python function divides by it and raises `ZeroDivisionError`; the kernel returned factors with infinite entries. This needs `pivot_tolerance=0` and a threshold of about `1e-300`, so it is hardly met in practice.

The checks of the compiler (`tools/kernel_checks.py memory`) reported a fourth place with the new arguments. The length of a vector (ADR-0738) divided zero by zero for numbers from `2^1022` on, because the exponent field of its scale is zero there. All callers refuse a result that is no number and let Python form the length, so no result was wrong.

## Decision

1. The deviations are scaled with `ldexp` where the factor is no float.
2. `R C` is formed first. If `n u R C` is below `2^-1021`, all errors and their sums are multiples of `2^-1074` below that size, so they are exact and no bound is needed. Otherwise no factor underflows.
3. A zero is never a pivot, in the kernel and in the Python function.
4. The length steps aside from `2^1022` on.
5. The comparison near the ends of the range is part of the test suite, with 150 arguments for every kernel.

## Evidence

- After the corrections all 151 functions agree for 5,000 other arguments each, 755,000 comparisons in both modes with kernels.
- Planted again, each of the four errors is found (two of them by sums that lie beside the middle between two floats).
- The whole test suite passes with every call of a kernel compared with its Python function (`UNCERTIS_KERNELS=check`), and the checks of addresses and undefined behaviour are clean.
- Products and solutions with eight columns take as long as before: 0.27 microseconds for three rows, 130 for 60, with differences below the noise of 3 %.

## Consequences

- Results that were right do not change. For ordinary numbers nothing was wrong.
- `sparse_lu_factor` with a tiny threshold takes the largest candidate instead of raising an error.
