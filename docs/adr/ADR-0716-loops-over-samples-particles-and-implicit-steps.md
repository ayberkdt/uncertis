# ADR-0716: Loops over samples, particles and implicit steps in compiled code

- Status: Accepted
- Date: 2026-12-28
- Builds on: ADR-0701, ADR-0702, ADR-0713, ADR-0714

## Context

A profile of all 58 examples with the kernels of the first three parts still showed loops in Python that
no kernel stood for: the autocorrelations behind an effective sample size, the sums behind a bandwidth
or a dependence index, the matrices of particle filters, the basis of a polynomial chaos, the linear
systems of the stiff integrator, the likelihood of a sample, one of the two orderings of a sparse
matrix. Section 8 of the [scope](../research/computing-core/README.md) names seven cases and how much
faster each has to become.

## Decision

1. **A kernel gets a whole loop.** An effective sample size needs hundreds of inner products of one chain
   with itself. A kernel for one product would be called 250 times and convert the chain every time. So the
   Python code is divided where a complete piece of work ends: Geyer's sequence of autocorrelations, all
   rows of distances, all particles of a step, one round of the iteration for the stages and the guess for
   the next ones. The 17 new functions are private and have the bits of the code that they were taken from.
2. **Particles move together.** The filters draw the noise of all particles first, in the order in which
   the single particles got it, and then move the cloud. The draws are the same.
3. **Floats and complex numbers side by side.** The matrices of the implicit method have complex entries
   on the diagonal and floats beside it. Python treats a float in front of a complex number differently from
   a complex number with the imaginary part zero, and changed that in version 3.14. The kernel remembers
   for every entry what it is. When the module is loaded, nine operations are compared with those of the
   interpreter; if one differs, these kernels are not used.
4. **Sums with more terms.** The cross-validation of a bandwidth has one term for every pair of values.
   The proof behind the sums that are rounded once needs a limit for the number of terms only so that nothing
   overflows. For terms below `2^900` it is now `2^40` instead of `2^20` ([EQ-LINALG-EXACT-001]).
5. **Work that repeats itself.** The normal scores of the ranks `1 .. n` are kept for the last four sizes,
   because every parameter of a run has the same number of draws.
6. **The library records its own laws.** A fit evaluates the density of one law for every value of a
   sample at every trial of the optimizer. For 16 laws the density is recorded once as a function of the
   parameters and the point ([ADR-0715](ADR-0715-recorded-functions.md)), and the record is repeated along the
   sample. These densities depend on nothing else, so nobody has to choose this.
7. **The same operations with fewer steps of the interpreter**, where no kernel is needed: `map` with a
   function in C instead of a loop, a list instead of a generator, one division instead of one for every
   column.

## Evidence

Python 3.13; the times are those of `benchmarks/computing_core.py`. The last column is without kernels.

| Case | Before | Now | | Wanted | Without |
|---|---:|---:|---:|---:|---:|
| Effective size of 4 chains with 500 draws | 7.35 ms | 0.68 ms | 10.8x | 10x | 1.00x |
| Bandwidth for 100 values | 84.1 ms | 5.76 ms | 14.6x | 8x | 1.11x |
| Dependence index, 80 runs | 3.11 ms | 0.74 ms | 4.2x | 4x | 0.95x |
| 100 predictions of a polynomial chaos | 2.19 ms | 0.37 ms | 6.0x | 4x | 1.20x |
| Particle filter with 100 particles, 10 steps | 5.05 ms | 2.00 ms | 2.5x | 2x | 1.17x |
| Fit of a curve with 4 parameters | 2.32 ms | 1.19 ms | 1.9x | 1.5x | 1.18x |
| Stiff reaction, 194 steps | 18.9 ms | 8.8 ms | 2.2x | 2x | 1.00x |

The log likelihood of 100 values takes 11 instead of 81 microseconds for the generalized extreme value
law and 7 instead of 33 for the normal law. The minimum degree ordering of a grid with 3600 nodes takes 22
instead of 129 ms.

`tests/test_kernels.py` compares every kernel with its function on random and on spoiled arguments,
`tests/test_kernel_loops.py` compares the callers. 23 planted errors, 17 in the C files and 6 in Python,
are all found. A comparison with spoiled arguments found one error while the kernels were written: an order
of the unknowns that names a row twice, which no caller passes, gave another result than the Python function.

The stiff reaction was measured twice. At first the code before took 22.3 ms and the new one 10.6. After a
restart of the virtual machine the code before took 18.9 ms, and the target was missed with 1.8x. The guess
for the next step became a kernel then. 120 random stiff systems have the bits of the old code.

## What is left

The functions of the user take most of the time of a fit and of a stiff integration now. They can be
recorded (ADR-0715).

## Alternatives

- **NumPy** for these loops. It is not a dependency of the core, and its sums have other last digits.
- **One kernel for each operation.** The calls would take longer than the operations.

## Consequences

- `PivotedFactor.solve` returns a tuple.
- `kernel_report().excluded` can name more kernels on a machine with another mathematical library.
- The dependence index is 5 % slower without kernels: its loops over rows are functions of their own now.
