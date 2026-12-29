# ADR-0706: Fourier transforms in compiled loops

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0511, ADR-0701

## Context

Spectra, convolutions, correlations, circulant and Toeplitz operators and periodic problems all
go through `numerics.transforms`. One transform of 1,000 numbers takes 1.7 ms. The kernels of
ADR-0701 do nothing for it: the time goes into list comprehensions over complex numbers.

A transform has no inner products that are rounded once, except for the direct sum. So the
freedom to add in another order does not exist here. It is not needed either: a butterfly is
a fixed sequence of additions and products, and the butterflies of one stage do not depend on
each other.

## Decision

1. **A compiled object with the tables of the Python kernel.** `DirectKernel`,
   `MixedRadixKernel`, `BluesteinKernel` and the two kernels for real data hand their
   permutation, roots and chirp to `core._compiled.Transform` at the first call. The tables are
   not computed twice, so the roots are the same numbers.
2. **The same operations.** Python multiplies complex numbers by the formula of the textbook,
   counts a float as a complex number with the imaginary part 0.0, and starts `sum` with the
   integer 0. The loop does the same. Even the products with the factor one are done where
   Python does them, because they can change the sign of a zero. From Python 3.14 on a float has
   no imaginary part, and `sum` keeps the errors of complex numbers; compiled for these versions
   the loop does that.
3. **The direct sum** uses the rule for sums that are rounded once [EQ-LINALG-EXACT-001].
4. **Whole plans.** `TransformPlan.fft` and `ifft`, `RealTransformPlan.rfft` and `irfft` ask the
   loop with the numbers of the user. Checks of the numbers, the transform and the division
   happen without a Python object in between. Numbers of other types, wrong lengths, missing
   and infinite numbers, and numbers that need the scaling by a power of two go to Python.
5. **The choice of the algorithm does not change.** The model of the work (ADR-0511) was
   calibrated for Python. In compiled code other choices would be faster for some lengths, but
   then the result would depend on whether the kernels are there.
6. **Complex arithmetic is tested when the module is loaded**: signs of zeros, 40 products of
   ordinary numbers, and a sum in which a large part cancels. If a later version of Python
   changes something again, this loop is not used until it has been adapted.
7. **Two ways to multiply.** Clang compiles the complex product of Python with fused operations if
   the processor has them in general: one of two products enters the sum without being rounded.
   So a Python for ARM processors gives other last digits if Clang has built it, as on a Mac,
   than if GCC has. The loop can do both there, and the test decides. On x86-64 it cannot. There
   are builds of Python for newer x86-64 processors that fuse; with these the loop is not used.
8. **Convolutions in Python.** The search for a good length is remembered, and a sequence of
   plain floats is recognized at once.

## Consequences

Microseconds on the machine of ADR-0701, Python 3.13. The last column is the optional backend
`numpy` with the same lists as input and output.

| Case | Python | Loop | | `numpy` |
|---|---:|---:|---:|---:|
| 16 complex numbers | 20.3 | 1.0 | 20 | 12.2 |
| 1,000 | 1,677 | 45.0 | 37 | 298 |
| 1,009, a prime number | 3,715 | 52.0 | 71 | 355 |
| 65,536 | 96,513 | 2,381 | 41 | 20,261 |
| 1,024 real numbers | 644 | 14.8 | 44 | 103 |
| Convolution of 2,000 and 150 numbers | 7,061 | 407 | 17 | 568 |

- Later the loop for odd factors was written in another way for Python 3.14, and with that it became
  slower for all versions: 1,000 numbers took 109 microseconds. The comparisons did not show
  it, because they began after that change. Since 2026-12-29 the compiler gets the factors three
  and five as constants: 1,000 numbers take 24 microseconds, 243 take 9 instead of 76, and 3,125 take
  111 instead of 773.
- The loop is faster than the backend `numpy` here because the numbers do not have to become
  an array and a list again. For arrays that exist already, NumPy itself is the better choice.
- Without kernels a convolution of this size takes 5,054 instead of 7,061.
- For lengths with a prime factor of 7 or more the last digits in Python 3.14 are not those of
  Python 3.13, with and without the loop, because Python itself adds in another way.
- 1,571 comparisons of single transforms in `tests/test_kernel_transforms.py`: every length up to
  40 and larger ones, all algorithms, both directions, three conventions, zeros with signs,
  very large and very small numbers.
