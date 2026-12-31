# ADR-0718: Laws of probability in compiled code

- Status: Accepted
- Date: 2026-12-29
- Builds on: ADR-0701, ADR-0711, ADR-0717

## Context

A study draws its inputs by mapping random numbers through quantiles. For a normal, uniform or Weibull
input this takes 0.1 to 0.4 microseconds. Gamma, beta, Student and Fisher laws have no closed quantile. The
library searches for the point whose tail has the wanted logarithm, and every step evaluates an
incomplete gamma or beta function in Python, much of it with numbers that consist of two doubles. One
quantile takes 90 to 190 microseconds. So one gamma input makes a study of a million points 90
seconds longer. Critical values, confidence intervals and tests call the same functions.

Section 9 of the [scope](../research/computing-core/README.md) sets the targets, group J.

## Decision

1. **The same steps in C.** Kernels stand in front of `regularized_gamma_p`, `regularized_gamma_q` and
   `regularized_beta_pair`, in front of the search for a quantile and in front of the sums of binomial masses.
   They perform the operations of the Python functions in the same order: arithmetic with two doubles, series,
   continued fractions, the expansion for large shapes, Brent's method. A quantile found by a search depends on
   its path, so another algorithm would have other last digits.
2. **They step aside** for shapes from 10,000 on in the beta function, for very small second shapes, for the
   ends of the range where Python looks for the nearest double, and for series that do not converge.
3. **A register of laws.** A class says with one decorator which family it belongs to and which attributes are its
   parameters, and with one more that a kernel may answer for a method. The methods stay as they
   were and remain the definition. A class derived from one of these is not in the register, because it
   may have changed a method.
4. **Draws with Python's generator.** `sample` of 21 laws forms its random numbers in C: the generator of Matsumoto
   and Nishimura, started like `random.Random(seed)`, `gauss`, and the method of Marsaglia and Tsang for gamma laws.
   The samples have the bits that they had. Before the first kernel draws, 1,600 numbers are
   compared with `random.Random`; one other bit leaves these kernels out.
5. **Tables are written by a program.** `tools/kernel_tables.py` writes `native/constants.h` from the Python modules
   that own the numbers, and a test compares them.
6. **One exponent instead of two.** The prefactors of the incomplete functions formed their exponent in doubles
   first, only to find out whether it is far below the range, and then once more in two doubles. The second one can
   tell that as well. For shapes above 100 this also saves a calculation with fractions. No result changes.

## Evidence

Python 3.13; times of `benchmarks/computing_core.py`.

| Case | Before | Now | | Wanted |
|---|---:|---:|---:|---:|
| 50 quantiles of a gamma law | 4.50 ms | 0.135 ms | 33x | 30x |
| the same with the shape 64 | 7.63 ms | 0.137 ms | 56x | 30x |
| of a beta law | 7.85 ms | 0.21 ms | 37x | 20x |
| of a Student law | 7.44 ms | 0.22 ms | 34x | 20x |
| of a Fisher law | 8.82 ms | 0.23 ms | 39x | 20x |
| of a normal law with one end | 0.98 ms | 0.058 ms | 17x | 5x |
| of a Poisson law | 1.54 ms | 0.19 ms | 8x | 5x |
| Both tails of four laws at 80 points, 40 binomial tails | 18.1 ms | 0.46 ms | 39x | 10x |
| 5,000 normal and 5,000 gamma draws | 4.29 ms | 0.46 ms | 9.4x | 5x |

Without kernels the same cases take between 0.97 and 1.06 of their time before.

- 3.3 million random arguments, a third of them near an end of the range, and 150,000 samples: no difference
  between a kernel and its function.
- The 674 tests about laws, tails, quantiles, samplers and probabilistic programs pass in the mode that compares
  every result.
- 14 errors that were planted into the new C files are found.

## Consequences

- Functions that call a quantile in a loop become faster without being changed.
- The accuracy is that of the Python functions, no better and no worse.
- Kernels that draw need `sin` and `cos` of the library that Python uses. If the module brings functions of its own,
  as one built by MinGW does, samples come from Python.
