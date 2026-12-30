# Computing core: measurements, order of work and acceptance targets

Written on 2026-12-27 against `information-and-geometry` at `4e81da0a`, **before** any change
of the library on this branch. The targets in section 4 were fixed before the code they
judge. If a target is missed, [verification.md](verification.md) says so; the number here is
not changed.

## 1. What was measured

All times on one machine with two cores (Xeon, 2.8 GHz), CPython 3.13.

**The 58 examples** were run under a profiler. Without the time that Matplotlib spends on
text they take 2,587 s. No single place dominates:

| Where | Share |
|---|---:|
| Built-in functions, above all `math.fsum`, `sum`, `isinstance`, `append` | 27 % |
| Integration with a fixed step up to an event (`numerics.ode.fixed_step`) | 7.6 % |
| Taylor coefficients of recorded programs (`autodiff.recurrences`) | 4.8 % |
| Dense linear algebra (`linalg.dense`) | 3.7 % |
| Derivatives by dual numbers | 2.8 % |
| Probabilistic programs | 2.7 % |
| Gaussian processes | 2.6 % |
| Extreme-value law | 2.1 % |
| Checks of single numbers (`core.validation`), 105 million calls | 2.1 % |

The source has 542 inner products that are written out as a generator. They look like an easy
gain, but all of them together take 0.4 % of the time. They stay as they are, except where a
measured workload is held up by one.

**One operation at a time.** The table gives microseconds. The last column is the time of the
same arithmetic in compiled code that returns the same bits, from a trial before this text.

| Operation | n = 6 | n = 30 | trial, n = 30 |
|---|---:|---:|---:|
| Inner product | 0.5 | 1.1 | 0.14 |
| Matrix product | 19 | 1,330 | 81 |
| Cholesky factor | 7.7 | 272 | 42 |
| Inverse of a positive matrix | 43 | 1,690 | |
| Linear system | 27 | 754 | |
| Eigenvalues and vectors, symmetric | 213 | 28,100 | |
| Singular values | 370 | 35,700 | |

Almost all of this time is spent on calling functions and on creating objects, not on
arithmetic: one product and one addition take less than a nanosecond.

**Recorded programs.** A recorded function is run by a loop over its operations: 180 ns per
operation. Written out as one Python function it needs 20 ns.

## 2. What must not change

1. **The bits.** A faster version returns the same bits as the slower one, on every Python
   version. `math.fsum` rounds the exact sum of the rounded products. This makes the result
   independent of the order of the terms, and it is the reason why a compiled kernel can
   return the same number while it works in another order. `math.sumprod` and `sum` are not a
   replacement: their last bits differ from `fsum`, and from one Python version to the next.
2. **The default installation.** `pip install uncertis` needs no compiler and no other
   package, and the wheel stays `py3-none-any`. Compiled code is an option.
3. **The reference.** The Python source defines every result. A compiled kernel either returns
   what the Python source returns, or it steps aside and the Python source runs: for
   integers, infinities, missing numbers, numbers near the end of the range, wrong shapes and
   everything that raises an error.
4. **Station keeping** gets a repository of its own. Its files are not touched.

## 3. Order of work

| Part | Content |
|---|---|
| A | The same bits in less Python: products of matrices, solves, eigenvalues, recorded programs, events, Taylor coefficients, Gaussian processes, distributions, filters |
| B | Compiled kernels with the same bits: dense linear algebra, recorded programs, Taylor coefficients, checks of numbers, interval products; a mode that runs both versions and compares them |
| C | Sums that do not depend on how the work is divided, and long runs whose bookkeeping does not grow with the square of their length |
| D | A check of the machine: is the arithmetic what the library assumes? |
| E | Proof of the rounding test, search for a counterexample in small number formats, random comparison, sanitizers, several compilers |

Part A comes first because everybody gets it.

## 4. Acceptance targets

### Every change

| Target | Limit |
|---|---|
| Digest of every benchmark case, Python 3.11, 3.12, 3.13 | the same as before |
| Slowest change of a benchmark case that is not improved | 5 % slower |
| Results on random input, old code against new code | the same bits, or the same error |

### A. Without compiled code

| Case of `benchmarks/computing_core.py` | At least |
|---|---:|
| Matrix product, n = 3 to 12 | 1.4 times faster |
| Recorded value and recorded Hessian | 4 |
| Event integration | 2 |
| Taylor method | 1.3 |
| Gaussian process, fit and prediction | 1.3 |
| Kalman filter | 1.4 |
| Incomplete data | 1.3 |
| Extreme-value law | 1.3 |
| Eigenvalues, n = 30 | 1.5 |
| All examples together, without Matplotlib | 10 % less time |

### B. With compiled kernels

| Case | At least |
|---|---:|
| Inner product, n = 3 / 60 | 2.5 / 5 times faster than the baseline |
| Matrix product, n = 6 / 30 / 60 | 10 / 25 / 30 |
| Cholesky factor, n = 6 / 30 | 8 / 12 |
| Linear system, n = 30 | 15 |
| Eigenvalues, singular values, n = 30 | 25 |
| Recorded value | 15 |
| Taylor method | 8 |
| Kalman filter | 4 |
| Enclosure of a linear system | 5 |

| Verification | Limit |
|---|---|
| Random inner products, compiled against Python, with cancellation, ties and tiny numbers | 10 million, no difference |
| Whole test suite in the mode that runs both versions, Python 3.13 and 3.11 | no difference |
| GCC and Clang, `-O0` to `-O3`, with and without the instructions of the machine | the same digests |
| Address, undefined-behaviour and leak checks | no report |
| Memory exhausted at every possible place | an error or the right result, no crash |

### C. Sums and long runs

| Target | Limit |
|---|---|
| Sum, mean and variance of the same data, cut into blocks and ordered in 1,000 ways | one single result |
| Bookkeeping of a run of 4,000 blocks | grows in proportion to the blocks |
| A run that is killed at a random moment | continues without loss of a finished block |

### D. Check of the machine

| Target | Limit |
|---|---|
| Subnormal numbers replaced by zero, another rounding direction, fused operations | each is found, on a machine or a compiled program that really does it |

### E. Proof

| Target | Limit |
|---|---|
| The rounding test never accepts a wrong result | proof in Lean from the listed assumptions on rounding, without new axioms |
| The same statement in small number formats | every case checked by enumeration |

## 5. Known limits

- A compiled kernel for `exp`, `log` or `sin` returns the bits of Python only if both use the
  same mathematical library. This is tested when the kernels are loaded; it is not proven.
- The digests hold for one machine type. They are not promised for other processors.
- Times on a machine with two cores say nothing about parallel efficiency on many cores.

## 6. Second part, written on the same day after parts A to D and before its own code

The kernels of part B do nothing for three kinds of work that many modules share. The times are
those of the Python functions after part A, on CPython 3.13
(`benchmarks/results/computing_core_second_before_py313.json`).

| Work | Time | Where it goes |
|---|---:|---|
| Fourier transform of 1,000 numbers | 1.66 ms | list comprehensions over complex numbers |
| the same for the prime length 1,009 | 3.61 ms | two transforms of a longer length |
| real transform of 1,024 numbers and its inverse | 1.30 ms | the same, with half the length |
| sparse matrix and its transpose times a vector, 3,600 unknowns | 3.28 ms | one index and one product at a time |
| sparse Cholesky factor and solution, 1,600 unknowns | 73.5 ms | numeric part, then the pattern |
| sparse `L D L'` factor and solution, 300 unknowns | 9.97 ms | the same, and two factors of the blocks |
| exact mean and variance of 10,000 numbers | 2.63 ms | fractions and long integers |

| Case of `benchmarks/computing_core.py` | At least, against Python |
|---|---:|
| `transforms/fft_1000`, `transforms/fft_prime_1009`, `transforms/rfft_1024` | 15 times faster |
| `sparse/matvec_3600` | 6 |
| `sparse/cholesky_1600` | 10 |
| `sparse/ldl_300` | 6 |
| `stats/exact_moments_10000` | 8 |

The rules of section 2 and the limits for every change in section 4 hold here as well: the same
bits, stepping aside, the checked mode, failing memory, the checks of the compilers.

## 7. Third part, written on the same day after the second part and before its own code

A search through the syntax trees of the library finds 100 calls that solve with the same
matrix again and again in a loop, one right-hand side at a time. Every call reads and checks
the matrix again. The 15 calls of `lu_solve` among them also eliminate again, so an inverse of
`n` rows takes in the order of `n^4` operations and not `n^3`. The times are those of the
Python functions before this branch
(`benchmarks/results/computing_core_third_before_py313.json`) and those of the kernels of
part B, one right-hand side after the other.

| Work | Python | kernels |
|---|---:|---:|
| inverse of 30 rows by `lu_solve` | 22.5 ms | 210 µs |
| inverse of 6 rows by `lu_solve` | 160 µs | 3.3 µs |
| triangular system of 4 rows, 500 points | 777 µs | 96 µs |
| Cholesky factor of 30 rows, 30 right-hand sides | 1.95 ms | 107 µs |
| Cholesky factor of 6 rows, 6 right-hand sides | 41 µs | 2.5 µs |

Functions for all right-hand sides at once are to return the bits of the calls one by one.

| Case of `benchmarks/computing_core.py` | Python, at least | kernels, against kernels one by one |
|---|---:|---:|
| `many/inverse_30` | 6 times faster | 3 |
| `many/inverse_6` | 2 | 1.1 |
| `many/points_4_500` | 1.3 | 1.5 |
| `many/positive_30` | 1.2 | 1.5 |
| `many/positive_6` | 1.2 | 1.1 |

The Kalman filter of section 4 misses its target after part A (1.17 instead of 1.4). It solves
with several right-hand sides, forms a product twice for a symmetric covariance, and
factorizes one matrix twice. Its target stays 1.4.

## 8. Fourth part, written on 2026-12-28 after the third part and before its own code

### What was measured

A sampling profile of the 58 examples with the kernels takes 497 s, without the drawing of
figures.

| Where | Time |
|---|---:|
| Loading the modules of the library | 89 s |
| of this, making data classes | 61 s |
| One sum in `bulk_effective_sample_size` | 14 s |
| The written-out loop of the integration up to an event | 14 s |
| Least squares: factorization, norms, substitution | 12 s |
| All else; no function above 1.3 % | 368 s |

Loading is the largest item, and the one that everybody meets first. The library has 1,377
modules and 3,038 data classes. `from uncertis.inverse.filtering import kalman_filter` loads 965
modules, and 21 of them are needed.

The second item is what the kernels do not reach: functions of the user. Right-hand sides,
residuals and log densities are called from Python, and every operation in them makes a new
object. [verification.md](verification.md) lists the cases in which the kernels gain nothing.
Almost all of them have this reason.

The times below are those of the code before this part, on CPython 3.13
(`benchmarks/results/computing_core_fourth_before_py313.json` and
`..._fourth_before_kernels_py313.json`).

### F. Start of a process

A package loads the module of a name when somebody asks for the name. `from package import name`,
`package.name`, `dir`, star imports, type checkers and editors work as before.

| A new process that runs | Now | At most |
|---|---:|---:|
| `from uncertis.numerics.linalg import matmul` | 224 ms | 65 ms |
| `from uncertis.stats.distributions import Normal` | 380 ms | 95 ms |
| `from uncertis.stats.inference import ppl` | 650 ms | 260 ms |
| `from uncertis.uq.modeling import ProbabilisticModel` | 857 ms | 210 ms |
| `from uncertis.inverse.filtering import kalman_filter` | 2,123 ms | 140 ms |

| Target | Limit |
|---|---|
| Loading in all examples together | 25 s instead of 89 s |
| Every public name | the same object as before, by every way to reach it |
| Every module | can be imported first in a new process |

### G. Functions of the user

A function that is written with the operators and with `admath` is run once on numbers that write
down what happens to them. The record is repeated without Python objects. It holds the comparisons
too: if one of them comes out in another way, the record does not hold for that point and the
function itself is called. The result has the bits that the function returns when every operation
is performed on its own; the gradient has the bits of the reverse mode. A record cannot know
whether a function reads the clock, a random number or a variable that changes. So the function is
called again after 1, 2, 4, 8, … uses and has to return the bits of the record.

| Case | Python now | without kernels, at least | with kernels, at least |
|---|---:|---:|---:|
| `recorded/regression_gradient` | 75.6 ms | 4 times faster | 40 |
| `recorded/schools_gradient` | 5.7 ms | 4 | 30 |
| `recorded/schools_sampling` | 709 ms | 1.5 | 4 |
| `recorded/orbit_fixed_steps` | 2.8 ms | 1 | 8 |
| `recorded/fall` | 4.0 ms | 1 | 8 |
| `recorded/many_orbits` | 27 ms with kernels | | 4 |

### H. Loops that were left

Same bits, against the code before this part with the kernels.

| Case | Now | With kernels, at least |
|---|---:|---:|
| `loops/effective_sample_size` | 7.4 ms | 10 times faster |
| `loops/bandwidth` | 84 ms | 8 |
| `loops/dependence` | 3.1 ms | 4 |
| `loops/chaos_predict` | 2.2 ms | 4 |
| `loops/optimal_particles` | 5.1 ms | 2 |
| `loops/curve_fit` | 2.3 ms | 1.5 |
| `ode/stiff` | 22 ms | 2 |

### I. Other systems

| Target | Limit |
|---|---|
| Installation with kernels and without a compiler | wheels for Linux on x86-64 and ARM, macOS and Windows, built and tested by the continuous integration |
| Windows, here in Wine | the tests of the kernels and of the core pass, with and without kernels |
| Python 3.14 | supported: whole suite, continuous integration, package data |
| Python 3.14 without the global lock | the module does not switch the lock on; four threads that use all kernels get the bits of one; no data race is found |

### All examples

Unchanged, with the kernels, under the same profiler: at most 380 s instead of 497 s.

The rules of section 2 and the limits for every change in section 4 hold here as well. Cases
that this part does not improve may become 5 % slower at most.

## 9. Fifth part, written on 2026-12-29 after the fourth part and before its own code

### What was measured

The library exists to run a model many times. So this part starts with that: a model with six
inputs and three results, a beam under load, run at a million random points by `propagate`. That
takes 12.4 s and 1,452 MB. One point costs 11 microseconds:

| Step | Time for one point |
|---|---:|
| Six random numbers | 0.9 µs |
| Six quantiles, from random numbers to inputs | 4.2 µs |
| Dictionaries, checks and counters around the model | 3.3 µs |
| The model itself, in Python | 0.3 µs |
| Means and intervals of three results | 2.4 µs |

A second table asks what happens if a law has no closed quantile.

| Quantile of | Time for one |
|---|---:|
| A normal, uniform, Weibull or Gumbel law | 0.1 to 0.4 µs |
| A gamma or chi-square law | 90 to 150 µs |
| A beta, PERT, Student or Fisher law | 150 to 190 µs |

One gamma input makes the study of a million points 90 seconds longer. The same functions are behind
most intervals and tests.

Resampling is the third item. A bootstrap interval for the variance of 20,000 results takes 24
seconds.

Reading the code showed a gap that is not about speed. `evaluation_context(executor=...)` lets a model
run on several processes. Only `evaluate_many` looks at it, and no sensitivity method and no
reliability method uses `evaluate_many`. So a Sobol' analysis of an expensive simulator runs one point
after the other, also if there are 32 processors.

The times below are those of the code before this part on CPython 3.13, with the kernels
(`benchmarks/results/computing_core_fifth_before_kernels_py313.json`; without them
`computing_core_fifth_before_py313.json`).

### J. Laws in compiled code

Both tails, quantiles and draws of the laws keep their bits.

| Case | Now | With kernels, at least |
|---|---:|---:|
| `laws/gamma_quantiles`, 50 quantiles | 4.5 ms | 30 times faster |
| `laws/large_gamma_quantiles` | 7.6 ms | 30 |
| `laws/beta_quantiles` | 7.9 ms | 20 |
| `laws/student_quantiles` | 7.4 ms | 20 |
| `laws/fisher_quantiles` | 8.8 ms | 20 |
| `laws/truncated_quantiles` | 0.98 ms | 5 |
| `laws/poisson_quantiles` | 1.5 ms | 5 |
| `laws/probabilities` | 18.1 ms | 10 |
| `laws/normal_draws`, 10,000 draws | 4.3 ms | 5 |

### K. Many points at once

Random numbers, designs, inputs, the model and the summaries are handled for all points together. A
model that is written with the operators and with `admath` can be recorded
([ADR-0715](../../adr/ADR-0715-recorded-functions.md)); then no Python runs between the points.

| Case | Now | With kernels, at least |
|---|---:|---:|
| `studies/propagate`, 4,000 points | 39 ms | 6 times faster |
| `studies/propagate_recorded`, the same with a record | 40 ms | 15 |
| `studies/propagate_correlated` | 54 ms | 6 |
| `studies/propagate_iterative_laws`, 100 points | 55 ms | 20 |
| `studies/propagate_latin` | 45 ms | 6 |
| `studies/propagate_sobol` | 46 ms | 6 |
| `studies/sobol_indices`, 4,096 runs with a record | 36 ms | 10 |
| `studies/importance_sampling`, 2,000 runs with a record | 24 ms | 8 |
| `studies/subset_simulation` with a record | 10.4 ms | 6 |
| `studies/design_point` with a record | 1.3 ms | 3 |
| `studies/designs` | 8.2 ms | 4 |
| A million points of the beam with a record, all of them kept | 12.4 s, 1,452 MB | 1.2 s, 800 MB |

Every method that knows several points in advance hands them over together. Then an executor, a model
for whole batches and a cache work in all of them.

| Target | Limit |
|---|---|
| Results, counts and errors of every method | the same as one point after the other |
| Sobol' indices of a model that waits 5 ms, with eight threads | at least 6 times faster |

### L. Studies that do not fit into memory

| Target | Limit |
|---|---|
| Mean, variance, probabilities and quantile bounds from 100 million points | at most 60 s on one thread, at most 100 MB |
| Any division of the work into threads and processes, any order | the same bits |
| Two threads on two cores | at least 1.7 times faster |

### M. Resampling

| Case | Now | With kernels, at least |
|---|---:|---:|
| `studies/bootstrap_variance` | 74 ms | 20 times faster |
| `studies/bootstrap_mean` | 7.4 ms | 2.5 |
| `studies/permutations` | 15.7 ms | 6 |

These three were met. Then two more cases were added, before there was code for them. In them the
numbers are drawn quickly now, and the statistics of the permuted samples take the time.

| Case | Before this part | With kernels, at least |
|---|---:|---:|
| `studies/permuted_dependence`, two tests of independence with 199 permutations | 161 ms | 10 times faster |
| `studies/two_samples`, two tests for equal laws with 499 permutations | 42 ms | 8 |

### N. Loops around functions that are not recorded

| Case | Now | With kernels, at least |
|---|---:|---:|
| `loops/plain_fall`, steps up to an event | 1.64 ms | 1.8 times faster |
| `loops/recorded_fit`, least squares with a record | 0.87 ms | 3 |

### O. Are the laws right?

Until now the special functions were compared with references of 50 to 80 digits at some thousand
points. Compiled functions allow millions. The reference is ball arithmetic: every value comes with a
bound that is proved to hold the exact one.

| Target | Limit |
|---|---|
| Points for each function, over the whole range of its arguments | at least 100,000 |
| The largest error | written down for every function and region, and why it is there |
| Errors above what the documentation of a function promises | corrected, or the promise is |

*Added while the work went on:* the first comparisons showed that moments and entropies needed the same
look ([ADR-0725](../../adr/ADR-0725-moments-and-entropies-in-closed-form.md)), and then the noncentral laws
and the distances between laws ([ADR-0726](../../adr/ADR-0726-quadratic-forms-from-one-integral.md)). They
were not in this list.

### P. Covariances of other models

This part was added on 2026-12-30, when the others were done and before there was code for it. A new profile of the
examples showed 6 million covariances of two points that were formed one after the other in Python. The Gaussian process
itself has had a kernel for all covariances of a point since the first part. The other models that rest on it did not use it: the
calibration with an emulator, stochastic kriging, processes with sampled parameters, the emulators of whole fields and Bayesian
quadrature. The discrepancy of a model in the package `inverse` has covariances of its own. That package lies below the one with
the kernel, so they stay as they are.

| Case | Now | With kernels, at least |
|---|---:|---:|
| `models/calibration`, a posterior density at four parameter vectors, 40 runs and 15 measurements | 3.5 ms | 4 times faster |
| `models/stochastic_kriging`, 30 points and 40 predictions | 2.0 ms | 4 |
| `models/sampled_process`, eight steps of a sampler for a process on 20 points | 84 ms | 8 |

### All examples

Unchanged, with the kernels, under the same profiler: at most 285 s instead of 325 s.

The rules of section 2 and the limits for every change in section 4 hold here as well. Cases
that this part does not improve may become 5 % slower at most, also without kernels.

## 10. Sixth part, written on 2026-12-30 after the fifth part and before its own code

### What was measured

The benchmark has 157 cases, and all of them hand over tuples and lists of floats that the benchmark made itself. Three
questions were left out: what happens with the numbers that users really have, which methods have no kernel at all, and
which kernels are passed over in ordinary work.

**Numbers in arrays.** Most measurements live in arrays of NumPy. A kernel accepts only the floats of Python, so it steps
aside, and the function runs in Python:

| Work | From tuples | From an array of NumPy |
|---|---:|---:|
| Product of two matrices of 20 rows | 8.6 µs | 827 µs |
| Linear system with 20 unknowns | 2.5 µs | 419 µs |
| Eigenvalues of a symmetric matrix of 20 rows | 91 µs | 5,796 µs |
| Fourier transform of 4,096 numbers | 78 µs | 2,430 µs |
| Mean of 5,000 numbers | 24 µs | 2,168 µs |

Lists of numbers of NumPy and matrices of whole numbers have the same fate.

**Matrices without a factor.** While a Gaussian process is fitted, some trial parameters give a covariance that has no
factor of Cholesky. The kernel finds this out and steps aside, and the Python function forms the whole matrix again, only to
find out the same. For 60 points of a smooth surface this happens at 346 of 454 evaluations, and the fit takes 0.3 s
instead of about 0.02.

**Probabilistic programs.** They take most of the time of the examples now. A program with a regression on 60 measurements
takes 1.5 s for 400 draws. The gradient can be recorded since the fourth part, but only if it is asked for by name.

**General matrices.** Symmetric matrices have had kernels since the first part, matrices without symmetry have none. The
table compares with SciPy 1.18, only to show the size of the gap:

| Matrix with 100 rows | Library | SciPy |
|---|---:|---:|
| Eigenvalues and vectors | 7,211 ms | 4.8 ms |
| Triangular form of Schur | 871 ms | 4.1 ms |
| Exponential | 1,049 ms | 0.5 ms |

The equation of Lyapunov is solved as one linear system for all entries, so its cost grows with the sixth power of the
size: 2.6 ms for ten states, 122 ms for twenty, and minutes for fifty.

**Sparse systems.** The product of a sparse matrix and a vector has a kernel, but the methods around it do not. For 3,600
unknowns the method of conjugate gradients takes 293 ms (SciPy: 7 ms) and a factor without symmetry 1,025 ms (6 ms).

The times below are those of the code before this part on CPython 3.13, with the kernels
(`benchmarks/results/computing_core_sixth_before_kernels_py313.json`; without them
`computing_core_sixth_before_py313.json`).

### Q. Numbers as users have them

Arrays of floats or whole numbers, lists of numbers of NumPy and whole numbers in lists reach the kernels. The results are
those of the same numbers as floats of Python, and they are floats of Python. An array with missing or infinite numbers
raises the same error as before.

| Case | Now | With kernels, at least |
|---|---:|---:|
| `input/array_solve_30`, product, factor and solution | 4.3 ms | 40 times faster |
| `input/array_eigen_20`, symmetric eigenvalues and vectors | 5.9 ms | 30 |
| `input/array_sample_5000`, mean, standard deviation and quantiles | 5.4 ms | 10 |
| `input/array_transform_4096`, a Fourier transform | 1.4 ms | 10 |
| `input/whole_numbers`, probabilities and a matrix product | 1.6 ms | 8 |
| `input/smooth_process_fit`, a Gaussian process for a smooth surface | 286 ms | 8 |

### R. Samplers

A probabilistic program records its gradient without being asked. The transitions of the samplers run in compiled code if
the density has a record. The draws keep their bits.

| Case | Now | With kernels, at least |
|---|---:|---:|
| `inference/program`, a regression with 60 measurements | 1,495 ms | 25 times faster |
| `inference/no_u_turn`, a recorded density with four parameters | 66.5 ms | 6 |
| `inference/langevin` | 9.1 ms | 4 |
| `inference/metropolis` | 15.0 ms | 4 |
| `inference/slices` | 4.8 ms | 3 |
| `inference/walkers` | 3.6 ms | 3 |

### S. General matrices

One triangular form for real matrices, in real arithmetic, takes the place of three reductions that the library has now.
Eigenvectors come from it and not from one linear system each. The equation of Lyapunov is solved with it. The last digits
of these results change; part W says by how much they may.

| Case | Now | Without kernels, at least | With kernels, at least |
|---|---:|---:|---:|
| `matrices/eigen_24` | 38.5 ms | 3 times faster | 60 times faster |
| `matrices/schur_24` | 9.8 ms | 1 | 30 |
| `matrices/exponential_24`, the same bits | 18.2 ms | 1 | 50 |
| `matrices/roots_and_logarithms_16` | 10.7 ms | 1 | 10 |
| `matrices/lyapunov_16` | 27.5 ms | 5 | 40 |
| `matrices/riccati_6` | 4.4 ms | 1 | 5 |

### T. Large sparse systems

| Case | Now | With kernels, at least |
|---|---:|---:|
| `sparse/conjugate_gradient_1600` | 36.5 ms | 20 times faster |
| `sparse/minimal_residual_900`, GMRES | 146 ms | 20 |
| `sparse/lu_900`, factors without symmetry | 97.9 ms | 20 |

### U. Stiff equations with a record

| Case | Now | With kernels, at least |
|---|---:|---:|
| `ode/stiff_recorded`, the reaction of Robertson | 7.5 ms | 4 times faster |
| `ode/stiff_reactions`, two substances on a line, 20 states | 11.6 ms | 4 |

### V. Taylor models

| Case | Now | With kernels, at least |
|---|---:|---:|
| `verified/taylor_products` | 0.39 ms | 4 times faster |

### W. Are the answers right?

| Target | Limit |
|---|---|
| Eigenvalues, exponentials, roots and logarithms of random matrices of several kinds, compared with ball arithmetic | at least 10,000 matrices of each kind; the largest error is written down |
| Errors of the new triangular form | on every one of these matrices at most as large as a change of the matrix by 100 rounding errors for each row |
| Draws of every sampler for laws that are known exactly | at least 10 million for each sampler and law; means, spreads and quantiles within the limits of chance |
| The same check with an error planted into a sampler | finds it |

### All examples

Unchanged, with the kernels: at most 70 % of the processor time that they take now, 366 s.

The rules of section 2 and the limits for every change in section 4 hold here as well. Cases that this part does not
improve may become 5 % slower at most, also without kernels. The order of work is that of the letters.
