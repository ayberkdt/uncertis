# Computing core: verification

What was measured, against the targets of sections 4 and 6 to 10 of the [measurements](README.md). The targets were fixed before the code
and have not been changed. The sections up to the third part have the state after that part. In them times are the smallest of 45 rounds
on one machine with two cores (Xeon, 2.8 GHz, AVX2), CPython 3.13 and GCC 13.3, and "before" is the library at `40f68f91`. The files
`computing_core_*.json` in `benchmarks/results/` have the times and digests for Python 3.11, 3.12 and 3.13.

Run it again:

```bash
python benchmarks/computing_core.py --against benchmarks/results/computing_core_before_py313.json
python tools/same_results.py --old <folder src of an older checkout> --calls 20000
python tools/kernel_checks.py sums --millions 100 --digits 6
python tools/kernel_checks.py memory
python tools/kernel_checks.py unwritten
python tools/kernel_checks.py compilers
python tools/kernel_checks.py functions
python tools/kernel_checks.py planted
python tools/kernel_checks.py powers --millions 300
python tools/kernel_checks.py races   # with a Python built for it, see native/README.md
python tools/special_function_errors.py --points 100000   # needs python-flint
python tools/matrix_errors.py --matrices 10000 --out errors.json   # needs python-flint, NumPy and SciPy
python tools/sampler_laws.py --draws 10000000 --out laws.json   # needs NumPy
UNCERTIS_KERNELS=check python -m unittest discover -s tests
```

## Every change

| Target | Measured | |
|---|---|---|
| The same digest for every benchmark case | 106 cases on three versions of Python, without kernels, with kernels and in the checked mode: the same | met |
| No other case more than 5 % slower | none; the largest ratio of times is 1.016, for an inner product of 60 numbers on Python 3.11, whose code did not change | met |
| Random input, old code against new code | 1,534,800 calls with and without kernels, on Python 3.11 and 3.13; no result differs | met |
| The callers of section 7: every result of every changed function while the tests ran | 95 functions in 145 test files with kernels (609,485 results) and in 18 files without (31,804) | met |

Every seventh of the random calls ends with an error, because a part of the arguments is spoiled. 539 errors have another text or another
type than before. Most of them say now which row of a triangular matrix is too short instead of `tuple index out of range`. In the others
two things are wrong, and another check speaks first. One ensemble update at the end of the range of floats failed before because a sum
in between was too large, and returns its result now.

The comparisons with the older code were made before [ADR-0711](../../adr/ADR-0711-both-tails-of-the-normal-law.md), which changes results in
the tails of the normal law on purpose. No digest of the benchmark changed with it.

## Without compiled code

| Case | Target | Before | After | Gain | |
|---|---:|---:|---:|---:|---|
| Matrix product, n = 3 / 6 / 12 | 1.4 | 5.08 / 19.1 / 102 | 3.67 / 14.2 / 85.7 | 1.38 / 1.35 / 1.20 | **missed** |
| Recorded value | 4 | 679 | 48.1 | 14.1 | met |
| Recorded Hessian | 4 | 920 | 145 | 6.4 | met |
| Event integration | 2 | 6,345 | 1,964 | 3.2 | met |
| Taylor method | 1.3 | 7,993 | 7,934 | 1.01 | **missed** |
| Gaussian process, fit | 1.3 | 125,659 | 120,521 | 1.04 | **missed** |
| Gaussian process, prediction | 1.3 | 3,384 | 3,129 | 1.08 | **missed** |
| Kalman filter | 1.4 | 28,390 | 19,332 | 1.47 | met |
| Incomplete data | 1.3 | 80,412 | 57,680 | 1.39 | met |
| Extreme-value law | 1.3 | 314 / 31,032 | 209 / 21,493 | 1.50 / 1.44 | met |
| Eigenvalues, n = 30 | 1.5 | 28,051 | 24,094 | 1.16 | **missed** |
| All examples, seconds without drawing | 10 % less | 733 | 642 | 1.14 (12 % less) | met |

Times in microseconds.

Four of the ten targets of this part are missed. In all four cases the arithmetic itself is the limit, because Python makes a new object
for every product and every sum:

- **Matrix product.** In a product of two 6 by 6 matrices the 36 calls of `math.fsum` take 10.8 of 14 microseconds. Python has no faster
  way to the same digits.
- **Taylor method.** Two thirds of the time are sums of products of short lists. One written-out function for all recurrences, which makes
  recorded programs many times as fast, was tried and gave 1.24. That does not justify another text of the same rules.
- **Gaussian process.** Its code formed whole rows at once already.
- **Eigenvalues.** One rotation of a 30 by 30 matrix changes 180 numbers. Nine ways to write that were timed. A plain loop over the two
  rows is the fastest one; list comprehensions and `map` are slower.

The compiled kernels are the answer there. Three other cases missed their targets at first. The integration up to an event reached 1.9
with [ADR-0699](../../adr/ADR-0699-the-same-bits-in-less-python.md) and its target with
[ADR-0708](../../adr/ADR-0708-loops-of-integrators-written-out.md); the Kalman filter and the incomplete data reached theirs with
[ADR-0710](../../adr/ADR-0710-one-matrix-and-many-right-hand-sides.md).

## With compiled kernels

| Case | Target | Before | After | Gain | |
|---|---:|---:|---:|---:|---|
| Inner product, n = 3 | 2.5 | 0.37 | 0.09 | 4.2 | met |
| Inner product, n = 60 | 5 | 1.96 | 0.26 | 7.5 | met |
| Matrix product, n = 6 | 10 | 19.1 | 0.83 | 23.1 | met |
| Matrix product, n = 30 | 25 | 1,329 | 27.1 | 49 | met |
| Matrix product, n = 60 | 30 | 9,678 | 142 | 68 | met |
| Cholesky factor, n = 6 | 8 | 7.68 | 0.54 | 14.3 | met |
| Cholesky factor, n = 30 | 12 | 272 | 17.7 | 15.4 | met |
| Linear system, n = 30 | 15 | 754 | 6.93 | 109 | met |
| Eigenvalues, n = 30 | 25 | 28,051 | 400 | 70 | met |
| Singular values, n = 30 | 25 | 35,661 | 1,045 | 34 | met |
| Recorded value | 15 | 679 | 18.4 | 37 | met |
| Taylor method | 8 | 7,993 | 729 | 11.0 | met |
| Kalman filter | 4 | 28,390 | 4,394 | 6.5 | met |
| Enclosure of a linear system | 5 | 3,886 | 538 | 7.2 | met |

All targets are met. The singular values had reached 22 at first. More than a third of their time went into the last digits of inner
products that are only compared with a limit. These digits are not formed any more
([ADR-0701](../../adr/ADR-0701-compiled-kernels-with-the-same-bits.md)).

## Second part: transforms, sparse matrices, exact sums

"Before" is the Python function after the first part.

| Case | Target | Before | After | Gain | |
|---|---:|---:|---:|---:|---|
| `transforms/fft_1000` | 15 | 1,675 | 45.0 | 37 | met |
| `transforms/fft_prime_1009` | 15 | 3,608 | 50.2 | 72 | met |
| `transforms/rfft_1024` | 15 | 1,295 | 34.5 | 38 | met |
| `sparse/matvec_3600` | 6 | 3,282 | 432 | 7.6 | met |
| `sparse/cholesky_1600` | 10 | 73,496 | 4,790 | 15.3 | met |
| `sparse/ldl_300` | 6 | 9,973 | 1,122 | 8.9 | met |
| `stats/exact_moments_10000` | 8 | 2,632 | 232 | 11.3 | met |

## Third part: one matrix, many right-hand sides

The functions of [ADR-0710](../../adr/ADR-0710-one-matrix-and-many-right-hand-sides.md) against one call after the other: in Python before
this branch, and with the kernels of the first part.

| Case | Target | Python before | After | Gain | | Target | Kernels before | After | Gain | |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `many/inverse_30` | 6 | 22,539 | 2,087 | 10.8 | met | 3 | 210 | 32.8 | 6.4 | met |
| `many/inverse_6` | 2 | 160 | 42.7 | 3.8 | met | 1.1 | 3.26 | 1.26 | 2.6 | met |
| `many/points_4_500` | 1.3 | 777 | 463 | 1.7 | met | 1.5 | 95.1 | 43.8 | 2.2 | met |
| `many/positive_30` | 1.2 | 1,949 | 1,569 | 1.2 | met | 1.5 | 105 | 36.6 | 2.9 | met |
| `many/positive_6` | 1.2 | 40.7 | 26.5 | 1.5 | met | 1.1 | 2.51 | 1.26 | 2.0 | met |

## Fourth part: starts, functions of the user, remaining loops, other systems

"Before" is the library after the third part (`52bc5097`). It was measured again on the same evening as the present one, in turns with it.
Times are the smallest of 35 rounds in five processes. They are in `computing_core_fourth_before_again_*.json`,
`computing_core_fourth_after_*.json` and `computing_core_fourth_after_kernels_*.json` in `benchmarks/results/`. A few functions of the C files were
corrected after that. The 14 cases that use them were measured again in turns, and none is slower by more than 3 %.

| Target for every change | Measured | |
|---|---|---|
| The same digest for every benchmark case | 125 cases on Python 3.11, 3.12 and 3.13, without and with kernels: the same as before all four parts | met |
| No other case more than 5 % slower | the largest ratio of times is 1.036, for a fit of a law of extreme values without kernels on Python 3.11. Every case that looked slower by more than 5 % was measured again in turns | met |
| Random input, old code against new code | 511,600 calls without kernels and as many with them on Python 3.13, 204,640 on Python 3.11; every seventh ends with an error, and its text is the same too: no difference | met |

### Start of a process

The start of Python itself, 12 ms, is part of all numbers.

| A new process that runs | Before | At most | Now | |
|---|---:|---:|---:|---|
| `from uncertis.numerics.linalg import matmul` | 223 ms | 65 ms | 45 ms | met |
| `from uncertis.stats.distributions import Normal` | 375 ms | 95 ms | 61 ms | met |
| `from uncertis.stats.inference import ppl` | 650 ms | 260 ms | 21 ms | met |
| `from uncertis.uq.modeling import ProbabilisticModel` | 846 ms | 210 ms | 93 ms | met |
| `from uncertis.inverse.filtering import kalman_filter` | 2,097 ms | 140 ms | 59 ms | met |
| the same, up to a name of `ppl`: `from uncertis.stats.inference.ppl import sample` | 650 ms | – | 124 ms | |
| Loading the modules of the library in all 58 examples together | 90.5 s | 25 s | 8.5 s | met |

The third line loads only the package, so its number says little; the line for `sample` was added later and had no target.
Every public name is the same object by every way to reach it. Each of the 1,383 modules was the first one of a process on Python 3.11, 3.13 and 3.14.

### Functions of the user

In milliseconds.

| Case | Without kernels, at least | Before | Now | Gain | | With kernels, at least | Before | Now | Gain | |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 40 gradients of a regression with 200 data | 4 | 76.6 | 10.6 | 7.2 | met | 40 | 76.5 | 0.86 | 89 | met |
| 40 gradients of the density of eight schools | 4 | 5.49 | 0.27 | 20.2 | met | 30 | 5.52 | 0.090 | 61 | met |
| Two chains from it with 100 + 100 transitions | 1.5 | 708 | 128 | 5.5 | met | 4 | 691 | 101 | 6.9 | met |
| 500 steps of a method of the order four, four states | 1 | 2.78 | 2.87 | 0.97 | met | 8 | 2.91 | 0.27 | 10.7 | met |
| A fall with drag until the ground | 1 | 3.95 | 3.79 | 1.04 | met | 8 | 3.96 | 0.31 | 12.9 | met |
| 50 neighbouring orbits by the Taylor method | – | 297 | 313 | 0.95 |  | 4 | 27.3 | 2.87 | 9.5 | met |

Where the target is 1, nothing was to become slower by more than 5 %.

### Loops that were left

In milliseconds, with kernels.

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| Effective size of 4 chains with 500 draws | 10 | 7.20 | 0.67 | 10.8 | met | 1.04 |
| Bandwidth for 100 values | 8 | 79.1 | 6.14 | 12.9 | met | 1.08 |
| Dependence index, 80 runs | 4 | 3.09 | 0.71 | 4.3 | met | 0.96 |
| 100 predictions of a polynomial chaos | 4 | 2.03 | 0.40 | 5.0 | met | 1.21 |
| Particle filter with 100 particles, 10 steps | 2 | 4.81 | 1.97 | 2.4 | met | 1.20 |
| Fit of a curve with 4 parameters | 1.5 | 2.14 | 1.27 | 1.7 | met | 1.14 |
| Stiff reaction, 194 steps | 2 | 18.9 | 8.72 | 2.2 | met | 0.98 |

The stiff reaction had missed its target in the first measurement of this evening, with 1.8. Two more kernels brought it to 2.2
([ADR-0716](../../adr/ADR-0716-loops-over-samples-particles-and-implicit-steps.md)).

### Other systems

| Target | Measured | |
|---|---|---|
| Wheels for Linux on x86-64 and ARM, macOS and Windows, built and tested by the continuous integration | the workflow is written, and `actionlint` and `cibuildwheel` accept it. A wheel for Linux was built and tested here in the same way. **The workflow has not run yet** | **open** |
| Windows, here in Wine: the tests of the kernels and of the core pass, with and without kernels | they pass. With kernels every result was compared, also in 26 test files of the callers; the module came from MinGW. The whole suite passes without the module, and the 92 files that use NumPy or Matplotlib and all guides pass with these packages, except for ten of 1,037 files whose failures do not belong to the library: six compare digests that were recorded with the C library of Microsoft, one needs links that Wine does not have, and three need complex functions that its C library does not have. SciPy could not be loaded there | met |
| Python 3.14: whole suite, continuous integration, package data | the whole suite passes without the module, and the tests of the kernels with it. The version is in the package data and in the workflow | met |
| Python 3.14 without the global lock: the lock stays off, four threads that use all kernels get the bits of one, no data race | the lock stays off; four threads, each in an order of its own, get the bits of one thread from every kernel; the race detector of GCC has no report about the module | met |

### All examples

| | Before | At most | Now | |
|---|---:|---:|---:|---|
| Under the profiler, without drawing | 453 s | 380 s | 325 s | met |
| Processor time without the profiler and without drawing | 530 s | – | 367 s | |

The limit was set when the profile of the code before took 497 s; in proportion to the 453 s of this evening it would be 347 s.
42 of the 58 examples take less than 80 % of their time before. Three seemed to take longer, by 7 to 28 %; two of them were run three more
times in turns with the code before and are not slower.

### Checks of this part

| Check | Extent | Result |
|---|---|---|
| Random and spoiled arguments for every kernel | 2,500 seeds for each of 75 functions on Python 3.13, 1,000 on 3.11 and 500 on 3.14 without the lock, ordinary and spoiled (600,000 calls) | no difference |
| Every sum of three numbers with 5 digits, and random sums | 43,243,551 and 30 million | no accepted result is wrong |
| Squares and cubes without `pow` | 300 million of each | none wrong; 9.0 % and 9.1 % of them need `pow` |
| GCC 13.3 and Clang 18.1, `-O0` to `-O3`, for any x86-64 processor, for this one, and with one version of every loop | 24 modules | the same digests; `-ffast-math` is refused |
| Addresses and undefined behaviour (GCC) | the tests of the kernels, with one version of every loop and for this processor | no report, after a correction |
| Memory that is read before it is written (Valgrind) | 3,750 ordinary and spoiled calls | no report; a planted error is reported |
| Every benchmark case in four threads at once | Python 3.13 without and with kernels, 3.14 without the lock | the results of one thread |
| Races (GCC, with a Python 3.14.6 that was built for it) | the tests with several threads | no report about the module; a planted race is reported |
| Other processors, in an emulator (QEMU 8.2) with Python 3.13 | the tests of the kernels on ARM and on s390x | no difference; one test starts a second Python, which the emulation cannot |
| Whole test suite, every result of a kernel compared with its function | 1,037 test files on Python 3.13, twice; the second time with the last C files | no difference |
| Whole test suite without the module | 1,037 test files on Python 3.11 and 3.14 | passed, after the correction of one test |
| Errors planted into the C files | 74, and six that only show without the lock | all found |
| Errors planted into the 54 Python files that this part changed | 148 | all found, four of them only with the module |

After the last change of a C file the random calls (600 new seeds), the compilers, the checks of memory, the races, the planted errors
and the tests on ARM and Windows were repeated. What the checks of this part found is corrected:

- **Two threads without the global lock.** One could change a list that a kernel was reading, or move a record while the other one
  searched. In the checked mode a list could change between a kernel and its function
  ([ADR-0717](../../adr/ADR-0717-other-systems-and-no-global-lock.md)).
- **Other processors.** `-march=native` ended with an error on a processor that calculates with half precision. A loop without
  rows moved a null pointer, which is undefined, and changed no result.
- **Other libraries and compilers.** With functions of its own, a module that MinGW built gave some integrations another last digit.
  The compiler of Microsoft may replace `exp` in a loop, and older libraries of Windows cut off numbers below the normal range. These two were
  found by reading and not by a test.
- **Other file systems.** Windows and macOS do not tell a file `stability.py` from `Stability.py`. The tool that writes the table of names
  ([ADR-0712](../../adr/ADR-0712-names-that-are-loaded-when-they-are-asked-for.md)) relied on that, so its check failed there.
- **Older errors of the library** that Python for Windows showed, because the C library of Wine gives other last digits. BFGS without a
  gradient and the projected method had called wrong places converged, 105 times in 40,000 random problems on Linux
  ([ADR-0696](../../adr/ADR-0696-units-of-the-unknowns-of-an-optimizer.md)). The estimate of a delay reported little noise as zero or as `2e-8` of
  the signal ([ADR-0275](../../adr/ADR-0275-timing-effect-on-fitted-transients-and-estimated-delay-between-records.md)). The triangles of a pipe depended on the last
  digits of its points ([ADR-0684](../../adr/ADR-0684-surfaces-made-of-triangles.md)).
- **Tests.** Five knew the last digits of one library only. Three needed NumPy and one the compiled module without saying so, and one relied
  on older files in `__pycache__`. A guide printed an error that rounding changes by half.

## Fifth part: studies, laws, resampling, fits, and whether the laws are right

"Before" is the library after the fourth part (`df1109ec`). It was measured again on the same evening as the present one, in turns with it.
Times are the smallest of 63 rounds in nine processes, or of 28 rounds in four on Python 3.11 and 3.12. They are in
`computing_core_fifth_before_again_*.json`, `computing_core_fifth_after_*.json` and `computing_core_fifth_after_kernels_*.json` in
`benchmarks/results/`.

| Target for every change | Measured | |
|---|---|---|
| The same digest for every benchmark case | 156 cases on Python 3.11, 3.12 and 3.13, without and with kernels. 151 are the same as before. The other 5 contain quantiles and probabilities of beta, Student, Fisher and binomial laws, whose errors were corrected ([ADR-0724](../../adr/ADR-0724-errors-of-the-special-functions.md)); they change by at most `4e-15` of their value | met |
| No other case more than 5 % slower | With kernels the largest ratio of times is 1.044. Without them ten cases look 5 to 7 % slower; measured again in turns none is slower by more than 4.1 % | met |
| Random input, old code against new code | 1.26 million calls of 42 kinds, on Python 3.13 without and with kernels and on 3.11 with them. The results and errors are the same, except for 13 fits whose residuals are near `1e307`: they end with `converged=False` now, and one of them was reported as converged before | met |

One solve with a triangle of 30 rows had become 12 % slower although its code was the same: the loop had moved in the memory. The build
now gives functions and loops fixed places.

### J. Laws in compiled code

In milliseconds, with kernels.

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| 50 quantiles of a gamma law | 30 | 4.48 | 0.14 | 33 | met | 1.04 |
| the same with the shape 64 | 30 | 7.60 | 0.14 | 55 | met | 0.98 |
| 50 quantiles of a beta law | 20 | 7.91 | 0.20 | 39 | met | 0.97 |
| of a Student law | 20 | 7.40 | 0.18 | 40 | met | 1.6 |
| of a Fisher law | 20 | 8.88 | 0.22 | 41 | met | 1.01 |
| of a normal law with one end | 5 | 0.99 | 0.057 | 17.3 | met | 0.96 |
| of a Poisson law | 5 | 1.53 | 0.19 | 8.0 | met | 1.08 |
| Both tails of four laws at 80 points, 40 binomial tails | 10 | 18.1 | 0.46 | 39 | met | 0.99 |
| 5,000 normal and 5,000 gamma draws | 5 | 4.19 | 0.46 | 9.1 | met | 0.98 |

### K. Many points at once

In milliseconds, with kernels.

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| 4,000 points of the beam | 6 | 40.7 | 3.87 | 10.5 | met | 1.5 |
| the same with a record | 15 | 40.6 | 2.48 | 16.3 | met | 1.5 |
| with correlated inputs | 6 | 55.2 | 4.86 | 11.3 | met | 1.3 |
| 100 points with laws whose quantiles need an iteration | 20 | 54.2 | 1.05 | 52 | met | 1.2 |
| a Latin hypercube | 6 | 45.3 | 4.05 | 11.2 | met | 1.5 |
| a Sobol sequence | 6 | 46.9 | 3.84 | 12.2 | met | 1.5 |
| Sobol' indices, 4,096 runs with a record | 10 | 36.5 | 2.18 | 16.7 | met | 1.4 |
| Importance sampling, 2,000 runs with a record | 8 | 23.5 | 2.31 | 10.2 | met | 1.4 |
| Subset simulation with a record | 6 | 10.4 | 1.44 | 7.2 | met | 1.2 |
| Search for a design point with a record | 3 | 1.28 | 0.40 | 3.2 | met | 1.06 |
| Four designs with 1,024 points in six dimensions | 4 | 8.13 | 0.82 | 9.9 | met | 1.05 |

| | Target | Before | Now | |
|---|---|---:|---:|---|
| A million points of the beam with a record, all of them kept | 1.2 s, 800 MB | 12.4 s, 1,452 MB | 1.0 to 1.2 s, 770 MB | met |
| Sobol' indices of a model that waits 5 ms, eight threads against one | 6 times faster | 1.0 | 7.7 | met |
| Results, counts and errors of every method | those of one point after the other | | 211 pairs of a method and a model, with kernels, without them and compared: the same | met |

### L. Studies that do not fit into memory

| Target | Limit | Measured | |
|---|---|---|---|
| Mean, variance, probabilities and quantile bounds from 100 million points | 60 s on one thread, 100 MB | 23 s, 34 MB | met |
| Two threads on two cores | 1.7 times faster | 13.6 s instead of 23.4: 1.7 times faster. When the code was written, on a quieter machine, 10.3 instead of 20.2 s | met |
| Any division of the work into threads and processes, any order | the same bits | the same bits | met |

### M. Resampling

In milliseconds, with kernels.

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| Interval for a variance, 200 resamples of 500 numbers | 20 | 73.0 | 1.81 | 40 | met | 1.9 |
| Interval for a mean, 500 resamples of 200 numbers | 2.5 | 7.04 | 1.53 | 4.6 | met | 0.97 |
| Comparison of two means, 999 permutations | 6 | 15.5 | 2.14 | 7.2 | met | 0.98 |
| Two tests of independence, 199 permutations of 100 points | 10 | 166 | 10.9 | 15.1 | met | 1.3 |
| Two tests for equal laws, 499 permutations of 80 vectors | 8 | 42.3 | 4.45 | 9.5 | met | 1.2 |

### N. Loops around functions that are not recorded

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| A fall with drag until the ground, functions in Python | 1.8 | 1.70 | 1.71 | 0.99 | **missed** | 1.04 |
| Least squares with recorded residuals, four parameters | 3 | 0.85 | 0.25 | 3.4 | met | 1.03 |

The fall was not made faster. A loop in compiled code that does nothing but make the numbers for its two Python functions and call them takes
half of the time, and it would have to repeat what the integrator does with results that are no lists of floats. With `recorded` the same fall
takes 0.31 ms. [ADR-0727](../../adr/ADR-0727-fits-in-compiled-code.md) gives the numbers.

A look at all earlier measurements showed one kernel that had become slower without being noticed: transforms with odd factors, 109
instead of 45 microseconds for 1,000 numbers, since the loop had been adapted to Python 3.14. They take 24 microseconds now
([ADR-0706](../../adr/ADR-0706-fourier-transforms-in-compiled-code.md)).

### O. Are the laws right?

| Target | Measured | |
|---|---|---|
| At least 100,000 points for each function, over the whole range of its arguments | 54 functions, 100,000 points each, twice with other points: 10.6 million comparisons with a ball that is proved to hold the exact value | met |
| The largest error is written down for every function and region, with its reason | [special-functions.md](special-functions.md), and the points with the largest errors in `benchmarks/results/special_function_errors.json`, which a test evaluates again | met |
| Errors above what the documentation of a function promises are corrected, or the promise is | the list below | met |

What was wrong and is corrected:

- **Incomplete beta and gamma functions** (Student, F, beta, gamma, binomial and Poisson laws): errors of up to 17,000 and 434 units of `2^-53`, now
  67 and 95. A far tail of the first one was `6.8e-181` instead of `3.3e-180`
  ([ADR-0724](../../adr/ADR-0724-errors-of-the-special-functions.md)).
- **Moments and entropies.** Of 1,000 random parameters the standard deviation of a Weibull law was wrong or missing at 235, the entropy of a
  gamma law at 228 and that of a Student law at 136 ([ADR-0725](../../adr/ADR-0725-moments-and-entropies-in-closed-form.md)).
- **Noncentral laws.** Noncentral chi-square probabilities were up to 3.3 % too large for noncentralities above 60, and small tails of
  noncentral F laws were returned as zero ([ADR-0726](../../adr/ADR-0726-quadratic-forms-from-one-integral.md)).
- **Differences of nearly equal numbers** in divergences, distances and corrections for small samples: up to 0.8 % for a Rényi divergence next to
  the order one, and 7.4 instead of 1 for a correction with `1e15` degrees of freedom (ADR-0726).

Four small functions take longer because of that: the Rényi divergence of two normal laws 13 instead of 7 microseconds, an alpha divergence 7
instead of 4, the information of a beta law 7 instead of 3, and the correction of Hedges for many degrees of freedom 1.3 instead of 0.5.

### P. Covariances of other models

In milliseconds, with kernels.

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| Posterior density of a calibration with an emulator, four parameter vectors | 4 | 3.02 | 0.53 | 5.7 | met | 1.1 |
| Stochastic kriging, 30 points and 40 predictions | 4 | 1.87 | 0.38 | 4.9 | met | 1.1 |
| Eight steps of a sampler for a process on 20 points | 8 | 25.1 | 4.72 | 5.3 | **missed** | 1.01 |

These models use the functions that the Gaussian process has ([ADR-0729](../../adr/ADR-0729-covariances-of-a-point-with-all-others.md)).
The target of the last case came from a measurement beside other programs, 84 ms. One density of the sampler takes 25 microseconds
now, and 14 of them are the covariances and the factor of the matrix.

### All examples

| | Before | At most | Now | |
|---|---:|---:|---:|---|
| Under the profiler, without drawing | 317 s | 285 s | 264 s | met |

16 of the 58 examples take less than 80 % of their time before, the largest differences being an analysis of risks (0.42), of the sensitivity of a
flood model (0.43) and of input data (0.53). None is slower: one that seemed to take longer was run three more times in turns with the code
before.

### Checks of this part

| Check | Extent | Result |
|---|---|---|
| Random calls with the library before this part and with the present one (`tools/same_results.py`) | 1.26 million calls of 42 kinds, one in three with a spoiled argument | the same results and errors, except for the 13 fits above |
| Random and spoiled arguments for every kernel | 720,000 calls of 89 functions on Python 3.13, 3.11 and 3.14 without the global lock, and 10,800 with numbers and arrays of NumPy | no difference |
| Every benchmark case in four threads at once | Python 3.13, and 3.14 without the lock | the results of one thread |
| Every sum of three numbers with 5 digits, and random sums; squares and cubes without `pow` | 43,243,551 and 30 million; 300 million of each | no wrong one |
| GCC 13.3 and Clang 18.1, `-O0` to `-O3`, for any x86-64 processor, for this one, and with one version of every loop | 24 modules | the same digests |
| Addresses and undefined behaviour (GCC) | the tests of the kernels, with one version of every loop and for this processor | no report, after a correction |
| Memory that is read before it is written (Valgrind) | 5,400 ordinary and spoiled calls | no report; a planted error is reported |
| Races (GCC, with a Python 3.14.6 that was built for it) | the tests that start threads | no report about the module; a planted race is reported |
| A C library whose functions have other last digits (`tools/kernel_checks.py functions`) | twelve modules in which one function returns the next number, and one in which 19 functions do | no difference, after two corrections |
| Python 3.11, 3.12, 3.14 and 3.15.3, and 3.14 and 3.15.3 without the lock | the tests of the kernels; on 3.11 and 3.12 every request for memory fails once | passed |
| Other processors, in an emulator (QEMU 8.2) with Python 3.13 | the tests of the kernels and the benchmark cases on ARM and on s390x | no difference; the cases that start a second Python cannot run there |
| Windows, Python 3.13 in Wine | the same tests with a module that uses the functions of Python, and with one that has those of MinGW | passed, the second after a correction |
| Whole test suite, every result of a kernel compared with its function | 1,055 test files on Python 3.13 | no difference between the two; one test of a law failed, see below |
| Whole test suite without the module | 1,055 test files on Python 3.11 and on 3.15.3 | passed, after the correction of five tests and of two errors below |
| The last state of this part | the whole test suite, 1,056 test files, on Python 3.13 with kernels; without them, on 3.11 and 3.14, the 277 that use what had changed since the runs above | passed |
| Errors planted into the C files | 151, and six that only show without the lock | all found |
| Errors planted into the Python code | all 1,725 that the repository has | all found, ten of them only with the module; four after their tests had been extended |

What the checks of this part found is corrected:

- **Counts without the global lock.** Threads that ran one model on Python 3.13t or later reported fewer runs than there were, and could pass a
  limit of runs: `count += 1` is three steps there ([ADR-0717](../../adr/ADR-0717-other-systems-and-no-global-lock.md)).
- **Functions of another library.** A module that MinGW builds for Windows has an `exp` of its own, so the kernels that call it are left out.
  Studies in constant memory did not ask for that. The table of the functions that each kernel calls also missed three entries. Both can be
  checked on Linux now (ADR-0717).
- **Moments of whole powers.** `Weibull(1, 2).variance` was `3.9999999999999973` after the change of this part. For whole powers the moments are
  quotients of whole numbers now ([ADR-0725](../../adr/ADR-0725-moments-and-entropies-in-closed-form.md)).
- **Fits beyond the range.** `least_squares` returned its start as converged if the norm of a column of the Jacobian was no finite float
  ([ADR-0727](../../adr/ADR-0727-fits-in-compiled-code.md)).
- **Attributes that are no methods.** A function of the user with an attribute `many` or `outcomes` that cannot be called was asked for many
  points at once ([ADR-0719](../../adr/ADR-0719-runs-at-many-points.md)).
- **Undefined behaviour.** The loops for many points divided by zero at points whose results nobody uses
  ([ADR-0721](../../adr/ADR-0721-recorded-models.md)). No result changed.
- **Speed that was lost without notice.** Fourier transforms with odd factors, as described above. A fit with recorded residuals was 5 to 7 %
  slower without kernels and is 3 % faster now. A dense solve was 12 % slower because its loop had moved in memory.
- **New functions of Python 3.15.** Its module `math` has five functions that recorded and differentiated functions did not know
  ([ADR-0728](../../adr/ADR-0728-python-3-15.md)).
- **Tests and checks.** Five tests of the differences of records needed the module without saying so. Four planted errors were not found any more,
  because other code answers the cases of their tests today: in the integral for the moments of a user's law, in the general formula for those of
  a Weibull law, and in the tail of two correlated normal variables. The program for Valgrind asked for `2**60` random numbers.

## Sixth part: numbers as users have them, samplers, general matrices, sparse systems, and whether the answers are right

"Before" is the library after the fifth part (`326995ad`), measured again in turns with the present one, as for that part. The files are
`computing_core_sixth_before_again_*.json`, `computing_core_sixth_after_*.json` and `computing_core_sixth_after_kernels_*.json` in
`benchmarks/results/`.

| Target for every change | Measured | |
|---|---|---|
| The same digest for every benchmark case, except for those of part S | 181 cases on Python 3.11, 3.12 and 3.13, without and with kernels. All but the six of part S are the same as before | met |
| The same digest for `matrices/exponential_24` | given up: the way of the sums had to change to keep small exponentials right ([ADR-0750](../../adr/ADR-0750-exponentials-that-are-smaller-than-the-way-to-them.md)) | **missed** |
| No other case more than 5 % slower, with kernels | the largest ratio is 1.047, for the fit of an extreme-value law | met |
| The same without kernels | five cases are 6 to 11 % slower: a system with 3 unknowns, scalar products of 3, 6 and 12 numbers, and Langevin steps | **missed** |

Times are the smallest of 54 rounds in six processes for each group of cases, on Python 3.13. A gain is the median of the ratios of all
rounds, because one round of each version ran directly after one of the other. On Python 3.11 and 3.12 there are 27 rounds.

The small cases without kernels became slower because every function takes arrays now
([ADR-0730](../../adr/ADR-0730-numbers-as-users-have-them.md)): the look at the types costs 0.1 µs, and a scalar product of three numbers
takes one. A version without this cost would refuse arrays again.

### Q. Numbers as users have them

In milliseconds, with kernels, as in the tables below.

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| Arrays: product, factor and solution with 30 rows | 40 | 4.35 | 0.081 | 51 | met | 2.0 |
| Arrays: symmetric eigenvalues, 20 rows | 30 | 4.63 | 0.077 | 60 | met | 1.00 |
| Arrays: mean, deviation and quantiles of 5,000 numbers | 10 | 4.34 | 0.25 | 17.0 | met | 2.3 |
| Arrays: a transform of 4,096 numbers | 10 | 1.12 | 0.044 | 28 | met | 1.28 |
| Whole numbers in lists | 8 | 1.67 | 0.088 | 17.2 | met | 1.03 |
| A Gaussian process for a smooth surface | 8 | 261 | 22.1 | 12.2 | met | 1.00 |

A search through all public functions with vectors or matrices showed 236 of 2,567 that refused arrays altogether, and others that refused
models which return arrays. They take them now ([ADR-0759](../../adr/ADR-0759-arrays-at-every-door.md)).

### R. Samplers

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| A probabilistic program with 60 measurements | 25 | 1,399 | 30.1 | 50 | met | 8.3 |
| Hamiltonian paths without U-turns | 6 | 51.1 | 11.9 | 4.3 | **missed** | 0.98 |
| Langevin steps | 4 | 7.25 | 4.85 | 1.58 | **missed** | 0.94 |
| Metropolis steps | 4 | 12.5 | 3.71 | 3.5 | **missed** | 1.02 |
| Slices | 3 | 3.85 | 1.80 | 2.1 | **missed** | 0.97 |
| An ensemble of walkers | 3 | 3.07 | 1.36 | 2.3 | **missed** | 1.00 |

The transitions run in compiled code now, and one target of six is met. In runs as short as these two other things count.

- The gradient has no record at the start of a run. Its first nine evaluations use the reverse mode, 0.29 ms each, and this is more than half
  of the time of the Langevin case. A sampler that keeps the record for the next run would save it.
- One value of the density has 80 exponentials and cosines and takes 1.1 µs with a record, before as now. This is half of the time of the
  Metropolis case, and more for slices and walkers.

With 10,000 steps the Langevin sampler is 2.9 times as fast as before, and with 2,000 draws the sampler without U-turns 6.2 times.

### S. General matrices

| Case | At least | Before | Now | Gain | | At least without kernels | Gain without kernels | |
|---|---:|---:|---:|---:|---|---:|---:|---|
| Eigenvalues and vectors, 24 rows | 60 | 36.8 | 0.16 | 225 | met | 3 | 4.4 | met |
| Triangular form | 30 | 9.42 | 0.24 | 41 | met | 1 | 1.25 | met |
| Exponential | 50 | 18.2 | 0.12 | 157 | met | 1 | 2.8 | met |
| Roots and logarithms, 16 rows | 10 | 9.93 | 0.79 | 12.9 | met | 1 | 1.13 | met |
| Equation of Lyapunov, 16 states | 40 | 27.9 | 0.41 | 69 | met | 5 | 6.4 | met |
| Equation of Riccati, 6 states | 5 | 4.51 | 0.65 | 6.8 | met | 1 | 1.43 | met |

### T. Large sparse systems

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| Conjugate gradients, 1,600 unknowns | 20 | 45.4 | 1.58 | 27 | met | 0.99 |
| GMRES, 900 unknowns | 20 | 117 | 2.96 | 39 | met | 1.00 |
| Factors without symmetry, 900 rows | 20 | 90.4 | 3.62 | 23 | met | 1.36 |

### U. Stiff equations with a record

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| The reaction of Robertson | 4 | 7.52 | 0.42 | 17.4 | met | 1.04 |
| Two substances on a line, 20 states | 4 | 12.4 | 0.91 | 13.1 | met | 1.15 |

### V. Taylor models

| Case | At least | Before | Now | Gain | | Gain without kernels |
|---|---:|---:|---:|---:|---|---:|
| Products of Taylor models | 4 | 0.39 | 0.070 | 5.6 | met | 1.19 |

### W. Are the answers right?

| Target | Limit | Measured | |
|---|---|---|---|
| Eigenvalues, exponentials, roots and logarithms, compared with ball arithmetic | 10,000 matrices of each kind | 10,000 of each of ten kinds, see [Errors of general matrices](matrices.md). The largest errors are 2.7 units for exponentials, 22 for roots and 6.8 for logarithms | met |
| Errors of the triangular form | 100 units | 16 | met |
| Draws of every sampler for laws that are known exactly | 10 million for each sampler and law, within chance | twelve samplers and seven laws, see [Draws of the samplers](samplers.md). One of 4,500 numbers is beyond five standard errors, and the page says why | met |
| The same with an error planted into a sampler | finds it | twelve errors | all found |

What was wrong and is corrected. "Silent" means that a wrong result was returned without any sign:

- **Exponentials**, silent. `exp([[999998, 1000000], [-1000000, -1000002]])` has the first entry 135,335, and the function returned 257,626. Of 9,962 random
  matrices 65 results were wrong by more than ten percent without need ([ADR-0750](../../adr/ADR-0750-exponentials-that-are-smaller-than-the-way-to-them.md)).
  Whole powers had the same fault ([ADR-0752](../../adr/ADR-0752-powers-of-matrices.md)).
- **The noise of a step**, silent. For two states with the rates 1 and 60 the variance of the slow one was `1e6` instead of 0.44
  ([ADR-0751](../../adr/ADR-0751-fast-and-slow-states-over-one-step.md)).
- **Roots, logarithms, signs and projections**, silent: for matrices beside a branch cut ([ADR-0746](../../adr/ADR-0746-functions-of-matrices-beside-a-cut.md)), in mixed
  units ([ADR-0756](../../adr/ADR-0756-functions-of-matrices-in-mixed-units.md)), for singular ones
  ([ADR-0757](../../adr/ADR-0757-eigenvalues-as-small-as-rounding-errors.md)), and where rounding errors decide the result
  ([ADR-0758](../../adr/ADR-0758-results-without-a-digit.md), [ADR-0762](../../adr/ADR-0762-rounding-errors-that-decide-a-function.md)). A system with
  a position and a speed got a sign with entries up to `1e12` in 181 of 300 cases.
- **Stationary covariances, costs and filters**, silent: a variance of -1 for an unstable drift, costs of slow states that were too small by sixteen
  digits ([ADR-0737](../../adr/ADR-0737-fast-and-slow-states-in-one-equation.md)), and a filter with 909 times its true variance that was called settled
  ([ADR-0754](../../adr/ADR-0754-when-a-filter-has-settled.md)).
- **Bounds that were called proved** and were not: the error of reduced models ([ADR-0735](../../adr/ADR-0735-a-basis-that-stays-orthonormal.md),
  [ADR-0749](../../adr/ADR-0749-rounding-errors-in-the-bounds-of-small-models.md)), Taylor models of different orders
  ([ADR-0744](../../adr/ADR-0744-taylor-models-of-different-orders.md)), and the growth of exponentials and powers
  ([ADR-0755](../../adr/ADR-0755-growth-of-exponentials-and-powers.md)).
- **Covariances whose entries do not agree** were accepted by 53 functions if the numbers were small or had different units
  ([ADR-0760](../../adr/ADR-0760-symmetry-in-any-unit.md)).
- **Stiff equations** whose derivative gets new entries with time took as many steps as with an explicit method, or failed
  ([ADR-0742](../../adr/ADR-0742-entries-that-appear-later.md)).
- **Equilibria** with a position and a speed that nothing holds were called stable in 48 of 300 systems, silent
  ([ADR-0763](../../adr/ADR-0763-how-far-eigenvalues-move.md)).
- **Eigenvalues** that are equal up to rounding errors, and eigenvectors of matrices without a basis of them, raised errors
  ([ADR-0736](../../adr/ADR-0736-one-triangular-form-for-general-matrices.md), [ADR-0748](../../adr/ADR-0748-eigenvalues-that-are-equal-to-rounding.md)).
- **Kernels near the ends of the range**, silent, from this part and the third one: the spread of numbers that differ by less than `2^-1024` was
  zero, and a last digit could differ from Python for products of tiny and large numbers
  ([ADR-0764](../../adr/ADR-0764-kernels-near-the-ends-of-the-range.md)).
- **Derivatives of functions with a search**, silent. A bisection has the right value and no derivative. `propagate_gum` returned a standard
  uncertainty of 0.0010 instead of 0.0250, `form_hlrf(gradient="auto")` a probability of failure of 0.101 instead of 0.125 with `converged=True`,
  and `laplace_approximation` the variance 1.00 instead of 0.46. Curvatures, brackets of vector fields, filters on groups and derivatives of
  implicit functions lacked the same part ([ADR-0766](../../adr/ADR-0766-functions-that-are-differentiated.md)).
- **Derivatives behind a cache**, silent: a function with `functools.lru_cache` returned the derivatives of an earlier call
  ([ADR-0767](../../adr/ADR-0767-numbers-with-derivatives-are-no-keys.md)).

### What takes longer now

Right answers cost time in some places. The smallest times of five runs in turn, in microseconds:

| Call | With kernels, before | Now | Without, before | Now |
|---|---:|---:|---:|---:|
| `power_growth`, 2 rows | 21 | 91 | 25 | 157 |
| with 4 rows | 228 | 239 | 226 | 693 |
| with 16 rows | 7,237 | 2,439 | 5,949 | 19,230 |
| Equation of Lyapunov, 2 states | 11 | 26 | 13 | 66 |
| with 4 states | 64 | 50 | 63 | 192 |
| with 16 states | 33,768 | 388 | 27,505 | 4,252 |
| Root of a block of Jordan with 8 rows and entries of 1,000 | 113 | 291 | 115 | 1,207 |
| `matrix_function` for a block of Jordan with 2 rows | 114 | 209 | 143 | 288 |
| with 8 rows | 921 | 948 | 933 | 4,517 |
| Root of a matrix with 2 rows | 13 | 11 | 17 | 39 |
| Its sign | 15 | 16 | 16 | 41 |
| A ninth power, 2 rows | 7 | 6 | 10 | 23 |
| with 16 rows | 743 | 123 | 738 | 976 |

Of 144 calls of this kind, half of them without kernels, 41 take more than a tenth longer than before, and 92 are faster. Derivatives of a
function of the user with more than eight comparisons cost one more run and six calls for each input, once
([ADR-0766](../../adr/ADR-0766-functions-that-are-differentiated.md)).

### All examples

The 58 examples, unchanged but for one line that prints a time, take 258 s of processor time with the kernels. The library before this part
takes 300 s, measured in turns with it. The target was 70 percent, and these are 86: **missed**. The 366 s in the plan were measured on a
slower day of the same machine.

One example fell from 35 to 1.9 s, because its law with `math` has a record now
([ADR-0766](../../adr/ADR-0766-functions-that-are-differentiated.md)), and one with certified bounds from 14 to 9 s. The others gained little:
the longest takes 16 s, and the time is spread over many small functions in Python.

### Checks of this part

| Check | Extent | Result |
|---|---|---|
| The tests of the kernels, each file in its own process | 43 files on Python 3.11, 3.12, 3.14 and 3.15.3, and on 3.14 and 3.15.3 without the lock | passed |
| Random and spoiled arguments near the ends of the range of the floats | 755,000 comparisons for 151 functions | no difference, after the corrections of [ADR-0764](../../adr/ADR-0764-kernels-near-the-ends-of-the-range.md) |
| Every sum of three numbers with 5 digits, and random sums | 43,243,551 and 30 million | no wrong one |
| GCC 13.3 and Clang 18.1, `-O0` to `-O3`, for any x86-64 processor, for this one, and with one version of every loop | 24 modules | the same digests |
| Addresses and undefined behaviour (GCC) | the tests of the kernels, with one version of every loop and for this processor | no report |
| Memory that is read before it is written (Valgrind) | 12,080 ordinary and spoiled calls | no report, after a correction; a planted error is reported |
| Races (GCC, with a Python 3.14.6 that was built for it) | the tests that start threads | no report about the module; a planted race is reported |
| A C library whose functions have other last digits | thirteen modules in which one function is another one, and one in which all are | no difference, after corrections |
| Every request for memory refused, alone and with all later ones | 149 kernels and the recorded loops, on Python 3.11 to 3.15.3, and on 3.15.3 without the lock | an error or the right result, and nothing left behind, after a correction of the test |
| Other processors, in an emulator (QEMU 8.2) with Python 3.13 | 38 test files, with the benchmark cases, on ARM and on s390x | no difference; what starts a second Python cannot run there |
| Windows, Python 3.13 in Wine | 33 test files with a module that uses the functions of Python, and with one that has those of MinGW | passed, the second after corrections |
| Whole test suite with kernels | 1,074 test files on Python 3.13 | passed, after the correction of three tests that expected a refusal of `math` |
| Whole test suite, every result of a kernel compared with its function | 1,074 test files on Python 3.13 | no difference |
| Whole test suite without the module | 1,074 test files on Python 3.11 and on 3.15.3 | passed |
| The tests without NumPy, Matplotlib and `mpmath` | the 167 files that name one of them, on Python 3.14 without the lock | passed or skipped, after the correction of 15 files |
| Errors planted into the C files | 258, and six that only show without the lock | all found, one after its test had been extended |
| Errors planted into the Python code | the 880 of 1,893 whose code or test this part changed | all found, one after its test had been extended |

After the last change of a C file the compilers, the checks of memory and races, the planted errors in the files concerned, Windows, the
tests of the kernels on the other versions of Python and the whole suite in the checked mode were repeated. What these checks found is corrected:

- **Another C library.** The function `fma` of MinGW rounds twice, and one rest of a product in ten is wrong in the last digits. The kernel
  for residuals used them. Two kernels for fits and three for Taylor models were missing in the tables that say what is left out where
  the functions of Python differ. A test follows every call in the C files now
  ([ADR-0717](../../adr/ADR-0717-other-systems-and-no-global-lock.md)).
- **Memory that nobody had written.** The kernel for eigenvectors looked at a matrix that it could not read. No result depended on it.
- **Names that were made anew.** The kernels for Taylor models put a new string into the cache of Python for the attributes of types at
  every call. They use the one string that Python has for a name now.
- **Missing memory.** While a record was compared with its function, a `MemoryError` was reported as another number.
- **A test that did not end.** If all requests for memory fail, Python 3.11 can stay in a function with `finally` for good. The
  kernels for chains ask functions of Python, so the test did not come back. They get densities in compiled code there
  ([ADR-0701](../../adr/ADR-0701-compiled-kernels-with-the-same-bits.md)).
- **Tests that knew only this machine.** Thirteen files needed `mpmath` without saying so, and five tests did not know a system on which
  kernels are left out.

## Do the kernels return the bits of Python?

| Check | Extent | Result |
|---|---|---|
| Inner products against `math.fsum` | 25 million on three versions of Python; one in six cancels, one in six lies on a tie or just beside one | no difference |
| Inner products against one long integer | 100 million, a third of them hard | no difference; 18.7 % needed the exact sum |
| Every sum of three numbers with 4, 5 and 6 digits | 4,019,679, 43,243,551 and 451,217,663 sums | no accepted result is wrong; without the bound 50,624, 239,304 and 1,098,128 would be |
| Sums that are only compared with a limit | the same sums | no wrong answer; without the bound and its factor 26,940, 123,712 and 558,872 |
| Random and spoiled arguments for every kernel | 4,000 seeds for each of 57 kernels, ordinary and spoiled, on Python 3.11 and 3.13 (928,000 calls) | no difference |
| Whole test suite in the checked mode | 1,030 test files on Python 3.13 and 3.11 | no difference between a kernel and its Python function |
| GCC 13.3 and Clang 18.1, `-O0` to `-O3`, for any x86-64 processor, for this one, and with one version of every loop | 24 modules | the same digests, no warning |
| Python 3.14.6 and 3.15.0b4 | the tests of the kernels and all benchmark cases, on 3.14.6 the whole test suite too | no difference, and the digests of Python 3.13 |
| Other processors, in an emulator (QEMU 8.2) with Python 3.13 | the tests of the kernels on ARM (aarch64, GCC 13.3 and Clang 18.1) and on s390x, which stores numbers with the highest byte first (GCC 13.3) | no difference, after the correction below |
| Addresses, undefined behaviour and leaks (GCC) | the tests of the kernels, and 176,000 random calls for sparse matrices | no report |
| Memory that is read before it is written (Valgrind) | 2,900 ordinary and spoiled calls | no report; an error of this kind that was planted is reported |
| Races (Clang) | four threads that use the same kernels | no report |
| Every request for memory fails, alone or with all later ones | 7,254 cases on Python 3.11 and 7,244 on 3.12 | an error or the right result; no crash, no wrong value, nothing left behind |
| A signal such as Ctrl-C while a kernel works | every kernel, a look after every step; and a large problem with the usual distance | the 21 kernels with long loops end with the error of the handler, nothing is left behind, and looks change no result |
| Errors planted into the C files | 33 | all found, four of them when the module was loaded |
| The whole test suite without the module | 1,031 test files on Python 3.13 | passed, the test of the guide figures after the last guide had its figure |
| Errors planted into the new Python code | 44 | all found |
| Older planted errors in files that this branch changed | 264 | all found |

- The proof in Lean covers the rule for the last digit and the rule for sums that are only compared with a limit. It uses four properties
  of rounding and the usual axioms of Lean (`propext`, `Classical.choice`, `Quot.sound`). It says nothing about the C text; the
  comparisons do.
- The campaigns with spoiled arguments found four cases in which a kernel for sparse matrices answered and Python did not, or
  answered something else. The kernels step aside there now ([ADR-0707](../../adr/ADR-0707-sparse-matrices-in-compiled-code.md)).
- The checked mode first switched the kernels off for all threads while one thread compared. A test with several threads failed
  before the change and passes now.
- On ARM the transforms had other last digits than Python. Clang compiles Python there so that one of the two products in a component of a
  complex product is not rounded, and the test at the start had too few numbers to notice it. The same is true for builds of Python for
  newer x86-64 processors. The loop multiplies in the same way now or is not used
  ([ADR-0706](../../adr/ADR-0706-fourier-transforms-in-compiled-code.md)). 102 of the 106 digests of the benchmark are the same on ARM as on
  x86-64; the other four cases, three transforms and a stiff equation, multiply complex numbers in Python.
- Two planted errors went unnoticed at first: a loss in sums of more than 32 numbers, because the tests used shorter ones, and infinite
  components in a solve for many points, because no test had a coefficient that is exactly zero. Both have tests now.
- Python 3.12.3 itself can crash in pure Python code when memory runs out. The tests with failing requests therefore
  call the kernels alone.

## Sums and long runs

| Target | Measured | |
|---|---|---|
| Sum, mean and variance of the same data in 1,000 divisions and orders | one state; `RunningMoments` has 21 variances | met |
| Bookkeeping in proportion to the number of blocks | 2,000 blocks 0.8 s, 4,000 blocks 1.5 s; before 14.6 and 49.0 s | met |
| Killed at a random moment | 400 kills, no finished block lost | met |

## Check of the machine

| Target | Measured | |
|---|---|---|
| Small numbers replaced by zero, other directions, fused operations | three directions of rounding and both switches for small numbers are found when they are turned; a module whose operations were fused by the compiler is refused when it is loaded | met |
| Options that allow a compiler to change results (`-Ofast`, `-ffast-math`, `-funsafe-math-optimizations`) in `CFLAGS` | GCC and Clang through `setup.py`: the kernels are used, and small numbers are kept. Without `setup.py` the build ends with an error | met |
| A module that turns small numbers off when it is loaded | noticed and taken back; without this step `5e-324 * 1.0` was zero in the whole process | met |

The check takes 0.54 microseconds. The last two lines were not among the targets. They come from a build with `-ffast-math` that was
tried at the end: the module was refused, but Clang had changed the arithmetic of the process already.

## Errors of the library that were found on the way

- **Functions that return the same list every time** got wrong results from eleven places of the library, nine of them without any
  sign: integrators, block runs, batches, scenarios, a Koopman operator. The search and the repairs are in
  [ADR-0709](../../adr/ADR-0709-results-of-users-are-copied.md).
- **Proofs with constants of another arithmetic.** Python reads the constants of a module when it is loaded for the first time. In a
  process that rounded down at that moment `Interval(1.0, 2.0)` was accepted, and the wrong constants were stored for later processes.
  Both are refused now ([ADR-0705](../../adr/ADR-0705-a-check-of-the-arithmetic.md)).
- **The lower tail of the normal law.** On Python 3.11 to 3.13 33 modules took probabilities from `statistics.NormalDist`, which is wrong
  by 2 % at -8 and returns zero below -8.3. So the probability of failure for a reliability index of 9 was zero. The first run of the test
  suite on Python 3.14 showed it, because the standard library has another formula there
  ([ADR-0711](../../adr/ADR-0711-both-tails-of-the-normal-law.md)).
- `integrate_gauss` and `monotonicity_violations` changed a list after they had handed it to the function of the user.
- Ensemble filters returned infinite members for states near the end of the range in some cases. They raise an `OverflowError` now.
- The step "Benchmarks (quick)" of the continuous integration is red on `main`. A method that states an interval and no standard error has
  no z score, and the report could not print that. Whether such a row appears depends on the last digits of the machine. Repaired here.

## What is not known

- Nobody has built the kernels with the compiler of Microsoft. It refused one of the files on 2026-12-31, and the change has not been tried
  since. On Windows they ran in Wine with a module that MinGW had built, and with the C library of Wine, whose functions are not those of
  Microsoft. On a Mac and on Linux for ARM the continuous integration ran the kernels of the first five parts; those of the sixth ran on
  ARM in an emulator only ([ADR-0717](../../adr/ADR-0717-other-systems-and-no-global-lock.md)).
- `exp`, `log`, `sin` and the other functions of the C library agree with those of Python at 39 points each when the module is loaded.
  That they agree everywhere follows from the fact that both call the same library, and is not tested.
- All times come from one virtual machine whose speed changes by a factor of up to 1.5 within minutes. Ratios of times that were measured
  one after the other are more reliable than the times.
- Nothing was measured on more than two cores, with or without the global lock of Python. How far many threads can go that share
  counters and lists is not known.

## What remains to be done

- A function of the user has to be handed over with `recorded`, except in a probabilistic program. Derivatives of functions that are not
  recorded gain nothing. A record takes numbers one by one: functions that calculate with arrays of NumPy cannot be recorded. Methods of an
  object that use `math` are not copied, so they need `admath` ([ADR-0766](../../adr/ADR-0766-functions-that-are-differentiated.md)).
- Every loop around a function that is not recorded still calls it from Python. Samplers make the record of a gradient anew for every run.
- General matrices gain most of their speed from the kernels. Without them the cases of part S gain factors between 1.1 and 6.4, and the
  smallest matrices lost time.
- `matrix_function` refuses 32 of 80,689 random matrices without need, and `h_infinity_norm` 9 of 430 systems.
- The examples spend their time in many small functions. A gain beyond the present one needs other methods, not other loops.
- The laws of test statistics (Kolmogorov, Cramér and von Mises, Anderson and Darling) and the noncentral Student law were compared with
  references of 30 to 150 digits at some hundred points, but not with ball arithmetic at 100,000.
- The wheels with kernels are not published. Everybody else who wants the kernels needs a compiler.
