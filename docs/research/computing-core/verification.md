# Computing core: verification

What was measured, against the targets of sections 4, 6 and 7 of the [measurements](README.md). The targets were fixed before the code and
have not been changed. Times are the smallest of 45 rounds on one machine with two cores (Xeon, 2.8 GHz, AVX2), CPython 3.13 and
GCC 13.3. "Before" is the library at `40f68f91`. The files `computing_core_*.json` in `benchmarks/results/` have the times and digests for
Python 3.11, 3.12 and 3.13.

Run it again:

```bash
python benchmarks/computing_core.py --against benchmarks/results/computing_core_before_py313.json
python tools/same_results.py --old <folder src of an older checkout> --calls 20000
python tools/kernel_checks.py sums --millions 100 --digits 6
python tools/kernel_checks.py memory
python tools/kernel_checks.py unwritten
python tools/kernel_checks.py compilers
python tools/kernel_checks.py planted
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

- Only on x86-64 Linux were the kernels tested without an emulator. Nobody has tried macOS and Windows. Other systems get the Python
  functions unless somebody builds the kernels there; the tests and `kernel_report()` tell whether they work.
- `exp`, `log`, `sin` and the other functions of the C library agree with those of Python at 39 points each when the module is loaded.
  That they agree everywhere follows from the fact that both call the same library, and is not tested.
- All times come from one virtual machine whose speed changes by a factor of up to 1.5 within minutes. Ratios of times that were measured
  one after the other are more reliable than the times.
- Kernels with much work release the lock of the interpreter, but nothing was measured on more than two cores.

## What remains to be done

- Kernels give nothing where the work is spread over many small Python functions. Against the Python functions of this version the gain is
  below 1.1 for forward and reverse derivatives that are not recorded, probabilistic programs, solvers for stiff equations, the
  integration up to an event, Markov chains, laws of extreme values and the particle filter.
- There are no wheels with kernels. Everybody who wants them needs a compiler.
- Python without the global lock switches the lock on when it loads the module.
