# ADR-0717: Kernels on other systems and without the global lock

- Status: Accepted
- Date: 2026-12-28
- Builds on: ADR-0701, ADR-0713, ADR-0714, ADR-0715

## Context

The kernels were built and tested on Linux with processors for x86-64. Their C code has parts for
the compiler of Microsoft and for processors of ARM, and nobody had run them. A user without a compiler
could not get kernels at all. Python 3.14 was not among the supported versions.

Python also comes without its global lock (3.13t as an experiment, 3.14t as a supported build). Such a
Python turns the lock on again, for all threads, as soon as it loads an extension module that does not
say that it can do without. The kernels did not say so. They could not: a kernel read the entries of a
list while another thread was free to change it.

## Decision

1. **Arguments are copied where there is no lock.** The one place that calls the kernels replaces the
   lists and dictionaries among the arguments by copies, for as many levels as a kernel looks into, and
   the interpreter locks each list while it is copied. So a kernel works with objects that no other
   thread can change. Tuples of floats are not copied. The table of the kernels says how many levels each
   of them needs, and a test calls every kernel with lists one level deeper.
2. **What the module itself changes.** The counters behind `kernel_report()` are increased in one
   operation of the processor. The records of a function (ADR-0715) are in a tuple that is replaced
   and never changed, so a search that runs meanwhile sees the old or the new order. The Python side of the
   records has a lock for the short moment in which a record is added.
3. **With the lock nothing is copied**, except in the mode `check`. There the Python function that confirms a
   result lets other threads go on, and could find another list than the kernel had read.
4. **A library that only the module uses is not trusted.** The module compares 18 functions of `math` at 39
   points when it is loaded. That is a sample. MinGW puts its own `exp`, `sin` and `pow` into a module for
   Windows, while Python uses those of Microsoft. They differ at a few numbers in a thousand, and the sample
   did not show all of them: some integrations had another last digit. Such a module now tells that it
   brings functions of its own, and everything that uses them is left to Python, except the square root, which
   the standard for floating-point numbers defines to the last digit.
5. **The loops over steps are named as well.** The step length of the Taylor method is a root, and the
   search for a dip of an event function has a square. Both loops are left out now if the powers of the
   module differ.
6. **Continuous integration runs the kernels elsewhere**: ARM processors on Linux and macOS, the compiler of
   Microsoft on Windows, and Python 3.14 without the lock. The whole test suite runs on Python 3.14 too.
7. **Wheels with kernels are built on request** by a workflow of their own, for Linux on two kinds of
   processors, macOS and Windows, for Python 3.11 to 3.14 and 3.14t. Each wheel is installed and has to pass
   the tests of the kernels before it is kept. The workflow publishes nothing. The wheel without compiled
   code stays the default.
8. **Processors with half precision are accepted.** For them GCC announces that expressions are evaluated in
   half precision or in their own type (`FLT_EVAL_METHOD` 16). The kernels took every value but 0 for a loss of
   digits, so `-march=native` failed on a recent Xeon. Doubles are evaluated as doubles there.
9. **Loops call functions of the library through pointers that no compiler can look through.** In a loop with
   `exp` the compiler of Microsoft takes another function that returns several values at once. Its
   last digits differ, and it does so without an option that allows it [REF-MSVC-VECTORIZER]. The comparison at
   the start would not notice, because it calls each function alone. A test looks for direct calls in the C files.
10. **Two functions are used as Python uses them.** Python rounds results of `ldexp` below the normal range
   itself on Windows, because older versions of the library there cut them off. The kernels for eigenvalues and for
   exponentials leave matrices with such numbers to Python. And `log1p` keeps the sign of a zero.
11. **The rest of a product has to be exact.** Residuals, lengths and sums of products take what the rounding of a product
   leaves out from the function `fma`. The standard of C wants it to round once. That of MinGW calculates with 64 binary
   digits and rounds twice: 215,373 of 2,000,000 rests were wrong in the last digits. The module compares 64 rests with those
   of split numbers when it is loaded. Where they differ, the kernels that need them are left out. The samples of lengths and
   of sums of products at the start did not show it.

## Evidence

What was run here, and how:

| System | How | Result |
|---|---|---|
| Linux on x86-64 (Xeon), Python 3.11 to 3.14 and a beta of 3.15 | natively | all tests of the kernels pass |
| Linux, Python 3.14 without the lock | natively | the same, and `tests/test_kernel_threads.py`; the lock stays off |
| Linux on ARM and on s390x, which stores the highest byte first, Python 3.13 | emulated by QEMU | all tests of the kernels pass, except one that starts a second Python, which this emulation cannot; on ARM nothing is left to Python |
| Windows, Python 3.13 of python-build-standalone | in Wine; the module was built by MinGW, and uses the same C library as Python. This is the one of Wine, not the one of Microsoft | all tests of the kernels pass, nothing is left to Python |
| the same with the functions of MinGW | in Wine | all pass; 69 kernels and functions are left to Python |
| Linux, a Python 3.13 that Clang built for newer processors (x86-64-v3) | natively | all pass; four kernels for complex numbers are left to Python, which fuses products there |
| macOS on a processor of Apple, Clang 21, Python 3.11 and 3.15 | natively, in the continuous integration of 2026-12-31 | all tests of the kernels and 808 tests of the callers pass; with 3.15 four kernels for complex numbers are left to Python |
| Linux on ARM, GCC 13.3, Python 3.11 and 3.15 | the same | all tests of the kernels pass, and nothing is left to Python |
| the compiler of Microsoft, version 19.52 | the same | **the module was not built**; it is changed since and has not been built again |

**The first run of the continuous integration** was that of 2026-12-31. Eleven of twenty jobs passed. Nine failed for seven reasons,
none of them a wrong number:

- The compiler of Microsoft does not count the address of some functions of its library as a constant, so it refused the table of the
  functions that programs may call. Each of them has a function of its own around it there now.
- Python 3.15 can come without the compiled module `decimal`. The one in Python refuses integers with more than 4,300 digits, and a
  test handed it larger ones.
- Without the global lock objects are larger, and a test of the memory of a sparse matrix had a limit for the smaller ones. And such a
  Python does not take its memory from the C library, as the check of addresses wanted.
- From Python 3.14 on the kernel that factors the matrices of stiff steps divided by a pivot of zero before it left the matrix to Python.
  The result was right; the sanitizer reported the division.
- The table of the functions that a kernel calls lacked `erfc` for the incomplete beta function.
- A test expected that nothing is left to Python on x86-64, also for modules that are changed on purpose.

Two threads for one, each with data of its own, on two processor cores:

| Call | Alone, with the lock | Alone, without it | Two threads with the lock | Two threads without it |
|---|---:|---:|---:|---:|
| Matrix with 12 rows times vector | 0.65 µs | 1.54 µs | 0.99x | 1.81x |
| Matrix with 60 rows times vector | 8.2 µs | 22.5 µs | 0.96x | 2.00x |
| Product of two matrices with 60 rows | 127 µs | 160 µs | 1.51x | 2.00x |
| Cholesky factor of a matrix with 40 rows | 28 µs | 34 µs | 0.94x | 1.87x |
| Gradient of a recorded function | 1.07 µs | 1.09 µs | 0.94x | 1.40x |
| Orbit over half a period | 26 µs | 27 µs | 0.97x | 1.92x |

So the copies cost a small kernel up to two and a half times its time, and the threads work at the same
time. Without kernels the matrix with 12 rows takes 5.5 µs on the Python without a lock.

**No race.** Python 3.14.6 was built from its source with the race detector of GCC, and the module with the
same options. The tests that use several threads ran without a report about the module
(`python tools/kernel_checks.py races`). A planted race is reported, so the detector looks at the right
place. Six errors that only show without the lock are planted by `tools/kernel_checks.py planted`: missing copies
of lists, of rows and of signals, a counter that loses calls, records that two threads move, and a module that
brings the lock back. The tests find all of them.

**Counts of runs.** On 2026-12-30 a test failed in the build with the race detector, without a race in the module. Two threads
ran one model, and its counter had forgotten runs. `count += 1` reads, adds and writes, and without the global lock another
thread can come in between. Four threads that counted 20,000 events each left 62,314 of 80,000 in the counter of a
model and 21,775 in that of a cache. The limit of the runs rests on the same counter. The counts of runs, failures and cache
hits, and those of the records of functions, change under a lock there (`core/_counting.py`). On a Python with the global
lock no other thread comes in between, and nothing takes longer.

**Several values at once.** Clang can be told to do in loops what the compiler of Microsoft does by itself
(`-fveclib=libmvec -fno-math-errno`). In a loop over a million numbers `exp` then has other last digits at 435,248 of
them. Called through the pointer it has none. In the loops of the kernels Clang did not do this in the first place.

**Another C library on the same machine.** A kernel that calls `exp` has to be left out where `exp` has other last digits,
and a table says which kernels call what. `python tools/kernel_checks.py functions` checks the table since 2026-12-30.
For each of the twelve functions it builds a module in which this one returns the next number, runs all kernels, and looks up
those whose results change. Three entries were missing, of `log`, `log1p` and `expm1` in the incomplete beta and gamma functions.
In a last module all functions return other numbers. This is the case of MinGW on Windows, and the tests of the kernels have
to pass with it. They found that studies in constant memory
([ADR-0722](ADR-0722-studies-in-constant-memory.md)) had asked only whether the record of the model can be used, and not
whether the laws and random numbers are those of Python. Both is corrected.

**What a kernel uses, read from its text.** The run above finds an entry that is missing if one of 40 random calls has another
last digit. Since 2027-01-01 a test reads the C files as well and follows every call from every kernel
(`tests/native_calls.py`). Five kernels were missing in the tables. `fit_system` and `trial_step` form lengths as `math.hypot`
does, and the kernels for products, sums and multiples of Taylor models add as the built-in `sum` does. A Python whose functions
differ there would have got other last digits from them. The systems above were not concerned, except for MinGW, whose
`fma` gave residuals and a fit other digits than Python.

**Tests that knew only one C library.** 26 test files of the callers ran in Wine as well, with every result compared.
Two tests failed because of the C library, not of a kernel. One expected two sums of logarithms in different orders to be
equal in the last digit. The other one expected an optimizer to confirm its result where the last digits
of the exponential function decide. Both were changed and say why.

Then the whole test suite ran there, without the module. It showed three errors of the library that have nothing to do with
kernels: wrong ends of two optimizers (ADR-0696), a lost noise in the estimate of a delay (ADR-0275) and triangles that depended
on last digits (ADR-0684). Three more tests and one guide knew only one library.

One of the tests with several threads found an error that no result shows. While one thread moved a record to the front, another
one could go past it and call the function of the user again, for each such call. The bits were right. Since
then the order of the records is a tuple that is replaced.

## Alternatives

- **Lock the lists instead of copying them.** A kernel for two matrices would hold hundreds of locks. The
  interpreter offers locks for two objects at a time.
- **Let the lock come back.** Then one call of a kernel stops all other threads of a program from running at the
  same time.
- **One wheel for all versions of Python** with the limited interface. It has no quick access to the entries of a list,
  which is what most kernels begin with, and in version 3.14 there is none for a Python without the lock.

## Consequences

- `kernel_report().excluded` can contain `"flow"` and `"steps"`.
- `RecordedFunction` keeps `patience` and `warn` in a copy and in a pickle.
- Python 3.14 is in the metadata of the package and in the matrix of the tests.
- Results that several threads count together, such as `RecordingReport.called`, may miss a call when two
  threads count at the same moment. The counters of `kernel_report()` do not.
