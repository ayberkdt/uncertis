# ADR-0701: Optional compiled kernels that return the bits of Python or step aside

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0081, ADR-0096, ADR-0699, ADR-0700
- Experimental: `core.kernels.kernel_report`, `core.kernels.use_kernels`

## Context

ADR-0699 made the Python code faster without changing a bit. The gain is limited: a product
of two numbers takes less than a nanosecond, and Python needs 30 to 50 ns to get to it
([measurements](../research/computing-core/README.md)).

The library has a second backend already: `set_backend("numpy")` (ADR-0081). It is chosen
by the user, covers eight operations and returns other last digits, because BLAS adds in
another order. A result with it has to be judged again.

A compiled version of the inner loops can do better than that in one respect. Its results can
be the same, bit for bit. Then it needs no choice, no second set of tests and no new
judgement of any result.

## Decision

1. **The Python function stays the definition.** A kernel is a C function that gets the same
   arguments. It returns exactly what the Python function would return, or it steps aside, and
   the Python function runs. It steps aside for numbers that are not plain floats, for
   infinite and missing numbers, for numbers of `2^500` and more, for wrong shapes, and
   whenever the Python function would raise an error. So no error message is written twice.
2. **One decorator.** `@compiled("matmul")` puts the kernel in front of the function. Callers,
   signatures and documentation do not change. Without the module the decorator returns the
   function itself, and nothing is slower.
3. **Inner products are rounded once** [EQ-LINALG-EXACT-001]. This is the reason why the same
   bits are possible at all. `math.fsum` returns the exact sum of the rounded products, rounded
   to the nearest double. The order of the terms has no influence, so a kernel adds eight
   terms at a time. A test decides whether the last digit is certain. If it is not, the sum is
   formed exactly. Some sums are only compared with a limit, such as the inner products of
   columns that shall become orthogonal. Their last digits are never certain, because the terms
   cancel, and they are not needed: a second test decides whether the sum is smaller than the
   limit. Both tests are proved in Lean (`formal/StatsLabFormal/RoundedSums.lean`), and
   `native/tests/verify.c` tries them with every sum of three numbers in small formats.
4. **Everything else is done in the order of the Python code**, one operation after the other:
   rotations, reflections, recurrences of Taylor coefficients, interval operations. The
   built-in `sum` and `math.hypot` are repeated with their own algorithms.
5. **What has a kernel.** Checks of numbers and vectors; products, factorizations, solves,
   inverses, eigenvalues and singular values of dense matrices; recorded programs on floats and
   on intervals; Taylor coefficients of recorded programs; the operations and the matrix
   products of `Interval`. Gaussian processes (ADR-0702), Fourier transforms (ADR-0706), sparse
   matrices (ADR-0707), the exact sums of ADR-0704 and solves with many right-hand sides
   (ADR-0710) followed. Kernels with much work release the lock of the interpreter. Those that
   can take long look for signals several times per second, so Ctrl-C works as it does in Python.
   If it is pressed while a kernel is inside of a function of Python, the interrupt goes on to the
   caller. Until 2026-12-30 recorded programs, enclosures and Taylor series took it back like
   an error of that function and started the work again in Python.
6. **The machine is tested when the module is loaded**: rounding to nearest, no fused
   operations, no loss of small numbers, `fsum`, `hypot`, `sum`, complex numbers, and 18
   functions of `math` at 39 points each. What differs is not used, and `kernel_report()` names
   it. This takes about a millisecond.
7. **Three modes.** `on` is the default. `off` uses Python alone. `check` runs both and
   compares every bit; a difference raises `KernelMismatchError` with the place of the first
   one. The comparison belongs to the thread that makes it, the others go on comparing. The
   mode is set with `use_kernels` or with the environment variable `UNCERTIS_KERNELS`.
8. **The default installation does not change.** `pip install uncertis` gives the wheel
   `py3-none-any` without compiled code. `UNCERTIS_COMPILED=1` in the environment of `pip`
   builds the kernels from the C files in `native/`. They need a C11 compiler and nothing else.
9. **The compiler may not change results.** The files are compiled with
   `-ffp-contract=off` and without options such as `-ffast-math`. If one of these is in
   `CFLAGS`, `setup.py` takes it back, and the C files refuse to be compiled with it. Vector
   instructions are used only where the order has no influence. On x86-64 with the C library
   of GNU the long loops exist twice, with and without AVX2; the system chooses, and the bits
   are the same.
10. **Loading may not change the process.** A linker that sees `-Ofast` can add code that lets the
    processor replace small numbers by zero, in the whole thread and as soon as a module is
    loaded. Pure Python code would return other results from then on. The layer looks at the
    arithmetic before and after, and takes the change back.
11. **A module belongs to its files.** `setup.py` compiles a digest of the C files into the module.
    In a checkout the layer compares it with the files that are there. After an update it does
    not use the old module until somebody builds it again, because the Python functions may have
    changed too. An installed package has no C files beside it, and nothing is compared.

## Alternatives

- **Cython, Numba, pybind11, Rust.** All of them need a package or a tool chain that this
  library does not have otherwise. The kernels are about 6,000 lines of C.
- **BLAS and LAPACK.** Faster for large matrices, but the results depend on the library, its
  version and the processor. The backend `numpy` offers that for users who want it.
- **The kernels as the definition and Python as the fallback.** Then the two would have to be
  kept equal by hand. As it is, the Python source can be read and changed, and the checked mode
  tells whether a kernel has to follow.

## Consequences

Times in microseconds, Python 3.13, GCC 13.3, AVX2, `benchmarks/computing_core.py`. "Before"
is the library before ADR-0699.

| Case | Before | Kernel | |
|---|---:|---:|---:|
| Inner product, n = 3 / 60 | 0.37 / 1.96 | 0.09 / 0.26 | 4.2 / 7.5 |
| Matrix product, n = 6 / 30 / 60 | 19.1 / 1,329 / 9,678 | 0.83 / 27 / 142 | 23 / 49 / 68 |
| Cholesky factor, n = 6 / 30 | 7.7 / 272 | 0.54 / 17.7 | 14 / 15 |
| Linear system, n = 30 | 754 | 6.9 | 109 |
| Eigenvalues and vectors, n = 30 | 28,051 | 400 | 70 |
| Singular values and vectors, n = 30 | 35,661 | 1,045 | 34 |
| QR factorization, n = 30 | 2,589 | 79 | 33 |
| Recorded value of 178 operations | 679 | 18 | 37 |
| Recorded Hessian | 920 | 40 | 23 |
| Taylor method, order 20 | 7,993 | 729 | 11 |
| Enclosure of a linear system | 3,886 | 538 | 7.2 |
| Kalman filter, 100 steps | 28,390 | 4,394 | 6.5 |

- Every digest of the 106 benchmark cases is the same with and without kernels, on Python
  3.11, 3.12 and 3.13.
- Against the Python functions of this version the gains are smaller where these have become
  faster: 2.6 for the recorded value (ADR-0700) and 4.4 for the filter (ADR-0710).
- Small problems gain less than large ones: every call still costs about 80 ns, and every
  number has to be taken out of its Python object and put into a new one.
- Work that is spread over many small Python functions does not gain. Reverse-mode
  derivatives that are not recorded take as long as before.
- The planted errors of `tools/mutation_check.py` are in Python functions. The tool switches the
  kernels off, or a kernel would hide them. Errors in the C files are planted by
  `tools/kernel_checks.py`, which also runs the checks of addresses, undefined behaviour and
  compilers ([verification](../research/computing-core/verification.md)).
- The tests refuse every request of a kernel for memory once, alone and together with all later
  ones. No function of Python runs then, and the chains get densities in compiled code, because
  an interpreter without memory has errors of its own: Python 3.11 can stay in a function with
  `finally` for good, 3.12.3 can end with a fault, and so can 3.14 without the global lock.
- The mathematical functions agree with those of Python because both call the same library of
  the system. This is tested with samples and not proven. A Python that was built with its own
  mathematical library loses these kernels, not its results.
- Tested with GCC 13 and Clang 18 on x86-64 Linux, and with Python 3.11 to 3.14 and the fourth
  beta of 3.15. The tests of the kernels also pass on Linux for ARM (aarch64) and for s390x, which
  stores numbers with the highest byte first, both in an emulator. Nobody has tried macOS and
  Windows yet. A Python without the global lock switches the lock on when it loads the module.
