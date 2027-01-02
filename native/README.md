# Compiled kernels

C sources of the optional extension module `uncertis.core._compiled`
([ADR-0701](../docs/adr/ADR-0701-compiled-kernels-with-the-same-bits.md),
[ADR-0702](../docs/adr/ADR-0702-gaussian-processes-in-compiled-code.md),
[ADR-0706](../docs/adr/ADR-0706-fourier-transforms-in-compiled-code.md),
[ADR-0707](../docs/adr/ADR-0707-sparse-matrices-in-compiled-code.md),
[ADR-0713](../docs/adr/ADR-0713-squares-and-cubes.md) to
[ADR-0717](../docs/adr/ADR-0717-other-systems-and-no-global-lock.md) and
[ADR-0718](../docs/adr/ADR-0718-laws-in-compiled-code.md) to
[ADR-0747](../docs/adr/ADR-0747-densities-with-walls.md)). The library works
without it. With it, the inner loops run in compiled code and every result keeps its bits.

## Build

```bash
UNCERTIS_COMPILED=1 python -m pip install .
```

This needs a C11 compiler and the headers of Python.

| System | Compiler |
|---|---|
| Linux | `gcc` or `clang`, and the headers in the package `python3-dev` or `python3-devel` |
| macOS | The command line tools of Apple: `xcode-select --install` |
| Windows | The C++ Build Tools of Microsoft. In PowerShell the variable is set with `$env:UNCERTIS_COMPILED = "1"`, in a command window with `set UNCERTIS_COMPILED=1` |

The kernels were tested on Linux with processors of Intel and of ARM, on macOS with a processor of
Apple, and for Windows in Wine with a module that MinGW had built. The compiler of Microsoft
refused one of the files on 2026-12-31. The file is changed since, and the next run of the
continuous integration will show whether that is enough.

Without a compiler: the workflow [`wheels.yml`](../.github/workflows/wheels.yml) builds wheels
with the kernels for these systems when somebody starts it. They are files of its run.

To see whether the kernels are used:

```python
from uncertis.core.kernels import kernel_report

report = kernel_report()
print(report.state, report.reason or report.compiler)
```

| `state` | Meaning |
|---|---|
| `on` | The kernels are used. |
| `check` | They are used, and every result is compared with the Python function. |
| `off` | They are there but switched off. |
| `absent` | The module was not built. |
| `refused` | The arithmetic of this machine is not what the kernels need, or the module was built from other C files than those of this checkout; `reason` says which. |

After an update of a checkout the kernels have to be built again if a C file has changed. Until
then the Python functions run. They may have changed as well, and an old module would return the
old results.

Options in `CFLAGS` are kept, except those that allow the compiler to change results. If
`-ffast-math` or `-Ofast` is among them, `setup.py` takes that part back. Without `setup.py` such a
build ends with an error. `setup.py` also lets functions and loops start at fixed places
(`-falign-functions`, `-falign-loops`). Otherwise the time of a short loop changes by up to a tenth
when code is added before it. This has no influence on results.

`UNCERTIS_KERNELS=off` or `UNCERTIS_KERNELS=check` in the environment sets the mode at the start,
`use_kernels("off")` for the length of a `with` block.

`excluded` in the report names what is left to Python on this machine because it would have other
last digits there. A module that was built by MinGW for Windows brings its own `exp`, `sin` and
`pow`; all that uses them is left to Python then.

### Which numbers they read

Tuples and lists of floats are read as they are. If a kernel steps aside, its wrapper looks for other
numbers, reads them as floats and asks the kernel once more. Other numbers are:

- arrays of NumPy with floats of up to 64 bits or with whole numbers, and arrays of the module `array`,
- numbers of NumPy and whole numbers in tuples and lists.

This happens for the arguments that the Python function reads in the same way. `kernel_numbers()` of the
module says which these are. Masked arrays, the class `numpy.matrix`, truth values and arrays of other packages
are left to the Python function. NumPy is not needed, neither for the build nor at run time.

### Without the global lock

The kernels can be built for a Python without its global lock (3.14t). Several threads then work at
the same time and get the bits of one. A list that another thread may change is copied first, so a
small kernel takes up to two and a half times as long as with the lock. Tuples are not copied.

## Files

Shared by all others:

| File | Content |
|---|---|
| `kernels.h`, `kernels.c` | The module: wrappers, modes, comparison, test of the machine |
| `tables.c` | From Python sequences to arrays of doubles and back |
| `plain.c` | Arrays of NumPy, their numbers and whole numbers as floats |
| `checks.c` | Checks of numbers, vectors and matrices |
| `exact.h`, `exact.c` | The sum of products, rounded once, the length of a vector, and the tests of their last digits |
| `products.h`, `sums.h`, `complexes.h` | `math.sumprod`, the built-in `sum`, and complex numbers, as this version of Python has them |
| `powers.h`, `powers.c` | Squares and cubes that `pow` certainly returns, and all other powers |
| `twofold.h`, `twofold.c` | Numbers that are the sum of two doubles, with their logarithms |
| `constants.h` | Tables for the special functions. `tools/kernel_tables.py` writes them from the Python modules; `--check` says whether they are up to date |
| `tests/verify.c`, `tests/powers.c` | Programs of their own that try to refute `exact.h` and `powers.h` |

Linear algebra, integration and recorded functions:

| File | Content |
|---|---|
| `dense.c` | Products, factorizations, solves, exponentials, eigenvalues of symmetric matrices, singular values |
| `spectra.c` | General real matrices: balancing, the Schur form, eigenvectors, the complex triangle |
| `triangles.c` | Matrices of complex numbers: products, equations with triangles, the root of a triangle |
| `sparse.h`, `sparse.c` | Products, orderings, patterns, factors and solves of sparse matrices |
| `sparse_lu.c` | Matching, pattern, factors and solves of sparse matrices without symmetry |
| `krylov.c` | The steps of conjugate gradients and GMRES, incomplete factors and their solves |
| `elimination.h`, `elimination.c` | Narrow linear systems of floats and complex numbers, and a round of the iteration for implicit steps |
| `stiff.c` | The loop over the steps of a stiff system whose right-hand side is recorded |
| `transforms.c` | Discrete Fourier transforms of complex and real numbers |
| `fits.c` | The steps of a fit by least squares, and Jacobians from differences |
| `programs.h`, `programs.c` | Loops over recorded operations and over recurrences of Taylor coefficients |
| `recurrence.h` | The recurrences, for one solution and for several at the same time |
| `flow.c` | Taylor integration: the loop over the steps, for one solution and for many |
| `replay.h`, `replay.c` | Functions of the user, repeated from their records, and loops over fixed steps with them |
| `arrange.c` | The operations of a record in runs of equal ones |
| `abreast.c` | The same records at 64 points at the same time |
| `enclosures.h`, `intervals.c` | Interval operations, matrix products and recorded programs on boxes |
| `taylor.c` | Products of truncated power series, and the arithmetic of Taylor models |

Laws, random numbers and studies:

| File | Content |
|---|---|
| `special.h`, `special.c` | Incomplete gamma and beta functions |
| `laws.h`, `laws.c` | Tails and quantiles of laws |
| `counts.c` | Masses and sums of masses of the binomial law |
| `twister.h`, `twister.c` | The random numbers of Python |
| `designs.c` | Points of the unit cube, rows of random numbers, proposals of Markov chains |
| `samples.h`, `samples.c` | From random numbers to the inputs of a model, runs of a model, points around a point |
| `survey.c` | A whole study without Python: random numbers, inputs, the record of the model, counts |
| `moments.h`, `moments.c` | The exact sums of numbers and of their squares, as integers |
| `bins.h`, `bins.c` | Counts of floats in bins that are given by their leading digits |
| `resampling.c` | Resamples and permutations of any objects |
| `pairs.c` | Distances between points, and sums over the pairs of permuted samples |
| `statistics.c` | Spread and order of a sample, sums of Gaussian terms, the tails of the normal law, clouds of particles |
| `ranks.h`, `ranks.c` | Ranks of a sample |
| `convergence.c` | Diagnostics of Markov chains: normal scores, scale reduction, effective sample size |
| `chains.c` | Loops of Markov chains around a density: Metropolis, Langevin, slices, Hamiltonian trajectories, stretch moves |
| `surrogates.c` | Likelihood, matrix, factor and covariances of a Gaussian process, and the basis of a polynomial chaos |

`exact.h` decides with a bound whether the last digit of a sum is certain, and whether a sum that
only has to be compared with a limit is certain to be smaller. That both are right is proved in [`formal/StatsLabFormal/RoundedSums.lean`](../formal/StatsLabFormal/RoundedSums.lean).
The proof covers the operations, not the C text, so there is also a program that looks for a
counterexample: in number formats with 4 to 6 digits it tries every sum of three numbers, and
with doubles it compares random sums with a sum in one long integer, and lengths of whole numbers with the
exact sum of their squares. A wrong result ends it with an exit code other than 0.

## Checks

```bash
python tools/kernel_checks.py sums        # the search for a counterexample
python tools/kernel_checks.py powers      # the same for squares and cubes
python tools/kernel_checks.py memory      # addresses and undefined behaviour (GCC)
python tools/kernel_checks.py unwritten   # memory that is read before it is written (Valgrind)
python tools/kernel_checks.py compilers   # GCC and Clang, -O0 to -O3, three processors, -ffast-math
python tools/kernel_checks.py planted     # do the tests find errors in the C files?
python tools/kernel_checks.py functions   # a system where exp and the like have other last digits
python tools/kernel_checks.py races       # memory that two threads use at the same time
```

The last one needs a Python that was built from its source by the same compiler with
`./configure --disable-gil --with-thread-sanitizer`.

They build in a temporary folder and write nothing into the repository.

## Rules for a new kernel

1. Write the Python function first. It is the definition, and its tests are the tests.
2. The kernel gets the arguments as they were passed. It may look at tuples and lists, never
   at an iterator, because it could not give the elements back. If it takes a list that lies
   inside of another one inside of an argument, its entry in the table has to say how many
   levels there are; `tests/test_kernel_threads.py` finds a number that is too small. It keeps
   nothing in static variables, because several threads may run it at once. The same entry says which
   arguments may hold other numbers. The function has to read them by the same rule:
   `tests/test_numbers_of_users.py` compares.
3. It returns the result of the Python function in every bit and type, or `NULL` without an
   exception. The only exception that it may raise is `MemoryError`, or what a handler of a signal
   raises. If it knows that the function would end with the error that `compiled(name, error)` was
   given, it returns `REFUSED`, and the wrapper raises this error. A kernel that calls a function of the user passes on what this function raises, as the
   Python function does. It must not call it a second time: after a call it hands the outcome to
   Python instead of stepping aside.
4. A sum that Python forms with `math.fsum` goes through `dot_rounded_once` or `exact_sum`, one
   that it forms with `math.sumprod` through `product_sum`. If the Python code only compares the
   size of the sum with a limit, `dot_unless_small` needs fewer digits. All other operations
   happen in the order of the Python code.
5. Add a maker of arguments to `ARGUMENTS` in `tests/test_kernels.py`. The tests call every
   kernel with ordinary and with spoiled arguments and compare with the Python function;
   `tests/test_kernel_memory.py` lets every allocation fail and counts what is left behind. No
   function of Python may run there, because the interpreter does not always come back without
   memory: `without_python` in `tests/chain_helpers.py` puts callables in compiled code in its place.
6. Run the tests of the callers with `UNCERTIS_KERNELS=check`.
7. A loop whose time grows faster than its input calls `go_on` with the number of its operations.
   It looks for signals now and then. If it returns 0, the user has pressed Ctrl-C, and the kernel
   ends without a result. Add the kernel to `LONG` in `tests/test_kernel_interrupts.py`.
8. Plant an error into the new code: an entry in `ERRORS` of `tools/kernel_checks.py`. The
   program changes one text in one C file and runs the tests with the module that comes out.
   One of them has to fail.
9. If the kernel uses a function of the C library, it calls the pointer to it that `powers.c`
   holds, and its entry in `_WITH_FUNCTIONS` of `src/uncertis/core/kernels.py` names the function.
   Where Python has another one, the kernel is left out then. The same holds for lengths, sums as
   the built-in `sum` forms them, squares, random numbers and the rests of products by `fma`; the
   tables are beside that one. `tests/test_kernels.py` reads the C files and finds an entry that is
   missing, and so does `python tools/kernel_checks.py functions`. A function that runs several
   kernels at once asks `kernel_answers` for each of them.
10. Ask for an attribute or a method with `attribute` or `call_method` of `kernels.c`. They take the
    one string that Python has for a name. With a new string at every call the cache of Python for the
    attributes of types fills up with entries that nobody finds again.
