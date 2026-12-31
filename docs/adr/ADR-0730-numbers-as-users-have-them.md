# ADR-0730: Kernels for arrays, numbers of NumPy and whole numbers

- Status: Accepted
- Date: 2026-12-30
- Builds on: ADR-0701, ADR-0702, ADR-0706, ADR-0718

## Context

A kernel looks at tuples and lists of floats of Python. Everything else goes to the Python function. That was the
safe choice of ADR-0701, but it is not what users have:

- Measurements come in arrays of NumPy. With an array every kernel stepped aside, and the Python function then calculated with
  numbers of NumPy, which is slower than with floats. A linear system with 30 unknowns took 4.3 ms with the kernels as well as without
  them, and 0.08 ms with tuples of floats.
- One whole number in a list had the same effect.
- Small types changed results. A product of two numbers with 32 bits is rounded to 32 bits, a product of whole numbers of NumPy can
  overflow with nothing but a warning.
- A matrix without a Cholesky factor is an error, and errors belonged to Python. A search for the parameters of a Gaussian process
  meets such matrices often, and each of them was factored twice.

## Decision

1. **A kernel still looks at floats first.** If it steps aside, its wrapper looks for other numbers, reads them as floats and
   asks once more. Whoever passes floats pays nothing.
2. **Other numbers are** arrays of NumPy with floats of up to 64 bits or with whole numbers, arrays of the module `array`, and the
   numbers of NumPy and whole numbers in tuples and lists. The type has to be exactly `numpy.ndarray`: masked arrays, `numpy.matrix`,
   truth values, decimal numbers, fractions and arrays of other packages are left to the Python function. The module reads
   arrays through the buffer protocol. It needs NumPy neither for the build nor at run time.
3. **The Python functions read them by the same rule**, in `core._plain`. The table of the kernels says for every argument whether, and how,
   the function reads it: at once, or only if its first number is no float.
4. **A kernel that knows why there is no result says so.** It returns `REFUSED`, and the wrapper raises the error that the function was decorated
   with: a matrix without a factor, a singular matrix. The checked mode runs the function and compares type and text of the
   error.

## What changed for the results

Results are floats of Python now where they were numbers of NumPy before. For arrays with 64 bits the values are the same in every bit. For smaller
types they are the results of calculations with 64 bits, not with 32. `lu_solve` and `matmul` with whole numbers of NumPy cannot
overflow any more.

## Evidence

| Case, with kernels | Before | Now | Gain | Target |
|---|---:|---:|---:|---:|
| `input/array_solve_30` | 4.33 ms | 0.085 ms | 51 | 40 |
| `input/array_eigen_20` | 5.93 ms | 0.098 ms | 60 | 30 |
| `input/array_transform_4096` | 1.38 ms | 0.050 ms | 28 | 10 |
| `input/whole_numbers` | 1.61 ms | 0.094 ms | 17 | 8 |
| `input/smooth_process_fit` | 286 ms | 23.6 ms | 12 | 8 |

Without kernels a system takes 1.8 ms instead of 3.4 and a transform 2.2 instead of 2.5; the other three take as long as before, within
the scatter of this machine. The digests are the same.

`tests/test_numbers_of_users.py` calls every kernel that reads other numbers with 80 sets of arguments as arrays, as numbers of NumPy, as whole
numbers and as mixtures, in all three modes, and compares bits, types and errors. The public functions are compared with
themselves on floats. Eight errors were planted into the new C code and three into the Python code; the tests find all of them.

## Consequences

- With arrays, a function with a kernel takes 1.0 to 1.5 times as long as with floats.
- Without kernels the smallest calls take longer, because the types are looked at first: scalar products of three to six numbers 7 to 8 percent, and solutions with three unknowns 9 to 10 percent.
- A new kernel needs one more entry in its line of the table. If the entry is missing, arrays go to Python as before.
