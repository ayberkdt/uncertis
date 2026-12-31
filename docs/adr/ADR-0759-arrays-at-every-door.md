# ADR-0759: Arrays of NumPy at every public function

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0730

## Context

Measurements live in arrays of NumPy, and a model that a user writes with NumPy returns an array. ADR-0730 let arrays into the kernels and into the functions around them. Nobody had looked at the other functions.

A screen ran the test files and called every public function a second time, with an array in the place of a tuple or a list. 2,567 functions have vectors or matrices among their arguments, and 236 of them refused an array. `matrix_exponential`, `conjugate_gradient`, `gmres`, the gradients of automatic differentiation, two samplers and most fits of calibrations were among them. Models that return an array were refused as well: `jacobian`, `propagate_gum` and `propagate_samples` wanted a list.

There were three reasons. An array is no `Sequence` for Python. It has no truth value, so `if not x` fails. And some functions tell a number from a list by its type and took the array for a number.

No function returned a wrong result for an array. All of them raised an error.

## Decision

1. The checks of the arguments read an array first, with `plain` of `core._plain`. What comes after it is as before, so the messages for wrong arguments are the same. Results of functions of the user are read in the same way.
2. `plain` reads arrays of complex numbers and of objects too. If a model multiplies an array with numbers that carry a derivative, NumPy returns an array of objects.
3. `nested` reads arrays at any level of nested lists. Groups of different sizes are often a list of arrays.
4. Arrays of truth values, texts and numbers with more than 64 bits, and masked arrays, are not read, as in ADR-0730.
5. `tools/array_screen.py` is the screen. It is not part of the usual tests, because it repeats long calls.

## Evidence

- The screen runs without a refusal now, apart from results that a test builds by hand from arrays.
- `tests/test_arrays_everywhere.py` repeats the stored calls of the functions that refused, with every argument as an array, and compares all bits. Functions of the user that return arrays are tested with derivatives, solvers, samplers, fits and uncertainties.

## Consequences

- Reading takes 0.1 microseconds for an argument that is no array.
- The annotations still say `Sequence[float]`, because NumPy is not required. A type checker complains about an array.
- A frozen class that kept an array until now keeps a tuple.
