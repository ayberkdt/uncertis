# ADR-0728: Python 3.15

- Status: Accepted
- Date: 2026-12-30
- Builds on: ADR-0715, ADR-0717, ADR-0721

## Context

The library was tested with a beta of Python 3.15, and with the kernels only. Python 3.15.3 is the current version now.

The whole test suite without the module showed one difference. The module `math` of Python 3.15 has five new
functions: `fmax`, `fmin`, `isnormal`, `issubnormal` and `signbit`. A function of the user that calls one of
them could be recorded and differentiated only if the library knows them: each asks for a float, and a number
that is followed does not become one. The function would have run without a record, with a warning.

## Decision

1. **Python 3.11 to 3.15 are supported.** The tests, the examples and the kernels run on 3.15 in the continuous
   integration, the kernels also without the global lock (3.15t), and there are wheels for both.
2. **The five functions have rules**, as the others of `math` have. In a record `fmax` and `fmin` are calls of the
   functions themselves, so the bits stay the same. A derivative goes through the number that is returned, and NaN counts as
   missing. The three tests consist of comparisons, and a record takes note of their outcome like
   that of every `if`.
3. **The library itself does not use them**, because 3.11 is the oldest version that it supports.

## Evidence

| Check on Python 3.15.3 | Result |
|---|---|
| The whole test suite without the module, 1,055 test files | passed, except for the test that asked for the rules of decision 2 |
| The tests of the kernels and all benchmark cases, with the global lock and without it | passed, the digests are those of Python 3.13, nothing is left to Python |
| The five functions at 22 special numbers (`tests/test_substitution.py`), called directly, as a copy and as a record | the same bits and errors |

`tests/test_substitution.py` compares the names in `math` with the known ones, so a function that a later version
adds fails there.

## Consequences

- `with_admath`, `recorded` and `model.recorded()` accept functions that use the new names.
- The file with the signatures of the public interface is the same on Python 3.11 to 3.15.
