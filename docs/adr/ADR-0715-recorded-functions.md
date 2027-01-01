# ADR-0715: Functions of the user, recorded once and repeated without Python

- Status: Accepted
- Date: 2026-12-28
- Builds on: ADR-0069, ADR-0090, ADR-0619, ADR-0700, ADR-0701
- Points 6 and 7 were changed by ADR-0721, point 7 also by a correction on 2026-12-30, point 3 by ADR-0734

## Context

A log density, a right-hand side and a residual are functions of the user. The compiled kernels did
nothing for them. A gradient of the log density of eight schools took 140 microseconds, and nearly all
of it went into Python objects: one for each number and one for each operation.

The library could already record a function: `trace_program` gives a `Program` that can be differentiated,
expanded in a series and evaluated on intervals. But a program must not branch, it simplifies and so
changes last digits, and the laws of `stats.distributions` cannot be traced. A log density usually has a
branch, a law, or both.

## Decision

1. **`recorded(function, shape)` returns a function with the same bits.** The first call runs the
   function with numbers that write down what happens to them. Later calls repeat the operations, in
   compiled code or with one generated Python function ([EQ-AD-REPLAY-001]).
2. **A comparison is a condition of the record.** If it comes out in another way at another point, the
   function is run again, and the new path is kept beside the old one, up to 64 of them.
3. **The gradient is a record too.** The reverse mode runs on numbers that are followed, so its sweep is
   written down as well. `value_and_gradient` has the bits of `reverse_value_and_gradient`. The new
   option `"recorded"` of `GradientEvaluator` reaches everything that takes gradients: samplers,
   variational inference, mode search, `ppl.sample`. It waits for ten gradients before it records,
   because that costs as much.
4. **A recorded function may contain others.** The part with a comparison for every datum is recorded by
   itself and has two paths then, whatever the number of data.
5. **The loops over fixed steps** of `integrate_fixed_step` and `integrate_to_event` run in compiled code if
   their functions are recorded. In front of a step that Python has to look at they stop, and go on
   behind it. Without kernels the function itself is called.
6. **What cannot be written down is called as before**, with a warning that names the reason and the
   line: `float()`, functions of `math`, `%`, an index, text.
7. **The record is compared with the function** at its 1st, 2nd, 4th, 8th ... use. If the bits differ,
   `RecordingError` says that the function depends on something else than its arguments. Uses inside of a
   compiled loop count. Whenever a record is compared, the records inside of it are compared as well. Until
   2026-12-30 this was missing in compiled code: in 4,096 uses of a record its own function was called 14 times and
   a recorded function inside of it 6 times. If memory is missing while the function runs for a comparison,
   the `MemoryError` goes on to the caller. Until 2027-01-01 it was reported as another number.
8. **The laws take part.** Their checks are comparisons of the record. Where a law computes its value with
   a formula for floats only, the call itself is written down (`core/_followed.py`).

## What it does not promise

A function that changes its mind after the last comparison is found late: after as many uses as there
were before. For that reason `"auto"` and `"auto-reverse"` still mean the reverse mode, and
`"recorded"` has to be chosen.

## Evidence

Python 3.13; the times are those of `benchmarks/computing_core.py`:

| Case | Before | Now, kernels | | Before, no kernels | Now, no kernels | |
|---|---:|---:|---:|---:|---:|---:|
| 40 gradients of a regression with 200 data | 77.1 ms | 0.91 ms | 85x | 75.6 ms | 10.4 ms | 7.3x |
| 40 gradients of the density of eight schools | 5.57 ms | 0.093 ms | 60x | 5.69 ms | 0.28 ms | 21x |
| Two chains from it with 100 + 100 transitions | 713 ms | 102 ms | 7.0x | 709 ms | 135 ms | 5.3x |
| 500 steps of a method of the order four, four states | 2.96 ms | 0.28 ms | 11x | 2.79 ms | 2.91 ms | 0.96x |
| A fall with drag until the ground | 3.95 ms | 0.31 ms | 13x | 3.97 ms | 4.01 ms | 0.99x |

With kernels a call of a recorded function takes about 0.15 microseconds and the time of its operations,
without them one microsecond. A right-hand side of a few operations is not worth a record then, so the
integrators call the function itself if there are no kernels.

`tests/test_recorded_functions.py` compares random functions with branches, 22 laws, samplers and
integrators, with and without the kernels, with the functions themselves and with the reverse mode. 21
planted errors, 11 in the C file and 10 in Python, are all found.

## Alternatives

- **Translate the source text of the function.** It would see all branches at once, but only for the part
  of Python that the translator knows, and not through the functions that the function calls.
- **A compiler at run time** (Numba, LLVM). A large dependency, and other last digits.
- **C code from the record**, compiled on the machine of the user. Faster by a small factor, but it needs a
  compiler there, and a new path would wait for it.
- **Records for everybody, without asking.** See above.

## Consequences

- Counters inside of a function stand still while a record is used. A sampler with the option
  `"recorded"` reports fewer calls of the log density.
- `integrate_to_event` and `integrate_fixed_step` are divided into pieces that can start at any step.
