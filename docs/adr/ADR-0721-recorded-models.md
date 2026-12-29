# ADR-0721: Models that run from a record, also if they are written with `math`

- Status: Accepted
- Date: 2026-12-29
- Builds on: ADR-0715, ADR-0718, ADR-0719, ADR-0720
- Changes points 6 and 7 of ADR-0715

## Context

After ADR-0719 and ADR-0720 the laws, the designs and the summaries of a study run in compiled code. What is left of
a cheap model is Python: a dictionary for the inputs of every point, the function, and a dictionary for
its outputs. A function can be recorded since ADR-0715, but

- a forward model takes and returns mappings of names,
- a function that calls `math.exp`, `float(x)` or `sum(...)` had no record, and most models do, and
- a record was run at one point after the other, with a call from Python for each.

## Decision

1. **`ProbabilisticModel.recorded()` returns the same model with a record.** Its `model` is a `RecordedModel`.
   The random inputs and the fixed parameters that are floats are numbers of the record. Other fixed parameters
   (a number of steps, a text, a function) are a part of it; changing them starts a new record. The parameters
   reach the function in the order in which they reach it without a record, because a function that adds all of
   them has other last digits in another order.
2. **A copy of the function is followed.** `with_admath(function)` returns a function with the same code that
   finds other functions under the names of those in `math`, and under `float` and `sum`. For floats they are
   the functions of `math`; they also take the numbers that carry derivatives or write down what happens to
   them. Functions that the function calls by their names are copied with it: from its module, from the function
   around it, from a small table, from other modules of the user. Nothing that exists is changed. The copy can
   be differentiated as well.
3. **Three new operations:** the remainder `%`, the whole quotient `//`, and the built-in `sum`, which carries its
   rounding errors along since Python 3.12.
4. **A record has to agree with the function before it is kept.** The function is called with floats at the same
   point. If the bits differ, there is no record, and a warning says so. This finds functions with random
   numbers at the first point, and functions that ask for the type of a number. The comparisons after 1, 2, 4,
   8, ... uses stay. A `sum` in the code of another package cannot be repeated and is recognized while the
   function is followed.
5. **Many points go through a record together.** 64 points take one operation after the other, so the compiler
   can use the vector instructions of the processor. A point at which a comparison comes out in another way is
   left to the next record. If no record holds, Python runs the model there and goes on behind it. Records that
   call no function of Python run without the lock of the interpreter. `RecordedFunction.many` does the same for
   any function of one vector.
6. **What a model returns stays free.** If it is not a mapping with a number for each quantity, or if the
   number is infinite or missing, the output goes the same way as before, with the same errors, counts and
   failure records.
7. **The loops around single points are shorter.** The search for a design point calls its model at 13 points for every
   step. The points and the quotients of its differences come from two small kernels.

## What it does not promise

Methods of objects run as they are; a model whose `__call__` uses `math` in another method of its class has no
record. Numbers that become an index, an integer, a text or an entry of an array of NumPy cannot be followed.
Then the model is run as before, with a warning that names the reason and the line.

A model that reads something else than its parameters is found late if this happens late: after as many
uses as there were before. So `recorded()` has to be asked for.

## Evidence

CPython 3.13, one thread. The first column is the state before this part of the work, with its kernels.

| Case | Before | Now | |
|---|---:|---:|---:|
| `studies/propagate_recorded`, 4,000 points, six inputs, three outputs | 39.9 ms | 2.41 ms | 17x |
| `studies/sobol_indices`, 4,096 runs | 36.1 ms | 2.25 ms | 16x |
| `studies/importance_sampling`, 2,000 runs | 23.5 ms | 2.23 ms | 11x |
| `studies/subset_simulation` | 10.4 ms | 1.47 ms | 7.1x |
| `studies/design_point` | 1.28 ms | 0.42 ms | 3.1x |
| A million points of the same model, all of them kept | 12.4 s, 1,452 MB | 1.1 s, 770 MB | 11x |

A run of the beam, which consists of arithmetic, takes 102 nanoseconds from its record and 190 in Python. A model of an
orbit with Kepler's equation, 74 operations with 15 sines, cosines, roots and powers among them, takes 0.55 instead
of 2.6 microseconds; most of what is left belongs to these functions. A single call of `evaluate` is slower with
a record: 4.3 instead of 2.3 microseconds.

The 211 pairs of a method and a model of ADR-0719 were run with recorded models, with kernels, without them and in the
checked mode. Results, counts and errors are the same. The functions of the models were called 1,959 times instead of
239,868.

The tests compare random functions with branches at many points, all functions of `math` at special numbers,
remainders and sums at the ends of the range, models of all kinds, and what a call may do meanwhile: end with an
error, change the list of the points, be interrupted, run out of memory at every place. 15 errors planted in the
C files and five in Python are all found.

## Alternatives

- **Exchange the names in the module of the user while it runs.** No copies, and methods would take part. But
  other threads would see the changed module, and `type(x) is float` would be false for them.
- **Teach the functions of `math` the new numbers.** They accept what has a method `__float__`, and then the
  number is no longer followed.
- **Record every model without asking.** See above.
- **Copies of classes and objects.** A copy of an object may run code of the user (`__init_subclass__`, `__del__`), and
  comparisons of identity change. The warning tells what to do instead: a function in the place of the method.

## Consequences

- A function with random numbers has no record any more, and no `RecordingError` at its second call. It
  is called as it is.
- A record needs one more call of the function for each path.
- A function that adds with `sum` in the code of an installed package had a record with other last digits, as its
  documentation said. It has none now.
- `uncertis.numerics.with_admath` lets `gradient` and `reverse_gradient` differentiate a function that is written with
  `math`.
