# ADR-0732: Operations of a record in runs of equal ones

- Status: Accepted
- Date: 2026-12-30
- Builds on: ADR-0701, ADR-0715, ADR-0721

## Context

A recorded function is a list of operations, and the compiled loop asked at each of them which one it is. For a multiplication of
two numbers this question takes longer than the answer, above all when the processor guesses the next operation wrongly. The next operation also
could not begin before the question was answered. The log density of a damped oscillation with 40 measurements needs about 500 operations
and took 1.4 microseconds, with its gradient 3.7.

Such a function does the same for every datum. So its record contains each operation 40 times, only not one after the other.

## Decision

1. **A new record is brought into another order**, in which equal operations stand together. An operation still follows those that form its operands.
   Every result keeps its operands, so it keeps its bits. The order is found once, when the record is made (`native/arrange.c`).
2. **The loop goes through runs.** It asks for the operation once in every run.
3. **What a comparison needs comes first**, and the comparison as soon as possible. A record that does not hold at a point is given up early.
4. **Functions of Python and other records stay where they are.** One of them may be protected by a comparison in front of it: the logarithm of a
   negative number is never formed if the function looks at the sign before.
5. **4,096 operations are ordered at a time**, so that the numbers in use stay in the nearest memory.

The paths of a recorded function on several points at once (ADR-0721) use the order of the record as before.

## Evidence

| Case, with kernels | Before | Now | Gain |
|---|---:|---:|---:|
| Log density with 40 data | 1.43 µs | 1.08 µs | 1.3 |
| The same with its gradient | 3.7 µs | 2.9 µs | 1.3 |
| `autodiff/recorded_value`, `autodiff/recorded_hessian` | 0.012, 0.026 ms | 0.011, 0.024 ms | 1.1 |
| `recorded/regression_gradient`, 40 gradients with 200 data | 0.72 ms | 0.68 ms | 1.1 |
| `recorded/schools_gradient`, 40 gradients | 0.069 ms | 0.068 ms | 1.0 |

The gain is that of the loop alone. A record with a few operations gains nothing, because a call from Python costs more than its operations. Where a
record consists of records of its own, as in the regression, each of them was short already.

Random records with branches, laws, sums, calls and records inside of records are compared with the functions
themselves, with and without the kernels, as before. Two planted errors are found: an operation in front of its operands, and a call in front of
the comparison that protects it.

## Alternatives

- **Code for the processor from the record.** Faster again, but it needs a compiler or an assembler for every kind of processor.
- **Pairs of operations as one**, such as a product and a sum. The question would be asked half as often at best, in a run it is asked once.

## Consequences

- A record needs more memory: 163 instead of 114 kB for the log density above with its gradient. Making it takes 6 ms as before.
- Without kernels nothing changes.
