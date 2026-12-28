# ADR-0714: The loop over the Taylor steps in compiled code

- Status: Accepted
- Date: 2026-12-28
- Builds on: ADR-0619, ADR-0701, ADR-0713

## Context

`TaylorFlow` computes the coefficients of a step in compiled code since ADR-0701. The rest stayed in
Python: the choice of the step, the polynomials at its end, the compensated sums. That was two thirds
of the time. Systems whose right-hand side contains the time had no compiled recurrences at all,
because their coefficients began with the integers 1 and 0.

A Monte Carlo study integrates many initial states. `integrate_ensemble` does that with NumPy arrays. It
needs about 100 ms before the number of trajectories matters, and its sums are not those of
`integrate`, so the last digits differ.

## Decision

1. **One solution, one call.** `integrate` hands the whole loop to the kernel. It performs the operations
   of `TaylorFlow.steps` in their order and returns the same bits: times, polynomials, final state,
   derivatives. At a singular point, at a number that is not finite, and at a function that fails it
   gives up, and the loop in Python runs from the start and reports what is wrong.
2. **Many initial states.** `TaylorFlow.final_states(starts, duration)` is `integrate` for many starts, with
   the same bits and the same errors, and without NumPy. Four solutions run side by side in the vector
   registers. Each has its own time, its own steps and, if wanted, its own parameters. When one is
   finished, the next start takes its place. A start that the kernel gives up does not disturb the
   others.
3. **Threads.** The kernel does not hold the lock of the interpreter, so `workers=2` uses two cores. The
   number of workers changes no bit.
4. **The recurrences are written once.** `native/recurrence.h` is compiled for one number and for four.
   Both versions perform the same operations.
5. **The time is a float** in a series of floats: `t, 1.0, 0.0, ...`. Intervals and exact numbers keep the
   integers. From Python 3.12 on this can change the last digit of a time-dependent solution, because
   the built-in `sum` adds an integer without a correction.
6. **Threads may share a flow.** The recurrences in Python kept the coefficients of the run in progress
   in one place. Two threads that integrated with the same `TaylorFlow` mixed them up: an `IndexError`,
   or numbers of the other solution without any sign. Now every thread borrows recurrences of its
   own.

## Evidence

Python 3.13, two cores of a Xeon at 2.1 GHz, smallest of several runs, three-body problem over 30 steps of
order 20:

| | Without kernels | Kernels before | Now |
|---|---:|---:|---:|
| final state | 6.2 ms | 0.53 ms | 0.17 ms |
| with the polynomials of all steps | 6.4 ms | 0.58 ms | 0.20 ms |
| with the derivative by the initial state | 34.7 ms | 2.9 ms | 1.3 ms |
| a forced oscillator (contains the time) | 2.2 ms | 2.2 ms | 0.06 ms |
| 1,000 initial states, one worker | 6,539 ms | 563 ms | 55 ms |
| 1,000 initial states, two workers | – | – | 32 ms |

`integrate_ensemble` takes 105 ms for 10 of these states and 240 ms for 1,000, with or without the
kernels. Without them it is the faster way from some 15 states on.

`tests/test_kernel_flow.py` compares random systems with parameters, time, tangents, both
directions, and every number of starts from 0 to 9 with the loop in Python. Every benchmark case of the
library was also run in four threads at the same time, with and without kernels, and gave the
bits of a single run.

## Alternatives

- **The kernel inside of `integrate_ensemble`.** Its results would then depend on whether the kernels are
  installed. Its sums and its powers are those of NumPy, and changing them would make it slower for
  everybody without the kernels. It also returns derivatives, takes one duration for each trajectory and
  goes on after a singular one, which `final_states` does not.
- **One step size for all lanes.** Simpler, but the result of a solution would depend on its neighbours.
- **A longer vector.** Four doubles need eight operations for each term of a sum, and the two
  units of the processor take four cycles for them, as long as one addition has to wait for the one
  before. Eight doubles would double both.

## Consequences

- `steps` remains a loop in Python: the caller may change a step before it is taken.
- `TaylorFlow.steps` checks its arguments when it is called and not at the first step.
- Section crossings gain only through the coefficients.
- The functions of the module are hidden from other libraries. A function that is not hidden can be replaced
  when a program starts, so a compiler does not write it into its callers. When the loop over the steps
  and the recorded programs began to share a function, an evaluation of 178 operations took 18.9 instead of
  15.5 microseconds. It takes 14.4 now.
