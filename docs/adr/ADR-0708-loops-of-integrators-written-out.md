# ADR-0708: The integrator with event detection writes its loop for the problem

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0699, ADR-0700

## Context

`integrate_to_event` is the integrator of the studies in which one simulation is run thousands
of times. After ADR-0699 a step with the method of Euler and four states takes 2.7 microseconds.
The functions of the user need 0.4 of them and the arithmetic about 0.6. The rest are calls
of small functions, loops over three or four components and lists that live for one step.

In a profile of all examples this loop was the largest single item that was left.

## Decision

1. **One function for one kind of problem.** The loop over the steps is written as text for one
   method, one length of the state and one number of samples inside of a step, and translated
   once. Every component of a vector has a name of its own. States with more than 16
   components and more than eight samples use lists and a loop over them; the text comes from the
   same place, so there are no two versions of the formulas.
2. **The same operations in the same order** [EQ-NUM-ODE-001], [EQ-NUM-ODE-002]. The functions of
   the user get the same arguments in the same order, and every error is raised at the same place
   with the same message.
3. **What the functions of the user return is copied at once.** The older loop kept the object
   that the right-hand side returned. A right-hand side that writes into the same list every
   time changed older slopes with it, and nobody noticed: the classical method of order four had
   an error of `2.6e-5` instead of `1.3e-10` for an oscillator. Now both are the same.
4. **The state may be changed.** A right-hand side that limits a speed in the state it was given
   still has the effect that it had: the loop reads the state again after the call.

## Alternatives

- **A compiled loop that calls the functions of the user.** It would save about one more
  microsecond per step. But a kernel must be able to step aside (ADR-0701), and it cannot take
  back the calls that it has made. The checked mode would call every function twice, which
  changes functions that count or draw random numbers.
- **Compiled vector operations.** A call from Python into a kernel takes 80 ns. For four
  components that is as long as the operation itself in written-out Python.

## Consequences

Microseconds per step, four states, three samples per step, including 0.4 to 0.8 for the functions
of the user:

| Method | Before ADR-0699 | After it | Now | Python 3.11: before | now |
|---|---:|---:|---:|---:|---:|
| Euler | 5.7 | 2.7 | 1.4 | 7.7 | 1.7 |
| Heun | 6.5 | 3.2 | 1.8 | 8.7 | 2.1 |
| Runge-Kutta | 8.2 | 4.1 | 2.4 | 10.8 | 2.9 |

- The first run of one kind takes 0.8 ms longer, 2 to 3 ms with sixteen states.
- 24,000 random problems with all methods, one to 17 states and up to nine samples gave the bits
  and the errors of the version before ADR-0699 (`tools/same_results.py --only ode/`).
- `integrate_fixed_step` copies the slopes as well. Its loop also serves variables that carry
  derivatives and stays as it is, apart from a faster look for infinite numbers.
