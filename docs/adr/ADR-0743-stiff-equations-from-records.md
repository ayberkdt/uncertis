# ADR-0743: Steps of stiff equations from records

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0686, ADR-0715, ADR-0716, ADR-0742

## Context

The kernels of ADR-0716 solve the linear systems of an implicit step and do one round of the iteration for its stages. Everything between them ran in Python: the calls of the right-hand side, the
tests of the iteration, the estimate of the error, and the choice of the next step. Robertson's reaction with 256 steps took 8 ms, also if the right-hand side was a recorded function.

## Decision

1. **The derivative is recorded as well.** Its entries are a function of the time and the state that only uses arithmetic ([ADR-0742](ADR-0742-entries-that-appear-later.md)). So a system whose right-hand side is
   recorded has both functions in compiled code.
2. **A loop in `native/stiff.c` makes whole steps.** It has the matrices of the elimination, the factors and the stages in arrays and does exactly what `_Walker.tried` does in Python, with the same bits. It
   returns the steps, the place behind them, and all counts.
3. **The loop stops in front of a step that it cannot make**, and the numbers are those before this step. This happens for a new path of a function, for numbers above 2⁵⁰⁰, and for steps that become too short. Python makes this
   step and hands over again.
4. **What looks at a solution from outside stays in Python.** With events the loop returns after every step. With constraints it returns after every new derivative, because Python tests whether the constraints still
   determine their unknowns.
5. The elimination and one round of the iteration work on arrays. The kernels for them, which Python calls for functions without a record, convert their arguments and use the same code.
6. In the checked mode Python repeats all steps of the loop and compares them.

## Evidence

| Case | Before | Now | Gain | Before, no kernels | Now, no kernels |
|---|---:|---:|---:|---:|---:|
| `ode/stiff_recorded` (Robertson's reaction) | 9.38 ms | 0.517 ms | 18 | 24.6 ms | 24.8 ms |
| `ode/stiff_reactions` (20 unknowns with a band) | 14.6 ms | 1.07 ms | 14 | 33.8 ms | 28.5 ms |
| `ode/stiff` (the reaction without a record) | 8.40 ms | 8.47 ms | 1.0 | 19.7 ms | 19.2 ms |

- 3,400 random systems have the same bits with the kernels, without them, and in the checked mode: with and without a mass matrix, with constraints, events, stops, limits of the steps, branches, backwards in time,
  and with functions that end in finite time. 1,500 of them were compared with the code before this change.
- The loop can be stopped with Ctrl-C and leaves no memory behind. Six threads can use the same recorded function while its paths grow.
- 1,400 spoiled arguments of the loop are refused or passed on.
- Seventeen planted errors in C and seven in Python are found.

## Consequences

- A right-hand side gets the gain only with `recorded(rates, (None, n))`, and only if its derivative comes from dual numbers. With `jacobian=`, with `parameters`, and in the strict mode for kinks the steps are made in Python.
- Mutants of the Python code around a compiled loop need the kernels. `tools/mutation_check.py` has a field for this and leaves them out where there is no compiled module.
