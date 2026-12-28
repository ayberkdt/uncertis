# ADR-0709: What a function of the user returns is copied before it is kept

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0703, ADR-0708

## Context

A function can write its result into the same list at every call. Programs for small computers
do it, and so does Python code that was written with memory in mind:

```python
rates = [0.0, 0.0]

def pendulum(t, y):
    rates[0], rates[1] = y[1], -math.sin(y[0])
    return rates
```

This is a correct function: after every call the list holds the right numbers. But a library that
asks for four slopes, keeps the four lists and combines them afterwards has four times the last
slope. The integrators did that. Their results were finite and plausible. For an oscillator the
error of the method of order four was 200,000 times as large as it should be.

This was found by accident (ADR-0708), so the whole library was searched, in two ways:

- All 1,959 public functions and classes that take a function were wrapped, so that every function
  that comes in from outside returns one list for all its results. Then 546 files with tests
  were run. A control with new lists shows which failures belong to the wrapping.
- The syntax trees of all modules were searched for results of a parameter that are stored,
  collected in a list or named side by side.

## Decision

1. **A result that outlives the next call is a copy.** Where the library checks and converts a
   result anyway, it already is one. Elsewhere `core._keeping.kept` copies lists, dictionaries and
   arrays with everything in them. All other objects stay as they are.
2. **The places that were wrong:**

   | Where | What happened with one list |
   |---|---|
   | `integrate_fixed_step`, `integrate_to_event`, `runge_kutta_step` | the slopes of a step were the same |
   | `magnus_propagator` | the matrices at two or three times were the same |
   | `run_blocks`, `run_named_tasks`, `merge_tree` | all blocks had the result of the last one |
   | `batch_from_pointwise`, `run_procedure` | all points had the output of the last one |
   | `ScenarioProvider`, `streaming_objective`, `solve_chance_constrained` | all scenarios were the last one |
   | `koopman_operator` | all states went to the image of the last one |
   | `nonlinear_lis` | the Jacobians at all points were the same |
   | choice of parameters in `dynamics.reduction` | the systems of all parameters were the same |
   | `SimplexMesh.mapped`, `TriangleSurface.grid` and `refined` | all points were the same; the mesh was refused |

   Only the last row ended with an error. All others returned wrong numbers.
3. **The other direction.** A function may also keep the list that it was given. The same tests were
   run with functions that remember their arguments, to see whether the library changes a list
   after it has handed it over. Two places did, `integrate_gauss` and `monotonicity_violations`.
   They hand over a copy now.
4. **A permanent test.** `tests/test_results_are_copied.py` calls these places with both kinds of
   functions and compares every bit; `tests/test_ode_event_loop.py` does it for the integrators.

## Consequences

- No result changes for a function that returns a new list or a tuple at every call.
- Copying a list of a few floats takes 0.4 microseconds.
- Objects of the user's own types are not copied. A sampler that changes one object of its own
  class and returns it again still has to copy it itself.
