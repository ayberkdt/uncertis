# ADR-0719: Points that are known in advance are run together

- Status: Accepted
- Date: 2026-12-29
- Builds on: ADR-0701, ADR-0718

## Context

`ProbabilisticModel.evaluation_context(executor=...)` lets a model run in several processes or threads. Only
`evaluate_many` looked at it, and only propagation and the fits of surrogates used `evaluate_many`. All
sensitivity and reliability methods called the model for one point after the other. A Sobol' analysis of an
expensive simulator did not become faster with 32 processors, and a model with a hook for whole batches got single
points.

The time around a cheap model was a second problem. Every point became a dictionary, a read-only view of
it, a list of outcomes, a checked mapping and a row, and was counted alone. That took 3.3 microseconds for a model
that takes 0.3.

Section 9 of the [scope](../research/computing-core/README.md) sets the targets, group K.

## Decision

1. **A method draws its points first, then runs them, then calculates.** This holds for every method that knows
   several points in advance: Sobol' indices, screening, FAST, Shapley effects, kernel and rank indices, regression,
   tornado and Taylor factors; Monte Carlo, importance sampling, cross-entropy, directional simulation, systems,
   the first samples of all sequential methods; mixed propagation and the cross approximation of tensor trains.
   Random numbers are drawn in the same order as before, so all results keep their bits.
2. **`evaluate_all` equals one call of `evaluate` for each point.** It returns the outputs, or raises the error of the
   first point that fails. The functions of a model (`scalar_function`, `unit_function`,
   `standard_space_function`) are objects of the class `ModelFunction` with a method `many(points)`, and limit states
   have `physical_many` and `standard_many`.
3. **Functions of a user stay as they are.** `uncertis.core.many_points` asks a function for many values if it has a
   method `many`, and calls it once for each point otherwise. An attribute of that name that is no method does not
   count. An ordinary function is called in the order of before, and not again after an error.
4. **Derivatives by differences know their places.** Gradients, Jacobians and Hessians ask for all places that they
   are certain to need. Where a step has to be searched, the search goes on with single calls.
5. **Searches take their steps together.** Brent's method is written as a generator, `brent_search`. The
   function `brent_root` drives one; directional simulation drives those on all rays, and each round needs one
   value from every ray that is still open.
6. **Chains of subset simulation run side by side.** The random numbers of a chain do not depend on what the limit
   state returns: each step uses as many as any other. So they are drawn first, chain after chain, and then all
   chains take each step together. The adaptive samplers change their spread after some chains; the chains between two
   changes run together. Chains of sequential importance sampling draw a number only after some outcomes, and
   the particles of the moving-particle method follow each other. They stay one after the other.
7. **One loop for ordinary models.** Without an executor, a cache and a hook, a loop in C makes the mapping, calls
   the function and enters its outputs, as long as it returns a dictionary with finite floats. Anything else goes back
   to Python with the position of the point, and the loop goes on behind it. Every run gets a mapping of its own,
   since a model may keep it. The same loop exists in Python and is used without kernels.
8. **Points of a study go through one kernel.** From random numbers to correlated normal variables to quantiles, for
   all points together. Laws that it does not know, among them those of a user, are asked in Python.
9. **Completed runs are counted in blocks** of about ten milliseconds. A counter that is watched from another thread
   follows an expensive model run by run.
10. **A model that an analysis changes on its way keeps its settings.** Mixed propagation and predictions at
    conditions work with copies of a model; the cache and the executor now hold for them.

`evaluation_context` has a new option `batch`, the number of points per job. A cheap model needs larger
jobs than an expensive one.

## Evidence

Three trees were compared: the one before, this one with kernels, and this one without them. In each, 49 analyses ran on
six models, among them models with correlated inputs and models that fail at some points; 211 pairs of a
method and a model in all. Every result has the same bits and every completed analysis the same number of
runs. The same holds with four threads and jobs of three points, and with a model for whole batches.

A model that waits 5 milliseconds, eight threads, two processors:

| Analysis | Runs | One after the other | Eight threads | |
|---|---:|---:|---:|---:|
| Sobol' indices, 64 rows | 320 | 1.67 s | 0.22 s | 7.5x |
| Morris screening, 40 trajectories | 160 | 0.83 s | 0.11 s | 7.4x |
| Directional simulation, 20 rays | 422 | 2.15 s | 0.30 s | 7.1x |
| Subset simulation, 200 states for each level | 532 | 2.72 s | 0.42 s | 6.5x |
| Squared derivatives (DGSM), 20 points | 253 | 1.32 s | 0.33 s | 3.9x |

Before, all of them took the same time with and without threads. The target for Sobol' indices was 6.

One run of the beam model around its 0.4 microseconds: 3.55 microseconds before, 0.55 now (all of it, with the
model). From random numbers to six inputs: 4.19 before, 0.35 now.

## Consequences

- An analysis that ends with an error may have made other runs than before. With an executor, all runs of a request
  are made and counted; the error is that of the first point in order, as before.
- Two or more models in a system run one after the other over all points, no longer in turns.
- `ModelFunction` is a class where a closure was returned before. It can be sent to another process if the
  model can.
- For very cheap functions Brent's method in Python takes 0.1 microseconds more for each value, because a
  generator stands in between.
