# ADR-0747: Densities with walls keep their record

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0715, ADR-0734

## Context

A log density often returns minus infinity outside of its support: `if x[0] <= 0.0: return -math.inf`. There it has a value but no gradient, and such a point had no record for the gradient. The function was
recorded again at every one of these points, and the result was thrown away. Samplers with gradients visit them often, because a law with a wall usually has much mass near it. For an exponential number beside one between
zero and one, 43 percent of the evaluations of the Hamiltonian sampler lie outside, and it made 9,000 draws per second. For a normal law it makes 370,000.

## Decision

1. **A path that ends in an infinite value is kept like any other.** Its record has values and no derivatives. The compiled module fills their places with NaN, and nobody sees them: `value_and_gradient` returns `None` for the gradient as
   before.
2. **A recorded function inside of another one** has no derivative there either. The outer function records its own path from the operations of the inner one.
3. **The loops of the samplers** in compiled code take minus infinity from the record. Such a point counts as an evaluation of the density and not as one of the gradient, as in Python.

## Evidence

Shortest times for 20 chains with 100 draws each for the law above, measured in turn on CPython 3.13:

| Sampler | Before | Now | Gain | Before, no kernels | Now, no kernels |
|---|---:|---:|---:|---:|---:|
| Hamiltonian, three steps | 218 ms | 3.65 ms | 60 | 243 ms | 40 ms |
| No U-turns | 201 ms | 3.75 ms | 54 | 267 ms | 49 ms |
| Langevin | 90 ms | 2.8 ms | 32 | 105 ms | 15 ms |

- 400 random densities with walls of six kinds and four samplers have the same draws and statistics with the kernels, without them, in the checked mode, and in the code before.
- A planted error in C and three in Python are found.

## Consequences

- With `gradient="recorded"`, or if the density itself is a recorded function, the reported number of evaluations counts the calls of the function. There are fewer of them now.
