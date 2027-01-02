# ADR-0763: How far eigenvalues move

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0762

## Context

A position and a speed that nothing holds belong to an eigenvalue zero with a chain of two vectors. Computed in turned coordinates it is a pair of numbers of about `1e-8`. A search through the library for other decisions on the side of an eigenvalue gave this for 300 such systems:

- `stationary_covariance`, `solve_continuous_lyapunov` and `distance_to_instability` refuse all of them.
- In 48 of them all real parts are below zero, by rounding errors of about `1e-17`. The property `stable` of an equilibrium says yes then, and `unstable` counts one in most of the others.

A user who gets eigenvalues has no way to see which of their digits mean something. For the error of a measured matrix the same question has no answer in the library.

## Decision

1. `eigenvalues_with_errors(matrix, change=None)` returns every eigenvalue with the distance within which a change of the matrix may move it. The distance is the estimate of ADR-0762. Without a change it is that of four rounding errors.
2. An `Equilibrium` has these distances as `margins`. An eigenvalue counts as stable or unstable only if its real part is larger than its margin.

## Evidence

- For 40 turned systems both computed values lie within their distances of zero, and more than a thousandth of the distance away from it. The distances of the other eigenvalues are below `1e-9`.
- No equilibrium of 40 such systems is stable or unstable, although all real parts of some are below zero.
- One mutant is found.

## Consequences

- The distances are estimates. They can be much too large for groups of eigenvalues, and then an equilibrium is called neither stable nor unstable although it is.
- An equilibrium at a fold or a Hopf point no longer counts the eigenvalue on the axis on one side.
- Periodic orbits compare their multipliers with one as before. The errors of the integration are larger than those of the eigenvalues there, and conservative orbits have `stability_indices`.
