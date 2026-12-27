# ADR-0690: Several goals are judged by one volume, and rough functions by the order of their values

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0689

## Context

All minimizers had one goal, and nearly all of them used derivatives. Compromises were made by weights that nobody can choose in advance. Simulations with noise or branches had only a simplex search and simulated annealing.

## Decision

1. `front` and `dominated_volume` work for numbers of any kind. For fractions they are exact, which makes them testable.
2. `minimize_goals` keeps a population and removes the member whose loss costs the smallest volume. No weights and no distances have to be chosen.
3. Limits are functions that must not be positive. As long as members violate them, the worst of these goes first; every limit is measured in units of its largest violation, so units do not matter. If no design within the limits is found, an error is raised, and its text does not claim that none exists.
4. `evolve` is the evolution strategy that adapts its covariance, with weights for the bad points too. The root of the covariance is triangular, which is cheaper than eigenvectors and works as well.
5. Points outside of the bounds are judged at the border with a penalty that grows with the distance. Without it the cloud walked away, and up to nine of 15 searches failed when one unknown was at a border.
6. Neither of the two proves anything. The guide says how to check them with other seeds.

## Alternatives

- Weighted sums of the goals: they miss all parts of a front that are bent inwards.
- A front from repeated constrained problems: better for smooth functions with derivatives, and possible with the solvers of the library.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- With 60 designs a new one costs 0.05 ms for two goals and 0.2 ms for three. One sweep gives the volumes of all members at once; the first version computed them one by one and took 25 times as long for three goals.
- On a problem with a hundred wrong fronts the population reached between 88 and 99 % of the volume.
