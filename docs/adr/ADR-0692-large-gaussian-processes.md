# ADR-0692: Gaussian processes with thousands of points condition on near and on wider neighbours

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0054, ADR-0081

## Context

The exact method needs a table with all points. With NumPy a fit with 800 points took 48 s. Maps from tracks of a satellite, records of sensors and large sets of simulations have thousands.

## Decision

1. Every reading is predicted from some of the points before it. The result is a proper normal law, and the work grows like the number of points.
2. The order puts the farthest point next. In two dimensions it lost less than a random order in all twelve cases that were tried, by 14 to 60 %. In four dimensions there was no clear difference.
3. Three quarters of the neighbours are the nearest points, and one quarter are the nearest ones of the first tenth of the order. With noise this lowers the loss of 30 neighbours by 40 % and the excess error of predictions from 60 neighbours from 14 % to 4 %. With hardly any noise the loss grows from 0.0015 to 0.0029 nats per point.
4. The fit uses the expected information and one pass over the points per step. The slope is not biased by the number of neighbours, so 30 are enough for the fit.
5. A prediction uses 120 neighbours, because it is made once.
6. Neighbours that determine a value without noise raise an error. No number is added to the diagonal in silence.
7. The loss is measured by the likelihood with more neighbours. It is called an estimate, not a bound.

## Alternatives

- Conditioning on the function without noise: it loses less with fewer neighbours, but needs a sparse factorization with some hundred entries per row, which takes minutes in pure Python.
- Points that summarize all others: they smooth away what is shorter than their distance.
- Kernels with a finite range: they need the factorization of a sparse table as well.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code. One of them was missed: with the kernel `matern52` and noise the error of predictions is more than 1 % above that of the exact method.

## Consequences

- `uq.surrogates.gaussian_process` stays the method for some hundred points, and for kernels that are sums or products.
- A fitted process has the method `predict_with_variance` and can be used wherever a surrogate with a variance is expected.
