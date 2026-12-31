# ADR-0755: Growth of exponentials and powers

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0645, ADR-0752

## Context

`transient_growth` and `power_growth` return bounds from both sides for the largest norm of `exp(t A)` and of `A^k`. A comparison with ball arithmetic found three faults:

- The allowance for rounding errors was a small multiple of the result. For matrices far from normal the errors grow with the square of the norms. For 13 of 299 matrices the largest power was not between the bounds, and for 2 of 272 the largest exponential. The same happened for the matrix of `(x - 0.9)^6`. The bounds were wrong from the tenth digit on, and in the worst case from the fifth.
- The time was walked in steps that belong to the fastest growth. With a fast start and a slow decay this takes too many steps: 28 of 300 matrices were refused, and 9 of 12 small matrices of whole numbers.
- Between two times the norm was bounded by the growth rate alone. Half of the calls needed the norm at more than 300 times, and one in ten at more than 5,900.

## Decision

1. **Doubled times.** The norms after 1, 2, 4, 8, ... steps come first. The intervals between them are covered from the shortest times to the longest ones, so that the growth during a short time is already known.
2. **Second derivatives.** Between two times the norm differs from a straight line by at most `h^2/8` times the second derivative, which is bounded by the fourth one in the same way. Powers obey the same rule with differences.
3. **Rounding errors.** A computed matrix belongs to some `A + E`. The effect of `E` is an integral over products of two norms, which are known. The size of `E` is an estimate, `8 n u |A|` for `n` rows, so the bounds are still not proved in the strict sense.
4. **A refusal.** If `E` can move an eigenvalue across the limit, there are no bounds. The function raises `ArithmeticError` and says why.
5. A matrix is formed as a product of two others only as long as the errors of the products stay below this estimate. Otherwise it is computed directly.

## Evidence

- 1,097 largest exponentials and 793 largest powers of ten kinds of matrices, against 400 bits: all lie between their bounds. No exponential was refused. Six matrices of the powers were, because rounding errors hide whether they decay.
- For 19,000 computed matrices with their first, second and fourth products with `A` the errors were at most 0.4 of the estimate.
- Tests use matrices of whole numbers, whose exponentials and powers follow from fractions. Six mutants are found.
- The same 300 matrices take 1.9 seconds instead of 90 for the exponentials, and 3.3 instead of 10.6 for the powers.

## Consequences

- The bounds of `power_growth` are wider for matrices far from normal, `1e-5` instead of `1e-10` in relative terms for the example above. The narrow ones did not contain the result.
- Powers that decay within some steps take about 1 ms instead of 0.4.
- `kreiss_constant` uses the same upper bound.
