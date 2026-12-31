# ADR-0758: Results without a digit

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0750, ADR-0752

## Context

`[[d - 1, d], [-d, -d - 1]]` has the double eigenvalue -1 and the exponential `exp(-1) (I + d N)`. A rounding error of its entries moves the eigenvalues by about `d u^(1/2)`. For `d = 10^9` this is more than ten, and the exponential of the rounded matrix has nothing in common with the exact one.

`matrix_exponential` and whole powers returned such numbers without a warning. For random nilpotent matrices of whole numbers, whose exponentials are known exactly, the share of results with an error above 0.3 was zero for entries up to 10,000, 16 percent for a million and more than half for a hundred million.

The estimate of the loss in the squares does not find these cases. It says that the usual way loses digits, and then the triangular form is used. This form is right for most of these matrices, but it cannot be better than its own rounding errors.

## Decision

1. If the triangular form is used, the result is formed twice, the second time for a matrix that differs by 16 times its rounding errors. If both have no digit in common, `ArithmeticError` is raised. The factor is needed because a single rounding error can leave the triangular form as it is.
2. Changes below `2^-26` are accepted. The unit matrix is the exponential for the time zero and the measure for this: after a long time nothing is left of a stable state, and how little is left does not matter.
3. `transient_growth` and `power_growth` do not use the check. They estimate rounding errors themselves (ADR-0755).

## Evidence

- Nilpotent matrices of whole numbers with entries around a million: of 95 results with an error above 0.1 the check refuses 84. It also refuses 41 of 300 better ones, which were right by luck. For a hundred million 147 of 149 are refused.
- For 600 powers of four kinds of matrices no result with an error above 0.3 is left. Three are refused.
- Four mutants are found.

## Consequences

- An exponential or a power of a matrix far from normal takes twice as long, 0.08 instead of 0.03 ms for two rows. Other matrices are not affected.
- A few results that were right for exact input are refused. `matrix_exponential(exact=True)` returns them for nilpotent matrices.
