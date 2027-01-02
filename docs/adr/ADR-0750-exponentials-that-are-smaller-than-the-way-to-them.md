# ADR-0750: Exponentials that are smaller than the way to them

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0562, ADR-0736, ADR-0737

## Context

`matrix_exponential` divides a matrix by a power of two, sums a Taylor polynomial and squares the result. The docstring said that squares can amplify rounding errors of matrices far from normal ones. It did not say how much, and nothing in
the result showed it:

- `exp([[999998, 1000000], [-1000000, -1000002]])` has the first entry 135,335. The function returned 257,626. `expm` of SciPy 1.18.1 returns 8,167.
- The errors of 9,962 random matrices of ten kinds with two to five rows, norms from 1 to 100,000 and the largest real part zero were compared with ball arithmetic. The unit is what a relative error of `n 2^-53` in the matrix changes.
  726 errors were above 100 units, up to `1e66`. For 65 matrices the result was wrong by more than ten percent, although rounding the matrix changes it by less than 0.1 percent.
- Some results out of range raised `ValueError: -inf + inf in fsum` instead of the documented `OverflowError`.
- The library had three private copies of the same method, with the same fault.

## Decision

1. **The sizes of the squares tell what they lose.** The product of `r(X)^2 / r(X^2)`, with the root mean square `r` of the singular values, is one for normal matrices and counts the digits that cancel otherwise (EQ-LINALG-LTI-001).
2. **Above `2^16` a triangular form is squared** instead of the matrix (EQ-LINALG-LTI-004). There the diagonal shows how everything falls, and nothing has to cancel.
3. **The matrix is balanced first**, so that units do not count as losses and fewer squares are needed.
4. The polynomial has the degree 19 instead of 18 and is summed in powers of `X^4`, with 7 products instead of 17.
5. The lifted predictor and the sensor of second order use the public function. The third copy, in the latent force models, belongs to a calculation that changes with ADR-0751.

**Not done.** It is known that the diagonal of a squared triangle can be replaced by the exponentials of the eigenvalues after every square. Here the largest error was 2.4 units with and without it, so it is left out.

## Evidence

- The same 9,962 matrices: the largest error is 15.5 units, and no result is wrong by more than rounding the matrix explains. The triangular form alone stays below 8 units, the squares alone reach `1e66`.
- 884 of them need the triangular form, mostly matrices far from normal, companion matrices of polynomials and equal eigenvalues. Of 2,000 oscillators and matrices with mixed units 6 need it.
- Tests with whole numbers of 500 digits, blocks of Jordan with up to 24 rows, triangles with couplings of `1e8`, and the loss from a formula. Six mutants and three errors planted into the kernel are found.

| Rows | Before | Now | Before, no kernels | Now, no kernels |
|---|---:|---:|---:|---:|
| 2 | 2.9 us | 2.4 us | 44 us | 52 us |
| 8 | 20.6 us | 15.5 us | 0.78 ms | 0.59 ms |
| 30 | 494 us | 304 us | 31.5 ms | 20.4 ms |

The triangular form takes 35 us for two rows, 0.2 ms for 8 and 2.6 ms for 30 in addition.

## Consequences

- Last digits of all exponentials change.
- Predictions of a lifted model take a third of the time with kernels. Without them they take 1.6 to 1.8 times as long, because the common function forms its products with sums that are rounded once.
- The function still has no error bound. `numerics.spectral.function_condition` tells how sensitive the result is.
