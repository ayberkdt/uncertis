# ADR-0760: Symmetry of a covariance in any unit

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0753, ADR-0756

## Context

A covariance has the unit of its states, squared. The uncertainty of a length of a few nanometres gives a variance of about `1e-17` in square metres. An orbit in kilometres and kilometres per second has variances from `1` down to `1e-12`.

25 functions in 24 modules compared the difference of two entries that should be equal with `1e-12`, or with `1e-12` of the larger one of the entry and one. Every matrix with small numbers passed. `MultivariateNormal`, `matrix_definiteness`, fits of calibrations, designs of experiments and pooled estimates took a covariance with a wrong digit in small units, and used the mean of the two entries or only one of them. In larger units the same matrix was refused.

Three checks of negative variances and eigenvalues had such an absolute part as well.

## Decision

1. `is_symmetric` of `core._checks` compares the difference with the larger one of the two entries and with the root of the product of their diagonal entries, which bounds a covariance. All of these have the unit of the entry. The answer does not depend on the units, also if each row has its own.
2. The share is `1e-9`. A covariance that was formed by subtraction, such as that of a filter after a precise measurement, often has rounding errors above `1e-12` of its entries. A wrong digit is far larger.
3. The 25 functions use it. The three checks of negative numbers compare with the largest number of the same kind.

## Evidence

- `tests/test_symmetry_in_any_unit.py` gives nine functions a right and a wrong matrix, multiplied by `1`, `1e-18` and for some of them `1e-100` and `1e100`. Before, seven of them accepted the wrong one if its numbers were small, and `matrix_definiteness` stopped with an error of its eigenvalues.
- 200 random covariances with one changed entry get the same answer after the units of the rows were changed by factors up to `2^60`.

## Consequences

- For entries above one, a difference between `1e-12` and `1e-9` is accepted now.
- A covariance in small units whose entries do not agree raises `ValueError` where it was accepted.
- About 70 other checks compare with the largest entry of the matrix, among them `symmetrize` and `cholesky`. They do not depend on a common unit. But in a matrix with rows of different units they do not see a wrong small entry. This is left for later, because it changes the kernels as well.
