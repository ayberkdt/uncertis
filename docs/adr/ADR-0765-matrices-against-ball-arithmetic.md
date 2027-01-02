# ADR-0765: General matrices against ball arithmetic

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0736, ADR-0762

## Context

The sixth part began with the question how large the errors of the functions of general matrices are in the worst case. The tests compared single matrices with rational numbers, and the largest known errors were those that somebody had met. A program that draws thousands of matrices and measures all functions with the same scale did not exist. Every fault that is listed below was found while it was written and run.

## Decision

1. `tools/matrix_errors.py` measures 10,000 matrices of each of ten kinds with 2 to 10 rows. The references are balls of the library Arb for eigenvalues and exponentials. For roots and logarithms they are numbers with at least 500 bits, checked by the square and the exponential.
2. Errors are counted in units of what a change of the matrix by `n 2^-53` can cause, so that a hard matrix is no excuse and an easy one no merit. A function that refuses a matrix is counted, and also whether the exact result had digits.
3. Matrices beside a branch cut or beside the imaginary axis are measured on their own. There a function may refuse, but an answer has to be right.
4. The largest error of every kind and every measure is stored with its matrix. A test calls the functions for these matrices again and compares them in rational arithmetic, with and without kernels. It needs no other library.
5. The limits are 20 units for the triangular form and 10 for the functions. Larger errors are listed with their reason.

## Evidence

- For 100,000 matrices the triangular form has errors of at most 16 units, exponentials 2.7, logarithms 6.8, powers 6.9, roots 22, signs 14, exponentials for long times 3.9 and whole powers 5.0. The noise of a step reaches 6,795 units, for a state whose deviation is 126,000 times smaller than that of another. The tables and the reasons are in `docs/research/computing-core/matrices.md`.
- For matrices beside a border the functions returned 44,692 results and refused 22,842 times. The largest relative error of a result is 0.5 percent. No matrix with an eigenvalue on the cut got one.
- For the first 1,000 matrices of each kind the library before this part had errors of up to `4e14` units for powers, `3e120` for whole powers, and `2e290` for the noise of a step. The faults of ADR-0746, ADR-0748, ADR-0750 to ADR-0752, ADR-0756 and ADR-0762 were found with this comparison.
- Two mutants are found that make eigenvalues and exponentials a little less accurate.

## Consequences

- The numbers are those of random matrices of ten kinds. They are no proof, and a structure that no kind has may be harder.
- A change of an algorithm changes the stored errors, and the test fails. Then the campaign has to be repeated, which takes about five hours of processor time.
- On systems with another C library the last digits of exponentials and logarithms differ, and from Python 3.14 on those of sums of complex numbers. The test compares only with the limits there.
