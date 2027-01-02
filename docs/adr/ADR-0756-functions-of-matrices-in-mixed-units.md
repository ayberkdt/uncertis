# ADR-0756: Functions of matrices in mixed units

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0643, ADR-0750, ADR-0752

## Context

The matrix `A` of a system with positions in kilometres and angles in radians has entries of very different sizes. A function of it has them too: `f(D A D^(-1)) = D f(A) D^(-1)` for the units `D`. `matrix_exponential` and whole powers were formed in balanced units, all other functions in the given ones. There the errors belong to the largest entry, and small entries lose their digits.

For 400 matrices with units between `2^-30` and `2^30`, against ball arithmetic and measured in balanced units:

- 180 of 360 logarithms, 188 of 360 roots and 142 of 312 signs had errors above 20 times what a rounding error of the matrix causes, some without a correct digit. Another 39, 39 and 88 matrices were refused.
- 22 of 391 whole powers had such errors too, because balancing only began when many digits were lost.

`spectral_projector` asks a function of the caller which eigenvalues belong to the space. For the rates of a process that jumps between states one eigenvalue is zero. Its computed value is a rounding error, and its sign decided the rank of the projection.

## Decision

1. Functions, their derivatives, projections and the sign are formed in balanced units, and the results are put back into the given ones. The factors are powers of two, so this adds no error.
2. `function_condition` still measures changes in the given units, where the condition number is defined. Only the triangular form is balanced.
3. The estimate of `matrix_function_with_error` is multiplied by the largest quotient of two units.
4. `spectral_projector` asks its question also beside every eigenvalue, at the distance of a rounding error. If the answers differ, it raises `ArithmeticError`.

## Evidence

- For the same 400 matrices the largest error is 4.5 times what a rounding error causes, for logarithms, roots, whole powers and signs. Nothing is refused.
- 1,415 projections of ten kinds of matrices have errors of at most 4.2 of these units. Before, 52 of 1,531 had the wrong rank. 182 are refused now, nearly all of them with an eigenvalue zero.
- Condition numbers agree with the largest singular value of the full derivative for 300 matrices, also in mixed units.
- Six mutants are found.

## Consequences

- Results of matrices that are balanced already keep all bits. Others change in their last digits, or more where the digits were wrong.
- A projection with the condition `real part < 0` needs a margin if an eigenvalue can be zero, for example `real part < -1e-9`.
