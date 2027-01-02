# ADR-0751: Fast and slow states over one step

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0562, ADR-0737, ADR-0750

## Context

`discretize_linear_sde` returns the transition matrix `A` and the covariance `Q` of the noise over a step. It took both from the exponential of `[[F, Q_c], [0, -F']] h`. The lower block grows as fast as the fastest state falls, and `Q = B A'` multiplies
very large by very small numbers:

- For two states with the rates 1 and 60, unit noise and the step 1 the variance of the slow state was `1e6` instead of 0.44, with no warning. For rates above about 700 the function raised `OverflowError`, although all results are ordinary numbers.
- Of 1,146 random systems of ten kinds 329 had errors of more than 100 times what rounding errors of the drift explain, 177 of them more than one percent, and 80 were refused.
- The latent force models had their own copy of the formula, with a citation of another article of the same author.

`matrix_exponential` divides time by the largest rate. A slow state beside a fast one is then nearly unchanged in the first small time, and `1 - 1e-6` has only ten digits of its distance from one. For rates over ten powers of ten, half of the results had
errors above 100 times what relative changes of the entries by `n 2^-53` explain, up to `7e8` times. This is no worse than what a change of the whole matrix by rounding errors of its largest entry does, and other libraries do the same. But the digits of slow states are
known, and ADR-0737 keeps them for the stationary covariance.

## Decision

1. **The distance of the diagonal from one is kept beside the diagonal** (EQ-LINALG-LTI-001). It is squared without cancellation. Above one half it is formed again from the diagonal, since two numbers with errors of their own drift apart.
2. In the triangular form the diagonal is known, so it is put in place after every square (EQ-LINALG-LTI-004). ADR-0750 left this out because it does not change errors that are measured relative to the largest entry. Relative to each entry it does.
3. **The noise is doubled together with the exponential**, `Q(2 t) = Q(t) + A Q A'`, from a power series for the first small time (EQ-LINALG-LTI-002). The block matrix remains for rational arithmetic only.
4. A matrix without negative entries cannot lose digits by its squares, so rates of jumps never go to the triangular form.
5. The triangular form takes over when the loss of the squares is above `2^10` instead of `2^16`.
6. The latent force models use `discretize_linear_sde`.

## Evidence

Largest errors against ball arithmetic, in units of what rounding changes:

| Random systems | Before | Now |
|---|---:|---:|
| Noise, 1,146 systems of ten kinds, relative to the deviations of both states | more than one percent for 177, 80 refused | 3.7 |
| Noise, 300 systems with rates over ten powers of ten | more than one percent for 52, 140 refused | 4.8 |
| Exponential, 400 matrices of jump rates, entry by entry | 7e8 | 12 |
| Exponential, 800 matrices with rates over ten powers of ten, entry by entry | 3e8 | 10 |
| Exponential, 9,962 matrices of ten kinds, all entries together | 1e66, with ADR-0750 15.5 | 2.4 |

- For comparison: `expm` of SciPy 1.18.1 has errors above 100 units for 240 of the 9,962 matrices.
- For 150 lightly damped oscillators the noise has errors up to `6e-13`, 1,300 times what relative changes of the entries explain. They come from the damping, whose digits are lost beside the frequency.
- For a step of 100,000 and rates from 0.001 to a million, `Q` agrees with the solution of the Lyapunov equation to `1e-11`.
- Eight mutants and four more errors planted into the kernel are found.

| States | Before | Now | Before, no kernels | Now, no kernels |
|---|---:|---:|---:|---:|
| 1 | 5.4 us | 3.7 us | 52 us | 73 us |
| 4 | 23 us | 10 us | 0.33 ms | 0.27 ms |
| 8 | 108 us | 32 us | 1.9 ms | 1.2 ms |
| 30 | 2.5 ms | 0.60 ms | 75 ms | 36 ms |

(`discretize_linear_sde`, step 0.1.)

## Consequences

- Last digits of transitions and noise change, and those of latent force models with them.
- With one or two states and without kernels a discretization takes up to 40 percent longer.
- `matrix_exponential` takes 7 to 15 percent longer than in ADR-0750, without kernels up to 30 percent, and less time than before the sixth part.
