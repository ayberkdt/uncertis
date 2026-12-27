# ADR-0695: Steps of numerical derivatives come from the function

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0480, ADR-0694

## Context

After ADR-0694 about 21,000 calls from the tests were repeated with their numbers in other units, up to a factor of `2^40`, also those of older modules. These are a few calls for each function, none longer than 0.12 seconds and none with more than 1,500 numbers, so options that no such call uses were not seen. Many answers changed without a word. A p-value of `1e-5` became `0.99998` for a response in a unit that is `2^30` times as large, and a Fisher information was wrong by a factor of fifty.

Most of these had one cause. A central difference needs a step that suits the distance over which the function changes. The usual rule is `6e-6 max(|x|, 1)`. For a length of `1e-9` metres the step is then six thousand times the length, and no digit is right. The rule was called in more than twenty places without a typical size, and it was written out again by hand in about twenty more, as `1e-5 max(1, |x|)` or `1e-4 (1 + |x|)`.

`checked_central_jacobian` (ADR-0480) reports the error of a difference. It halves a step that already has the right order, and it needs nine to fifty evaluations for a coordinate. It is a check and not a replacement in a loop.

## Decision

1. `settled_jacobian`, `settled_gradient` and `settled_hessian` find the step from the function [EQ-OPT-FD-006]. The difference with a step `h` must agree with that for `0.37 h`.
2. The usual step stays the first one. Where it is right, the result is the same to the last bit, for three or four evaluations by coordinate in place of two, and six to eight for a coordinate that is exactly zero.
3. If it is not right, the step goes down or up by factors of about 100. Errors of the function itself, for example from an iteration, are told apart from a step that is too long: a shorter step makes them larger.
4. Two quotients can agree by chance. A digit counts only if a further step repeats it. The factors between the steps are irrational, since a step that is a multiple of a period stays one if it is changed by a factor of ten.
5. Every output of a vector function gets the step that suits it.
6. `settled_hessian` tests the steps of mixed derivatives on their own [EQ-OPT-FD-007]. `estimate_hessian` also returns the estimated error, and the inverse of its matrix is refused where these errors could make the matrix singular [EQ-OPT-FD-009]. ADR-0698 measures such a matrix again in better coordinates before it is refused.
7. `settled_directional_derivative` moves along a direction. Unknowns whose units differ by many orders are allowed, and an output that stands still while another one changes is measured again.
8. All one-time derivatives of the package now use these functions: information matrices, standard errors, delta method, sensitivities, linearized filters, four-dimensional assimilation, optimal designs, variational inference. The loops written by hand are gone.
9. A step that a caller states is the first step. It is kept if it is right.

Three things are left as they were:

- Hamiltonian Monte Carlo without a gradient. A wrong gradient makes it slow, but the test of acceptance keeps its law right. It would cost up to twice as much.
- Limit states in the space of standard normal variables. Their scale is one by construction.
- Optimizers. They know the size of the start and use it. ADR-0696 and ADR-0697 are about them.

### Other causes

The same questions found errors with other causes. They are repaired as well:

| Function | Units | Before | Cause |
|---|---|---|---|
| Quantile regression | a response of `1e-12` | coefficients wrong by 80 % | residuals below `1e-10` counted as zero |
| Weibull model with covariates | a covariate of `1e-5` | gave up at a coefficient of 600, and said so | no step above 3 |
| Latent force model | any | another model for each unit | sensitivities searched with a step of one |
| Total variation | a signal of `1e-12` | 40 % wrong after one step | residuals of `1e-10` accepted |
| Implicit equations | unknowns of `1e-12` | variance wrong by 18 % | start accepted as the solution |
| Two-sample tests | values of `1e-12` | a p-value of one | differences below `1e-12` counted as ties |
| Bands of curves | values of `1e-12` | the message that all curves are equal | the same |

### Errors of the first versions

The search was attacked with random functions while it was built. Its first versions had faults that no test of the package showed:

- Next to the end of a function the quotient of two rounding errors was returned.
- A coordinate next to zero whose outputs did not change over the usual step got the derivative zero, although they changed farther away.
- `x + x^3 y` is straight along both axes at `(1, 0)`. The steps of the axes gave a wrong mixed derivative.
- A pulse next to a slow drift was missed.
- An information matrix of which the data know only one direction was inverted if rounding errors made it regular.
- A rule that asked for a hundredth of the error at a shorter step threw away the good steps of functions with errors of `1e-7`. The second derivative of a sine then came out as zero. A planted error showed this: the tests passed without the rule.
- With factors of exactly 0.1 and 10 a step over a multiple of a period was confirmed by the next one.
- A direction moved one unknown of `1e9` and one of `1e-9`, and the slope of one of the outputs was zero.

## Alternatives

- *A typical size as an argument that must be given.* The caller often does not know that a derivative is taken at all.
- *A step relative to `|x|` alone.* It is right for a length of `1e-9`, but not for a parameter that happens to be close to zero, and not at zero.
- *Automatic differentiation.* It is used wherever the function allows it. These functions are for the others.
- *Complex steps.* They need an analytic function that accepts complex numbers.

## Consequences

- Numbers in good units are the same as before, up to the digits that a difference has. Counts of evaluations are higher.
- A function with errors of its own needs about thirty evaluations for a coordinate. The result has more digits than before.
- A coordinate that is exactly zero says nothing about its unit. Units between `1e-14` and `1e10` are found for it.
- Agreement is an observation and no proof. A feature that is narrower than all steps is not seen.

## Verification

`tests/test_settled_differences.py` covers units from `2^-300` to `2^300`, dates, borders, pulses, functions with errors, directions, and equality with the usual rule in good units. `tests/test_units_of_older_functions.py` asks 22 questions to older functions in units of `2^-40` to `2^40`. The code before this change failed in 45 of 88 cases.

Random functions with known derivatives, with the same limits for both rules:

| Functions | Cases | Usual rule wrong | New rule wrong | Refused | Mean evaluations |
|---|---|---|---|---|---|
| Jacobians, units `1e-30` to `1e30`, dates, zeros | 2,923 | 1,142 | 1 | 0 | 15 |
| Second derivatives of these | 1,755 | 561 | 0 | 0 | 18 |
| Jacobians at or near the end of the function | 2,923 | 1,159 | 3 | 0 | 27 |
| Hessians of two and three unknowns, units `1e-12` to `1e9` | 3,000 | 1,241 | 12 | 8 | 91 |
| Hessians in ordinary units | 3,000 | 4 | 0 | 0 | 68 |
| Hessians, errors of `1e-10` in the function | 1,500 | 433 | 11 | 11 | 157 |
| Gradients, errors of `1e-12` to `1e-3`, ordinary units | 1,640 | 559 | 7 | 0 | 40 |
| Gradients, the same errors, units `1e-14` to `1e8` | 2,360 | 1,306 | 68 | 0 | 44 |

The limits are `1e-5` of the size for Jacobians and `1e-3` for Hessians, `0.1` in the sixth row, and 30 times the error that a function of this precision allows in the last two. Of 452 second derivatives at or near the end of a function one was wrong, and 224 with the usual rule. Of 18,000 second derivatives of functions with errors of `1e-9` to `0.1`, none was wrong by more than 30 % and by more than 30 times its stated error.

Changed code: 23 planted errors in `tools/mutation_check.py`.
