# ADR-0698: Standard errors do not depend on the origin of a covariate

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0695, ADR-0696

## Context

ADR-0695 inverts an information matrix only if the errors of its entries cannot make it singular. All examples were run with this rule, and one of them had no standard errors any more for one of 120 ordinary samples. The search for the reason led to a larger question: what happens if a covariate has an origin far away, such as the calendar year?

The same 96 readings were fitted with a covariate around zero, and with 2020, 60,000 (a modified Julian date) and 737,000 (days since the year 1) added to it. Slope and standard error have to be the same:

| Function | Correct standard error | 2020 added, code of `main` | 60,000 added, code of `main` | 2020 added, ADR-0695 |
|---|---|---|---|---|
| Mixed logistic model | 0.0612 | 0.0117, without a word | 0.00016, and a warning that the fit has not converged | none |
| Counts with too many zeros | 0.02935 | 0.02933 | the error that the estimate is not identified | the same error |
| Hurdle model | 0.02952 | 0.02956 | the same error | right |
| Weibull model with covariates | 0.02204 | 0.02219 | none | right |
| Robust line | 0.02634 | right | right, an error for 737,000 | right |

So a year as a covariate made the slope of a mixed model five times more certain than it is. ADR-0695 noticed that something was wrong, but it had no answer, and for the second model it made a false claim.

The cause is the same everywhere. Intercept and slope can almost replace each other. For the years from 2010 to 2021 their estimates have a correlation of -0.9999985. The entries of the matrix of second derivatives cancel in six digits then, and differences do not have more.

Incomplete data have the same problem without any covariate. For 100 complete data sets of two to five variables the exact answer is `s / sqrt(n)`. With correlations up to 0.9 the function returned it. Above 0.9 there was no answer for 89 of 91 sets.

## Decision

1. The errors of all entries are summed as squares before an inversion [EQ-OPT-FD-009]. The largest one for every entry had refused the sample of the example, of which two of 45 entries were coarse.
2. If the inverse has less than two digits, `estimate_hessian` measures the second derivatives again along the axes of the matrix, in units of a standard deviation [EQ-OPT-FD-010]. The small curvature along the valley then has digits of its own. This is repeated up to three times. No function that uses it had to be changed.
3. A valley may be up to `1e9` times as long as it is wide. Farther out the coordinates cancel to rounding errors, and these look like a curvature.
4. Regressions that need derivatives work with orthogonal combinations of the columns, and give their results in the columns of the caller [EQ-REG-BASIS-001]: mixed models for counts and shares, the degrees of freedom of linear mixed models, models with too many zeros, hurdle models, robust lines and survival models. Their optimizers profit as well. With `1e6` added, the fit of a mixed model had ended with a warning, up to 2 % from the right slope.
5. The information of incomplete data is measured in coordinates of the fitted covariance [EQ-MISS-003]. For complete data it does not depend on the data there. This takes 326 evaluations for three variables, and took 2,539.
6. The error of a mixed derivative is compared with the curvatures and not with the derivative itself. One that is zero has no digits of its own, and was refused.

### Errors of the first versions

- If a further round failed, its coordinates were kept with the matrix of the round before. Six of 286 variances were wrong then, by factors up to 800,000. An attack with functions that have errors of their own showed it.
- Without the limit of point 3 one of 1,668 singular matrices was inverted, and 14 of 6,000 in a search for such cases.
- A further test, whether the function rises by about a half over one standard deviation of every axis, changed none of 2,700 cases and was dropped.

### Older planted errors

The 172 older planted errors in the files that this round changed were run again. Seven were no longer found, because the optimizers now end at the right place, or refuse earlier. One of the rules behind them had lost its purpose and was removed: a stated error of an objective was not to count at the end of a step before the model had seen a curvature. The other six matter in cases that the tests did not have: a narrow valley, a mode beyond the end of the support, a fit that only claims to have converged, and a stated error larger than the first promised decrease. They have tests for these now.

## Alternatives

- *Centre the covariates.* This is not enough for a year and its square, or for two instruments that show almost the same.
- *Ask the user to centre them.* The error is silent, so nobody would know.
- *Exact second derivatives.* The deviance of a mixed model contains an optimization over the random effects. And an exact matrix loses the small eigenvalue by rounding too, only eight digits later.

## Consequences

- A matrix whose inverse is known to two digits is the same as before, with the same number of evaluations. Otherwise there are two to four times as many.
- The intercept belongs to the year zero. Its standard error is large, and that is right.
- The coefficients of these regressions differ from the earlier ones in the last digits.
- An exact matrix from automatic differentiation is not measured again. Beyond a correlation of about `1 - 1e-15` it is refused.
- Nothing is certain for functions with errors of their own, see below.

## Verification

- `tests/test_origin_of_covariates.py`: eight regressions with 2020 and 737,000 added, the whole covariance of a model with two designs, degrees of freedom. The largest difference of a slope or its error is `4e-9`, and `2e-5` for the linear mixed model.
- `tests/test_missing_data.py`: correlations up to 0.999999 against `s / sqrt(n)`. All of the 100 data sets above have an answer now, with errors below `1e-8`.
- `tests/test_assurance_guard_mcmc_diagnostics.py`: the volume of normal laws that are up to `1e7` times as long as wide.
- Random functions of two to six unknowns with units from `1e-6` to `1e6`, whose matrices have a smallest eigenvalue down to about `1e-10`, or are singular:

| Matrices | Rule of ADR-0695 | Now |
|---|---|---|
| Regular | 580 of 2,332 inverted, largest error of a variance 3 % | 3,499 of 3,499 inverted, 0.5 % |
| Singular | 0 of 1,668 inverted | 0 of 2,501 |
| Regular, errors of the function of `1e-13` to `1e-7` | 346 of 2,392 inverted, 3 wrong by more than a tenth | 3,187 of 3,614 inverted, 7 wrong by more than a tenth |
| Singular, the same errors | 4 of 1,608 inverted | 5 of 2,386 |

- The attacks of ADR-0695 on derivatives were repeated and have the same results.
- Changed code: 15 planted errors in `tools/mutation_check.py`.
