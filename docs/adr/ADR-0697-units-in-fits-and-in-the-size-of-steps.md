# ADR-0697: Fits and step tests do not depend on units

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0478, ADR-0695, ADR-0696

## Context

More tests compared a number that has a unit with a fixed one.

A nonlinear least-squares solver stopped at `||g|| <= 1e-8`. The gradient of `||W (G(x) - y)||^2 / 2` is the product of a residual and a derivative. For data of `1e-6`, volts from a microvolt instrument for example, and no noise model it is about `1e-12` everywhere. Five of the six solvers returned their start as converged. Unknowns of `1e-9` or `1e9` had the same effect.

The other fits of the package were asked as well:

| Fit | Questions | Older code |
|---|---|---|
| Four solvers for inverse problems, starts of one | 128 combinations of units | 74 wrong, "converged" |
| Matrix-free fit, dense and sparse | 144 combinations of units and starts | 95 wrong, "converged" |
| Matrix-free fit from 10 to a million sizes away | 100 random fits | 92 wrong, "converged" |
| `least_squares` without derivatives | 600 random fits | 18 wrong, "converged"; 179 not converged |

About thirty iterations stopped when a step was short next to `1 + |x|`. For an unknown of `1e-9` every step is short. Other places added one to a size, to have no division by zero. Twenty questions to these functions were asked in four other units. In 17 of 80 cases the answer was wrong, and nothing said so:

| Function | Error | Cause |
|---|---|---|
| Design for the least cost, with constraints | 80 % | a first step called short |
| Repeated searches for a design point | 100 % | the same |
| Penalty for sparse solutions | 100 % | the same |
| Fractional differential equation | a factor of four | a residual called small |
| Flexible Krylov method | 3 % | reweighting ended after one step |
| Interval from a profile likelihood | 6 % | a root searched up to an absolute width |
| Value behind coded readings | 10 % | a last step called short |
| Gradient of a response, information of readings with a noise that grows | not finite | a difference step of `6e-6` |
| Constraints that support a design, active scenarios | counted wrong | a slack below `1e-8` counted as zero |

## Decision

### Inverse problems

1. The gradient of a fit is measured in the units of the unknowns, and in the unit of its objective if the data are small [EQ-INV-UNIT-001]. The size of the objective is its value for a model output of zero, so it does not depend on the start.
2. The start says nothing about the size of an unknown that starts at zero or next to it, whose slope has not settled (ADR-0696), or that ended a thousand times nearer to zero. It gets the size that alone would explain the data in the linear model, `||W y|| / ||W J e_i||` [EQ-INV-UNIT-002]. This costs one product with the Jacobian for each such unknown.
3. The solver of the inner linear problem works with the scaled columns too. A subspace of a few vectors is of no use when the columns differ by twelve orders.
4. A last step is short if it is so next to `max(|x_i|, s_i)`.
5. A run that ends because no step helps any more has converged if its gradient meets the tolerance in the unit of its objective. It was reported as a failure before.
6. The trust-region method compares its gradient with that at the start. From far away this accepted a point 180 sizes from the next minimum. The gradient relative to the data has to be small as well.

### Other fits

7. `operator_least_squares`, and `sparse_least_squares` through it, end where no unknown alone can lower the linearized cost visibly [EQ-OPT-OLM-003]. This is a condition on the cosines between the residual and the columns, and has no unit. Without a scaling of the caller, the lengths of the columns are used for the damping if a run has to go on.
8. `least_squares` measures the rounding noise of the residual without the Jacobian. Before, what the Jacobian did not explain was noise. With steps of 6,000 times the unknown a column was `1e302`, nothing was explained, and the start was accepted.
9. If `least_squares` fails without derivatives and without stated sizes, up to 50 iterations follow with the steps of ADR-0695 [EQ-OPT-LM-001]. Their end is returned if it passes the same checks. A stated `typical_scale` is used as it is.

### Tests of steps

10. `core._dense.relative_step` replaces `|p| / (1 + |x|)` by `|p| / (min(1, s) + |x|)` with a size `s` that the function knows: the standard error of a parameter, the value at the start, the width between two bounds [EQ-OPT-UNIT-003]. For sizes of one or more nothing changes.
11. The other places divide by the size itself, and treat zero as a case of its own.

About sixty further places with `1 + |x|` or `max(1, |x|)` were read and left as they are: they concern log-likelihoods, probabilities, standard normal variables, checks of symmetry, or only a start.

`iteratively_regularized_gauss_newton` stops by the discrepancy of the data, which has no unit. It is not changed.

### Found on the way

`trust_region_newton_cg`, the matrix-free fits and the solvers for inverse problems ended with the error of the model if `math.exp` left the double range at a trial point. This is a rejected step now, as in BFGS and in `least_squares`. An error at the start still reaches the caller.

The likelihood of an extreme value law has no largest value for some small samples [EQ-EVA-PROF-001]. The fit says that it has not converged, but `profile_return_level` gave an interval for it. For the maxima 15.2, 9.1, 3.4 and 12.8 its 95 % interval was 15.08 to 15.20. It refuses now.

### Errors of the first versions

- The unit of the objective was taken from the norm of the data. For a robust loss the objective grows like the norm and not like its square, and the start was accepted again.
- The size of an unknown was measured only if it ended next to zero. One that had moved a little, by `6e-19`, was taken as one of that size.
- Only starts below `2^-10` were in doubt. From a start of one 45 of 128 answers were still wrong.
- For a matrix-free fit the size of the model output was taken from the start. From far away it permitted any misfit.
- The first version of the second part of `least_squares` returned a minimum without a slope as converged, because the product of two small norms was zero. The cosine is formed from scaled vectors now.

### Alternatives

- *Weights `1 / max|y|` for all data.* It changes the objective that a result reports, and the meaning of a regularization parameter.
- *Sizes from the columns of the Jacobian in every iteration, as in Moré's method.* It would change every run. Here the runs in ordinary units are the same to the last bit.
- *Searched steps from the beginning in `least_squares`.* They cost 3 to 30 evaluations for each unknown in every iteration, and most fits do not need them.

## Consequences

- No fit of the reference problems of NIST ends at a wrong place as converged. Before, 33 of 162 did with the three solvers for large problems.
- Runs with data and unknowns of ordinary size are unchanged.
- A fit from zero costs one product with the Jacobian for each unknown.
- The norms that a result reports stay in the units of the caller.
- `least_squares` without derivatives converges where it failed before. A fit that fails in both parts takes more evaluations, up to about 1,500 for one unknown.
- A start next to zero, or far away, can end at another stationary point, as in ordinary units. Such points were checked with Newton's method and are true minima. Rates of decay can end at a bound or grow without end where the data allow it. In a flat valley a fit can end by a short step far from the lowest place, in every unit.

## Verification

- `tests/test_units_of_least_squares.py`: five solvers, 15 combinations of units from `2^-30` to `2^30` for the unknowns and `2^-20` to `2^20` for the data, 240 random fits in units up to `2^40`, derivatives by formula and by differences, starts at zero, of one and far away, penalties, a noise model, budgets, a field of many unknowns, the matrix-free and the dense fit.
- `tests/test_units_of_steps.py`: 20 questions in units of `2^-40`, `2^-17`, `2^17` and `2^40`.
- Random fits. "Marked" is a point that was called converged, and that a check of the slopes does not accept as a stationary point.

| Fits | Runs | Older code: marked | not converged | New code: marked | not converged |
|---|---|---|---|---|---|
| Four solvers for inverse problems, starts of one or `1e-9` | 400 | 103 | 68 | 1 | 62 |
| The same, starts up to a million sizes away | 279 | 121 | 78 | 4 | 52 |
| Matrix-free fits, starts of one or next to zero | 400 | 216 | 42 | 0 | 42 |
| The same, starts 10 to a million sizes away | 200 | 184 | 10 | 0 | 11 |
| `least_squares` without derivatives | 600 | 18 | 179 | 0 | 53 |

With three further seeds ten more points of the new code were marked in 1,143 runs. All 15 were looked at, and none is a wrong end. Eight are other minima, confirmed by an exact second root, by Newton's method or by a shorter step of the check. Four lie at a bound. Three are in valleys that run to infinity, where a rate of decay goes to zero or grows without end.

- The nonlinear reference problems of NIST, 27 models from two starts each, with parameters between `1e-7` and `1e6`; `tools/nist_solver_check.py` repeats this:

| Method | Certified values or the same fit | Another stationary point | Wrong, "converged" | Not converged, or an error |
|---|---|---|---|---|
| `gauss_newton_krylov` | 36 → 49 | 4 → 2 | 10 → 0 | 4 → 3 |
| `newton_trust_region_inversion` | 30 → 46 | 3 → 1 | 17 → 0 | 4 → 7 |
| `operator_least_squares` | 41 → 48 | 3 → 4 | 6 → 0 | 4 → 2 |
| `least_squares` | 53 → 53 | 0 → 0 | 0 → 0 | 1 → 1 |
| `least_squares` without derivatives | 49 → 53 | 0 → 0 | 0 → 0 | 5 → 1 |

With `tools/nist_strd_check.py` and a tolerance of `1e-15`, `least_squares` without derivatives reached four digits in 41 of 54 cases before and in 53 now, without any stated size. The last one, BoxBOD from its far start, is refused with the message that a parameter has no effect.

- Changed code: 19 planted errors in `tools/mutation_check.py`.
