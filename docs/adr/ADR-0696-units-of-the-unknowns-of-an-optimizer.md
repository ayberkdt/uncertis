# ADR-0696: Optimizers measure unknowns in units of their size

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0461, ADR-0615
- Closes: ADR-0615, "Not covered: the variables"

## Context

An optimizer stops when the gradient is below `1e-8`. The gradient has the unit of the objective over that of the unknown. For positions of `1e7` metres the test is met while the objective still falls by a part in a thousand.

One problem with two unknowns was solved in units of `2^-40` to `2^40`:

| Method | Unknowns of `1e6` | Unknowns of `1e12` |
|---|---|---|
| BFGS, L-BFGS, projected method, SQP | 0.05 % to 1 % wrong, "converged" | the start, "converged" |
| Trust region | no end, reported | the start, "converged" |
| Interior point without bounds | 0.2 % wrong, "converged" | the start, "converged" |
| Proximal methods | no end, reported | the start, "converged" |
| Methods on manifolds | 0.1 % to 0.9 % wrong, "converged" | the start, "converged" |
| Least squares | right | right |

Six more cases had the same cause:

- A start at zero hides a large unit. Of 25 runs of five optimizers from zero, 11 returned the start as converged.
- Every start far below the size does so, for example a start of one for an unknown of `1e9`. Of 250 random problems with such starts BFGS answered 41 wrongly, and called them converged.
- The projected method accepted any point of a box of `1e-12`, where the residual cannot be larger than the box.
- The methods on manifolds and the sparse interior-point method did the same, and accepted a start at zero for unknowns of `1e9`.
- The simplex method compared the spread of the values with one. For a function of `1e-12` and unknowns of `1e-12` to `1e-6` it returned the start as converged.
- The primal-dual method and ADMM have an absolute tolerance. For numbers of `1e-9` it accepts every point: 39 of 108 questions in other units had a wrong answer.

Bounds that are far apart had a similar effect. BFGS maps a box to `z` with `dx/dz` of about half its width. With bounds of `10` to `1e12` around unknowns of about one, 64 of 96 runs ended without convergence, 42 of them at another place. A positive number with the limits 0 and `1e7` is such a case.

Unknowns of one problem often have different units, a rate of `1e-6` per second next to a pressure of `1e5` pascal. Of 1,250 runs of five optimizers on random convex problems, in which every unknown had a unit between `1e-9` and `1e9`, 153 returned a wrong place as converged.

## Decision

### Which end is accepted

1. The relative gradient has to be small too: `max_i |g_i| max(|x_i|, t_i) / max(|f|, 1) <= max(eps^(1/3), 1024 tol)` [EQ-OPT-UNIT-002]. For sizes up to 1024 this always holds. If a bound is nearer than the size, the way to it takes the place of the size: the slope can promise no more.
2. The slope of an unknown that is far larger than its start is small from the beginning, and does not fall. An unknown has settled only if its slope fell to a thousandth, and if the unknown itself had a share of a thousandth in the decrease. Without the second condition a slope can fall because other unknowns have moved. With constraints, an unknown has settled too if the terms of its slope cancel.
3. An unknown that has not settled is moved down its slope by 10 units, by 1000, and so on, until the objective rises. A visibly lower value says that the unit is larger. For most unknowns one value is enough. A change is visible if it is above `eps^(1/3)` of the value there, or of the change since the start, but not of more than one: a likelihood that has its largest value at infinity is not followed. A thousandth of the change since the start is visible too, since next to a constant in the objective it can be small.
4. The minimum can lie before the place of the rise. If the slope times this distance is visible, up to eight places between are tried.
5. A slope from differences says nothing if it is zero, or if rounding errors of the objective can explain it. Its sign says nothing either. A difference over ten units to both sides takes its place, and shorter ones where the objective does not fall evenly on the way.
6. BFGS ends "at the rounding resolution" if its model predicts no visible decrease. After a few steps this model can be wrong by any factor, so the relative gradient has to be small there too [EQ-OPT-BFGS-002].

### How a run goes on

7. A refused run goes on from its last point, or from the lower place, with every unknown divided by a power of two near its size. The same is tried when no step lowers the objective and an unknown is a thousand times larger or smaller than one. After three changes a run that is still refused ends without convergence.
8. The size of each of up to 64 unknowns is measured: it is the length over which the objective changes by as much as it did in the run, but by no more than one, or than its last value [EQ-OPT-UNIT-004]. From a start far away the change of the whole run belongs to the way, and not to the unknowns. This takes three to five values for each unknown, and only where a run is refused.
9. If the gradient comes from differences and an unknown ends next to zero or far below its start, the steps can be longer than the unknown is large. Its size is measured then.
10. The rule is in one module, `numerics.optimize._variable_unit`, and the solvers keep their loops. A second run is the same code with other functions.
11. A proximal step belongs to a norm of all unknowns, so these methods use one common unit. A trust region does so as well, unless the sizes were measured. `trust_region_newton_cg` has a new option `typical_scale`. Its radius may now grow to `1e10` in place of `1e3`; it grows only while the quadratic model is good.

### Constraints and other methods

12. With constraints the Lagrangian takes the place of the objective, and the change of a constraint counts next to its own size. The slopes of the last point are known, so that the test itself costs nothing. If the sizes of the start refuse a point, the unknowns that ended below their start are measured, and the point is judged again. A problem that states sizes of its own is not touched.
13. A failed line search resets the matrix of SQP to a multiple of the identity whose step is at most one unit long. From far away the step of the identity was too long by twenty orders.
14. The sparse interior-point method and the methods on manifolds do not change units. They end without convergence, and the message says why.
15. The simplex method compares the spread of the values with the largest value of its first simplex, and confirms small unknowns with simplices of their own size.
16. If BFGS with bounds does not converge, it goes on without those of two bounds that are more than 1024 sizes from its last point [EQ-OPT-BOX-001]. If this fails as well, it begins again at the start. Outside of the box the objective still has no value.
17. The absolute tolerance of the primal-dual method and of ADMM is one in the unit of the residuals [EQ-OPT-PROX-009], [EQ-OPT-PROX-011]. A step that rounds to nothing next to a large unknown has no residual. The point is then accepted only if longer proximal steps do not move it either.

### Errors of the first versions

- Smaller units make every gradient small. A run with `typical_scale=1e-12` therefore returned its start as converged.
- All unknowns were first moved together at the end of a run. With units of `1e6` and `1e-9` the small one decides alone, and the large one was not looked at. They are now moved one after the other.
- The Lagrangian of a linear program is flat. Its rounding errors looked like the slope of an unknown of `1e13`, and SQP refused 25 of 60 right solutions from zero. No test of the package showed it.
- For two groups that a line separates, a logistic regression went on to a slope of `1e5` in place of 40, because its misfit still fell from `1.5e-8` to zero.
- Only unknowns that start at zero were in doubt. Of 5,000 runs on fresh problems one was still wrong. Its cause was a start far below the size, and ten of eleven solvers failed on a problem that was made for it. The second point above replaced this rule and four others.
- SQP took a very small start for a unit. Eleven answers were wrong for this reason, and had not been so before.
- A difference over ten units can reach across a hill. Its slope then led to another minimum. The function has to fall evenly on the way.
- The rule for an end at rounding errors was dropped for a while, because no test needed it. The reference problems of NIST then showed two wrong ends of BFGS without derivatives. It came back in a simpler form, with a test.
- Next to a constant in the objective a tenth of the way was left, and did not count. This was the only wrong answer in 8,250 runs with fresh random problems, and it was repaired.
- From a start of 300 to four million sizes the size of this start, and the change of the whole run, were taken for those of the unknowns. BFGS ended at the right place, and 101 of 150 runs said that they had not converged, 61 before this change. SQP refused 19 of 22 answers that it had accepted. These runs were wrong in the safe direction, but they were useless.

### Errors found three days later

A test of this rule passed on Linux and failed with the C library of Wine, at the first of 60 problems. BFGS with differences had called a wrong place converged. A search with 40,000 new problems on Linux then showed three errors:

- A slope from differences was taken as unknown only if it was exactly zero. A rounding error next to it looked like a slope, and could point to the wrong side.
- Where the objective rises on both sides of a difference over ten units, its minimum can lie between them. It was not looked for.
- From a start far away the steps of the differences keep the size of the start. The test for this looked only at starts at zero.

The projected method had an error of its own. The width of a box next to the size of the start was taken for the slope, so a box that is narrow next to the start hid a large gradient.

5,000 new problems for each kind of start, "wrong" as in the tables below:

| Method | `1e-12` to `1e-3` sizes | `1e-12` to 4,000 sizes | 300 to four million sizes | Zero or within four sizes |
|---|---|---|---|---|
| BFGS with differences | 3 → 0 | 1 → 0 | 52 → 0 | 0 → 0 |
| Projected method | 0 → 0 | 0 → 0 | 49 → 0 | 0 → 0 |

As many runs as before end without convergence. BFGS with a gradient, L-BFGS and the trust region had no wrong end among 60,000 runs on the same problems. The tables below are older, and had too few problems for errors of this size.

### Alternatives

- *Units from the start for every run.* It would change all runs with a start above one, for no better answer, and it does not help when the start is small and the solution large.
- *A stricter tolerance.* No fixed number is right for all units.
- *An error in place of a second run.* The caller would have to do by hand what the solver knows.
- *Sizes from the diagonal of the second derivatives.* Not every method has them, and at a flat start they are zero.

## Consequences

- The gradient norm that a result reports is in the units of the caller. After a change of units it can be above the tolerance, for example `1` for an unknown of `1e-12`. The message then says that unknowns were measured in units of their size.
- Budgets of iterations and evaluations hold for all runs together.
- A run in which every unknown has settled costs nothing more. Otherwise it needs two values, and one or two for each unknown that has not settled.
- L-BFGS, the projected method and SQP can end without convergence where the units differ by many orders. They say so, as before. L-BFGS does so at right places as well, because it does not take an end at rounding errors for a minimum.
- A minimum behind a hill is another minimum, and no unit finds it.
- The method register quotes the conditions of a method from the code. The loops of six solvers are private functions now, so a quote may also stand in a private function that the method calls. Four quotes follow the changed lines. Nothing was marked as reviewed.
- The slope of an unknown can fall to a thousandth because of others although it has itself moved by a visible part. It then counts as settled.

## Verification

`tests/test_units_of_the_unknowns.py`: eleven solvers in eight units, limits, bounds, multipliers, a penalty, manifolds, splitting methods, budgets, starts at zero, next to it, of one and far away, boxes of any width, and random convex problems with a unit for each unknown.

Random convex problems with one to three unknowns in units from `1e-9` to `1e9`, 100 for SQP, interior point, simplex and BFGS with bounds, 250 for the others. Each entry has the number of the older code and that of the new one. "Wrong" is a wrong place that was called converged, "none" a run that says that it has not converged.

| Method | Starts at zero or within four sizes: wrong | none | Starts of `1e-12` to 0.4 sizes, or of one: wrong | none | Another start for each unknown, `1e-12` to 4,000 sizes: wrong | none | Starts of 300 to four million sizes: wrong | none |
|---|---|---|---|---|---|---|---|---|
| BFGS | 31 → 0 | 57 → 1 | 41 → 0 | 27 → 1 | 39 → 0 | 27 → 4 | 16 → 0 | 97 → 7 |
| BFGS with differences | 29 → 0 | 74 → 2 | 33 → 0 | 67 → 0 | 27 → 0 | 97 → 2 | 0 → 0 | 204 → 4 |
| BFGS with bounds | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 47 → 0 | 0 → 0 | 100 → 0 |
| Trust region | 44 → 0 | 50 → 0 | 43 → 0 | 37 → 1 | 44 → 0 | 61 → 2 | 14 → 0 | 132 → 0 |
| L-BFGS | 23 → 0 | 84 → 32 | 22 → 0 | 94 → 23 | 15 → 0 | 117 → 33 | 0 → 0 | 99 → 45 |
| Projected method | 26 → 0 | 71 → 23 | 27 → 0 | 61 → 28 | 17 → 0 | 94 → 42 | 0 → 0 | 87 → 42 |
| SQP | 3 → 0 | 51 → 17 | 5 → 0 | 44 → 19 | 6 → 0 | 61 → 24 | 0 → 0 | 60 → 1 |
| SQP with second derivatives | 3 → 0 | 41 → 12 | 7 → 0 | 37 → 9 | 6 → 0 | 49 → 15 | 0 → 0 | 43 → 17 |
| Interior point | 0 → 0 | 9 → 9 | 0 → 0 | 14 → 14 | 0 → 0 | 21 → 21 | 0 → 0 | 21 → 21 |
| Simplex | 0 → 0 | 1 → 1 | 0 → 0 | 2 → 3 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |

In 6,954 runs of the new code on these sets no wrong place was called converged, against 521 of the older code. 475 runs said that they had not converged, 2,238 before. Six further sets of all four kinds (seeds 52 to 57) were not used while the rule was written. In their 10,396 runs none was wrong, and 670 did not converge. The set before them (seed 51) had shown the error next to a constant in the objective that is listed above.

Other methods, with starts at zero, of one, next to zero and far away:

| Method | Runs | Older code: wrong | none | New code: wrong | none |
|---|---|---|---|---|---|
| Proximal gradient methods | 1,200 | 101 | 621 | 0 | 518 |
| Methods on manifolds, sparse interior-point method | 1,500 | 201 | 541 | 0 | 880 |
| Primal-dual method | 150 | 30 | 82 | 0 | 112 |
| ADMM | 300 | 31 | 83 | 0 | 109 |

The methods on manifolds and the sparse interior-point method refuse right ends more often than before, since they cannot change units. 600 linear programs have the same right answers as before; 24 runs of SQP and of the interior-point method did not converge, 63 before.

The nonlinear reference problems of NIST, 27 models from two starts each, are a check that nobody made for this purpose. Their parameters lie between `1e-7` and `1e6`. `tools/nist_solver_check.py` gives them to the optimizers as a sum of squares:

| Method | Certified values or the same fit | Another stationary point | Wrong, "converged" | Not converged, or an error |
|---|---|---|---|---|
| BFGS | 35 → 45 | 3 → 3 | 1 → 0 | 15 → 6 |
| BFGS without derivatives | 30 → 42 | 2 → 3 | 3 → 0 | 19 → 9 |
| BFGS with bounds of `1e7` | 0 → 40 | 3 → 9 | 0 → 0 | 51 → 5 |
| L-BFGS | 18 → 27 | 1 → 1 | 0 → 0 | 35 → 26 |
| Trust region | 30 → 41 | 1 → 0 | 15 → 0 | 8 → 13 |

"Another stationary point" includes places far away where the model no longer depends on a parameter.

Changed code: 53 planted errors in `tools/mutation_check.py`.
