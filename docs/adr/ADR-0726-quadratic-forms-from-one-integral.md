# ADR-0726: Quadratic forms in normal variables from one integral

- Status: Accepted
- Date: 2026-12-29
- Builds on: ADR-0015, ADR-0140, ADR-0153, ADR-0655, ADR-0724

## Context

ADR-0724 compared the laws of the package `stats.distributions` with ball arithmetic. The laws that other
packages carry themselves had not been looked at: noncentral chi-square and F laws, sums of squares, the
studentized range, distances and divergences between laws. Comparing them too found results that were wrong
without a warning:

| Call | Returned | Exact |
|---|---:|---:|
| `noncentral_chi_square_cdf(60.0, 2, 61.9)` | 0.43900 | 0.42626 |
| `noncentral_chi_square_cdf(1e9, 2, 1e9)` | 0.48732, after 7.5 s | 0.49999 |
| `noncentral_f_sf(12.0, 30, 90, 0.01)` | 0.0 | 2.25e-20 |
| `renyi_divergence(p, q, 1 + 1e-12)` | 0.0099911 | 0.0100678 |
| `hedges_correction(1e15)` | 7.389 | 1.000 |
| `studentized_range_cdf(4.0, 3, 1e13)` | 0.99873 | 0.98701 |

The first one is the worst, because its arguments are ordinary. The Poisson mixture behind it had a wrong sign
in the weight at its largest term. All values for a noncentrality above 60 were up to 3.3 % too large, unless
the noncentrality was an even number. The tests for such noncentralities had even numbers only.

The others have one cause in common: a small number was formed as a difference of large ones. For the sums of
squares there was a second reason to change the method. Each function had its own series, and the length of each
series grew with the noncentrality, the condition number or the degrees of freedom.

## Decision

1. **One law for all of them.** `stats.multivariate.NormalQuadraticForm` is the law of `X' A X + b' X + c` for a
   normal vector, or of a weighted sum of noncentral chi-square variables and a normal one. The weights may have
   both signs. It has both tails and their logarithms, density, quantiles, moments, entropy and draws, like
   every law of the library.
2. **Its tails are one integral** of the moment generating function through the saddle point (EQ-MVN-QUAD-002,
   003). What is large for many degrees of freedom has been cancelled by hand, in the exponent and along the
   path, and the common factor stays a logarithm. The path bends around the singularities, and the pole at zero
   is taken into account by a formula, so 50 to 60 points are enough in most cases. The derivation is in
   [quadratic-forms.md](../research/computing-core/quadratic-forms.md).
3. **The noncentral laws, the ball probabilities, the law of the energy of a process and the risk of an
   ellipsoidal tolerance region use it.** Their own series and one more integral are gone. Ruben's series stays
   for balls, because its error bound is proved; where it would need more terms than allowed, the integral takes
   over instead of a result with `converged=False`.
4. **`engineering.reliability.paraboloid_probability`** is the exact probability of the paraboloid that
   second-order reliability approximates. The corrections of Breitung and of Hohenbichler and Rackwitz can now
   be compared with it at every design point.
5. **Numbers that cancel are written in another way**, with the same definition:
   - Alpha and Rényi divergences of masses are sums of terms that are not negative (EQ-DIV-ALPHA-002), those of
     normal laws use the relative changes of the variances (EQ-DIV-GAUSS-003).
   - Hellinger and Fisher-Rao distances of close laws use the difference of the parameters, not of their roots,
     angles or logarithms.
   - The entries `psi'(a) - psi'(a + b)` of the information of a beta law are sums of positive terms.
   - The correction of Hedges uses the remainders of Stirling's formula, and the integral for the studentized
     range has the variable `s - 1`.

## Consequences

Probabilities of noncentral chi-square laws and of isotropic normal laws in balls change by up to 3 % where they
were wrong, and in the last digits elsewhere. `BallProbability.method` is `"contour-integral"` in place of
`"isotropic-poisson"`. `gaussian_ball_probability` always returns `converged=True`; what the caller learns from
`rigorous=False` is that the error is an estimate.

The integral is not proved to have a small error. It is measured, and it raises an `ArithmeticError` if two sums
do not agree: for weights whose sizes differ by more than `1e150`, and at the vertex of a form with weights of
both signs and less than 0.2 degrees of freedom.

A single value of `SquaredPathLaw` can take longer than before, 5.4 ms instead of 2.2 in the worst case that was
measured; its quantiles are 13 times as fast. The divergences between normal laws and the information of a beta law
take 13 and 7 microseconds instead of 7 and 3.

## Evidence

- The law was compared with ball arithmetic at 100,000 points for each of six functions, twice. The largest
  errors for each unit of `1 + c` are 12 units of `2^-53` for tails of noncentral chi-square laws, 13 for
  noncentral F laws, 9 for sums of exponentials with weights of both signs, 8 for an exponential plus a normal
  variable, 8 for quantiles and 46 for densities; `c` is the larger one of the condition number and `|log P|`.
  The table is in [special-functions.md](../research/computing-core/special-functions.md).
- For 30,000 random forms with one to four weights the quantiles undo both tails to rounding.
- A noncentral chi-square probability takes 0.12, 0.10 and 0.10 ms for noncentralities of 4, 400 and `1e5`, and
  took 0.42, 7.3 and 86 ms. A noncentral F probability takes 0.17 to 0.22 ms.
- `tests/test_normal_quadratic_form.py` has laws with closed forms, moments, draws and forms of random matrices.
  `tests/test_formulas_without_cancellation.py` has values with 20 digits for every formula of item 5.
- Thirteen planted errors in the new code fail tests (`tools/mutation_check.py`, "negative control of ADR-0726").

## Alternatives

- **Correct the sign and keep the mixtures.** Their cost grows with the noncentrality, small upper tails need a
  second formula, and weights of both signs are out of reach.
- **Imhof's integral along the real axis.** Its integrand oscillates and falls slowly, and a probability of
  `1e-20` would be a difference of numbers of the size of one.
- **An approximation by moments** (Satterthwaite, Liu and others) is fast and has errors of some percent. The
  library reports exact numbers here.
- **Compiled code.** One value takes 0.1 to 0.3 ms in Python. The kernels hold what is called millions of times.
