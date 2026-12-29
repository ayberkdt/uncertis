# The law of a quadratic function of normal variables

`Q = X' A X + b' X + c` for a normal vector `X` is what a second-order expansion of a model returns, what a sum
of squares of normal errors is, and what lies behind many tests. This page derives how
`stats.multivariate.NormalQuadraticForm` finds its probabilities, densities and quantiles, and says how far they
are from the exact numbers. The decision is
[ADR-0726](../../adr/ADR-0726-quadratic-forms-from-one-integral.md); the formulas are EQ-MVN-QUAD-001 to 004 in
the [equation registry](../../equation-registry.md).

## 1. Independent parts

Let `X = m + F Y` with independent standard normal `Y` and `F F'` the covariance. With the eigenvalues `w_j` and
eigenvectors `V` of `F' A F`, and `g = V' F' (2 A m + b)`,

```text
Q = E Q + sum_j [ w_j (Z_j^2 - 1) + g_j Z_j ]                                     (1)
```

Parts with the same weight can be put together: `n` of them have `w (V - n) + g Z` with `V = chi2_(n-1) + Z^2`.
So a part is given by three numbers, the weight `w`, the degrees of freedom `n` (any positive number) and the
slope `g`. Two known laws are the limits of the same expression:

- `g = 2 w lambda^(1/2)` is `w chi2_n(lambda)`, shifted by a constant, because
  `w (Z + lambda^(1/2))^2 = w Z^2 + 2 w lambda^(1/2) Z + w lambda`;
- `w = 0` is a normal variable with the standard deviation `|g|`.

No formula below divides by a weight, except where the vertex is used. A weight close to zero needs no special
case.

The cumulant generating function follows from `E exp(t (w Z^2 + g Z)) = (1 - 2 w t)^(-1/2) exp(g^2 t^2 r/2)` with
`r = 1/(1 - 2 w t)`:

```text
K(t) - t E Q = sum_j [ -(n_j/2) (log(1 - 2 w_j t) + 2 w_j t) + g_j^2 t^2 r_j / 2 ]     (2)
K'(t) - E Q  = sum_j [ n_j w_j u_j + g_j^2 t r_j (1 + r_j) / 2 ],   u_j = r_j - 1 = 2 w_j t r_j     (3)
K''(t)       = sum_j r_j^2 (2 n_j w_j^2 + g_j^2 r_j)                                   (4)
```

It exists between the reciprocals of `2 w_j` next to zero on both sides.

## 2. The integral through the saddle point

For `t` on a path from `-i inf` to `+i inf` that crosses the real line between zero and the end of the domain of
`K`,

```text
P(Q > x) = 1/(2 pi i) int exp(K(t) - t x) dt/t ,      f(x) = 1/(2 pi i) int exp(K(t) - t x) dt .     (5)
```

For a point at or above the mean, `x >= E Q`, there is one `s >= 0` with `K'(s) = x`. There the integrand is
largest along the path and smallest along the real line. A point below the mean is handled by `-Q`.

With (2) and (3) at `t = s`, the first terms cancel:

```text
K(s) - s x = sum_j [ (n_j/2) (log(1 + u_j) - u_j) - (g_j s r_j)^2 / 2 ]                  (6)
```

because `(n/2) log r - n w s - n w s u = (n/2) (log(1 + u) - u)`, and `g^2 s^2 r/2 - g^2 s^2 r (1 + r)/2 =
-g^2 s^2 r^2/2`. Every term is negative, so nothing cancels in the sum, and the relative error of the exponent is
some units in the last place for any number of degrees of freedom. The same step for `t = s + d` with
`z_j = 2 w_j r_j d`, using `1 - 2 w (s + d) = (1 - z)/r`, gives

```text
K(t) - t x = K(s) - s x + sum_j [ -(n_j/2) (log(1 - z_j) + z_j) + g_j^2 r_j^3 d^2 / (2 (1 - z_j)) ] .     (7)
```

The terms of first order in `d` are gone by hand. For many degrees of freedom they would be large numbers that
cancel. `log(1 - z) + z` has a series for small `z`.

`exp(K(s) - s x)` is the common factor of all values of the integrand. It is kept as a logarithm. So `log P` exists
where `P` is below the range of floats.

## 3. Next to the vertex

Let `v = E Q - sum_(w_j != 0) (n_j w_j + g_j^2/(4 w_j))`, the value of the form without its normal parts where its
gradient vanishes. If all weights have the same sign, it is the end of the support. From (3),

```text
K'(t) - v = sum_(w_j != 0) [ n_j w_j r_j + g_j^2 r_j^2 / (4 w_j) ] + sum_(w_j = 0) g_j^2 t .     (8)
```

For a point near `v` the saddle point is far out, and (3) would be a difference of large numbers. (8) has a sum of
positive terms that rises with `t` and one of negative terms that falls in size, and `x - v` is known to the last
digit. The equation is solved for the logarithm of the ratio of the two sums. Far from the saddle point the
exponent needs the same care: the terms that are linear in `d` add up to `-d (x - v)`, which may be zero.

## 4. The path

Every singularity of `K` lies on the real line, at `1/(2 w_j)`. A vertical path is enough in theory. But the
integrand falls only like `|t|^(-n/2 - 1)` along it, with one oscillation for every `2 pi/x`. The path

```text
t(v) = s + a [ (D^2 + y^2)^(1/2) - D ] + i y ,    y = h_0 sinh v                          (9)
```

leans to the side of the singularities, where `exp(-t x)` falls. `D` is the distance from `s` to the nearest one of
them, so the path is straight below it and leaves them on their side. `|a| = 0.6`; with a part that is nearly
normal it is 0.4, because `exp(g^2 t^2/2)` grows beyond a slope of one. With weights of both signs both sides have
singularities, and the side is chosen on which the integrand is smaller. `h_0` is three standard deviations of the
integrand at the saddle point, `3 K''(s)^(-1/2)`, or less if a singularity is closer. The points of the rule are
then dense where the integrand is large, on every scale that the form has.

## 5. The rule and its error

`I = int f(v) dv` is replaced by the midpoint rule `M_h = h sum_k f((k + 1/2) h)`. For a function that is analytic in
a strip of the half width `b` around the real line, the error falls like `exp(-2 pi b/h)`
([REF-TREFETHEN-WEIDEMAN-2014](../../references.md#ref-trefethen-weideman-2014), Theorem 5.1, stated there for the
trapezoidal rule). Half the step then has the square of the error, and a third of the step its third power.

The factor `1/t` has a pole at zero. It lies as close to the path as `s` is to zero, which is at any distance: at the
mean `s = 0`. So its part of the error is added by hand. `q(v) = 1/(1 + exp(2 pi i v/h))` has poles at the points of
the rule with the residue `-h/(2 pi i)`, tends to one above the real line and to zero below it. The integral of
`f q` around the strip therefore gives, for a simple pole of `f` at `i eta` with the residue `R` and `0 < eta < b`,

```text
-int_(Im v = b) f dv = 2 pi i [ -M_h/(2 pi i) + R q(i eta) ] ,    int_(Im v = b) f dv = I - 2 pi i R ,
M_h = I - 2 pi i R / (1 + exp(2 pi eta/h)) ,                                             (10)
```

each up to terms of the order `exp(-2 pi b/h)`. The residue of `exp(K(t) - t x)/t` at `t = 0` is one, so
`2 pi i R = 1` in units of the probability: `I = M_h + 1/(1 + exp(2 pi eta/h))`. `eta` is the solution of
`t(i eta) = 0`, a quadratic equation for the height. At the mean `eta = 0`, and the added number is one half.

The first step is 0.24. The step is divided by three until two results agree to `1e-6`. If the error falls like
`exp(-c/h)`, the finer one of the two is then right to `1e-18`. The points of the coarser rule are points of the
finer one. This is a measured rule and no proof. A sum that does not settle ends in an `ArithmeticError`.

## 6. Quantiles

`log P(Q > x)` has the derivative `-f/P`, which comes from the same integral, and is nearly a straight line far out.
Newton's method converges from both sides where a function is concave, and also where it is convex. The logarithm of a
tail is one or the other except for some mixed forms, for which a bracket holds the search. Next to a finite end of the
support the tail is nearly a power of the distance, so the logarithm of the distance is the unknown there.

## 7. Where the library uses it

| Function | What it was before |
|---|---|
| `stats.multivariate.noncentral_chi_square_cdf` | a Poisson mixture with a wrong weight |
| `stats.multivariate.isotropic_gaussian_ball_probability` | the same |
| `stats.multivariate.gaussian_ball_probability` | Ruben's series; now the integral where the series would need more terms than allowed |
| `measurement.design.power.noncentral_f_sf`, `anova_power` | a Poisson mixture of beta probabilities, summed as differences from one |
| `stats.processes.SquaredPathLaw` | its own integral |
| `engineering.risk.regions.ellipsoid_specific_risk` | a series for the upper tail |
| `engineering.reliability.paraboloid_probability` | new |

`noncentral_f_sf` uses that `F' > x` means `chi2_a(lambda) - (a x/b) chi2_b > 0`. For `x` beyond `1e100` or
below `1e-100` the law is a power of `x` to more digits than a float has, and the power is used.

## 8. How far from the exact numbers

`tools/special_function_errors.py` compares the law with ball arithmetic at 100,000 points for each line, twice. The
references are a Poisson mixture with a bound for what is left out, a mixture of beta probabilities, partial fractions,
and a normal and an exponential part in closed form. Largest errors in units of `2^-53`:

| | Largest error | For each unit of `1 + c` |
|---|---:|---:|
| noncentral chi-square, tail | 5,105 | 11.9 |
| noncentral chi-square, density | 6,310 | 45.6 |
| noncentral chi-square, quantile | 2,968 | 7.8 |
| `noncentral_f_sf` | 3,307 | 12.8 |
| sum of 2 to 6 exponentials with weights of both signs | 3,866 | 8.9 |
| exponential plus normal | 3,794 | 7.9 |

Here `c` is the larger one of the condition number of the point and `|log P|`. The points have up to `1e6`
degrees of freedom, noncentralities up to 2,000, and lie up to 30 standard deviations from the mean. An error of
5,000 units is `6e-13` of the probability, and occurs for probabilities around `1e-250`. The density has its
largest error close to the end of a law with nearly two degrees of freedom.

At the vertex of a difference of two chi-square variables, where one of the paths of the integral has to run through all
scales, the tail was compared with 6,000 beta probabilities: at most 18.1 units for each unit of `1 + |log P|`.

## 9. What it does not do

- **It is not proved.** The agreement of two sums is a test and no bound. `BallProbability.rigorous` is `False`.
- **Few degrees of freedom at the vertex.** The integrand falls like `|t|^(-n/2)` there, with the total `n` of
  all degrees of freedom. For `n` below 0.2 and weights of both signs it does not vanish within the range of
  floats, and an `ArithmeticError` is raised.
- **Weights whose sizes differ by more than `1e150`** end in the same way.
- **The density** has no bound at the end of a support for `n < 2`, and at the vertex of a form with weights of
  both signs for `n <= 2`. It is `inf` there.
- **Matrices of high order.** `from_normal` needs the eigenvalues of two matrices, about `10 n^3` operations each.
