# ADR-0725: Moments and entropies in closed form

- Status: Accepted
- Date: 2026-12-29
- Builds on: ADR-0718, ADR-0724

## Context

ADR-0724 asked whether the tails and quantiles of the laws are right. The same comparison for their moments
found more. `skewness`, `kurtosis` and `entropy` of a law came from a quadrature over its quantile function, or
for a law of counts from a sum over all counts, unless the class had formulas of its own. Most classes had none,
although textbooks do. At parameters of ordinary size the results were right. Elsewhere, in most cases without a
warning:

| Call | Returned | Exact |
|---|---:|---:|
| `Weibull(1e8, 1).variance` | 0.0 | 1.6e-16 |
| `StudentT(1e16).entropy` | 0.919 | 1.419 |
| `Normal(1e-4, 1e-43).kurtosis` | -3.0 | 0 |
| `Gumbel(5.6, 6e-22).skewness` | 0.0 | 1.1395 |
| `LogNormal(0, 1e-8).skewness` | nan | 3e-8 |
| `Gamma(1e14, 1).skewness` | nan | 2e-7 |
| `Bernoulli(1e-87).skewness` | -3.2e-131 | 3.2e43 |
| `Geometric(1e-6).skewness` | 2.0 after 60 s | 2.0 |

A Poisson law with the mean `1e12` would have needed a minute and the memory of the computer. The method of
moments subtracted raw moments of the Weibull law, so its standard errors had no digits for shapes above some
thousand.

## Decision

1. **All 24 parametric laws with one set of parameters have closed forms** for skewness, excess kurtosis and
   entropy (EQ-DIST-SHAPE-001 to 003). A numerator that can cancel is formed in rational arithmetic, so the
   result is rounded once.
2. **Weibull and extreme-value laws share one function**, because both are powers of an exponential variable
   (EQ-DIST-BASE-008). Their central moments are differences of the gamma function of the order `h^2`, `h^3` and
   `h^4`. For small `h` they come from a power series in which the terms of lower order are cancelled by hand,
   and from double-double arithmetic beyond. For whole `h` up to 32 they are quotients of whole numbers, so a
   Weibull law with the shape one has exactly the moments of an exponential law. The method of moments uses the
   same function, and its own series and one quadrature are gone.
3. **A truncated normal law takes its moments about the end where its density is largest** (EQ-DIST-TN-007), by
   a Gauss rule with positive terms. The closed form of mean and variance stays for intervals around `mu`.
4. **Entropies collect their logarithms.** From a shape of two on, the terms `x log x` of gamma, beta, Fisher
   and Student laws are cancelled by hand (EQ-INFO-DH-003), not only from 15 on. That takes the largest error of
   a beta entropy from 280 units to 22.
5. **Entropies of wide laws of counts need about seventy masses** (EQ-DIST-BASE-009). The masses are values of a
   function that is smooth on the scale of the standard deviation, and the sum over every `sigma/4`-th of them
   is exact to rounding. This is measured and not proved. For a negative binomial law with few successes it does
   not hold; there an integral over the generating function is used.
6. **What diverges and what does not fit is told apart.** A diverging third or fourth moment is `inf`, a moment
   about an infinite variance is `nan`, and a finite value beyond the range of floats raises `OverflowError`.
7. **`differential_entropy` returns the property of the law** and accepts 20 laws instead of nine.
8. **Two tails near an end:** the distribution function of a triangular law whose mode is its lower end, and the
   tails of a PERT law near its upper end, were differences from one.

The generic quadrature and the generic sum stay for mixtures, truncated laws of any kind and laws of users.

## Evidence

- `tools/special_function_errors.py` compares 19 of these functions with ball arithmetic at 100,000 points each,
  twice. The largest errors for each unit of `1 + c`, with the condition number `c`, are 20 units of `2^-53` for
  the entropies, 25 for skewness, 89 for excess kurtosis and 96 for mean and standard deviation. Of 1,000 such
  points the old code was wrong or without a result at 235 for the standard deviation of a Weibull law, 228 for
  the entropy of a gamma law and 136 for the entropy of a Student law. The tables are in
  [special-functions.md](../research/computing-core/special-functions.md).
- `tests/test_moments_and_entropies.py` forms the moments of the other laws from rational raw or factorial
  moments, and compares entropies of counts with sums over all counts.
- Twelve planted errors in the new code fail tests (`tools/mutation_check.py`, "negative control of ADR-0725").
- One moment takes 1 to 50 microseconds, and the entropy of a wide law of counts 0.1 to 0.3 ms.

## Consequences

`skewness`, `kurtosis` and `entropy` change in the last digits for ordinary parameters. Where the old value was
`nan`, there is a number now, or `inf` for `FisherF`, `GeneralizedExtremeValue` and `GeneralizedPareto` laws
whose third or fourth moment diverges.

## Alternatives

- **A better quadrature.** It would still depend on the resolution of the quantiles, which is lost when a narrow
  law lies far from zero.
- **Everything in rational or decimal arithmetic.** The gamma function has no rational values in general, and
  decimals with 60 digits cost ten times as much as the series.
- **An asymptotic expansion for the entropies of counts.** It needs a proof of where it starts to hold for every
  law, and the short sum does not.
