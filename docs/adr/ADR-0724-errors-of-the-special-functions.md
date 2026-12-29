# ADR-0724: The errors of the special functions are measured with ball arithmetic

- Status: Accepted
- Date: 2026-12-29
- Builds on: ADR-0352, ADR-0482, ADR-0711, ADR-0718

## Context

Quantiles, tests and intervals rest on the incomplete gamma and beta functions. Until now these were compared
with references of 50 to 80 digits at some thousand points, chosen by the person who wrote the code. ADR-0718
made the functions fast enough for a hundred thousand points each. The library Arb gives a reference with a
proved bound for every one of them.

The first runs found errors that no test had seen. The incomplete beta function was off by up to 17,000 units of
`2^-53` for a large shape beside a small one, the upper incomplete gamma function by 434. A far tail was five
times too small. A probability changed with the precision that the calling program had set for `decimal`. The
logarithm of a Student tail was minus infinity for more than `1e8` degrees of freedom.

## Decision

1. **A tool measures, and its result is part of the repository.** `tools/special_function_errors.py` draws the
   arguments without a look at the results, compares at 100,000 points for each function, and stores the hardest
   point of every region with its exact value. The test evaluates the functions there again. The table and the
   reasons for the largest errors are in
   [special-functions.md](../research/computing-core/special-functions.md).
2. **Errors are also counted per `1 + c`**, with the condition number `c` of the argument, so a far tail and a
   root can be judged.
3. **The incomplete beta function uses the even part of its continued fraction** (EQ-NUM-BETA-004). Near the
   mean of large shapes the first denominators of the old fraction were differences that lost a factor `a` of
   their digits. The first denominator of the new one is formed in double-double arithmetic. For `b <= 1` a
   power series replaces every difference from one.
4. **The expansion for one very large shape** does not stop where its terms grow. Its factor in front is written
   around the centre (EQ-NUM-BETA-005), where all terms are small, and the rounding error of its argument is put
   back.
5. **`Q(a, x)` is formed without a difference from one up to `a = 0.8`**, not only up to 0.05. The logarithm of
   the gamma function between 1.5 and 2.5 has its own series (EQ-NUM-GAMMA-005).
6. **Digamma and trigamma functions** take ten terms of their series instead of six, and `log x - psi(x)` is
   lifted without the logarithm.
7. **Logarithms of tails switch at the smallest normal double.** Below it `log_cdf` and `log_sf` do not use the
   probability. The switch was `1e-314`, because the first version of the other route was less accurate at some
   points above it. Its exponents come in double-double arithmetic now and its largest error is three units in
   the last place of the logarithm, so the exception for Student laws with many degrees of freedom is gone too.
8. **The table of logarithms has its own decimal context.**

The kernels do the same steps, so they return the same bits. Python answers alone only outside of the range
where the products of the double-double arithmetic are normal numbers.

## Consequences

Last digits of probabilities, quantiles, p-values and intervals change for gamma, beta, Student, Fisher,
binomial and Poisson laws. In common ranges the change is some units of `2^-53`. Stored digests of these cases
were formed again.

Quantiles of beta, Student and Fisher laws take 0.87 to 1.0 times as long as before with the kernels, and 0.64
to 1.05 times without them.

## Evidence

- 29 functions were compared at 100,000 points each, twice. The largest errors of the lower and upper incomplete
  gamma function and of the incomplete beta function are 14, 95 and 67 units, and 8, 34 and 24 units for each
  unit of `1 + c`. With the code before, 20,000 points gave 11, 289 and 13,547.
- The even part and the original fraction have the same convergents, compared in rational arithmetic. The
  coefficients of the new series are compared with sums that are formed by the formula of Euler and Maclaurin,
  and the ratio around the centre with products of rational numbers.
- 75,000 random calls give the same bits in Python and in the kernels. Seven errors planted in the C file and
  eleven in Python are found.

## Alternatives

- **Correctly rounded functions** through arithmetic with 40 digits. They would cost a hundred times as much for
  a gain that disappears in the first operation on the result.
- **The uniform expansion for two large shapes** in more places. The new fraction needs fewer steps than before
  and has smaller errors.
- **A proved bound for the error.** It would need interval arithmetic for every branch, and an analysis of every
  expansion that is cut off.
