# ADR-0711: Both tails of the normal distribution function

- Status: Accepted
- Date: 2026-12-28
- Builds on: ADR-0699

## Context

The whole test suite ran on Python 3.14 for the first time, and one density of a skew normal
error had other digits than on Python 3.13. The cause is in the standard library.
`statistics.NormalDist.cdf` forms `(1 + erf(z / sqrt 2)) / 2` up to version 3.13 and
`erfc(-z / sqrt 2) / 2` from version 3.14 on. The error of the first formula is about `1e-17`
for every `z`. For a probability in the lower tail that is a large part of the result:

| z | Relative error up to Python 3.13 |
|---:|---:|
| -5 | 4e-11 |
| -6 | 1e-10 |
| -7 | 2e-6 |
| -8 | 2 % |
| -8.3 | 7 %, and zero below |

33 modules asked this function 93 times. So with Python 3.11 to 3.13 a linear limit state with
the reliability index 9 had the probability of failure 0, an early look at a trial spent no error,
and an item far below its limits conformed with the probability 0. Nothing pointed to it.

The library had an accurate function already (`core._scalar.normal_cdf`), and other modules used
it or one of their own.

## Decision

1. **One law for all.** `core._scalar.STANDARD_NORMAL` is a `NormalDist` whose `cdf` is
   `normal_cdf`. Its relative error is below `4e-16` down to `z = -37.5`. 32 of the 33 modules use
   it. The other one asks for the levels of one standard deviation only.
2. **Differences keep both tails.** `STANDARD_NORMAL.between(low, high)` is
   `Phi(high) - Phi(low)`; for two positive limits it uses the mirrored ones. Sixteen
   differences call it. So an item that is too small by nine standard deviations and one that is
   too large by as much have the same probability to conform.
3. **Upper tails are not one minus a probability.** Six probabilities of large values that were
   `1 - F(x)` come from the survival function of the law: p-values of pose graphs, of the
   normal law on groups, of the analysis of measuring systems and of non-inferiority, and
   the tail of a binomial test.
4. **A test reads the source.** No other module may ask `NormalDist().cdf`.

## Consequences

- Results in the middle change in the last digit at most. Results in the tails change where they
  were wrong:

| | Before | Now |
|---|---:|---:|
| Probability of failure, reliability index 7 | 1.27980959e-12 | 1.27981254e-12 |
| Reliability index 8 | 6.106e-16 | 6.221e-16 |
| Reliability index 9 | 0 | 1.129e-19 |
| Error spent at 5 % of the information (O'Brien and Fleming) | 0 | 1.864e-18 |
| Expected loss of the rejection of an item 9 standard deviations outside | 0 | 2.257e-19 |

- Two tests had formed their expected values with the inaccurate formula as well. They use `erfc`
  now.
- The sampling error of a simulation is much larger than these differences. They matter for
  results in closed form, for products of many probabilities and for logarithms.
