# Errors of the special functions and of the laws

How far are the probabilities, quantiles, densities and moments of the library from the exact numbers? This page
has the answer for 100,000 points of each function, and says which part of it is promised. The decisions behind
it are [ADR-0724](../../adr/ADR-0724-errors-of-the-special-functions.md), for moments and entropies
[ADR-0725](../../adr/ADR-0725-moments-and-entropies-in-closed-form.md), and for noncentral laws
[ADR-0726](../../adr/ADR-0726-quadratic-forms-from-one-integral.md).

## How it was measured

The reference is ball arithmetic ([REF-JOHANSSON-2017](../../references.md#ref-johansson-2017)): the library Arb
returns a number together with a bound that is proved to hold the exact value.
`tools/special_function_errors.py` raises its precision until this bound is below `1e-22` of the value. The
arguments are doubles, and the reference is formed for exactly these doubles.

```bash
python tools/special_function_errors.py --points 100000 --out errors.json   # needs python-flint
python tools/special_function_errors.py --page errors.json                  # writes the table below
```

Two numbers are kept for every point.

- **The relative error** in units of `2^-53`, about `1.1e-16`. A correctly rounded result has at most one unit.
- **The same divided by `1 + c`**, where `c` is the condition number: the relative change of the value for a
  relative change of the argument. Far out in a tail `c` is large, and near a root it has no limit. An argument
  that was rounded once already causes an error of `c` units there, so a function cannot be asked for more than
  a few units of this second kind.

An entropy, a skewness and an excess kurtosis can be zero for no particular reason. Their errors are divided by
one where the number itself is smaller.

The noncentral laws are formed as `exp` of an exponent in doubles. One unit of an exponent of 400 is 400 units of
the probability. So `c` is the larger one of the condition number and `|log P|` for them, and the condition
number of a quantile is multiplied by `1 + |log p|`.

The arguments cover the whole range on purpose: common shapes and points near the middle of a law, shapes from
`1e-275` to `1e12`, points up to 37 standard deviations from the middle and at any distance from an end. A point
is drawn without a look at the result, and all points count. Where no reference is formed in 512 bits, for
instance if the value is below `1e-290`, the point is left out and counted. The hardest point of every region,
with its exact value, is stored in `benchmarks/results/special_function_errors.json`.
`tests/test_special_function_errors.py` evaluates the functions there again, in Python and in compiled code, and
compares the errors with the limits.

## Results

<!-- table: begin -->
| Function | Points | Largest error | The same per `1 + c` | Mean |
|---|---:|---:|---:|---:|
| `regularized_gamma_p` | 99,876 | 12 | 7.6 | 0.9 |
| `regularized_gamma_q` | 99,175 | 74 | 27.1 | 1.5 |
| `regularized_beta` | 99,825 | 66 | 23.9 | 1.5 |
| normal tail | 99,766 | 5 | 1.1 | 0.4 |
| log of the normal tail | 94,872 | 4 | 1.8 | 0.5 |
| digamma | 100,000 | 4,863 | 2.8 | 1.3 |
| `log_minus_digamma` | 100,000 | 18 | 8.6 | 1.0 |
| trigamma | 100,000 | 7 | 2.3 | 0.8 |
| polygamma | 100,000 | 12 | 1.9 | 0.8 |
| airy, value | 99,958 | 1,385,195 | 14.4 | 139.7 |
| airy, slope | 100,000 | 407,250 | 11.1 | 131.2 |
| `stirling_error` | 100,000 | 18,179 | 9,091.0 | 496.7 |
| log1pmx | 100,000 | 4 | 1.5 | 0.7 |
| `StudentT.sf` | 100,000 | 954 | 13.1 | 4.1 |
| `FisherF.sf` | 99,995 | 2,780 | 20.7 | 4.0 |
| `Poisson.cdf` | 100,000 | 34 | 11.6 | 0.7 |
| `Binomial.cdf` | 100,000 | 199 | 19.3 | 1.7 |
| `Gamma.log_cdf` | 99,386 | 88 | 31.2 | 1.0 |
| `Gamma.log_sf` | 99,693 | 21 | 12.2 | 0.8 |
| `Beta.log_cdf` | 98,786 | 66 | 23.8 | 1.4 |
| `Beta.log_sf` | 97,023 | 72 | 13.2 | 1.5 |
| `StudentT.log_sf` | 100,000 | 179 | 11.6 | 1.9 |
| `Gamma.pdf` | 99,973 | 58,401 | 712.6 | 58.3 |
| `Beta.pdf` | 99,946 | 4,289 | 2,015.3 | 70.7 |
| `StudentT.pdf` | 100,000 | 1,795 | 1,078.1 | 28.2 |
| `Gamma.quantile` | 89,950 | 9,567 | 531.1 | 25.4 |
| `Beta.quantile` | 84,757 | 163,263 | 764.9 | 36.9 |
| `StudentT.quantile` | 90,746 | 154,596 | 1,015.6 | 55.6 |
| `FisherF.quantile` | 84,465 | 232,325 | 1,011.3 | 51.4 |
| `Weibull.std` | 100,000 | 198 | 7.9 | 6.9 |
| `Weibull.skewness` | 100,000 | 40 | 10.9 | 3.4 |
| `Weibull.kurtosis` | 100,000 | 170 | 82.0 | 8.1 |
| `GeneralizedExtremeValue.mean` | 100,000 | 376 | 11.6 | 3.4 |
| `GeneralizedExtremeValue.std` | 100,000 | 135 | 15.2 | 1.5 |
| `GeneralizedExtremeValue.skewness` | 100,000 | 16 | 12.4 | 1.8 |
| `GeneralizedExtremeValue.kurtosis` | 100,000 | 185 | 89.2 | 5.5 |
| `Beta.skewness` | 99,845 | 5 | 4.5 | 0.9 |
| `Beta.kurtosis` | 99,979 | 1 | 1.0 | 0.4 |
| `Beta.entropy` | 100,000 | 22 | 19.3 | 1.4 |
| `Gamma.entropy` | 100,000 | 10 | 5.6 | 0.9 |
| `FisherF.entropy` | 100,000 | 1,037 | 14.4 | 1.7 |
| `StudentT.entropy` | 100,000 | 13 | 12.0 | 1.1 |
| `TruncatedNormal.mean` | 97,891 | 5,233 | 96.3 | 1.9 |
| `TruncatedNormal.std` | 100,000 | 74 | 44.4 | 1.6 |
| `TruncatedNormal.skewness` | 100,000 | 25 | 24.8 | 4.2 |
| `TruncatedNormal.kurtosis` | 100,000 | 55 | 54.3 | 7.3 |
| `TruncatedNormal.entropy` | 100,000 | 14 | 11.4 | 1.2 |
| `Triangular.cdf` | 100,000 | 3 | 1.6 | 0.4 |
| noncentral chi-square tail | 92,867 | 4,378 | 11.9 | 78.4 |
| noncentral chi-square density | 88,992 | 4,202 | 31.7 | 76.8 |
| noncentral chi-square quantile | 99,820 | 1,930 | 7.7 | 10.5 |
| `noncentral_f_sf` | 90,582 | 3,307 | 12.8 | 22.0 |
| tail of a sum of exponentials | 94,091 | 3,866 | 7.2 | 28.0 |
| tail of exponential plus normal | 86,524 | 3,794 | 7.7 | 66.6 |
<!-- table: end -->

A second run with other random numbers gave the same picture. The largest error per `1 + c` of the incomplete
gamma and beta functions changed by at most the factor 1.3, and that of any function by at most 1.6.

## What was wrong before

The code before ADR-0724 was measured too, at 20,000 points of each function. Largest errors, in the same units:

| Function | Before | Now | Per `1 + c`, before | Now |
|---|---:|---:|---:|---:|
| `regularized_beta` | 13,547 | 66 | 5,200 | 23.9 |
| `regularized_gamma_q` | 289 | 74 | 113 | 27.1 |
| `Beta.log_cdf` | 29,904 | 66 | 18,350 | 23.8 |
| `FisherF.sf` | 13,923 | 2,780 | 7,593 | 20.7 |
| `StudentT.sf` | 11,317 | 954 | 1,932 | 13.1 |
| `StudentT.log_sf` | 7,125 | 179 | 1,018 | 11.6 |
| `Binomial.cdf` | 6,484 | 199 | 919 | 19.3 |
| `Gamma.log_cdf` | 612 | 88 | 611 | 31 |
| `Gamma.log_sf` | 788 | 21.4 | 376 | 12.2 |
| digamma | 39,052 | 4,863 | 8.6 | 2.8 |
| `log_minus_digamma` | 217 | 17.6 | 108 | 8.6 |
| trigamma | 96 | 6.7 | 47 | 2.3 |

The other functions changed little or not at all.

Two results were wrong in all digits, or changed without a visible reason:

- **A far lower tail of the incomplete beta function for large shapes.** `I_x(a, b)` with `a = 12515.9`, `b =
  1489.3` and `x = 0.8045` is `3.2757e-180`; the function returned `6.8e-181`. The expansion for large shapes
  ended where its terms begin to grow. They grow at first when the point is far from the mean, and fall again.
- **Probabilities depended on the context of the module `decimal`.** The logarithms behind the exponents are
  built from a table that was formed with `Decimal`, in the precision that the calling program had chosen. After
  `getcontext().prec = 6` a gamma law gave 0.0218201 instead of 0.0218182.

And the logarithm of some tails was minus infinity although it is an ordinary number:
`StudentT(1e10).log_sf(40)` is -804.608.

### Moments and entropies

The code before ADR-0725 was run at the points of the same campaign, 1,000 of them or as many as it could do in
a minute. A result counts as wrong if it is off by more than `1e-9`.

| Property | Points | No number | Later than 2 s | Wrong | Largest error |
|---|---:|---:|---:|---:|---:|
| `Weibull.std` | 1,000 | 0 | 0 | 235 | 8e6 |
| `Weibull.skewness` | 1,000 | 171 | 0 | 67 | 1 |
| `Weibull.kurtosis` | 1,000 | 170 | 0 | 72 | 3 |
| `Beta.skewness` | 114 | 1 | 21 | 3 | 1e-7 |
| `Beta.kurtosis` | 123 | 1 | 20 | 6 | 1e-3 |
| `Gamma.entropy` | 1,000 | 228 | 0 | 0 | 4e-11 |
| `FisherF.entropy` | 129 | 33 | 28 | 2 | 5e-7 |
| `StudentT.entropy` | 1,000 | 0 | 0 | 136 | 5e-4 |
| `TruncatedNormal.mean` | 1,000 | 0 | 0 | 16 | 6e-9 |
| `TruncatedNormal.std` | 1,000 | 0 | 0 | 115 | 2e4 |
| `TruncatedNormal.skewness` | 1,000 | 27 | 0 | 94 | 28 |
| `TruncatedNormal.kurtosis` | 1,000 | 28 | 0 | 93 | 300 |
| `Triangular.cdf` | 1,000 | 0 | 0 | 66 | 2e-3 |

The moments of the extreme-value law and the entropies of the beta and the truncated normal law were right. The
points include shapes of `1e12` and intervals of `1e-4` on purpose, so the shares say nothing about ordinary use.

## Why the largest errors are where they are

- **Incomplete gamma function.** `Q(a, x)` for `a < 1` is a sum of two terms that cancel to about a tenth. Near
  `x = a` for shapes above 20 it comes from an expansion whose argument is `(x - a)/sqrt(a)`.
- **Incomplete beta function.** For `b <= 1` and a point where `y (a + 1)` is near its largest value, two terms
  cancel to a tenth. The continued fraction adds about one unit for each of its steps.
- **Digamma and Airy functions** have roots. The absolute error stays small there; the relative one does not.
- **`stirling_error`** is a small correction, `1/(12 a)`, that is added to larger numbers. Between 1 and 15 it
  is formed as a difference with an absolute error of up to 80 units, and nothing better is needed where it is
  used.
- **Densities** are `exp` of a logarithm that is formed in doubles. If the logarithm is -400, one unit of it is
  400 units of the density.
- **Quantiles** are found by a search on the logarithm of the point. For a quantile of `1e-130` that logarithm
  is -300, with the same effect.
- **Moments of the Weibull and the extreme-value law.** The fourth central moment is of the order `h^4` for the
  exponent `h`. Just beyond `h = 1/8`, where the power series ends, it is formed from double-double numbers of
  the size of one, and 80 units are left.
- **Mean of a truncated normal law.** For an interval that is nearly symmetric the mean is close to zero, and the
  two densities at the ends nearly cancel. The absolute error stays small.
- **Arguments below `1e-280`.** The double-double arithmetic of the exponents needs numbers whose products do
  not underflow. Smaller shapes and points use doubles, with errors up to 700 units. The table does not contain
  them.

## What is promised

The limits of the test: they are above the largest errors of both runs, and a change of the code that exceeds
them fails. No bound is proved. The words "at most" in the documentation of a function mean this measurement.

| Function | Limit | Limit per `1 + c` |
|---|---:|---:|
| `regularized_gamma_p`, `log_minus_digamma` | 30 | 30 |
| `regularized_gamma_q` | 150 | 50 |
| `regularized_beta` | 120 | 40 |
| normal tail, log of the normal tail | 8 | 8 |
| digamma | none | 10 |
| trigamma | 15 | 15 |
| polygamma | 20 | 15 |
| airy, value, airy, slope | none | 20 |
| `stirling_error` | none | none |
| log1pmx | 6 | 6 |
| `StudentT.sf`, `FisherF.sf`, `Gamma.log_cdf`, `Gamma.log_sf`, `Beta.log_cdf`, `Beta.log_sf`, `StudentT.log_sf` | none | 40 |
| `Poisson.cdf`, `Binomial.cdf` | none | 60 |
| `Gamma.pdf`, `Beta.pdf`, `StudentT.pdf` | none | 4,000 |
| `Gamma.quantile`, `Beta.quantile`, `StudentT.quantile`, `FisherF.quantile` | none | 2,000 |
| `Weibull.std`, `Weibull.skewness` | none | 40 |
| `GeneralizedExtremeValue.mean`, `GeneralizedExtremeValue.std`, `GeneralizedExtremeValue.skewness` | none | 40 |
| `Beta.skewness`, `Beta.kurtosis` | none | 40 |
| `Beta.entropy`, `Gamma.entropy`, `FisherF.entropy`, `StudentT.entropy`, `TruncatedNormal.entropy` | none | 40 |
| `TruncatedNormal.skewness` | none | 60 |
| `TruncatedNormal.std` | none | 100 |
| `TruncatedNormal.kurtosis` | none | 120 |
| `Weibull.kurtosis`, `GeneralizedExtremeValue.kurtosis`, `TruncatedNormal.mean` | none | 200 |
| `Triangular.cdf` | none | 10 |
| noncentral chi-square tail, `noncentral_f_sf`, tail of a sum of exponentials, tail of exponential plus normal | none | 25 |
| noncentral chi-square quantile | none | 40 |
| noncentral chi-square density | none | 80 |

Not covered: the noncentral `t` law, multivariate laws other than balls, the studentized range, and functions of
other packages that have their own series.
