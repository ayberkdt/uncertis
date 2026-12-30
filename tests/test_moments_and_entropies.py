"""Skewness, kurtosis and entropy of the laws in closed form (ADR-0725).

The references are formed in rational arithmetic from the raw moments wherever these
are rational numbers. The moments behind gamma functions are compared with ball
arithmetic in ``tests/test_special_function_errors.py``; here special shapes and the old
quadrature stand beside them.
"""

from __future__ import annotations

import contextlib
import math
import random
import unittest
from collections.abc import Sequence
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from typing import Any
from unittest import mock

from uncertis.stats import distributions as d
from uncertis.stats.distributions import _moments as moments
from uncertis.stats.distributions import _special as special
from uncertis.stats.distributions._base import (
    ContinuousDistribution,
    DiscreteDistribution,
)
from uncertis.stats.inference.estimation import moments as moment_fitting
from uncertis.stats.information import differential_entropy

ZETA_3 = 1.2020569031595942
UNIT = 2.0**-53


def root(value: Fraction) -> Decimal:
    """Return a square root with fifty digits."""
    return (Decimal(value.numerator) / Decimal(value.denominator)).sqrt()


def shapes(raw: Sequence[Fraction]) -> tuple[float, float]:
    """Return the skewness and the excess kurtosis from four raw moments."""
    first, second, third, fourth = raw
    variance = second - first**2
    skew = third - 3 * first * second + 2 * first**3
    peak = fourth - 4 * first * third + 6 * first**2 * second - 3 * first**4
    with localcontext(Context(prec=50)):
        top = Decimal(skew.numerator) / Decimal(skew.denominator)
        size = Decimal(variance.numerator) / Decimal(variance.denominator)
        skewness = float(top / (size * root(variance)))
    return skewness, float(peak / variance**2 - 3)


def rising(a: Fraction, k: int) -> Fraction:
    """Return ``a (a + 1) ... (a + k - 1)``."""
    return math.prod((a + j for j in range(k)), start=Fraction(1))


def from_factorial(factorial: Sequence[Fraction]) -> list[Fraction]:
    """Return raw moments from the factorial ones."""
    one, two, three, four = factorial
    return [
        one,
        two + one,
        three + 3 * two + one,
        four + 6 * three + 7 * two + one,
    ]


def falling(a: int, k: int) -> int:
    """Return ``a (a - 1) ... (a - k + 1)``."""
    return math.prod(a - j for j in range(k))


class Rational(unittest.TestCase):
    """Laws whose moments are rational functions of their parameters."""

    def compare(self, law: Any, raw: Sequence[Fraction], units: float = 8.0) -> None:
        """Compare both numbers in units of the last place."""
        for name, exact in zip(("skewness", "kurtosis"), shapes(raw), strict=True):
            with self.subTest(law=law, name=name):
                size = units * UNIT * abs(exact)
                self.assertLessEqual(abs(getattr(law, name) - exact), size + 1e-300)

    def test_gamma_and_beta(self) -> None:
        """Random shapes from a thousandth to a quadrillion."""
        stream = random.Random(1)
        for _ in range(60):
            a, b = (10.0 ** stream.uniform(-3.0, 15.0) for _ in range(2))
            p, q = Fraction(a), Fraction(b)
            self.compare(d.Gamma(a, 1.0), [rising(p, k) for k in range(1, 5)])
            half = [2**k * rising(p / 2, k) for k in range(1, 5)]
            self.compare(d.ChiSquare(a), half)
            beta = [rising(p, k) / rising(p + q, k) for k in range(1, 5)]
            self.compare(d.Beta(a, b), beta, units=16.0)

    def test_fisher(self) -> None:
        """The moments exist for eight and more degrees of freedom."""
        stream = random.Random(2)
        for _ in range(60):
            a = 10.0 ** stream.uniform(-2.0, 12.0)
            b = 8.0 + 10.0 ** stream.uniform(-3.0, 9.0)
            p, q = Fraction(a) / 2, Fraction(b) / 2
            raw = [
                (q / p) ** k * rising(p, k) / math.prod(q - j for j in range(1, k + 1))
                for k in range(1, 5)
            ]
            self.compare(d.FisherF(a, b), raw, units=16.0)
        for law, skewness, kurtosis in (
            (d.FisherF(3.0, 4.0), math.nan, math.nan),
            (d.FisherF(3.0, 5.0), math.inf, math.inf),
            (d.FisherF(3.0, 6.0), math.inf, math.inf),
        ):
            self.assertEqual(str(law.skewness), str(skewness))
            self.assertEqual(str(law.kurtosis), str(kurtosis))
        self.assertTrue(math.isfinite(d.FisherF(3.0, 7.0).skewness))
        self.assertEqual(d.FisherF(3.0, 8.0).kurtosis, math.inf)

    def test_generalized_pareto(self) -> None:
        """Also for a shape that leaves nothing but the exponential law."""
        stream = random.Random(3)
        chosen = [0.0, 1e-300, -1e-17, 0.2499, -0.355, -0.5, -1.0, -3.0]
        chosen += [stream.uniform(-2.0, 0.25) for _ in range(30)]
        for xi in chosen:
            x = Fraction(xi)
            raw = [
                math.factorial(k) / math.prod(1 - j * x for j in range(1, k + 1))
                for k in range(1, 5)
            ]
            self.compare(d.GeneralizedPareto(0.0, 1.0, xi), raw, units=12.0)
            other = d.GeneralizedPareto(1e6, 1e-9, xi)
            self.assertEqual(other.skewness, d.GeneralizedPareto(0, 1, xi).skewness)
        law = d.GeneralizedPareto(0.0, 1.0, 0.3)
        self.assertTrue(math.isfinite(law.skewness))
        self.assertEqual(law.kurtosis, math.inf)
        law = d.GeneralizedPareto(0.0, 1.0, 0.4)
        self.assertEqual((law.skewness, law.kurtosis), (math.inf, math.inf))
        law = d.GeneralizedPareto(0.0, 1.0, 0.5)
        self.assertTrue(math.isnan(law.skewness) and math.isnan(law.kurtosis))

    def test_laws_of_counts(self) -> None:
        """Up to a trillion trials, where a sum over all counts takes hours."""
        stream = random.Random(4)
        for _ in range(40):
            p = stream.choice((stream.random(), 10.0 ** stream.uniform(-12.0, 0.0)))
            p = stream.choice((p, 1.0 - p)) or 0.5
            x, n = Fraction(p), int(10.0 ** stream.uniform(0.0, 12.0))
            if x == 1:
                continue
            odds, count = (1 - x) / x, Fraction(n)
            trials = [falling(n, k) * x**k for k in range(1, 5)]
            waits = [math.factorial(k) * odds**k for k in range(1, 5)]
            several = [rising(count, k) * odds**k for k in range(1, 5)]
            events = [Fraction(p * n) ** k for k in range(1, 5)]
            self.compare(d.Bernoulli(p), [x] * 4)
            self.compare(d.Binomial(n, p), from_factorial(trials))
            self.compare(d.Geometric(p), from_factorial(waits))
            self.compare(d.NegativeBinomial(n, p), from_factorial(several))
            self.compare(d.Poisson(p * n), from_factorial(events))

    def test_hypergeometric(self) -> None:
        """All small populations, and some of a trillion."""
        stream = random.Random(5)
        cases = [
            (size, marked, drawn)
            for size in range(1, 9)
            for marked in range(size + 1)
            for drawn in range(size + 1)
        ]
        for _ in range(30):
            size = int(10.0 ** stream.uniform(1.0, 12.0))
            cases.append((size, stream.randint(0, size), stream.randint(0, size)))
        for size, marked, drawn in cases:
            law = d.Hypergeometric(size, marked, drawn)
            if marked in (0, size) or drawn in (0, size):
                self.assertTrue(math.isnan(law.skewness) and math.isnan(law.kurtosis))
                continue

            factorial = [
                Fraction(falling(marked, k) * falling(drawn, k), falling(size, k))
                if k <= size
                else Fraction(0)
                for k in range(1, 5)
            ]
            self.compare(law, from_factorial(factorial))

    def test_pert_with_nearly_equal_shapes(self) -> None:
        """The skewness follows from the exact shapes, not from the rounded ones."""
        for low, mode, high, weight in (
            (-613.0494236916419, -542.0364948334199, -528.6449643863093, 0.00135),
            (0.0, 0.3, 1.0, 4.0),
            (1e6, 1e6 + 0.25, 1e6 + 1.0, 1e-9),
        ):
            law = d.PERT(low, mode, high, weight)
            share = Fraction(weight) / (Fraction(high) - Fraction(low))
            a = 1 + share * (Fraction(mode) - Fraction(low))
            b = 1 + share * (Fraction(high) - Fraction(mode))
            raw = [rising(a, k) / rising(a + b, k) for k in range(1, 5)]
            self.compare(law, raw)
            exact = (raw[1] - raw[0] ** 2) * (Fraction(high) - Fraction(low)) ** 2
            self.assertLess(abs(law.variance / float(exact) - 1.0), 8 * UNIT)

    def test_values_that_do_not_fit(self) -> None:
        """A finite number beyond the range of floats is an error, not infinity."""
        for law, name in (
            (d.Gamma(1e-320, 1.0), "kurtosis"),
            (d.ChiSquare(1e-320), "kurtosis"),
            (d.Poisson(1e-320), "kurtosis"),
            (d.Bernoulli(1e-320), "kurtosis"),
            (d.LogNormal(0.0, 30.0), "skewness"),
            (d.LogNormal(0.0, 30.0), "kurtosis"),
            (d.Weibull(1e-3, 1.0), "skewness"),
            (d.Weibull(1e-3, 1.0), "kurtosis"),
        ):
            with self.subTest(law=law), self.assertRaises(OverflowError):
                getattr(law, name)


class PowersOfAnExponential(unittest.TestCase):
    """Weibull and extreme-value laws."""

    def test_factorials(self) -> None:
        """For whole exponents all gamma functions are factorials.

        The library uses that up to 32. The formula for all other exponents has to give
        the same numbers, up to its rounding errors.
        """
        for h in (1.0, 2.0, 3.0, 7.0, 32.0, 40.0):
            raw = [Fraction(math.factorial(int(h) * k)) for k in range(1, 5)]
            skewness, kurtosis = shapes(raw)
            square = float((raw[1] / raw[0] ** 2 - 1) / int(h) ** 2)
            general = mock.patch.object(moments, "_whole_moments", lambda h: None)
            for way in (contextlib.nullcontext(), general):
                exact = way is not general and h <= 32.0
                limit = 2 * UNIT if exact else 16 * UNIT
                with self.subTest(h=h, exact=exact), way:
                    for found, expected in (
                        (moments.power_skewness(h), skewness),
                        (moments.power_kurtosis(h), kurtosis),
                        (moments.power_variance(h), square),
                    ):
                        self.assertLess(abs(found / expected - 1), limit)

    def test_an_exponential_law_in_other_names(self) -> None:
        """The moments of a Weibull law with the shape one are those exactly."""
        plain, shaped = d.Exponential(0.25), d.Weibull(1.0, 4.0)
        reverse = d.GeneralizedExtremeValue(0.0, 4.0, -1.0)
        self.assertEqual((shaped.mean, shaped.std, shaped.variance), (4.0, 4.0, 16.0))
        self.assertEqual((plain.std, plain.variance), (4.0, 16.0))
        for law, sign in ((plain, 1.0), (shaped, 1.0), (reverse, -1.0)):
            self.assertEqual((law.skewness, law.kurtosis), (2.0 * sign, 6.0))
        self.assertEqual((reverse.std, reverse.variance), (4.0, 16.0))

    def test_known_laws(self) -> None:
        """Rayleigh and Gumbel laws are special cases."""
        rayleigh, half = d.Rayleigh(1.0), d.Weibull(2.0, math.sqrt(2.0))
        self.assertAlmostEqual(half.skewness, rayleigh.skewness, delta=2e-15)
        self.assertAlmostEqual(half.kurtosis, rayleigh.kurtosis, delta=1e-14)
        self.assertAlmostEqual(half.entropy, rayleigh.entropy, delta=1e-15)
        limit = 12.0 * math.sqrt(6.0) * ZETA_3 / math.pi**3
        self.assertAlmostEqual(d.Gumbel(0.0, 1.0).skewness, limit, delta=4e-16)
        self.assertEqual(
            d.Gumbel(0.0, 1.0, "min").skewness, -d.Gumbel(0.0, 1.0).skewness
        )
        for xi in (0.0, 1e-300, -1e-12):
            law = d.GeneralizedExtremeValue(3.0, 2.0, xi)
            self.assertAlmostEqual(law.skewness, limit, delta=1e-11)
            self.assertAlmostEqual(law.kurtosis, 2.4, delta=1e-10)
            self.assertAlmostEqual(law.std, 2.0 * math.pi / math.sqrt(6.0), places=11)
        self.assertAlmostEqual(d.Weibull(1e12, 1.0).skewness, -limit, delta=1e-10)

    def test_a_narrow_law_has_a_variance(self) -> None:
        """``Gamma(1 + 2h) - Gamma(1 + h)^2`` is zero in doubles for these."""
        for shape in (1e5, 1e8, 1e12):
            law = d.Weibull(shape, 4.0)
            expected = 4.0 * math.pi / math.sqrt(6.0) / shape
            self.assertLess(abs(law.std / expected - 1.0), 3.0 / shape)
            self.assertLess(abs(law.variance / expected**2 - 1.0), 6.0 / shape)
        self.assertGreater(d.Weibull(1e200, 1.0).std, 1e-200)

    def test_both_sides_of_the_switches(self) -> None:
        """The series and the double-double route agree where one follows the other."""
        step = moments._SERIES_STEP
        for sign in (-1.0, 1.0):
            inside, outside = sign * step, sign * math.nextafter(step, 1.0)
            for function in (moments.power_skewness, moments.power_kurtosis):
                gap = abs(function(inside) - function(outside))
                self.assertLess(gap, 2e-14 * (1.0 + abs(function(inside))))
        for h in (-0.25, 0.25, 1.0, 85.0):
            beyond = math.nextafter(h, math.copysign(math.inf, h))
            ratio = moments.power_variance(h) / moments.power_variance(beyond)
            self.assertLess(abs(ratio - 1.0), 3e-13)
        for t in (-0.5, 0.5, 1.5):
            for near in (math.nextafter(t, -1.0), math.nextafter(t, 9.0)):
                gap = moments.log_gamma_shift(near) - math.lgamma(1.0 + t)
                self.assertLess(abs(gap), 1e-15)

    def test_moments_that_diverge(self) -> None:
        """Infinite and undefined ones, as for the generalized Pareto law."""
        law = d.GeneralizedExtremeValue
        self.assertTrue(math.isfinite(law(0.0, 1.0, 0.33333).skewness))
        self.assertEqual(law(0.0, 1.0, 0.34).skewness, math.inf)
        self.assertEqual(law(0.0, 1.0, 0.25).kurtosis, math.inf)
        for name in ("skewness", "kurtosis"):
            self.assertTrue(math.isnan(getattr(law(0.0, 1.0, 0.5), name)))

    def test_method_of_moments_for_narrow_laws(self) -> None:
        """The shape comes back; its third and fourth moments have the right size."""
        for shape in (0.5, 3.0, 40.0, 1e4, 9e5):
            target = moment_fitting._weibull_forward((shape, 2.0))
            found, scale = moment_fitting._weibull_inverse(target)
            self.assertLess(abs(found / shape - 1.0), 1e-12)
            self.assertLess(abs(scale / 2.0 - 1.0), 1e-12)
        size = 2.0 / 1e4
        third = moment_fitting._weibull_central((1e4, 2.0), 3)
        fourth = moment_fitting._weibull_central((1e4, 2.0), 4)
        self.assertAlmostEqual(third / size**3, -2.0 * ZETA_3, delta=3e-3)
        self.assertAlmostEqual(fourth / size**4, 3 * math.pi**4 / 20, delta=2e-2)
        with self.assertRaises(ValueError):
            moment_fitting._weibull_central((2.0, 1.0), 5)


#: Laws of ordinary size, for which the quadrature is accurate
ORDINARY = (
    *(d.Normal(3.0, 2.0), d.Uniform(-1.0, 4.0), d.Exponential(2.5)),
    *(d.Gamma(2.5, 0.5), d.ChiSquare(7.0), d.Beta(2.0, 5.5), d.FisherF(6.0, 30.0)),
    *(d.LogNormal(0.5, 0.4), d.Logistic(1.0, 0.7), d.Gumbel(1.0, 2.0)),
    *(d.Gumbel(1.0, 2.0, "min"), d.Weibull(1.7, 3.0), d.Weibull(9.0, 3.0)),
    d.GeneralizedExtremeValue(0.0, 1.0, 0.05),
    d.GeneralizedExtremeValue(0.0, 1.0, -0.3),
    *(d.GeneralizedPareto(0.0, 1.0, -0.2), d.PERT(1.0, 2.0, 5.0)),
    *(d.TruncatedNormal(0.0, 1.0, -1.0, 2.0), d.TruncatedNormal(1.0, 2.0, 3.0, None)),
    *(d.TruncatedNormal(1.0, 2.0, None, -1.5), d.TruncatedNormal(0.0, 1.0, 0.5, 0.6)),
    *(d.StudentT(40.0, 1.0, 2.0), d.StudentT(5.5)),
)


class AgainstTheQuadrature(unittest.TestCase):
    """The generic methods of the base class still give the same for ordinary laws."""

    def test_shape_and_entropy(self) -> None:
        """Integrals over the quantile function."""
        for law in ORDINARY:
            for name, allowed in (("skewness", 1e-11), ("kurtosis", 1e-9)):
                generic = getattr(ContinuousDistribution, name).__get__(law)
                with self.subTest(law=law, name=name):
                    self.assertAlmostEqual(
                        getattr(law, name), generic, delta=allowed * (1 + abs(generic))
                    )
            with self.subTest(law=law, name="entropy"):
                generic = ContinuousDistribution.entropy.__get__(law)
                self.assertAlmostEqual(law.entropy, generic, delta=1e-11)

    def test_no_law_uses_it_any_more(self) -> None:
        """The quadrature is not asked."""
        with mock.patch(
            "uncertis.stats.distributions._base._quantile_integral",
            side_effect=AssertionError,
        ):
            for law in ORDINARY:
                self.assertTrue(math.isfinite(law.skewness + law.kurtosis))
                self.assertTrue(math.isfinite(law.entropy))

    def test_location_and_scale_change_no_shape(self) -> None:
        """A narrow law far from zero had wrong moments in some families."""
        for make in (
            lambda m, s: d.Normal(m, s),
            lambda m, s: d.Logistic(m, s),
            lambda m, s: d.Gumbel(m, s),
            lambda m, s: d.GeneralizedExtremeValue(m, s, 0.1),
            lambda m, s: d.GeneralizedPareto(m, s, 0.1),
            lambda m, s: d.Uniform(m, m + s),
        ):
            law, other = make(0.0, 1.0), make(-2914.0, 1e-9)
            self.assertEqual(law.skewness, other.skewness)
            self.assertEqual(law.kurtosis, other.kurtosis)
            expected = law.entropy + math.log(1e-9)
            self.assertAlmostEqual(other.entropy, expected, delta=1e-4)


class Entropies(unittest.TestCase):
    """Entropies in closed form and from few masses."""

    def test_student_near_the_normal_law(self) -> None:
        """The correction is ``1/nu`` to first order; it was ``-0.5`` for ``1e16``."""
        normal = d.Normal(0.0, 1.0).entropy
        for nu in (1e4, 1e8, 1e12, 1e16, 1e100, 1e300):
            gap = d.StudentT(nu).entropy - normal
            self.assertLess(abs(gap - 1.0 / nu), 3.0 / nu / nu + 5e-16, nu)
        inside, outside = d.StudentT(4.0), d.StudentT(math.nextafter(4.0, 0.0))
        self.assertAlmostEqual(inside.entropy, outside.entropy, delta=4e-15)

    def test_logarithms_that_cancel(self) -> None:
        """Shapes of moderate size, against ball arithmetic to an error of ``3e-15``.

        The terms ``x log x`` of these entropies go up to forty, and to ``1e13`` in the
        last lines.
        """
        for x, exact in (
            (2.0, 0.041340695955409294094),
            (3.75, 0.022170565446206110485),
            (9.5, 0.0087687001341393854630),
            (14.875, 0.0056013980133244442281),
            (40.0, 0.0020832899383024217487),
        ):
            self.assertAlmostEqual(special.stirling_remainder(x), exact, delta=1e-15)
        for law, exact in (
            (d.Beta(2.25, 4.0), -0.34758140218896925689),
            (d.Beta(14.5, 10.0), -0.91397750526109430806),
            (d.Beta(0.5, 7.0), -1.8940429420719691147),
            (d.StudentT(3.0), 1.7734775718632909481),
            (d.StudentT(4.0), 1.6817600168786663564),
            (d.StudentT(25.75), 1.4581405043891756631),
            (d.StudentT(29.5), 1.4531174686897687511),
            (d.FisherF(1.0, 3.0), 1.3227837161973457938),
            (d.FisherF(20.0, 25.0), 0.57381663815032567066),
            (d.FisherF(0.5, 60.0), -0.22531871025897311681),
            (d.FisherF(60.0, 0.5), 5.4234811363005154640),
            (d.FisherF(3.0, 1e9), 0.95550766976730213448),
            (d.FisherF(168550114823.0, 20.5), 0.32112248188969864604),
        ):
            with self.subTest(law=law):
                self.assertAlmostEqual(law.entropy, exact, delta=3e-15)
        self.assertAlmostEqual(
            d.Beta(1e12, 3.0).entropy, -25.783442605569537178, delta=1e-14
        )

    def test_the_information_package_has_the_same_numbers(self) -> None:
        """``differential_entropy`` is the property of the law."""
        for law in ORDINARY:
            if isinstance(law, d.TruncatedNormal):
                with self.assertRaises(TypeError):
                    differential_entropy(law)
            else:
                self.assertEqual(differential_entropy(law), law.entropy)

    def full(self, law: Any) -> float:
        """Return the entropy as a sum over all counts that matter."""
        terms = [p * math.log(p) for _, p in law._mass_points(law._counts())]
        return -math.fsum(terms)

    def test_few_masses_are_enough(self) -> None:
        """Binomial, Poisson and hypergeometric laws up to 2,000 deviations wide."""
        for law in (
            *(d.Poisson(0.2), d.Poisson(15.0), d.Poisson(70.0), d.Poisson(4e4)),
            *(d.Binomial(5, 0.2), d.Binomial(900, 0.97), d.Binomial(10**6, 0.004)),
            *(d.Hypergeometric(50, 10, 5), d.Hypergeometric(40000, 9000, 20000)),
            *(d.NegativeBinomial(60, 0.02), d.NegativeBinomial(4000, 0.3)),
        ):
            with self.subTest(law=law):
                self.assertAlmostEqual(law.entropy, self.full(law), delta=2e-14)
                self.assertLess(len(law._entropy_counts()), 400)

    def test_waiting_times(self) -> None:
        """The integral over the generating function, against the sum."""
        for r in (1, 2, 5, 20, 50):
            law = d.NegativeBinomial(r, 0.004)
            with self.subTest(r=r):
                expected = self.full(law)
                self.assertAlmostEqual(law.entropy, expected, delta=3e-13)
                direct = moments.waiting_time_entropy(r, 0.004)
                self.assertAlmostEqual(direct, expected, delta=3e-13)
        for p in (0.3, 1e-9):
            expected = d.Geometric(p).entropy
            self.assertAlmostEqual(
                moments.waiting_time_entropy(1, p), expected, delta=1e-13
            )
        self.assertEqual(d.NegativeBinomial(3, 1.0).entropy, 0.0)

    def test_wide_laws_are_quick_and_right(self) -> None:
        """Their entropy is that of a normal law and a small correction."""
        for law, correction in (
            (d.Poisson(1e12), -1.0 / 12e12),
            (d.Binomial(10**14, 0.3), 0.0),
            (d.Hypergeometric(10**12, 10**11, 10**10), 0.0),
        ):
            expected = d.Normal(0.0, law.std).entropy + correction
            with self.subTest(law=law):
                self.assertAlmostEqual(law.entropy, expected, delta=2e-9)

    def test_ends_of_the_unit_interval(self) -> None:
        """Bernoulli and geometric laws near certainty."""
        for p in (1e-300, 1e-20, 0.5, 1.0 - 2.0**-53):
            x = Fraction(p)
            with localcontext(Context(prec=60)):
                a = Decimal(x.numerator) / Decimal(x.denominator)
                b = 1 - a
                exact = (
                    float(-a * a.ln() - b * b.ln())
                    if b < 1
                    else p * (1.0 - math.log(p))
                )
            with self.subTest(p=p):
                self.assertLess(abs(d.Bernoulli(p).entropy / exact - 1.0), 4 * UNIT)
        self.assertEqual(d.Bernoulli(0.0).entropy, 0.0)
        self.assertEqual(d.Bernoulli(1.0).entropy, 0.0)
        self.assertEqual(d.Geometric(1.0).entropy, 0.0)
        with self.assertRaises(OverflowError):
            _ = d.Geometric(1e-310).skewness and d.NegativeBinomial(1, 5e-324).kurtosis
            _ = d.Bernoulli(5e-324).kurtosis

    def test_a_law_without_an_end(self) -> None:
        """An unknown range gives ``nan``, not the entropy of an empty sum."""

        class Endless(d.Poisson):
            """A law whose quantiles never come to an end."""

            def isf(self, probability: float) -> float:
                """Return infinity."""
                return math.inf

        counts = DiscreteDistribution._counts
        with mock.patch.object(Endless, "_entropy_counts", counts):
            self.assertTrue(math.isnan(Endless(3.0).entropy))


class TruncatedNormals(unittest.TestCase):
    """Moments of an interval far out in a tail."""

    def test_far_tails_are_exponential(self) -> None:
        """Beyond ``a`` the excess is close to an exponential law with rate ``a``."""
        for a in (30.0, 1e3, 1e6):
            law = d.TruncatedNormal(0.0, 1.0, a, None)
            mirrored = d.TruncatedNormal(0.0, 1.0, None, -a)
            small = 1.0 / a**2
            self.assertLess(abs(law.std * a - 1.0), 3.5 * small)
            self.assertLess(abs(law.skewness - 2.0), 9.0 * small + 1e-14)
            self.assertLess(abs(law.kurtosis - 6.0), 60.0 * small + 1e-13)
            self.assertLess(abs(law.entropy - (1.0 - math.log(a))), 3.0 * small + 1e-14)
            self.assertAlmostEqual(law.skewness, -mirrored.skewness, delta=1e-14)
            self.assertAlmostEqual(law.std / mirrored.std, 1.0, delta=1e-15)
            self.assertAlmostEqual(law.mean / mirrored.mean, -1.0, delta=1e-15)

    def test_narrow_intervals_are_uniform(self) -> None:
        """Without the rounding error of ``mu`` in the width."""
        law = d.TruncatedNormal(-427299.76, 18.461, -427353.0748, -427353.0661)
        width = -427353.0661 + 427353.0748
        self.assertAlmostEqual(law.std * math.sqrt(12.0) / width, 1.0, delta=1e-7)
        self.assertAlmostEqual(law.kurtosis, -1.2, delta=1e-6)
        self.assertAlmostEqual(law.entropy, math.log(width), delta=1e-6)
        self.assertLess(abs(law.skewness), 1e-3)

    def test_the_whole_line(self) -> None:
        """Without ends it is the normal law."""
        law = d.TruncatedNormal(1.0, 3.0, None, None)
        self.assertAlmostEqual(law.skewness, 0.0, delta=1e-15)
        self.assertAlmostEqual(law.kurtosis, 0.0, delta=1e-14)
        self.assertAlmostEqual(law.entropy, d.Normal(1.0, 3.0).entropy, delta=1e-15)


class NearTheEnds(unittest.TestCase):
    """Tails of bounded laws near an end point."""

    def test_triangular_with_the_mode_at_an_end(self) -> None:
        """The distribution function near the mode was a difference from one."""
        for x in (1e-12, 1e-6, 0.1, 0.9):
            exact = Fraction(x) * (2 - Fraction(x))
            law = d.Triangular(0.0, 0.0, 1.0)
            self.assertLess(abs(law.cdf(x) / float(exact) - 1.0), 8 * UNIT)
            mirrored = d.Triangular(-1.0, 0.0, 0.0)
            self.assertLess(abs(mirrored.sf(-x) / float(exact) - 1.0), 8 * UNIT)
        law = d.Triangular(0.0, 1e-9, 1.0)
        for x in (1e-10, 1e-9, 2e-9, 1e-3, 0.7):
            self.assertAlmostEqual(law.cdf(x) + law.sf(x), 1.0, delta=2e-16)

    def test_pert_near_its_upper_end(self) -> None:
        """``1 - (x - low)/(high - low)`` lost the digits of ``high - x``."""
        law = d.PERT(-3.0, -2.0, 0.0, 6.0)  # a beta law with the shapes 3 and 5
        for x in (-1e-13, -1e-6, -0.5, -2.9):
            v = Fraction(-x) / 3
            exact = sum(
                math.comb(7, j) * v**j * (1 - v) ** (7 - j) for j in range(5, 8)
            )
            self.assertLess(abs(law.sf(x) / float(exact) - 1.0), 40 * UNIT, x)
            self.assertAlmostEqual(law.cdf(x), float(1 - exact), delta=1e-15)
        self.assertEqual((law.cdf(-3.0), law.sf(-3.0)), (0.0, 1.0))
        self.assertEqual((law.cdf(0.0), law.sf(0.0)), (1.0, 0.0))
        self.assertEqual((law.cdf(-9.0), law.sf(9.0)), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
