"""The law of a quadratic function of normal variables (ADR-0726).

References with 22 digits come from ball arithmetic: Poisson mixtures of incomplete
gamma and beta functions, and the closed forms for two degrees of freedom. Each of them
is formed without the integral that is under test.
"""

from __future__ import annotations

import math
import pickle
import random
import unittest
from fractions import Fraction

from uncertis.core import RandomStream
from uncertis.stats import distributions as d
from uncertis.stats.distributions import _quadratic as core
from uncertis.stats.multivariate import (
    MultivariateNormal,
    NormalQuadraticForm,
    gaussian_ball_probability,
)
from uncertis.stats.processes import SquaredPathLaw
from uncertis.uq import gaussian_quadratic_moments

UNIT = 2.0**-53

#: Point, degrees of freedom, noncentrality, whether the reference is the upper tail
NONCENTRAL = (
    (103.0, 24, 103.0, False, 0.1283186155482161400546),
    (0.001, 1, 9.5, False, 0.0002186030507737101298143),
    (1e-6, 7, 0.3, False, 6.540431905976235067710e-24),
    (700.0, 5, 61.9, True, 2.193350251274364869069e-76),
    (100020000.0, 100000000, 12.75, True, 0.07878893824220176037211),
    (0.5, 2, 1200.0, False, 1.481204847395281648454e-253),
    (30.0, 3, 0.0, True, 1.380057031293254728222e-6),
)
#: Weights of chi-square variables with two degrees of freedom, point, side, reference
SUMS = (
    ((1.0, 0.5, 0.25), 20.0, True, 0.0001210623570593828097640),
    ((1.0, 0.5, 0.25), 0.01, False, 1.652155981708007128840e-7),
    ((2.0, -1.0, 0.3), 45.0, True, 1.020180208162166344665e-5),
    ((2.0, -1.0, 0.3), -60.0, False, 2.399390504830814021752e-14),
    ((3.0, -0.001), 1000.0, True, 4.144208610693859134942e-73),
    ((1.5, -1.5, 0.75, -0.25), 1.25, True, 0.4564138451878965124280),
)
#: One such weight and a normal part with a scale
WITH_NORMAL = (
    (1.0, 1.0, 30.0, True, 3.466327412661964011572e-7),
    (1.0, 1.0, -9.0, False, 5.811876610865761773189e-21),
    (1.0, 0.001, -0.004, False, 3.572242980387614711594e-9),
    (0.01, 2.0, 12.0, True, 1.051217383920107336498e-9),
    (-0.5, 0.25, 1.5, True, 3.763065149965172084978e-11),
)


def between(stream: random.Random, low: float, high: float) -> float:
    """Return ten to a random power."""
    return 10.0 ** stream.uniform(low, high)


class Values(unittest.TestCase):
    """Probabilities against references that do not use the integral."""

    def check(
        self, law: NormalQuadraticForm, x: float, above: bool, exact: float
    ) -> None:
        """Compare the smaller tail, its logarithm and the other tail."""
        value, other = (law.sf(x), law.cdf(x)) if above else (law.cdf(x), law.sf(x))
        allowed = 40.0 * UNIT * (1.0 - math.log(exact))
        self.assertLess(abs(value / exact - 1.0), allowed)
        self.assertAlmostEqual(other, 1.0 - exact, delta=4.0 * UNIT)
        logarithm = law.log_sf(x) if above else law.log_cdf(x)
        self.assertAlmostEqual(logarithm, math.log(exact), delta=allowed)

    def test_noncentral_chi_square(self) -> None:
        """Up to a hundred million degrees of freedom."""
        for x, degrees, shift, above, exact in NONCENTRAL:
            with self.subTest(x=x, degrees=degrees, shift=shift):
                law = NormalQuadraticForm([1.0], [degrees], [shift])
                self.check(law, x, above, exact)

    def test_sums_with_both_signs(self) -> None:
        """The scale and a shift change nothing."""
        for weights, x, above, exact in SUMS:
            degrees = [2.0] * len(weights)
            with self.subTest(weights=weights, x=x):
                self.check(NormalQuadraticForm(weights, degrees), x, above, exact)
                small = [w * 2.0**-300 for w in weights]
                law = NormalQuadraticForm(small, degrees)
                self.check(law, x * 2.0**-300, above, exact)
                law = NormalQuadraticForm(weights, degrees, constant=1024.0)
                moved = Fraction(x) + 1024
                self.assertEqual(law.side(moved)[0], above)
                self.assertAlmostEqual(
                    law.side(moved)[1].probability / exact, 1.0, delta=1e-13
                )

    def test_a_normal_part(self) -> None:
        """Also a tiny one that only matters at the end of the other part."""
        for weight, scale, x, above, exact in WITH_NORMAL:
            with self.subTest(weight=weight, scale=scale, x=x):
                law = NormalQuadraticForm([weight], [2.0], normal_scale=scale)
                self.check(law, x, above, exact)

    def test_laws_with_a_name(self) -> None:
        """Chi-square, normal and Laplace laws, with density and quantiles."""
        pairs = (
            (NormalQuadraticForm([1.0], [5.0]), d.ChiSquare(5.0), (0.01, 4.0, 90.0)),
            (NormalQuadraticForm([0.25] * 6), d.Gamma(3.0, 2.0), (0.02, 1.5, 40.0)),
            (
                NormalQuadraticForm([], normal_scale=2.0, constant=1.0),
                d.Normal(1.0, 2.0),
                (-20.0, 1.0, 33.0),
            ),
            (
                NormalQuadraticForm([1.0, -1.0], [2.0, 2.0]),
                d.Laplace(0.0, 2.0),
                (-70.0, -0.5, 3.0),
            ),
        )
        for law, named, points in pairs:
            for x in points:
                with self.subTest(named=named, x=x):
                    for name in ("cdf", "sf", "pdf"):
                        value, exact = getattr(law, name)(x), getattr(named, name)(x)
                        self.assertAlmostEqual(value / exact, 1.0, delta=2e-13)
            for p in (1e-200, 1e-9, 0.2, 0.5, 0.97):
                with self.subTest(named=named, p=p):
                    for name in ("quantile", "isf"):
                        value, exact = getattr(law, name)(p), getattr(named, name)(p)
                        allowed = 2e-13 * abs(exact) + 1e-15
                        self.assertAlmostEqual(value, exact, delta=allowed)
            self.assertAlmostEqual(law.mean, named.mean, places=13)
            self.assertAlmostEqual(law.variance, named.variance, places=13)
            self.assertAlmostEqual(law.skewness, named.skewness, places=13)
            self.assertAlmostEqual(law.kurtosis, named.kurtosis, places=13)
            self.assertAlmostEqual(law.entropy, named.entropy, places=11)

    def test_below_the_range_of_floats(self) -> None:
        """The logarithm of a tail exists where the tail does not."""
        law = NormalQuadraticForm([1.0], [4.0])
        # S(x) = exp(-x/2) (1 + x/2) for four degrees of freedom
        self.assertEqual(law.sf(1e5), 0.0)
        self.assertAlmostEqual(law.log_sf(1e5), -5e4 + math.log(5e4 + 1.0), places=8)
        self.assertAlmostEqual(law.log_pdf(1e5), -5e4 + math.log(2.5e4), places=8)
        low = law.log_cdf(1e-170)  # x^2/8 for small x
        self.assertAlmostEqual(low, 2.0 * math.log(1e-170) - math.log(8.0), places=10)


class Reduction(unittest.TestCase):
    """From a matrix, a mean and a covariance to the parts."""

    matrix = ((1.0, 0.2, 0.0), (0.2, -0.5, 0.0), (0.0, 0.0, 0.0))
    mean = (1.0, -0.5, 0.2)
    covariance = ((4.0, 0.3, 0.0), (0.3, 1.0, 0.1), (0.0, 0.1, 0.25))
    linear = (0.1, 0.0, 3.0)

    def law(self) -> NormalQuadraticForm:
        """Return a law with weights of both signs and a normal part."""
        return NormalQuadraticForm.from_normal(
            self.matrix, self.mean, self.covariance, linear=self.linear, constant=2.0
        )

    def test_moments(self) -> None:
        """Mean and variance are those of the exact formulas."""
        law = self.law()
        moments = gaussian_quadratic_moments(
            self.matrix, self.linear, 2.0, self.mean, self.covariance
        )
        self.assertAlmostEqual(law.mean, moments.mean, places=12)
        self.assertAlmostEqual(law.variance, moments.variance, places=11)
        self.assertAlmostEqual(law.cumulant(2), law.variance, places=12)

    def test_against_draws(self) -> None:
        """40,000 draws of the vector and of the law have the same distribution."""
        law = self.law()
        size = 40_000
        vectors = MultivariateNormal(self.mean, self.covariance).sample(
            size, seed=RandomStream(3)
        )
        direct = [
            sum(self.matrix[i][j] * x[i] * x[j] for i in range(3) for j in range(3))
            + sum(b * v for b, v in zip(self.linear, x, strict=True))
            + 2.0
            for x in vectors
        ]
        own = law.sample(size, seed=RandomStream(4))
        for x in (-4.0, 0.0, 2.0, 5.0, 12.0, 30.0):
            p = law.cdf(x)
            error = math.sqrt(p * (1.0 - p) / size)
            for sample in (direct, own):
                share = sum(v <= x for v in sample) / size
                self.assertLess(abs(share - p), 5.0 * error)

    def test_only_the_symmetric_part_counts(self) -> None:
        """A matrix and its transpose have the same form."""
        upper = ((1.0, 0.4, 0.0), (0.0, -0.5, 0.0), (0.0, 0.0, 0.0))
        law = NormalQuadraticForm.from_normal(
            upper, self.mean, self.covariance, linear=self.linear, constant=2.0
        )
        self.assertAlmostEqual(law.cdf(1.0), self.law().cdf(1.0), places=14)

    def test_balls_in_several_dimensions(self) -> None:
        """The series of Ruben has a bound for its error."""
        unit = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        law = NormalQuadraticForm.from_normal(unit, self.mean, self.covariance)
        self.assertEqual(law.support[1], math.inf)
        self.assertAlmostEqual(law.support[0], 0.0, places=14)
        for radius in (0.05, 0.8, 3.0):
            ball = gaussian_ball_probability(
                self.mean, self.covariance, radius, tolerance=1e-13
            )
            value = law.cdf(radius * radius)
            self.assertLess(abs(value - ball.probability), ball.error_estimate + 1e-14)

    def test_a_singular_covariance(self) -> None:
        """Two equal variables: the form is one weighted square."""
        law = NormalQuadraticForm.from_normal(
            ((1.0, 0.0), (0.0, 2.0)), (0.0, 0.0), ((1.0, 1.0), (1.0, 1.0))
        )
        self.assertEqual(len(law.parts), 1)
        self.assertAlmostEqual(law.cdf(3.0), d.ChiSquare(1.0).cdf(1.0), places=14)

    def test_a_weight_that_is_nearly_zero(self) -> None:
        """Between a normal law and a noncentral one nothing is singular."""
        for x in (-3.0, 0.5, 4.0):
            values = [
                NormalQuadraticForm.from_parts([(w, 1.0, 1.0)], w).cdf(x)
                for w in (1e-14, 1e-300, 0.0, -1e-300, -1e-14)
            ]
            for value in values:
                self.assertAlmostEqual(value / d.Normal().cdf(x), 1.0, delta=3e-13)

    def test_what_is_no_law(self) -> None:
        """Arguments out of range, and forms with one value."""
        for call in (
            lambda: NormalQuadraticForm([]),
            lambda: NormalQuadraticForm([0.0]),
            lambda: NormalQuadraticForm([1.0], [0.0]),
            lambda: NormalQuadraticForm([1.0], [1.0, 2.0]),
            lambda: NormalQuadraticForm([1.0], [1.0], [-1.0]),
            lambda: NormalQuadraticForm([1.0], normal_scale=-1.0),
            lambda: NormalQuadraticForm([math.nan]),
            lambda: NormalQuadraticForm([1.0]).quantile(1.5),
            lambda: NormalQuadraticForm([1.0]).cumulant(0),
            lambda: NormalQuadraticForm([1.0]).sample(-1),
            lambda: NormalQuadraticForm.from_normal([], [], []),
            lambda: NormalQuadraticForm.from_normal([[0.0]], [1.0], [[1.0]]),
            lambda: NormalQuadraticForm.from_normal([[1.0]], [1.0], [[-1.0]]),
            lambda: NormalQuadraticForm.from_normal(
                [[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0], [[1.0, 0.5], [0.4, 1.0]]
            ),
        ):
            with self.assertRaises(ValueError):
                call()


class Consistency(unittest.TestCase):
    """Random forms against themselves."""

    def test_quantiles_undo_the_tails(self) -> None:
        """150 forms with one to five parts, probabilities down to 1e-300."""
        stream = random.Random(11)
        done = 0
        for _ in range(150):
            count = stream.choice((1, 1, 2, 3, 5))
            sign = stream.choice((1.0, 1.0, -1.0, 0.0))
            weights = [
                between(stream, -3.0, 1.0) * (sign or stream.choice((-1.0, 1.0)))
                for _ in range(count)
            ]
            degrees = [
                stream.choice((1.0, 1.0, 2.0, 7.5, between(stream, 0.0, 8.0)))
                for _ in range(count)
            ]
            shifts = [
                stream.choice((0.0, 0.0, between(stream, -3.0, 5.0)))
                for _ in range(count)
            ]
            scale = stream.choice((0.0, 0.0, 0.0, between(stream, -6.0, 2.0)))
            law = NormalQuadraticForm(weights, degrees, shifts, normal_scale=scale)
            p = stream.choice((stream.random(), between(stream, -300.0, 0.0)))
            for find, back in ((law.quantile, law.log_cdf), (law.isf, law.log_sf)):
                x = find(p)
                if x in law.support:
                    continue
                # What the spacing of the doubles at x leaves open
                slope = math.exp(min(700.0, law.log_pdf(x) - back(x)))
                allowed = 4e-15 * (1.0 - math.log(p)) + slope * math.ulp(x)
                with self.subTest(law=law, p=p):
                    self.assertLess(abs(back(x) - math.log(p)), allowed)
                done += 1
        self.assertGreater(done, 250)

    def test_the_density_is_the_derivative(self) -> None:
        """Differences of the distribution function."""
        for law in (
            NormalQuadraticForm([1.0, 0.5, -0.8], [1.0, 3.0, 2.0], [2.0, 0.0, 1.0]),
            NormalQuadraticForm([0.3], [1.0], normal_scale=0.5),
            NormalQuadraticForm([-1.0, -0.2], [3.0, 1.0]),
        ):
            for z in (-1.0, 0.1, 1.5):
                x, h = law.mean + z * law.std, 1e-3 * law.std
                if not law.support[0] < x - 2 * h < x + 2 * h < law.support[1]:
                    continue
                slope = (8.0 * (law.cdf(x + h) - law.cdf(x - h))) - (
                    law.cdf(x + 2.0 * h) - law.cdf(x - 2.0 * h)
                )
                slope /= 12.0 * h
                self.assertAlmostEqual(slope / law.pdf(x), 1.0, delta=1e-9)

    def test_ends_of_the_support(self) -> None:
        """Where one side has no probability, and where the density has no bound."""
        law = NormalQuadraticForm([1.0, 2.0], [1.0, 1.0], constant=5.0)
        self.assertEqual(law.support, (5.0, math.inf))
        self.assertEqual((law.cdf(5.0), law.sf(4.0), law.pdf(4.0)), (0.0, 1.0, 0.0))
        self.assertEqual((law.quantile(0.0), law.quantile(1.0)), law.support)
        self.assertEqual((law.isf(0.0), law.isf(1.0)), law.support[::-1])
        # Two degrees of freedom: 1/(2 (w1 w2)^(1/2)) is the limit of the density.
        self.assertAlmostEqual(law.pdf(5.0), 0.5 / math.sqrt(2.0), places=14)
        self.assertAlmostEqual(law.pdf(5.0 + 1e-9), law.pdf(5.0), places=8)
        self.assertEqual(NormalQuadraticForm([1.0]).pdf(0.0), math.inf)
        self.assertEqual(NormalQuadraticForm([1.0], [3.0]).pdf(0.0), 0.0)
        saddle = NormalQuadraticForm([1.0, -1.0])
        self.assertEqual(saddle.pdf(0.0), math.inf)
        self.assertAlmostEqual(saddle.cdf(0.0), 0.5, places=14)
        mirror = NormalQuadraticForm([-1.0, -2.0], [1.0, 1.0], constant=-5.0)
        self.assertEqual(mirror.support, (-math.inf, -5.0))
        self.assertEqual(mirror.cdf(-7.0), law.sf(7.0))

    def test_at_the_vertex(self) -> None:
        """``w X < Y`` for two chi-square variables has a beta probability.

        The point is where the gradient vanishes, so the distance is zero there. The
        integrand falls slowly for few degrees of freedom.
        """
        for a, b, w in (
            (3.0, 5.0, 0.7),
            (0.4, 0.3, 1.0),
            (1.0, 40.0, 1e-4),
            (0.2, 0.05, 30.0),
            (12.0, 1.5, 1e6),
        ):
            with self.subTest(a=a, b=b, w=w):
                law = NormalQuadraticForm([w, -1.0], [a, b])
                below = d.Beta(0.5 * a, 0.5 * b).cdf(1.0 / (1.0 + w))
                above = d.Beta(0.5 * b, 0.5 * a).cdf(w / (1.0 + w))
                self.assertLess(abs(law.cdf(0.0) - below), 2e-14 * below + 1e-15)
                self.assertLess(abs(law.sf(0.0) - above), 2e-14 * above + 1e-15)
                # Next to it the law is continuous, and as steep as a power.
                self.assertLess(abs(law.cdf(1e-300) - below), 1e-14)
        with self.assertRaises(ArithmeticError):
            NormalQuadraticForm([1.0, -1.0], [0.04, 0.03]).cdf(0.0)

    def test_an_object_like_other_laws(self) -> None:
        """Equality, hash, text, copies and the methods of the base class."""
        law = NormalQuadraticForm([1.0, -0.5], [1.0, 2.0], [0.0, 1.5])
        same = NormalQuadraticForm([-0.5, 1.0], [2.0, 1.0], [1.5, 0.0])
        self.assertEqual(law, same)
        self.assertEqual(hash(law), hash(same))
        self.assertNotEqual(law, NormalQuadraticForm([1.0]))
        self.assertEqual(pickle.loads(pickle.dumps(law)), law)
        self.assertIn("NormalQuadraticForm(mean=", repr(law))
        self.assertAlmostEqual(law.cdf(law.median), 0.5, places=14)
        self.assertEqual((law.cdf(math.inf), law.sf(math.inf)), (1.0, 0.0))
        self.assertTrue(math.isfinite(law.entropy))

    def test_energies_of_processes(self) -> None:
        """The other law of this kind takes the same integral."""
        weights = [1.0 / (k * math.pi) ** 2 for k in range(1, 31)]
        path = SquaredPathLaw(weights)
        law = NormalQuadraticForm(weights)
        for x in (0.01, 0.2, 3.0):
            self.assertEqual(path.cdf(x), law.cdf(x))
            self.assertEqual(path.sf(x), law.sf(x))


class Integral(unittest.TestCase):
    """The parts of the integral itself."""

    def test_logarithm_without_its_first_term(self) -> None:
        """``log(1 - z) + z`` against its series in rational arithmetic."""
        stream = random.Random(5)
        for _ in range(200):
            size = between(stream, -9.0, -0.6)
            angle = stream.uniform(-math.pi, math.pi)
            z = complex(size * math.cos(angle), size * math.sin(angle))
            real, imaginary = Fraction(z.real), Fraction(z.imag)
            power = (real, imaginary)
            total = [Fraction(0), Fraction(0)]
            for k in range(2, 40):
                power = (
                    power[0] * real - power[1] * imaginary,
                    power[0] * imaginary + power[1] * real,
                )
                power = tuple(Fraction(round(v * 2**400), 2**400) for v in power)
                total = [t - v / k for t, v in zip(total, power, strict=True)]
            exact = complex(float(total[0]), float(total[1]))
            value = core._complex_rest(z)
            self.assertLess(abs(value - exact), 2e-15 * abs(exact))

    def test_the_pole_may_lie_on_the_path(self) -> None:
        """At the mean and next to it the result is smooth."""
        parts = [(1.0, 3.0, 0.5), (-0.7, 2.0, 0.0)]
        middle = core.upper_tail(parts, 0.0, density=True)
        height = middle.density_factor
        for excess in (1e-15, 1e-9, 1e-7, 1e-5):
            tail = core.upper_tail(parts, excess)
            expected = middle.probability - height * excess
            allowed = 2e-15 + 0.03 * excess * excess  # half the slope of the density
            self.assertAlmostEqual(tail.probability, expected, delta=allowed)

    def test_steps(self) -> None:
        """Few points are enough, and a finer rule changes nothing."""
        for degrees in (1.0, 4.0, 1e3, 1e9):
            for z in (0.0, 0.5, 3.0, 12.0, 60.0):
                excess = z * math.sqrt(2.0 * degrees)
                tail = core.upper_tail([(1.0, degrees, 0.0)], excess)
                self.assertLessEqual(tail.points, 220)
                saved = core._FIRST_STEP
                core._FIRST_STEP = saved / 4.0
                try:
                    finer = core.upper_tail([(1.0, degrees, 0.0)], excess)
                finally:
                    core._FIRST_STEP = saved
                self.assertAlmostEqual(tail.factor / finer.factor, 1.0, delta=2e-14)


if __name__ == "__main__":
    unittest.main()
