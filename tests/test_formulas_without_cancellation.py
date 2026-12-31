"""Closed forms whose terms used to cancel (ADR-0726).

Divergences at orders next to one and between laws that nearly agree, distances and
information of laws, the correction of Hedges, the studentized range with many degrees
of freedom, and tails of the noncentral ``F`` law. The references have 20 digits and
come from ball arithmetic.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.engineering.reliability import (
    paraboloid_probability,
    second_order_probabilities,
)
from uncertis.measurement.design.power.sample_size import noncentral_f_sf
from uncertis.stats import distributions as d
from uncertis.stats import information as info
from uncertis.stats.inference import hedges_correction
from uncertis.stats.inference.testing.studentized_range import (
    studentized_range_cdf,
    studentized_range_quantile,
    studentized_range_sf,
)

STEP = 2.0**-30
#: Two pairs of masses: one far apart, one that differs by a billionth
MASSES = {
    "far": ((0.5, 0.25, 0.25), (0.125, 0.25, 0.625)),
    "close": (
        (0.5, 0.25, 0.25),
        (0.5 + STEP, 0.25 - 0.5 * STEP, 0.25 - 0.5 * STEP),
    ),
}
#: Pair, order, alpha-divergence, divergence of Renyi
ORDERS = (
    ("far", 1.0 + 2.0**-40, 0.46407449759151688948, 0.46407449759184102605),
    ("far", 1.0 - 2.0**-40, 0.46407449759129619676, 0.46407449759097206019),
    ("far", 2.0**-40, 0.39939491228137596811, 3.6324755663504084416e-13),
    ("far", 0.5, 0.41886116991581033400, 0.22122700466229158888),
    ("far", 3.0, 1.215, 1.0575249845736018033),
    ("close", 1.0 + 2.0**-40, 1.7347234759768070974e-18, 1.7347234759783848192e-18),
    ("close", 1.0 - 2.0**-40, 1.7347234759768070974e-18, 1.7347234759752293756e-18),
    ("close", 2.0**-40, 1.7347234759768070954e-18, 1.5777218104420236117e-30),
    ("close", 0.5, 1.7347234759768070963e-18, 8.6736173798840354833e-19),
    ("close", 3.0, 1.7347234759768071044e-18, 5.2041704279304212862e-18),
)
FIRST = ((2.0, 0.5), (0.5, 1.0))
NORMALS = {
    "far": ((1.0, 0.0), FIRST, (0.5, 0.25), ((1.0, -0.25), (-0.25, 3.0))),
    "close": (
        (1.0, 0.0),
        FIRST,
        (1.0 + STEP, -STEP),
        ((2.0 + STEP, 0.5), (0.5, 1.0 - 2.0 * STEP)),
    ),
}
#: Pair, order, divergence of Renyi, alpha-divergence
NORMAL_ORDERS = (
    ("far", 1.0 + 2.0**-40, 0.62067367342765746739, 0.62067367342726815294),
    ("far", 2.0**-40, 8.6885317479491503395e-13, 0.95531416851668747008),
    ("far", 0.5, 0.32715903192651637560, 0.60360408242428752795),
    ("far", 1.25, 0.84401889284982509165, 0.75173820105147813140),
    ("close", 1.0 + 2.0**-40, 2.1241511993665350008e-18, 2.1241511993646030965e-18),
    ("close", 2.0**-40, 1.9319042590206784667e-30, 2.1241511965432133126e-18),
    ("close", 0.5, 1.0620755989769541016e-18, 2.1241511979539082026e-18),
    ("close", 1.25, 2.6551890000874381802e-18, 2.1241512000699505449e-18),
)


class Divergences(unittest.TestCase):
    """Orders near zero and one, and laws near each other."""

    def close(self, value: float, exact: float, units: float = 100.0) -> None:
        """Compare two numbers by their ratio."""
        self.assertAlmostEqual(value / exact, 1.0, delta=units * 2.0**-53)

    def test_masses(self) -> None:
        """Against references, for the two families of orders."""
        for name, order, alpha, renyi in ORDERS:
            p, q = MASSES[name]
            with self.subTest(name=name, order=order):
                self.close(info.alpha_divergence(p, q, order), alpha)
                self.close(info.renyi_divergence(p, q, order), renyi)

    def test_masses_with_a_rational_result(self) -> None:
        """Order two is ``(sum p^2/q - 1)/2``."""
        stream = random.Random(3)
        for size in (2, 3, 7):
            for step in (0.5, 1e-3, 1e-8):
                raw = [stream.randint(1, 1000) for _ in range(size)]
                p = [Fraction(v, sum(raw)) for v in raw]
                moved = [
                    v * (1 + Fraction(step) * stream.randint(-9, 9) / 10) for v in p
                ]
                q = [v / sum(moved) for v in moved]
                # The masses as floats, divided by their exact sums
                first, second = [float(v) for v in p], [float(v) for v in q]
                p = [Fraction(v) / sum(map(Fraction, first)) for v in first]
                q = [Fraction(v) / sum(map(Fraction, second)) for v in second]
                exact = (sum(a * a / b for a, b in zip(p, q, strict=True)) - 1) / 2
                if not exact:
                    continue
                with self.subTest(size=size, step=step):
                    value = info.alpha_divergence(first, second, 2.0)
                    # A mass is known to half a unit, and p - q is that much less so.
                    self.close(value, float(exact), units=8.0 + 20.0 / step)

    def test_masses_that_are_zero(self) -> None:
        """What was infinite or bounded stays so."""
        p, q = (0.5, 0.5, 0.0), (0.0, 0.5, 0.5)
        self.assertEqual(info.alpha_divergence(p, q, 1.5), math.inf)
        self.assertEqual(info.alpha_divergence(p, q, -0.5), math.inf)
        self.assertEqual(info.renyi_divergence(p, q, 2.0), math.inf)
        # sum p^a q^(1 - a) = 1/2 for every order between zero and one
        for order in (1e-12, 0.3, 1.0 - 1e-6):
            exact = 0.5 / (order * (1.0 - order))
            self.close(info.alpha_divergence(p, q, order), exact)
        self.assertEqual(info.alpha_divergence(p, p, 1.0 + 1e-9), 0.0)
        self.assertEqual(info.hellinger_distance((0.5, 0.5, 0.0), (0.0, 0.0, 1.0)), 1.0)

    def test_normal_laws(self) -> None:
        """The same for laws with means and covariances."""
        for name, order, renyi, alpha in NORMAL_ORDERS:
            laws = NORMALS[name]
            with self.subTest(name=name, order=order):
                self.close(info.renyi_divergence_gaussian(*laws, order), renyi)
                self.close(info.alpha_divergence_gaussian(*laws, order), alpha)
        for name, exact in (
            ("far", 0.38845980565056133229),
            ("close", 7.2872340396646864566e-10),
        ):
            self.close(info.hellinger_distance_gaussian(*NORMALS[name]), exact)

    def test_an_affinity_that_diverges(self) -> None:
        """Orders for which the mixed covariance has no inverse."""
        narrow, wide = ((1.0,),), ((4.0,),)
        value = info.renyi_divergence_gaussian((0.0,), wide, (0.0,), narrow, 2.0)
        self.assertEqual(value, math.inf)
        value = info.alpha_divergence_gaussian((0.0,), wide, (0.0,), narrow, 2.0)
        self.assertEqual(value, math.inf)
        value = info.alpha_divergence_gaussian((0.0,), narrow, (0.0,), wide, -1.0)
        self.assertEqual(value, math.inf)


class Distances(unittest.TestCase):
    """Distances of Fisher and Rao, and the information of the beta law."""

    def test_close_parameters(self) -> None:
        """The distance of close laws is their difference over a standard deviation."""
        for p in (1e-6, 0.3, 0.999):
            for step in (1e-3, 1e-9):
                q = p * (1.0 - step)
                change = p - q
                middle = 0.5 * (p + q)
                exact = change / math.sqrt(middle * (1.0 - middle))
                value = info.fisher_rao_bernoulli(p, q)
                # The next term is of the order of the squared change.
                relative = change / (middle * (1.0 - middle))
                allowed = 1e-15 + 0.2 * relative * relative
                self.assertAlmostEqual(value / exact, 1.0, delta=allowed)
        for step in (0.5, 1e-7, 1e-12):
            other = 47.0 * (1.0 + step)
            root = Fraction(other) - 47
            exact = 2.0 * float(root) / (math.sqrt(47.0) + math.sqrt(other))
            value = info.fisher_rao_poisson(47.0, other)
            self.assertAlmostEqual(value / exact, 1.0, delta=1e-15)
            exact = math.log1p(float(root / 47))
            value = info.fisher_rao_exponential(47.0, other)
            self.assertAlmostEqual(value / exact, 1.0, delta=1e-15)

    def test_distances_at_the_ends(self) -> None:
        """Probabilities zero and one, means zero."""
        self.assertAlmostEqual(info.fisher_rao_bernoulli(0.0, 1.0), math.pi, places=15)
        self.assertEqual(info.fisher_rao_bernoulli(0.0, 0.0), 0.0)
        self.assertEqual(info.fisher_rao_bernoulli(1.0, 1.0), 0.0)
        self.assertEqual(info.fisher_rao_poisson(0.0, 0.0), 0.0)
        self.assertEqual(info.fisher_rao_poisson(4.0, 0.0), 4.0)
        self.assertAlmostEqual(
            info.fisher_rao_exponential(1e-200, 1e200),
            400.0 * math.log(10.0),
            places=11,
        )

    def test_information_of_the_beta_law(self) -> None:
        """Shapes of very different sizes."""
        for a, b, first, second in (
            (27794929.5, 0.00125, 1.6180013326553396546e-18, 640001.64193395388746),
            (3.0, 1e-9, 1.5411380625971887929e-10, 999999999999999876.69),
            (0.25, 40.0, 17.172173248314734734, 0.00015919764891502286358),
            (1e12, 1.0, 1e-24, 1.6449340668472264365),
        ):
            with self.subTest(a=a, b=b):
                found = info.beta_fisher_information(a, b)
                self.assertAlmostEqual(found[0][0] / first, 1.0, delta=2e-15)
                self.assertAlmostEqual(found[1][1] / second, 1.0, delta=2e-15)


class Tests(unittest.TestCase):
    """Functions behind tests and their power."""

    def test_correction_of_hedges(self) -> None:
        """``1 - J`` is close to ``3/(4 m)`` for many degrees of freedom."""
        for m, exact in (
            (1.5, 0.60972378113082369305),
            (7.0, 0.11179709232724880970),
            (31.0, 0.024423502843127284453),
            (138.75, 0.0054167943634888780506),
            (1e4, 7.5002187570309618551e-5),
            (95021918.0, 7.8929158460272340094e-9),
            (1e15, 7.5000000000000021875e-16),
        ):
            with self.subTest(m=m):
                value = hedges_correction(m)
                self.assertAlmostEqual(
                    value, 1.0 - exact, delta=8e-15 if m < 32 else 3e-16
                )

    def test_studentized_range_of_two_groups(self) -> None:
        """It is ``sqrt(2) |T|`` with the law of Student."""
        for nu in (1.0, 6.5, 200.0, 1e5, 1e9, 1e14):
            law = d.StudentT(nu)
            for q in (0.01, 1.3, 4.0, 7.5):
                with self.subTest(nu=nu, q=q):
                    exact = 2.0 * law.sf(q / math.sqrt(2.0))
                    self.assertAlmostEqual(
                        studentized_range_sf(q, 2, nu), exact, delta=1e-13
                    )
        limit = studentized_range_cdf(3.5, 4, math.inf)
        self.assertAlmostEqual(studentized_range_cdf(3.5, 4, 1e15), limit, delta=1e-13)
        q = studentized_range_quantile(0.95, 5, 1e12)
        self.assertAlmostEqual(
            q, studentized_range_quantile(0.95, 5, math.inf), places=9
        )

    def test_noncentral_f(self) -> None:
        """Small tails, one degree of freedom, and a large noncentrality."""
        for x, a, b, shift, exact in (
            (3.0, 4.0, 20.0, 5.0, 0.2942698273119020353450),
            (11.5, 30.0, 87.0, 0.015, 2.224672474419650084187e-19),
            (2.5, 1.0, 1.0, 0.25, 0.3938188544989921337861),
            (40.0, 2.0, 12.0, 100.0, 0.7383531531140901204743),
            (1e30, 2.0, 3.0, 1.0, 3.2987848641881997421e-45),
            (1e200, 2.0, 3.0, 1.0, 3.2987848641881999902e-300),
        ):
            with self.subTest(x=x, a=a, b=b, shift=shift):
                value = noncentral_f_sf(x, a, b, shift)
                allowed = 60.0 * 2.0**-53 * (1.0 - math.log(exact))
                self.assertAlmostEqual(value / exact, 1.0, delta=allowed)
        for x in (0.3, 2.0, 40.0):
            central = d.FisherF(5.0, 9.0).sf(x)
            value = noncentral_f_sf(x, 5.0, 9.0, 0.0)
            self.assertAlmostEqual(value / central, 1.0, delta=1e-13)
        # For many degrees of freedom F' is nearly normal around 1 + shift/a.
        self.assertAlmostEqual(noncentral_f_sf(1e4, 2.0, 1e9, 2e4), 0.5, delta=0.01)
        self.assertEqual(noncentral_f_sf(0.0, 2.0, 3.0, 1.0), 1.0)
        self.assertEqual(noncentral_f_sf(1e300, 2.0, 3.0, 1.0), 0.0)
        self.assertEqual(noncentral_f_sf(1e-120, 2.0, 3.0, 1.0), 1.0)


class Paraboloids(unittest.TestCase):
    """The exact probability behind the second-order corrections."""

    def test_the_corrections_approach_it(self) -> None:
        """The relative error of Breitung's formula falls like ``beta^-2``."""
        errors = []
        for beta in (2.0, 4.0, 8.0, 16.0, 32.0):
            curvatures = [0.3 / beta, -0.2 / beta, 0.5 / beta]
            exact = paraboloid_probability(beta, curvatures)
            breitung, improved = second_order_probabilities(beta, curvatures)
            errors.append(abs(breitung / exact - 1.0))
            self.assertLess(abs(improved / exact - 1.0), abs(breitung / exact - 1.0))
        for first, second in zip(errors, errors[1:], strict=False):
            self.assertLess(second, 0.35 * first)

    def test_one_curvature_by_quadrature(self) -> None:
        """``P = E Phi(-beta - kappa Z^2/2)``."""
        normal = d.Normal()
        for beta, kappa in ((3.0, 0.4), (1.0, -0.7), (-1.0, 0.2), (0.0, 0.0)):
            step = 0.01
            total = math.fsum(
                math.exp(-0.5 * z * z) * normal.sf(beta + 0.5 * kappa * z * z)
                for z in (k * step for k in range(-1500, 1501))
            )
            exact = total * step / math.sqrt(2.0 * math.pi)
            with self.subTest(beta=beta, kappa=kappa):
                value = paraboloid_probability(beta, [kappa])
                self.assertAlmostEqual(value / exact, 1.0, delta=1e-13)

    def test_a_plane(self) -> None:
        """Without curvatures it is the first-order probability."""
        for beta in (-2.0, 0.0, 5.0, 30.0):
            exact = d.Normal().sf(beta)
            value = paraboloid_probability(beta, [])
            self.assertAlmostEqual(value / exact, 1.0, delta=1e-13)


if __name__ == "__main__":
    unittest.main()
