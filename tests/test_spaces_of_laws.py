"""Exponential families, their curvature, and the way between normal laws."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.numerics import admath, digamma, polygamma, trigamma
from uncertis.numerics.geometry import GeodesicFlow
from uncertis.stats.information import (
    ExponentialFamily,
    fisher_rao_normal,
    normal_geodesic,
)


def curvature(family: ExponentialFamily, natural: Sequence[float]) -> float:
    """Return the curvature of a family with two parameters."""
    return float(family.metric.scalar_curvature.at(natural).nested()) / 2


class FamilyTests(unittest.TestCase):
    """Moments, divergences and nearest laws."""

    def test_moments(self) -> None:
        """Means and covariances of the ready-made families."""
        normal = ExponentialFamily.normal()
        mean, variance = 3.0, 0.5
        natural = (mean / variance, -0.5 / variance)
        found = normal.means(natural)
        self.assertAlmostEqual(found[0], mean, places=13)
        self.assertAlmostEqual(found[1], mean**2 + variance, places=13)
        spread = normal.covariance(natural)
        self.assertAlmostEqual(spread[0][1], 2 * mean * variance, places=12)
        self.assertAlmostEqual(
            spread[1][1], 4 * mean**2 * variance + 2 * variance**2, places=11
        )
        gamma = ExponentialFamily.gamma()
        found = gamma.means((2.5, -4.0))
        self.assertAlmostEqual(found[0], digamma(2.5) - math.log(4.0), places=14)
        self.assertAlmostEqual(found[1], 2.5 / 4.0, places=14)
        beta = ExponentialFamily.dirichlet(2)
        self.assertAlmostEqual(
            beta.means((2.0, 3.0))[0], digamma(2.0) - digamma(5.0), places=14
        )
        table = ExponentialFamily.table(3)
        shares = table.means((0.0, math.log(2.0)))
        self.assertAlmostEqual(shares[0], 0.25, places=15)
        self.assertAlmostEqual(shares[1], 0.5, places=15)

    def test_way_back(self) -> None:
        """The means determine the natural parameters."""
        rng = random.Random(3)
        for family, natural in (
            (ExponentialFamily.normal(), (40.0, -3.0)),
            (ExponentialFamily.gamma(), (0.05, -30.0)),
            (ExponentialFamily.gamma(), (900.0, -0.2)),
            (ExponentialFamily.dirichlet(3), (0.2, 5.0, 40.0)),
            (ExponentialFamily.table(4), tuple(rng.gauss(0, 2) for _ in range(3))),
        ):
            found = family.natural(family.means(natural))
            for a, b in zip(found, natural, strict=True):
                self.assertAlmostEqual(a / b, 1.0, places=9)
        with self.assertRaises(ArithmeticError):
            # The mean of log x is never above the logarithm of the mean.
            ExponentialFamily.gamma().natural((0.5, 1.0))
        with self.assertRaises(ArithmeticError):
            ExponentialFamily.table(2).natural((1.5,))

    def test_divergence(self) -> None:
        """The divergence agrees with formulas, also for laws that are close."""
        normal = ExponentialFamily.normal()

        def natural(mean: float, sd: float) -> tuple[float, float]:
            """Return the natural parameters."""
            return mean / sd**2, -0.5 / sd**2

        exact = math.log(2.0 / 0.5) + (0.25 + 9.0) / 8.0 - 0.5
        found = normal.divergence(natural(1.0, 0.5), natural(4.0, 2.0))
        self.assertAlmostEqual(found, exact, places=13)
        self.assertAlmostEqual(
            normal.divergence(natural(1.0, 0.5), natural(4.0, 2.0), unit="bits"),
            exact / math.log(2.0),
            places=13,
        )
        close = normal.divergence(natural(1.0, 0.5), natural(1.0 + 1e-7, 0.5))
        self.assertAlmostEqual(close / 2e-14, 1.0, delta=1e-6)
        self.assertEqual(normal.divergence((1.0, -2.0), (1.0, -2.0)), 0.0)

    def test_nearest_member(self) -> None:
        """The nearest exponential law of a gamma law has its mean."""
        gamma = ExponentialFamily.gamma()
        law = (3.0, -2.0)
        found = gamma.closest_member(law, [(0.0, 1.0)], origin=(1.0, -1.0))
        self.assertAlmostEqual(found.natural[0], 1.0, places=15)
        self.assertAlmostEqual(found.natural[1], -1.0 / 1.5, places=13)
        # The relation of Pythagoras holds for every other exponential law.
        for rate in (0.2, 5.0):
            other = (1.0, -rate)
            whole = gamma.divergence(law, other)
            parts = found.divergence + gamma.divergence(found.natural, other)
            self.assertAlmostEqual(whole, parts, places=12)

    def test_smallest_change(self) -> None:
        """A new mean of a table changes it as little as possible."""
        table = ExponentialFamily.table(3)
        start = (0.3, -0.2)
        found = table.adjusted(start, [(1.0, 2.0)], [1.3])
        shares = table.means(found.natural)
        self.assertAlmostEqual(shares[0] + 2 * shares[1], 1.3, places=13)
        # Every other table with this mean is farther away.
        for change in (0.05, -0.05):
            other = (shares[0] + 2 * change, shares[1] - change)
            rest = 1 - sum(other)
            natural = tuple(math.log(v / rest) for v in other)
            self.assertGreater(table.divergence(natural, start), found.divergence)
        with self.assertRaises(ArithmeticError):
            table.adjusted(start, [(1.0, 2.0)], [2.5])

    def test_wrong_arguments(self) -> None:
        """Laws outside of the family are refused."""
        with self.assertRaises(ValueError):
            ExponentialFamily(lambda t: -0.5 * admath.log(-t[0]), (1.0,))
        with self.assertRaises(ValueError):
            # The second statistic is a copy of the first one.
            ExponentialFamily(lambda t: 0.5 * (t[0] + t[1]) ** 2, (0.0, 0.0))
        with self.assertRaises(ValueError):
            ExponentialFamily.normal().means((1.0,))
        with self.assertRaises(ValueError):
            ExponentialFamily.normal().adjusted((0.0, -1.0), [(1.0, 0.0)], [])


class CurvatureTests(unittest.TestCase):
    """Curvature of the families and of models inside of them."""

    def test_known_curvatures(self) -> None:
        """Five families whose curvature is known."""
        inverse = ExponentialFamily(
            lambda t: -2 * admath.sqrt(t[0] * t[1]) - 0.5 * admath.log(-2 * t[1]),
            (-1.0, -1.0),
        )
        for natural in ((-0.7, -1.3), (-4.0, -0.1)):
            self.assertAlmostEqual(curvature(inverse, natural), -0.5, places=12)
        self.assertAlmostEqual(
            curvature(ExponentialFamily.normal(), (1.0, -2.0)), -0.5, places=13
        )
        self.assertAlmostEqual(
            curvature(ExponentialFamily.table(3), (0.3, -0.4)), 0.25, places=13
        )
        for shape in (0.4, 2.3, 30.0):
            one, two = trigamma(shape), polygamma(2, shape)
            exact = (one + shape * two) / (4 * (shape * one - 1) ** 2)
            found = curvature(ExponentialFamily.gamma(), (shape, -1.7))
            self.assertAlmostEqual(found, exact, delta=1e-10)
        independent = ExponentialFamily(
            lambda t: admath.exp(t[0]) + admath.exp(t[1]), (0.0, 0.0)
        )
        self.assertAlmostEqual(curvature(independent, (0.3, 1.0)), 0.0, places=14)

    def test_two_flat_rules(self) -> None:
        """Natural parameters and means both give a rule without a curvature."""
        for family, natural in (
            (ExponentialFamily.gamma(), (2.5, -1.2)),
            (ExponentialFamily.dirichlet(3), (1.5, 2.0, 0.7)),
        ):
            for alpha in (1.0, -1.0):
                bent = family.connection(alpha).curvature.at(natural).components
                self.assertLess(max(abs(float(v)) for v in bent), 1e-12)
            straight = family.connection(1.0).symbols(natural)
            size = family.dimension
            for k, i, j in itertools.product(range(size), repeat=3):
                self.assertAlmostEqual(float(straight[k][i][j]), 0.0, places=13)

    def test_distance(self) -> None:
        """Geodesics of the normal family have the known length."""
        flow = GeodesicFlow(ExponentialFamily.normal().metric)
        found = flow.distance((1.0, -0.5), (0.5, -1.0))
        # Means 1 and 0.25, variances 1 and 0.5.
        exact = fisher_rao_normal(1.0, 1.0, 0.25, math.sqrt(0.5))
        self.assertAlmostEqual(found, exact, places=11)

    def test_bend_of_a_model(self) -> None:
        """The curvature of a model with one parameter."""
        plane = ExponentialFamily(lambda t: 0.5 * (t[0] ** 2 + t[1] ** 2), (0.0, 0.0))

        def circle(u: Any) -> list[Any]:
            """Return a mean on a circle with the radius five."""
            return [5 * admath.cos(u), 5 * admath.sin(u)]

        self.assertAlmostEqual(plane.bend(circle, 0.3), 0.2, places=14)
        # Another parameter on the same circle.
        self.assertAlmostEqual(
            plane.bend(lambda u: circle(u * u * u), 0.7), 0.2, places=13
        )
        self.assertAlmostEqual(
            plane.bend(lambda u: [1 + 2 * u, 3 - u], 0.4), 0.0, places=14
        )
        with self.assertRaises(ArithmeticError):
            plane.bend(lambda u: [u * u, 0 * u], 0.0)


class NormalWayTests(unittest.TestCase):
    """The straight way between normal laws of several variables."""

    def test_one_variable(self) -> None:
        """For one variable there is a formula."""
        found = normal_geodesic([1.0], [[4.0]], [3.0], [[0.25]])
        exact = fisher_rao_normal(1.0, 2.0, 3.0, 0.5)
        self.assertAlmostEqual(found.distance, exact, places=12)
        self.assertLess(found.lower, exact)

    def test_equal_means(self) -> None:
        """Without a change of the mean the eigenvalues give the distance."""
        first, second = [[2.0, 0.3], [0.3, 1.0]], [[1.0, -0.2], [-0.2, 3.0]]
        found = normal_geodesic([1.0, 2.0], first, [1.0, 2.0], second)
        # Eigenvalues of the second covariance in units of the first one.
        det = 1.91
        trace = (1.0 * 1.0 + 2 * 0.3 * 0.2 + 2.0 * 3.0) / det
        product = (3.0 - 0.04) / det
        root = math.sqrt(trace * trace / 4 - product)
        values = (trace / 2 - root, trace / 2 + root)
        exact = math.sqrt(0.5 * sum(math.log(v) ** 2 for v in values))
        self.assertAlmostEqual(found.distance, exact, places=13)
        self.assertAlmostEqual(found.lower, exact, places=12)

    def test_equation_of_geodesics(self) -> None:
        """Accelerations along the way obey the equation for normal laws."""
        first = [[2.0, 0.6, 0.1], [0.6, 1.0, -0.2], [0.1, -0.2, 0.8]]
        second = [[0.5, 0.1, 0.0], [0.1, 1.5, 0.4], [0.0, 0.4, 3.0]]
        way = normal_geodesic([0.0, 1.0, -1.0], first, [2.0, -0.5, 1.0], second)
        self.assertLess(way.error, 1e-12)
        self.assertLess(way.lower, way.distance)
        start, end = way.at(0.0), way.at(1.0)
        for a, b in zip((*start[0], *end[0]), (0, 1, -1, 2, -0.5, 1), strict=True):
            self.assertAlmostEqual(a, b, places=12)
        h = 1e-3
        for share in (0.0, 0.4):
            places = [way.at(share + k * h) for k in (-1, 0, 1)]
            mean, spread = places[1]
            n = range(3)
            rate = [(places[2][0][i] - places[0][0][i]) / (2 * h) for i in n]
            bend = [(places[2][0][i] - 2 * mean[i] + places[0][0][i]) / h**2 for i in n]
            slope = [
                [(places[2][1][i][j] - places[0][1][i][j]) / (2 * h) for j in n]
                for i in n
            ]
            wide = [
                [
                    (places[2][1][i][j] - 2 * spread[i][j] + places[0][1][i][j]) / h**2
                    for j in n
                ]
                for i in n
            ]
            solved = lu_columns(spread, [[*slope[i], rate[i]] for i in n])
            for i in n:
                wanted = math.fsum(slope[i][k] * solved[k][3] for k in n)
                self.assertAlmostEqual(bend[i], wanted, delta=2e-4)
                for j in n:
                    wanted = math.fsum(slope[i][k] * solved[k][j] for k in n)
                    wanted -= rate[i] * rate[j]
                    self.assertAlmostEqual(wide[i][j], wanted, delta=2e-4)

    def test_units_do_not_matter(self) -> None:
        """The distance does not change under linear changes of the variables."""
        rng = random.Random(8)
        first, second = [[1.0, 0.2], [0.2, 2.0]], [[3.0, -1.0], [-1.0, 0.9]]
        means = [0.5, -1.0], [2.0, 0.3]
        base = normal_geodesic(means[0], first, means[1], second).distance
        a = [[rng.gauss(0, 1) for _ in range(2)] for _ in range(2)]

        def moved(table: Sequence[Sequence[float]]) -> list[list[float]]:
            """Return the covariance after the change."""
            return [
                [
                    math.fsum(
                        a[i][k] * table[k][m] * a[j][m] for k in (0, 1) for m in (0, 1)
                    )
                    for j in (0, 1)
                ]
                for i in (0, 1)
            ]

        shifted = [
            [math.fsum(p * q for p, q in zip(row, m, strict=True)) + 7 for row in a]
            for m in means
        ]
        found = normal_geodesic(shifted[0], moved(first), shifted[1], moved(second))
        self.assertAlmostEqual(found.distance, base, places=10)
        back = normal_geodesic(means[1], second, means[0], first)
        self.assertAlmostEqual(back.distance, base, places=11)

    def test_same_law(self) -> None:
        """A law has the distance zero from itself."""
        found = normal_geodesic([1.0, 2.0], [[2, 1], [1, 3]], [1, 2], [[2, 1], [1, 3]])
        self.assertLess(found.distance, 1e-14)
        self.assertEqual(found.at(0.5)[0], (1.0, 2.0))

    def test_wrong_arguments(self) -> None:
        """Covariances must be positive definite and the sizes must fit."""
        unit = [[1.0, 0.0], [0.0, 1.0]]
        with self.assertRaises(ValueError):
            normal_geodesic([0, 0], [[1, 2], [2, 1]], [0, 0], unit)
        with self.assertRaises(ValueError):
            normal_geodesic([0, 0], unit, [0], [[1.0]])
        with self.assertRaises(ValueError):
            normal_geodesic([0, math.nan], unit, [0, 0], unit)


def lu_columns(
    matrix: Sequence[Sequence[float]], right: list[list[float]]
) -> list[list[float]]:
    """Solve a few equations by elimination."""
    n = len(matrix)
    rows = [[*matrix[i], *right[i]] for i in range(n)]
    for i in range(n):
        for r in range(n):
            if r != i:
                share = rows[r][i] / rows[i][i]
                rows[r] = [a - share * b for a, b in zip(rows[r], rows[i], strict=True)]
    return [[v / rows[i][i] for v in rows[i][n:]] for i in range(n)]


if __name__ == "__main__":
    unittest.main()
