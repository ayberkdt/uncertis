"""Gaussian processes with neighbours against full tables."""

from __future__ import annotations

import math
import random
import unittest
from typing import Any

from uncertis.numerics.linalg import cholesky, cholesky_solve
from uncertis.uq.surrogates import (
    ProbabilisticSurrogate,
    fit_neighbour_process,
    gaussian_process_from_hyperparameters,
    neighbour_process,
)
from uncertis.uq.surrogates import neighbours as module
from uncertis.uq.surrogates._point_tree import PointTree, spread_order


def _data(size: int, seed: int) -> tuple[list[tuple[float, float]], list[float]]:
    """Return points in a rectangle and readings of a smooth function."""
    rng = random.Random(seed)
    points = [(3 * rng.random(), 2 * rng.random()) for _ in range(size)]
    values = [math.sin(2 * a) + b * b + rng.gauss(0, 0.2) for a, b in points]
    return points, values


class PointTreeTests(unittest.TestCase):
    """The search for near points and the order."""

    def test_near_points(self) -> None:
        """The same distances as an exhaustive search, also with equal points."""
        rng = random.Random(1)
        for wide in (1, 2, 5):
            points = [
                tuple(rng.choice((rng.random(), 0.5)) for _ in range(wide))
                for _ in range(70)
            ]
            tree = PointTree(points)
            for i in range(70):
                found = [
                    math.dist(points[i], points[j])
                    for j in tree.nearest(points[i], 6, i)
                ]
                every = sorted(math.dist(points[i], points[j]) for j in range(i))
                self.assertEqual(found, every[:6])
            inside = sorted(j for _, j in tree.within(points[0], 0.4))
            self.assertEqual(
                inside, [j for j in range(70) if math.dist(points[0], points[j]) < 0.4]
            )

    def test_order(self) -> None:
        """Every point is the farthest from all before it."""
        points = _data(60, 2)[0]
        order = spread_order(points)
        self.assertEqual(sorted(order), list(range(60)))
        for k in range(1, 60):
            gaps = [
                min(math.dist(points[j], points[i]) for i in order[:k])
                for j in order[k:]
            ]
            self.assertEqual(gaps[0], max(gaps))


class NeighbourProcessTests(unittest.TestCase):
    """Likelihood, derivatives, predictions and fits."""

    def test_all_neighbours(self) -> None:
        """With all points before as neighbours the law is the exact one."""
        points, values = _data(25, 3)
        lengths, variance, noise = (0.6, 0.9), 1.3, 0.05
        for kernel in ("matern32", "matern52", "squared_exponential"):
            exact = gaussian_process_from_hyperparameters(
                points,
                values,
                kernel=kernel,
                length_scales=lengths,
                signal_variance=variance,
                noise_variance=noise,
                mean=0.0,
            )
            found = neighbour_process(
                points,
                values,
                lengths=lengths,
                variance=variance,
                noise=noise,
                kernel=kernel,
                neighbours=25,
                trend=lambda p: (),
            )
            self.assertIsInstance(found, ProbabilisticSurrogate)
            for place in ((0.5, 0.5), (2.9, 1.0), (5.0, 5.0)):
                mean, spread = exact.predict_with_variance(place)
                value, width = found.predict_with_variance(place)
                self.assertAlmostEqual(value, mean, places=10)
                self.assertAlmostEqual(width, spread, places=10)
                self.assertEqual(found.predict(place), value)

    def test_trend_and_likelihood(self) -> None:
        """Likelihood, trend and its uncertainty with full tables."""
        points, values = _data(20, 4)
        found = neighbour_process(
            points,
            values,
            lengths=(0.8, 1.1),
            variance=2.0,
            noise=0.1,
            kernel="matern32",
            neighbours=20,
            trend=lambda p: (1.0, p[0]),
        )

        def link(p: Any, q: Any) -> float:
            """Return the covariance of two values."""
            lag = math.sqrt(3) * math.hypot((p[0] - q[0]) / 0.8, (p[1] - q[1]) / 1.1)
            return 2.0 * (1 + lag) * math.exp(-lag)

        table = tuple(
            tuple(link(p, q) + 0.1 * (p is q) for q in points) for p in points
        )
        factor = cholesky(table)
        columns = [values, [1.0] * 20, [p[0] for p in points]]
        solved = [cholesky_solve(factor, tuple(c)) for c in columns]
        product = [
            [
                math.sumprod(a, b)
                if hasattr(math, "sumprod")
                else math.fsum(x * y for x, y in zip(a, b, strict=True))
                for b in solved
            ]
            for a in columns
        ]
        (_, h1, h2), (_, a, b), (_, c, d) = product
        first = (d * h1 - b * h2) / (a * d - b * c)
        second = (a * h2 - c * h1) / (a * d - b * c)
        self.assertAlmostEqual(found.coefficients[0], first, places=9)
        self.assertAlmostEqual(found.coefficients[1], second, places=9)
        rest = product[0][0] - first * h1 - second * h2
        logs = 2 * math.fsum(math.log(factor[i][i]) for i in range(20))
        whole = -0.5 * (20 * math.log(2 * math.pi) + logs + rest)
        self.assertAlmostEqual(found.log_likelihood, whole, places=9)
        far = found.predict_with_variance((60.0, 0.0))
        self.assertAlmostEqual(far[0], first + 60 * second, places=8)
        gaps = (1.0, 60.0)
        spread = (gaps[0] ** 2 * d - 2 * gaps[0] * gaps[1] * b + gaps[1] ** 2 * a) / (
            a * d - b * c
        )
        self.assertAlmostEqual(far[1] / (2.0 + spread), 1.0, places=9)

    def test_derivatives(self) -> None:
        """Slopes of the likelihood agree with differences."""
        points, values = _data(60, 5)
        for kernel in ("matern32", "matern52", "squared_exponential"):
            places, columns = module._tables(
                points, values, kernel, lambda p: (1.0, p[1])
            )
            data = module._arranged(places, columns, (0.6, 0.9), 9)
            at = [math.log(v) for v in (0.6, 0.9, 1.3, 0.05)]

            def judged(t: list[float], data: Any = data, kernel: str = kernel) -> Any:
                """Return likelihood, trend and sums."""
                sums = module._sums(
                    data,
                    kernel,
                    (math.exp(t[0]), math.exp(t[1])),
                    math.exp(t[2]),
                    math.exp(t[3]),
                    True,
                )
                return *module._with_trend(sums, 60)[:2], sums

            _, best, sums = judged(at)
            weights = (1.0, *(-b for b in best))
            for j in range(4):
                slope = sums.slopes[j] + math.fsum(
                    weights[c] * weights[e] * sums.changes[j][c][e]
                    for c in range(3)
                    for e in range(3)
                )
                up, down = list(at), list(at)
                up[j] += 1e-5
                down[j] -= 1e-5
                rate = (judged(up)[0] - judged(down)[0]) / 2e-5
                self.assertAlmostEqual(slope, rate, delta=1e-6 * (1 + abs(rate)))

    def test_information(self) -> None:
        """The information is the variance of the slope under the law itself."""
        points = _data(12, 6)[0]
        at = (0.6, 0.9, 1.3, 0.2)
        places, columns = module._tables(points, [0.0] * 12, "matern52", lambda p: ())
        order = module._arranged(places, columns, at[:2], 12)
        rng = random.Random(7)
        table = tuple(
            tuple(
                1.3
                * module._correlation(
                    "matern52", ((p[0] - q[0]) / 0.6) ** 2 + ((p[1] - q[1]) / 0.9) ** 2
                )
                + 0.2 * (p is q)
                for q in order.points
            )
            for p in order.points
        )
        root = cholesky(table)
        slopes, sums = [], None
        for _ in range(4000):
            normal = [rng.gauss(0, 1) for _ in range(12)]
            drawn = tuple(
                (math.fsum(a * b for a, b in zip(row, normal, strict=True)),)
                for row in root
            )
            data = module._Readings(order.points, drawn, order.near)
            sums = module._sums(data, "matern52", at[:2], at[2], at[3], True)
            slopes.append(
                [s + c[0][0] for s, c in zip(sums.slopes, sums.changes, strict=True)]
            )
        assert sums is not None
        for j in range(4):
            for k in range(j + 1):
                mean = math.fsum(s[j] * s[k] for s in slopes) / 4000
                scale = math.sqrt(sums.information[j][j] * sums.information[k][k])
                self.assertAlmostEqual(mean, sums.information[j][k], delta=0.12 * scale)

    def test_fit(self) -> None:
        """A fit finds the noise, and other parameters are less likely."""
        points, values = _data(150, 8)
        found = fit_neighbour_process(points, values, neighbours=20)
        self.assertAlmostEqual(math.sqrt(found.noise), 0.2, delta=0.04)
        self.assertEqual(found.at_bound, ())
        self.assertGreater(found.rounds[-1], found.rounds[0])
        errors = []
        rng = random.Random(9)
        for _ in range(100):
            place = (3 * rng.random(), 2 * rng.random())
            truth = math.sin(2 * place[0]) + place[1] ** 2
            errors.append(found.predict(place) - truth)
        self.assertLess(math.sqrt(math.fsum(e * e for e in errors) / 100), 0.1)
        # The slope is zero at the end, so small changes only lower the likelihood.
        whole = fit_neighbour_process(
            points[:40], values[:40], neighbours=40, tolerance=1e-8
        )
        kept = {
            "lengths": whole.lengths,
            "variance": whole.variance,
            "noise": whole.noise,
        }
        for name, factor in (
            ("variance", 1.1),
            ("variance", 0.9),
            ("noise", 1.1),
            ("noise", 0.9),
        ):
            other = neighbour_process(
                points[:40],
                values[:40],
                neighbours=40,
                **{**kept, name: factor * kept[name]},
            )
            self.assertLess(other.log_likelihood, whole.log_likelihood)

    def test_known_noise_and_exact_readings(self) -> None:
        """Noise that is known stays; exact readings are met by the map."""
        points = [(x / 7, y / 7) for x in range(8) for y in range(8)]
        values = [math.cos(3 * a) * b for a, b in points]
        exact = fit_neighbour_process(points, values, kernel="matern32", noise=0.0)
        self.assertEqual(exact.noise, 0.0)
        for place, value in list(zip(points, values, strict=True))[::9]:
            mean, spread = exact.predict_with_variance(place)
            self.assertAlmostEqual(mean, value, places=7)
            self.assertLess(spread, 1e-7)
        held = fit_neighbour_process(points, values, noise=0.01)
        self.assertAlmostEqual(held.noise, 0.01, places=12)

    def test_more_neighbours(self) -> None:
        """More neighbours bring the likelihood closer to the exact one."""
        points, values = _data(200, 10)
        few = neighbour_process(
            points, values, lengths=(0.8, 0.8), variance=1.0, noise=0.04, neighbours=5
        )
        whole = few.with_neighbours(200).log_likelihood
        gaps = [
            abs(few.with_neighbours(count).log_likelihood - whole)
            for count in (5, 20, 60)
        ]
        self.assertLess(gaps[2], gaps[1])
        self.assertLess(gaps[1], gaps[0])
        self.assertLess(gaps[2], 0.5)

    def test_random_functions(self) -> None:
        """Mean and variance of random functions, and values at exact readings."""
        points, values = _data(40, 11)
        found = neighbour_process(
            points, values, lengths=(0.8, 1.0), variance=1.0, noise=0.04
        )
        places = [(0.5, 0.5), (0.6, 0.5), (4.0, 4.0)]
        draws = found.sample(places, draws=6000, seed=1)
        for k, place in enumerate(places):
            mean, spread = found.predict_with_variance(place)
            column = [d[k] for d in draws]
            middle = math.fsum(column) / 6000
            self.assertAlmostEqual(middle, mean, delta=4.5 * math.sqrt(spread / 6000))
            width = math.fsum((v - middle) ** 2 for v in column) / 5999
            self.assertAlmostEqual(width / spread, 1.0, delta=0.09)
        # Neighbouring values move together.
        near = [d[1] - d[0] for d in draws]
        middle = math.fsum(near) / 6000
        width = math.fsum((v - middle) ** 2 for v in near) / 5999
        self.assertLess(width, 0.3 * found.predict_with_variance(places[0])[1] * 2)
        self.assertEqual(found.sample([], draws=2, seed=1), ((), ()))
        exact = neighbour_process(
            points,
            values,
            lengths=(0.8, 1.0),
            variance=1.0,
            noise=0.0,
            kernel="matern32",
        )
        self.assertAlmostEqual(
            exact.sample([points[3]], seed=2)[0][0], values[3], places=9
        )

    def test_wrong_input(self) -> None:
        """Wrong numbers and readings that contradict each other are refused."""
        points, values = _data(12, 12)
        right = {"lengths": (1.0, 1.0), "variance": 1.0, "noise": 0.1}
        for change in (
            {"lengths": (1.0,)},
            {"variance": 0.0},
            {"noise": -1.0},
            {"kernel": "matern12"},
            {"trend": lambda p: (1.0, 2.0)},
            {"trend": lambda p: (1.0,) * (1 + (p[0] > 1.0))},
            {"neighbours": 0},
        ):
            with self.assertRaises(ValueError):
                neighbour_process(points, values, **{**right, **change})
        with self.assertRaises(ValueError):
            neighbour_process(points[:3], values[:2], **right)
        with self.assertRaisesRegex(ValueError, "determined by their neighbours"):
            neighbour_process(
                [*points, points[0]], [*values, 9.0], **{**right, "noise": 0.0}
            )
        with self.assertRaises(ValueError):
            fit_neighbour_process(points, [1.0] * 12)
        with self.assertRaises(ValueError):
            fit_neighbour_process([(1.0, y) for _, y in points], values)
        found = neighbour_process(points, values, **right)
        for place in ((1.0,), (math.nan, 1.0)):
            with self.assertRaises(ValueError):
                found.predict(place)


if __name__ == "__main__":
    unittest.main()
