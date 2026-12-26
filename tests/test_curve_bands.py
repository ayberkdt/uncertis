"""Bands that contain a whole regression curve."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.numerics import admath
from uncertis.numerics.linalg import inverse_spd
from uncertis.stats.inference import regression_band


def covariance(rows: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    """Return the covariance of the coefficients for errors with the variance one."""
    size = len(rows[0])
    return inverse_spd(
        tuple(
            tuple(math.fsum(r[i] * r[j] for r in rows) for j in range(size))
            for i in range(size)
        )
    )


class BandTests(unittest.TestCase):
    """The factor of the band and its coverage."""

    def test_one_function(self) -> None:
        """With one coefficient the whole curve is known from one place."""
        band = regression_band(lambda x: [1 + x * x], [2.0], [[0.25]], (0, 3))
        self.assertAlmostEqual(band.factor, 1.959963984540054, places=12)
        self.assertEqual(band.factor, band.pointwise)
        low, value, high = band.at(2.0)
        self.assertEqual(value, 10.0)
        self.assertAlmostEqual(high - value, 1.959963984540054 * 2.5, places=11)
        self.assertAlmostEqual(value - low, high - value, places=13)

    def test_straight_line(self) -> None:
        """For a straight line the coverage is exact: compare with an integral."""
        rows = [[1.0, x] for x in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)]
        cov = covariance(rows)
        for degrees in (None, 4):
            band = regression_band(
                lambda x: [1, x], [0, 0], cov, (0, 5), degrees=degrees, confidence=0.9
            )
            c, k = band.factor, band.length
            # The direction of the error is uniform, its size has a known law.
            steps, total = 20000, 0.0
            for i in range(steps):
                share = (i + 0.5) / steps
                square = (
                    -2 * math.log(share)
                    if degrees is None
                    else degrees * math.expm1(-2 * math.log(share) / degrees)
                )
                if square > c * c:
                    angle = math.acos(c / math.sqrt(square))
                    total += min(1.0, (k + 2 * angle) / math.pi) / steps
            self.assertAlmostEqual(total, 0.1, delta=3e-5)
            self.assertLess(band.factor, band.scheffe)
            self.assertGreater(band.factor, band.pointwise)

    def test_infinite_interval(self) -> None:
        """For a line on a very long interval the band becomes that of Scheffé."""
        band = regression_band(
            lambda x: [1, x], [0, 0], [[1, 0], [0, 1]], (-1e4, 1e4), degrees=8
        )
        self.assertAlmostEqual(band.factor, band.scheffe, places=3)
        self.assertLessEqual(band.factor, band.scheffe)

    def test_circles_of_every_size(self) -> None:
        """A closed path has the wanted coverage, also when it is very short."""
        rng = random.Random(8)
        unit = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        count = 20000
        for size in (0.02, 0.3, 1.0, 4.0):

            def basis(x: Any, size: float = size) -> list[Any]:
                """Return a constant and a wave."""
                return [1, size * admath.sin(x), size * admath.cos(x)]

            one = regression_band(basis, [0] * 3, unit, (0, math.tau), side="upper")
            two = regression_band(basis, [0] * 3, unit, (0, math.tau))
            self.assertLessEqual(one.pointwise, one.factor)
            self.assertLessEqual(two.pointwise, two.factor)
            whole = math.hypot(1, size)
            inside = [0, 0]
            for _ in range(count):
                a, b, c = (rng.gauss(0, 1) for _ in range(3))
                wave = size * math.hypot(b, c)
                inside[0] += (a + wave) / whole <= one.factor
                inside[1] += (abs(a) + wave) / whole <= two.factor
            for hits in inside:
                self.assertGreater(hits / count, 0.95 - 4 * 0.00155)
                self.assertLess(hits / count, 0.985)
        # A short path is nearly one place.
        self.assertLess(
            regression_band(
                lambda x: [1, 0.001 * x], [0, 0], [[1, 0], [0, 1]], (0, 1)
            ).factor,
            1.9604,
        )

    def test_parabola(self) -> None:
        """The coverage of a parabola, with the exact maximum on a fine grid."""
        rng = random.Random(4)
        places = [k / 4 for k in range(9)]
        cov = covariance([[1.0, x, x * x] for x in places])
        band = regression_band(
            lambda x: [1, x, x * x], [0, 0, 0], cov, (0, 2), degrees=6
        )
        self.assertLess(band.factor, band.scheffe)
        limits = [band.at(k / 40) for k in range(81)]
        lower = [(k / 40, limit[2]) for k, limit in enumerate(limits)]
        misses, count = 0, 3000
        for _ in range(count):
            noise = [rng.gauss(0, 1) for _ in places]
            right = [
                math.fsum(x**p * e for x, e in zip(places, noise, strict=True))
                for p in range(3)
            ]
            fit = [math.fsum(map(lambda a, b: a * b, row, right)) for row in cov]
            left = math.fsum(
                (e - fit[0] - fit[1] * x - fit[2] * x * x) ** 2
                for x, e in zip(places, noise, strict=True)
            )
            scale = math.sqrt(left / 6)
            misses += any(
                abs(fit[0] + fit[1] * x + fit[2] * x * x) > scale * limit
                for x, limit in lower
            )
        self.assertLess(misses / count, 0.05 + 4 * 0.004)
        self.assertGreater(misses / count, 0.03)

    def test_one_side(self) -> None:
        """A limit on one side is closer, and the other side has none."""
        cov = covariance([[1.0, float(x)] for x in range(6)])
        both = regression_band(lambda x: [1, x], [1, 2], cov, (0, 5), degrees=4)
        lower = regression_band(
            lambda x: [1, x], [1, 2], cov, (0, 5), degrees=4, side="lower"
        )
        upper = regression_band(
            lambda x: [1, x], [1, 2], cov, (0, 5), degrees=4, side="upper"
        )
        self.assertLess(lower.factor, both.factor)
        self.assertEqual(lower.factor, upper.factor)
        self.assertEqual(lower.at(1.0)[2], math.inf)
        self.assertEqual(upper.at(1.0)[0], -math.inf)

    def test_wrong_arguments(self) -> None:
        """Bad input is refused."""
        unit = [[1.0, 0.0], [0.0, 1.0]]
        with self.assertRaises(ValueError):
            regression_band(lambda x: [x, x], [0, 0], unit, (0, 1))
        with self.assertRaises(ValueError):
            regression_band(lambda x: [1, x], [0, 0], unit, (1, 1))
        with self.assertRaises(ValueError):
            regression_band(lambda x: [1, x], [0, 0], [[1, 2], [2, 1]], (0, 1))
        with self.assertRaises(ValueError):
            regression_band(lambda x: [1, x], [0, 0], unit, (0, 1), confidence=1.0)
        with self.assertRaises(ValueError):
            regression_band(lambda x: [1, x], [0, 0], unit, (0, 1), degrees=0)
        with self.assertRaises(ValueError):
            regression_band(lambda x: [1, x], [0, math.nan], unit, (0, 1))
        with self.assertRaises(ValueError):
            regression_band(lambda x: [1, x], [0, 0], [[1.0]], (0, 1))
        band = regression_band(lambda x: [1, x], [0, 0], unit, (0, 1))
        with self.assertRaises(ValueError):
            band.at(1.5)


if __name__ == "__main__":
    unittest.main()
