"""Nonlinearity of a fitted model, its bias, and its limits."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.numerics import admath
from uncertis.stats.inference import model_limits, nonlinearity

# Rates of an enzyme reaction, the example of Bates and Watts.
CONCENTRATIONS = (0.02, 0.02, 0.06, 0.06, 0.11, 0.11, 0.22, 0.22, 0.56, 0.56, 1.1, 1.1)
ESTIMATES = (212.683742, 0.0641212817)
SIGMA = 10.9336582


def enzyme(t: Sequence[Any]) -> list[Any]:
    """Return the law of Michaelis and Menten."""
    return [t[0] * x / (t[1] + x) for x in CONCENTRATIONS]


class NonlinearityTests(unittest.TestCase):
    """Curvatures and bias."""

    def test_published_example(self) -> None:
        """The mean curvatures of the enzyme data are 0.2121 and 0.092."""
        found = nonlinearity(enzyme, ESTIMATES, SIGMA, degrees=10)
        self.assertAlmostEqual(found.effects_mean, 0.2121, places=4)
        self.assertAlmostEqual(found.intrinsic_mean, 0.092, places=3)
        self.assertAlmostEqual(found.standard_errors[0], 6.9471, places=3)
        self.assertAlmostEqual(found.standard_errors[1], 0.0082809, places=6)

    def test_circle(self) -> None:
        """Predictions on a circle have the curvature one over its radius."""

        def circle(t: Sequence[Any]) -> list[Any]:
            """Return a point on a circle with the radius four."""
            return [4 * admath.cos(t[0]), 4 * admath.sin(t[0]), 0 * t[0]]

        found = nonlinearity(circle, [0.7], 0.5, confidence=0.95)
        self.assertAlmostEqual(found.intrinsic, 1.959963984540054 * 0.5 / 4, places=13)
        self.assertAlmostEqual(found.intrinsic, found.intrinsic_limit, places=14)
        self.assertAlmostEqual(found.effects, 0.0, places=14)
        self.assertAlmostEqual(found.standard_errors[0], 0.125, places=15)
        # A parameter that runs unevenly adds a curvature of its own and a bias.
        moved = nonlinearity(lambda t: circle([t[0] ** 2]), [math.sqrt(0.7)], 0.5)
        self.assertAlmostEqual(moved.intrinsic, found.intrinsic, places=13)
        slope = 2 * math.sqrt(0.7)
        self.assertAlmostEqual(
            moved.effects, 1.959963984540054 * 0.125 * 2 / slope**2, places=13
        )
        self.assertAlmostEqual(
            moved.bias[0], -0.5 * 2 / slope * (0.125 / slope) ** 2, places=15
        )

    def test_other_parameters(self) -> None:
        """The intrinsic curvature belongs to the model, not to its parameters."""
        first = nonlinearity(enzyme, ESTIMATES, SIGMA)
        second = nonlinearity(
            lambda t: enzyme([admath.exp(t[0] + t[1]), admath.exp(t[1])]),
            [math.log(ESTIMATES[0] / ESTIMATES[1]), math.log(ESTIMATES[1])],
            SIGMA,
        )
        self.assertAlmostEqual(first.intrinsic, second.intrinsic, places=12)
        self.assertAlmostEqual(first.intrinsic_mean, second.intrinsic_mean, places=12)
        self.assertGreater(abs(first.effects - second.effects), 0.05)

    def test_linear_model(self) -> None:
        """A linear model has no curvature and no bias."""
        found = nonlinearity(lambda t: [t[0] + k * t[1] for k in range(5)], [1, 2], 0.3)
        self.assertEqual(found.intrinsic_limit, 0.0)
        self.assertEqual(found.effects_limit, 0.0)
        self.assertEqual(found.bias, (0.0, 0.0))

    def test_largest_direction(self) -> None:
        """No direction of a fine search bends more."""
        rng = random.Random(5)
        rows = [[rng.gauss(0, 1) for _ in range(9)] for _ in range(6)]

        def model(t: Sequence[Any]) -> list[Any]:
            """Return a polynomial model with three parameters."""
            return [
                r[0] * t[0]
                + r[1] * t[1]
                + r[2] * t[2]
                + r[3] * t[0] ** 2
                + r[4] * t[0] * t[1]
                + r[5] * t[1] * t[2]
                + r[6] * t[2] ** 2
                + r[7] * t[1] ** 2
                + r[8] * t[0] * t[2]
                for r in rows
            ]

        found = nonlinearity(model, [0.0, 0.0, 0.0], 1.0)
        self.assertLessEqual(found.effects, found.effects_limit)
        self.assertLessEqual(found.intrinsic, found.intrinsic_limit)
        columns = [[r[i] for r in rows] for i in range(3)]
        largest = [0.0, 0.0]
        for _ in range(4000):
            d = [rng.gauss(0, 1) for _ in range(3)]
            v = [
                sum(a * c[k] for a, c in zip(d, columns, strict=True)) for k in range(6)
            ]
            w = [
                2
                * (
                    r[3] * d[0] ** 2
                    + r[4] * d[0] * d[1]
                    + r[5] * d[1] * d[2]
                    + r[6] * d[2] ** 2
                    + r[7] * d[1] ** 2
                    + r[8] * d[0] * d[2]
                )
                for r in rows
            ]
            size = sum(x * x for x in v)
            # Take away the part along the three columns.
            basis: list[list[float]] = []
            for c in columns:
                rest = list(c)
                for b in basis:
                    share = sum(x * y for x, y in zip(rest, b, strict=True))
                    rest = [x - share * y for x, y in zip(rest, b, strict=True)]
                length = math.hypot(*rest)
                basis.append([x / length for x in rest])
            shares = [sum(x * y for x, y in zip(w, b, strict=True)) for b in basis]
            across = math.sqrt(
                max(sum(x * x for x in w) - sum(x * x for x in shares), 0.0)
            )
            largest[0] = max(largest[0], across / size)
            largest[1] = max(largest[1], math.hypot(*shares) / size)
        radius = math.sqrt(7.814727903251179)
        self.assertGreaterEqual(found.intrinsic, radius * largest[0] * (1 - 1e-9))
        self.assertGreaterEqual(found.effects, radius * largest[1] * (1 - 1e-9))
        self.assertLess(found.intrinsic, radius * largest[0] * 1.05)

    def test_wrong_arguments(self) -> None:
        """Parameters that the readings do not determine are refused."""
        with self.assertRaises(ArithmeticError):
            nonlinearity(lambda t: [t[0] + t[1], 2 * (t[0] + t[1])], [1.0, 1.0], 1.0)
        with self.assertRaises(ValueError):
            nonlinearity(lambda t: [t[0] + t[1]], [1.0, 1.0], 1.0)
        with self.assertRaises(ValueError):
            nonlinearity(enzyme, ESTIMATES, [1.0, 1.0])
        with self.assertRaises(ValueError):
            nonlinearity(enzyme, ESTIMATES, SIGMA, degrees=0)


class LimitTests(unittest.TestCase):
    """The way to the edges of a model."""

    def test_enzyme_with_low_concentrations(self) -> None:
        """Both parameters grow, and only their ratio is left."""
        places = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
        found = model_limits(
            lambda t: [t[0] * x / (t[1] + x) for x in places], [10.0, 5.0], 0.05
        )
        near, far = found
        self.assertFalse(near.finite)
        for rate in near.growth:
            self.assertAlmostEqual(rate, 1.0, delta=1e-3)
        # The best straight line through the predictions gives the loss.
        given = [10.0 * x / (5.0 + x) for x in places]
        slope = sum(x * y for x, y in zip(places, given, strict=True))
        slope /= sum(x * x for x in places)
        loss = math.sqrt(
            sum((slope * x - y) ** 2 for x, y in zip(places, given, strict=True))
        )
        self.assertAlmostEqual(near.loss, loss / 0.05, delta=1e-3)
        self.assertAlmostEqual(near.parameters[0] / near.parameters[1], slope, places=3)
        self.assertGreaterEqual(near.width, near.loss)
        # On the other side the half concentration goes to zero.
        self.assertAlmostEqual(far.growth[1], -1.0, places=12)
        self.assertAlmostEqual(far.growth[0], 0.0, delta=1e-3)
        self.assertGreater(far.loss, 10.0)

    def test_two_rates(self) -> None:
        """Two rates that are close become equal at a fold."""
        times = [0.2 * k for k in range(1, 16)]
        near, _ = model_limits(
            lambda t: [admath.exp(-t[0] * x) + admath.exp(-t[1] * x) for x in times],
            [1.0, 1.3],
            0.1,
        )
        self.assertTrue(near.finite)
        self.assertAlmostEqual(near.parameters[0], near.parameters[1], delta=1e-4)
        self.assertAlmostEqual(near.growth[0] * near.growth[1], -1.0, delta=1e-3)
        self.assertLess(near.width, 0.2)
        self.assertLessEqual(near.loss, near.width)

    def test_one_parameter(self) -> None:
        """With one parameter the way is the curve of the predictions itself."""
        # The predictions exp(-k) and exp(-2 k) end at one and one, or at zero.
        near, far = model_limits(
            lambda t: [admath.exp(-t[0]), admath.exp(-2 * t[0])], [1.0], 0.1
        )
        steps = 20000

        def length(a: float, b: float) -> float:
            """Return the length of the curve (v, v^2) between two values."""
            h = (b - a) / steps
            return h * math.fsum(
                math.sqrt(1 + 4 * (a + (i + 0.5) * h) ** 2) for i in range(steps)
            )

        middle = math.exp(-1.0)
        self.assertAlmostEqual(near.width * 0.1, length(0.0, middle), places=6)
        self.assertAlmostEqual(far.width * 0.1, length(middle, 1.0), places=5)
        self.assertEqual((near.growth, far.growth), ((1.0,), (-1.0,)))
        self.assertEqual((near.finite, far.finite), (False, False))

    def test_no_edge(self) -> None:
        """A linear model has no edges."""
        found = model_limits(
            lambda t: [t[0] + t[1] * x for x in (0.0, 1.0, 2.0)],
            [1.0, 2.0],
            0.1,
            logarithms=False,
        )
        self.assertEqual(found, ())

    def test_wrong_arguments(self) -> None:
        """Negative parameters need another choice."""
        with self.assertRaises(ValueError):
            model_limits(lambda t: [t[0], t[1]], [1.0, -1.0], 0.1)
        with self.assertRaises(ArithmeticError):
            model_limits(lambda t: [t[0] * t[1], 2 * t[0] * t[1]], [1.0, 1.0], 0.1)
        with self.assertRaises(ValueError):
            model_limits(lambda t: [t[0], t[1]], [1.0, 1.0], [0.1])


if __name__ == "__main__":
    unittest.main()
