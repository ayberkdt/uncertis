"""Derivatives of the logarithm of the gamma function in all derivative tools."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics import (
    admath,
    digamma,
    gradient,
    hessian,
    polygamma,
    trigamma,
)
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.ode.taylor_series import TaylorFlow


class PolygammaTests(unittest.TestCase):
    """Values, the recurrence and wrong arguments."""

    def test_known_values(self) -> None:
        """Values with 20 digits from another library."""
        zeta3 = 1.2020569031595942854
        for order, x, exact in (
            (0, 2.5, 0.70315664064524318723),
            (1, 2.5, 0.49035775610023486498),
            (2, 1.0, -2.0 * zeta3),
            (3, 1.0, math.pi**4 / 15.0),
            (5, 1.0, 8.0 * math.pi**6 / 63.0),
            (2, 0.5, -14.0 * zeta3),
            (4, 0.01, -240000000023.70092813),
        ):
            self.assertAlmostEqual(polygamma(order, x) / exact, 1.0, places=13)
        self.assertEqual(polygamma(0, 1.7), digamma(1.7))
        self.assertEqual(polygamma(1, 1.7), trigamma(1.7))

    def test_recurrence(self) -> None:
        """A step of one changes the value by a power."""
        rng = random.Random(2)
        for _ in range(300):
            order, x = rng.randint(2, 30), 10 ** rng.uniform(-1, 2.5)
            step = (-1) ** order * math.factorial(order) * x ** -(order + 1)
            value = polygamma(order, x)
            self.assertAlmostEqual(
                (polygamma(order, x + 1.0) - step) / value, 1.0, delta=2e-14
            )

    def test_wrong_arguments(self) -> None:
        """Poles and negative orders are refused, overflow is reported."""
        with self.assertRaises(ValueError):
            polygamma(2, 0.0)
        with self.assertRaises(ValueError):
            polygamma(-1, 1.0)
        with self.assertRaises(OverflowError):
            polygamma(30, 1e-20)

    def test_all_tools_agree(self) -> None:
        """Duals and recorded programs give the same derivatives."""

        def function(t):  # type: ignore[no-untyped-def]
            """Return a sum of gamma functions."""
            return (
                admath.lgamma(t[0] * t[1])
                + admath.digamma(t[0])
                + admath.trigamma(t[1])
                + admath.polygamma(3, t[0] + t[1])
            )

        x = (1.7, 2.2)
        exact = (
            2.2 * digamma(3.74) + trigamma(1.7) + polygamma(4, 3.9),
            1.7 * digamma(3.74) + polygamma(2, 2.2) + polygamma(4, 3.9),
        )
        program = trace_program(lambda t: [function(t)], 2)
        slopes = program.jacobian([0, 1])
        for found in (gradient(function, x), slopes.evaluate(x)):
            for a, b in zip(found, exact, strict=True):
                self.assertAlmostEqual(a / b, 1.0, places=13)
        mixed = digamma(3.74) + 3.74 * trigamma(3.74) + polygamma(5, 3.9)
        self.assertAlmostEqual(hessian(function, x)[0][1] / mixed, 1.0, places=12)
        self.assertAlmostEqual(
            slopes.jacobian([1]).evaluate(x)[0] / mixed, 1.0, places=12
        )

    def test_differential_equation(self) -> None:
        """An equation with gamma functions whose solution is known."""
        # y = t^2 + 1 solves y' = 2 t + psi''(y) - psi''(t^2 + 1).
        flow = TaylorFlow(
            lambda t, y: [
                2.0 * t
                + admath.polygamma(2, y[0])
                - admath.polygamma(2, t * t + 1.0)
                + admath.lgamma(y[0])
                - admath.lgamma(t * t + 1.0)
            ],
            1,
        )
        self.assertAlmostEqual(flow.integrate([1.0], 1.5)(1.5)[0], 3.25, places=12)
        # The slope of log Gamma(t^2 + 1) belongs to its value.
        slope = TaylorFlow(lambda t, y: [2.0 * t * admath.digamma(t * t + 1.0)], 1)
        self.assertAlmostEqual(
            slope.integrate([0.0], 2.0)(2.0)[0], math.lgamma(5.0), places=13
        )


if __name__ == "__main__":
    unittest.main()
