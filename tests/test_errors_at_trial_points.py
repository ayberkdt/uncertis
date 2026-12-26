"""Solvers and functions that raise an error away from their start.

``math.exp(800.0)`` raises ``OverflowError`` in Python and ``math.log(-1.0)`` raises
``ValueError``, where other languages return infinity or a missing number. At a trial
point this only says that the function has no value there.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence
from typing import Any

from uncertis import inverse
from uncertis.core._checks import value_or_none
from uncertis.numerics import optimize

Vector = tuple[float, ...]
PLACES = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0)


def growth(b: Sequence[float]) -> list[float]:
    """Return a curve that levels off; a negative rate leaves the double range."""
    return [b[0] * (1.0 - math.exp(-b[1] * x)) for x in PLACES]


def growth_rows(b: Sequence[float]) -> list[Vector]:
    """Return its Jacobian."""
    return [(1.0 - math.exp(-b[1] * x), b[0] * x * math.exp(-b[1] * x)) for x in PLACES]


def bent(b: Sequence[float]) -> list[float]:
    """Return a line with a logarithm, which has no value for a negative argument."""
    return [b[0] * x + math.log(b[1] * x) for x in PLACES]


def bent_rows(b: Sequence[float]) -> list[Vector]:
    """Return its Jacobian."""
    return [(x, 1.0 / b[1]) for x in PLACES]


class Fit:
    """One curve as a residual, a cost and a forward model."""

    def __init__(
        self,
        curve: Callable[[Sequence[float]], list[float]],
        rows: Callable[[Sequence[float]], list[Vector]],
        truth: Vector,
    ) -> None:
        """Store the curve, and note how many calls raised an error."""
        self.curve, self.rows, self.failures = curve, rows, 0
        self.data = curve(truth)

    def value(self, b: Sequence[float]) -> list[float]:
        """Return the curve."""
        try:
            return self.curve(b)
        except (ValueError, ArithmeticError):
            self.failures += 1
            raise

    def residual(self, b: Sequence[float]) -> list[float]:
        """Return curve minus data."""
        return [a - y for a, y in zip(self.value(b), self.data, strict=True)]

    def cost(self, b: Sequence[float]) -> float:
        """Return half the sum of squares."""
        return 0.5 * math.fsum(r * r for r in self.residual(b))

    def forward(self, b: Sequence[float], v: Sequence[float]) -> list[float]:
        """Return ``J v``."""
        return [
            math.fsum(a * c for a, c in zip(r, v, strict=True)) for r in self.rows(b)
        ]

    def backward(self, b: Sequence[float], e: Sequence[float]) -> Vector:
        """Return ``J' e``."""
        rows = self.rows(b)
        return tuple(
            math.fsum(w * r[k] for w, r in zip(e, rows, strict=True)) for k in range(2)
        )

    def gradient(self, b: Sequence[float]) -> Vector:
        """Return the gradient of the cost."""
        return self.backward(b, self.residual(b))

    def curvature(self, b: Sequence[float], v: Sequence[float]) -> Vector:
        """Return the Gauss-Newton curvature along a direction."""
        return self.backward(b, self.forward(b, v))

    def model(self) -> Any:
        """Return the forward model."""
        return inverse.CallbackForward(
            2, len(PLACES), self.value, jvp=self.forward, vjp=self.backward
        )


SOLVERS: dict[str, Callable[[Fit, Vector], Any]] = {
    "trust region": lambda f, b: optimize.trust_region_newton_cg(
        f.cost, f.gradient, f.curvature, b
    ),
    "matrix-free fit": lambda f, b: optimize.operator_least_squares(
        f.residual, f.forward, f.backward, b
    ),
    "dense fit": lambda f, b: optimize.least_squares(f.residual, b, jacobian=f.rows),
    "BFGS": lambda f, b: optimize.minimize_bfgs(f.cost, b, gradient=f.gradient),
    "Krylov": lambda f, b: inverse.gauss_newton_krylov(f.model(), f.data, initial=b),
    "trust-region inversion": lambda f, b: inverse.newton_trust_region_inversion(
        f.model(), f.data, initial=b
    ),
    "fit in a box": lambda f, b: inverse.bounded_gauss_newton(
        f.model(), f.data, [-1e3, -1e3], [1e3, 1e3], b
    ),
    "robust fit": lambda f, b: inverse.robust_gauss_newton(
        f.model(), f.data, threshold=1.0, initial=b
    ),
}


class ErrorsAtTrialPointsTests(unittest.TestCase):
    """A step to a place without a value is rejected."""

    def test_a_curve_that_leaves_the_range(self) -> None:
        """A long step makes the rate negative, and the exponential raises an error."""
        failures = 0
        for name, solve in SOLVERS.items():
            for start in ((1.0, 1.0), (10.0, 0.01), (1000.0, 3.0)):
                with self.subTest(name, start=start):
                    fit = Fit(growth, growth_rows, (210.0, 0.55))
                    found = solve(fit, start)
                    failures += fit.failures
                    self.assertTrue(math.isfinite(fit.cost(self._point(found))))
                    if found.converged and self._point(found)[1] < 3.0:
                        self.assertAlmostEqual(self._point(found)[1], 0.55, delta=1e-3)
        self.assertGreater(failures, 5)

    def test_a_curve_with_an_end(self) -> None:
        """The logarithm raises ``ValueError`` where its argument is negative."""
        failures = 0
        for name, solve in SOLVERS.items():
            with self.subTest(name):
                fit = Fit(bent, bent_rows, (0.0, 0.02))
                found = solve(fit, (3.0, 5.0))
                failures += fit.failures
                self.assertGreater(self._point(found)[1], 0.0)
                self.assertLess(fit.cost(self._point(found)), 1e-4)
        self.assertGreater(failures, 3)

    def test_the_start_is_told(self) -> None:
        """An error at the start is the caller's."""
        for name, solve in SOLVERS.items():
            for curve, rows, truth, start in (
                (growth, growth_rows, (210.0, 0.55), (1.0, -100.0)),
                (bent, bent_rows, (0.0, 0.02), (1.0, -1.0)),
            ):
                with (
                    self.subTest(name, start=start),
                    self.assertRaises((ValueError, ArithmeticError)),
                ):
                    solve(Fit(curve, rows, truth), start)

    def test_the_helper(self) -> None:
        """Other errors are never hidden."""
        self.assertEqual(value_or_none(lambda: 3.0, first=False), 3.0)
        self.assertIsNone(value_or_none(lambda: math.exp(1e3), first=False))
        self.assertIsNone(value_or_none(lambda: math.log(-1.0), first=False))
        with self.assertRaises(OverflowError):
            value_or_none(lambda: math.exp(1e3), first=True)

        def broken() -> float:
            """Raise an error that is none of arithmetic."""
            raise TypeError("a wrong argument")

        with self.assertRaises(TypeError):
            value_or_none(broken, first=False)

    @staticmethod
    def _point(found: Any) -> Vector:
        """Return the point of any result."""
        return tuple(getattr(found, "x", None) or found.estimate)


if __name__ == "__main__":
    unittest.main()
