"""Both tails of the normal distribution function (ADR-0711).

The reference is ``reference_normal_cdf``, which forms the probability with decimal
numbers of any length.
"""

from __future__ import annotations

import ast
import math
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import uncertis
from uncertis.core._scalar import STANDARD_NORMAL
from uncertis.engineering.reliability.analysis import linear_normal_form
from uncertis.engineering.risk.conformity.two_sided import (
    TwoSidedSpec,
    two_sided_decision,
)
from uncertis.inverse.pose_graphs.certified import SynchronizedPoses
from uncertis.inverse.pose_graphs.least_squares import AdjustedPoses
from uncertis.measurement.design.power.sample_size import tost_power
from uncertis.measurement.design.power.spending_cost import obrien_fleming_spending
from uncertis.numerics.benchmark.reference import reference_normal_cdf

SOURCE = Path(uncertis.__file__).parent


def exact(z: float) -> Decimal:
    """Return the probability below ``z`` with 40 digits."""
    return reference_normal_cdf(z, digits=40)


class Law(unittest.TestCase):
    """The law that the library uses."""

    def test_lower_tail(self) -> None:
        """Sixteen digits down to the smallest normal numbers."""
        for k in range(-375, 90, 7):
            z = k / 10.0
            with self.subTest(z=z):
                true = exact(z)
                error = abs(Decimal(STANDARD_NORMAL.cdf(z)) / true - 1)
                self.assertLess(error, Decimal("4e-16"))

    def test_limits(self) -> None:
        """Infinite arguments, a missing number, and the inherited functions."""
        self.assertEqual(STANDARD_NORMAL.cdf(-math.inf), 0.0)
        self.assertEqual(STANDARD_NORMAL.cdf(math.inf), 1.0)
        self.assertTrue(math.isnan(STANDARD_NORMAL.cdf(math.nan)))
        self.assertEqual(STANDARD_NORMAL.cdf(0.0), 0.5)
        self.assertAlmostEqual(STANDARD_NORMAL.inv_cdf(0.975), 1.959963984540054)
        self.assertEqual((STANDARD_NORMAL.mean, STANDARD_NORMAL.stdev), (0.0, 1.0))

    def test_between(self) -> None:
        """An interval in one tail has the probability of its mirror image."""
        cases = [(-9.0, -8.5), (-30.0, -29.0), (-1.0, 2.0), (-math.inf, -9.0)]
        cases += [(-10.0, 10.0), (0.0, 0.0), (-3.0, -3.0), (-0.5, 0.0)]
        for low, high in cases:
            with self.subTest(low=low, high=high):
                found = STANDARD_NORMAL.between(low, high)
                mirrored = STANDARD_NORMAL.between(-high, -low)
                self.assertTrue(math.isclose(found, mirrored, rel_tol=4e-16))
                below = Decimal(0) if math.isinf(low) else exact(low)
                true = exact(high) - below
                self.assertLessEqual(
                    abs(Decimal(found) - true), abs(true) * Decimal("1e-14")
                )
        self.assertEqual(STANDARD_NORMAL.between(-math.inf, math.inf), 1.0)

    def test_no_module_asks_the_standard_library(self) -> None:
        """``NormalDist().cdf`` has no lower tail before Python 3.14."""
        found = []
        for path in sorted(SOURCE.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            laws = {
                target.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Assign) and is_law(node.value)
                for target in node.targets
                if isinstance(target, ast.Name)
            }
            found += [
                f"{path.relative_to(SOURCE).as_posix()}:{node.lineno}"
                for node in ast.walk(tree)
                if isinstance(node, ast.Attribute)
                and node.attr == "cdf"
                and (
                    is_law(node.value)
                    or (isinstance(node.value, ast.Name) and node.value.id in laws)
                )
            ]
        # The two levels of one standard deviation lie in the middle.
        allowed = "stats/inference/mcmc/core.py"
        self.assertEqual([f for f in found if not f.startswith(allowed)], [])


def is_law(node: ast.expr) -> bool:
    """Return whether an expression makes a law of the standard library."""
    if not isinstance(node, ast.Call):
        return False
    name = getattr(node.func, "attr", getattr(node.func, "id", ""))
    return name == "NormalDist"


class Callers(unittest.TestCase):
    """Results that were zero or had few right digits."""

    def near(self, found: float, true: Decimal, bound: str = "1e-13") -> None:
        """Compare with a relative bound."""
        self.assertLess(abs(Decimal(found) / true - 1), Decimal(bound))

    def test_probability_of_failure(self) -> None:
        """A reliability index of 9 is a probability of 1e-19 and not zero."""
        for beta in (3.0, 7.0, 8.0, 9.0, 20.0):
            with self.subTest(beta=beta):
                found = linear_normal_form(beta, (0.6, 0.8))
                self.near(found.failure_probability, exact(-beta))

    def test_items_far_outside_of_the_limits(self) -> None:
        """Too small by nine standard deviations is as bad as too large."""
        spec = TwoSidedSpec(1.0, 3.0, 5.0, 2.0, 0.0)
        small = two_sided_decision(-8.0, 1.0, spec)
        large = two_sided_decision(12.0, 1.0, spec)
        self.assertEqual((small.action, large.action), ("reject", "reject"))
        true = 2 * (exact(-9.0) - exact(-11.0))
        self.near(small.expected_loss, true)
        self.near(large.expected_loss, true)

    def test_error_spent_at_an_early_look(self) -> None:
        """The first looks of O'Brien and Fleming spend very little, not nothing."""
        z = STANDARD_NORMAL.inv_cdf(0.975)
        for t in (0.02, 0.05, 0.3):
            with self.subTest(t=t):
                true = 2 * exact(-z / math.sqrt(t))
                self.near(obrien_fleming_spending(t), true)

    def test_errors_that_do_not_fit_their_covariances(self) -> None:
        """The probability of a large sum of squares is small, not zero."""
        freedom, total = 10, 400.0
        half = Decimal(total) / 2
        terms = (half**k / math.factorial(k) for k in range(freedom // 2))
        true = (-half).exp() * sum(terms)
        for cls, name in ((AdjustedPoses, "statistic"), (SynchronizedPoses, "cost")):
            with self.subTest(cls=cls.__name__):
                poses = SimpleNamespace(degrees_of_freedom=freedom, **{name: total})
                self.near(vars(cls)["p_value"].fget(poses), true)

    def test_power_far_from_the_margin(self) -> None:
        """The power for a difference on either side is the same small number."""
        above = tost_power(1.0, 0.1, 2.0)
        self.assertGreater(above, 0.0)
        self.assertAlmostEqual(tost_power(1.0, 0.1, -2.0) / above, 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
