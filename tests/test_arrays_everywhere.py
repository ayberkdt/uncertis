"""Public functions take arrays of NumPy, and functions of the user may return them.

``tools/array_screen.py`` calls the functions of whole test files again with arrays.
This test repeats the calls of the functions that refused them before ADR-0759, as far
as their arguments are numbers and texts, and some calls with functions of the user.
"""

from __future__ import annotations

import importlib
import json
import sys
import unittest
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

from uncertis import numerics
from uncertis.numerics import linalg, optimize, verified
from uncertis.stats import inference
from uncertis.uq import propagate_gum, propagate_samples

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
CALLS = ROOT / "tests" / "data" / "calls_with_arrays.json"


def same(values: Any) -> Any:
    """Return the numbers as they are."""
    return values


@unittest.skipIf(np is None, "NumPy is not installed")
class Arrays(unittest.TestCase):
    """Results for arrays are those for tuples and lists, in every bit."""

    tool: Any

    @classmethod
    def setUpClass(cls) -> None:
        """Import the screen, which has the comparison of two results."""
        sys.path.insert(0, str(ROOT / "tools"))
        cls.addClassCleanup(sys.path.remove, str(ROOT / "tools"))
        cls.tool = importlib.import_module("array_screen")

    def test_stored_calls(self) -> None:
        """Every argument alone as an array, and all of them."""
        calls = json.loads(CALLS.read_text(encoding="utf-8"))
        self.assertGreater(len(calls), 90)
        as_array, difference = self.tool.as_array, self.tool.difference
        as_tuples = self.tool.as_tuples
        for name, (places, names) in calls.items():
            module, _, last = name.rpartition(".")
            function = getattr(importlib.import_module(module), last)
            given = {**dict(enumerate(places)), **names}
            given = {k: as_tuples(v) for k, v in given.items()}
            arrays = [k for k, v in given.items() if as_array(v) is not v]

            def call(
                changed: list[Any], given: Any = given, function: Any = function
            ) -> Any:
                now = {k: as_array(v) if k in changed else v for k, v in given.items()}
                more = {k: v for k, v in now.items() if isinstance(k, str)}
                row = [v for k, v in now.items() if isinstance(k, int)]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return function(*row, **more)

            expected = call([])
            for changed in [*([k] for k in arrays), arrays]:
                with self.subTest(function=name, arrays=changed):
                    self.assertIsNone(difference(expected, call(changed)))

    def check(self, call: Callable[..., Any]) -> None:
        """Call something with arrays, with results as arrays, and with both."""
        expected = call(same, same)
        for given, returned in ((np.array, same), (same, np.array), (np.array,) * 2):
            with self.subTest(given=given.__name__, returned=returned.__name__):
                found = call(given, returned)
                self.assertIsNone(self.tool.difference(expected, found))

    def test_derivatives(self) -> None:
        """The function returns an array, also one with numbers that carry slopes."""
        x, w = (0.5, 1.25), (1.0, -2.0)

        def area(v: Any) -> Any:
            return v[0] ** 2 * v[1]

        for function in (
            *(numerics.gradient, numerics.hessian),
            *(numerics.reverse_gradient, numerics.reverse_hessian),
        ):
            self.check(lambda a, r, f=function: f(area, a(x)))

        def pair(r: Any) -> Any:
            return lambda v: r([v[0] * v[1], v[0] + v[1] ** 2])

        self.check(lambda a, r: numerics.jacobian(pair(r), a(x)))
        self.check(lambda a, r: numerics.reverse_jacobian(pair(r), a(x)))
        self.check(lambda a, r: numerics.jacobian_vector_product(pair(r), a(x), a(w)))
        self.check(lambda a, r: numerics.vector_jacobian_product(pair(r), a(x), a(w)))
        self.check(lambda a, r: numerics.taylor_expand(pair(r), a(x), 3))
        self.check(lambda a, r: optimize.central_jacobian(pair(r), a(x)))
        box = ((0.5, 0.75), (1.0, 1.25))
        self.check(lambda a, r: verified.evaluate_enclosure(pair(r), a(box)))

    def test_products_of_arrays_inside(self) -> None:
        """A user multiplies with an array; the numbers with slopes go through."""
        matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
        for function in (numerics.jacobian, numerics.reverse_jacobian):
            found = function(lambda v: matrix @ v, (0.5, 1.25))
            self.assertEqual(found, ((4.0, 1.0), (1.0, 3.0)))

    def test_equations_and_fits(self) -> None:
        """Systems, stiff equations and least squares."""
        matrix, right = ((4.0, 1.0), (1.0, 3.0)), (1.0, 2.0)
        for solver in (
            *(linalg.conjugate_gradient, linalg.minres, linalg.gmres),
            *(linalg.lsqr, linalg.lsmr, linalg.cgls),
        ):
            self.check(lambda a, r, f=solver: f(a(matrix), a(right)))
        self.check(
            lambda a, r: numerics.integrate_stiff(
                lambda t, y: r([y[1], -4.0 * y[0]]), a(right), (0.0, 0.5)
            )
        )
        self.check(
            lambda a, r: optimize.least_squares(
                lambda v: r([v[0] - 1.0, 2.0 * v[1] - 3.0, v[0] * v[1]]), a(right)
            )
        )

    def test_samplers(self) -> None:
        """Start and covariance as arrays, and a gradient that is one."""

        def density(v: Any) -> Any:
            return -0.5 * (v[0] * v[0] + v[1] * v[1])

        start, covariance = (0.5, 1.25), ((1.0, 0.5), (0.5, 2.0))
        plan = {"draws": 30, "chains": 2, "seed": 1, "check_convergence": False}
        self.check(
            lambda a, r: inference.random_walk_metropolis(
                density, a(start), proposal_covariance=a(covariance), **plan
            )
        )
        self.check(
            lambda a, r: inference.no_u_turn_sampler(
                *(density, a(start)),
                **{**plan, "warmup": 30, "gradient": lambda v: r([-v[0], -v[1]])},
            )
        )

    def test_uncertainties(self) -> None:
        """A model with several results, one array."""

        def model(r: Any) -> Any:
            return lambda v: r([v[0] * v[1], v[0] - v[1]])

        x, covariance = (2.0, 3.0), ((0.01, 0.002), (0.002, 0.04))
        self.check(lambda a, r: propagate_gum(model(r), a(x), a(covariance)))
        points = tuple((2.0 + 0.125 * (k % 5), 3.0 - 0.0625 * k) for k in range(24))
        self.check(lambda a, r: propagate_samples(model(r), a(points)))


if __name__ == "__main__":
    unittest.main()
