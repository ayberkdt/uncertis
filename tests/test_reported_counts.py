"""The number of evaluations that a result reports is the number of calls.

The cost of an analysis is the number of runs of an expensive function. A method that
reports another number says something false about it. Every function here counts its own
calls.
"""

from __future__ import annotations

import math
import unittest
import warnings
from collections.abc import Callable, Sequence
from typing import Any

from uncertis.engineering import reliability as r
from uncertis.inverse import fit_triangular_map_from_density
from uncertis.measurement.design import (
    laplace_correlated_gain,
    linearized_correlated_gain,
)
from uncertis.numerics import integrate
from uncertis.numerics import optimize as o
from uncertis.stats import inference as i
from uncertis.stats.distributions import Normal
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput


class Calls:
    """A function that counts its calls."""

    def __init__(self, function: Callable[..., Any]) -> None:
        """Keep the function."""
        self.function = function
        self.count = 0

    def __call__(self, *arguments: Any) -> Any:
        """Call the function."""
        self.count += 1
        return self.function(*arguments)


def hill(x: Sequence[Any]) -> Any:
    """Return a density of two variables that is nearly normal."""
    a, b = x[0], x[1]
    return -0.5 * (a * a + 4.0 * (b - 1.0) * (b - 1.0)) - 0.05 * a * a * a * a


def valley(x: Sequence[float]) -> float:
    """Return a function with a curved valley."""
    return (x[0] - 1.0) ** 2 + 3.0 * (x[1] + x[0] ** 2) ** 2


def capacity(design: Sequence[float]) -> r.ModelLimitState:
    """Return a limit state whose mean is the design."""
    law = JointInput.independent(
        RandomInput("a", Normal(design[0], 1.0)), RandomInput("b", Normal(4.0, 1.0))
    )
    quantities = (QuantityOfInterest("y", "margin"),)
    model = ProbabilisticModel(law, lambda p: {"y": p["a"] - p["b"]}, quantities)
    return r.ModelLimitState(model, "y", 0.0, failure="below")


class Counts(unittest.TestCase):
    """Reported numbers against real ones."""

    def check(self, count: Calls, reported: int) -> None:
        """Compare, and make sure that something was counted."""
        self.assertGreater(count.count, 0)
        self.assertEqual(reported, count.count)

    def test_design_points_and_their_sensitivities(self) -> None:
        """The differences of a gradient count once."""
        g = Calls(lambda x: 3.0 - x[0] - 0.5 * x[1] + 0.05 * x[0] * x[1])
        state = r.normal_input_limit_state(g, 2)
        result = r.form_sensitivities(state, (0.0, 0.0, 1.0, 1.0), 2)
        self.check(g, result.evaluations)

    def test_failure_over_time(self) -> None:
        """Two searches for every time."""
        g = Calls(lambda u, t: 3.5 - 0.1 * t - u[0] * math.cos(t) - u[1] * math.sin(t))
        result = r.phi2_time_variant(g, 2, 1.0, steps=4)
        self.check(g, result.evaluations)

    def test_normal_approximations_of_a_density(self) -> None:
        """All ways to differentiate; the search counts its own gradients."""
        for gradient in ("finite-difference", "autodiff", "reverse", "auto"):
            with self.subTest(gradient=gradient):
                density = Calls(hill)
                result = i.laplace_approximation(density, (0.5, 0.5), gradient=gradient)
                self.check(density, result.evaluations)

    def test_approximations_by_simulation(self) -> None:
        """Stochastic gradients report densities and gradients."""
        density = Calls(hill)
        result = i.advi(density, (0.5, 0.5), seed=1, gradient="finite-difference")
        self.check(density, result.log_density_evaluations)

    def test_optimisers(self) -> None:
        """Functions of the optimisers, with differences and without."""
        for name, run in {
            "BFGS": lambda f: o.minimize_bfgs(f, (0.0, 1.0)),
            "simplex": lambda f: o.minimize_nelder_mead(f, (0.0, 1.0)),
            "least squares": lambda f: o.least_squares(
                lambda x: (f(x), x[0] - x[1]), (0.0, 1.0)
            ),
        }.items():
            with self.subTest(method=name):
                function = Calls(valley)
                self.check(function, run(function).evaluations)

    def test_designs(self) -> None:
        """Objectives, constraints and costs, up to the value that is returned."""
        cost, limit = Calls(valley), Calls(lambda x: (0.5 - x[0],))
        found = r.minimize_constrained(cost, limit, (0.0, 1.0))
        self.check(cost, found.evaluations)
        self.check(limit, found.constraint_evaluations)
        for method in (r.rbdo_sora, r.rbdo_double_loop):
            with self.subTest(method=method.__name__):
                price = Calls(lambda d: d[0])
                result = method(price, [capacity], 3.0, (8.0,), bounds=[(1.0, 20.0)])
                self.check(price, result.cost_evaluations)

    def test_designs_with_scenarios(self) -> None:
        """The value at the final design is a call, too."""
        cost = Calls(lambda x: x[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = r.solve_chance_constrained(
                cost,
                lambda x, s: s - x[0],
                lambda generator: generator.gauss(0.0, 1.0),
                (0.0,),
                violation_level=0.2,
                samples=40,
                validation_samples=100,
                seed=1,
            )
        self.check(cost, result.evaluations)

    def test_gains_of_measurements(self) -> None:
        """The derivatives of a model by differences are runs of it."""

        def curve(theta: Sequence[float], x: Any) -> float:
            (time,) = x if isinstance(x, tuple) else (x,)
            return theta[0] * math.exp(-theta[1] * time)

        prior = ((0.04, 0.0), (0.0, 0.01))
        noise = ((0.01, 0.002), (0.002, 0.01))
        for name, gain in {
            "linearized": lambda f: linearized_correlated_gain(
                f, (0.5, 2.0), (1.0, 0.7), prior, noise
            ),
            "Laplace": lambda f: laplace_correlated_gain(
                f, (0.5, 2.0), (1.0, 0.7), prior, noise, samples=20, seed=1
            ),
        }.items():
            with self.subTest(gain=name):
                model = Calls(curve)
                self.check(model, gain(model).model_evaluations)

    def test_second_derivatives_in_other_axes(self) -> None:
        """A search along other axes that ends early has cost its calls as well."""

        def ending(limit: int) -> Calls:
            """Return a rounded loss that ends after some calls."""

            def loss(v: Sequence[float]) -> float:
                """Return the loss, or raise an error if it was called too often."""
                if called.count > limit:
                    raise ValueError("no value")
                a, b = v[0] + v[1], v[0] + 1.1 * v[1]
                return round(math.cosh(a) + 1.5 * b * b, 10)

            called = Calls(loss)
            return called

        for limit in range(60, 260, 20):
            with self.subTest(limit=limit):
                called = ending(limit)
                found = o.estimate_hessian(called, (0.0, 0.0))
                self.assertEqual(found.evaluations, called.count)

    def test_an_integral_whose_first_rule_fails(self) -> None:
        """Calls before the error of one rule count for the result of the other."""

        def gap(x: float) -> float:
            """Return a function without values at a place of the first rule only."""
            return math.nan if 0.83 < x < 0.845 else x

        called = Calls(gap)
        found = integrate(called, 0.0, 1.0)
        self.assertEqual(found.rule, "gauss-kronrod-15")
        self.assertGreater(called.count, 15)
        self.assertEqual(found.evaluations, called.count)

    def test_transport_maps(self) -> None:
        """Training calls the density for values and for differences."""
        during: list[int] = []

        def gradient(x: Sequence[float]) -> tuple[float, float]:
            during.append(1)
            return -x[0] - 0.2 * x[0] ** 3, -4.0 * (x[1] - 1.0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            density = Calls(hill)
            exact = fit_triangular_map_from_density(
                density, 2, degree=1, gradient=gradient
            )
            density.count = 0
            differences = fit_triangular_map_from_density(density, 2, degree=1)
        self.assertEqual(exact.target_evaluations, len(during))
        # A value, the point again, and three places for each of two coordinates
        self.assertGreaterEqual(
            differences.target_evaluations, 7 * exact.target_evaluations
        )
        self.assertLessEqual(differences.target_evaluations, density.count)


if __name__ == "__main__":
    unittest.main()
