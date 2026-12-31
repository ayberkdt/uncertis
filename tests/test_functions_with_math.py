"""Densities and models that are written with ``math`` (ADR-0766).

Every function here has a twin that is written with ``admath``. Both have to give the
same derivatives and the same draws, in every bit.
"""

from __future__ import annotations

import math
import unittest
import warnings
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis.numerics import AutodiffUnsupportedError, GradientEvaluator, admath
from uncertis.numerics.optimize import central_gradient
from uncertis.stats.distributions import Categorical, Gamma, Normal, RealSupport
from uncertis.stats.inference import (
    advi,
    hamiltonian_monte_carlo,
    laplace_approximation,
    metropolis_adjusted_langevin,
    no_u_turn_sampler,
    ppl,
    stein_variational_gradient_descent,
)

TIMES = tuple(0.2 * k for k in range(12))
DATA = tuple(2.0 * math.exp(-0.7 * t) + 0.02 * (-1) ** k for k, t in enumerate(TIMES))
PAIRS = tuple(zip(TIMES, DATA, strict=True))
#: A constant that a test changes, as somebody does who works in a notebook
LEVEL = 1.0


def decay(point: Sequence[Any]) -> Any:
    """Return a log density of a height, a rate and the logarithm of an error."""
    height, rate, spread = point
    error = math.exp(spread)
    parts = [(y - height * math.exp(-rate * t)) / error for t, y in PAIRS]
    prior = -0.5 * (height * height + rate * rate + (spread + 3.0) ** 2)
    return prior - math.fsum(0.5 * v * v + math.log(error) for v in parts)


def decay_twin(point: Sequence[Any]) -> Any:
    """Return the same with ``admath``."""
    height, rate, spread = point
    error = admath.exp(spread)
    parts = [(y - height * admath.exp(-rate * t)) / error for t, y in PAIRS]
    prior = -0.5 * (height * height + rate * rate + (spread + 3.0) ** 2)
    return prior - admath.fsum(0.5 * v * v + admath.log(error) for v in parts)


def raised(point: Sequence[Any]) -> Any:
    """Return a function that depends on a global name."""
    return LEVEL * math.exp(point[0])


def searched(point: Sequence[Any]) -> Any:
    """Return a function of a square root that is found by halving an interval."""
    low, high = 0.0, 10.0
    while high - low > 1e-12:
        middle = 0.5 * (low + high)
        if middle * middle < point[0]:
            low = middle
        else:
            high = middle
    return point[1] * math.exp(-0.5 * (low + high))


def differences(function: Any, point: Any) -> Any:
    """Return central differences."""
    return central_gradient(function, point)[0]


def evaluator(function: Callable[..., Any], option: str) -> GradientEvaluator:
    """Return an evaluator that may fall back on differences."""
    return GradientEvaluator(function, option, finite_difference=differences)


def quiet(function: Callable[..., Any], *arguments: Any, **options: Any) -> Any:
    """Return a result of a chain that is too short for its diagnostics."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*arguments, **options)


class Derivatives(unittest.TestCase):
    """The evaluator that all methods ask for gradients."""

    def test_the_derivatives_of_the_twin(self) -> None:
        """All options but one give them, before and after there is a record."""
        points = [(1.5 + 0.01 * k, 0.6 - 0.003 * k, -3.0 + 0.02 * k) for k in range(40)]
        for option in ("autodiff", "reverse", "recorded", "auto-reverse"):
            with self.subTest(option=option):
                one, two = evaluator(decay, option), evaluator(decay_twin, option)
                for point in points:
                    self.assertEqual(
                        one.value_and_gradient(point), two.value_and_gradient(point)
                    )
                self.assertEqual(one.method, two.method)
                self.assertIsNone(one.fallback_reason)
        repeated = evaluator(decay, "auto-recorded")
        exact = evaluator(decay_twin, "reverse")
        for point in points:
            self.assertEqual(
                repeated.value_and_gradient(point), exact.value_and_gradient(point)
            )

    def test_the_forward_mode_with_a_fallback_takes_differences(self) -> None:
        """They take less time, and the reason names the other options."""
        found = evaluator(decay, "auto")
        found.value_and_gradient((1.5, 0.6, -3.0))
        self.assertEqual(found.method, "finite-difference")
        self.assertIn("'recorded'", str(found.fallback_reason))
        other = evaluator(lambda x: array("d", x)[0], "auto")
        other.value_and_gradient((1.5,))
        self.assertNotIn("'recorded'", str(other.fallback_reason))

    def test_global_names_as_they_are_now(self) -> None:
        """A copy is made for every use, so a new constant counts at once."""
        global LEVEL
        for option in ("autodiff", "reverse", "auto-reverse"):
            found = evaluator(raised, option)
            try:
                for level in (1.0, 3.0, 5.0):
                    LEVEL = level
                    value, gradient = found.value_and_gradient((0.5,))
                    expected = level * math.exp(0.5)
                    self.assertEqual((value, gradient), (expected, (expected,)))
            finally:
                LEVEL = 1.0

    def test_a_copy_that_goes_another_way(self) -> None:
        """It is found by its value."""

        def by_type(point: Sequence[Any]) -> Any:
            x = point[0]
            return math.exp(x) if type(x) is float else math.exp(2.0 * x)

        with self.assertRaisesRegex(AutodiffUnsupportedError, "the type of its"):
            GradientEvaluator(by_type, "reverse").value_and_gradient((1.5,))
        found = evaluator(by_type, "auto-reverse")
        value, gradient = found.value_and_gradient((1.5,))
        assert gradient is not None
        self.assertEqual(value, math.exp(1.5))
        self.assertAlmostEqual(gradient[0], value, delta=1e-6)
        self.assertEqual(found.method, "finite-difference")
        self.assertIn("the type of its", str(found.fallback_reason))

    def test_a_copy_without_the_slope_of_a_search(self) -> None:
        """A bisection returns a constant, so its copy has a slope of zero."""
        expected = 1.0 / (2.0 * math.sqrt(3.0) * math.exp(math.sqrt(3.0)))
        for option in ("reverse", "autodiff", "recorded"):
            with self.subTest(option=option):
                found = evaluator(searched, option)
                with self.assertRaisesRegex(AutodiffUnsupportedError, "bisection"):
                    found.value_and_gradient((3.0, 1.0))
        for option in ("auto-reverse", "auto-recorded", "auto"):
            with self.subTest(option=option):
                found = evaluator(searched, option)
                value, gradient = found.value_and_gradient((3.0, 1.0))
                assert gradient is not None
                self.assertAlmostEqual(value, math.exp(-math.sqrt(3.0)), delta=1e-11)
                self.assertAlmostEqual(gradient[0], -expected, delta=1e-4)
                self.assertAlmostEqual(gradient[1], value, delta=1e-6)
                self.assertEqual(found.method, "finite-difference")

    def test_errors_of_the_function(self) -> None:
        """An error that floats have as well is that of the function."""

        def root(point: Sequence[Any]) -> Any:
            return math.sqrt(point[0]) + math.log(point[0])

        for option in ("reverse", "auto-reverse"):
            found = evaluator(root, option)
            with self.assertRaises(ValueError):
                found.value_and_gradient((-1.0,))
            value, gradient = found.value_and_gradient((4.0,))
            self.assertEqual((value, gradient), (2.0 + math.log(4.0), (0.5,)))
            self.assertEqual(found.method, "reverse")

    def test_functions_that_have_no_copy(self) -> None:
        """Floats in an array of the language C are out of reach."""

        def in_c(point: Sequence[Any]) -> Any:
            return math.exp(array("d", point)[0])

        with self.assertRaisesRegex(AutodiffUnsupportedError, "float"):
            GradientEvaluator(in_c, "reverse").value_and_gradient((1.0,))
        found = evaluator(in_c, "auto-reverse")
        value, gradient = found.value_and_gradient((1.0,))
        self.assertEqual((value, found.method), (math.e, "finite-difference"))
        assert gradient is not None
        self.assertAlmostEqual(gradient[0], math.e, delta=1e-7)


class Samplers(unittest.TestCase):
    """The methods that need gradients of a density of the user."""

    def test_the_draws_of_the_twin(self) -> None:
        """Every method finds the copy behind its own counter."""
        start = (1.5, 0.6, -3.0)
        run = {"draws": 12, "warmup": 12, "seed": 4}
        methods: dict[str, Callable[..., Any]] = {
            "no U-turns": lambda f, way: (
                no_u_turn_sampler(f, start, chains=1, gradient=way, **run)
                .mcmc.chains[0]
                .samples
            ),
            "Hamilton": lambda f, way: (
                hamiltonian_monte_carlo(
                    f, start, chains=1, leapfrog_steps=5, gradient=way, **run
                )
                .mcmc.chains[0]
                .samples
            ),
            "Langevin": lambda f, way: (
                metropolis_adjusted_langevin(
                    f, start, step_size=0.01, draws=12, seed=4, gradient=way
                )
                .chains[0]
                .samples
            ),
            "Stein": lambda f, way: (
                stein_variational_gradient_descent(
                    f,
                    [start, (1.4, 0.7, -2.9)],
                    step_size=1e-4,
                    iterations=5,
                    gradient=way,
                ).particles
            ),
            "variational": lambda f, way: (lambda fit: (fit.mean, fit.elbo_trace))(
                advi(f, start, draws=0, max_iterations=40, seed=4, gradient=way)
            ),
        }
        for name, method in methods.items():
            for way in ("recorded", "auto-recorded", "reverse"):
                with self.subTest(method=name, gradient=way):
                    found = quiet(method, decay, way)
                    self.assertEqual(repr(found), repr(quiet(method, decay_twin, way)))

    def test_the_curvature_at_the_mode(self) -> None:
        """The approximation of Laplace has exact second derivatives."""
        start = (1.5, 0.6, -3.0)
        for way in ("auto-reverse", "reverse", "autodiff"):
            with self.subTest(gradient=way):
                one, two = (
                    laplace_approximation(f, start, gradient=way)
                    for f in (decay, decay_twin)
                )
                self.assertEqual(one.covariance, two.covariance)
                self.assertEqual(one.hessian_method, two.hessian_method)
                self.assertIsNone(one.fallback_reason)
        # The search takes differences, and the curvature is exact.
        quick = laplace_approximation(decay, start)
        self.assertEqual(quick.gradient_method, "finite-difference")
        self.assertEqual(quick.hessian_method, "autodiff")
        for row, exact in zip(quick.covariance, one.covariance, strict=True):
            for a, b in zip(row, exact, strict=True):
                self.assertAlmostEqual(a / b, 1.0, delta=1e-4)
        analytic = laplace_approximation(
            decay,
            (1.5, 0.6, -3.0),
            gradient=GradientEvaluator(decay_twin, "reverse").gradient,
        )
        self.assertEqual(analytic.hessian_method, "autodiff")

    def test_the_mode_of_a_density_with_a_search(self) -> None:
        """The slope of the search is missing, so differences take its place."""

        def density(point: Sequence[Any]) -> Any:
            misfit = (searched((point[0], 1.0)) - 0.2) / 0.05
            return -0.5 * misfit * misfit - 0.5 * (point[0] - 3.0) * (point[0] - 3.0)

        exact = laplace_approximation(density, (3.0,), gradient="finite-difference")
        self.assertLess(exact.mode[0], 2.9)
        for way in ("auto", "auto-reverse"):
            with self.subTest(gradient=way):
                found = laplace_approximation(density, (3.0,), gradient=way)
                self.assertAlmostEqual(found.mode[0], exact.mode[0], delta=1e-5)
                self.assertIn("bisection", str(found.fallback_reason))
        with self.assertRaisesRegex(AutodiffUnsupportedError, "bisection"):
            laplace_approximation(density, (3.0,), gradient="reverse")
        one, two = (
            advi(density, (3.0,), max_iterations=60, draws=0, seed=2, gradient=way)
            for way in ("auto", "finite-difference")
        )
        self.assertEqual(one.mean, two.mean)


@dataclass(frozen=True)
class HalfCauchy:
    """A law of the user; its density is written with ``math``."""

    scale: Any
    support = RealSupport(0.0, None, lower_closed=True)

    def log_pdf(self, x: Any) -> Any:
        """Return the logarithm of the density."""
        if x < 0.0:
            return -math.inf
        height = math.log(2.0 / (math.pi * self.scale))
        return LEVEL * (height - math.log1p((x / self.scale) ** 2))


@dataclass(frozen=True)
class HalfCauchyTwin(HalfCauchy):
    """The same with ``admath``."""

    def log_pdf(self, x: Any) -> Any:
        """Return the logarithm of the density."""
        if x < 0.0:
            return -math.inf
        height = admath.log(2.0 / (math.pi * self.scale))
        return LEVEL * (height - admath.log1p((x / self.scale) ** 2))


@dataclass(frozen=True)
class InC(HalfCauchy):
    """The same for floats only."""

    def log_pdf(self, x: Any) -> Any:
        """Return the logarithm of the density."""
        return HalfCauchy(self.scale).log_pdf(array("d", [x])[0])


def schools(law: type[HalfCauchy]) -> Callable[[Any], None]:
    """Return a model whose spread has a law of the user, as has the scale of that."""

    def model(m: Any) -> None:
        level = m.sample("level", Normal(0.0, 5.0))
        scale = m.sample("scale", Gamma(3.0, 1.0))
        spread = m.sample("spread", law(scale))
        effects = m.sample("effect", Normal(level, spread), shape=3)
        m.observe("y", [Normal(v, 2.0) for v in effects], (4.0, -1.0, 2.5))

    return model


def curve(m: Any) -> None:
    """Fit a decay, written with ``math``."""
    height, rate = m.sample("height", Normal(0.0, 2.0)), m.sample("rate", Gamma(2, 1))
    m.deterministic("half", math.log(2.0) / rate)
    m.observe("y", [Normal(height * math.exp(-rate * t), 0.1) for t in TIMES], None)


def curve_twin(m: Any) -> None:
    """Fit the same decay, written with ``admath``."""
    height, rate = m.sample("height", Normal(0.0, 2.0)), m.sample("rate", Gamma(2, 1))
    m.deterministic("half", math.log(2.0) / rate)
    m.observe("y", [Normal(height * admath.exp(-rate * t), 0.1) for t in TIMES], None)


class Programs(unittest.TestCase):
    """Probabilistic programs with ``math`` in the model or in a law."""

    def draws(self, model: Callable[[Any], object], **options: Any) -> Any:
        """Return the draws and how their gradients were formed."""
        given = {"draws": 15, "warmup": 15, "chains": 2, "seed": 3, **options}
        found = quiet(ppl.sample, model, **given)
        text = repr([chain.samples for chain in found.unconstrained.chains])
        return text, found.gradient_method, found.gradient_fallback_reason

    def test_a_model_with_math(self) -> None:
        """It has the draws of its twin, also with data from outside."""
        data = {"y": DATA}
        for way in ("auto", "auto-reverse", "reverse", "recorded"):
            with self.subTest(gradient=way):
                one, two = (
                    self.draws(ppl.condition(model, data), gradient=way)
                    for model in (curve, curve_twin)
                )
                self.assertEqual(one, two)
                self.assertIsNone(one[2])
        inner = ppl.condition(curve, {"y": DATA[::-1]})  # The outer data count.
        self.assertEqual(self.draws(ppl.condition(inner, data))[0], one[0])

    def test_a_law_with_math(self) -> None:
        """Its scale is a number with derivatives as well."""
        for way in ("auto", "auto-reverse", "reverse"):
            with self.subTest(gradient=way):
                one, two = (
                    self.draws(schools(law), gradient=way)
                    for law in (HalfCauchy, HalfCauchyTwin)
                )
                self.assertEqual(one, two)
                self.assertEqual(one[1:], ("reverse", None))

    def test_a_law_with_a_constant_that_changes(self) -> None:
        """A copy knows the constant of its own run."""
        global LEVEL
        found = []
        try:
            for level in (1.0, 0.25):
                LEVEL = level
                found.append(self.draws(schools(HalfCauchy)))
                self.assertEqual(found[-1], self.draws(schools(HalfCauchyTwin)))
        finally:
            LEVEL = 1.0
        self.assertNotEqual(found[0], found[1])

    def test_the_model_runs_only_a_few_times(self) -> None:
        """The program repeats itself from a record."""
        runs = []

        def counted(m: Any) -> None:
            runs.append(m.tracked)
            curve(m)

        self.draws(ppl.condition(counted, {"y": DATA}), draws=60, warmup=60)
        self.assertLess(len(runs), 120)
        self.assertIn(True, runs)

    def test_a_model_that_goes_another_way(self) -> None:
        """It is found, whether the model or a law asks for the type of a number."""

        def model(m: Any) -> None:
            rate = m.sample("rate", Normal(0.0, 1.0))
            slope = 1.0 if type(rate) is float else 2.0
            m.observe("y", Normal(slope * math.exp(rate), 0.5), 1.8)

        class Asks(HalfCauchy):
            """A law that does the same."""

            def log_pdf(self, x: Any) -> Any:
                """Return another density for floats."""
                found = -math.log1p((x / self.scale) ** 2) - math.log(self.scale)
                return found if type(x) is float else 0.5 * found

        def searches(m: Any) -> None:
            square = m.sample("square", Gamma(3.0, 1.0))
            m.observe("y", Normal(searched((square, 1.0)), 0.1), 0.2)

        cases = (
            (model, "the type of its argument"),
            (schools(Asks), "the type of its argument"),
            (searches, "bisection"),
        )
        for asked, told in cases:
            with self.subTest(model=asked):
                _, method, reason = self.draws(asked, draws=5, warmup=5, chains=1)
                self.assertEqual(method, "finite-difference")
                self.assertIn(told, str(reason))
                with self.assertRaisesRegex(AutodiffUnsupportedError, told):
                    self.draws(asked, gradient="reverse")

    def test_a_discrete_site_is_summed_out(self) -> None:
        """Every value of it runs the copy."""

        def mixture(exp: Callable[[Any], Any]) -> Callable[[Any], None]:
            def model(m: Any) -> None:
                rate = m.sample("rate", Normal(0.0, 1.0))
                laws = Categorical({0: 0.3, 1: 0.7})
                kind = m.sample("kind", laws, marginalize=True)
                m.observe("y", Normal(exp(rate) * (1.0 + kind), 0.5), 1.8)

            return model

        self.assertEqual(self.draws(mixture(math.exp)), self.draws(mixture(admath.exp)))

    def test_a_law_for_floats_only(self) -> None:
        """Differences take the place, and the reason is told."""
        _, method, reason = self.draws(schools(InC), draws=5, warmup=5, chains=1)
        self.assertEqual(method, "finite-difference")
        self.assertIn("AutodiffUnsupportedError", str(reason))


if __name__ == "__main__":
    unittest.main()
