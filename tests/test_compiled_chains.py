"""Markov chains and their diagnostics in compiled code (ADR-0733, ADR-0734)."""

from __future__ import annotations

import math
import random
import unittest
import warnings
from array import array
from collections.abc import Callable
from typing import Any

import chain_helpers
from test_kernels import MODULE, bits, load_users, made, needs_kernels, outcome

from uncertis.core import use_kernels
from uncertis.numerics import admath
from uncertis.numerics.autodiff.recording import RecordingError, recorded
from uncertis.stats.distributions import Exponential, Normal
from uncertis.stats.inference import (
    adaptive_metropolis,
    elliptical_slice_sampler,
    hamiltonian_monte_carlo,
    metropolis_adjusted_langevin,
    no_u_turn_sampler,
    ppl,
    random_walk_metropolis,
    slice_sampler,
    stretch_move_sampler,
)

MODES = ("off", "on", "check") if MODULE is not None else ("off",)
START = (0.3, -0.2)
WALKERS = [(0.1 * k, 0.05 * k * k - 0.3) for k in range(8)]
#: Every sampler as a function of the log density and, if it has one, the gradient
SAMPLERS: dict[str, Callable[..., Any]] = {
    "adaptive": lambda f, way: adaptive_metropolis(
        f, START, draws=30, warmup=60, chains=2, seed=3, check_convergence=False
    ),
    "walk": lambda f, way: random_walk_metropolis(
        *(f, START),
        **{"draws": 40, "thin": 2, "seed": 4, "check_convergence": False},
        proposal_covariance=((0.3, 0.1), (0.1, 0.2)),
    ),
    "langevin": lambda f, way: metropolis_adjusted_langevin(
        *(f, START),
        **{"step_size": 0.7, "draws": 40, "warmup": 7, "seed": 5, "gradient": way},
        check_convergence=False,
    ),
    "slices": lambda f, way: slice_sampler(
        f, START, widths=0.7, draws=20, warmup=3, seed=6, check_convergence=False
    ),
    "ellipses": lambda f, way: elliptical_slice_sampler(
        *(f, START),
        **{"draws": 30, "seed": 7, "check_convergence": False},
        prior_covariance=((1.0, 0.3), (0.3, 2.0)),
    ),
    "walkers": lambda f, way: stretch_move_sampler(
        f, WALKERS, draws=12, warmup=5, seed=8
    ),
    "hmc": lambda f, way: hamiltonian_monte_carlo(
        *(f, START),
        **{"draws": 12, "warmup": 25, "seed": 9, "gradient": way, "metric": "dense"},
        check_convergence=False,
    ),
    "nuts": lambda f, way: no_u_turn_sampler(
        *(f, START),
        **{"draws": 12, "warmup": 60, "chains": 2, "seed": 10, "gradient": way},
        check_convergence=False,
    ),
    "nuts with slices": lambda f, way: no_u_turn_sampler(
        *(f, START),
        **{"draws": 12, "warmup": 0, "step_size": 0.4, "adapt_step_size": False},
        **{"seed": 11, "gradient": way, "variant": "slice"},
        check_convergence=False,
    ),
}


def banana(point: Any) -> Any:
    """Return the logarithm of a bent density, with a comparison on the way."""
    x, y = point
    bend = y - 0.5 * x * x
    walls = -0.1 * x if x > 1.0 else 0.0
    return -0.5 * (x * x + 4.0 * bend * bend) + walls + 0.2 * admath.sin(x + y)


def walled(point: Any) -> Any:
    """Return the logarithm of a density that is zero outside of a region."""
    x, y = point
    if x <= -0.4 or x + y > 1.5:
        return -math.inf
    return admath.log(x + 0.4) - 1.5 * x - 0.5 * y * y


def everything(result: Any) -> Any:
    """Return all numbers of a result, with the counts of evaluations."""
    chains = getattr(result, "mcmc", result)
    if hasattr(chains, "walkers"):
        return bits((chains.walkers, chains.log_density, chains.evaluations))
    found = [
        (
            *(chain.samples, chain.log_density, chain.acceptance_rate),
            *(chain.warmup_acceptance_rate, chain.proposal_covariance),
            chain.evaluations,
        )
        for chain in chains.chains
    ]
    more = [
        (
            *(item.step_size, item.inverse_metric, item.divergent_iterations),
            *(item.acceptance_statistics, item.tree_depths, item.leapfrog_steps),
            *(item.energies, item.gradient_evaluations),
        )
        for item in getattr(result, "statistics", ())
    ]
    return bits((found, more))


class Counting:
    """A function that counts its calls."""

    def __init__(self, function: Callable[[Any], Any]) -> None:
        """Start with none."""
        self.function = function
        self.calls = 0

    def __call__(self, point: Any) -> Any:
        """Call the function."""
        self.calls += 1
        return self.function(point)


class Failing(Counting):
    """A function that raises an error at its twentieth call."""

    def __call__(self, point: Any) -> Any:
        """Call the function, or fail."""
        if self.calls == 19:
            self.calls += 1
            raise LookupError("the table ends here")
        return super().__call__(point)


class Drifting(Counting):
    """A function that is another one after some calls."""

    def __call__(self, point: Any) -> Any:
        """Call the function and add what depends on the count."""
        return super().__call__(point) + 0.25 * max(0, self.calls - 6)


class SameChains(unittest.TestCase):
    """The compiled loops leave behind what the Python loops do."""

    def test_functions_and_records(self) -> None:
        """Every sampler with a plain function and with a record of it."""
        for name, sampler in SAMPLERS.items():
            for way in ("auto", "auto-reverse", "auto-recorded", "recorded"):
                for wrapped in (False, True):
                    found = []
                    for mode in MODES:
                        function = recorded(banana, 2) if wrapped else banana
                        with use_kernels(mode):
                            found.append(everything(sampler(function, way)))
                    if wrapped and way == "recorded":
                        continue  # Without kernels a record is made at other calls.
                    with self.subTest(sampler=name, way=way, recorded=wrapped):
                        self.assertEqual(found, found[:1] * len(MODES))
                if name not in ("langevin", "hmc", "nuts", "nuts with slices"):
                    break  # There is no gradient.

    def test_derivatives_are_compared_inside_of_a_loop(self) -> None:
        """The checked mode runs a loop twice and compares derivatives only once.

        The first point is not where the density looks something up in a table.
        """

        def looked_up(point: Any) -> Any:
            """Return a density with a table that is searched for large numbers."""
            x, y = point
            level = -0.5 * (x * x + y * y)
            if x > 0.35:
                level = level - 0.01 * sum(x > 0.1 * k for k in range(12))
            return level

        for name in ("langevin", "hmc", "nuts"):
            found = []
            for mode in MODES:
                with use_kernels(mode):
                    found.append(everything(SAMPLERS[name](looked_up, "auto-reverse")))
            with self.subTest(sampler=name):
                self.assertEqual(found, found[:1] * len(MODES))

    def test_a_record_does_not_change_the_draws(self) -> None:
        """The reverse mode and its record give the same bits and counts."""
        for name in ("langevin", "hmc", "nuts", "nuts with slices"):
            with self.subTest(sampler=name):
                plain = everything(SAMPLERS[name](banana, "auto-reverse"))
                self.assertEqual(
                    everything(SAMPLERS[name](banana, "auto-recorded")), plain
                )

    def test_densities_with_walls(self) -> None:
        """Points without a density have a record as well, but no gradient."""
        for name in ("langevin", "hmc", "nuts", "nuts with slices"):
            for wrapped in (False, True):
                found, calls = [], []
                for mode in MODES:
                    function = Counting(walled)
                    asked = recorded(function, 2) if wrapped else function
                    with use_kernels(mode):
                        result = SAMPLERS[name](asked, "auto-recorded")
                    found.append(everything(result))
                    calls.append(function.calls)
                with self.subTest(sampler=name, recorded=wrapped):
                    self.assertEqual(found, found[:1] * len(MODES))
                    plain = SAMPLERS[name](walled, "auto-reverse")
                    self.assertEqual(found[0], everything(plain))
                    # Three paths, and comparisons that become rarer and rarer
                    chains = getattr(result, "mcmc", result).chains
                    asked_for = sum(chain.evaluations for chain in chains)
                    self.assertLess(max(calls), 60)
                    self.assertGreater(asked_for, 40)

    def test_the_function_is_called_as_often_as_reported(self) -> None:
        """A loop in compiled code never asks for the same step twice."""
        for name, sampler in SAMPLERS.items():
            seen = []
            for mode in MODES[:2]:
                function = Counting(banana)
                with use_kernels(mode):
                    result = sampler(function, "auto")
                seen.append(function.calls)
                chains = getattr(result, "mcmc", result)
                reported = (
                    chains.evaluations
                    if hasattr(chains, "walkers")
                    else sum(chain.evaluations for chain in chains.chains)
                )
                with self.subTest(sampler=name, mode=mode):
                    self.assertEqual(function.calls, reported)
            self.assertEqual(len(set(seen)), 1)


class Failures(unittest.TestCase):
    """What a function raises or returns outside of its domain."""

    def test_errors_pass_through(self) -> None:
        """An error of the function ends the run at the same call."""
        for name, sampler in SAMPLERS.items():
            seen = []
            for mode in MODES[:2]:
                function = Failing(banana)
                with use_kernels(mode), self.assertRaises(LookupError) as caught:
                    sampler(function, "auto")
                seen.append((str(caught.exception), function.calls))
            with self.subTest(sampler=name):
                self.assertEqual(seen, [("the table ends here", 20)] * len(seen))

    def test_missing_numbers(self) -> None:
        """A density that is not a number is an error, or a point that is refused."""

        def broken(point: Any) -> Any:
            return banana(point) if point[0] < 0.9 else math.nan

        for name, sampler in SAMPLERS.items():
            for wrapped in (False, True):
                found = []
                for mode in MODES:
                    function = recorded(broken, 2) if wrapped else broken
                    with use_kernels(mode):
                        found.append(
                            outcome(
                                lambda s=sampler, f=function: everything(s(f, "auto"))
                            )
                        )
                with self.subTest(sampler=name, recorded=wrapped):
                    self.assertEqual(found, found[:1] * len(MODES))

    def test_a_density_without_a_scale(self) -> None:
        """Stepping out has a limit, and the message says why."""
        texts = set()
        for mode in MODES:
            with (
                use_kernels(mode),
                self.assertRaisesRegex(
                    ValueError, "stepping out did not end"
                ) as caught,
            ):
                slice_sampler(
                    recorded(lambda x: 0.0 * x[0], 1), (0.0,), draws=1, seed=1
                )
            texts.add(str(caught.exception))
        self.assertEqual(len(texts), 1)

    def test_a_density_that_changes(self) -> None:
        """A record is compared with its function again and again."""
        for name, sampler in SAMPLERS.items():
            for mode in MODES[:2]:
                with (
                    use_kernels(mode),
                    self.subTest(sampler=name, mode=mode),
                    self.assertRaises(RecordingError),
                ):
                    sampler(recorded(Drifting(banana), 2), "auto-recorded")


@needs_kernels
class Kernels(unittest.TestCase):
    """The loops one by one with random arguments."""

    def test_random_arguments(self) -> None:
        """In all modes the same bits, and most of the calls are answered."""
        load_users()
        for wrapper in MODULE.wrappers:
            make = chain_helpers.MAKERS.get(wrapper.kernel)
            if make is None:
                continue
            taken = wrapper.taken
            with self.subTest(kernel=wrapper.kernel):
                for seed in range(400):
                    found = []
                    for mode in MODES:
                        with use_kernels(mode):
                            given = made(make, seed)
                            found.append(outcome(lambda w=wrapper, g=given: w(*g)))
                    self.assertEqual(found, found[:1] * 3)
                self.assertGreater(wrapper.taken - taken, 200)

    def test_numbers_out_of_the_ordinary(self) -> None:
        """Trajectories that leave the range of the floats."""
        load_users()
        name = "hamiltonian_stretch"
        wrapper = next((w for w in MODULE.wrappers if w.kernel == name), None)
        if wrapper is None:
            self.skipTest("the functions of the C library have other last digits here")
        for seed in range(200):
            found = []
            for mode in MODES:
                given = list(made(chain_helpers.trajectory, seed))
                given[4] = random.Random(seed).choice((1e90, 1e160, 1e300, 5e-324))
                with use_kernels(mode):
                    found.append(outcome(lambda g=given: wrapper(*g)))
            self.assertEqual(found, found[:1] * 3)


class OutOfControl(unittest.TestCase):
    """Trajectories whose momentum is infinite."""

    def test_the_same_errors(self) -> None:
        """An infinite momentum is a divergence, or two of them are an error."""
        shapes = {1.0: 0, -1.0: 0}
        for sign in shapes:
            for metric in ("dense", "diag"):

                def steep(point: Any, sign: float = sign) -> Any:
                    return -1e190 * (point[0] + sign * point[1]) ** 2

                found = []
                for mode in MODES:
                    with use_kernels(mode):
                        found.append(
                            outcome(
                                lambda m=metric, f=steep: everything(
                                    hamiltonian_monte_carlo(
                                        *(f, (1e-20, 0.0)),
                                        **{"draws": 3, "warmup": 0, "seed": 1},
                                        **{"metric": m, "step_size": 1e140},
                                        initial_inverse_metric=(
                                            *((1.0, -0.5), (-0.5, 1.0)),
                                        ),
                                        adapt_step_size=False,
                                        gradient="auto-recorded",
                                        check_convergence=False,
                                    )
                                )
                            )
                        )
                with self.subTest(sign=sign, metric=metric):
                    self.assertEqual(found, found[:1] * len(MODES))
                shapes[sign] += found[0][0] == "raised"
        self.assertEqual(sorted(shapes.values()), [0, 1])


class Programs(unittest.TestCase):
    """Probabilistic programs repeat themselves from a record."""

    DATA = (0.4, 1.3, 0.2, -0.5, 0.9)

    def model(self, m: Any) -> None:
        """Declare a small model with transformed and derived values."""
        level = m.sample("level", Normal(0.0, 2.0))
        spread = m.sample("spread", Exponential(1.0))
        m.deterministic("ratio", level / spread)
        m.observe("y", ppl.elementwise(Normal, (level,) * 5, spread), self.DATA)

    def test_the_same_draws_as_the_reverse_mode(self) -> None:
        """Draws, statistics and counts, with every method that has a gradient."""
        options = {"draws": 20, "warmup": 30, "chains": 2, "seed": 1}
        for method in ("nuts", "hmc"):
            found = []
            for way in ("auto", "auto-reverse"):
                for mode in MODES:
                    with use_kernels(mode):
                        result = ppl.sample(
                            self.model, method=method, gradient=way, **options
                        )
                    self.assertEqual(result.gradient_method, "reverse")
                    found.append(
                        (everything(result.engine), everything(result.constrained))
                    )
            with self.subTest(method=method):
                self.assertEqual(found, found[:1] * len(found))

    def test_the_model_seldom_runs(self) -> None:
        """Hundreds of densities and gradients, and some runs of the model."""
        for method in ("nuts", "metropolis"):
            model = Counting(self.model)
            result = ppl.sample(
                model, method=method, draws=150, warmup=150, chains=2, seed=1
            )
            with self.subTest(method=method):
                self.assertGreater(result.engine.evaluations, 550)
                self.assertLess(model.calls, 120)

    def test_a_model_that_cannot_be_recorded(self) -> None:
        """It runs as before, and nobody is warned."""

        def model(m: Any) -> None:
            level = m.sample("level", Normal(0.0, 2.0))
            m.observe("y", Normal(math.atan(array("d", [level])[0]), 1.0), 0.4)

        options = {"draws": 5, "warmup": 5, "chains": 1, "seed": 1}
        found = []
        for way in ("auto", "auto-reverse"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                warnings.filterwarnings("error", ".*without a record.*")
                result = ppl.sample(model, gradient=way, **options)
            self.assertEqual(result.gradient_method, "finite-difference")
            found.append(everything(result.engine))
        self.assertEqual(found[0], found[1])


if __name__ == "__main__":
    unittest.main()
