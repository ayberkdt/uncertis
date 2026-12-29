"""Loops over samples, particles and implicit steps have the same bits (ADR-0716).

``tests/test_kernels.py`` compares every kernel with its function on random arguments.
Here the callers are compared: with kernels, without them, and checked.
"""

from __future__ import annotations

import dataclasses
import math
import random
import unittest
import warnings
from collections.abc import Callable
from functools import partial
from statistics import NormalDist
from typing import Any
from unittest import mock

from uncertis.core import kernels
from uncertis.core.kernels import use_kernels
from uncertis.inverse.filtering import particle_proposals
from uncertis.inverse.filtering.particle import bootstrap_particle_filter
from uncertis.inverse.filtering.state_space import (
    LinearGaussianStateSpace,
    NonlinearStateSpace,
    simulate,
)
from uncertis.numerics import admath, recorded
from uncertis.numerics.ode.stiff import integrate_stiff
from uncertis.numerics.optimize import least_squares
from uncertis.stats import distributions
from uncertis.stats.descriptive import bandwidth_selection, order
from uncertis.stats.distributions import Normal, _likelihood
from uncertis.stats.inference.mcmc import core as mcmc
from uncertis.uq.sensitivity.hsic import hsic_indices
from uncertis.uq.surrogates.polynomial_chaos import (
    _basis_row,
    hermite_orthonormal,
    legendre_orthonormal,
)

HAS_KERNELS = kernels.compiled_module("wrap") is not None
MODES = ("on", "check") if HAS_KERNELS else ()


def outcome(call: Callable[[], Any]) -> str:
    """Return a result or an error as text."""
    try:
        return repr(call())
    except (ArithmeticError, ValueError) as error:
        return repr(error)


class SameBits(unittest.TestCase):
    """A result without kernels is the result with them."""

    def same(self, call: Callable[[], Any]) -> Any:
        """Return the result; all modes have to agree."""
        with use_kernels("off"):
            expected = call()
        for mode in MODES:
            with self.subTest(mode=mode), use_kernels(mode):
                self.assertEqual(repr(call()), repr(expected))
        return expected


class Samples(SameBits):
    """Ranks, effective sample sizes and bandwidths."""

    def chains(self, keep: float, draws: int = 200) -> list[list[float]]:
        """Return four chains whose draws depend on each other."""
        stream, found = random.Random(draws), []
        for _ in range(4):
            state, chain = 0.0, []
            for _ in range(draws):
                state = keep * state + stream.gauss(0.0, 1.0)
                chain.append(state)
            found.append(chain)
        return found

    def test_ranks(self) -> None:
        """Against their definition, with equal values and runs of any length."""
        stream = random.Random(2)
        for size in (1, 15, 16, 17, 31, 33, 64, 200, 777):
            values = tuple([float(stream.randint(0, size // 2)) for _ in range(size)])
            found = self.same(lambda v=values: order.ranks(v))
            for value, rank in zip(values, found, strict=True):
                below = sum(other < value for other in values)
                equal = values.count(value)
                self.assertEqual(rank, below + (equal + 1) / 2)

    def test_effective_sample_sizes(self) -> None:
        """Slow, independent and alternating chains, short ones, and equal draws."""
        for keep in (0.0, 0.6, 0.97, -0.8):
            chains = self.chains(keep)
            size = self.same(lambda c=chains: mcmc.effective_sample_size(c))
            self.same(lambda c=chains: mcmc.bulk_effective_sample_size(c))
            self.same(lambda c=chains: mcmc.tail_effective_sample_size(c))
            self.same(lambda c=chains: mcmc.rank_normalized_rhat(c))
            # The size of an autoregressive chain is known; the estimate has a limit.
            known = min((1.0 - keep) / (1.0 + keep), math.log10(800.0))
            self.assertAlmostEqual(math.log(size / 800.0), math.log(known), delta=0.6)
        for draws in range(4, 24):
            self.same(lambda n=draws: mcmc.effective_sample_size(self.chains(0.5, n)))
        still = [[1.5] * 50] * 2
        size = self.same(lambda: mcmc.effective_sample_size(still))
        self.assertTrue(math.isnan(size))

    def test_draws_of_any_size(self) -> None:
        """A factor that is a power of two changes no digit, also at both ends."""
        chains = self.chains(0.7)
        expected = mcmc.effective_sample_size(chains)
        for power in (-1060, -500, 0, 500, 1015):
            scaled = [[math.ldexp(v, power) for v in chain] for chain in chains]
            found = self.same(lambda c=scaled: mcmc.effective_sample_size(c))
            if power > -1000:  # Below the normal range the draws lose digits.
                self.assertEqual(found, expected)

    def test_normal_scores_are_kept_and_right(self) -> None:
        """Whole ranks and those between them, with and without the table."""
        chains = [[round(v, 1) for v in chain] for chain in self.chains(0.5)]
        checked = mcmc._split_chains(mcmc._validated_chains(chains, minimum=4))
        found = mcmc._rank_normalize(checked)
        size = sum(map(len, checked))
        ranks = order.ranks([v for chain in checked for v in chain])
        expected = [NormalDist().inv_cdf((r - 0.375) / (size + 0.25)) for r in ranks]
        self.assertEqual([v for chain in found for v in chain], expected)
        self.assertFalse(all(map(float.is_integer, ranks)))
        with mock.patch.object(mcmc, "_MOST_KNOWN_SCORES", 10):
            self.assertEqual(mcmc._rank_normalize(checked), found)

    def test_more_than_a_million_distances(self) -> None:
        """The sums of the cross-validation have as many terms as there are pairs."""
        stream = random.Random(5)
        squares = [stream.random() for _ in range(2**20 + 50)]
        root = math.sqrt(8.0)
        for call in (
            lambda: bandwidth_selection._unbiased_sums(squares, 9.0, 1000.0, root),
            lambda: bandwidth_selection._biased_sums(squares, 9.0, 1000.0),
        ):
            before = [w.taken for w in self.wrappers()]
            self.same(call)
            after = [w.taken for w in self.wrappers()]
            if len(after) == 2:  # Another mathematical library may differ.
                self.assertEqual(sum(after) - sum(before), len(MODES))

    def wrappers(self) -> list[Any]:
        """Return the two functions if there are kernels."""
        both = bandwidth_selection._unbiased_sums, bandwidth_selection._biased_sums
        return [f for f in both if hasattr(f, "taken")]

    def test_bandwidths(self) -> None:
        """All criteria."""
        stream = random.Random(6)
        values = [stream.gauss(0.0, 1.0) for _ in range(60)]

        def chosen(method: str) -> Any:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # The best value may be at an end.
                return bandwidth_selection.select_kde_bandwidth(values, method=method)

        for method in ("likelihood", "ucv", "bcv"):
            self.same(partial(chosen, method))

    def test_dependence(self) -> None:
        """The index of a dependence that is not linear, and its error."""
        stream = random.Random(7)
        runs = [(stream.gauss(0.0, 1.0), stream.random()) for _ in range(40)]
        output = [a * a + 0.1 * b for a, b in runs]
        for test in ("gamma", "permutation"):
            self.same(lambda t=test: hsic_indices(runs, output, test=t, seed=3))


class Laws(SameBits):
    """The tails of the normal law and the basis of a polynomial chaos."""

    def test_far_tails(self) -> None:
        """Both sides, against each other and the asymptotic series."""
        law = Normal(0.3, 1.7)
        for z in (0.0, 0.69, 0.71, 3.0, 8.0, 20.0, 37.0, 38.6):
            above = self.same(lambda z=z: law.sf(0.3 + 1.7 * z))
            below = self.same(lambda z=z: law.cdf(0.3 - 1.7 * z))
            if 0.0 < above > 1e-290:
                self.assertAlmostEqual(below / above, 1.0, delta=1e-12)
            if z >= 20.0 and above > 1e-290:
                series = math.exp(-0.5 * z * z) / (z * math.sqrt(2.0 * math.pi))
                self.assertAlmostEqual(above / series, 1.0 - 1.0 / z**2, delta=1e-4)
        for x in (-1e200, 1e200, 5e-324, -math.inf, math.inf):
            self.same(lambda x=x: (law.cdf(x), law.sf(x)))

    def test_likelihoods_of_samples(self) -> None:
        """All recorded laws, also at the edges of their domain."""
        stream = random.Random(11)
        special = (0.0, 1.0, -1.0, 1e-300, 1e8, 0.5, -0.0)
        for name in sorted(_likelihood.RECORDED_LAWS):
            kind = getattr(distributions, name)
            choices = {"kind": "min"} if name == "Gumbel" else {}
            count = sum(f.init for f in dataclasses.fields(kind)) - len(choices)
            built = 0
            for trial in range(60):
                given = [stream.gauss(1.0, 1.0) for _ in range(count)]
                if trial % 5 == 4:
                    given[stream.randrange(count)] = stream.choice(special)
                try:
                    law = kind(*given, **choices)
                except ValueError:
                    continue
                built += 1
                sample = [stream.gauss(1.0, 1.0) for _ in range(stream.randint(1, 12))]
                if trial % 3 == 2:
                    sample[stream.randrange(len(sample))] = stream.choice(special)
                expected = outcome(
                    lambda law=law, x=sample: math.fsum(map(law.log_pdf, x))
                )
                for mode in ("off", *MODES):
                    with (
                        self.subTest(law=name, trial=trial, mode=mode),
                        use_kernels(mode),
                        warnings.catch_warnings(),
                    ):
                        warnings.simplefilter("error")
                        found = outcome(
                            lambda law=law, x=sample: _likelihood.log_likelihood(law, x)
                        )
                        self.assertEqual(found, expected)
            self.assertGreater(built, 15)
            if HAS_KERNELS:
                names = _likelihood._parameters_of(kind)[:count]
                record = _likelihood._record_of(kind, names, tuple(choices.items()))
                self.assertGreater(record.report().answered, 100)

    def test_likelihoods_of_other_laws(self) -> None:
        """A law of the user, whole numbers, and a value that the law refuses."""
        level = [1.0]

        class Own(Normal):
            """It depends on something that is not among its parameters."""

            def log_pdf(self, x: float) -> float:
                return level[0]

        Own.__name__ = "Normal"
        sample = [0.1, 0.2, 0.3, 0.4, 0.5]
        for mode in ("off", *MODES):
            with use_kernels(mode):
                for level[0] in (1.0, 2.0):
                    found = _likelihood.log_likelihood(Own(0.0, 1.0), sample)
                    self.assertEqual(found, 5.0 * level[0])
                whole = _likelihood.log_likelihood(Normal(0.0, 1.0), [1, 2, 3, 4, 5])
                floats = _likelihood.log_likelihood(
                    Normal(0.0, 1.0), [1.0, 2.0, 3.0, 4.0, 5.0]
                )
                self.assertEqual(whole, floats)
                with self.assertRaises(ValueError):
                    _likelihood.log_likelihood(Normal(0.0, 1.0), [*sample, math.nan])

    def test_products_of_polynomials(self) -> None:
        """Against the products as they are defined."""
        point, indices = (0.3, -1.2, 0.9), ((0, 0, 0), (1, 0, 2), (4, 1, 0), (0, 3, 1))
        for basis, family in (
            ("hermite", hermite_orthonormal),
            ("legendre", legendre_orthonormal),
        ):
            found = self.same(lambda b=basis: _basis_row(point, b, indices, 4))
            tables = [family(x, 4) for x in point]
            for alpha, value in zip(indices, found, strict=True):
                product = 1.0
                for table, a in zip(tables, alpha, strict=True):
                    product *= table[a]
                self.assertEqual(value, product)
        with self.assertRaisesRegex(ValueError, "one degree for every variable"):
            _basis_row(point, "hermite", ((1, 0),), 4)


class Filters(SameBits):
    """Particles that move together, with the noise that single ones got."""

    def linear(self, controlled: bool) -> LinearGaussianStateSpace:
        """Return a model with two states, one observation and perhaps a control."""
        more = {"control_matrix": ((0.0,), (0.1,))} if controlled else {}
        return LinearGaussianStateSpace(
            ((1.0, 0.1), (0.0, 0.95)),
            ((0.01, 0.002), (0.002, 0.02)),
            ((1.0, 0.3),),
            ((0.1,),),
            (0.5, 0.0),
            ((0.1, 0.0), (0.0, 0.1)),
            **more,
        )

    def test_linear_models(self) -> None:
        """All three filters, with a missing observation and with controls."""
        for controlled in (False, True):
            model = self.linear(controlled)
            controls = [(0.3 * k,) for k in range(8)] if controlled else None
            data = list(simulate(model, 8, seed=1, controls=controls).observations)
            data[3] = None
            options: dict[str, Any] = {"particles": 30, "seed": 2, "controls": controls}
            for name in (
                "optimal_proposal_particle_filter",
                "auxiliary_particle_filter",
            ):
                run = getattr(particle_proposals, name)
                self.same(lambda r=run, m=model, d=data, o=options: r(m, d, **o))
            self.same(
                lambda m=model, d=data, o=options: bootstrap_particle_filter(m, d, **o)
            )

    def test_the_noise_of_a_particle_filter(self) -> None:
        """Particle after particle, entry after entry, as before ADR-0716."""
        model = self.linear(False)
        stream = random.Random(9)
        means = [(0.1 * k, -0.2 * k) for k in range(5)]
        lower = ((1.0, 0.0), (0.5, 2.0))
        from uncertis.inverse.filtering import state_space

        found = state_space._gaussian_cloud(stream.gauss, means, lower)
        stream = random.Random(9)
        expected = []
        for mean in means:
            z = (stream.gauss(), stream.gauss())
            expected.append(state_space._affine(lower, z, mean))
        self.assertEqual(list(found), expected)
        self.assertEqual(
            list(model._propagate_cloud(means, None)),
            [model._propagate(x, None) for x in means],
        )
        with self.assertRaises(ValueError):
            state_space._affine_cloud(lower, means, means[:-1])
        with self.assertRaises(ValueError):
            state_space._affine_cloud(lower, [(1.0,)], None)

    def test_a_model_that_is_not_linear(self) -> None:
        """Its functions are called for one particle after the other."""
        calls: list[tuple[float, ...]] = []

        def move(x: Any) -> tuple[float, ...]:
            calls.append(tuple(x))
            return (0.9 * x[0] + math.sin(x[0]),)

        model = NonlinearStateSpace(
            transition_function=move,
            process_covariance=((0.1,),),
            observation_function=lambda x: (x[0] ** 3,),
            observation_covariance=((0.5,),),
            initial_mean=(0.2,),
            initial_covariance=((0.3,),),
            state_dimension=1,
            observation_dimension=1,
        )
        data = [(0.1,), None, (0.7,)]
        self.same(lambda: bootstrap_particle_filter(model, data, particles=20, seed=4))
        self.assertEqual(len(calls), 60 * (1 + len(MODES)))


class Steps(SameBits):
    """Implicit steps and the solution of least squares problems."""

    def test_stiff_equations(self) -> None:
        """A full matrix, a band, and constraints; the kernels are asked."""

        def reaction(t: Any, y: Any) -> tuple[Any, ...]:
            slow, fast, square = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
            return (fast - slow, slow - fast - square, square)

        def heat(t: Any, y: Any) -> list[Any]:
            ends = [1.0, *y, 0.0]
            return [
                400.0 * (a - 2.0 * b + c) - b**3
                for a, b, c in zip(ends, ends[1:], ends[2:], strict=False)
            ]

        def pendulum(t: Any, y: Any) -> tuple[Any, ...]:
            return (y[1], -y[0] - y[2], y[2] - 0.1 * y[1] ** 3)

        self.same(lambda: integrate_stiff(reaction, (1.0, 0.0, 0.0), (0.0, 1e3)))
        self.same(lambda: integrate_stiff(heat, (0.5,) * 15, (0.0, 0.3)))
        self.same(
            lambda: integrate_stiff(
                pendulum, (1.0, 0.0, 0.0), (0.0, 2.0), mass=(1.0, 1.0, 0.0)
            )
        )
        if HAS_KERNELS:
            from uncertis.numerics.ode import _elimination, _radau

            for name, function in (
                ("eliminated", _elimination._eliminated),
                ("eliminated_solution", _elimination._solution),
                ("stage_round", _radau._round),
            ):
                # Some Pythons multiply complex numbers in a way that no kernel knows.
                if name not in kernels.kernel_report().excluded:
                    self.assertGreater(getattr(function, "taken", 0), 0)

    def test_a_fit(self) -> None:
        """A curve, one with a parameter that has no effect, and a failing point."""
        times = [0.2 * k for k in range(12)]
        seen = [2.0 * math.exp(-0.7 * t) + 0.01 * math.sin(9.0 * t) for t in times]

        def curve(p: Any) -> list[float]:
            return [
                p[0] * math.exp(-p[1] * t) - y for t, y in zip(times, seen, strict=True)
            ]

        def idle(p: Any) -> list[float]:
            return [v + 0.0 * p[2] for v in curve(p)]

        def limited(p: Any) -> list[float]:
            return [*curve(p), 0.01 * math.log(p[1])]

        self.assertTrue(self.same(lambda: least_squares(curve, (1.0, 1.0))).converged)
        self.same(lambda: least_squares(idle, (1.0, 1.0, 1.0)))
        self.same(lambda: least_squares(limited, (1.0, 1e-9)))

    def test_a_fit_with_a_record(self) -> None:
        """Residuals that are recorded give the same result and the same counts.

        The Jacobian is formed from one request for all points, and a trial step may
        leave the domain of the function.
        """
        times = [0.2 * k for k in range(12)]
        seen = [2.0 * math.exp(-0.7 * t) + 0.01 * math.sin(9.0 * t) for t in times]

        def curve(p: Any) -> list[Any]:
            return [
                p[0] * admath.exp(-p[1] * t) - y
                for t, y in zip(times, seen, strict=True)
            ]

        def rooted(p: Any) -> list[Any]:
            return [v / admath.sqrt(p[2]) for v in curve(p)]

        for function, start in (
            (curve, (1.0, 1.0)),
            (curve, (0.0, 0.0)),
            (curve, (5.0, -3.0)),
            (rooted, (1.0, 1.0, 0.01)),
        ):
            with self.subTest(function=function.__name__, start=start):
                plain = self.same(lambda f=function, x=start: least_squares(f, x))
                record = recorded(function, len(start))
                again = self.same(lambda f=record, x=start: least_squares(f, x))
                self.assertEqual(repr(again), repr(plain))


if __name__ == "__main__":
    unittest.main()
