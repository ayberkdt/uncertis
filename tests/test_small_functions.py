"""Functions that only other functions called, each against a reference of its own.

The references are closed forms, sums over all outcomes with exact fractions,
published numbers or quadrature that is written out here. ADR-0768 says how these
functions were found.
"""

from __future__ import annotations

import math
import random
import tempfile
import unittest
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

from uncertis.core import RandomStream
from uncertis.core.units import conversion_map
from uncertis.core.validation import (
    require_finite_complex,
    require_non_negative_finite_real,
)
from uncertis.engineering import cost
from uncertis.engineering.aerospace import (
    engine_reliability,
    orbital_decay,
    power_budget,
    reentry_casualty,
)
from uncertis.engineering.reliability import ModelLimitState
from uncertis.engineering.reliability.model_based import correlated_importance
from uncertis.engineering.systems import (
    BDD,
    ExponentialComponent,
    SystemModel,
    k_out_of_n,
    parallel,
    series,
)
from uncertis.engineering.systems.structure import (
    compile_expression,
    expression_components,
)
from uncertis.inverse.assimilation.enkf import ensemble_forecast, initial_ensemble
from uncertis.inverse.filtering import GaussianState, LinearGaussianStateSpace
from uncertis.inverse.filtering.extended import unscented_update
from uncertis.inverse.filtering.kalman import (
    gain_from_cross_covariance,
    gaussian_log_density,
)
from uncertis.measurement.data.dataset_manifest import sha256_file
from uncertis.measurement.design.blocking.incomplete_blocks import (
    BalancedIncompleteBlockDesign,
    randomized_bibd,
    randomized_graeco_latin,
    reproduce_blocks_ext_randomization,
)
from uncertis.measurement.estimation.consistency import nis_statistics
from uncertis.measurement.frames.rotations import skew
from uncertis.methodlab.estimators import Draw, summarize_draws
from uncertis.numerics.linalg.dense import cholesky_solve_many, outer
from uncertis.numerics.linalg.kkt import dense_schur_complement
from uncertis.numerics.optimize.manifold.embedded import Sphere, require_manifold
from uncertis.stats.conformal.regression import as_predictor
from uncertis.stats.distributions import Beta, Normal, Uniform
from uncertis.stats.inference.mcmc.hierarchical import beta_binomial_log_likelihood
from uncertis.stats.information.differential import gev_entropy
from uncertis.stats.information.geometry import (
    bernoulli_fisher_information,
    binomial_fisher_information,
    exponential_fisher_information,
    gamma_fisher_information,
    poisson_fisher_information,
)
from uncertis.stats.probability.limit_theorems import delta_method_variance
from uncertis.stats.processes.continuous import uniform_grid
from uncertis.stats.processes.random_fields import as_points
from uncertis.stats.processes.sde import ScalarSDE, solve_sde
from uncertis.stats.timeseries.descriptive import centered_moving_average
from uncertis.uq import QuantityOfInterest
from uncertis.uq.gum.monte_carlo import draw_independent
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.modeling.benchmarks import ishigami
from uncertis.uq.propagation.study import summarize
from uncertis.uq.sampling.designs import radical_inverse
from uncertis.uq.validation.scoring import crps_logistic, reliability_bin_edges
from uncertis.uq.validation.shift import median_heuristic_bandwidth
from uncertis.uq.verification.evaluation import json_safe
from uncertis.workflow import MissionAssessment
from uncertis.workflow.mission import render_mission_report


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


class CoreTests(unittest.TestCase):
    """Units and checks of numbers."""

    def test_conversion_map(self) -> None:
        """Scale and offset between units with and without an own zero."""
        self.assertEqual(conversion_map("degC", "K"), (1.0, 273.15))
        scale, offset = conversion_map("K", "degC")
        self.assertEqual((scale, offset), (1.0, -273.15))
        scale, offset = conversion_map("km", "m")
        self.assertEqual((scale, offset), (1000.0, 0.0))
        self.assertEqual(conversion_map("h", "s"), (3600.0, 0.0))
        with self.assertRaises(ValueError):
            conversion_map("m", "s")
        with self.assertRaises(KeyError):
            conversion_map("m", "parrot")

    def test_checks_of_numbers(self) -> None:
        """Valid numbers are returned in one type, others are refused."""
        self.assertEqual(require_finite_complex(3, name="z"), 3 + 0j)
        self.assertEqual(require_finite_complex(2 - 1j, name="z"), 2 - 1j)
        self.assertIsInstance(require_finite_complex(3, name="z"), complex)
        for wrong in (True, "1", None):
            with self.assertRaisesRegex(TypeError, "z must be"):
                require_finite_complex(wrong, name="z")
        for bad in (math.inf, complex(0.0, math.nan)):
            with self.assertRaisesRegex(ValueError, "z must have finite"):
                require_finite_complex(bad, name="z")
        self.assertEqual(require_non_negative_finite_real(0, name="x"), 0.0)
        self.assertEqual(require_non_negative_finite_real(2.5, name="x"), 2.5)
        for small in (-1e-300, math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "x must be"):
                require_non_negative_finite_real(small, name="x")
        with self.assertRaises(TypeError):
            require_non_negative_finite_real(True, name="x")


class EngineeringTests(unittest.TestCase):
    """Reliability, cost and the made-up data of demonstrations."""

    def test_reliability_of_a_product(self) -> None:
        """Mean, spread and indices of ``x y`` for two Beta laws are known."""
        x, y = Beta(8.0, 2.0), Beta(9.0, 3.0)
        mean_x, mean_y = 0.8, 0.75
        var_x, var_y = 16.0 / (100.0 * 11.0), 27.0 / (144.0 * 13.0)
        variance = var_x * var_y + var_x * mean_y**2 + var_y * mean_x**2
        found = engine_reliability.propagate_reliability(
            lambda p: p["x"] * p["y"] * p["one"],
            {"x": x, "y": y, "one": 1.0},
            samples=20000,
            sobol_samples=20000,
            seed=4,
        )
        error = math.sqrt(variance / 20000)
        self.assertLess(abs(found.mean - mean_x * mean_y), 4.5 * error)
        self.assertAlmostEqual(
            found.standard_deviation / math.sqrt(variance), 1.0, delta=0.03
        )
        self.assertEqual(found.input_names, ("x", "y"))
        assert found.sobol_first is not None and found.sobol_total is not None
        self.assertAlmostEqual(
            found.sobol_first[0], var_x * mean_y**2 / variance, delta=0.03
        )
        self.assertAlmostEqual(
            found.sobol_total[1], 1.0 - var_x * mean_y**2 / variance, delta=0.03
        )
        low, high = found.interval
        inside = simpson(
            lambda u: y.cdf(min(high / u, 1.0)) * x.pdf(u), 1e-9, 1.0, 2000
        ) - simpson(lambda u: y.cdf(min(low / u, 1.0)) * x.pdf(u), 1e-9, 1.0, 2000)
        self.assertAlmostEqual(inside, 0.9, delta=0.012)
        with self.assertRaises(ValueError):
            engine_reliability.propagate_reliability(lambda p: 1.0, {})

    def test_made_up_data_of_demonstrations(self) -> None:
        """The data are those that the docstrings name, and they fit together."""
        air = orbital_decay.demonstration_thermosphere()
        self.assertAlmostEqual(air.density(150e3, 1.0), 2e-9, delta=1e-24)
        lower = 2e-9 * math.exp(-150.0 / 30.0)
        self.assertAlmostEqual(air.density(300e3, 1.0) / lower, 1.0, places=12)
        upper = lower * math.exp(-200.0 / 55.0 - 100.0 / 90.0)
        self.assertAlmostEqual(air.density(600e3, 1.0) / upper, 1.0, places=12)
        design = power_budget.demonstration_design()
        period = 2.0 * math.pi * math.sqrt((6378.137e3 + 600e3) ** 3 / 3.986004418e14)
        self.assertAlmostEqual(
            power_budget.orbital_period(design.altitude) / period, 1.0, places=4
        )
        self.assertEqual((design.total_strings, design.dod_max), (20, 0.4))
        self.assertAlmostEqual(math.degrees(design.incidence_angle), 10.0, places=12)
        materials = reentry_casualty.demonstration_materials()
        self.assertEqual(
            sorted(materials), ["aluminium_like", "steel_like", "titanium_like"]
        )
        for name, material in materials.items():
            self.assertEqual(material.name, name)
        # Heat that melts one kilogram from 300 K: c (T - 300) + L.
        light, hard = materials["aluminium_like"], materials["titanium_like"]
        self.assertEqual(900.0 * 630.0 + 3.9e5, self._heat(light))
        self.assertGreater(self._heat(hard), self._heat(light))

    @staticmethod
    def _heat(material: reentry_casualty.Material) -> float:
        """Return the heat in J that melts one kilogram from 300 K."""
        warm = material.specific_heat * (material.melt_temperature - 300.0)
        return warm + material.heat_of_fusion

    def test_cost_rate_of_overhauls(self) -> None:
        """A power law has its cheapest period in closed form."""
        scale, shape, overhaul, repair = 1000.0, 2.5, 50.0, 8.0

        def expected(t: float) -> float:
            """Return the expected number of failures up to ``t``."""
            return float((t / scale) ** shape)

        best = scale * (overhaul / (repair * (shape - 1.0))) ** (1.0 / shape)
        rate = cost.periodic_overhaul_cost_rate(expected, best, overhaul, repair)
        exact = overhaul * shape / ((shape - 1.0) * best)
        self.assertAlmostEqual(rate / exact, 1.0, places=13)
        for other in (0.9 * best, 1.1 * best):
            self.assertGreater(
                cost.periodic_overhaul_cost_rate(expected, other, overhaul, repair),
                rate,
            )
        with self.assertRaises(ValueError):
            cost.periodic_overhaul_cost_rate(expected, 0.0, overhaul, repair)

    def test_discounted_rate_factor(self) -> None:
        """A rate that halves the value over the horizon, none, and a tiny one."""
        rate = math.log(2.0) / 10.0
        self.assertAlmostEqual(
            cost.discounted_rate_factor(10.0, rate), 0.5 / rate, places=13
        )
        self.assertEqual(cost.discounted_rate_factor(7.0), 7.0)
        # H - r H^2 / 2 + r^2 H^3 / 6: no digits are lost for a small rate.
        self.assertAlmostEqual(
            cost.discounted_rate_factor(2.0, 1e-9), 2.0 - 2e-9, delta=1e-15
        )
        with self.assertRaises(ValueError):
            cost.discounted_rate_factor(-1.0, 0.1)

    def test_importance_of_correlated_inputs(self) -> None:
        """For two inputs the factor of the correlation is solved by hand."""
        rho, root = 0.6, 0.8
        inputs = [
            RandomInput("a", Normal(0.0, 1.0)),
            RandomInput("b", Normal(1.0, 2.0)),
        ]
        quantity = (QuantityOfInterest("y", "sum"),)

        def state(correlation: tuple[tuple[float, ...], ...] | None) -> ModelLimitState:
            """Return a limit state with this correlation."""
            law = JointInput(tuple(inputs), correlation)
            model = ProbabilisticModel(law, lambda p: {"y": p["a"] + p["b"]}, quantity)
            return ModelLimitState(model, "y", 5.0)

        alpha = (0.28, 0.96)
        found = correlated_importance(state(((1.0, rho), (rho, 1.0))), alpha)
        # L' x = alpha with L = [[1, 0], [rho, root]].
        second = alpha[1] / root
        first = alpha[0] - rho * second
        size = math.hypot(first, second)
        self.assertAlmostEqual(found[0], first / size, places=14)
        self.assertAlmostEqual(found[1], second / size, places=14)
        self.assertEqual(correlated_importance(state(None), alpha), alpha)
        with self.assertRaises(ValueError):
            correlated_importance(state(None), (1.0,))

    def test_expressions_of_systems(self) -> None:
        """Every state of the components gives the value of the expression."""
        structure = series("A", parallel("B", "A", "C"), k_out_of_n(2, "C", "D", "E"))
        names = expression_components(structure)
        self.assertEqual(names, ("A", "B", "C", "D", "E"))
        bdd = BDD(names)
        root = compile_expression(structure, bdd)
        for bits in range(32):
            on = {name: bool(bits >> i & 1) for i, name in enumerate(names)}
            works = on["A"] and on["C"] + on["D"] + on["E"] >= 2
            self.assertEqual(bdd.evaluate(root, on), works)
        other = BDD()
        renamed = compile_expression(parallel("A", "B"), other, lambda n: n + "1")
        self.assertEqual(set(other.support(renamed)), {"A1", "B1"})


class InverseTests(unittest.TestCase):
    """Parts of filters."""

    def setUp(self) -> None:
        """Keep a model with one position, one speed and one reading."""
        self.model = LinearGaussianStateSpace(
            ((1.0, 2.0), (0.0, 1.0)),
            ((0.5, 0.2), (0.2, 0.3)),
            ((1.0, 0.0),),
            ((4.0,),),
            (1.0, -1.0),
            ((2.0, 0.6), (0.6, 1.0)),
        )

    def _check_law(
        self,
        members: tuple[tuple[float, ...], ...],
        mean: tuple[float, float],
        covariance: tuple[tuple[float, float], tuple[float, float]],
    ) -> None:
        """Compare means and covariances of many members with known ones."""
        n = len(members)
        found = [math.fsum(m[i] for m in members) / n for i in range(2)]
        for i in range(2):
            self.assertLess(
                abs(found[i] - mean[i]), 4.5 * math.sqrt(covariance[i][i] / n)
            )
            for j in range(2):
                value = math.fsum(
                    (m[i] - found[i]) * (m[j] - found[j]) for m in members
                ) / (n - 1)
                spread = covariance[i][i] * covariance[j][j] + covariance[i][j] ** 2
                self.assertLess(
                    abs(value - covariance[i][j]), 4.5 * math.sqrt(spread / n)
                )

    def test_ensembles(self) -> None:
        """Members have the law of the start and of the next step."""
        start = initial_ensemble(self.model, 20000, seed=3)
        self._check_law(start.members, (1.0, -1.0), ((2.0, 0.6), (0.6, 1.0)))
        later = ensemble_forecast(self.model, start, seed=4)
        # F P F' + Q and F m by hand.
        self._check_law(later.members, (-1.0, -1.0), ((8.9, 2.8), (2.8, 1.3)))
        self.assertEqual(
            start.members, initial_ensemble(self.model, 20000, seed=3).members
        )
        with self.assertRaises(ValueError):
            initial_ensemble(self.model, 1)

    def test_unscented_update_of_a_linear_reading(self) -> None:
        """For a linear reading it is the rule of Kalman, by hand."""
        state = GaussianState((1.0, -1.0), ((2.0, 0.6), (0.6, 1.0)))
        found = unscented_update(self.model, state, (4.0,))
        self.assertAlmostEqual(found.state.mean[0], 2.0, places=12)
        self.assertAlmostEqual(found.state.mean[1], -0.7, places=12)
        self.assertAlmostEqual(found.state.covariance[0][0], 2.0 - 4.0 / 6.0, places=12)
        self.assertAlmostEqual(found.state.covariance[0][1], 0.6 - 0.2, places=12)
        self.assertAlmostEqual(found.state.covariance[1][1], 1.0 - 0.06, places=12)
        exact = -0.5 * math.log(2.0 * math.pi * 6.0) - 0.5 * 9.0 / 6.0
        self.assertAlmostEqual(found.log_likelihood, exact, places=12)

    def test_gain_and_density(self) -> None:
        """The inverse of a table with two rows is known."""
        gain = gain_from_cross_covariance(
            ((1.0, 0.0), (2.0, 5.0), (0.0, 3.0)), ((2.0, 1.0), (1.0, 2.0))
        )
        # The inverse is (2, -1; -1, 2) / 3.
        for row, exact in zip(gain, ((2, -1), (-1, 8), (-3, 6)), strict=True):
            for value, wanted in zip(row, exact, strict=True):
                self.assertAlmostEqual(value, wanted / 3.0, places=14)
        density = gaussian_log_density((1.0, 2.0), ((2.0, 1.0), (1.0, 2.0)))
        # The determinant is 3 and the quadratic form 2.
        self.assertAlmostEqual(
            density, -math.log(2.0 * math.pi) - 0.5 * math.log(3.0) - 1.0, places=14
        )
        with self.assertRaises(ValueError):
            gaussian_log_density((1.0, 2.0), ((1.0, 2.0), (2.0, 1.0)))


class MeasurementTests(unittest.TestCase):
    """Records, consistency and rotations."""

    def test_published_digests(self) -> None:
        """The digest of ``abc`` is the example of FIPS 180."""
        exact = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "abc.bin"
            path.write_bytes(b"abc")
            self.assertEqual(sha256_file(path), (3, exact))
            self.assertEqual(sha256_file(path, chunk_size=1), (3, exact))
            with self.assertRaises(ValueError):
                sha256_file(path, chunk_size=0)

    def test_records_of_block_designs(self) -> None:
        """The same record comes from the seed and the parameters."""
        fano = BalancedIncompleteBlockDesign(
            7, tuple(tuple(sorted({i, (i + 1) % 7, (i + 3) % 7})) for i in range(7))
        )
        record = randomized_bibd(fano, 11).record
        self.assertEqual(reproduce_blocks_ext_randomization(record), record)
        square = randomized_graeco_latin(5, 12).record
        self.assertEqual(reproduce_blocks_ext_randomization(square), square)
        self.assertNotEqual(record.digest, randomized_bibd(fano, 13).record.digest)

    def test_innovations(self) -> None:
        """Quadratic forms by hand."""
        found = nis_statistics(
            [(1.0, 2.0), (3.0, 0.0)],
            [((2.0, 1.0), (1.0, 2.0)), ((9.0, 0.0), (0.0, 1.0))],
        )
        self.assertAlmostEqual(found[0], 2.0, places=14)
        self.assertAlmostEqual(found[1], 1.0, places=14)

    def test_skew(self) -> None:
        """The matrix of a vector gives the vector product."""
        v, u = (1.0, -2.0, 3.0), (4.0, 5.0, -6.0)
        found = tuple(
            sum(a * b for a, b in zip(row, u, strict=True)) for row in skew(v)
        )
        self.assertEqual(found, (-3.0, 18.0, 13.0))


class NumericsTests(unittest.TestCase):
    """Dense linear algebra and protocols."""

    def test_moments_of_draws(self) -> None:
        """Mean, variance, fourth moment and cost of four draws."""
        draws = [
            Draw(v, c) for v, c in ((1.0, 2.0), (2.0, 4.0), (4.0, 2.0), (9.0, 4.0))
        ]
        found = summarize_draws("plain", draws)
        self.assertEqual((found.name, found.mean), ("plain", 4.0))
        # Deviations -3, -2, 0, 5.
        self.assertAlmostEqual(found.variance, 38.0 / 3.0, places=14)
        self.assertAlmostEqual(found.fourth_central_moment, 722.0 / 4.0, places=12)
        self.assertEqual(found.mean_cost, 3.0)
        with self.assertRaises(ValueError):
            summarize_draws("one", draws[:1])

    def test_products_and_solutions(self) -> None:
        """Whole numbers have whole results."""
        self.assertEqual(
            outer((1.0, 2.0), (3.0, -4.0, 5.0)), ((3.0, -4.0, 5.0), (6.0, -8.0, 10.0))
        )
        # L L' = (4, 2; 2, 10).
        lower = ((2.0, 0.0), (1.0, 3.0))
        found = cholesky_solve_many(lower, [(2.0, -8.0), (6.0, 12.0)])
        self.assertEqual(found, ((1.0, -1.0), (1.0, 1.0)))
        self.assertEqual(cholesky_solve_many(lower, []), ())

    def test_schur_complement(self) -> None:
        """``A H^-1 A' + g I`` with fractions."""
        h = (Fraction(2), Fraction(5), Fraction(4))
        a = ((1, 2, 0), (3, -1, 2))

        def solve(v: tuple[float, ...]) -> tuple[float, ...]:
            """Return the solution for the diagonal table."""
            return tuple(x / float(d) for x, d in zip(v, h, strict=True))

        found, count = dense_schur_complement(solve, a, dual_shift=0.25)
        self.assertEqual(count, 2)
        for i in range(2):
            for j in range(2):
                exact = sum(Fraction(a[i][k] * a[j][k]) / h[k] for k in range(3))
                exact += Fraction(1, 4) * (i == j)
                self.assertAlmostEqual(found[i][j], float(exact), places=14)
        self.assertEqual(found[0][1], found[1][0])
        with self.assertRaises(ValueError):
            dense_schur_complement(solve, a, max_entries=3)

    def test_protocols(self) -> None:
        """Objects with the needed methods pass, others are refused."""
        ball = Sphere(3)
        self.assertIs(require_manifold(ball), ball)
        with self.assertRaises(TypeError):
            require_manifold(object())

        class Model:
            """A surrogate with a slope of two."""

            dimension = 1

            def predict(self, point: tuple[float, ...]) -> float:
                """Return twice the first coordinate."""
                return 2.0 * point[0]

        self.assertEqual(as_predictor(Model())((3.0,)), 6.0)
        self.assertEqual(as_predictor(lambda x: x[0] + 1.0)((3.0,)), 4.0)
        with self.assertRaises(TypeError):
            as_predictor(3.0)  # type: ignore[arg-type]


class StatisticsTests(unittest.TestCase):
    """Likelihoods, information and processes."""

    def test_beta_binomial_law(self) -> None:
        """Probabilities are fractions for whole parameters, with the sum one."""
        for y in range(7):
            # For the uniform prior every count has the same probability.
            self.assertAlmostEqual(
                beta_binomial_log_likelihood([y], [6], 1.0, 1.0),
                -math.log(7.0),
                places=13,
            )
        total = Fraction(0)
        for y in range(6):
            # C(5, y) B(y + 2, 8 - y) / B(2, 3) with factorials.
            beta = Fraction(
                math.factorial(y + 1) * math.factorial(7 - y), math.factorial(9)
            )
            exact = math.comb(5, y) * beta * 12
            total += exact
            self.assertAlmostEqual(
                beta_binomial_log_likelihood([y], [5], 2.0, 3.0),
                math.log(exact),
                places=13,
            )
        self.assertEqual(total, 1)
        pair = beta_binomial_log_likelihood([1, 4], [5, 5], 2.0, 3.0)
        parts = [beta_binomial_log_likelihood([y], [5], 2.0, 3.0) for y in (1, 4)]
        self.assertAlmostEqual(pair, math.fsum(parts), places=13)
        with self.assertRaises(ValueError):
            beta_binomial_log_likelihood([1], [2], 0.0, 1.0)

    def test_entropy_of_extreme_values(self) -> None:
        """Quadrature of ``-log f`` over the distribution function."""
        for scale, shape in ((2.0, 0.2), (0.5, -0.3), (3.0, 0.0)):

            def surprise(u: float, scale: float = scale, shape: float = shape) -> float:
                """Return minus the logarithm of the density at the quantile ``u``."""
                t = -math.log(u)
                if shape == 0.0:
                    x = -scale * math.log(t)
                    z = x / scale
                    return math.log(scale) + z + math.exp(-z)
                x = scale * (t ** (-shape) - 1.0) / shape
                base = 1.0 + shape * x / scale
                power = (1.0 + 1.0 / shape) * math.log(base)
                return math.log(scale) + power + base ** (-1.0 / shape)

            # u = s^3 (10 - 15 s + 6 s^2) removes the logarithms at both ends.
            def smooth(s: float, f: Callable[[float], float] = surprise) -> float:
                """Return the integrand after the change of variable."""
                u = s**3 * (10.0 - 15.0 * s + 6.0 * s * s)
                slope = 30.0 * (s * (1.0 - s)) ** 2
                return 0.0 if not 1e-15 < u < 1.0 - 1e-15 else f(u) * slope

            exact = simpson(smooth, 0.0, 1.0, 4000)
            self.assertAlmostEqual(gev_entropy(scale, shape), exact, places=7)
        nats = gev_entropy(2.0, 0.2)
        self.assertAlmostEqual(
            gev_entropy(2.0, 0.2, unit="bits") * math.log(2.0), nats, places=14
        )

    def test_information_of_counts(self) -> None:
        """Means of the squared score, by sums over all outcomes."""
        p = Fraction(3, 10)
        exact = p / p**2 + (1 - p) / (1 - p) ** 2
        ((found,),) = bernoulli_fisher_information(0.3)
        self.assertAlmostEqual(found, float(exact), places=13)
        exact = sum(
            (
                math.comb(6, k)
                * p**k
                * (1 - p) ** (6 - k)
                * (k / p - (6 - k) / (1 - p)) ** 2
                for k in range(7)
            ),
            Fraction(0),
        )
        ((found,),) = binomial_fisher_information(6, 0.3)
        self.assertAlmostEqual(found, float(exact), places=12)
        rate, weight, total = 2.5, math.exp(-2.5), 0.0
        for k in range(80):
            total += weight * (k / rate - 1.0) ** 2
            weight *= rate / (k + 1)
        ((found,),) = poisson_fisher_information(rate)
        self.assertAlmostEqual(found, total, places=13)
        for wrong in (0.0, 1.0):
            with self.assertRaises(ValueError):
                bernoulli_fisher_information(wrong)

    def test_information_of_waiting_times(self) -> None:
        """Means of the squared score, by quadrature, and a known series."""
        rate = 0.7
        exact = simpson(
            lambda x: (1.0 / rate - x) ** 2 * rate * math.exp(-rate * x),
            0.0,
            80.0,
            4000,
        )
        ((found,),) = exponential_fisher_information(rate)
        self.assertAlmostEqual(found, exact, places=8)
        table = gamma_fisher_information(3.0, 2.0)
        # The trigamma function at 3 is pi^2 / 6 - 1 - 1 / 4.
        self.assertAlmostEqual(table[0][0], math.pi**2 / 6.0 - 1.25, places=14)
        self.assertEqual(table[0][1], -0.5)
        self.assertEqual(table[1], (-0.5, 0.75))

    def test_delta_method(self) -> None:
        """The square of a mean has the variance ``4 m^2 v / n + 2 v^2 / n^2``."""
        mean, variance, n = 3.0, 4.0, 100
        found = delta_method_variance(2.0 * mean, variance, n)
        self.assertAlmostEqual(found, 1.44, places=14)
        exact = 4.0 * mean**2 * variance / n + 2.0 * variance**2 / n**2
        self.assertAlmostEqual(found / exact, 1.0, delta=3e-3)
        with self.assertRaises(ValueError):
            delta_method_variance(1.0, -1.0, 5)

    def test_grids_and_points(self) -> None:
        """The last time is the horizon; numbers become points."""
        grid = uniform_grid(0.3, 3)
        self.assertEqual((grid[0], grid[-1], len(grid)), (0.0, 0.3, 4))
        for k, t in enumerate(grid):
            self.assertAlmostEqual(t, 0.1 * k, places=15)
        with self.assertRaises(ValueError):
            uniform_grid(1.0, 0)
        self.assertEqual(as_points([1, 2.5]), ((1.0,), (2.5,)))
        self.assertEqual(as_points([(1, 2), (3, 4)]), ((1.0, 2.0), (3.0, 4.0)))
        for wrong in ([], [(1.0,), (1.0, 2.0)], [math.nan]):
            with self.assertRaises(ValueError):
                as_points(wrong)

    def test_growth_with_noise(self) -> None:
        """Errors of both schemes against the solution for the same noise."""
        drift, noise = 0.4, 0.5
        law = ScalarSDE(
            lambda t, x: drift * x, lambda t, x: noise * x, lambda t, x: noise
        )
        rng = random.Random(5)
        fine = 1 << 10
        errors: dict[tuple[str, int], float] = {}
        for _ in range(60):
            steps = [rng.gauss(0.0, math.sqrt(1.0 / fine)) for _ in range(fine)]
            end = math.exp(drift - 0.5 * noise**2 + noise * math.fsum(steps))
            for count in (32, 128):
                width = fine // count
                parts = [math.fsum(steps[i : i + width]) for i in range(0, fine, width)]
                for scheme in ("euler_maruyama", "milstein"):
                    path = solve_sde(
                        law, 1.0, 1.0, count, scheme=scheme, increments=parts
                    )
                    key = scheme, count
                    errors[key] = errors.get(key, 0.0) + (path.values[-1] - end) ** 2
        # Four times the steps: errors of the orders one half and one.
        plain = math.sqrt(errors["euler_maruyama", 32] / errors["euler_maruyama", 128])
        better = math.sqrt(errors["milstein", 32] / errors["milstein", 128])
        self.assertAlmostEqual(plain, 2.0, delta=0.6)
        self.assertAlmostEqual(better, 4.0, delta=0.8)
        self.assertLess(errors["milstein", 128], 0.1 * errors["euler_maruyama", 128])
        one = solve_sde(law, 1.0, 0.5, 1, scheme="milstein", increments=[0.2])
        self.assertAlmostEqual(
            one.values[-1], 1.0 + 0.2 + 0.1 + 0.125 * (0.04 - 0.5), places=15
        )
        with self.assertRaises(ValueError):
            solve_sde(law, 1.0, 1.0, 4, increments=[0.0])

    def test_moving_average(self) -> None:
        """A cycle with the sum zero vanishes and a line stays."""
        cycle = (2.0, -1.0, 1.0, -2.0)
        line = [0.5 * t + 3.0 for t in range(14)]
        found = centered_moving_average(
            [v + cycle[t % 4] for t, v in enumerate(line)], 4
        )
        self.assertEqual(found[:2] + found[-2:], (None,) * 4)
        for value, exact in zip(found[2:-2], line[2:-2], strict=True):
            assert value is not None
            self.assertAlmostEqual(value, exact, places=13)
        self.assertEqual(centered_moving_average([3.0, 6.0, 0.0, 9.0], 3)[2], 5.0)
        with self.assertRaises(ValueError):
            centered_moving_average([1.0, 2.0], 2)


class UncertaintyTests(unittest.TestCase):
    """Samples, designs, scores and reports."""

    def test_independent_inputs(self) -> None:
        """Columns have their laws, do not correlate and can be repeated."""
        n = 20000
        rows = draw_independent([Normal(1.0, 2.0), Uniform(0.0, 1.0)], n, 9)
        means = [math.fsum(r[i] for r in rows) / n for i in range(2)]
        self.assertLess(abs(means[0] - 1.0), 4.5 * 2.0 / math.sqrt(n))
        self.assertLess(abs(means[1] - 0.5), 4.5 * math.sqrt(1.0 / 12.0 / n))
        product = math.fsum((r[0] - 1.0) * (r[1] - 0.5) for r in rows) / n
        self.assertLess(abs(product), 4.5 * math.sqrt(4.0 / 12.0 / n))
        self.assertEqual(
            rows[:5],
            draw_independent([Normal(1.0, 2.0), Uniform(0.0, 1.0)], n, RandomStream(9))[
                :5
            ],
        )
        with self.assertRaises(ValueError):
            draw_independent([], 3, 1)

    def test_summary_of_a_sample(self) -> None:
        """Mean, deviation and quantiles of five numbers by hand."""
        found = summarize([5.0, 1.0, 4.0, 2.0, 3.0])
        self.assertEqual(found["mean"], 3.0)
        self.assertAlmostEqual(found["std"], math.sqrt(2.5), places=15)
        # The place of a quantile is 1 + 4 p.
        self.assertAlmostEqual(found["q0.05"], 1.2, places=14)
        self.assertEqual(found["q0.5"], 3.0)
        self.assertAlmostEqual(found["q0.95"], 4.8, places=14)

    def test_function_of_ishigami(self) -> None:
        """Values by hand; mean and variance over the cube by a product rule."""
        half = 0.5 * math.pi
        self.assertAlmostEqual(ishigami(half, half, 0.0), 8.0, places=14)
        self.assertAlmostEqual(ishigami(half, 0.0, 2.0), 2.6, places=14)
        n, a, b = 24, 7.0, 0.1
        angles = [-math.pi + 2.0 * math.pi * (i + 0.5) / n for i in range(n)]

        def over_last(f: Callable[[float], float]) -> float:
            """Return the mean over the third input."""
            return simpson(f, -math.pi, math.pi, 200) / (2.0 * math.pi)

        mean = square = 0.0
        for x in angles:
            for y in angles:
                mean += over_last(lambda z, x=x, y=y: ishigami(x, y, z)) / n**2
                square += over_last(lambda z, x=x, y=y: ishigami(x, y, z) ** 2) / n**2
        self.assertAlmostEqual(mean, 0.5 * a, places=12)
        exact = a * a / 8 + b * math.pi**4 / 5 + b * b * math.pi**8 / 18 + 0.5
        self.assertAlmostEqual(square - mean * mean, exact, places=5)

    def test_mirrored_digits(self) -> None:
        """Digits behind the point in the reverse order."""
        self.assertEqual(radical_inverse(6, 2), 3.0 / 8.0)
        self.assertEqual(radical_inverse(0, 3), 0.0)
        # 5 = 12 in base 3, so the mirrored number is 2/3 + 1/9.
        self.assertAlmostEqual(radical_inverse(5, 3), 7.0 / 9.0, places=15)
        self.assertAlmostEqual(
            radical_inverse(5, 3, (0, 2, 1)), 1.0 / 3.0 + 2.0 / 9.0, places=15
        )
        with self.assertRaises(ValueError):
            radical_inverse(-1, 2)

    def test_score_of_a_logistic_forecast(self) -> None:
        """Quadrature of the squared difference of two distribution functions."""
        for y, centre, scale in ((1.5, 0.0, 1.0), (-2.0, 1.0, 0.5), (0.0, 0.0, 2.0)):

            def law(x: float, c: float = centre, s: float = scale) -> float:
                """Return the distribution function of the forecast."""
                return 1.0 / (1.0 + math.exp(-(x - c) / s))

            left = simpson(lambda x: law(x) ** 2, centre - 60.0 * scale, y, 6000)
            right = simpson(
                lambda x: (1.0 - law(x)) ** 2, y, centre + 60.0 * scale, 6000
            )
            self.assertAlmostEqual(
                crps_logistic(y, centre, scale), left + right, places=9
            )
        # Far away the score is the distance minus the scale.
        self.assertAlmostEqual(crps_logistic(800.0), 799.0, places=10)
        self.assertAlmostEqual(crps_logistic(-800.0), 799.0, places=10)

    def test_edges_of_classes(self) -> None:
        """Equal classes, given edges and wrong ones."""
        self.assertEqual(reliability_bin_edges(4), (0.0, 0.25, 0.5, 0.75, 1.0))
        self.assertEqual(reliability_bin_edges([0, 0.3, 1]), (0.0, 0.3, 1.0))
        for wrong in (0, [0.0, 0.5], [0.0, 0.5, 0.5, 1.0], [0.1, 1.0]):
            with self.assertRaises(ValueError):
                reliability_bin_edges(wrong)
        with self.assertRaises(TypeError):
            reliability_bin_edges(True)

    def test_median_of_distances(self) -> None:
        """Three numbers have three distances."""
        self.assertEqual(median_heuristic_bandwidth([0.0, 1.0], [3.0]), 2.0)
        self.assertEqual(
            median_heuristic_bandwidth([(0.0, 0.0)], [(3.0, 4.0), (0.0, 0.0)]), 5.0
        )
        with self.assertRaises(ValueError):
            median_heuristic_bandwidth([1.0], [1.0])

    def test_values_for_json(self) -> None:
        """Numbers that JSON does not know become text."""
        found = json_safe({1: (1.5, math.nan), "a": {3, 1}, "b": [-math.inf, None]})
        self.assertEqual(found, {"1": [1.5, "nan"], "a": [1, 3], "b": ["-inf", None]})
        self.assertIs(json_safe(True), True)
        self.assertEqual(json_safe(1 + 2j), "(1+2j)")

    def test_report_of_a_mission(self) -> None:
        """The report names the reliability that follows from the rates."""
        system = SystemModel(
            series(parallel("A", "B"), "C"),
            {name: ExponentialComponent(1e-3) for name in "ABC"},
        )
        result = MissionAssessment(system, 500.0, name="probe", seed=1).run()
        text = render_mission_report(result)
        one = math.exp(-0.5)
        exact = (1.0 - (1.0 - one) ** 2) * one
        self.assertIn("# Mission assessment: probe", text)
        self.assertIn(f"| Reliability R(T) | {exact:.10g} |", text)
        self.assertIn("| Single points of failure | C |", text)
        self.assertIn("- {A, B}", text)


if __name__ == "__main__":
    unittest.main()
