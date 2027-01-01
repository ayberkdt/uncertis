"""Uncertainty methods and displays against references written out here.

Posteriors and averages by quadrature, choices by listing every candidate, and
statistics by hand or in exact fractions (ADR-0768).
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable
from fractions import Fraction
from statistics import NormalDist

from uncertis.measurement.design.metrology.gain import (
    readings_for_information_fraction,
    shared_offset_covariance,
)
from uncertis.methodlab.combinators import (
    optimal_level_probabilities,
    truncation_design,
)
from uncertis.stats.causal.omitted_variable_bias import sensitivity_statistics
from uncertis.stats.conformal.pvalues import conformal_outlier_detection
from uncertis.stats.distributions import Uniform
from uncertis.stats.generative.diagnostics import (
    kl_divergence_estimate,
    mean_log_likelihood,
)
from uncertis.stats.inference.approximate.svgd import svgd_direction
from uncertis.stats.inference.bayesian.conjugate import gaussian_log_likelihood
from uncertis.stats.inference.estimation.continuous_mle import fit_weibull_mle
from uncertis.stats.inference.estimation.count_distributions import (
    fit_negative_binomial_counts,
)
from uncertis.stats.inference.mcmc.predictive_checks import pit_uniformity
from uncertis.stats.inference.smoothing.additive_models import partial_dependence
from uncertis.stats.inference.testing.anytime_valid import betting_mean_test
from uncertis.uq.bayesian.nonnormal import (
    ErrorLaw,
    flat_location_prior,
    location_posterior,
)
from uncertis.uq.gum.curve_functionals import functional_cross_covariance
from uncertis.uq.gum.monte_carlo import (
    batch_standard_deviations,
    moments_exist,
    scaled_student_t,
)
from uncertis.uq.modeling.benchmarks import ishigami_model
from uncertis.uq.monte_carlo.approximate_control_variates import acv_design
from uncertis.uq.monte_carlo.estimation import estimate_mean_streaming
from uncertis.uq.sampling.designs import latin_hypercube, star_discrepancy_bound
from uncertis.uq.sampling.lattice import korobov_generating_vector
from uncertis.uq.sensitivity.fast import rbd_fast_indices
from uncertis.uq.surrogates.bayesian_quadrature import (
    GaussianMeasure,
    UniformMeasure,
    kernel_double_integral,
)
from uncertis.uq.surrogates.latent_force import matern_state_space
from uncertis.visualization.causal_plots import explain_away_curve
from uncertis.visualization.extremes_plots import order_statistic_band
from uncertis.visualization.scoring_plots import ks_gap

_NORMAL = NormalDist()


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


def golden(f: Callable[[float], float], low: float, high: float) -> float:
    """Return the point of the largest value of ``f`` by a golden-section search."""
    share = 0.5 * (math.sqrt(5.0) - 1.0)
    while high - low > 1e-9:
        left, right = high - share * (high - low), low + share * (high - low)
        if f(left) < f(right):
            low = left
        else:
            high = right
    return 0.5 * (low + high)


class QuadratureTests(unittest.TestCase):
    """Averages of kernels and posteriors."""

    def test_kernel_averaged_over_two_laws(self) -> None:
        """Both double integrals by a rule in each variable."""
        ell = 0.8
        law = NormalDist(0.3, 0.6)

        def over(f: Callable[[float], float], low: float, high: float) -> float:
            def inner(x: float) -> float:
                return f(x) * simpson(
                    lambda y: f(y) * math.exp(-0.5 * ((x - y) / ell) ** 2),
                    low,
                    high,
                    60,
                )

            return simpson(inner, low, high, 60)

        found = kernel_double_integral(GaussianMeasure(0.3, 0.6), ell)
        self.assertAlmostEqual(found, over(law.pdf, -4.5, 5.1), places=9)
        found = kernel_double_integral(UniformMeasure(-1.0, 1.5), ell)
        self.assertAlmostEqual(found, over(lambda x: 0.4, -1.0, 1.5), places=8)

    def test_location_under_two_error_laws(self) -> None:
        """Four readings with a known scale: Student-t and Laplace errors."""
        readings, scale = (1.0, 1.4, 0.7, 3.0), 0.5

        def student(m: float) -> float:
            return math.prod(
                (1.0 + ((x - m) / scale) ** 2 / 4.0) ** -2.5 for x in readings
            )

        def laplace(m: float) -> float:
            return math.exp(-math.fsum(abs(x - m) for x in readings) / scale)

        for law, density in (
            (ErrorLaw("student-t", 4.0), student),
            (ErrorLaw("laplace"), laplace),
        ):
            # The corners of the Laplace density are ends of the pieces.
            ends = (-25.0, *sorted(readings), 29.0)
            moments = [
                math.fsum(
                    simpson(lambda m, k=k, f=density: f(m) * m**k, a, b, 1500)
                    for a, b in itertools.pairwise(ends)
                )
                for k in range(3)
            ]
            mean = moments[1] / moments[0]
            found = location_posterior(readings, law, scale, flat_location_prior())
            self.assertAlmostEqual(found.mean, mean, places=5)
            spread = math.sqrt(moments[2] / moments[0] - mean**2)
            self.assertAlmostEqual(found.standard_deviation, spread, places=5)

    def test_matern_process_in_state_space(self) -> None:
        """The covariance of the state after a time is ``exp(F t) P``."""
        for nu, shape in (
            (1.5, lambda r: (1.0 + math.sqrt(3.0) * r) * math.exp(-math.sqrt(3.0) * r)),
            (
                2.5,
                lambda r: (
                    (1.0 + math.sqrt(5.0) * r + 5.0 * r * r / 3.0)
                    * math.exp(-math.sqrt(5.0) * r)
                ),
            ),
        ):
            f, q, p = matern_state_space(nu, 0.7)
            n = len(f)
            for i, j in itertools.product(range(n), repeat=2):
                rest = math.fsum(
                    f[i][k] * p[k][j] + p[i][k] * f[j][k] for k in range(n)
                )
                rest += q * (i == j == n - 1)
                self.assertAlmostEqual(rest / q, 0.0, places=12)
            # The first column of P moved along the flow by its power series.
            state = [p[i][0] for i in range(n)]
            total, term = list(state), list(state)
            for k in range(1, 60):
                term = [
                    0.4 / k * math.fsum(a * b for a, b in zip(row, term, strict=True))
                    for row in f
                ]
                total = [a + b for a, b in zip(total, term, strict=True)]
            self.assertAlmostEqual(total[0], shape(0.4 / 0.7), places=12)


class SamplingTests(unittest.TestCase):
    """Lattices, control variates and streams."""

    def test_best_multiplier_of_a_lattice(self) -> None:
        """All twelve multipliers for 13 points in three dimensions."""
        weights = (1.0, 0.5, 0.25)

        def error(a: int) -> Fraction:
            total = Fraction(0)
            for k in range(13):
                part = Fraction(1)
                for j, w in enumerate(weights):
                    x = Fraction(k * a**j % 13, 13)
                    part *= 1 + Fraction(w) * (x * x - x + Fraction(1, 6))
                total += part
            return total / 13 - 1

        errors = {a: error(a) for a in range(1, 13)}
        best = min(errors.values())
        found = korobov_generating_vector(13, 3, weights=weights)
        self.assertAlmostEqual(found.squared_error, float(best), places=14)
        self.assertEqual(errors[found.multiplier], best)
        self.assertEqual(
            found.generating_vector, tuple(found.multiplier**j % 13 for j in range(3))
        )

    def test_discrepancy_on_a_grid(self) -> None:
        """The largest gap between share and volume over 64 boxes."""
        design = latin_hypercube(10, 2, seed=2)
        exact = 0.0
        for a, b in itertools.product(range(1, 9), repeat=2):
            inside = sum(p[0] < a / 8.0 and p[1] < b / 8.0 for p in design.points)
            exact = max(exact, abs(inside / 10.0 - a * b / 64.0))
        self.assertAlmostEqual(star_discrepancy_bound(design, grid=8), exact, places=14)

    def test_one_control_variate(self) -> None:
        """``Var = s^2 / N (1 - (1 - 1/r) rho^2)`` for one cheap model."""
        covariance = ((4.0, 2.4), (2.4, 2.25))
        found = acv_design(covariance, (1.0, 0.1), (20, 200))
        rho2 = 2.4**2 / (4.0 * 2.25)
        self.assertAlmostEqual(found.mc_variance, 0.2, places=14)
        self.assertAlmostEqual(found.variance, 0.2 * (1.0 - 0.9 * rho2), places=13)

    def test_mean_of_a_stream_in_fractions(self) -> None:
        """Mean, variance and error of 150 values."""
        rng = random.Random(3)
        data = [rng.randrange(1000) / 8.0 for _ in range(150)]
        exact = [Fraction(v) for v in data]
        mean = sum(exact, Fraction(0)) / 150
        variance = sum(((v - mean) ** 2 for v in exact), Fraction(0)) / 149
        found = estimate_mean_streaming(iter(data), max_samples=150)
        self.assertAlmostEqual(found.estimate, float(mean), places=12)
        self.assertAlmostEqual(found.sample_variance, float(variance), places=9)
        self.assertAlmostEqual(
            found.standard_error, math.sqrt(variance / 150), places=12
        )

    def test_shares_of_a_linear_function(self) -> None:
        """Weights 1, 2 and 3 on uniform inputs: shares 1/14, 4/14 and 9/14."""
        found = rbd_fast_indices(
            lambda x: x[0] + 2.0 * x[1] + 3.0 * x[2],
            [Uniform(0.0, 1.0)] * 3,
            2001,
            seed=1,
        )
        for value, exact in zip(found.first_order, (1.0, 4.0, 9.0), strict=True):
            self.assertAlmostEqual(value, exact / 14.0, delta=0.02)

    def test_readings_with_a_shared_offset(self) -> None:
        """Covariance entries, and the first number that reaches a share."""
        found = shared_offset_covariance(3, 0.5, 0.2)
        for i, j in itertools.product(range(3), repeat=2):
            self.assertAlmostEqual(found[i][j], 0.2 + 0.5 * (i == j), places=15)
        limit = math.log1p(2.0 / 0.3)
        count = next(
            n
            for n in itertools.count(1)
            if math.log1p(2.0 / (1.5 / n + 0.3)) >= 0.9 * limit
        )
        self.assertEqual(readings_for_information_fraction(2.0, 1.5, 0.3, 0.9), count)


class EstimationTests(unittest.TestCase):
    """Likelihoods, statistics and tests."""

    def test_weibull_fit_by_a_search(self) -> None:
        """The profile likelihood in the shape, searched over ``[0.2, 10]``."""
        rng = random.Random(6)
        data = [3.0 * (-math.log(1.0 - rng.random())) ** (1.0 / 1.8) for _ in range(40)]

        def profile(k: float) -> float:
            scale = (math.fsum(x**k for x in data) / 40.0) ** (1.0 / k)
            return math.fsum(
                math.log(k / scale) + (k - 1.0) * math.log(x / scale) - (x / scale) ** k
                for x in data
            )

        shape = golden(profile, 0.2, 10.0)
        found = fit_weibull_mle(data)
        self.assertAlmostEqual(found.shape, shape, places=6)
        scale = (math.fsum(x**found.shape for x in data) / 40.0) ** (1.0 / found.shape)
        self.assertAlmostEqual(found.scale, scale, places=11)

    def test_negative_binomial_fit_by_a_search(self) -> None:
        """The profile likelihood in the size at the sample mean."""
        counts = (0, 3, 1, 7, 2, 0, 5, 12, 1, 4, 0, 2)
        mean = sum(counts) / 12.0

        def profile(log_size: float) -> float:
            r = math.exp(log_size)
            return math.fsum(
                math.lgamma(k + r)
                - math.lgamma(r)
                - math.lgamma(k + 1.0)
                + r * math.log(r / (r + mean))
                + k * math.log(mean / (r + mean))
                for k in counts
            )

        best = golden(profile, -4.0, 6.0)
        found = fit_negative_binomial_counts(counts)
        values = dict(zip(found.parameter_names, found.estimates, strict=True))
        self.assertTrue(any(abs(v - mean) < 1e-9 for v in values.values()))
        self.assertTrue(
            any(abs(v / math.exp(best) - 1.0) < 1e-5 for v in values.values())
        )
        self.assertAlmostEqual(found.log_likelihood, profile(best), places=9)

    def test_likelihoods_of_normal_readings(self) -> None:
        """Logarithms of densities, and their mean and error."""
        data, centre = (0.3, 1.2, -0.7), (0.0, 1.0, 0.1)
        exact = math.fsum(
            math.log(NormalDist(m, 0.8).pdf(x))
            for x, m in zip(data, centre, strict=True)
        )
        found = gaussian_log_likelihood(data, centre, variance=0.64)
        self.assertAlmostEqual(found, exact, places=13)
        terms = [math.log(_NORMAL.pdf(x)) for x in data]
        mean = math.fsum(terms) / 3.0
        error = math.sqrt(math.fsum((t - mean) ** 2 for t in terms) / 6.0)
        found = mean_log_likelihood(
            lambda x: math.log(_NORMAL.pdf(x[0])), [(x,) for x in data]
        )
        self.assertAlmostEqual(found.estimate, mean, places=14)
        self.assertAlmostEqual(found.standard_error, error, places=14)
        found = kl_divergence_estimate(
            lambda x: -0.5 * x[0] ** 2,
            lambda x: -0.5 * (x[0] - 1.0) ** 2,
            [(x,) for x in data],
        )
        # The terms are 1/2 - x.
        self.assertAlmostEqual(found.estimate, 0.5 - 0.8 / 3.0, places=14)

    def test_capital_of_a_fixed_bet(self) -> None:
        """Products of ``1 + 0.5 (x - 0.4)`` after each reading."""
        data = (0.9, 0.2, 0.7, 0.8)
        found = betting_mean_test(
            data, 0.4, alternative="greater", bet="fixed", fixed_bet=0.5
        )
        capital = 1.0
        for value, x in zip(found.log_capital, data, strict=True):
            capital *= 1.0 + 0.5 * (x - 0.4)
            self.assertAlmostEqual(value, math.log(capital), places=14)
        self.assertAlmostEqual(found.e_value, capital, places=14)
        self.assertAlmostEqual(found.p_value, 1.0 / found.maximum_capital, places=14)

    def test_outliers_by_counting(self) -> None:
        """Four calibration scores: shares of the larger ones, then the ranks."""
        found = conformal_outlier_detection(
            (1.0, 2.0, 3.0, 4.0), (2.5, 5.0, 0.0), alpha=0.7
        )
        for value, exact in zip(found.p_values, (0.6, 0.2, 1.0), strict=True):
            self.assertAlmostEqual(value, exact, places=15)
        # Benjamini and Hochberg: 0.2 * 3, 0.6 * 3 / 2 and 1.
        for value, exact in zip(found.adjusted_p_values, (0.9, 0.6, 1.0), strict=True):
            self.assertAlmostEqual(value, exact, places=14)
        self.assertEqual(tuple(found.rejected), (False, True, False))

    def test_strength_of_a_hidden_cause(self) -> None:
        """The value ``r`` with ``r^2 / (1 - r) = (t^2 / df)``."""
        found = sensitivity_statistics(2.0, 0.5, 80)
        self.assertAlmostEqual(found.partial_r2, 16.0 / 96.0, places=14)
        r = found.robustness_value
        self.assertAlmostEqual(r * r / (1.0 - r), 16.0 / 80.0, places=13)
        # A curve of pairs that explain a ratio of 1.8.
        for strength, other in zip(
            (2.0, 4.0), explain_away_curve(1.8, (2.0, 4.0)), strict=True
        ):
            self.assertAlmostEqual(
                strength * other / (strength + other - 1.0), 1.8, places=13
            )

    def test_largest_gaps_of_samples(self) -> None:
        """A sample against the uniform law, and two samples, by hand."""
        found = pit_uniformity((0.1, 0.2, 0.25, 0.9))
        # After 0.25 three of four values lie below: 0.75 - 0.25.
        self.assertAlmostEqual(found.statistic, 0.5, places=15)
        place, gap, first, second = ks_gap((1.0, 2.0, 3.0, 4.0), (2.5, 3.5))
        self.assertEqual((place, gap, first, second), (2.0, 0.5, 0.5, 0.0))

    def test_steps_of_three_particles(self) -> None:
        """The direction of each particle summed by hand."""
        points, h = ((0.0,), (1.0,), (-0.5,)), 1.4
        scores = [(-p[0],) for p in points]
        found = svgd_direction(points, scores, bandwidth=h)
        for value, (x,) in zip(found, points, strict=True):
            total = 0.0
            for (y,), (s,) in zip(points, scores, strict=True):
                k = math.exp(-((x - y) ** 2) / h)
                total += k * s + 2.0 / h * (x - y) * k
            self.assertAlmostEqual(value[0], total / 3.0, places=14)


class DisplayTests(unittest.TestCase):
    """Small functions and displays."""

    def test_levels_and_their_cost(self) -> None:
        """Probabilities proportional to ``sqrt(m / c)``, and what they cost."""
        moments, costs = (4.0, 1.0, 0.25), (1.0, 4.0, 16.0)
        # The roots are 2, 1/2 and 1/8.
        found = optimal_level_probabilities(moments, costs)
        for value, exact in zip(
            found, (16.0 / 21.0, 4.0 / 21.0, 1.0 / 21.0), strict=True
        ):
            self.assertAlmostEqual(value, exact, places=14)
        design = truncation_design(moments, costs)
        self.assertAlmostEqual(
            design.second_moment * design.expected_cost, 36.0, places=12
        )
        self.assertAlmostEqual(design.lower_bound, 36.0, places=12)
        design = truncation_design(moments, costs, (0.5, 0.25, 0.25))
        self.assertAlmostEqual(design.second_moment, 8.0 + 4.0 + 1.0, places=14)
        self.assertAlmostEqual(design.expected_cost, 0.5 + 1.0 + 4.0, places=14)

    def test_bands_of_the_extremes(self) -> None:
        """Quantiles of the smallest and the largest of eight uniform values."""
        low, high = order_statistic_band(8, 0.9)
        self.assertAlmostEqual(low[0], 1.0 - 0.95 ** (1.0 / 8.0), places=12)
        self.assertAlmostEqual(high[0], 1.0 - 0.05 ** (1.0 / 8.0), places=12)
        self.assertAlmostEqual(low[-1], 0.05 ** (1.0 / 8.0), places=12)
        self.assertAlmostEqual(high[-1], 0.95 ** (1.0 / 8.0), places=12)

    def test_small_functions_by_hand(self) -> None:
        """Scaled laws, batches, products and the model of Ishigami."""
        law = scaled_student_t(5.0, 2.0, 0.3)
        # The variance of the standard law is 5/3.
        self.assertAlmostEqual(law.sigma**2 * 5.0 / 3.0, 0.09, places=15)
        self.assertEqual(
            [moments_exist(v) for v in (1.5, 2.0, 2.5)], [False, False, True]
        )
        found = batch_standard_deviations((1.0, 3.0, 2.0, 2.0, 0.0, 4.0), 3)
        for value, exact in zip(
            found, (math.sqrt(2.0), 0.0, math.sqrt(8.0)), strict=True
        ):
            self.assertAlmostEqual(value, exact, places=14)
        found = functional_cross_covariance(
            (1.0, 2.0), (3.0, -1.0), ((2.0, 0.5), (0.5, 1.0))
        )
        self.assertAlmostEqual(found, 6.0 - 0.5 + 3.0 - 2.0, places=14)
        found = partial_dependence(
            lambda d: [a * b + a for a, b in zip(d["a"], d["b"], strict=True)],
            {"a": (1.0, 2.0, 3.0), "b": (0.0, 1.0, 5.0)},
            "a",
            (1.0, 4.0),
        )
        for value, exact in zip(found.values, (3.0, 12.0), strict=True):
            self.assertAlmostEqual(value, exact, places=14)
        x = (0.4, -1.1, 2.0)
        exact = (
            math.sin(x[0])
            + 7.0 * math.sin(x[1]) ** 2
            + 0.1 * x[2] ** 4 * math.sin(x[0])
        )
        model = ishigami_model()
        value = model.scalar_function(model.quantity_names[0])(x)
        self.assertAlmostEqual(value, exact, places=13)


if __name__ == "__main__":
    unittest.main()
