"""Pooled values, lines, copulas and surrogates against references written here.

Weighted means and lines use exact fractions or closed forms, tails use fifty
digits, posteriors use elimination with the covariance written out (ADR-0768).
"""

from __future__ import annotations

import decimal
import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from statistics import NormalDist

from uncertis.inverse.benchmarks.gravity_sphere import degree_signal_variance
from uncertis.inverse.ensemble.localization import adaptive_inflation
from uncertis.inverse.identification.inertia import inertia_from_theta
from uncertis.inverse.identification.profile import profile_interval, profile_likelihood
from uncertis.measurement.calibration.calibration import deming_line
from uncertis.measurement.calibration.calibration_bayes import structural_line_fit
from uncertis.measurement.calibration.dark_uncertainty_tests import (
    consensus_with_reference_uncertainty,
)
from uncertis.measurement.inference.missing_sensitivity import delta_adjusted_estimate
from uncertis.measurement.quality_control.unbalanced_studies import random_effects_meta
from uncertis.numerics.benchmark.reference import reference_erfc
from uncertis.numerics.differential_algebra.monomials import coefficient_count
from uncertis.numerics.linalg import DiagonalCovariance, LowRankPlusDiagonalCovariance
from uncertis.numerics.optimize.sparse_derivatives import sparse_least_squares
from uncertis.stats.distributions import Uniform
from uncertis.stats.inference.bayesian.elicitation import (
    pert_from_three_points,
    triangular_from_three_points,
)
from uncertis.stats.inference.bayesian.psis import fit_generalized_pareto
from uncertis.stats.inference.mcmc.core import random_walk_metropolis
from uncertis.stats.inference.mcmc.hierarchical import non_centered_log_density
from uncertis.stats.inference.testing.power import hedges_g
from uncertis.stats.inference.testing.sampling_distributions import standard_normal_sf
from uncertis.stats.processes.continuous import OrnsteinUhlenbeck
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.modeling.copulas import GaussianCopula
from uncertis.uq.sensitivity.tornado import tornado_analysis
from uncertis.uq.sparse_grid.copula import correlation_cholesky_factor
from uncertis.uq.surrogates.gp_anomaly import orbital_kernel
from uncertis.uq.surrogates.multifidelity import gaussian_process_from_hyperparameters

_NORMAL = NormalDist()


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


def solve(matrix: Sequence[Sequence[float]], right: Sequence[float]) -> list[float]:
    """Return the solution of a small system by elimination with pivots."""
    n = len(right)
    rows = [[*row, b] for row, b in zip(matrix, right, strict=True)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[pivot] = rows[pivot], rows[k]
        for i in range(n):
            if i != k:
                factor = rows[i][k] / rows[k][k]
                rows[i] = [
                    a - factor * b for a, b in zip(rows[i], rows[k], strict=True)
                ]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def erfc_by_its_series(x: str) -> decimal.Decimal:
    """Return ``erfc(x)`` from the series of ``erf`` with 120 digits."""
    with decimal.localcontext() as context:
        context.prec = 120
        value = decimal.Decimal(x)
        term, total, n = value, value, 0
        while abs(term) > decimal.Decimal(10) ** -118:
            n += 1
            term = -term * value * value / n
            total += term / (2 * n + 1)
        # pi by the formula of Machin.
        pi = decimal.Decimal(0)
        for weight, base in ((16, 5), (-4, 239)):
            power, k = decimal.Decimal(1) / base, 0
            while power > decimal.Decimal(10) ** -119:
                pi += weight * (-1) ** k * power / (2 * k + 1)
                power /= base * base
                k += 1
        return 1 - 2 * total / pi.sqrt()


class PoolingTests(unittest.TestCase):
    """Means of several studies, laboratories and imputations."""

    def test_random_effects_meta_of_three_studies(self) -> None:
        """The estimator of DerSimonian and Laird in exact fractions.

        With three studies the prediction interval uses one degree of freedom,
        whose quantile is ``tan(pi (p - 1/2))``, and the statistic ``Q`` two,
        whose tail is ``exp(-Q / 2)``.
        """
        effects = (Fraction(1), Fraction(5, 2), Fraction(4))
        errors = (Fraction(1, 2), Fraction(1, 4), Fraction(1))
        w = [1 / s**2 for s in errors]
        common = sum(
            (a * x for a, x in zip(w, effects, strict=True)), Fraction(0)
        ) / sum(w)
        q = sum(
            (a * (x - common) ** 2 for a, x in zip(w, effects, strict=True)),
            Fraction(0),
        )
        tau2 = (q - 2) / (sum(w) - sum(a * a for a in w) / sum(w))
        self.assertGreater(tau2, 0)
        v = [1 / (s**2 + tau2) for s in errors]
        mean = sum((a * x for a, x in zip(v, effects, strict=True)), Fraction(0)) / sum(
            v
        )
        error = math.sqrt(1 / sum(v))
        found = random_effects_meta(
            [float(x) for x in effects], [float(s) for s in errors]
        )
        self.assertAlmostEqual(found.tau2, float(tau2), places=13)
        self.assertAlmostEqual(found.effect, float(mean), places=13)
        self.assertAlmostEqual(found.standard_error, error, places=13)
        self.assertAlmostEqual(found.q, float(q), places=12)
        self.assertAlmostEqual(found.q_p_value, math.exp(-0.5 * q), places=13)
        self.assertAlmostEqual(found.i2, float((q - 2) / q), places=13)
        half = _NORMAL.inv_cdf(0.975) * error
        self.assertAlmostEqual(found.interval[1] - found.effect, half, places=10)
        wide = math.tan(math.pi * 0.475) * math.sqrt(float(tau2) + error**2)
        self.assertAlmostEqual(
            found.prediction_interval[1] - found.effect, wide, places=10
        )

    def test_consensus_with_uncertain_references(self) -> None:
        """Each variance grows by that of its reference before the same estimator."""
        x, u, r = (1.0, 2.5, 4.0), (0.5, 0.25, 1.0), (0.3, 0.1, 0.4)
        v = [a * a + b * b for a, b in zip(u, r, strict=True)]
        w = [1.0 / s for s in v]
        common = math.fsum(a * b for a, b in zip(w, x, strict=True)) / math.fsum(w)
        q = math.fsum(a * (b - common) ** 2 for a, b in zip(w, x, strict=True))
        tau2 = (q - 2.0) / (math.fsum(w) - math.fsum(a * a for a in w) / math.fsum(w))
        found = consensus_with_reference_uncertainty(x, u, r)
        self.assertAlmostEqual(found.tau2, tau2, places=13)
        full = [1.0 / (s + tau2) for s in v]
        mean = math.fsum(a * b for a, b in zip(full, x, strict=True)) / math.fsum(full)
        self.assertAlmostEqual(found.mu, mean, places=13)

    def test_delta_adjusted_estimate_with_fractions(self) -> None:
        """Rubin's rules for three imputations of two missing values."""
        observed = (1, 4, 2, 7)
        imputations = ((3, 5), (2, 7), (4, 3))
        delta, n, m = Fraction(3, 2), 6, 3
        means, within = [], []
        for values in imputations:
            full = [Fraction(v) for v in observed] + [v + delta for v in values]
            centre = sum(full, Fraction(0)) / n
            means.append(centre)
            within.append(
                sum(((v - centre) ** 2 for v in full), Fraction(0)) / (n - 1) / n
            )
        pooled = sum(means, Fraction(0)) / m
        inside = sum(within, Fraction(0)) / m
        between = sum(((v - pooled) ** 2 for v in means), Fraction(0)) / (m - 1)
        found = delta_adjusted_estimate(observed, imputations, float(delta))
        self.assertAlmostEqual(found.estimate, float(pooled), places=14)
        self.assertAlmostEqual(
            found.total, float(inside + (1 + Fraction(1, m)) * between), places=13
        )
        added = (1 + Fraction(1, m)) * between / inside
        self.assertAlmostEqual(
            found.df_rubin, float((m - 1) * (1 + 1 / added) ** 2), places=8
        )

    def test_hedges_g_with_an_even_number_of_degrees_of_freedom(self) -> None:
        """For six degrees of freedom the correction is ``8 / (3 sqrt(3 pi)) ...``.

        ``Gamma(3) / (sqrt(3) Gamma(5/2))`` with ``Gamma(5/2) = 3 sqrt(pi) / 4``.
        """
        first, second = (3.0, 5.0, 4.0, 8.0), (1.0, 2.0, 6.0, 3.0)
        pooled = (Fraction(14) + Fraction(14)) / 6
        gap = (5 - 3) / math.sqrt(pooled)
        correction = 2.0 / (math.sqrt(3.0) * 0.75 * math.sqrt(math.pi))
        self.assertAlmostEqual(hedges_g(first, second), correction * gap, places=14)


class LineTests(unittest.TestCase):
    """Lines with errors in both variables."""

    x = (1, 2, 4, 5, 8)
    z = (2, 3, 6, 8, 11)

    def moments(self) -> tuple[Fraction, ...]:
        """Return the means and the centred sums of the data in fractions."""
        n = len(self.x)
        mx, mz = Fraction(sum(self.x), n), Fraction(sum(self.z), n)
        pairs = list(zip(self.x, self.z, strict=True))
        return (
            mx,
            mz,
            sum(((a - mx) ** 2 for a, _ in pairs), Fraction(0)),
            sum(((b - mz) ** 2 for _, b in pairs), Fraction(0)),
            sum(((a - mx) * (b - mz) for a, b in pairs), Fraction(0)),
        )

    def test_deming_line_is_stationary(self) -> None:
        """The slope solves the quadratic ``Sxz a^2 - (Szz - r Sxx) a - r Sxz = 0``."""
        mx, mz, sxx, szz, sxz = self.moments()
        for ratio in (Fraction(1), Fraction(5, 2)):
            fit = deming_line(self.x, self.z, float(ratio))
            half = (szz - ratio * sxx) / (2 * sxz)
            slope = float(half) + math.sqrt(half**2 + ratio)
            self.assertAlmostEqual(fit.slope, slope, places=14)
            self.assertAlmostEqual(
                fit.intercept, float(mz) - slope * float(mx), places=13
            )

    def test_structural_line_rebuilds_the_moments(self) -> None:
        """Slope and variances return the covariance of the observed pairs."""
        mx, mz, sxx, szz, sxz = self.moments()
        n = len(self.x)
        fit = structural_line_fit(self.x, self.z, variance_ratio=2.5)
        self.assertAlmostEqual(
            fit.variance_true + fit.variance_x_error, float(sxx / n), places=13
        )
        self.assertAlmostEqual(fit.slope * fit.variance_true, float(sxz / n), places=13)
        self.assertAlmostEqual(
            fit.slope**2 * fit.variance_true + fit.variance_z_error,
            float(szz / n),
            places=13,
        )
        self.assertAlmostEqual(
            fit.variance_z_error / fit.variance_x_error, 2.5, places=13
        )
        self.assertAlmostEqual(
            fit.intercept + fit.slope * float(mx), float(mz), places=13
        )


class LawTests(unittest.TestCase):
    """Tails, three-point laws and posteriors."""

    def test_normal_tail_with_fifty_digits(self) -> None:
        """Four arguments up to eight, against the series summed with 120 digits."""
        for x in ("0.25", "1.5", "4", "8"):
            exact = erfc_by_its_series(x)
            found = reference_erfc(x, digits=40)
            self.assertLess(abs(found / exact - 1), decimal.Decimal("1e-39"))
            # erfc(x) / 2 is the tail beyond x sqrt(2).
            tail = standard_normal_sf(float(x) * math.sqrt(2.0))
            self.assertAlmostEqual(tail / float(exact / 2), 1.0, delta=3e-14)

    def test_three_point_laws_by_quadrature(self) -> None:
        """Mean and variance of both laws from densities written out here."""
        low, mode, high = 2.0, 3.0, 7.0
        rise, fall = (mode - low) / (high - low), (high - mode) / (high - low)

        def pert(x: float) -> float:
            b = (x - low) / (high - low)
            return b ** (4.0 * rise) * (1.0 - b) ** (4.0 * fall)

        def triangle(x: float) -> float:
            return (x - low) / (mode - low) if x < mode else (high - x) / (high - mode)

        for law, density in (
            (pert_from_three_points(low, mode, high), pert),
            (triangular_from_three_points(low, mode, high), triangle),
        ):

            def moment(power: int, f: Callable[[float], float] = density) -> float:
                left = simpson(lambda x: f(x) * x**power, low, mode, 4000)
                return left + simpson(lambda x: f(x) * x**power, mode, high, 4000)

            mass = moment(0)
            mean = moment(1) / mass
            self.assertAlmostEqual(law.mean, mean, places=7)
            self.assertAlmostEqual(law.variance, moment(2) / mass - mean**2, places=6)

    def test_generalized_pareto_estimator_coded_again(self) -> None:
        """The weighted mean over the grid of Zhang and Stephens, as a loop."""
        rng = random.Random(2)
        data = sorted(
            1.5 * ((1.0 - rng.random()) ** -0.3 - 1.0) / 0.3 for _ in range(60)
        )
        n = len(data)
        size = 30 + math.isqrt(n)
        star = data[math.floor(n / 4 + 0.5) - 1]

        def shape(theta: float) -> float:
            return math.fsum(math.log1p(-theta * x) for x in data) / n

        grid = [
            1.0 / data[-1] + (1.0 - math.sqrt(size / (j - 0.5))) / (3.0 * star)
            for j in range(1, size + 1)
        ]
        logs = [n * (math.log(-t / shape(t)) - shape(t) - 1.0) for t in grid]
        weights = [math.exp(v - max(logs)) for v in logs]
        theta = math.fsum(
            t * w for t, w in zip(grid, weights, strict=True)
        ) / math.fsum(weights)
        found = fit_generalized_pareto(data, regularize=False)
        self.assertAlmostEqual(found.shape, shape(theta), places=12)
        self.assertAlmostEqual(found.scale, -shape(theta) / theta, places=12)
        pulled = fit_generalized_pareto(data)
        self.assertAlmostEqual(
            pulled.shape, (n * shape(theta) + 5.0) / (n + 10.0), places=12
        )

    def test_non_centered_density_by_its_factors(self) -> None:
        """Differences between points against a product of normal densities."""
        y, s = (1.2, -0.4, 2.0), (0.5, 0.8, 0.3)

        def density(x: Sequence[float]) -> float:
            mu, tau = x[0], math.exp(x[1])
            total = math.log(tau) + math.log(NormalDist(0.5, 2.0).pdf(mu))
            for z, value, error in zip(x[2:], y, s, strict=True):
                total += math.log(_NORMAL.pdf(z))
                total += math.log(NormalDist(mu + tau * z, error).pdf(value))
            return total

        value, gradient = non_centered_log_density(y, s, mu_prior=(0.5, 2.0))
        points = ((0.3, -0.5, 0.2, -1.0, 0.7), (1.1, 0.4, -0.3, 0.5, 1.2))
        change = density(points[1]) - density(points[0])
        self.assertAlmostEqual(value(points[1]) - value(points[0]), change, places=12)
        h = 1e-5
        for i, slope in enumerate(gradient(points[1])):
            up, down = list(points[1]), list(points[1])
            up[i] += h
            down[i] -= h
            self.assertAlmostEqual(
                slope, (density(up) - density(down)) / (2.0 * h), places=7
            )

    def test_random_walk_samples_a_normal_law(self) -> None:
        """Mean and variance of 40,000 draws of a law known in closed form."""
        found = random_walk_metropolis(
            lambda x: -0.5 * ((x[0] - 1.0) / 2.0) ** 2,
            (0.0,),
            proposal_covariance=((16.0,),),
            draws=40_000,
            warmup=500,
            seed=3,
        )
        draws = [x[0] for x in found.chains[0].samples]
        mean = math.fsum(draws) / len(draws)
        variance = math.fsum((x - mean) ** 2 for x in draws) / len(draws)
        self.assertAlmostEqual(mean, 1.0, delta=0.12)
        self.assertAlmostEqual(variance / 4.0, 1.0, delta=0.08)

    def test_variance_of_the_ornstein_uhlenbeck_law(self) -> None:
        """The integral of ``sigma^2 exp(-2 theta s)`` over the time that has passed."""
        process = OrnsteinUhlenbeck(0.7, 1.0, 1.4)
        for time in (0.05, 1.3, 9.0):
            exact = simpson(lambda s: 1.4**2 * math.exp(-1.4 * s), 0.0, time, 400)
            self.assertAlmostEqual(process.variance(time) / exact, 1.0, places=9)


class DependenceTests(unittest.TestCase):
    """Correlated inputs and covariances."""

    def test_factor_of_three_correlations(self) -> None:
        """All entries of the factor of order three in closed form."""
        r, s, t = 0.6, -0.3, 0.4
        rest = math.sqrt(1.0 - r * r)
        cross = (t - r * s) / rest
        exact = (
            (1.0, 0.0, 0.0),
            (r, rest, 0.0),
            (s, cross, math.sqrt(1.0 - s * s - cross**2)),
        )
        found = correlation_cholesky_factor(((1.0, r, s), (r, 1.0, t), (s, t, 1.0)))
        for row, line in zip(found, exact, strict=True):
            for value, entry in zip(row, line, strict=True):
                self.assertAlmostEqual(value, entry, places=15)

    def test_rosenblatt_map_of_two_normals(self) -> None:
        """The second uniform is the conditional law of the second normal."""
        copula = GaussianCopula(((1.0, 0.6), (0.6, 1.0)))
        for u in ((0.2, 0.9), (0.7, 0.05)):
            a, b = (_NORMAL.inv_cdf(v) for v in u)
            found = copula.rosenblatt(u)
            self.assertAlmostEqual(found[0], u[0], places=14)
            self.assertAlmostEqual(found[1], NormalDist(0.6 * a, 0.8).cdf(b), places=14)

    def test_low_rank_covariance_by_its_full_matrix(self) -> None:
        """Solution and determinant for three variables and one factor."""
        diagonal, factor = (2.0, 0.5, 1.5), ((1.0,), (-2.0,), (0.5,))
        full = [
            [
                factor[i][0] * factor[j][0] + (diagonal[i] if i == j else 0.0)
                for j in range(3)
            ]
            for i in range(3)
        ]
        (a, b, c), (d, e, f), (g, h, k) = full
        det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
        law = LowRankPlusDiagonalCovariance(diagonal, factor)
        self.assertAlmostEqual(law.log_det(), math.log(det), places=14)
        for value, entry in zip(
            law.solve((1.0, 2.0, 3.0)), solve(full, (1.0, 2.0, 3.0)), strict=True
        ):
            self.assertAlmostEqual(value, entry, places=13)


class SurrogateTests(unittest.TestCase):
    """Gaussian processes and one-at-a-time changes."""

    def test_process_with_given_parameters(self) -> None:
        """Mean and variance at two points by elimination, for a squared exponential."""
        points, values = ((0.0,), (1.0,), (2.5,)), (1.0, 2.0, 0.5)
        variance, length, noise, centre = 1.7, 0.9, 0.04, 0.3

        def kernel(a: float, b: float) -> float:
            return variance * math.exp(-0.5 * ((a - b) / length) ** 2)

        matrix = [
            [
                kernel(a[0], b[0]) + (noise if i == j else 0.0)
                for j, b in enumerate(points)
            ]
            for i, a in enumerate(points)
        ]
        model = gaussian_process_from_hyperparameters(
            points,
            values,
            kernel="squared_exponential",
            signal_variance=variance,
            length_scales=(length,),
            noise_variance=noise,
            mean=centre,
        )
        weights = solve(matrix, [y - centre for y in values])
        for x in (0.4, 3.0):
            row = [kernel(x, p[0]) for p in points]
            mean = centre + math.fsum(k * w for k, w in zip(row, weights, strict=True))
            rest = variance - math.fsum(
                k * w for k, w in zip(row, solve(matrix, row), strict=True)
            )
            found = model.predict_with_variance((x,))
            self.assertAlmostEqual(found[0], mean, places=12)
            self.assertAlmostEqual(found[1], rest, places=12)

    def test_orbital_kernel_written_out(self) -> None:
        """A trend of Matern 3/2 plus a periodic part; the noise stands beside them."""
        kernel = orbital_kernel(
            5.0,
            trend_variance=0.8,
            trend_length_scale=20.0,
            periodic_variance=1.5,
            periodic_length_scale=0.7,
            noise_variance=0.02,
        )
        for a, b in ((0.0, 1.3), (2.0, 9.5), (4.0, 4.0)):
            r = math.sqrt(3.0) * abs(a - b) / 20.0
            exact = 0.8 * (1.0 + r) * math.exp(-r)
            exact += 1.5 * math.exp(
                -2.0 * math.sin(math.pi * abs(a - b) / 5.0) ** 2 / 0.49
            )
            self.assertAlmostEqual(kernel.evaluate((a,), (b,)), exact, places=14)
        self.assertEqual(kernel.diagonal_variance, 0.02)

    def test_tornado_of_a_product_and_a_square(self) -> None:
        """Swings and shares at quantiles worked out for uniform inputs.

        The inputs lie on ``[0, 10]``, ``[1, 2]`` and ``[-1, 1]``. Their 10 % and
        90 % quantiles are 1 and 9, 1.1 and 1.9, -0.8 and 0.8, and the response
        is ``x y + z^2``.
        """
        model = ProbabilisticModel(
            JointInput.independent(
                RandomInput("x", Uniform(0.0, 10.0)),
                RandomInput("y", Uniform(1.0, 2.0)),
                RandomInput("z", Uniform(-1.0, 1.0)),
            ),
            lambda v: {"out": v["x"] * v["y"] + v["z"] ** 2},
            (QuantityOfInterest("out", "response"),),
            name="product and square",
        )
        found = tornado_analysis(model, "out")
        swings = {bar.name: bar.swing for bar in found.bars}
        self.assertAlmostEqual(found.baseline_output, 7.5, places=13)
        self.assertAlmostEqual(swings["x"], 1.5 * 8.0, places=12)
        self.assertAlmostEqual(swings["y"], 5.0 * 0.8, places=12)
        self.assertAlmostEqual(swings["z"], 0.0, places=12)
        shares = {bar.name: bar.share for bar in found.bars}
        self.assertAlmostEqual(shares["x"], 0.9, places=12)
        # The square has its minimum at the baseline, which no end reaches.
        self.assertEqual([b.name for b in found.bars if b.nonmonotone], ["z"])


class NumericTests(unittest.TestCase):
    """Small numerical functions."""

    def test_coefficient_count_by_listing(self) -> None:
        """All exponents whose sum stays below the order."""
        for d, p in ((1, 0), (2, 3), (3, 4), (4, 2)):
            listed = [
                e for e in itertools.product(range(p + 1), repeat=d) if sum(e) <= p
            ]
            self.assertEqual(coefficient_count(d, p), len(listed))

    def test_inertia_from_its_factor(self) -> None:
        """The product of a factor with entries 2, 3, 1 and 4, 5, 6 by hand."""
        theta = (math.log(2.0), math.log(3.0), 0.0, 4.0, 5.0, 6.0)
        exact = ((4.0, 8.0, 10.0), (8.0, 25.0, 38.0), (10.0, 38.0, 62.0))
        for row, line in zip(inertia_from_theta(theta), exact, strict=True):
            for value, entry in zip(row, line, strict=True):
                self.assertAlmostEqual(value, entry, places=13)

    def test_degree_signal_variance_by_the_addition_theorem(self) -> None:
        """Squares of the fully normalized harmonics of degree two at one point.

        The five harmonics are written out in Cartesian coordinates, and the
        gravity of a coefficient is ``(l + 1) r^-(l + 2)`` times its harmonic.
        """
        radius, kappa = 1.25, 2e-5
        x, y, z = 2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0
        root = math.sqrt(15.0)
        harmonics = (
            math.sqrt(5.0) * 0.5 * (3.0 * z * z - 1.0),
            root * x * z,
            root * y * z,
            0.5 * root * (x * x - y * y),
            root * x * y,
        )
        deviation = kappa / 2**2
        exact = math.fsum((3.0 * radius**-4 * h * deviation) ** 2 for h in harmonics)
        found = degree_signal_variance(2, radius, kappa=kappa)
        self.assertAlmostEqual(found / exact, 1.0, places=13)

    def test_adaptive_inflation_of_one_reading(self) -> None:
        """Four members, one reading: the factor is ``(d^2 - r) / s^2``."""
        states = ((0.0,), (1.0,), (2.0,), (3.0,))
        predictions = ((1.0,), (3.0,), (5.0,), (7.0,))
        found = adaptive_inflation(
            states, predictions, (10.0,), DiagonalCovariance((4.0,))
        )
        factor = (6.0**2 - 4.0) / (20.0 / 3.0)
        self.assertAlmostEqual(found.report.factor, factor, places=13)
        for before, after in zip(states, found.ensemble, strict=True):
            self.assertAlmostEqual(
                after[0], 1.5 + math.sqrt(factor) * (before[0] - 1.5), places=13
            )

    def test_sparse_least_squares_of_a_linear_problem(self) -> None:
        """Five residuals and three unknowns against exact normal equations."""
        rows = ((2, 1, 0), (0, 3, 1), (1, 0, 4), (0, 1, -1), (5, 0, 0))
        right = (1, 2, 3, 4, 5)
        gram = [[sum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
        load = [
            sum(r[i] * b for r, b in zip(rows, right, strict=True)) for i in range(3)
        ]
        exact = solve(
            [[Fraction(v) for v in row] for row in gram], [Fraction(v) for v in load]
        )

        def residual(x: Sequence[float]) -> list[float]:
            return [
                sum((a * v for a, v in zip(r, x, strict=True) if a), 0.0) - b
                for r, b in zip(rows, right, strict=True)
            ]

        found = sparse_least_squares(residual, (0.0, 0.0, 0.0))
        for value, entry in zip(found.x, exact, strict=True):
            self.assertAlmostEqual(value, float(entry), places=8)

    def test_profile_interval_of_a_quadratic(self) -> None:
        """The ratio is ``(t - 1)^2 (a - b^2 / c)``, so the ends are known.

        The interval is read off a fine grid by chords, which lie above the
        parabola: each end is inside the exact one by less than one cell.
        """
        a, b, c = 3.0, 1.0, 2.0

        def loss(x: Sequence[float]) -> float:
            u, v = x[0] - 1.0, x[1] + 2.0
            return 0.5 * (a * u * u + 2.0 * b * u * v + c * v * v)

        half = _NORMAL.inv_cdf(0.975) / math.sqrt(a - b * b / c)
        grid = [1.0 + 0.02 * i for i in range(-90, 91)]
        found = profile_interval(profile_likelihood(loss, (1.0, -2.0), 0, grid))
        self.assertAlmostEqual(found.lower, 1.0 - half, delta=2e-3)
        self.assertAlmostEqual(found.upper, 1.0 + half, delta=2e-3)


if __name__ == "__main__":
    unittest.main()
