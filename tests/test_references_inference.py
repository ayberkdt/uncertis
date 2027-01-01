"""Tests, divergences and scores against references written out here.

Exact laws are listed outcome by outcome, divergences use fractions and closed
forms, regressions are checked by their normal equations, and scores by
quadrature (ADR-0768).
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from statistics import NormalDist

from uncertis.stats.descriptive.multivariate_density import (
    gaussian_kde_multivariate,
    multivariate_kde_loo_log_likelihood,
)
from uncertis.stats.descriptive.streaming import ExceedanceCounter
from uncertis.stats.inference.bayesian.elicitation import cooke_bin_probabilities
from uncertis.stats.inference.mcmc.hierarchical import half_cauchy_log_prior
from uncertis.stats.inference.mcmc.langevin import mala_log_acceptance_ratio
from uncertis.stats.inference.regression.linear_models import fit_linear_model
from uncertis.stats.inference.regression.model_comparison import nested_f_test
from uncertis.stats.inference.regression.regularization import (
    fit_elastic_net,
    fit_ridge,
)
from uncertis.stats.inference.survival.competing_risks import (
    cumulative_incidence_curves,
)
from uncertis.stats.inference.testing.edf import smirnov_one_sided_sf
from uncertis.stats.inference.testing.ksample import shapiro_wilk_coefficients
from uncertis.stats.inference.testing.parametric import (
    SmallExpectedCountWarning,
    tost_equivalence_test,
)
from uncertis.stats.inference.testing.rank_tests import signed_rank_distribution
from uncertis.stats.information.discrete import (
    conditional_entropy,
    cross_entropy,
    joint_entropy,
)
from uncertis.stats.information.divergences import (
    alpha_divergence,
    bhattacharyya_coefficient,
    bhattacharyya_distance,
    renyi_divergence_gaussian,
)
from uncertis.stats.information.geometry import (
    categorical_fisher_information,
    multivariate_normal_mean_fisher_information,
)
from uncertis.stats.information.wasserstein import gaussian_wasserstein
from uncertis.stats.multivariate import MultivariateNormal
from uncertis.stats.multivariate.batch_normal import batch_log_pdf
from uncertis.stats.probability.limit_theorems import delta_method_normal_exp
from uncertis.stats.processes.continuous import PoissonProcess
from uncertis.stats.timeseries.descriptive import pacf, undifference
from uncertis.stats.timeseries.polynomials import is_invertible, is_stationary
from uncertis.stats.timeseries.unit_root import kpss_critical_values
from uncertis.uq.monte_carlo.stein import kernel_stein_discrepancy
from uncertis.uq.propagation.tolerance import normal_tolerance_sample_size
from uncertis.uq.sampling.designs import latin_hypercube, maximin_criterion
from uncertis.uq.validation.calibration import (
    pit_coverage,
    pit_histogram,
    reliability_diagram,
)
from uncertis.uq.validation.metrics import silverman_bandwidth
from uncertis.uq.validation.scoring import crps_lognormal, energy_score, pinball_loss
from uncertis.uq.validation.shift import energy_distance, mmd_squared
from uncertis.uq.verification.solution import grid_convergence_index

_NORMAL = NormalDist()


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


def exact_fit(
    columns: Sequence[Sequence[Fraction]], y: Sequence[Fraction], penalty: Fraction
) -> list[Fraction]:
    """Return the coefficients of ridge regression by elimination in fractions."""
    n = len(columns)
    rows = [
        [sum((a * b for a, b in zip(c, d, strict=True)), Fraction(0)) for d in columns]
        + [sum((a * b for a, b in zip(c, y, strict=True)), Fraction(0))]
        for c in columns
    ]
    for i in range(n):
        rows[i][i] += penalty
    for k in range(n):
        for i in range(n):
            if i != k:
                factor = rows[i][k] / rows[k][k]
                rows[i] = [
                    a - factor * b for a, b in zip(rows[i], rows[k], strict=True)
                ]
    return [rows[i][n] / rows[i][i] for i in range(n)]


class ExactLawTests(unittest.TestCase):
    """Null laws listed outcome by outcome."""

    def test_signed_ranks_over_all_signs(self) -> None:
        """All 256 patterns of signs for eight differences."""
        counts = [0] * 37
        for signs in itertools.product((0, 1), repeat=8):
            counts[sum(k * s for k, s in enumerate(signs, start=1))] += 1
        self.assertEqual(signed_rank_distribution(8), tuple(counts))

    def test_one_sided_smirnov_for_two_values(self) -> None:
        """For two uniform values the tail is an area of the unit square.

        ``D+ >= d`` when the smaller value is at most ``1/2 - d`` or the larger
        at most ``1 - d``.
        """
        for d in (0.2, 0.45, 0.7):
            a, b = max(0.0, 0.5 - d), 1.0 - d
            exact = 1.0 - (1.0 - a) ** 2 + max(0.0, b - a) ** 2
            self.assertAlmostEqual(smirnov_one_sided_sf(2, d), exact, places=14)

    def test_shapiro_wilk_coefficients_of_three_values(self) -> None:
        """Of three values the largest weighs ``1 / sqrt(2)``; ten have a table."""
        self.assertEqual(len(shapiro_wilk_coefficients(3)), 1)
        self.assertAlmostEqual(
            shapiro_wilk_coefficients(3)[0], math.sqrt(0.5), places=15
        )
        # The table of Shapiro and Wilk (1965) gives 0.5739, 0.3291, 0.2141,
        # 0.1224 and 0.0399 for ten values.
        table = (0.5739, 0.3291, 0.2141, 0.1224, 0.0399)
        for value, exact in zip(shapiro_wilk_coefficients(10), table, strict=True):
            self.assertAlmostEqual(value, exact, delta=5e-4)

    def test_kpss_limits_of_the_published_table(self) -> None:
        """The values of Kwiatkowski et al. (1992), Table 1, to three decimals."""
        for kind, table in (
            ("c", {0.10: 0.347, 0.05: 0.463, 0.01: 0.739}),
            ("ct", {0.10: 0.119, 0.05: 0.146, 0.01: 0.216}),
        ):
            found = kpss_critical_values(kind)
            for level, value in table.items():
                self.assertAlmostEqual(found[level], value, delta=5e-3)

    def test_counts_of_a_poisson_process(self) -> None:
        """Mean and variance from sums over the counts."""
        process = PoissonProcess(1.5)
        mass = [math.exp(-3.0) * 3.0**k / math.factorial(k) for k in range(60)]
        mean = math.fsum(k * p for k, p in enumerate(mass))
        second = math.fsum(k * k * p for k, p in enumerate(mass))
        self.assertAlmostEqual(process.mean_count(2.0), mean, places=12)
        self.assertAlmostEqual(process.variance_count(2.0), second - mean**2, places=11)


class TestStatisticTests(unittest.TestCase):
    """Test statistics formed by hand."""

    def test_wilson_interval_is_the_root_of_its_quadratic(self) -> None:
        """Both ends solve ``n (p - q)^2 = z^2 q (1 - q)``."""
        counter = ExceedanceCounter(1.0)
        for value in (2.0, 0.5, 3.0, 0.1, 0.2, 1.5, 0.9, 0.4):
            counter.push(value)
        z = _NORMAL.inv_cdf(0.95)
        low, high = counter.wilson_interval(confidence=0.9)
        for end in (low, high):
            gap = 8.0 * (0.375 - end) ** 2 - z * z * end * (1.0 - end)
            self.assertAlmostEqual(gap, 0.0, places=9)
        self.assertLess(low, 0.375)
        self.assertLess(0.375, high)

    def test_equivalence_of_one_sample(self) -> None:
        """Three values, two degrees of freedom: both p-values in closed form."""
        data = (0.1, -0.2, 0.4)
        mean = math.fsum(data) / 3.0
        error = math.sqrt(math.fsum((x - mean) ** 2 for x in data) / 2.0 / 3.0)

        def tail(t: float) -> float:
            """Return ``P(T >= t)`` for two degrees of freedom."""
            return 0.5 - 0.5 * t / math.sqrt(2.0 + t * t)

        found = tost_equivalence_test(data, lower_bound=-0.5, upper_bound=0.8)
        lower, upper = (mean + 0.5) / error, (mean - 0.8) / error
        self.assertAlmostEqual(found.lower_p_value, tail(lower), places=13)
        self.assertAlmostEqual(found.upper_p_value, tail(-upper), places=13)
        self.assertAlmostEqual(found.p_value, max(tail(lower), tail(-upper)), places=13)

    def test_nested_f_test_in_fractions(self) -> None:
        """A line against a constant on five points."""
        x, y = (0, 1, 2, 3, 4), (1, 3, 2, 5, 4)
        mx, my = Fraction(sum(x), 5), Fraction(sum(y), 5)
        sxx = sum((a - mx) ** 2 for a in x)
        sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
        syy = sum((b - my) ** 2 for b in y)
        rest = syy - sxy**2 / sxx
        exact = (syy - rest) / (rest / 3)
        # A constant alone has one column; the line adds the values of x.
        one = fit_linear_model([[1.0] for _ in x], y)
        line = fit_linear_model([[1.0, float(a)] for a in x], y)
        found = nested_f_test(one, line)
        self.assertAlmostEqual(found.statistic, float(exact), places=11)
        self.assertEqual((found.numerator_df, found.denominator_df), (1, 3))
        # For one and three degrees the tail is that of |t| with three.
        t = math.sqrt(float(exact)) / math.sqrt(3.0)
        tail = 1.0 - 2.0 / math.pi * (math.atan(t) + t / (1.0 + t * t))
        self.assertAlmostEqual(found.p_value, tail, places=12)

    def test_incidence_of_two_causes_by_hand(self) -> None:
        """Six times, two causes and a censored value, in fractions."""
        times, causes = (1.0, 2.0, 2.0, 3.0, 4.0, 5.0), (1, 2, 1, 0, 2, 1)
        found = cumulative_incidence_curves(times, causes)
        # Survival before each time: 1, 5/6, 1/2 (after two of five), 1/4.
        first = Fraction(1, 6) + Fraction(5, 6) * Fraction(1, 5)
        last = first + Fraction(1, 2) * Fraction(1, 2)
        second = Fraction(5, 6) * Fraction(1, 5)
        final = second + Fraction(1, 2) * Fraction(1, 2)
        self.assertAlmostEqual(found[1].incidence[-1], float(last), places=14)
        self.assertAlmostEqual(found[2].incidence[-1], float(final), places=14)


class RegressionTests(unittest.TestCase):
    """Penalized regression against normal equations and slopes."""

    x = ((1, 2), (2, 1), (3, 5), (4, 3), (6, 4))
    y = (2, 1, 6, 4, 7)

    def test_ridge_in_fractions(self) -> None:
        """Centred columns without scaling, solved by exact elimination."""
        n, penalty = 5, Fraction(3, 2)
        centre = [Fraction(sum(c), n) for c in zip(*self.x, strict=True)]
        columns = [
            [v - m for v in c]
            for c, m in zip(zip(*self.x, strict=True), centre, strict=True)
        ]
        mean = Fraction(sum(self.y), n)
        exact = exact_fit(columns, [v - mean for v in self.y], penalty)
        found = fit_ridge(self.x, self.y, penalty=float(penalty), standardize=False)
        for value, entry in zip(found.coefficients, exact, strict=True):
            self.assertAlmostEqual(value, float(entry), places=12)
        shift = mean - sum(
            (a * b for a, b in zip(exact, centre, strict=True)), Fraction(0)
        )
        self.assertAlmostEqual(found.intercept, float(shift), places=12)

    def test_elastic_net_meets_its_conditions(self) -> None:
        """Slopes of the smooth part balance the penalty at the solution."""
        rng = random.Random(4)
        rows = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(30)]
        y = [2.0 * r[0] - 0.7 * r[1] + rng.gauss(0.0, 0.3) for r in rows]
        penalty, share = 0.3, 0.7
        fit = fit_elastic_net(rows, y, penalty=penalty, alpha=share, standardize=False)
        errors = [
            v
            - fit.intercept
            - math.fsum(a * b for a, b in zip(r, fit.coefficients, strict=True))
            for r, v in zip(rows, y, strict=True)
        ]
        self.assertAlmostEqual(math.fsum(errors), 0.0, places=8)
        seen = set()
        for j, b in enumerate(fit.coefficients):
            slope = (
                math.fsum(r[j] * e for r, e in zip(rows, errors, strict=True)) / 30.0
            )
            slope -= penalty * (1.0 - share) * b
            if b == 0.0:
                self.assertLessEqual(abs(slope), penalty * share + 1e-8)
            else:
                self.assertAlmostEqual(
                    slope, math.copysign(penalty * share, b), places=7
                )
            seen.add(b == 0.0)
        self.assertEqual(seen, {True, False})


class DivergenceTests(unittest.TestCase):
    """Divergences and entropies of small laws."""

    p = (0.5, 0.25, 0.25)
    q = (0.25, 0.25, 0.5)

    def test_discrete_divergences(self) -> None:
        """Sums over three outcomes with probabilities that are powers of two."""
        bc = 2.0 * math.sqrt(0.125) + 0.25
        self.assertAlmostEqual(bhattacharyya_coefficient(self.p, self.q), bc, places=15)
        self.assertAlmostEqual(
            bhattacharyya_distance(self.p, self.q), -math.log(bc), places=15
        )
        # Cross entropy in bits: 1/2 * 2 + 1/4 * 2 + 1/4 * 1.
        self.assertAlmostEqual(
            cross_entropy(self.p, self.q, unit="bits"), 1.75, places=15
        )
        # sum p^2 / q = 1 + 1/4 + 1/8, and 1 / (2 (2 - 1)) for order two.
        self.assertAlmostEqual(alpha_divergence(self.p, self.q, 2.0), 0.1875, places=14)
        self.assertAlmostEqual(
            alpha_divergence(self.p, self.q, 0.5), 4.0 * (1.0 - bc), places=14
        )

    def test_entropies_of_a_table(self) -> None:
        """A table of halves, quarters and eighths: entropies in bits by hand."""
        table = ((0.5, 0.0), (0.125, 0.125), (0.0, 0.25))
        self.assertAlmostEqual(
            joint_entropy(table, unit="bits"), 0.5 + 0.75 + 0.5, places=14
        )
        # Only the second row leaves the column open, with one bit.
        self.assertAlmostEqual(conditional_entropy(table, unit="bits"), 0.25, places=14)

    def test_gaussian_divergences(self) -> None:
        """Two normal laws with diagonal covariances split into two axes."""
        m0, m1 = (1.0, -1.0), (0.0, 0.5)
        v0, v1 = (1.5, 0.5), (1.0, 2.0)
        order = 0.6
        total = 0.0
        for a, b, s, t in zip(m0, m1, v0, v1, strict=True):
            first, second = NormalDist(a, math.sqrt(s)), NormalDist(b, math.sqrt(t))
            total += math.log(
                simpson(
                    lambda x, f=first, g=second: (
                        f.pdf(x) ** order * g.pdf(x) ** (1.0 - order)
                    ),
                    -14.0,
                    14.0,
                    2000,
                )
            )
        exact = total / (order - 1.0)
        shape = [[[v[0], 0.0], [0.0, v[1]]] for v in (v0, v1)]
        found = renyi_divergence_gaussian(m0, shape[0], m1, shape[1], order)
        self.assertAlmostEqual(found, exact, places=11)
        square = sum(
            (a - b) ** 2 + (math.sqrt(s) - math.sqrt(t)) ** 2
            for a, b, s, t in zip(m0, m1, v0, v1, strict=True)
        )
        found = gaussian_wasserstein(m0, shape[0], m1, shape[1])
        self.assertAlmostEqual(found, math.sqrt(square), places=13)

    def test_information_matrices(self) -> None:
        """Three classes by sums over the outcomes, and a normal mean by hand."""
        p = (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6))
        found = categorical_fisher_information([float(v) for v in p])
        self.assertEqual(len(found), 2)
        for i, j in itertools.product(range(2), repeat=2):
            # The score of class i is 1/p_i in class i and -1/p_3 in class 3.
            exact = Fraction(0)
            for k in range(3):
                a = (1 / p[i] if k == i else 0) - (1 / p[2] if k == 2 else 0)
                b = (1 / p[j] if k == j else 0) - (1 / p[2] if k == 2 else 0)
                exact += p[k] * a * b
            self.assertAlmostEqual(found[i][j], float(exact), places=13)
        found = multivariate_normal_mean_fisher_information(((2.0, 1.0), (1.0, 3.0)))
        for row, line in zip(found, ((0.6, -0.2), (-0.2, 0.4)), strict=True):
            for value, entry in zip(row, line, strict=True):
                self.assertAlmostEqual(value, entry, places=15)

    def test_stein_discrepancy_of_three_points(self) -> None:
        """A Gaussian kernel and a standard normal score, summed by hand."""
        points, length = ((0.0,), (1.0,), (-0.5,)), 1.3
        total = 0.0
        for (x,), (y,) in itertools.product(points, repeat=2):
            r = x - y
            k = math.exp(-0.5 * r * r / length**2)
            # u(x) = -x; the derivatives of the kernel written out.
            total += k * (1.0 / length**2 - r * r / length**4)
            total += -x * k * r / length**2 + y * k * r / length**2 + x * y * k
        found = kernel_stein_discrepancy(
            points, lambda x: (-x[0],), kernel="gaussian", length_scale=length
        )
        self.assertAlmostEqual(found.v_statistic, total / 9.0, places=14)


class DensityTests(unittest.TestCase):
    """Density estimates and chains."""

    points = ((0.0, 1.0), (1.0, 0.0), (2.0, 2.5), (-1.0, 0.5))

    def normal(self, d: Sequence[float], v: Sequence[Sequence[float]]) -> float:
        """Return the bivariate normal density at a displacement."""
        det = v[0][0] * v[1][1] - v[0][1] ** 2
        q = (
            v[1][1] * d[0] ** 2 - 2.0 * v[0][1] * d[0] * d[1] + v[0][0] * d[1] ** 2
        ) / det
        return math.exp(-0.5 * q) / (2.0 * math.pi * math.sqrt(det))

    def test_kernel_density_in_the_plane(self) -> None:
        """Four points: covariance, factor of Silverman, and both sums."""
        n = len(self.points)
        mean = [math.fsum(p[i] for p in self.points) / n for i in range(2)]
        shape = [
            [
                math.fsum((p[i] - mean[i]) * (p[j] - mean[j]) for p in self.points)
                / (n - 1)
                for j in range(2)
            ]
            for i in range(2)
        ]
        factor = (4.0 / (n * 4.0)) ** (1.0 / 6.0)

        def kernel(a: Sequence[float], b: Sequence[float], h: float) -> float:
            wide = [[v * h * h for v in row] for row in shape]
            return self.normal((a[0] - b[0], a[1] - b[1]), wide)

        found = gaussian_kde_multivariate(self.points)
        self.assertAlmostEqual(found.factor, factor, places=14)
        at = (0.3, 0.8)
        exact = math.fsum(kernel(at, p, factor) for p in self.points) / n
        self.assertAlmostEqual(found.pdf(at) / exact, 1.0, places=12)
        total = 0.0
        for i, p in enumerate(self.points):
            others = [q for j, q in enumerate(self.points) if j != i]
            total += math.log(math.fsum(kernel(p, q, 0.7) for q in others) / (n - 1))
        found = multivariate_kde_loo_log_likelihood(self.points, 0.7)
        self.assertAlmostEqual(found, total, places=12)

    def test_batch_of_normal_densities(self) -> None:
        """Four points at once against the density written out."""
        shape = ((2.0, 0.6), (0.6, 1.0))
        law = MultivariateNormal((0.5, -0.5), shape)
        found = batch_log_pdf(law, self.points)
        for value, p in zip(found.values, self.points, strict=True):
            exact = math.log(self.normal((p[0] - 0.5, p[1] + 0.5), shape))
            self.assertAlmostEqual(value, exact, places=13)

    def test_langevin_ratio_by_two_proposals(self) -> None:
        """Densities of both moves as products of normal densities."""
        x, y, step = (0.3, -1.0), (0.9, -0.2), 0.8
        slope_x, slope_y = (-0.3, 0.5), (-0.9, 0.1)

        def move(a: Sequence[float], b: Sequence[float], g: Sequence[float]) -> float:
            return math.fsum(
                math.log(NormalDist(p + 0.5 * step**2 * s, step).pdf(q))
                for p, q, s in zip(a, b, g, strict=True)
            )

        exact = (-1.7 + move(y, x, slope_y)) - (-1.2 + move(x, y, slope_x))
        found = mala_log_acceptance_ratio(-1.2, -1.7, x, y, slope_x, slope_y, step)
        self.assertAlmostEqual(found, exact, places=13)

    def test_half_cauchy_prior_by_its_differences(self) -> None:
        """``1 / (1 + (t / s)^2)`` up to a constant."""
        prior = half_cauchy_log_prior(2.5)
        found = prior(3.0) - prior(1.0)
        self.assertAlmostEqual(found, math.log((1.0 + 0.16) / (1.0 + 1.44)), places=14)


class SeriesTests(unittest.TestCase):
    """Time series by hand."""

    def test_partial_autocorrelations_of_a_short_record(self) -> None:
        """Two lags: the second is ``(r2 - r1^2) / (1 - r1^2)``."""
        x = (1, 3, 2, 5, 4, 6)
        mean = Fraction(sum(x), 6)
        d = [v - mean for v in x]
        c = [
            sum((d[i] * d[i + h] for i in range(6 - h)), Fraction(0)) for h in range(3)
        ]
        r1, r2 = c[1] / c[0], c[2] / c[0]
        found = pacf(x, 2)
        values = found[-2:]
        self.assertAlmostEqual(values[0], float(r1), places=14)
        self.assertAlmostEqual(values[1], float((r2 - r1**2) / (1 - r1**2)), places=14)

    def test_second_differences_undone(self) -> None:
        """Squares come back from their constant second differences."""
        found = undifference([2.0] * 5, (0.0, 1.0), order=2)
        self.assertEqual(tuple(found)[-5:], (4.0, 9.0, 16.0, 25.0, 36.0))

    def test_stationary_region_of_order_two(self) -> None:
        """The triangle ``a + b < 1``, ``b - a < 1`` and ``|b| < 1``."""
        for i, j in itertools.product(range(-21, 22, 3), range(-13, 14, 3)):
            a, b = i / 10.0, j / 10.0
            inside = a + b < 1.0 and b - a < 1.0 and abs(b) < 1.0
            self.assertEqual(is_stationary((a, b)), inside)
            self.assertEqual(is_invertible((-a, -b)), inside)

    def test_delta_method_for_an_exponential(self) -> None:
        """The exact variance from the log-normal law of ``exp(mean)``."""
        found = delta_method_normal_exp(0.3, 0.8, 16)
        law = NormalDist(0.3, 0.2)
        first = simpson(lambda x: law.pdf(x) * math.exp(x), -2.5, 3.1, 1000)
        second = simpson(lambda x: law.pdf(x) * math.exp(2.0 * x), -2.5, 3.1, 1000)
        self.assertAlmostEqual(found.exact_variance, second - first**2, places=11)
        self.assertAlmostEqual(found.delta_variance, math.exp(0.6) * 0.04, places=14)


class ScoreTests(unittest.TestCase):
    """Scores, distances and calibration counts."""

    def test_scores_by_hand(self) -> None:
        """Pinball loss on both sides, and the energy score of three members."""
        self.assertAlmostEqual(pinball_loss(3.0, 1.0, 0.9), 0.1 * 2.0, places=15)
        self.assertAlmostEqual(pinball_loss(3.0, 5.0, 0.9), 0.9 * 2.0, places=15)
        members = ((0.0, 0.0), (3.0, 4.0), (0.0, 1.0))
        # Distances to (0, 0) are 0, 5, 1; between members 5, 1 and sqrt(18).
        between = 2.0 * (5.0 + 1.0 + math.sqrt(18.0))
        exact = 2.0 - between / 18.0
        self.assertAlmostEqual(energy_score(members, (0.0, 0.0)), exact, places=14)
        fair = 2.0 - between / 12.0
        self.assertAlmostEqual(
            energy_score(members, (0.0, 0.0), fair=True), fair, places=14
        )

    def test_crps_of_a_lognormal_law(self) -> None:
        """The integral of the squared difference from a step."""

        def cdf(x: float) -> float:
            return _NORMAL.cdf((math.log(x) - 0.2) / 0.5) if x > 0.0 else 0.0

        for y in (0.6, 2.0):
            below = simpson(lambda x: cdf(x) ** 2, 0.0, y, 4000)
            above = simpson(lambda x: (1.0 - cdf(x)) ** 2, y, 60.0, 40_000)
            self.assertAlmostEqual(crps_lognormal(y, 0.2, 0.5), below + above, places=9)

    def test_distances_of_two_samples(self) -> None:
        """All pairs summed with exact fractions and with a given bandwidth."""
        a, b = (Fraction(1), Fraction(4), Fraction(2)), (Fraction(3), Fraction(7))
        cross = sum((abs(x - y) for x in a for y in b), Fraction(0))
        within = [sum((abs(x - y) for x in s for y in s), Fraction(0)) for s in (a, b)]
        exact = 2 * cross / 6 - within[0] / 9 - within[1] / 4
        found = energy_distance([float(x) for x in a], [float(x) for x in b])
        self.assertAlmostEqual(found, float(exact), places=14)

        def kernel(x: Fraction, y: Fraction) -> float:
            return math.exp(-0.5 * float(x - y) ** 2 / 2.25)

        inside = [
            math.fsum(kernel(x, y) for x, y in itertools.permutations(s, 2))
            / (len(s) * (len(s) - 1))
            for s in (a, b)
        ]
        mixed = math.fsum(kernel(x, y) for x in a for y in b) / 3.0
        found = mmd_squared([float(x) for x in a], [float(x) for x in b], bandwidth=1.5)
        self.assertAlmostEqual(found, sum(inside) - mixed, places=14)

    def test_bandwidth_of_silverman(self) -> None:
        """``0.9 min(s, IQR / 1.34) n^(-1/5)`` for the numbers 1 to 9."""
        data = [float(k) for k in range(1, 10)]
        # The standard deviation is sqrt(7.5), the quartiles are 3 and 7.
        exact = 0.9 * min(math.sqrt(7.5), 4.0 / 1.34) * 9.0**-0.2
        self.assertAlmostEqual(silverman_bandwidth(data), exact, places=13)

    def test_counts_of_calibration(self) -> None:
        """Histogram, coverage and bins counted by hand."""
        u = (0.05, 0.15, 0.17, 0.45, 0.95, 0.6, 0.62, 0.64)
        with self.assertWarns(SmallExpectedCountWarning):
            histogram = pit_histogram(u, bins=4)
        self.assertEqual(tuple(histogram.counts), (3, 1, 3, 1))
        # The expected count is 2, so the statistic is 4 * 1 / 2.
        self.assertAlmostEqual(histogram.chi_square.statistic, 2.0, places=14)
        covered = pit_coverage(u, (0.5,))[0]
        # Inside [0.25, 0.75]: 0.45, 0.6, 0.62 and 0.64.
        self.assertAlmostEqual(covered.rate, 0.5, places=15)
        bins = reliability_diagram((0.1, 0.2, 0.7, 0.9), (0, 1, 1, 1), bins=2).bins
        filled = [b for b in bins if b.count]
        self.assertEqual([b.count for b in filled], [2, 2])
        self.assertAlmostEqual(filled[0].observed_frequency, 0.5, places=15)
        self.assertAlmostEqual(filled[1].mean_forecast, 0.8, places=15)
        for value, exact in zip(
            cooke_bin_probabilities((0.1, 0.5, 0.9)), (0.1, 0.4, 0.4, 0.1), strict=True
        ):
            self.assertAlmostEqual(value, exact, places=15)

    def test_grid_convergence_of_a_power_law(self) -> None:
        """Values ``3 + 2 h^1.5`` on grids of ratio 2 give the order and the limit."""
        spacings = (0.1, 0.2, 0.4)
        values = [3.0 + 2.0 * h**1.5 for h in spacings]
        found = grid_convergence_index(spacings, values)
        self.assertAlmostEqual(found.order, 1.5, places=10)
        self.assertAlmostEqual(found.extrapolated, 3.0, places=10)
        self.assertAlmostEqual(found.gci_fine, 1.25 * 2.0 * 0.1**1.5, places=10)

    def test_distance_criterion_of_a_design(self) -> None:
        """The sum over all pairs of points written out."""
        design = latin_hypercube(6, 2, seed=3)
        pairs = itertools.combinations(design.points, 2)
        exact = math.fsum(math.dist(a, b) ** -5 for a, b in pairs) ** 0.2
        self.assertAlmostEqual(
            maximin_criterion(design, power=5) / exact, 1.0, places=13
        )

    def test_tolerance_sample_size_of_the_published_table(self) -> None:
        """One-sided factors for 95 % confidence and 95 % content.

        The tables give 2.911 for ten and 2.815 for eleven readings (NIST,
        Engineering Statistics Handbook, 7.2.6.3).
        """
        self.assertEqual(normal_tolerance_sample_size(0.95, 0.95, 2.90), 11)
        self.assertEqual(normal_tolerance_sample_size(0.95, 0.95, 2.92), 10)


if __name__ == "__main__":
    unittest.main()
