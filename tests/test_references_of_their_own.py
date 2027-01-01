"""References that share no function of the library with the method.

The claims of these methods compared two results that both used the same function of
the module, such as the period of an orbit or the covariance of a cluster. An error in
it would have been on both sides. Each test below writes the whole value out: with
fractions, a closed form, or quadrature with its own rule and its own normal law.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import decimal
import itertools
import math
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction

from uncertis.engineering.aerospace.health_monitoring import (
    wiener_first_passage_quantile,
)
from uncertis.engineering.aerospace.nozzle_cooling import (
    GasProperties,
    bartz_base_coefficient,
)
from uncertis.engineering.aerospace.orbital_decay import (
    SyntheticThermosphere,
    orbital_decay,
    static_lifetime,
)
from uncertis.engineering.aerospace.power_budget import (
    PowerDesign,
    battery_capacity,
    power_budget,
)
from uncertis.engineering.aerospace.shell_buckling import shell_buckling_model
from uncertis.engineering.cost.discounting import continuous_rate
from uncertis.engineering.reliability.model_based import second_order_probabilities
from uncertis.engineering.risk.conformity.scalar import normal_value_of_information
from uncertis.engineering.risk.hazard.extremes import mean_residual_life
from uncertis.inverse.forward.elliptic import (
    solve_tridiagonal,
    solve_tridiagonal_transpose,
)
from uncertis.inverse.identification.heat_flux import (
    SlabProperties,
    sensitivity_summary,
)
from uncertis.measurement.calibration.dark_uncertainty_tests import boundary_lr_p_value
from uncertis.measurement.data.interpretation import equivalence_from_summary
from uncertis.measurement.design.blocking.partially_balanced_blocks import (
    ibd_reml_objective,
)
from uncertis.measurement.design.information.ar1 import ar1_precision
from uncertis.measurement.design.information.frequency import arma_input
from uncertis.measurement.design.metrology.joint_calibration import (
    SharedNuisanceModel,
    repeats_for_information_fraction,
)
from uncertis.measurement.design.power.assurance import (
    NormalMeanPriors,
    posterior_probability_assurance,
    width_sample_size,
)
from uncertis.measurement.design.power.mixed_cluster_response import (
    cluster_summary_power,
)
from uncertis.measurement.design.power.mixed_random_slope import (
    ArmVariance,
    random_slope_contrast_variance,
    random_slope_information,
    random_slope_known_variance_power,
)
from uncertis.measurement.design.power.mixed_unbalanced import (
    unbalanced_known_variance_power,
)
from uncertis.measurement.design.power.sample_size import (
    normal_assurance,
    shift_sample_size,
    tost_power,
)
from uncertis.measurement.design.power.spending_cost import (
    cluster_treatment_power,
    variance_component_power,
)
from uncertis.measurement.design.sequential.confidence_sequences import (
    MixtureDesignPrior,
    mixture_assurance,
)
from uncertis.measurement.design.split_plot.d_optimal import split_plot_information
from uncertis.measurement.dynamics.state_space_id import (
    state_space_prediction_errors,
    state_space_to_armax,
)
from uncertis.measurement.estimation.bias_reversion_estimate import (
    reversion_log_likelihood,
)
from uncertis.measurement.quality_control.monitor_baseline_ar1 import (
    ar1_observed_information,
)
from uncertis.measurement.signal.instrument_chain_influence import (
    NoiseComponent,
    quantized_code_law,
)
from uncertis.measurement.signal.instruments import Quantizer
from uncertis.measurement.traceability.drift_models import fitted_drift_risks
from uncertis.measurement.traceability.multi_parent_chains import LinearDriftFit
from uncertis.measurement.traceability.oot_age_detection_piecewise import (
    AgeDetection,
    aged_checked_cost_rate,
)
from uncertis.measurement.traceability.oot_frailty_imperfect import (
    ImperfectCheckCosts,
)
from uncertis.measurement.traceability.oot_interval_brownian import (
    DriftHistory,
    brownian_loglikelihood,
)
from uncertis.measurement.traceability.oot_survival import (
    WeibullOotFit,
    weibull_interval,
)
from uncertis.numerics.benchmark.reference import exact_regularized_beta
from uncertis.numerics.linalg.sparse import sparse_poisson_2d
from uncertis.numerics.pde.mesh import interval_mesh, rectangle_mesh
from uncertis.stats.distributions import Normal
from uncertis.stats.inference.bayesian.elicitation import cooke_decision_maker_law
from uncertis.stats.inference.testing.power import z_test_power
from uncertis.stats.information.differential import gamma_entropy
from uncertis.stats.multivariate.lkj import LKJCholesky
from uncertis.stats.timeseries.online_changepoint import (
    GammaPoissonPrior,
    NormalInverseGammaPrior,
)
from uncertis.uq.bayesian.output import linear_output_independent
from uncertis.uq.bayesian.type_a import MeanPosterior
from uncertis.uq.gum.curve_functionals import (
    functional_sample_covariance,
    peak_functional_covariance,
    peak_of_curve,
)
from uncertis.uq.sensitivity.fast import fast_frequencies

EULER_GAMMA = 0.57721566490153286061


def normal_cdf(x: float) -> float:
    """Return the normal law's distribution function from its series."""
    if x < 0.0:
        return 1.0 - normal_cdf(-x)
    term = total = x
    n = 1
    while term > 1e-18 * total and n < 2000:
        n += 2
        term *= x * x / n
        total += term
    return 0.5 + math.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi) * total


def normal_quantile(p: float) -> float:
    """Invert :func:`normal_cdf` by bisection."""
    low, high = -9.0, 9.0
    for _ in range(70):
        mid = (low + high) / 2.0
        low, high = (mid, high) if normal_cdf(mid) < p else (low, mid)
    return (low + high) / 2.0


def normal_density(x: float, mean: float = 0.0, sd: float = 1.0) -> float:
    """Return the density of a normal law."""
    z = (x - mean) / sd
    return math.exp(-z * z / 2.0) / (sd * math.sqrt(2.0 * math.pi))


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Integrate with Simpson's rule on ``count`` pairs of intervals."""
    h = (high - low) / (2 * count)
    inner = math.fsum(
        (4.0 if i % 2 else 2.0) * f(low + i * h) for i in range(1, 2 * count)
    )
    return h / 3.0 * (f(low) + inner + f(high))


def inverse(
    matrix: Sequence[Sequence[Fraction]],
) -> tuple[list[list[Fraction]], Fraction]:
    """Return the inverse and the determinant in fractions."""
    n = len(matrix)
    rows = [
        [*row, *(Fraction(i == j) for j in range(n))] for i, row in enumerate(matrix)
    ]
    determinant = Fraction(1)
    for k in range(n):
        pivot = next(i for i in range(k, n) if rows[i][k] != 0)
        if pivot != k:
            rows[k], rows[pivot] = rows[pivot], rows[k]
            determinant = -determinant
        determinant *= rows[k][k]
        rows[k] = [x / rows[k][k] for x in rows[k]]
        for i in range(n):
            if i != k and rows[i][k] != 0:
                f = rows[i][k]
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[k], strict=True)]
    return [row[n:] for row in rows], determinant


def sandwich(
    design: Sequence[Sequence[Fraction]], middle: Sequence[Sequence[Fraction]]
) -> list[list[Fraction]]:
    """Return ``X' M X``."""
    n, p = len(design), len(design[0])
    return [
        [
            sum(
                (
                    design[i][a] * middle[i][j] * design[j][b]
                    for i in range(n)
                    for j in range(n)
                ),
                Fraction(0),
            )
            for b in range(p)
        ]
        for a in range(p)
    ]


class PlanningTests(unittest.TestCase):
    """Powers and sizes with a normal law of their own."""

    def test_power_of_the_z_test_as_an_area(self) -> None:
        """Integrate the law of the statistic outside of the limits."""
        for design, scale in (("one-sample", 1.0), ("two-sample", math.sqrt(0.5))):
            shift = 0.4 * math.sqrt(25) * scale
            limit = normal_quantile(0.975)
            inside = simpson(
                lambda t, m=shift: normal_density(t, m), -limit, limit, 1500
            )
            found = z_test_power(0.4, 25, alpha=0.05, design=design)  # type: ignore[arg-type]
            self.assertAlmostEqual(found, 1.0 - inside, delta=1e-12)

    def test_power_of_an_equivalence_test(self) -> None:
        """The estimate must fall between two shrunken margins."""
        edge = 1.0 - normal_quantile(0.95) * 0.3
        area = simpson(lambda d: normal_density(d, 0.2, 0.3), -edge, edge, 400)
        self.assertAlmostEqual(tost_power(1.0, 0.3, 0.2), area, delta=1e-12)

    def test_assurance_is_the_mean_power(self) -> None:
        """Average the power of the one-sided test over the prior."""
        cut = normal_quantile(0.95) * 2.0 / 4.0

        def power(theta: float) -> float:
            return 1.0 - normal_cdf((cut - theta) / 0.5)

        mean = simpson(
            lambda t: power(t) * normal_density(t, 0.7, 0.4), 0.7 - 3.6, 0.7 + 3.6, 600
        )
        self.assertAlmostEqual(normal_assurance(0.7, 0.4, 2.0, 16), mean, delta=1e-10)
        other = simpson(
            lambda t: power(t) * normal_density(t, 0.1, 0.2), 0.1 - 1.8, 0.1 + 1.8, 600
        )
        prior = MixtureDesignPrior((0.3, 0.7), (0.7, 0.1), (0.4, 0.2))
        self.assertAlmostEqual(
            mixture_assurance(prior, 2.0, 16), 0.3 * mean + 0.7 * other, delta=1e-10
        )

    def test_assurance_of_a_posterior_probability(self) -> None:
        """Integrate over the sample mean where the posterior passes the level."""
        m, s, sigma, n = 0.5, 0.3, 1.2, 9
        a_mean, a_sd = 0.2, 0.8
        weight = n / sigma**2
        tau = 1.0 / math.sqrt(1.0 / a_sd**2 + weight)
        # the posterior mean passes where the sample mean is above this cut
        cut = (normal_quantile(0.975) * tau / tau**2 - a_mean / a_sd**2) / weight
        sd = math.sqrt(s * s + sigma * sigma / n)
        tail = simpson(lambda y: normal_density(y, m, sd), cut, m + 9.0 * sd, 800)
        priors = NormalMeanPriors(m, s, sigma, a_mean, a_sd)
        found = posterior_probability_assurance(priors, n)
        self.assertAlmostEqual(found, tail, delta=1e-10)

    def test_first_size_with_a_narrow_interval(self) -> None:
        """Count up until twice the quantile times the posterior spread is small."""
        z = normal_quantile(0.975)
        size = next(
            n
            for n in range(1, 500)
            if 2.0 * z / math.sqrt(1.0 / 0.8**2 + n / 1.2**2) < 0.5
        )
        found = width_sample_size(NormalMeanPriors(0.0, 1.0, 1.2, 0.0, 0.8), 0.5)
        self.assertEqual(found.n, size)

    def test_size_for_a_shift(self) -> None:
        """Count up until the sum of two Student quantiles is small enough."""

        def quantile(p: float, dof: int) -> float:
            """Invert the law of ``tan(u)``, whose density is a power of a cosine."""
            half = simpson(lambda u: math.cos(u) ** (dof - 1), 0.0, math.pi / 2, 300)
            low, high = 0.0, math.pi / 2
            for _ in range(50):
                u = (low + high) / 2.0
                area = simpson(lambda w: math.cos(w) ** (dof - 1), 0.0, u, 60)
                low, high = (u, high) if area < (2.0 * p - 1.0) * half else (low, u)
            return math.sqrt(dof) * math.tan(low)

        # the iteration alternates between two sizes in all cases but the first
        for shift, sided, beta in (
            (1.0, "one", 0.1),
            (0.8, "one", 0.1),
            (0.9, "two", 0.1),
            (1.5, "two", 0.2),
            (2.0, "one", 0.2),
        ):
            tail = 0.95 if sided == "one" else 0.975
            size = next(
                n
                for n in range(2, 100)
                if ((quantile(tail, n - 1) + quantile(1.0 - beta, n - 1)) / shift) ** 2
                <= n
            )
            found = shift_sample_size(shift, beta=beta, sided=sided)
            self.assertEqual(found.n, size)
            exact = ((normal_quantile(tail) + normal_quantile(1.0 - beta)) / shift) ** 2
            self.assertAlmostEqual(found.n_normal, exact, delta=1e-9 * exact)

    def test_f_test_with_two_degrees_of_freedom(self) -> None:
        """For three clusters the F tail is a power."""
        m, errors = 4, 9
        critical = errors / 2.0 * (0.05 ** (-2.0 / errors) - 1.0)
        ratio = 1.0 + m * 0.8**2 / 1.1**2
        exact = (1.0 + 2.0 * (critical / ratio) / errors) ** (-errors / 2.0)
        self.assertAlmostEqual(
            variance_component_power(3, m, 0.8, 1.1), exact, delta=1e-12
        )

    def test_t_test_on_the_means_of_clusters(self) -> None:
        """Two degrees of freedom: integrate over the law of the variance."""
        spread = math.sqrt(0.5**2 + 1.5**2 / 3.0)
        shift = 2.5 / spread  # two clusters per arm, so the factor sqrt(a / 2) is one
        critical = math.sqrt(2.0) * 0.95 / math.sqrt(1.0 - 0.95**2)

        def rejected(v: float) -> float:
            """Chi-square with two degrees of freedom is exponential."""
            edge = critical * math.sqrt(v / 2.0)
            inside = normal_cdf(edge - shift) - normal_cdf(-edge - shift)
            return (1.0 - inside) * 0.5 * math.exp(-v / 2.0)

        # the substitution v = w^2 takes the root at zero away
        power = simpson(lambda w: 2.0 * w * rejected(w * w), 0.0, 9.0, 2000)
        found = cluster_treatment_power(2, 3, 0.5, 1.5, 2.5)
        self.assertAlmostEqual(found, power, delta=1e-9)

    def dense_contrast(
        self, sizes: Sequence[Sequence[int]], slope: Fraction, rho: Fraction
    ) -> tuple[list[tuple[int, list[int]]], list[list[Fraction]], float]:
        """Invert the covariance of every cluster and then the sum."""
        between, within = Fraction(1, 2), Fraction(3, 2)
        total = [[Fraction(0)] * 3 for _ in range(3)]
        clusters = []
        for arm, counts in enumerate(sizes):
            for count in counts:
                clusters.append((arm, list(range(count))))
                cov = [
                    [
                        between**2
                        + rho * between * slope * (i + j)
                        + slope**2 * i * j
                        + (within**2 if i == j else 0)
                        for j in range(count)
                    ]
                    for i in range(count)
                ]
                design = [
                    [Fraction(1), Fraction(arm), Fraction(i)] for i in range(count)
                ]
                part = sandwich(design, inverse(cov)[0])
                total = [
                    [x + y for x, y in zip(one, two, strict=True)]
                    for one, two in zip(total, part, strict=True)
                ]
        return clusters, total, float(inverse(total)[0][1][1])

    def test_clusters_with_their_own_slopes(self) -> None:
        """The dense covariance of every cluster, inverted in fractions."""
        sizes = ((3, 2, 4), (3, 4))
        clusters, total, contrast = self.dense_contrast(
            sizes, Fraction(1, 4), Fraction(1, 5)
        )
        variance = ArmVariance(0.5, 1.5, 0.25, 0.2)
        found = random_slope_information(clusters, variance)
        for row, exact in zip(found, total, strict=True):
            for x, y in zip(row, exact, strict=True):
                self.assertAlmostEqual(x, float(y), delta=1e-12 * abs(float(y)) + 1e-14)
        self.assertAlmostEqual(
            random_slope_contrast_variance(*sizes, variance), contrast, delta=1e-12
        )
        s, z = math.sqrt(contrast), normal_quantile(0.975)
        power = normal_cdf(2.0 / s - z) + normal_cdf(-2.0 / s - z)
        self.assertAlmostEqual(
            random_slope_known_variance_power(*sizes, variance, None, 2.0),
            power,
            delta=1e-12,
        )

    def test_known_variances_of_unequal_clusters(self) -> None:
        """Without slopes of their own the covariance of a cluster is constant."""
        sizes = ((3, 5, 2), (4, 4))
        contrast = self.dense_contrast(sizes, Fraction(0), Fraction(0))[2]
        s, z = math.sqrt(contrast), normal_quantile(0.975)
        exact = normal_cdf(1.1 / s - z) + normal_cdf(-1.1 / s - z)
        found = unbalanced_known_variance_power(*sizes, 0.5, 1.5, 1.1)
        self.assertAlmostEqual(found, exact, delta=1e-12)

    def test_wald_test_on_counts(self) -> None:
        """Moments of a mean of Poisson counts with a lognormal rate."""
        size, clusters, tau = 6, 10, 0.3
        moments = []
        for log_mean in (1.0, 1.4):
            mean = math.exp(log_mean + tau * tau / 2.0)
            moments.append((mean, mean / size + mean**2 * (math.exp(tau * tau) - 1.0)))
        delta = moments[1][0] - moments[0][0]
        s = math.sqrt((moments[0][1] + moments[1][1]) / clusters)
        z = normal_quantile(0.975)
        exact = normal_cdf(delta / s - z) + normal_cdf(-delta / s - z)
        found = cluster_summary_power(
            "count", 1.0, 0.4, tau, size, clusters, test="wald"
        )
        self.assertAlmostEqual(found, exact, delta=1e-9)


class DecisionTests(unittest.TestCase):
    """Values, risks and rates."""

    def test_rate_from_its_series(self) -> None:
        """``log(1 + r)`` as the series of the inverse hyperbolic tangent."""
        for rate in (Fraction(1, 10), Fraction(-1, 5), Fraction(3, 2)):
            z = rate / (2 + rate)
            exact = 2 * sum(z ** (2 * k + 1) / (2 * k + 1) for k in range(60))
            found = continuous_rate(float(rate))
            self.assertAlmostEqual(found, float(exact), delta=1e-15)

    def test_value_of_an_observation_as_an_integral(self) -> None:
        """Average the gain of the better action over the posterior mean."""
        m0, v0, r, c = 0.3, 1.5, 0.7, 0.5
        for spread, name in ((v0 / math.sqrt(v0 + r), "evsi"), (math.sqrt(v0), "evpi")):
            gain = simpson(
                lambda m, s=spread: (m - c) * normal_density(m, m0, s),
                c,
                m0 + 10.0 * spread,
                2000,
            )
            found = normal_value_of_information(m0, v0, r, break_even=c, cost=0.1)
            self.assertAlmostEqual(getattr(found, name), gain, delta=1e-10)

    def test_half_of_a_squared_normal_value(self) -> None:
        """The tail at ``t`` is that of a normal value at its root."""
        for t in (0.5, 2.7055, 9.0):
            exact = 1.0 - normal_cdf(math.sqrt(t))
            self.assertAlmostEqual(boundary_lr_p_value(t), exact, delta=1e-14)

    def test_curved_limit_state(self) -> None:
        """Both formulas with a normal law of their own."""
        beta, curvatures = 2.0, (0.1, -0.05)
        tail = 1.0 - normal_cdf(beta)
        ratio = normal_density(beta) / tail
        for found, factor in zip(
            second_order_probabilities(beta, curvatures), (beta, ratio), strict=True
        ):
            exact = tail / math.sqrt((1.0 + 0.1 * factor) * (1.0 - 0.05 * factor))
            self.assertAlmostEqual(found / exact, 1.0, delta=1e-12)

    def test_difference_against_two_margins(self) -> None:
        """Three p-values of one difference."""
        found = equivalence_from_summary(0.2, 0.25, (-0.7, 0.9), alpha=0.05)
        two_sided = 2.0 * (1.0 - normal_cdf(0.2 / 0.25))
        self.assertAlmostEqual(found.p_two_sided, two_sided, delta=1e-14)
        lower = 1.0 - normal_cdf((0.2 + 0.7) / 0.25)
        upper = normal_cdf((0.2 - 0.9) / 0.25)
        self.assertAlmostEqual(found.p_tost, max(lower, upper), delta=1e-14)
        self.assertTrue(found.equivalent)

    def test_mean_excess_over_a_threshold(self) -> None:
        """Mean and spread of the excesses in fractions."""
        values = [1, 2, 4, 7, 11, 16, 22]
        for u in (Fraction(3), Fraction(3, 2)):
            excess = [v - u for v in values if v > u]
            mean = sum(excess) / len(excess)
            variance = sum((e - mean) ** 2 for e in excess) / (len(excess) - 1)
            half = normal_quantile(0.95) * math.sqrt(variance / len(excess))
            point = mean_residual_life(values, [float(u)], confidence=0.9)[0]
            self.assertAlmostEqual(point.mean_excess, float(mean), delta=1e-13)
            self.assertAlmostEqual(point.upper, float(mean) + half, delta=1e-12)

    def test_first_passage_time_from_its_density(self) -> None:
        """Integrate the inverse Gaussian density up to the returned time."""
        a, v, s = 2.0, 0.4, 0.6

        def density(t: float) -> float:
            z = (a - v * t) / (s * math.sqrt(t))
            return a / (s * t * math.sqrt(t)) * normal_density(z)

        for p in (0.1, 0.5, 0.95):
            time = wiener_first_passage_quantile(p, a, v, s)
            area = simpson(density, 1e-3, time, 4000)
            self.assertAlmostEqual(area, p, delta=1e-9)

    def test_drift_with_uncertain_parameters(self) -> None:
        """Variance of ``a + b t`` and the two tails."""
        covariance = ((0.04, -0.01, 0.0), (-0.01, 0.005, 0.0), (0.0, 0.0, 0.01))
        fit = LinearDriftFit(0.1, 0.2, 0.5, -1.0, covariance, 9, 0, 5, True, 1e-9)
        for t, found in zip(
            (0.0, 3.0), fitted_drift_risks(fit, 1.5, (0.0, 3.0)), strict=True
        ):
            mean = 0.1 + 0.2 * t
            sd = math.sqrt(0.25 + 0.04 - 0.02 * t + 0.005 * t * t)
            exact = normal_cdf((-1.5 - mean) / sd) + 1.0 - normal_cdf((1.5 - mean) / sd)
            self.assertAlmostEqual(found, exact, delta=1e-13)

    def test_interval_of_a_weibull_life(self) -> None:
        """Invert the survival function and step down by the standard error."""
        covariance = ((0.01, 0.002), (0.002, 0.04))
        fit = WeibullOotFit(5.0, 1.8, -20.0, covariance, 15, 3, True)
        found = weibull_interval(fit, 0.95, confidence=0.9)
        loss = -math.log(0.95)
        point = 5.0 * loss ** (1.0 / 1.8)
        slope = -math.log(loss) / 1.8
        variance = 0.01 + 2.0 * slope * 0.002 + slope * slope * 0.04
        lower = point * math.exp(-normal_quantile(0.9) * math.sqrt(variance))
        self.assertAlmostEqual(found.point_interval, point, delta=1e-13)
        assert found.lower_limit is not None
        self.assertAlmostEqual(found.lower_limit, lower, delta=1e-12)

    def test_policy_with_checks_that_miss_failures(self) -> None:
        """Integrate the cycle over the failure time, check by check."""
        age, tau, eta, beta = 2.2, 0.5, 1.2, 1.4
        costs = ImperfectCheckCosts(3.0, 5.0, 2.0, 0.3, 0.1, 4.0)

        def probability(a: float) -> float:
            return 0.9 - 0.7 * math.exp(-a / 0.4)

        def cycle(x: float) -> tuple[float, float]:
            """Return the mean length and cost of a cycle that fails at ``x``."""
            missed, length, cost = 1.0, 0.0, 0.0
            for i in range(1, 5):  # checks at 0.5, 1.0, 1.5 and 2.0
                if i * tau < x:
                    continue
                found = missed * probability(i * tau - x)
                length += found * (i * tau + 0.3)
                cost += found * (8.0 + 2.0 * (i * tau - x) + 4.0 * 0.3)
                missed *= 1.0 - probability(i * tau - x)
            length += missed * (age + 0.1)
            cost += missed * (8.0 + 2.0 * (age - x) + 4.0 * 0.1)
            return length, cost

        def density(x: float) -> float:
            return (
                beta / eta * (x / eta) ** (beta - 1.0) * math.exp(-((x / eta) ** beta))
            )

        survive = math.exp(-((age / eta) ** beta))
        totals = [survive * (age + 0.1), survive * (3.0 + 4.0 * 0.1)]
        for low, high in itertools.pairwise((0.0, 0.5, 1.0, 1.5, 2.0, age)):
            for k in range(2):
                # x = low + (high - low) w^3 takes the power at zero away
                totals[k] += simpson(
                    lambda w, a=low, b=high, k=k: (
                        cycle(a + (b - a) * w**3)[k]
                        * density(a + (b - a) * w**3)
                        * 3.0
                        * (b - a)
                        * w
                        * w
                        if w > 0.0
                        else 0.0
                    ),
                    0.0,
                    1.0,
                    1500,
                )
        detection = AgeDetection(0.2, 0.9, 0.4)
        found = aged_checked_cost_rate(age, tau, detection, eta, beta, costs)
        self.assertAlmostEqual(found / (totals[1] / totals[0]), 1.0, delta=1e-7)


class VehicleTests(unittest.TestCase):
    """Formulas in numbers, with the constants written out."""

    RADIUS = 6378137.0
    MU = 3.986004418e14
    YEAR = 31557600.0

    def design(self, fade: str) -> PowerDesign:
        """Return a satellite with invented numbers."""
        return PowerDesign(
            altitude=7e5,
            beta=0.3,
            incidence_angle=0.2,
            temperature_coefficient=0.004,
            temperature_offset=30.0,
            total_strings=10,
            bus_efficiency=0.9,
            battery_capacity_wh=400.0,
            degradation_law="compound",
            fade_law=fade,  # type: ignore[arg-type]
            dod_max=0.4,
            load_sunlit=200.0,
            load_eclipse=150.0,
        )

    def test_battery_and_energy_of_one_orbit(self) -> None:
        """Period and shadow from the geometry, energies from the loads."""
        r = self.RADIUS + 7e5
        period = 2.0 * math.pi * r * math.sqrt(r / self.MU)
        cycles = 2.0 * self.YEAR / period
        capacity = 400.0 * (1.0 - 1e-5 * cycles)
        found = battery_capacity(self.design("linear"), 2.0, fade_rate=1e-5)
        self.assertAlmostEqual(found, capacity, delta=1e-9)
        root = battery_capacity(self.design("sqrt"), 2.0, fade_rate=1e-3)
        self.assertAlmostEqual(
            root, 400.0 * (1.0 - 1e-3 * math.sqrt(cycles)), delta=1e-9
        )
        horizon = math.sqrt(r * r - self.RADIUS**2) / r
        dark = period * math.acos(horizon / math.cos(0.3)) / math.pi
        battery = 150.0 * dark / 3600.0
        needed = 200.0 * (period - dark) / 3600.0 + battery / (0.95 * 0.9)
        array = 600.0 * 0.9 * math.cos(0.2) * (1.0 - 0.004 * 30.0) * 0.98**2 * 0.9
        state = power_budget(
            self.design("linear"),
            2.0,
            bol_power=600.0,
            degradation_rate=0.02,
            fade_rate=1e-5,
            charge_efficiency=0.9,
            discharge_efficiency=0.95,
            failed_strings=1.0,
        )
        self.assertAlmostEqual(state.required_wh, needed, delta=1e-9)
        self.assertAlmostEqual(
            state.available_wh, array * (period - dark) / 3600.0, delta=1e-9
        )
        self.assertAlmostEqual(state.dod, battery / (capacity * 0.95), delta=1e-12)

    def test_heat_transfer_of_a_nozzle(self) -> None:
        """Bartz with the heat capacity of a perfect gas and Eucken's number."""
        gas = GasProperties(1.2, 22.0, 3400.0, 9e-5)
        heat = 1.2 / 0.2 * 8314.46261815324 / 22.0
        prandtl = 4.0 * 1.2 / (9.0 * 1.2 - 5.0)
        exact = (
            0.026
            / 0.12**0.2
            * (9e-5**0.2 * heat / prandtl**0.6)
            * (5e6 / 1700.0) ** 0.8
            * (0.12 / 0.09) ** 0.1
            * (1.0 / 3.0) ** 0.9
        )
        found = bartz_base_coefficient(
            gas=gas,
            chamber_pressure=5e6,
            characteristic_velocity=1700.0,
            throat_diameter=0.12,
            curvature_radius=0.09,
            area_ratio=3.0,
        )
        self.assertAlmostEqual(found / exact, 1.0, delta=1e-10)

    def test_life_of_a_circular_orbit(self) -> None:
        """Integrate the separated equation with a density written out."""
        bases, heights = (120e3, 300e3), (30e3, 55e3)

        def density(h: float) -> float:
            if h < bases[1]:
                return 2e-8 * math.exp(-(h - bases[0]) / heights[0])
            top = 2e-8 * math.exp(-(bases[1] - bases[0]) / heights[0])
            return top * math.exp(-(h - bases[1]) / heights[1])

        def slowness(h: float) -> float:
            return 1.0 / (math.sqrt(self.MU * (self.RADIUS + h)) * density(h))

        seconds = simpson(slowness, 120e3, 300e3, 2000) + simpson(
            slowness, 300e3, 420e3, 2000
        )
        years = 60.0 * seconds / self.YEAR
        air = SyntheticThermosphere(bases, heights, 2e-8)
        self.assertAlmostEqual(
            static_lifetime(420e3, 60.0, air) / years, 1.0, delta=1e-10
        )
        run = orbital_decay(420e3, 60.0, air)
        self.assertAlmostEqual(run.lifetime_years / years, 1.0, delta=5e-5)

    def test_load_of_an_imperfect_cylinder(self) -> None:
        """The smaller root of Koiter's equation times the load of a perfect shell."""
        model = shell_buckling_model(
            youngs_modulus=Normal(70e9, 2e9),
            thickness=2e-3,
            radius=1.0,
            imperfection=8e-4,
            applied_load=5e5,
            poisson_ratio=0.3,
            coefficient=2.5,
        )
        stress = 70e9 * 2e-3 / math.sqrt(3.0 * (1.0 - 0.09))
        perfect = 2.0 * math.pi * 2e-3 * stress
        b = 2.0 + 2.5 * 0.4
        knockdown = (b - math.sqrt(b * b - 4.0)) / 2.0
        found = model.evaluate({"youngs_modulus": 70e9})
        self.assertAlmostEqual(found["knockdown"], knockdown, delta=1e-12)
        self.assertAlmostEqual(
            found["margin"] / (knockdown * perfect - 5e5), 1.0, delta=1e-10
        )

    def test_slab_with_an_insulated_back(self) -> None:
        """Compare the step response with the series of Carslaw and Jaeger."""
        k, c, length = 15.0, 4e6, 0.01
        alpha, span = k / c, 1.0

        def step(x: float, t: float) -> float:
            """Return the warming at depth ``x`` for a unit flux since time zero."""
            z = (length - x) / length
            fo = alpha * t / length**2
            total = fo + (3.0 * z * z - 1.0) / 6.0
            for n in range(1, 200):
                sign = -1.0 if n % 2 else 1.0
                decay = math.exp(-((n * math.pi) ** 2) * fo)
                total -= (
                    2.0 * sign / (n * math.pi) ** 2 * decay * math.cos(n * math.pi * z)
                )
            return total * length / k

        slab = SlabProperties(15.0, 8000.0, 500.0, length)
        rows = sensitivity_summary(
            slab, [0.002, 0.005], flux_intervals=20, interval_length=span, cells=80
        )
        for row in rows:
            x = row.depth
            self.assertAlmostEqual(row.step_at_end / step(x, 20.0), 1.0, delta=2e-3)
            pulses = [
                step(x, (i + 1) * span) - (step(x, i * span) if i else 0.0)
                for i in range(20)
            ]
            self.assertAlmostEqual(row.peak_coefficient / max(pulses), 1.0, delta=3e-2)


class MetrologyTests(unittest.TestCase):
    """Designs, time series and instruments."""

    def test_objective_of_an_incomplete_block_design(self) -> None:
        """Build the covariance of all runs and invert it in fractions."""
        blocks = (("a", "b"), ("b", "c"), ("c", "a"), ("a", "b"))
        response = ((3, 5), (6, 9), (8, 2), (4, 7))
        rho = Fraction(3, 4)
        runs = [
            (j, t, Fraction(y))
            for j, (names, ys) in enumerate(zip(blocks, response, strict=True))
            for t, y in zip(names, ys, strict=True)
        ]
        n, v = len(runs), 3
        cov = [
            [Fraction(a is b) + (rho if a[0] == b[0] else 0) for b in runs]
            for a in runs
        ]
        design = [[Fraction(t == name) for name in "abc"] for _, t, _ in runs]
        weight = inverse(cov)[0]
        normal = sandwich(design, weight)
        right = [
            sum(
                design[i][a] * weight[i][j] * runs[j][2]
                for i in range(n)
                for j in range(n)
            )
            for a in range(v)
        ]
        cross, determinant = inverse(normal)
        effect = [sum(x * y for x, y in zip(row, right, strict=True)) for row in cross]
        square = sum(
            runs[i][2] * weight[i][j] * runs[j][2] for i in range(n) for j in range(n)
        ) - sum(x * y for x, y in zip(effect, right, strict=True))
        exact = (
            (n - v) * math.log(square / (n - v))
            + 4.0 * math.log(1 + 2 * rho)
            + math.log(determinant)
        )
        found = ibd_reml_objective(blocks, response, 0.75, "abc")
        self.assertAlmostEqual(found, exact, delta=1e-11)

    def test_information_of_a_split_plot_design(self) -> None:
        """The dense covariance of six runs in three whole plots."""
        plots = (((-1, -1), (-1, 1)), ((1, -1), (1, 1)), ((1, 0.5), (1, -0.5)))
        runs = [
            (j, *map(Fraction, run)) for j, plot in enumerate(plots) for run in plot
        ]
        eta = Fraction(3, 2)
        cov = [
            [Fraction(a is b) + (eta if a[0] == b[0] else 0) for b in runs]
            for a in runs
        ]
        design = [[Fraction(1), x, y, x * y] for _, x, y in runs]
        exact = sandwich(design, inverse(cov)[0])
        found = split_plot_information(plots, 1.5)
        for row, line in zip(found, exact, strict=True):
            for x, y in zip(row, line, strict=True):
                self.assertAlmostEqual(x, float(y), delta=1e-13)

    def test_difference_equation_of_a_state_space_model(self) -> None:
        """Run the states by hand and put the record into the equation."""
        a, b, k, d = (0.5, -0.25), (1.0, 0.5), (0.25, 0.125), 2.0
        u = [Fraction(x, 4) for x in (4, -3, 7, 1, -6, 2, 5)]
        e = [Fraction(x, 8) for x in (1, -2, 3, 0, 4, -1, 2)]
        x = [Fraction(0), Fraction(0)]
        y = []
        for ut, et in zip(u, e, strict=True):
            y.append(x[0] + Fraction(d) * ut + et)
            x = [
                -Fraction(a[0]) * x[0]
                + x[1]
                + Fraction(b[0]) * ut
                + Fraction(k[0]) * et,
                -Fraction(a[1]) * x[0] + Fraction(b[1]) * ut + Fraction(k[1]) * et,
            ]
        ar, num, ma, delay = state_space_to_armax(a, b, k, d)
        for t in range(2, len(u)):
            left = y[t] + sum(Fraction(ar[i]) * y[t - 1 - i] for i in range(2))
            right = (
                e[t]
                + sum(Fraction(num[i]) * u[t - delay - i] for i in range(3))
                + sum(Fraction(ma[i]) * e[t - 1 - i] for i in range(2))
            )
            self.assertEqual(left, right)
        found = state_space_prediction_errors(
            [float(v) for v in y], [float(v) for v in u], a, b, k, d
        )
        for error, exact in zip(found, e, strict=True):
            self.assertAlmostEqual(error, float(exact), delta=1e-13)

    def test_input_of_a_given_power(self) -> None:
        """The variance of an ARMA(1, 1) process as a geometric series."""
        spectrum = arma_input("coloured", 2.5, (-0.6,), (0.4,))
        assert spectrum.noise is not None
        weights = [1.0] + [0.6**j * (0.6 + 0.4) for j in range(200)]
        exact = 2.5 / math.fsum(w * w for w in weights)
        self.assertAlmostEqual(spectrum.noise.variance, exact, delta=1e-13)

    def test_precision_times_covariance(self) -> None:
        """Multiply with the covariance of unequal times."""
        times = (0.0, 1.0, 3.0, 4.0)
        precision = ar1_precision(4, 0.5, 2.0, times)
        cov = [[4.0 * 0.5 ** abs(s - t) for s in times] for t in times]
        for i in range(4):
            for j in range(4):
                entry = math.fsum(precision[i][m] * cov[m][j] for m in range(4))
                self.assertAlmostEqual(entry, float(i == j), delta=1e-14)

    def test_likelihood_of_two_histories(self) -> None:
        """Every step is a normal value with its own variance."""
        histories = (
            DriftHistory((0.0, 1.0, 3.0), (0.1, 0.5, 0.2)),
            DriftHistory((1.0, 1.5), (-0.3, 0.4)),
        )
        steps = ((1.0, 0.4), (2.0, -0.3), (0.5, 0.7))
        exact = math.fsum(
            math.log(normal_density(dy, 0.2 * dt, 0.6 * math.sqrt(dt)))
            for dt, dy in steps
        )
        found = brownian_loglikelihood(histories, 0.2, 0.6)
        self.assertAlmostEqual(found, exact, delta=1e-13)

    def test_likelihood_of_a_bias_that_returns(self) -> None:
        """Two readings have a normal law in the plane."""
        rho = math.exp(-0.5 / 2.0)
        p, q = 0.49 + 0.1, 0.49 * rho
        x, y = 0.8 - 0.2, 0.3 - 0.2
        determinant = p * p - q * q
        exact = (
            -math.log(2.0 * math.pi)
            - 0.5 * math.log(determinant)
            - (p * x * x - 2.0 * q * x * y + p * y * y) / (2.0 * determinant)
        )
        found = reversion_log_likelihood((1.0, 1.5), (0.8, 0.3), 0.1, 0.2, 2.0, 0.7)
        self.assertAlmostEqual(found, exact, delta=1e-13)

    def test_information_of_an_autoregressive_record(self) -> None:
        """Second differences of the likelihood with fifty digits."""
        x = ("1.2", "0.7", "0.9", "-0.4", "0.1", "0.6")
        with decimal.localcontext() as context:
            context.prec = 50
            values = [decimal.Decimal(v) for v in x]

            def minus(p: tuple[decimal.Decimal, ...]) -> decimal.Decimal:
                mean, variance, phi = p
                z = [v - mean for v in values]
                left = variance * (1 - phi * phi)
                total = variance.ln() + z[0] ** 2 / variance
                for s, t in itertools.pairwise(z):
                    total += left.ln() + (t - phi * s) ** 2 / left
                return total / 2

            point = tuple(map(decimal.Decimal, ("0.3", "0.8", "0.4")))
            h = decimal.Decimal("1e-12")

            def moved(i: int, a: int, j: int, b: int) -> decimal.Decimal:
                q = list(point)
                q[i] += a * h
                q[j] += b * h
                return minus(tuple(q))

            exact = [
                [
                    float(
                        (
                            moved(i, 1, j, 1)
                            - moved(i, 1, j, -1)
                            - moved(i, -1, j, 1)
                            + moved(i, -1, j, -1)
                        )
                        / (4 * h * h)
                    )
                    for j in range(3)
                ]
                for i in range(3)
            ]
        found = ar1_observed_information([float(v) for v in x], 0.3, 0.8, 0.4)
        for row, line in zip(found, exact, strict=True):
            for p, q in zip(row, line, strict=True):
                self.assertAlmostEqual(p, q, delta=2e-7 * max(1.0, abs(q)))

    def codes(self, mean: float, sd: float) -> dict[int, float]:
        """Return the law of six codes, the first and the last one saturated."""
        edges = [0.1 + 0.5 * (k + 0.5) for k in range(-2, 3)]
        steps = [0.0, *(normal_cdf((x - mean) / sd) for x in edges), 1.0]
        return {k: steps[k + 3] - steps[k + 2] for k in range(-2, 4)}

    def test_readings_of_a_quantizer(self) -> None:
        """Sum over the codes with a normal law of its own."""
        codes = self.codes(0.47, 0.6)
        mean = math.fsum(p * (0.1 + 0.5 * k) for k, p in codes.items())
        square = math.fsum(p * (0.1 + 0.5 * k - mean) ** 2 for k, p in codes.items())
        moments = Quantizer(0.5, 0.1, -2, 3).reading_moments(0.47, 0.6)
        self.assertAlmostEqual(moments.mean, mean, delta=1e-13)
        self.assertAlmostEqual(moments.variance, square, delta=1e-13)

    def test_codes_of_noise_with_two_parts(self) -> None:
        """Add the two laws with their weights."""
        parts = (NoiseComponent(0.75, 0.3, 0.2), NoiseComponent(0.25, 0.8, 0.0, 0.15))
        found = quantized_code_law(Quantizer(0.5, 0.1, -2, 3), 0.4, parts)
        one = self.codes(0.4, 0.3 + 0.2 * 0.4)
        two = self.codes(0.4 + 0.15, 0.8)
        for k, p in found.items():
            self.assertAlmostEqual(p, 0.75 * one[k] + 0.25 * two[k], delta=1e-13)

    def test_repeats_for_a_share_of_the_information(self) -> None:
        """Count up until the gain reaches the share."""
        model = SharedNuisanceModel(2.0, 1.0, 0.5, 0.25)
        for k, share in ((0, 0.9), (3, 0.8), (3, 0.99)):
            left = 1.0 / (1.0 / 0.5 + k / 0.25)
            limit = 0.5 * math.log(1.0 + 2.0 / left)
            count = next(
                n
                for n in range(1, 10000)
                if 0.5 * math.log(1.0 + 2.0 / (1.0 / n + left)) >= share * limit
            )
            found = repeats_for_information_fraction(model, k, share)
            self.assertEqual(found.repeats, count)
            self.assertAlmostEqual(found.information_limit, limit, delta=1e-13)


class LawTests(unittest.TestCase):
    """Entropies, evidences and laws."""

    def test_entropy_of_a_sum_of_waiting_times(self) -> None:
        """For a whole shape the gamma function is a factorial."""
        for k in (1, 4, 20):
            psi = -EULER_GAMMA + math.fsum(1.0 / j for j in range(1, k))
            log_factorial = math.fsum(math.log(j) for j in range(1, k))
            exact = k - math.log(2.5) + log_factorial + (1 - k) * psi
            self.assertAlmostEqual(gamma_entropy(k, 2.5), exact, delta=1e-12)

    def test_evidence_of_counts_as_a_fraction(self) -> None:
        """With a whole prior shape the evidence is rational."""
        counts = (2, 0, 3, 1)
        s, n = sum(counts), len(counts)
        exact = Fraction(math.factorial(3 + s - 1), math.factorial(2)) * Fraction(
            2**3, (2 + n) ** (3 + s)
        )
        for x in counts:
            exact /= math.factorial(x)
        found = GammaPoissonPrior(3.0, 2.0).log_marginal_likelihood(counts)
        self.assertAlmostEqual(found, math.log(exact), delta=1e-12)

    def test_evidence_of_two_readings(self) -> None:
        """The predictive laws are Student's with two and three degrees of freedom."""
        x, y = 0.7, -0.4
        prior = NormalInverseGammaPrior(0.2, 2.0, 1.0, 1.5)
        scale = math.sqrt(1.5 * 3.0 / 2.0)
        z = (x - 0.2) / scale
        first = 1.0 / (2.0 * math.sqrt(2.0) * scale * (1.0 + z * z / 2.0) ** 1.5)
        # after the first reading
        mean = (2.0 * 0.2 + x) / 3.0
        rest = 1.5 + 2.0 * (x - 0.2) ** 2 / (2.0 * 3.0)
        scale = math.sqrt(rest / 1.5 * 4.0 / 3.0)
        z = (y - mean) / scale
        second = 6.0 * math.sqrt(3.0) / (math.pi * (3.0 + z * z) ** 2 * scale)
        found = prior.log_marginal_likelihood((x, y))
        self.assertAlmostEqual(found, math.log(first * second), delta=1e-13)

    def test_factor_of_a_correlation(self) -> None:
        """In two dimensions the constant is an integral over the correlation."""
        eta, r = 2.5, 0.6
        # r = sin(u) takes the root at the ends away
        total = simpson(
            lambda u: math.cos(u) ** (2.0 * eta - 1.0), -math.pi / 2, math.pi / 2, 400
        )
        exact = (eta - 1.0) * math.log(1.0 - r * r) - math.log(total)
        found = LKJCholesky(2, eta).log_pdf([[1.0, 0.0], [r, 0.8]])
        self.assertAlmostEqual(found, exact, delta=1e-12)

    def test_tail_of_the_beta_law_as_a_polynomial(self) -> None:
        """Integrate the density term by term."""
        x = Fraction(3, 8)
        for a, b in ((1, 1), (2, 5), (4, 3)):
            area = sum(
                Fraction(math.comb(b - 1, j) * (-1) ** j, a + j) * x ** (a + j)
                for j in range(b)
            )
            constant = Fraction(
                math.factorial(a + b - 1), math.factorial(a - 1) * math.factorial(b - 1)
            )
            self.assertEqual(exact_regularized_beta(0.375, a, b), constant * area)

    def test_decision_maker_between_the_quantiles(self) -> None:
        """Between two quantiles an expert's distribution function is a line."""
        rows, weights = ((2.0, 3.0, 5.0), (1.0, 4.0, 6.0)), (3.0, 1.0)
        law = cooke_decision_maker_law(weights, rows, (0.0, 8.0))
        knots = (0.0, 0.05, 0.5, 0.95, 1.0)
        for x in (0.5, 2.5, 4.5, 7.0):
            exact = 0.0
            for weight, row in zip(weights, rows, strict=True):
                ends = (0.0, *row, 8.0)
                j = max(i for i in range(4) if ends[i] <= x)
                part = (x - ends[j]) / (ends[j + 1] - ends[j])
                exact += weight / 4.0 * (knots[j] + part * (knots[j + 1] - knots[j]))
            self.assertAlmostEqual(law.cdf(x), exact, delta=1e-14)

    def test_sum_of_two_t_variables(self) -> None:
        """The variance of a t variable is ``nu / (nu - 2)`` times its scale squared."""
        parts = (
            MeanPosterior(10.0, 0.2, 6.0, 0.2 * math.sqrt(1.5)),
            MeanPosterior(3.0, 0.5, 12.0, 0.5 * math.sqrt(1.2)),
        )
        found = linear_output_independent((2.0, -3.0), parts)
        assert found.mean is not None and found.variance is not None
        self.assertAlmostEqual(found.mean, 11.0, delta=1e-13)
        self.assertAlmostEqual(
            found.variance, 4.0 * 0.04 * 1.5 + 9.0 * 0.25 * 1.2, delta=1e-13
        )

    def test_peak_of_a_parabola_and_an_integral(self) -> None:
        """Differentiate the vertex by hand."""
        cov = [[0.01 * 0.5 ** abs(i - j) for j in range(5)] for i in range(5)]
        weights = (0.5, 1.0, 1.0, 1.0, 0.5)
        products = [math.fsum(row[j] * weights[j] for j in range(5)) for row in cov]
        found = functional_sample_covariance(weights, cov)
        for x, y in zip(found, products, strict=True):
            self.assertAlmostEqual(x, y, delta=1e-16)
        y = (1.0, 3.0, 4.2, 3.1, 0.8)
        peak = peak_of_curve((0.0, 1.0, 2.0, 3.0, 4.0), y, cov)
        n, d = y[1] - y[3], y[1] - 2.0 * y[2] + y[3]
        time = ((d - n) / (2 * d * d), n / (d * d), (-d - n) / (2 * d * d))
        value = (
            -(2 * n * d - n * n) / (8 * d * d),
            1.0 - n * n / (4 * d * d),
            (2 * n * d + n * n) / (8 * d * d),
        )
        pair = peak_functional_covariance(peak, weights, cov)
        for z, slopes in zip(pair, (time, value), strict=True):
            exact = math.fsum(s * p for s, p in zip(slopes, products[1:4], strict=True))
            self.assertAlmostEqual(z, exact, delta=1e-15)


class StructureTests(unittest.TestCase):
    """Systems, meshes and frequencies."""

    LOWER, DIAGONAL, UPPER = (1, -2, 1), (4, 5, -6, 3), (2, 1, 1)
    RIGHT = (1, 0, 2, -3)

    def dense_inverse(self) -> list[list[Fraction]]:
        """Invert the matrix of the three bands."""
        dense = [[Fraction(0)] * 4 for _ in range(4)]
        for i in range(4):
            dense[i][i] = Fraction(self.DIAGONAL[i])
        for i in range(3):
            dense[i + 1][i] = Fraction(self.LOWER[i])
            dense[i][i + 1] = Fraction(self.UPPER[i])
        return inverse(dense)[0]

    def test_tridiagonal_system_in_fractions(self) -> None:
        """Multiply the right-hand side with the dense inverse."""
        cross = self.dense_inverse()
        found = solve_tridiagonal(self.LOWER, self.DIAGONAL, self.UPPER, self.RIGHT)
        for i in range(4):
            exact = sum(cross[i][j] * self.RIGHT[j] for j in range(4))
            self.assertAlmostEqual(found[i], float(exact), delta=1e-15)

    def test_transposed_tridiagonal_system_in_fractions(self) -> None:
        """Use the columns of the dense inverse as rows."""
        cross = self.dense_inverse()
        found = solve_tridiagonal_transpose(
            self.LOWER, self.DIAGONAL, self.UPPER, self.RIGHT
        )
        for i in range(4):
            exact = sum(cross[j][i] * self.RIGHT[j] for j in range(4))
            self.assertAlmostEqual(found[i], float(exact), delta=1e-15)

    def test_laplacian_from_the_neighbours(self) -> None:
        """Four on the diagonal and minus one for every neighbour."""
        nx, ny = 4, 3
        matrix = sparse_poisson_2d(nx, ny)
        for i in range(nx * ny):
            row = range(matrix.indptr[i], matrix.indptr[i + 1])
            entries = {matrix.indices[p]: matrix.data[p] for p in row}
            exact = {i: 4.0}
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                x, y = i % nx + dx, i // nx + dy
                if 0 <= x < nx and 0 <= y < ny:
                    exact[x + nx * y] = -1.0
            self.assertEqual(entries, exact)

    def test_cells_of_an_interval(self) -> None:
        """Eight cells on a length of two."""
        line = interval_mesh(1.0, 3.0, 8)
        for cell in line.cells:
            ends = sorted(line.points[i][0] for i in cell)
            self.assertAlmostEqual(ends[1] - ends[0], 0.25, delta=1e-15)

    def test_cells_of_a_rectangle(self) -> None:
        """Areas from the corners of every triangle."""
        plane = rectangle_mesh((0.0, 1.0), (2.0, 4.0), (4, 3))
        self.assertEqual(len(plane.cells), 24)
        for cell in plane.cells:
            (a, b), (c, d), (e, f) = (plane.points[i] for i in cell)
            area = abs((c - a) * (f - b) - (e - a) * (d - b)) / 2.0
            self.assertAlmostEqual(area, 0.25, delta=1e-14)

    def test_frequencies_of_a_curve(self) -> None:
        """Place whole numbers evenly between one and the bound."""
        for dimension, samples in ((3, 257), (5, 513), (9, 2049)):
            top = (samples - 1) // 8
            bound = top // 8
            others = tuple(
                1 + i * (bound - 1) // (dimension - 2) for i in range(dimension - 1)
            )
            self.assertEqual(fast_frequencies(dimension, samples), (top, others))


if __name__ == "__main__":
    unittest.main()
