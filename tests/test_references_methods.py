"""Methods of several fields, each against a definition written out here.

Gas dynamics and orbits use closed forms, designs are checked by counting,
filters by one step worked out by hand, regularization by a diagonal operator, and
processes by their recursions (ADR-0768).
"""

from __future__ import annotations

import datetime
import decimal
import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from statistics import NormalDist

from uncertis.engineering.aerospace.ascent import specific_energy
from uncertis.engineering.aerospace.liquid_engine import (
    characteristic_velocity,
    thrust_coefficient,
)
from uncertis.engineering.aerospace.solid_motor import exit_pressure_ratio
from uncertis.engineering.aerospace.turbopump import (
    suction_specific_speed,
    suction_specific_speed_dimensional,
)
from uncertis.engineering.reliability.improved_cross_entropy import smoothing_scale
from uncertis.engineering.risk.conformity.two_sided import (
    TwoSidedSpec,
    two_sided_retest_gain,
)
from uncertis.engineering.risk.regions.ellipsoid import Ellipsoid, ellipsoid_probability
from uncertis.inverse.assimilation.enkf import Ensemble, inflate
from uncertis.inverse.assimilation.fourdvar import four_dimensional_variational_cost
from uncertis.inverse.benchmarks.gravity_sphere import attenuation, potential
from uncertis.inverse.filtering.extended import (
    extended_kalman_filter,
    unscented_kalman_filter,
)
from uncertis.inverse.filtering.gaussian_mixture import split_gaussian
from uncertis.inverse.filtering.state_space import NonlinearStateSpace
from uncertis.inverse.linear.regularization import (
    discrepancy_principle,
    generalized_cross_validation,
    l_curve,
)
from uncertis.inverse.nonlinear.calibration import NoiseModel
from uncertis.measurement.comparison.meta_regression import meta_regression
from uncertis.measurement.data.laboratories import heater_step_response, lag_peak
from uncertis.measurement.design.blocking.crossover import mols
from uncertis.measurement.design.blocking.incomplete_blocks import (
    check_bibd,
    orthogonal_latin_squares,
)
from uncertis.measurement.design.blocking.run_order import (
    PlannedRun,
    RunPlan,
    order_level_correlation,
)
from uncertis.measurement.design.factorial.two_level import effect_column, foldover
from uncertis.measurement.design.information.ar1 import ar1_covariance
from uncertis.measurement.design.optimal.classical import (
    ApproximateDesign,
    d_efficiency,
    polynomial_basis,
)
from uncertis.measurement.design.optimal.linear import linear_design_criteria
from uncertis.measurement.design.split_plot.d_optimal import split_plot_model_matrix
from uncertis.measurement.dynamics.dynamic_calibration import filter_matrix
from uncertis.measurement.estimation.consistency import nees_test, nis_test
from uncertis.measurement.frames.leap_seconds import UtcCalendar, utc_calendar_to_tai
from uncertis.measurement.quality_control.interlaboratory import (
    consensus_value,
    leave_one_out,
    proficiency_scores,
)
from uncertis.measurement.quality_control.msa_nested_destructive import (
    satterthwaite_interval,
)
from uncertis.numerics.linalg import DenseOperator
from uncertis.numerics.linalg.operators import adjoint_test
from uncertis.numerics.optimize.finite_differences import checked_central_jacobian
from uncertis.numerics.optimize.least_squares.operator_least_squares import (
    operator_least_squares,
)
from uncertis.numerics.optimize.unconstrained.multistart import multi_start
from uncertis.numerics.optimize.unconstrained.nelder_mead import minimize_nelder_mead
from uncertis.stats.distributions import Uniform
from uncertis.stats.inference.estimation.fitting import qq_points
from uncertis.stats.inference.mcmc.core import rank_normalized_rhat
from uncertis.stats.inference.smoothing.splines import bspline_design_matrix
from uncertis.stats.processes import ScalarSDE
from uncertis.stats.processes.continuous import GeometricBrownianMotion
from uncertis.stats.processes.random_fields import CovarianceKernel, covariance_matrix
from uncertis.stats.processes.sde import euler_maruyama, milstein
from uncertis.stats.timeseries.polynomials import (
    coefficients_to_pacf,
    pacf_to_coefficients,
)
from uncertis.uq.pbox.intervals import PBox, interval_exp, pbox_condense, pbox_negate
from uncertis.uq.sampling.designs import latin_hypercube, sobol
from uncertis.uq.surrogates.gp_advanced import (
    LinearKernel,
    PeriodicKernel,
    RationalQuadraticKernel,
)
from uncertis.uq.validation.calibration import pit_values

_NORMAL = NormalDist()
_MU_EARTH = 3.986004418e14
_RADIUS_EARTH = 6378137.0


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


class VehicleTests(unittest.TestCase):
    """Nozzles, pumps and orbits."""

    def test_nozzle_from_its_exit_mach_number(self) -> None:
        """Area ratio, pressure ratio and thrust coefficient at Mach 3.5."""
        gamma, mach, chamber, outside = 1.25, 3.5, 6e6, 2e4
        hot = 1.0 + 0.5 * (gamma - 1.0) * mach**2
        power = (gamma + 1.0) / (2.0 * (gamma - 1.0))
        area = (2.0 / (gamma + 1.0) * hot) ** power / mach
        drop = hot ** (-gamma / (gamma - 1.0))
        self.assertAlmostEqual(exit_pressure_ratio(gamma, area) / drop, 1.0, places=11)
        flow = math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** power
        momentum = flow * math.sqrt(
            2.0 * gamma / (gamma - 1.0) * (1.0 - drop ** ((gamma - 1.0) / gamma))
        )
        exact = 0.98 * momentum + (drop - outside / chamber) * area
        found = thrust_coefficient(gamma, area, chamber, outside, divergence=0.98)
        self.assertAlmostEqual(found, exact, places=11)
        speed = math.sqrt(8314.462618 * 3400.0 / 22.0) / flow
        self.assertAlmostEqual(
            characteristic_velocity(gamma, 22.0, 3400.0) / speed, 1.0, places=8
        )

    def test_suction_specific_speed(self) -> None:
        """``w sqrt(Q) / (g NPSH)^(3/4)``, and the same pump in turns per minute."""
        turns, flow, head = 30_000.0, 0.05, 25.0
        omega = turns * 2.0 * math.pi / 60.0
        exact = omega * math.sqrt(flow) / (9.80665 * head) ** 0.75
        found = suction_specific_speed(
            speed=omega, volumetric_flow=flow, npsh_required=head
        )
        self.assertAlmostEqual(found / exact, 1.0, places=14)
        self.assertAlmostEqual(
            suction_specific_speed_dimensional(exact)
            / (turns * math.sqrt(flow) / head**0.75),
            1.0,
            places=13,
        )

    def test_specific_energy_on_a_circular_orbit(self) -> None:
        """A circular orbit has the energy ``-mu / (2 r)``."""
        height = 400e3
        radius = _RADIUS_EARTH + height
        found = specific_energy(height, math.sqrt(_MU_EARTH / radius))
        self.assertAlmostEqual(found / (-0.5 * _MU_EARTH / radius), 1.0, places=9)


class DecisionTests(unittest.TestCase):
    """Regions, retests and importance weights."""

    def test_ellipsoid_probabilities(self) -> None:
        """Balls of two and four dimensions, and an ellipse by quadrature."""
        for radius in (0.7, 2.5):
            square = 0.5 * radius**2
            for size, exact in (
                (2, -math.expm1(-square)),
                (4, 1.0 - math.exp(-square) * (1.0 + square)),
            ):
                unit = [[float(i == j) for j in range(size)] for i in range(size)]
                ball = Ellipsoid.ball([0.0] * size, radius)
                found = ellipsoid_probability(ball, [0.0] * size, unit)
                self.assertAlmostEqual(found.probability, exact, places=11)
        # x^2 / 4 + y^2 <= 1 around (0.5, 0), for variances 1 and 0.25.
        ellipse = Ellipsoid((0.5, 0.0), ((0.25, 0.0), (0.0, 1.0)), 1.0)
        other = NormalDist(0.0, 0.5)

        def strip(angle: float) -> float:
            # x = 0.5 + 2 sin(angle) removes the root at both ends.
            half = math.cos(angle)
            x = 0.5 + 2.0 * math.sin(angle)
            return _NORMAL.pdf(x) * (2.0 * other.cdf(half) - 1.0) * 2.0 * half

        exact = simpson(strip, -0.5 * math.pi, 0.5 * math.pi, 400)
        found = ellipsoid_probability(ellipse, (0.0, 0.0), ((1.0, 0.0), (0.0, 0.25)))
        self.assertAlmostEqual(found.probability, exact, places=10)

    def test_gain_of_a_retest(self) -> None:
        """The smaller loss now less the mean of the smaller loss after a reading."""
        spec = TwoSidedSpec(0.0, 2.0, 10.0, 4.0, 0.05)
        sd, noise = 0.4, 0.3

        def loss(mean: float, spread: float) -> float:
            law = NormalDist(mean, spread)
            good = law.cdf(2.0) - law.cdf(0.0)
            return min(10.0 * (1.0 - good), 4.0 * good)

        rest = sd * noise / math.hypot(sd, noise)
        move = sd * sd / math.hypot(sd, noise)
        for mean in (1.7, 2.3):
            later = simpson(
                lambda z, m=mean: _NORMAL.pdf(z) * loss(m + move * z, rest),
                -9.0,
                9.0,
                6000,
            )
            found = two_sided_retest_gain(mean, sd, noise, spec)
            self.assertAlmostEqual(found, loss(mean, sd) - later - 0.05, places=6)

    def test_smoothing_scale_meets_its_target(self) -> None:
        """The weights at the scale found have the variation asked for."""
        rng = random.Random(9)
        values = [rng.gauss(2.0, 1.0) for _ in range(300)]
        scale, _ = smoothing_scale(values, target_cv=1.5)
        weights = [_NORMAL.cdf(-g / scale) for g in values]
        mean = math.fsum(weights) / len(weights)
        spread = math.fsum((w - mean) ** 2 for w in weights) / len(weights)
        self.assertAlmostEqual(math.sqrt(spread) / mean, 1.5, places=6)


class DesignTests(unittest.TestCase):
    """Designs by counting and by exact information matrices."""

    def test_latin_squares_by_counting(self) -> None:
        """Every row and column a permutation, every pair of symbols once."""
        for squares, n in (
            (mols(5), 5),
            (mols(4), 4),
            (orthogonal_latin_squares(7), 7),
        ):
            for square in squares:
                for line in (*square, *zip(*square, strict=True)):
                    self.assertEqual(len(set(line)), n)
            for a, b in itertools.combinations(squares, 2):
                pairs = {(a[i][j], b[i][j]) for i in range(n) for j in range(n)}
                self.assertEqual(len(pairs), n * n)
        self.assertEqual((len(mols(5)), len(mols(4))), (4, 3))

    def test_check_bibd_on_the_plane_of_seven_points(self) -> None:
        """Seven lines of three points pass, and with one line changed they fail."""
        lines = [{(i + s) % 7 for s in (0, 1, 3)} for i in range(7)]
        pairs = itertools.combinations(range(7), 2)
        self.assertTrue(all(sum(set(p) <= line for line in lines) == 1 for p in pairs))
        found = check_bibd([sorted(line) for line in lines])
        self.assertTrue(found.is_bibd)
        self.assertEqual(
            (found.replication, found.concurrence, found.block_size), (3, 1, 3)
        )
        broken = [sorted(line) for line in lines[1:]] + [[0, 2, 4]]
        self.assertFalse(check_bibd(broken).is_bibd)

    def test_two_level_columns_by_hand(self) -> None:
        """Products of signs, and the signs of the second half turned round."""
        rows = ((-1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (-1.0, -1.0, -1.0))
        self.assertEqual(tuple(effect_column(rows, "AC", "ABC")), (-1.0, -1.0, 1.0))
        self.assertEqual(tuple(effect_column(rows, "ABC", "ABC")), (-1.0, -1.0, -1.0))
        whole = foldover(rows)
        self.assertEqual([tuple(r) for r in whole[:3]], list(rows))
        self.assertEqual(
            [tuple(r) for r in whole[3:]], [tuple(-v for v in r) for r in rows]
        )
        part = foldover(rows, (1,))
        self.assertEqual([tuple(r) for r in part[3:]], [(a, -b, c) for a, b, c in rows])
        found = split_plot_model_matrix(((2.0, -3.0), (0.5, 1.0)))
        self.assertEqual([list(r) for r in found], [[1, 2, -3, -6], [1, 0.5, 1, 0.5]])

    def test_order_level_correlation_in_fractions(self) -> None:
        """The correlation of the position and the level of five runs."""
        levels = (1.0, 2.0, 4.0)
        order = (2, 0, 1, 1, 0)
        runs = tuple(
            PlannedRun(k, f"run {k}", i, levels[i], 1)
            for k, i in enumerate(order, start=1)
        )
        found = order_level_correlation(RunPlan(levels, 2, runs, True, 1))
        x = [Fraction(k) for k in range(1, 6)]
        y = [Fraction(levels[i]) for i in order]
        mx, my = sum(x) / 5, sum(y) / 5
        cross = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
        spread = sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)
        self.assertAlmostEqual(found, float(cross) / math.sqrt(spread), places=14)

    def test_d_efficiency_of_a_parabola(self) -> None:
        """Weights 1/4, 1/2, 1/4 against a third each at -1, 0 and 1.

        For three points the determinant is the product of the weights times the
        squared determinant of the model matrix, which cancels.
        """
        points = ((-1.0,), (0.0,), (1.0,))
        found = d_efficiency(
            ApproximateDesign(points, (0.25, 0.5, 0.25)),
            ApproximateDesign(points, (1.0 / 3.0,) * 3),
            polynomial_basis(2),
        )
        self.assertAlmostEqual(found, (27.0 / 32.0) ** (1.0 / 3.0), places=13)

    def test_linear_design_criteria_in_fractions(self) -> None:
        """Two unknowns, two chosen readings of three, all in exact fractions."""
        prior = ((Fraction(2), Fraction(1, 2)), (Fraction(1, 2), Fraction(1)))
        rows = ((1, 2), (3, 0), (-1, 1))
        noise = (Fraction(1, 2), Fraction(1), Fraction(2))
        chosen, goal = (0, 2), (1, -1)

        def inverse(
            m: Sequence[Sequence[Fraction]],
        ) -> tuple[tuple[Fraction, ...], ...]:
            det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
            return (
                (m[1][1] / det, -m[0][1] / det),
                (-m[1][0] / det, m[0][0] / det),
            )

        start = inverse(prior)
        precision = [
            [
                start[i][j]
                + sum(Fraction(rows[k][i] * rows[k][j]) / noise[k] for k in chosen)
                for j in range(2)
            ]
            for i in range(2)
        ]
        after = inverse(precision)
        det = [m[0][0] * m[1][1] - m[0][1] ** 2 for m in (prior, after)]
        found = linear_design_criteria(
            rows,
            [float(v) for v in noise],
            chosen,
            prior_covariance=[[float(v) for v in row] for row in prior],
            goal=goal,
        )
        self.assertAlmostEqual(found.d_optimal, math.log(det[0] / det[1]), places=13)
        self.assertAlmostEqual(
            found.expected_information_gain, 0.5 * math.log(det[0] / det[1]), 13
        )
        trace = after[0][0] + after[1][1]
        self.assertAlmostEqual(found.a_optimal, float(trace), places=14)
        largest = float(trace) / 2.0 + math.sqrt(
            (after[0][0] - after[1][1]) ** 2 / 4 + after[0][1] ** 2
        )
        self.assertAlmostEqual(found.max_covariance_eigenvalue, largest, places=14)
        spread = after[0][0] + after[1][1] - 2 * after[0][1]
        self.assertAlmostEqual(found.goal_variance, float(spread), places=14)

    def test_points_of_sampling_designs(self) -> None:
        """One point in each cell, and the first eight points of Sobol by hand."""
        design = latin_hypercube(16, 3, seed=4)
        for axis in range(3):
            cells = sorted(math.floor(16.0 * p[axis]) for p in design.points)
            self.assertEqual(cells, list(range(16)))
        # The order of Gray: reversed bits of 0, 1, 3, 2, 6, 7, 5, 4 over 8.
        exact = [0.0, 0.5, 0.75, 0.25, 0.375, 0.875, 0.625, 0.125]
        points = sobol(8, 1, centered=False).points
        for point, value in zip(points, exact, strict=True):
            # The first point is moved off the face of the cube by rounding size.
            self.assertAlmostEqual(point[0], value, places=15)


class QualityTests(unittest.TestCase):
    """Statistics of laboratories, filters and instruments."""

    def test_proficiency_scores_by_hand(self) -> None:
        """A deviation of 0.6 with uncertainties 0.3 and 0.4."""
        found = proficiency_scores(10.6, 0.3, 10.0, 0.4, 0.25, coverage_factor=2.0)
        self.assertAlmostEqual(found.z, 2.4, places=12)
        self.assertAlmostEqual(found.zeta, 1.2, places=12)
        self.assertAlmostEqual(found.e_n, 0.6, places=12)
        shared = proficiency_scores(10.6, 0.3, 10.0, 0.4, 0.25, covariance=0.08)
        self.assertAlmostEqual(shared.zeta, 2.0, places=12)

    def test_interval_of_a_mean_square_with_two_degrees(self) -> None:
        """With two degrees of freedom the chi-square quantile is ``-2 ln(1 - p)``."""
        found = satterthwaite_interval((3.0,), (2.0,), (1.5,), level=0.9)
        self.assertAlmostEqual(found.estimate, 4.5, places=14)
        self.assertAlmostEqual(found.lower, 9.0 / (-2.0 * math.log(0.05)), places=11)
        self.assertAlmostEqual(found.upper, 9.0 / (-2.0 * math.log(0.95)), places=10)

    def test_consistency_of_two_errors(self) -> None:
        """Two statistics of order two: their mean, and tails of four degrees.

        ``P(chi^2 <= x) = 1 - exp(-x / 2) (1 + x / 2)`` for four degrees.
        """
        errors = ((1.0, -0.5), (0.2, 1.5))
        covariances = (((2.0, 0.5), (0.5, 1.0)), ((1.0, 0.0), (0.0, 4.0)))
        exact = []
        for (a, b), ((p, q), (_, r)) in zip(errors, covariances, strict=True):
            exact.append((r * a * a - 2.0 * q * a * b + p * b * b) / (p * r - q * q))
        for test in (nees_test, nis_test):
            found = test(errors, covariances, alpha=0.1)
            self.assertAlmostEqual(found.mean, math.fsum(exact) / 2.0, places=13)
            for bound, tail in ((found.lower, 0.05), (found.upper, 0.95)):
                half = bound  # 2 * bound / 2, for two statistics.
                self.assertAlmostEqual(
                    1.0 - math.exp(-half) * (1.0 + half), tail, places=10
                )

    def test_consensus_without_each_laboratory(self) -> None:
        """The estimator of DerSimonian and Laird on the three that remain."""
        x, u = (1.0, 2.5, 4.0, 3.2), (0.5, 0.25, 1.0, 0.4)
        refits = leave_one_out(consensus_value(x, u))
        self.assertEqual(len(refits), 4)
        for k, fit in enumerate(refits):
            kept = [(a, b) for i, (a, b) in enumerate(zip(x, u, strict=True)) if i != k]
            w = [1.0 / b**2 for _, b in kept]
            mean = math.fsum(
                a * b for a, (b, _) in zip(w, kept, strict=True)
            ) / math.fsum(w)
            q = math.fsum(
                a * (b - mean) ** 2 for a, (b, _) in zip(w, kept, strict=True)
            )
            scale = math.fsum(w) - math.fsum(a * a for a in w) / math.fsum(w)
            tau2 = max(0.0, (q - 2.0) / scale)
            v = [1.0 / (b**2 + tau2) for _, b in kept]
            exact = math.fsum(
                a * b for a, (b, _) in zip(v, kept, strict=True)
            ) / math.fsum(v)
            self.assertAlmostEqual(fit.tau2, tau2, places=12)
            self.assertAlmostEqual(fit.mu, exact, places=12)

    def test_meta_regression_with_a_given_variance(self) -> None:
        """Weighted least squares on one moderator, in exact fractions."""
        y = (Fraction(1), Fraction(3), Fraction(2), Fraction(5))
        v = (Fraction(1, 2), Fraction(1), Fraction(1, 4), Fraction(2))
        z = (0, 1, 2, 4)
        tau2 = Fraction(1, 2)
        w = [1 / (a + tau2) for a in v]
        s0, s1 = sum(w), sum(a * b for a, b in zip(w, z, strict=True))
        s2 = sum(a * b * b for a, b in zip(w, z, strict=True))
        t0 = sum(a * b for a, b in zip(w, y, strict=True))
        t1 = sum(a * b * c for a, b, c in zip(w, y, z, strict=True))
        det = s0 * s2 - s1 * s1
        found = meta_regression(
            [float(a) for a in y],
            [float(a) for a in v],
            [[float(a) for a in z]],
            tau2=float(tau2),
        )
        self.assertAlmostEqual(
            found.coefficients[0], float((s2 * t0 - s1 * t1) / det), places=13
        )
        self.assertAlmostEqual(
            found.coefficients[1], float((s0 * t1 - s1 * t0) / det), places=13
        )
        self.assertAlmostEqual(found.covariance[1][1], float(s0 / det), places=13)
        self.assertAlmostEqual(found.covariance[0][1], float(-s1 / det), places=13)

    def test_sensor_behind_a_heater(self) -> None:
        """Both temperatures by small steps of their differential equations."""
        heat, loss, store, slow = 50.0, 2.0, 400.0, 30.0
        node = sensor = clock = 0.0
        step, largest, at = 0.05, 0.0, 0.0

        def rates(a: float, b: float) -> tuple[float, float]:
            return (heat - loss * a) / store, (a - b) / slow

        for _ in range(8000):
            k1 = rates(node, sensor)
            k2 = rates(node + 0.5 * step * k1[0], sensor + 0.5 * step * k1[1])
            k3 = rates(node + 0.5 * step * k2[0], sensor + 0.5 * step * k2[1])
            k4 = rates(node + step * k3[0], sensor + step * k3[1])
            node += step * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
            sensor += step * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0
            clock += step
            if node - sensor > largest:
                largest, at = node - sensor, clock
        found = heater_step_response(clock, heat, loss, store, slow)
        self.assertAlmostEqual(found.node_rise, node, places=8)
        self.assertAlmostEqual(found.sensor_rise, sensor, places=8)
        time, lag = lag_peak(heat, loss, store, slow)
        self.assertAlmostEqual(time, at, delta=step)
        self.assertAlmostEqual(lag, largest, places=5)

    def test_filter_matrix_by_impulses(self) -> None:
        """Each column is the answer to one impulse, from the recursion."""
        b, a = (0.5, 0.2), (1.0, -0.6, 0.1)
        found = filter_matrix(b, a, 6)
        for j in range(6):
            out: list[float] = []
            for t in range(6):
                value = math.fsum(b[k] * (t - k == j) for k in range(2))
                value -= math.fsum(a[k] * out[t - k] for k in (1, 2) if t - k >= 0)
                out.append(value)
            for t in range(6):
                self.assertAlmostEqual(found[t][j], out[t], places=15)

    def test_calendar_time_with_a_fraction(self) -> None:
        """A time of 2012 after the leap second of June: 35 seconds."""
        calendar = UtcCalendar(datetime.date(2012, 7, 1), 6, 30, 15, 0.25)
        moment = datetime.datetime(2012, 7, 1, 6, 30, 15) - datetime.datetime(
            1900, 1, 1
        )
        self.assertEqual(
            utc_calendar_to_tai(calendar).seconds, moment.total_seconds() + 35.25
        )

    def test_ar1_covariance_entries(self) -> None:
        """``sigma^2 rho^|t - s|`` at uneven times."""
        times = (0.0, 1.0, 2.5, 6.0)
        found = ar1_covariance(4, 0.7, 1.5, times)
        for i, j in itertools.product(range(4), repeat=2):
            exact = 2.25 * 0.7 ** abs(times[i] - times[j])
            self.assertAlmostEqual(found[i][j], exact, places=14)


class InverseTests(unittest.TestCase):
    """Filters, ensembles and regularization."""

    def test_extended_filter_of_a_square(self) -> None:
        """One step with ``x -> x + x^2 / 10`` and the reading ``x^2``, by hand."""
        mean, variance, process, noise, reading = 1.0, 0.5, 0.1, 0.2, 1.6
        model = NonlinearStateSpace(
            lambda x: (x[0] + 0.1 * x[0] ** 2,),
            lambda x: (x[0] ** 2,),
            ((process,),),
            ((noise,),),
            (mean,),
            ((variance,),),
            1,
            1,
            lambda x: ((1.0 + 0.2 * x[0],),),
            lambda x: ((2.0 * x[0],),),
        )
        found = extended_kalman_filter(model, [(reading,)])
        before = 1.1
        spread = 1.2**2 * variance + process
        slope = 2.0 * before
        total = slope**2 * spread + noise
        gain = spread * slope / total
        after = before + gain * (reading - before**2)
        self.assertAlmostEqual(found.filtered[1].mean[0], after, places=12)
        self.assertAlmostEqual(
            found.filtered[1].covariance[0][0], (1.0 - gain * slope) * spread, 12
        )
        law = NormalDist(before**2, math.sqrt(total))
        self.assertAlmostEqual(
            found.log_likelihood_terms[0], math.log(law.pdf(reading)), places=12
        )

    def test_unscented_filter_is_exact_for_lines(self) -> None:
        """For straight lines the sigma points give the exact conditional law."""
        model = NonlinearStateSpace(
            lambda x: (0.8 * x[0] + 0.3,),
            lambda x: (2.0 * x[0] - 1.0,),
            ((0.1,),),
            ((0.2,),),
            (1.0,),
            ((0.5,),),
            1,
            1,
        )
        mean, variance = 1.0, 0.5
        found = unscented_kalman_filter(model, [(1.4,), (0.2,)])
        for k, y in enumerate((1.4, 0.2), start=1):
            mean, variance = 0.8 * mean + 0.3, 0.64 * variance + 0.1
            # The product of two normal densities in the state.
            precision = 1.0 / variance + 4.0 / 0.2
            mean = (mean / variance + 2.0 * (y + 1.0) / 0.2) / precision
            variance = 1.0 / precision
            self.assertAlmostEqual(found.filtered[k].mean[0], mean, places=10)
            self.assertAlmostEqual(
                found.filtered[k].covariance[0][0], variance, places=10
            )

    def test_inflated_ensemble_by_hand(self) -> None:
        """A factor of 9/4 on the covariance moves each member by 3/2 from (2, 1)."""
        found = inflate(Ensemble(((1.0, 3.0), (2.0, 0.0), (3.0, 0.0))), 2.25)
        exact = ((0.5, 4.0), (2.0, -0.5), (3.5, -0.5))
        for member, line in zip(found.members, exact, strict=True):
            for value, entry in zip(member, line, strict=True):
                self.assertAlmostEqual(value, entry, places=14)

    def test_variational_cost_of_a_scalar(self) -> None:
        """Start, two steps of ``x -> x / 2 + 1`` and readings of ``x^2``."""
        cost = four_dimensional_variational_cost(
            (0.0,),
            ((4.0,),),
            ((5.0,), (3.0,)),
            lambda x: (0.5 * x[0] + 1.0,),
            lambda x: (x[0] ** 2,),
            ((0.5,),),
        )
        value = cost((2.0,))  # The state stays at 2, so both readings are 4.
        exact = 0.5 * 2.0**2 / 4.0 + 0.5 * (1.0**2 + 1.0**2) / 0.5
        self.assertAlmostEqual(value, exact, places=13)

    def test_split_keeps_mean_and_covariance(self) -> None:
        """Weights, means and covariances of the parts rebuild the law."""
        mean, covariance = (1.0, -2.0), ((2.0, 0.6), (0.6, 1.0))
        found = split_gaussian(mean, covariance, direction=(1.0, 1.0), components=3)
        weights = found.weights
        self.assertAlmostEqual(math.fsum(weights), 1.0, places=12)
        self.assertGreater(found.means[2][0] - found.means[0][0], 0.1)
        for i in range(2):
            total = math.fsum(
                w * m[i] for w, m in zip(weights, found.means, strict=True)
            )
            self.assertAlmostEqual(total, mean[i], places=12)
            for j in range(2):
                spread = math.fsum(
                    w * (c[i][j] + (m[i] - mean[i]) * (m[j] - mean[j]))
                    for w, m, c in zip(
                        weights, found.means, found.covariances, strict=True
                    )
                )
                self.assertAlmostEqual(spread, covariance[i][j], places=9)

    def test_regularization_of_a_diagonal_operator(self) -> None:
        """Residual, cross-validation and curvature from sums over the axes.

        The estimate has the filter factors ``s^2 / (s^2 + l^2)``, so residual and
        solution norm are sums. The choices are compared with dense searches.
        """
        scales = (3.0, 1.0, 0.3, 0.05, 0.01)
        truth = (1.0, -1.0, 2.0, 1.0, 1.0)
        errors = (0.02, -0.01, 0.06, 0.08, -0.07)
        data = [s * x + e for s, x, e in zip(scales, truth, errors, strict=True)]
        operator = [
            [s if i == j else 0.0 for j in range(5)] for i, s in enumerate(scales)
        ]

        def norms(level: float) -> tuple[float, float, float]:
            keep = [s * s / (s * s + level * level) for s in scales]
            rest = math.fsum(
                ((1.0 - f) * b) ** 2 for f, b in zip(keep, data, strict=True)
            )
            size = math.fsum(
                (f * b / s) ** 2 for f, b, s in zip(keep, data, scales, strict=True)
            )
            return math.sqrt(rest), math.sqrt(size), 5.0 - math.fsum(keep)

        level = discrepancy_principle(
            operator, data, 0.12, safety_factor=1.1
        ).regularization
        self.assertAlmostEqual(norms(level)[0], 0.132, places=9)

        def validation(level: float) -> float:
            rest, _, free = norms(level)
            return (rest / free) ** 2

        choice = generalized_cross_validation(operator, data)
        self.assertFalse(choice.at_boundary)
        found = choice.regularization
        grid = [10.0 ** (-3.0 + 0.002 * i) for i in range(1750)]
        self.assertLessEqual(validation(found), min(map(validation, grid)) + 1e-12)

        def curvature(level: float) -> float:
            h = 1e-3
            p = [
                [math.log(v) for v in norms(level * math.exp(k * h))[:2]]
                for k in (-1, 0, 1)
            ]
            d = [(p[2][i] - p[0][i]) / (2.0 * h) for i in range(2)]
            e = [(p[2][i] - 2.0 * p[1][i] + p[0][i]) / h**2 for i in range(2)]
            return (d[0] * e[1] - e[0] * d[1]) / math.hypot(*d) ** 3

        corner = l_curve(operator, data).regularization
        best = max(map(curvature, grid[::10]))
        self.assertGreaterEqual(curvature(corner), best - 1e-4 * abs(best))

    def test_error_laws_written_out(self) -> None:
        """Normal and Student-t densities with a model variance added."""
        normal = NoiseModel("y", 0.3, None, None, 0.16, None)
        self.assertAlmostEqual(
            normal.log_density(0.7, 0.3),
            math.log(NormalDist(0.0, 0.5).pdf(0.7)),
            places=13,
        )
        student = NoiseModel("y", 0.3, None, 3.0, 0.0, None)
        # The density of t with three degrees: 2 / (pi sqrt(3) (1 + t^2 / 3)^2).
        t = 0.7 / 0.3
        exact = 2.0 / (math.pi * math.sqrt(3.0) * (1.0 + t * t / 3.0) ** 2 * 0.3)
        self.assertAlmostEqual(
            student.log_density(0.7, 0.3), math.log(exact), places=13
        )

    def test_potential_of_degree_two(self) -> None:
        """A zonal harmonic of degree two, and the factor ``3 r^-4`` of its gravity."""
        colatitude, radius = 1.1, 1.2
        zonal = math.sqrt(5.0) * 0.5 * (3.0 * math.cos(colatitude) ** 2 - 1.0)
        found = potential(colatitude, 0.4, radius, (3e-3, 0.0, 0.0, 0.0, 0.0), 2)
        self.assertAlmostEqual(found / (3e-3 * zonal / radius**3), 1.0, places=12)
        self.assertAlmostEqual(attenuation(2, radius) * radius**4, 3.0, places=12)


class NumericTests(unittest.TestCase):
    """Searches, differences and splines."""

    def test_searches_find_known_minima(self) -> None:
        """A valley with its minimum at (1, 1), and the deeper of two wells."""
        found = minimize_nelder_mead(
            lambda x: 20.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2, (-0.5, 0.5)
        )
        self.assertAlmostEqual(found.x[0], 1.0, places=4)
        self.assertAlmostEqual(found.x[1], 1.0, places=4)
        # The slope 4 x^3 - 4 x + 0.3 vanishes in the left well near -1.04.
        low, high = -1.2, -0.9
        for _ in range(60):
            middle = 0.5 * (low + high)
            if 4.0 * middle**3 - 4.0 * middle + 0.3 < 0.0:
                low = middle
            else:
                high = middle
        wells = multi_start(
            lambda x: (x[0] ** 2 - 1.0) ** 2 + 0.3 * x[0],
            ((-2.0, 2.0),),
            starts=8,
            seed=1,
        )
        self.assertAlmostEqual(wells.best.x[0], low, places=5)

    def test_least_squares_with_products_only(self) -> None:
        """Three linear residuals and two unknowns, solved in fractions."""
        rows, right = ((1, 2), (3, -1), (0, 1)), (1, 2, 4)
        gram = [
            [Fraction(sum(r[i] * r[j] for r in rows)) for j in range(2)]
            for i in range(2)
        ]
        load = [
            sum(r[i] * b for r, b in zip(rows, right, strict=True)) for i in range(2)
        ]
        det = gram[0][0] * gram[1][1] - gram[0][1] ** 2
        exact = (
            (gram[1][1] * load[0] - gram[0][1] * load[1]) / det,
            (gram[0][0] * load[1] - gram[0][1] * load[0]) / det,
        )
        found = operator_least_squares(
            lambda x: [
                r[0] * x[0] + r[1] * x[1] - b for r, b in zip(rows, right, strict=True)
            ],
            lambda x, v: [r[0] * v[0] + r[1] * v[1] for r in rows],
            lambda x, w: [
                math.fsum(r[i] * c for r, c in zip(rows, w, strict=True))
                for i in range(2)
            ],
            (0.0, 0.0),
        )
        for value, entry in zip(found.x, exact, strict=True):
            self.assertAlmostEqual(value, float(entry), places=8)

    def test_adjoint_test_reports_both_products(self) -> None:
        """``y'Ax = x'A'y`` worked out by hand for a matrix of two by three."""
        operator = DenseOperator(((1.0, 2.0, 0.0), (0.0, -1.0, 4.0)))
        found = adjoint_test(operator, (1.0, 1.0, 2.0), (3.0, -1.0))
        self.assertEqual((found.forward_inner, found.transpose_inner), (2.0, 2.0))
        self.assertTrue(found.passed)

    def test_checked_jacobian_by_hand(self) -> None:
        """Two functions of two variables with known derivatives."""
        x, y = 0.7, -1.3
        found = checked_central_jacobian(
            lambda v: (math.sin(v[0]) * v[1], math.exp(v[0] * v[1])), (x, y)
        )
        exact = (
            (math.cos(x) * y, math.sin(x)),
            (y * math.exp(x * y), x * math.exp(x * y)),
        )
        for row, line in zip(found.jacobian, exact, strict=True):
            for value, entry in zip(row, line, strict=True):
                self.assertAlmostEqual(value, entry, places=9)

    def test_bsplines_by_the_recursion_in_fractions(self) -> None:
        """Cubic splines on uneven knots, by the recursion of Cox and de Boor."""
        knots = [Fraction(k, 2) for k in (0, 0, 0, 0, 1, 3, 6, 6, 6, 6)]

        def spline(i: int, degree: int, x: Fraction) -> Fraction:
            if degree == 0:
                return Fraction(int(knots[i] <= x < knots[i + 1]))
            total = Fraction(0)
            if knots[i + degree] > knots[i]:
                total += (
                    (x - knots[i])
                    / (knots[i + degree] - knots[i])
                    * spline(i, degree - 1, x)
                )
            if knots[i + degree + 1] > knots[i + 1]:
                left = (knots[i + degree + 1] - x) / (
                    knots[i + degree + 1] - knots[i + 1]
                )
                total += left * spline(i + 1, degree - 1, x)
            return total

        points = [Fraction(k, 16) for k in (0, 5, 8, 17, 24, 47)]
        found = bspline_design_matrix(
            [float(p) for p in points], [float(k) for k in knots]
        )
        for row, x in zip(found, points, strict=True):
            self.assertEqual(len(row), 6)
            for i, value in enumerate(row):
                self.assertAlmostEqual(value, float(spline(i, 3, x)), places=14)


class ProcessTests(unittest.TestCase):
    """Random processes, chains and plotting positions."""

    def test_two_schemes_with_given_increments(self) -> None:
        """``dX = 0.3 X dt + 0.5 X dW`` step by step."""
        rng = random.Random(6)
        steps = [rng.gauss(0.0, math.sqrt(0.1)) for _ in range(10)]
        sde = ScalarSDE(lambda t, x: 0.3 * x, lambda t, x: 0.5 * x, lambda t, x: 0.5)
        plain = better = 2.0
        euler = euler_maruyama(sde, 2.0, 1.0, 10, increments=steps).values
        second = milstein(sde, 2.0, 1.0, 10, increments=steps).values
        for k, dw in enumerate(steps, start=1):
            plain *= 1.0 + 0.03 + 0.5 * dw
            better *= 1.0 + 0.03 + 0.5 * dw + 0.125 * (dw * dw - 0.1)
            self.assertAlmostEqual(euler[k], plain, places=13)
            self.assertAlmostEqual(second[k], better, places=13)

    def test_logarithms_of_a_geometric_path(self) -> None:
        """4000 steps: mean ``(m - s^2 / 2) h`` and variance ``s^2 h``."""
        path = (
            GeometricBrownianMotion(0.4, 0.5)
            .path(8.0, 4000, initial=3.0, seed=2)
            .values
        )
        self.assertEqual(path[0], 3.0)
        moves = [math.log(b / a) for a, b in itertools.pairwise(path)]
        mean = math.fsum(moves) / 4000
        self.assertLess(abs(mean - 0.275 * 0.002), 4.0 * 0.5 * math.sqrt(0.002 / 4000))
        variance = math.fsum((v - mean) ** 2 for v in moves) / 3999
        self.assertAlmostEqual(
            variance / (0.25 * 0.002), 1.0, delta=4.0 * math.sqrt(2.0 / 4000)
        )

    def test_partial_correlations_in_fractions(self) -> None:
        """The recursion of Durbin and Levinson for three coefficients."""
        partial = (Fraction(1, 2), Fraction(-1, 4), Fraction(1, 5))
        phi: list[Fraction] = []
        for r in partial:
            phi = [a - r * b for a, b in zip(phi, reversed(phi), strict=True)] + [r]
        found = pacf_to_coefficients([float(r) for r in partial])
        for value, exact in zip(found, phi, strict=True):
            self.assertAlmostEqual(value, float(exact), places=14)
        back = coefficients_to_pacf([float(a) for a in phi])
        for value, exact in zip(back, partial, strict=True):
            self.assertAlmostEqual(value, float(exact), places=14)

    def test_field_covariance_entries(self) -> None:
        """Three families at the distances of three points of a plane."""
        points = ((0.0, 0.0), (3.0, 4.0), (1.0, 0.0))
        shapes = {
            "squared_exponential": lambda r: math.exp(-0.5 * r * r),
            "exponential": lambda r: math.exp(-r),
            "matern32": lambda r: (
                (1.0 + math.sqrt(3.0) * r) * math.exp(-math.sqrt(3.0) * r)
            ),
        }
        for family, shape in shapes.items():
            found = covariance_matrix(CovarianceKernel(family, 1.7, 2.5), points)
            for i, j in itertools.product(range(3), repeat=2):
                exact = 1.7 * shape(math.dist(points[i], points[j]) / 2.5)
                self.assertAlmostEqual(found[i][j], exact, places=14)

    def test_rank_normalized_rhat_coded_again(self) -> None:
        """The larger of the values for the draws and for their distances."""
        rng = random.Random(3)
        chains = [
            [rng.gauss(0.3 * c, 1.0 + 0.2 * c) for _ in range(50)] for c in range(3)
        ]

        def value(data: Sequence[Sequence[float]]) -> float:
            halves = [half for c in data for half in (c[:25], c[25:])]
            whole = sorted(v for h in halves for v in h)
            size = len(whole)
            # Equal values share the mean of their ranks.
            rank = {v: whole.index(v) + 0.5 * (whole.count(v) + 1) for v in whole}
            scores = [
                [_NORMAL.inv_cdf((rank[v] - 0.375) / (size + 0.25)) for v in h]
                for h in halves
            ]
            means = [math.fsum(s) / 25 for s in scores]
            inside = math.fsum(
                math.fsum((v - m) ** 2 for v in s) / 24
                for s, m in zip(scores, means, strict=True)
            ) / len(scores)
            centre = math.fsum(means) / len(means)
            between = math.fsum((m - centre) ** 2 for m in means) / (len(means) - 1)
            return math.sqrt(24.0 / 25.0 + between / inside)

        flat = sorted(v for c in chains for v in c)
        median = 0.5 * (flat[74] + flat[75])
        folded = [[abs(v - median) for v in c] for c in chains]
        exact = max(value(chains), value(folded))
        self.assertAlmostEqual(rank_normalized_rhat(chains), exact, places=12)

    def test_plotting_positions_and_transforms_of_a_uniform_law(self) -> None:
        """Quantiles at ``(i - 1/2) / n``, and probabilities of observations."""
        law = Uniform(0.0, 8.0)
        found = qq_points((7.0, 1.0, 2.5, 6.0), law)
        self.assertEqual(tuple(found), ((1.0, 1.0), (3.0, 2.5), (5.0, 6.0), (7.0, 7.0)))
        self.assertEqual(pit_values((law, Uniform(0.0, 2.0)), (2.0, 0.5)), (0.25, 0.25))


class BoundTests(unittest.TestCase):
    """Intervals, boxes of laws and kernels."""

    def test_exponential_of_an_interval_with_fifty_digits(self) -> None:
        """The exact values lie inside, and the ends are close to them."""
        with decimal.localcontext() as context:
            context.prec = 50
            for x in (-30.0, 0.1, 5.5):
                exact = decimal.Decimal(x).exp()
                found = interval_exp(x)
                self.assertLess(decimal.Decimal(found.lo), exact)
                self.assertGreater(decimal.Decimal(found.hi), exact)
                self.assertLess(found.hi / found.lo - 1.0, 1e-13)

    def test_boxes_by_hand(self) -> None:
        """The box of ``-X``, and four cells joined to two with outer ends."""
        box = PBox((1.0, 2.0, 4.0, 5.0), (1.5, 3.0, 4.5, 9.0))
        turned = pbox_negate(box)
        self.assertEqual(turned.lower, (-9.0, -4.5, -3.0, -1.5))
        self.assertEqual(turned.upper, (-5.0, -4.0, -2.0, -1.0))
        joined = pbox_condense(box, 2)
        self.assertEqual((joined.lower, joined.upper), ((1.0, 4.0), (3.0, 9.0)))

    def test_kernel_slopes_in_the_logarithms(self) -> None:
        """Three kernels written out, and their slopes by differences."""

        def periodic(t: Sequence[float], r: float) -> float:
            v, ell, period = map(math.exp, t)
            return v * math.exp(-2.0 * math.sin(math.pi * r / period) ** 2 / ell**2)

        def rational(t: Sequence[float], r: float) -> float:
            v, ell, alpha = map(math.exp, t)
            return v * (1.0 + r * r / (2.0 * alpha * ell**2)) ** -alpha

        for kernel, f, theta in (
            (PeriodicKernel, periodic, (0.2, -0.3, 1.1)),
            (RationalQuadraticKernel, rational, (0.2, -0.3, 0.4)),
        ):
            built = kernel(*map(math.exp, theta))
            for r in (0.4, 2.3):
                self.assertAlmostEqual(
                    built.evaluate((1.0,), (1.0 + r,)), f(theta, r), places=14
                )
                for i, slope in enumerate(built.gradient((1.0,), (1.0 + r,))):
                    up = [v + 1e-5 * (k == i) for k, v in enumerate(theta)]
                    down = [v - 1e-5 * (k == i) for k, v in enumerate(theta)]
                    self.assertAlmostEqual(
                        slope, (f(up, r) - f(down, r)) / 2e-5, places=8
                    )
        line = LinearKernel(0.7, 0.2)
        # 0.7 + 0.2 x'y, each part its own slope in the logarithm.
        self.assertEqual(line.gradient((1.0, 2.0), (3.0, 0.5)), (0.7, 0.2 * 4.0))


if __name__ == "__main__":
    unittest.main()
