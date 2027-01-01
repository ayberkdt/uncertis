"""Functions of measurement and design, each against a reference written out here.

Their contracts cited only tests of error messages or stored values. The
references are exact fractions, closed forms, counting, the chain rule for the
density of a data set, and quadrature with its own rule (ADR-0768).
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable
from fractions import Fraction

from uncertis.core.timescales import TimeScale, TimeStamp
from uncertis.measurement import NTP_EPOCH
from uncertis.measurement.calibration.calibration_eiv import polynomial_model
from uncertis.measurement.calibration.calibration_eiv_variances import (
    EivReplicateState,
    EivVariancePrior,
    eiv_replicate_log_joint,
)
from uncertis.measurement.calibration.calibration_gain_eiv import eiv_gain_fit
from uncertis.measurement.calibration.calibration_models import (
    boxplot_rule,
    proportional_eiv_fit,
)
from uncertis.measurement.calibration.calibration_structural import (
    EivPrior,
    EivState,
    eiv_log_joint,
)
from uncertis.measurement.comparison.consensus_correlated import (
    group_effect_covariance,
)
from uncertis.measurement.comparison.reliability import cronbach_alpha
from uncertis.measurement.data.interpretation import (
    least_squares_fit,
    prior_from_reduction_range,
    simex_extrapolate,
)
from uncertis.measurement.design.blocking.incomplete_blocks import affine_plane_bibd
from uncertis.measurement.design.blocking.mixture_crossover import (
    graeco_latin_direct_product,
    graeco_latin_pair,
)
from uncertis.measurement.design.blocking.partially_balanced_blocks import (
    ibd_concurrence_matrix,
)
from uncertis.measurement.design.blocking.three_class_blocks import (
    check_three_class,
    cubic_product_design,
    rectangular_product_design,
    rectangular_scheme,
)
from uncertis.measurement.design.information.covariance import ParameterGaussianModel
from uncertis.measurement.design.metrology.budgeted_sequential import (
    linear_gaussian_posterior_update,
)
from uncertis.measurement.design.metrology.gain import shared_offset_information_limit
from uncertis.measurement.design.metrology.joint_calibration import (
    SharedNuisanceModel,
    evaluate_design_value,
)
from uncertis.measurement.design.power.sample_size import (
    effective_sample_size,
    exact_binomial_power,
)
from uncertis.measurement.design.sequential.wald import (
    binomial_sequential_plan,
    normal_sequential_plan,
)
from uncertis.measurement.estimation.augmented_smoother import augmented_transform
from uncertis.measurement.frames.earth_time import (
    BulletinAPrediction,
    bulletin_a_ut1_minus_utc,
    julian_centuries_tt,
)
from uncertis.measurement.inference.posterior_sensitivity import perturbed_moments
from uncertis.measurement.quality_control.monitor_two_sided_ar1 import (
    cusum_markov_lattice_arl,
)
from uncertis.measurement.quality_control.msa import (
    NestedReading,
    gauge_biases,
    one_way_components,
)
from uncertis.measurement.quality_control.msa_intervals import (
    check_standard_monitor,
    phase_one_check_standard,
)
from uncertis.measurement.quality_control.msa_nested_destructive import share_interval
from uncertis.measurement.signal.noise_models import (
    jitter_variance_first_order,
    sample_with_jitter,
)
from uncertis.measurement.signal.signal import continuous_first_order_step


def normal_cdf(x: float) -> float:
    """Return the standard normal distribution function."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def normal_log_pdf(x: float, mean: float, variance: float) -> float:
    """Return the logarithm of a normal density."""
    return -0.5 * (math.log(2.0 * math.pi * variance) + (x - mean) ** 2 / variance)


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


class CalibrationTests(unittest.TestCase):
    """Calibration lines and their densities."""

    def test_polynomial_model_with_fractions(self) -> None:
        """Value and both derivatives of a cubic at an exact point."""
        model = polynomial_model(3)
        beta, x = (1.5, -2.0, 0.25, 4.0), 0.75
        exact = [Fraction(b) for b in beta]
        at = Fraction(x)
        value = sum(b * at**j for j, b in enumerate(exact))
        slope = sum(j * b * at ** (j - 1) for j, b in enumerate(exact) if j)
        self.assertEqual(Fraction(model.value(x, beta)), value)
        assert model.d_dx is not None and model.d_dbeta is not None
        self.assertEqual(Fraction(model.d_dx(x, beta)), slope)
        self.assertEqual(
            [Fraction(v) for v in model.d_dbeta(x, beta)], [at**j for j in range(4)]
        )

    def test_gain_fit_is_the_line_of_deming(self) -> None:
        """One channel and equal errors: the slope solves a quadratic."""
        x = (0.1, 1.2, 1.9, 3.2, 4.1, 4.8)
        y = (0.4, 2.1, 4.3, 6.0, 8.4, 9.3)
        ratio, n = 0.5, len(x)  # variance of y over variance of x
        mx, my = math.fsum(x) / n, math.fsum(y) / n
        sxx = math.fsum((a - mx) ** 2 for a in x)
        syy = math.fsum((b - my) ** 2 for b in y)
        sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
        half = syy - ratio * sxx
        slope = (half + math.hypot(half, 2.0 * math.sqrt(ratio) * sxy)) / (2.0 * sxy)
        fit = eiv_gain_fit(x, y, 0.04, [[0.02]])
        self.assertTrue(fit.converged)
        self.assertAlmostEqual(fit.gain[0][0], slope, places=10)
        self.assertAlmostEqual(fit.offset[0], my - slope * mx, places=10)

    def test_proportional_fit_by_a_search(self) -> None:
        """The slope at which the profiled sum of squares is smallest."""
        x, ux = (1.0, 2.2, 2.9, 4.1), (0.05, 0.08, 0.06, 0.1)
        r, ur = (0.5, 1.0, 1.52, 2.0), (0.02, 0.01, 0.03, 0.02)

        def total(beta: float) -> float:
            return math.fsum(
                (a - beta * b) ** 2 / (s * s + beta * beta * t * t)
                for a, s, b, t in zip(x, ux, r, ur, strict=True)
            )

        low, high = 1.5, 2.5
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(90):
            left, right = high - ratio * (high - low), low + ratio * (high - low)
            if total(left) < total(right):
                high = right
            else:
                low = left
        best = 0.5 * (low + high)
        fit = proportional_eiv_fit(x, ux, r, ur)
        self.assertAlmostEqual(fit.slope, best, places=7)
        bend = (total(best + 1e-3) - 2.0 * total(best) + total(best - 1e-3)) / 1e-6
        self.assertAlmostEqual(fit.u_slope, math.sqrt(2.0 / bend), places=5)

    def test_boxplot_rule(self) -> None:
        """Quartiles 2.75 and 6.25: the whiskers end at -2.5 and 11.5."""
        data = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 14.0)
        kept, removed = boxplot_rule(data)
        self.assertEqual((kept, removed), (data[:-1], (14.0,)))
        self.assertEqual(boxplot_rule((*data[:-1], 11.5))[1], ())

    def test_log_joint_densities_by_the_chain_rule(self) -> None:
        """Differences against sums of normal and inverse gamma densities."""
        prior = EivPrior(2.0, 3.0, 1.0, 5.0, 2.5, 1.5, slope_mean=1.0)

        def inverse_gamma(v: float, shape: float, scale: float) -> float:
            return -(shape + 1.0) * math.log(v) - scale / v

        def line(state: EivState | EivReplicateState) -> float:
            found = normal_log_pdf(state.slope, 1.0, 4.0)
            found += normal_log_pdf(state.intercept, prior.intercept_mean, 9.0)
            found += normal_log_pdf(state.mean_true, 1.0, 25.0)
            found += inverse_gamma(state.variance_true, 2.5, 1.5)
            for xi in state.xi:
                found += normal_log_pdf(xi, state.mean_true, state.variance_true)
            return found

        x, z, ux, uz = (1.0, 2.1, 3.2), (2.2, 4.1, 6.3), 0.2, (0.1, 0.2, 0.3)

        def single(state: EivState) -> float:
            total = line(state)
            for xi, a, b, s in zip(state.xi, x, z, uz, strict=True):
                total += normal_log_pdf(a, xi, ux**2)
                total += normal_log_pdf(b, state.slope * xi + state.intercept, s**2)
            return total

        one = EivState((1.1, 2.0, 3.0), 2.0, 0.1, 2.0, 1.0)
        two = EivState((0.9, 2.2, 3.3), 1.9, -0.2, 2.4, 0.6)
        change = eiv_log_joint(x, z, ux, uz, two, prior)
        change -= eiv_log_joint(x, z, ux, uz, one, prior)
        self.assertAlmostEqual(change, single(two) - single(one), places=11)

        xs, zs = ((1.0, 1.2), (2.1,), (3.2, 3.1)), ((2.2,), (4.1, 4.4), (6.3, 6.0))

        def repeated(state: EivReplicateState) -> float:
            total = line(state) + inverse_gamma(state.variance_x, 3.0, 0.2)
            total += inverse_gamma(state.variance_z, 4.0, 0.3)
            for xi, first, second in zip(state.xi, xs, zs, strict=True):
                mean = state.slope * xi + state.intercept
                total += sum(normal_log_pdf(v, xi, state.variance_x) for v in first)
                total += sum(normal_log_pdf(v, mean, state.variance_z) for v in second)
            return total

        wide = EivVariancePrior(prior, 3.0, 0.2, 4.0, 0.3)
        first = EivReplicateState((1.1, 2.0, 3.0), 2.0, 0.1, 2.0, 1.0, 0.04, 0.05)
        last = EivReplicateState((0.9, 2.2, 3.3), 1.9, -0.2, 2.4, 0.6, 0.09, 0.02)
        change = eiv_replicate_log_joint(xs, zs, last, wide)
        change -= eiv_replicate_log_joint(xs, zs, first, wide)
        self.assertAlmostEqual(change, repeated(last) - repeated(first), places=10)


class ComparisonTests(unittest.TestCase):
    """Laboratories, questionnaires and fitted lines."""

    def test_group_effect_covariance(self) -> None:
        """Entries by hand for two groups of laboratories."""
        found = group_effect_covariance(("a", "b", "a"), 0.5, 4.0, (1.0, 2.0, 3.0))
        self.assertEqual(found, ((5.0, 0.0, 2.0), (0.0, 6.0, 0.0), (2.0, 0.0, 7.0)))

    def test_cronbach_alpha_with_fractions(self) -> None:
        """Two items: ``alpha = 4 cov / var(sum)``."""
        rows = ((2, 3), (4, 4), (5, 7), (1, 2), (3, 5))
        n = len(rows)
        mean = [Fraction(sum(r[i] for r in rows), n) for i in range(2)]
        side = sum((r[0] - mean[0]) * (r[1] - mean[1]) for r in rows)
        total = sum((r[0] + r[1] - mean[0] - mean[1]) ** 2 for r in rows)
        self.assertAlmostEqual(cronbach_alpha(rows), float(4 * side / total), 14)

    def test_least_squares_fit_of_a_line(self) -> None:
        """Slope, intercept and their errors by the formulas of a line."""
        x, y = (0.0, 1.0, 2.0, 4.0, 5.0), (1.1, 2.9, 5.2, 8.8, 11.1)
        n, mx, my = 5, 2.4, math.fsum(y) / 5.0
        sxx = math.fsum((a - mx) ** 2 for a in x)
        slope = math.fsum((a - mx) * b for a, b in zip(x, y, strict=True)) / sxx
        level = my - slope * mx
        rss = math.fsum((b - level - slope * a) ** 2 for a, b in zip(x, y, strict=True))
        sd = math.sqrt(rss / (n - 2))
        errors = (sd * math.sqrt(1.0 / n + mx**2 / sxx), sd / math.sqrt(sxx))
        for method in ("qr", "svd", "normal"):
            fit = least_squares_fit([(1.0, a) for a in x], y, method=method)  # type: ignore[arg-type]
            self.assertAlmostEqual(fit.coefficients[0], level, places=12)
            self.assertAlmostEqual(fit.coefficients[1], slope, places=12)
            self.assertAlmostEqual(fit.residual_sd, sd, places=12)
            for value, exact in zip(fit.standard_errors, errors, strict=True):
                self.assertAlmostEqual(value, exact, places=12)
            total = math.fsum((b - my) ** 2 for b in y)
            self.assertAlmostEqual(fit.r_squared, 1.0 - rss / total, places=12)

    def test_prior_from_reduction_range(self) -> None:
        """The prior puts 2.5 % beyond each end of the range."""
        mean, sd = prior_from_reduction_range(0.1, 0.4)
        self.assertAlmostEqual(normal_cdf((math.log(0.6) - mean) / sd), 0.025, 12)
        self.assertAlmostEqual(normal_cdf((mean - math.log(0.9)) / sd), 0.025, 12)

    def test_simex_extrapolate_through_three_points(self) -> None:
        """A parabola through three points, by Lagrange with fractions."""
        points = ((0.0, 2.0), (0.5, 1.5), (2.0, 0.75))
        exact = Fraction(0)
        for i, (a, value) in enumerate(points):
            term = Fraction(value)
            for j, (b, _) in enumerate(points):
                if i != j:
                    term *= (Fraction(-1) - Fraction(b)) / (Fraction(a) - Fraction(b))
            exact += term
        found = simex_extrapolate(*zip(*points, strict=True))
        self.assertAlmostEqual(found, float(exact), places=12)


class DesignTests(unittest.TestCase):
    """Blocks, squares and plans by counting, and values of information."""

    def test_affine_plane_by_counting(self) -> None:
        """Every pair of the 25 points lies on exactly one of the 30 lines."""
        design = affine_plane_bibd(5)
        seen = [frozenset(line) for line in design.blocks]
        self.assertEqual((len(seen), {len(line) for line in seen}), (30, {5}))
        for a, b in itertools.combinations(range(25), 2):
            self.assertEqual(sum(a in line and b in line for line in seen), 1)

    def test_graeco_latin_direct_product_by_counting(self) -> None:
        """Order 12: rows and columns are permutations, and no pair repeats."""
        first, second = graeco_latin_direct_product(
            graeco_latin_pair(3), graeco_latin_pair(4)
        )
        full = set(range(12))
        for square in (first, second):
            for k in range(12):
                self.assertEqual(set(square[k]), full)
                self.assertEqual({row[k] for row in square}, full)
        pairs = {(first[r][c], second[r][c]) for r in full for c in full}
        self.assertEqual(len(pairs), 144)

    def test_ibd_concurrence_matrix(self) -> None:
        """Counts by hand for three blocks of four treatments."""
        found = ibd_concurrence_matrix(
            (("a", "b"), ("a", "b", "c"), ("c", "d")), ("a", "b", "c", "d")
        )
        self.assertEqual(
            found, ((2, 2, 1, 0), (2, 2, 1, 0), (1, 1, 2, 1), (0, 0, 1, 1))
        )

    def test_three_class_designs_by_counting(self) -> None:
        """Concurrences of a rectangle and of a cube, class by class."""
        rows = tuple(itertools.combinations(range(3), 2))
        columns = tuple(itertools.combinations(range(4), 2))
        design = rectangular_product_design(rows, 3, columns, 4)
        blocks = [frozenset(b) for b in design.blocks]
        self.assertEqual(len(blocks), len(rows) * len(columns))
        found: dict[tuple[bool, bool], set[int]] = {}
        for a, b in itertools.combinations(range(12), 2):
            key = (a // 4 == b // 4, a % 4 == b % 4)
            found.setdefault(key, set()).add(sum({a, b} <= c for c in blocks))
        # A pair of rows is in one block of two, and a row in two of three.
        self.assertEqual(
            found, {(True, False): {2}, (False, True): {3}, (False, False): {1}}
        )
        check = check_three_class(design.blocks, rectangular_scheme(3, 4))
        self.assertTrue(check.is_partially_balanced)
        assert check.parameters is not None
        self.assertEqual(sorted(check.parameters.lambdas), [1, 2, 3])
        broken = [*design.blocks[:-1], design.blocks[0]]
        self.assertFalse(
            check_three_class(broken, rectangular_scheme(3, 4)).is_partially_balanced
        )
        cube = cubic_product_design(rows, 3)
        blocks = [frozenset(b) for b in cube.blocks]
        counts: dict[int, set[int]] = {}
        for a, b in itertools.combinations(range(27), 2):
            digits = zip(
                (a // 9, a // 3 % 3, a % 3), (b // 9, b // 3 % 3, b % 3), strict=True
            )
            apart = sum(p != q for p, q in digits)
            counts.setdefault(apart, set()).add(sum({a, b} <= c for c in blocks))
        self.assertEqual(counts, {1: {4}, 2: {2}, 3: {1}})

    def test_gaussian_log_likelihood_of_two_readings(self) -> None:
        """A joint normal density of order two, by hand."""
        model = ParameterGaussianModel(
            lambda t: (t[0], 2.0 * t[0]),
            lambda t: ((2.0, 0.5), (0.5, 1.0 + t[0] ** 2)),
            1,
        )
        theta, data = 0.7, (1.0, 0.9)
        r = (data[0] - theta, data[1] - 2.0 * theta)
        a, b, c = 2.0, 1.0 + theta**2, 0.5
        determinant = a * b - c * c
        square = (b * r[0] ** 2 - 2.0 * c * r[0] * r[1] + a * r[1] ** 2) / determinant
        exact = -0.5 * (2.0 * math.log(2.0 * math.pi) + math.log(determinant) + square)
        self.assertAlmostEqual(model.log_likelihood((theta,), data), exact, places=13)

    def test_linear_gaussian_posterior_update_with_fractions(self) -> None:
        """Precisions add: the information form, solved exactly."""
        f = Fraction
        mean, cov = (f(1), f(-2)), ((f(4), f(1)), (f(1), f(2)))
        row, noise, reading = (f(1), f(3)), f(1, 2), f(5)
        determinant = cov[0][0] * cov[1][1] - cov[0][1] ** 2
        precision = [
            [cov[1][1] / determinant, -cov[0][1] / determinant],
            [-cov[0][1] / determinant, cov[0][0] / determinant],
        ]
        right = [sum(precision[i][j] * mean[j] for j in range(2)) for i in range(2)]
        for i in range(2):
            right[i] += row[i] * reading / noise
            for j in range(2):
                precision[i][j] += row[i] * row[j] / noise
        size = precision[0][0] * precision[1][1] - precision[0][1] ** 2
        after = (
            (precision[1][1] / size, -precision[0][1] / size),
            (-precision[0][1] / size, precision[0][0] / size),
        )
        centre = [sum(after[i][j] * right[j] for j in range(2)) for i in range(2)]
        found, spread = linear_gaussian_posterior_update(
            tuple(map(float, mean)),
            tuple(tuple(map(float, r)) for r in cov),
            tuple(map(float, row)),
            float(noise),
            float(reading),
        )
        for i in range(2):
            self.assertAlmostEqual(found[i], float(centre[i]), places=13)
            for j in range(2):
                self.assertAlmostEqual(spread[i][j], float(after[i][j]), places=13)

    def test_value_of_repeats_and_calibrations(self) -> None:
        """The value of information by quadrature over the posterior mean."""
        v, r, s, c = 2.0, 1.0, 0.5, 0.3
        model = SharedNuisanceModel(v, r, s, c)
        repeats, calibrations, prior, limit = 4, 2, 0.4, 0.1
        offset = 1.0 / (1.0 / s + calibrations / c)
        effective = r / repeats + offset
        move = v / math.sqrt(v + effective)

        def payoff(z: float) -> float:
            density = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            return density * max(prior + move * z - limit, 0.0)

        kink = (limit - prior) / move
        value = simpson(payoff, kink, 10.0, 2000) - max(prior - limit, 0.0)
        found = evaluate_design_value(
            model,
            prior,
            repeats,
            calibrations,
            break_even=limit,
            cost_per_repeat=0.01,
            cost_per_calibration=0.02,
        )
        self.assertAlmostEqual(found.effective_variance, effective, places=13)
        self.assertAlmostEqual(found.evsi, value, places=10)
        self.assertAlmostEqual(found.net_value, value - 0.08, places=10)
        self.assertAlmostEqual(
            found.information_gain, 0.5 * math.log(1.0 + v / effective), places=13
        )
        # Without calibrations and with endless repeats only the offset is left.
        self.assertAlmostEqual(
            shared_offset_information_limit(v, s), 0.5 * math.log(5.0), places=14
        )

    def test_effective_sample_size_from_the_variance_of_a_mean(self) -> None:
        """``1 / n_eff`` is the mean of all correlations of the sample."""
        clusters, size, rho = 6, 5, 0.2
        n = clusters * size
        total = sum(
            1.0 if i == j else rho if i // size == j // size else 0.0
            for i in range(n)
            for j in range(n)
        )
        found = effective_sample_size(n, size, rho)
        self.assertAlmostEqual(found, n * n / total, places=12)

    def test_exact_binomial_power_with_fractions(self) -> None:
        """Sums of binomial terms, and the share at the critical count."""
        n, p0, p1, alpha = 12, Fraction(1, 4), Fraction(3, 4), Fraction(1, 20)

        def term(k: int, p: Fraction) -> Fraction:
            return math.comb(n, k) * p**k * (1 - p) ** (n - k)

        def tail(c: int, p: Fraction) -> Fraction:
            return sum((term(k, p) for k in range(c, n + 1)), Fraction(0))

        c = next(c for c in range(n + 2) if tail(c, p0) <= alpha)
        exact = tail(c, p1)
        self.assertAlmostEqual(
            exact_binomial_power(n, 0.25, 0.75), float(exact), places=13
        )
        share = (alpha - tail(c, p0)) / term(c - 1, p0)
        exact += share * term(c - 1, p1)
        self.assertAlmostEqual(
            exact_binomial_power(n, 0.25, 0.75, randomized=True), float(exact), 13
        )

    def test_sequential_plans_by_the_likelihood_ratio(self) -> None:
        """On both lines the log-likelihood ratio equals the limits of Wald."""
        p1, p2, alpha, beta = 0.01, 0.1, 0.05, 0.1
        plan = binomial_sequential_plan(p1, p2, alpha, beta)
        upper, lower = math.log((1.0 - beta) / alpha), math.log(beta / (1.0 - alpha))
        for n in (10.0, 75.0):
            for count, limit in (
                (plan.s * n + plan.h2, upper),
                (plan.s * n - plan.h1, lower),
            ):
                ratio = count * math.log(p2 / p1)
                ratio += (n - count) * math.log((1.0 - p2) / (1.0 - p1))
                self.assertAlmostEqual(ratio, limit, places=12)
        normal = normal_sequential_plan(0.0, 1.0, 2.0, alpha, beta)
        self.assertAlmostEqual(normal.log_upper, upper, places=14)
        self.assertAlmostEqual(normal.log_lower, lower, places=14)


class EstimationTests(unittest.TestCase):
    """Moments, clocks and weights."""

    def test_augmented_transform(self) -> None:
        """Exact moments of a linear map, and the mean of a square."""
        p, q = ((2.0, 0.3), (0.3, 1.0)), ((0.5,),)
        mean, spread, cross = augmented_transform(
            lambda x, z: (x[0] - 2.0 * x[1] + 3.0 * z[0],), (1.0, 0.5), p, q
        )
        self.assertAlmostEqual(mean[0], 0.0, places=13)
        self.assertAlmostEqual(spread[0][0], 2.0 - 1.2 + 4.0 + 4.5, places=12)
        self.assertAlmostEqual(cross[0][0], 2.0 - 0.6, places=12)
        self.assertAlmostEqual(cross[1][0], 0.3 - 2.0, places=12)
        mean, _, _ = augmented_transform(
            lambda x, z: (x[0] ** 2 + z[0],), (1.0, 0.5), p, q
        )
        self.assertAlmostEqual(mean[0], 3.0, places=12)

    def test_julian_centuries_tt(self) -> None:
        """J2000.0 is 36525 days and 12 hours after 1 January 1900."""
        days = 36524 + 0.5  # 1900 is no leap year: 100 * 365 + 24
        stamp = TimeStamp(days * 86400.0, TimeScale.TT, NTP_EPOCH)
        self.assertEqual(julian_centuries_tt(stamp), 0.0)
        later = TimeStamp((days + 36525.0) * 86400.0, TimeScale.TT, NTP_EPOCH)
        self.assertEqual(julian_centuries_tt(later), 1.0)

    def test_bulletin_a_formula(self) -> None:
        """The line minus the seasonal terms of UT2, coded from the bulletin."""
        line = BulletinAPrediction(0.05, -0.0007, 61000.0)
        for day in (61010.0, 61234.5):
            turn = 2.0 * math.pi * (2000.0 + (day - 51544.03) / 365.2422)
            season = 0.022 * math.sin(turn) - 0.012 * math.cos(turn)
            season += -0.006 * math.sin(2.0 * turn) + 0.007 * math.cos(2.0 * turn)
            exact = 0.05 - 0.0007 * (day - 61000.0) - season
            # The bulletin rounds the epoch of the year to 0.01 days.
            self.assertAlmostEqual(
                bulletin_a_ut1_minus_utc(day, line), exact, delta=3e-6
            )

    def test_perturbed_moments_by_hand(self) -> None:
        """Weights 1, 2 and 1 on three points."""
        found = perturbed_moments((0.0, 1.0, 4.0), (1.0, 2.0, 1.0))
        self.assertAlmostEqual(found.mean[0], 1.5, places=14)
        self.assertAlmostEqual(found.covariance[0][0], 2.25, places=14)
        self.assertAlmostEqual(found.ess, 16.0 / 6.0, places=13)

    def test_jitter_on_a_line(self) -> None:
        """On a line the sample error is the slope times the timing error."""
        slope, sigma, count = 3.0, 0.02, 20_000
        times = [0.1 * i for i in range(count)]
        found = sample_with_jitter(
            lambda t: slope * t, times, sigma, random.Random(8), offset=1.0, scale=2.0
        )
        errors = [
            v - slope * (1.0 + 2.0 * t) for v, t in zip(found, times, strict=True)
        ]
        variance = math.fsum(e * e for e in errors) / count
        exact = jitter_variance_first_order(slope, sigma)
        self.assertAlmostEqual(exact, 0.0036, places=16)
        self.assertLess(abs(variance / exact - 1.0), 4.0 * math.sqrt(2.0 / count))

    def test_first_order_step_solves_its_equation(self) -> None:
        """``tau y' + y = level`` with a start at rest."""
        tau, level = 0.4, 2.5
        self.assertEqual(continuous_first_order_step(0.0, tau, level), 0.0)
        for t in (0.1, 0.9):
            ends = [
                continuous_first_order_step(t + h, tau, level) for h in (1e-5, -1e-5)
            ]
            value = continuous_first_order_step(t, tau, level)
            self.assertAlmostEqual(
                tau * (ends[0] - ends[1]) / 2e-5 + value, level, places=8
            )


class QualityTests(unittest.TestCase):
    """Gauges, charts and run lengths."""

    def test_gauge_biases_by_hand(self) -> None:
        """The gauge against the mean of both, for two items."""
        readings = [
            NestedReading(1, item, gauge, value, 0.1)
            for item, gauge, value in (
                ("a", "x", 10.0),
                ("a", "y", 11.0),
                ("b", "x", 20.0),
                ("b", "x", 22.0),
                ("b", "y", 20.0),
            )
        ]
        found = gauge_biases(readings, "x")
        self.assertEqual(found, {("a", 1): -0.5, ("b", 1): 0.5})

    def test_one_way_components_with_fractions(self) -> None:
        """Mean squares and components of three groups of three."""
        groups = ((1, 2, 3), (4, 6, 5), (9, 7, 11))
        means = [Fraction(sum(g), 3) for g in groups]
        grand = sum(means) / 3
        between = 3 * sum((m - grand) ** 2 for m in means) / 2
        within = sum(
            (v - m) ** 2 for g, m in zip(groups, means, strict=True) for v in g
        )
        within = within / 6
        found = one_way_components(groups)
        self.assertAlmostEqual(found.between_mean_square, float(between), places=12)
        self.assertAlmostEqual(found.within_mean_square, float(within), places=12)
        self.assertAlmostEqual(
            found.between_variance, float((between - within) / 3), places=12
        )
        self.assertAlmostEqual(found.f_statistic, float(between / within), places=12)

    def test_check_standard_monitor_by_its_recursions(self) -> None:
        """Both charts step by step on standardized readings."""
        baseline = [10.1, 9.8, 10.0, 10.3, 9.9, 10.2, 9.7, 10.0, 10.1, 9.9]
        limits = phase_one_check_standard(baseline)
        later = [10.2, 10.5, 10.4, 10.6, 10.5, 10.7]
        z = [(v - limits.center) / limits.sigma_hat for v in later]
        weight, width, level = 0.3, 2.7, 0.0
        trace = check_standard_monitor(
            limits, later, chart="ewma", smoothing=weight, width=width
        )
        bound = width * math.sqrt(weight / (2.0 - weight))
        signals = []
        for i, value in enumerate(z):
            level = weight * value + (1.0 - weight) * level
            self.assertAlmostEqual(trace.statistic[i], level, places=11)
            signals += [i] if abs(level) > bound else []
        self.assertAlmostEqual(trace.limit, bound, places=12)
        self.assertEqual(trace.signals, tuple(signals))
        self.assertTrue(signals)
        trace = check_standard_monitor(limits, later, chart="cusum", k=0.5, h=4.0)
        upper = lower = 0.0
        for i, value in enumerate(z):
            upper = max(0.0, upper + value - 0.5)
            lower = max(0.0, lower - value - 0.5)
            self.assertAlmostEqual(trace.statistic[i], upper, places=11)
            self.assertAlmostEqual(trace.lower_statistic[i], lower, places=11)

    def test_share_interval_with_many_degrees_of_freedom(self) -> None:
        """With endless degrees of freedom the ends solve a quadratic."""
        squares, dof, top, bottom = (3.0, 2.0), 1.0e7, (1.0, 0.0), (1.0, 1.0)
        found = share_interval(squares, (dof, dof), top, bottom)
        # ((1 - t) 3 - 2 t)^2 = z^2 (2 / dof) ((1 - t)^2 9 + 4 t^2).
        w = 1.959963984540054**2 * 2.0 / dof
        a, b, c = 25.0 - 13.0 * w, -30.0 + 18.0 * w, 9.0 - 9.0 * w
        root = math.sqrt(b * b - 4.0 * a * c)
        self.assertAlmostEqual(found.estimate, 0.6, places=14)
        self.assertAlmostEqual(found.lower, (-b - root) / (2.0 * a), places=9)
        self.assertAlmostEqual(found.upper, (-b + root) / (2.0 * a), places=9)

    def test_markov_lattice_run_length_with_fractions(self) -> None:
        """A chain of two values and a chart that signals at two."""
        half, stay = Fraction(1, 2), Fraction(3, 4)
        found = cusum_markov_lattice_arl(
            (1, -1),
            (half, half),
            ((stay, 1 - stay), (1 - stay, stay)),
            0,
            2,
            side="upper",
        )
        # The states are (sum, last value): with a = (1, +), b = (0, -) and
        # c = (1, -) unreachable for h = 2, a run ends from a with a second rise.
        # E_a = 1 + E_b / 4 and E_b = 1 + E_a / 4 + 3 E_b / 4.
        e_a = Fraction(8, 3)
        e_b = Fraction(20, 3)
        self.assertEqual(e_a, 1 + e_b / 4)
        self.assertEqual(e_b, 1 + e_a / 4 + 3 * e_b / 4)
        self.assertEqual(found, 1 + half * e_a + half * e_b)


if __name__ == "__main__":
    unittest.main()
