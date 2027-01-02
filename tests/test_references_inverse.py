"""Inverse problems and filters, each against a reference written out here.

Their contracts cited only tests of error messages or stored values. The
references are closed forms of small linear problems, conditioning of one joint
normal law by elimination, and quadrature with its own rule (ADR-0768).
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.inverse import CalibrationProblem, Experiment, NoiseModel
from uncertis.inverse.assimilation import Ensemble
from uncertis.inverse.assimilation.square_root import eakf_analysis
from uncertis.inverse.benchmarks.cosmology import (
    ExpansionHistoryModel,
    linear_gaussian_eig,
    nominal_expansion_point,
    whitened_spectrum,
)
from uncertis.inverse.benchmarks.count_functional import (
    fredholm_kernel,
    functional_truth_profile,
)
from uncertis.inverse.benchmarks.gravity import single_layer_fit
from uncertis.inverse.filtering import LinearGaussianStateSpace, kalman_filter
from uncertis.inverse.filtering.consistency import nis_series
from uncertis.inverse.filtering.on_groups import (
    GroupModel,
    GroupSensor,
    group_kalman_filter,
    group_smoother,
)
from uncertis.inverse.filtering.parameter_estimation import (
    particle_marginal_metropolis_hastings,
)
from uncertis.inverse.forward.elliptic_2d import EllipticDiffusion2D
from uncertis.inverse.identification.heat_flux import step_pulse, triangular_pulse
from uncertis.inverse.identification.inertia import weak_prior
from uncertis.inverse.identification.modal import ModalStructure, simulate_modal_data
from uncertis.inverse.identification.profile_2d import bootstrap_lr_calibration
from uncertis.inverse.linear.parameter_selection import grouped_cross_validation
from uncertis.inverse.linear.problem import LinearInverseProblem
from uncertis.inverse.nonlinear.approximation_error import (
    estimate_approximation_error,
)
from uncertis.inverse.nonlinear.gauss_newton import (
    CallbackForward,
    iteratively_regularized_gauss_newton,
)
from uncertis.inverse.sampling.local_approximation import (
    local_approximation_delayed_acceptance,
    local_approximation_metropolis,
)
from uncertis.inverse.sampling.reference_samplers import tempered_smc_posterior
from uncertis.numerics.lie import Translations
from uncertis.numerics.linalg import DiagonalCovariance, ScaledIdentityCovariance
from uncertis.stats.directional import GroupNormal
from uncertis.stats.distributions import LogNormal, Uniform
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


def eliminate(
    matrix: Sequence[Sequence[float]], right: Sequence[float]
) -> tuple[list[float], float]:
    """Return the solution and the determinant by elimination with pivots."""
    rows = [[*row, b] for row, b in zip(matrix, right, strict=True)]
    size, determinant = len(rows), 1.0
    for k in range(size):
        best = max(range(k, size), key=lambda i: abs(rows[i][k]))
        if best != k:
            rows[k], rows[best] = rows[best], rows[k]
            determinant = -determinant
        determinant *= rows[k][k]
        for i in range(k + 1, size):
            factor = rows[i][k] / rows[k][k]
            rows[i] = [a - factor * b for a, b in zip(rows[i], rows[k], strict=True)]
    found = [0.0] * size
    for k in reversed(range(size)):
        rest = math.fsum(rows[k][j] * found[j] for j in range(k + 1, size))
        found[k] = (rows[k][size] - rest) / rows[k][k]
    return found, determinant


class BenchmarkTests(unittest.TestCase):
    """Small closed forms of the benchmark problems."""

    def test_linear_gaussian_eig_of_two_parameters(self) -> None:
        """Half the logarithm of a determinant of order two, by hand."""
        first, second, noise = (1.0, 2.0, 0.5), (0.3, -1.0, 2.0), (0.04, 0.09, 0.25)
        prior = (0.7, 1.3)
        a, b, c = (
            math.fsum(x * y / v for x, y, v in zip(p, q, noise, strict=True))
            for p, q in ((first, first), (second, second), (first, second))
        )
        determinant = (1.0 + prior[0] ** 2 * a) * (1.0 + prior[1] ** 2 * b) - (
            prior[0] * prior[1] * c
        ) ** 2
        found = linear_gaussian_eig((first, second), DiagonalCovariance(noise), prior)
        self.assertAlmostEqual(found, 0.5 * math.log(determinant), places=12)

    def test_whitened_spectrum_of_two_parameters(self) -> None:
        """Singular values of a matrix of differences, from its Gram matrix."""
        model = ExpansionHistoryModel(
            [0.2, 0.5, 0.9], "piecewise_constant", [0.0, 1.0], nuisance=("offset",)
        )
        point, noise = nominal_expansion_point(model.parameter_names), 0.01
        columns = []
        for j in range(2):
            ends = []
            for sign in (1.0, -1.0):
                moved = list(point)
                moved[j] += sign * 1e-5
                ends.append(model.value(tuple(moved)))
            columns.append([(u - v) / 2e-5 / 0.1 for u, v in zip(*ends, strict=True)])
        a, b, c = (
            math.fsum(x * y for x, y in zip(columns[i], columns[j], strict=True))
            for i, j in ((0, 0), (1, 1), (0, 1))
        )
        root = math.hypot(0.5 * (a - b), c)
        expected = (math.sqrt(0.5 * (a + b) + root), math.sqrt(0.5 * (a + b) - root))
        found = whitened_spectrum(
            model,
            point,
            ScaledIdentityCovariance(3, noise),
            parameters=model.parameter_names[:2],
        )
        for value, exact in zip(found.singular_values, expected, strict=True):
            self.assertAlmostEqual(value / exact, 1.0, places=7)
        self.assertEqual(found.numerical_rank, 2)

    def test_fredholm_kernel_of_brownian_motion(self) -> None:
        """``sin((k - 1/2) pi t)`` is an eigenfunction of ``min(s, t)``."""
        kernel = fredholm_kernel("brownian")
        for k in (1, 3):
            rate = (k - 0.5) * math.pi
            for s in (0.25, 0.8):

                def product(t: float, s: float = s, rate: float = rate) -> float:
                    return kernel(s, t) * math.sin(rate * t)

                value = simpson(product, 0.0, s, 400) + simpson(product, s, 1.0, 400)
                self.assertAlmostEqual(value, math.sin(rate * s) / rate**2, places=10)
        self.assertAlmostEqual(
            fredholm_kernel("gaussian", width=0.2)(0.1, 0.5), math.exp(-2.0), places=15
        )

    def test_functional_truth_profiles_by_their_integrals(self) -> None:
        """The integrals over the unit interval by error functions."""

        def bump(height: float, middle: float, width: float) -> float:
            ends = math.erf((1.0 - middle) / width) + math.erf(middle / width)
            return 0.5 * height * width * math.sqrt(math.pi) * ends

        smooth = simpson(functional_truth_profile("smooth"), 0.0, 1.0, 2000)
        self.assertAlmostEqual(smooth, bump(0.8, 0.35, 0.12), places=12)
        narrow = simpson(functional_truth_profile("bump"), 0.0, 1.0, 2000)
        self.assertAlmostEqual(narrow, bump(1.0, 0.4, 0.04), places=12)

    def test_single_layer_fit_with_one_cell(self) -> None:
        """With one cell in the layer the fit is a quotient of two sums."""
        matrix = ((1.0, 0.5, 0.2), (2.0, 1.5, 0.1), (0.5, 1.0, 0.7))
        data, damping = (1.0, 2.0, 1.5), 0.3
        column = [row[1] for row in matrix]
        top = math.fsum(a * y for a, y in zip(column, data, strict=True))
        value = top / (math.fsum(a * a for a in column) + damping**2)
        residual = math.hypot(
            *(a * value - y for a, y in zip(column, data, strict=True))
        )
        found, norm = single_layer_fit(matrix, data, 1, 1, damping)
        self.assertEqual((found[0], found[2]), (0.0, 0.0))
        self.assertAlmostEqual(found[1], value, places=14)
        self.assertAlmostEqual(norm, residual, places=14)


class FilterTests(unittest.TestCase):
    """Filters against conditioning of one joint normal law."""

    transition, process, reading, start, spread = 0.8, 0.3, 0.2, 0.5, 1.4
    data = (0.9, None, 1.7, 0.4)

    def joint(self) -> tuple[list[float], list[list[float]]]:
        """Return the mean and covariance of the states ``x_0 .. x_4``."""
        size, a = len(self.data) + 1, self.transition
        means = [a**k * self.start for k in range(size)]
        variances = [self.spread]
        for _ in range(size - 1):
            variances.append(a * a * variances[-1] + self.process)
        rows = [
            [a ** abs(i - j) * variances[min(i, j)] for j in range(size)]
            for i in range(size)
        ]
        return means, rows

    def condition(self, count: int) -> tuple[list[float], list[float], float]:
        """Return the laws of all states given the first ``count`` readings."""
        means, rows = self.joint()
        seen = [k + 1 for k in range(count) if self.data[k] is not None]
        block = [
            [rows[i][j] + (self.reading if i == j else 0.0) for j in seen] for i in seen
        ]
        gap = [float(self.data[i - 1] or 0.0) - means[i] for i in seen]
        weights, determinant = eliminate(block, gap)
        after, left = [], []
        for k in range(len(means)):
            cross = [rows[k][i] for i in seen]
            gains, _ = eliminate(block, cross)
            after.append(
                means[k] + math.fsum(c * w for c, w in zip(cross, weights, strict=True))
            )
            left.append(
                rows[k][k] - math.fsum(c * g for c, g in zip(cross, gains, strict=True))
            )
        square = math.fsum(g * w for g, w in zip(gap, weights, strict=True))
        log_density = -0.5 * (
            square + math.log(determinant) + len(seen) * math.log(2.0 * math.pi)
        )
        return after, left, log_density

    def test_kalman_filter(self) -> None:
        """Means, variances and likelihood with one missing reading."""
        model = LinearGaussianStateSpace(
            ((self.transition,),),
            ((self.process,),),
            ((1.0,),),
            ((self.reading,),),
            (self.start,),
            ((self.spread,),),
        )
        found = kalman_filter(model, [None if y is None else (y,) for y in self.data])
        for count in range(1, len(self.data) + 1):
            mean, variance, log_density = self.condition(count)
            state = found.filtered[count]
            self.assertAlmostEqual(state.mean[0], mean[count], places=12)
            self.assertAlmostEqual(state.covariance[0][0], variance[count], places=12)
        self.assertAlmostEqual(found.log_likelihood, log_density, places=12)

    def test_group_smoother_on_the_line(self) -> None:
        """On translations the smoother gives the laws given all readings."""
        space = Translations(1)
        model = GroupModel(
            GroupNormal(space.element((self.start,)), ((self.spread,),)),
            lambda x, _: space.element((self.transition * x.data[0],)),
            ((self.process,),),
            {"x": GroupSensor(lambda x: x.data, ((self.reading,),))},
        )
        readings = [{} if y is None else {"x": (y,)} for y in self.data]
        mean, variance, _ = self.condition(len(self.data))
        laws = group_smoother(group_kalman_filter(model, readings))
        self.assertEqual(len(laws), len(mean))
        for law, m, v in zip(laws, mean, variance, strict=True):
            self.assertAlmostEqual(law.mean.data[0], m, places=11)
            self.assertAlmostEqual(law.covariance[0][0], v, places=11)

    def test_nis_series_of_two_channels(self) -> None:
        """The quadratic form with the inverse of order two, by hand."""
        innovation, covariance = (0.5, -1.0), ((2.0, 0.6), (0.6, 1.0))
        determinant = 2.0 * 1.0 - 0.6**2
        value = (0.25 * 1.0 + 1.0 * 2.0 + 2.0 * 0.5 * 0.6) / determinant
        found = nis_series([innovation, None], [covariance, None])
        self.assertIsNone(found[1])
        assert found[0] is not None
        self.assertAlmostEqual(found[0], value, places=14)

    def test_eakf_analysis_of_two_states(self) -> None:
        """One reading of the first state: shift, shrink and regression."""
        members = ((1.0, 0.2), (2.0, 1.1), (0.4, -0.3), (1.7, 0.1), (0.9, 0.9))
        reading, noise, size = 2.1, 0.35, len(members)
        mean = [math.fsum(m[i] for m in members) / size for i in range(2)]
        moments = [
            math.fsum((m[0] - mean[0]) * (m[i] - mean[i]) for m in members) / (size - 1)
            for i in range(2)
        ]
        gain = moments[0] / (moments[0] + noise)
        centre = mean[0] + gain * (reading - mean[0])
        found = eakf_analysis(
            Ensemble(members), (reading,), lambda x: (x[0],), ((noise,),)
        )
        for old, new in zip(members, found.ensemble.members, strict=True):
            first = centre + math.sqrt(1.0 - gain) * (old[0] - mean[0])
            self.assertAlmostEqual(new[0], first, places=12)
            second = old[1] + moments[1] / moments[0] * (first - old[0])
            self.assertAlmostEqual(new[1], second, places=12)

    def test_particle_marginal_chain_against_a_grid(self) -> None:
        """The posterior of a transition by quadrature over its likelihood."""
        data = (0.6, 0.1, -0.9, -0.5, -1.1, -0.2, 0.8, 1.2)

        def log_likelihood(a: float) -> float:
            mean, variance, total = 0.0, 1.0, 0.0
            for y in data:
                mean, variance = a * mean, a * a * variance + 0.5
                spread = variance + 0.3
                total -= 0.5 * (
                    math.log(2.0 * math.pi * spread) + (y - mean) ** 2 / spread
                )
                gain = variance / spread
                mean, variance = mean + gain * (y - mean), (1.0 - gain) * variance
            return total

        mass = simpson(lambda a: math.exp(log_likelihood(a)), -1.0, 1.0, 200)
        mean = simpson(lambda a: a * math.exp(log_likelihood(a)), -1.0, 1.0, 200) / mass
        square = simpson(lambda a: a * a * math.exp(log_likelihood(a)), -1.0, 1.0, 200)
        deviation = math.sqrt(square / mass - mean**2)

        def build(theta: Sequence[float]) -> LinearGaussianStateSpace:
            return LinearGaussianStateSpace(
                ((theta[0],),), ((0.5,),), ((1.0,),), ((0.3,),), (0.0,), ((1.0,),)
            )

        found = particle_marginal_metropolis_hastings(
            build,
            lambda theta: 0.0 if -1.0 < theta[0] < 1.0 else -math.inf,
            (0.3,),
            [(y,) for y in data],
            particles=60,
            draws=2500,
            warmup=200,
            proposal_covariance=((0.25,),),
            seed=5,
            check_convergence=False,
        )
        draws = [x[0] for x in found.pooled()]
        average = math.fsum(draws) / len(draws)
        spread = math.sqrt(math.fsum((x - average) ** 2 for x in draws) / len(draws))
        self.assertLess(abs(average - mean), 0.15 * deviation)
        self.assertLess(abs(spread / deviation - 1.0), 0.12)


class IdentificationTests(unittest.TestCase):
    """Heat pulses, inertia, modes and profiles."""

    def test_heat_pulses(self) -> None:
        """Values at the corners, and the areas under both pulses."""
        self.assertEqual(
            [step_pulse(t, 5.0, 1.0, 2.0) for t in (0.9, 1.0, 1.999, 2.0)],
            [0.0, 5.0, 5.0, 0.0],
        )
        for time, value in ((1.0, 0.0), (1.5, 4.0), (2.0, 8.0), (4.0, 4.0), (6.0, 0.0)):
            self.assertAlmostEqual(
                triangular_pulse(time, 8.0, 1.0, 2.0, 6.0), value, places=14
            )

    def test_weak_prior_rebuilds_the_inertia(self) -> None:
        """The mean is a triangular factor whose product is the inertia."""
        inertia = ((4.0, 0.5, -0.2), (0.5, 3.0, 0.1), (-0.2, 0.1, 2.0))
        mean, deviation = weak_prior(inertia, log_std=0.4, offdiagonal_fraction=0.25)
        low = [
            [math.exp(mean[0]), 0.0, 0.0],
            [mean[3], math.exp(mean[1]), 0.0],
            [mean[4], mean[5], math.exp(mean[2])],
        ]
        for i in range(3):
            for j in range(3):
                product = math.fsum(low[i][k] * low[j][k] for k in range(3))
                self.assertAlmostEqual(product, inertia[i][j], places=14)
        side = 0.25 * math.sqrt((4.0 + 3.0 + 2.0) / 3.0)
        self.assertEqual(deviation[:3], (0.4,) * 3)
        for value in deviation[3:]:
            self.assertAlmostEqual(value, side, places=15)

    def test_modes_of_two_masses(self) -> None:
        """Eigenvalues and slopes of ``[[t_1 k_1 + t_2 k_2, -t_2 k_2], ...]``."""
        k = (900.0, 400.0)
        structure = ModalStructure(
            ((1.0, 0.0), (0.0, 1.0)),
            (((k[0], 0.0), (0.0, 0.0)), ((k[1], -k[1]), (-k[1], k[1]))),
        )
        theta = (1.1, 0.8)
        a, b = theta[0] * k[0], theta[1] * k[1]
        half, root = 0.5 * a + b, math.sqrt(0.25 * a * a + b * b)
        values = (half - root, half + root)
        slopes = (
            (k[0] * (0.5 - 0.25 * a / root), k[1] * (1.0 - b / root)),
            (k[0] * (0.5 + 0.25 * a / root), k[1] * (1.0 + b / root)),
        )
        found = structure.eigenvalue_sensitivities(theta)
        for row, exact in zip(found, slopes, strict=True):
            for value, slope in zip(row, exact, strict=True):
                self.assertAlmostEqual(value, slope, places=9)
        data = simulate_modal_data(structure, theta, (1, 0), frequency_std=1e-9, seed=3)
        for value, mode in zip(data.frequencies_hz, (1, 0), strict=True):
            exact_hz = math.sqrt(values[mode]) / (2.0 * math.pi)
            self.assertLess(abs(value / exact_hz - 1.0), 6e-9)

    def test_bootstrap_lr_calibration_of_normal_means(self) -> None:
        """For normal means the statistic is the square of one residual."""
        drawn: list[float] = []
        centre = (0.4, -1.0)

        def simulate(theta: Sequence[float], rng: random.Random) -> tuple[float, float]:
            data = (theta[0] + rng.gauss(0.0, 1.0), theta[1] + rng.gauss(0.0, 1.0))
            drawn.append((data[0] - centre[0]) ** 2)
            return data

        def objective(data: tuple[float, float]) -> Callable[[Sequence[float]], float]:
            def value(theta: Sequence[float]) -> float:
                return 0.5 * math.fsum(
                    (y - t) ** 2 for y, t in zip(data, theta, strict=True)
                )

            return value

        found = bootstrap_lr_calibration(
            simulate, objective, centre, (0,), replicates=60, level=0.9, seed=2
        )
        self.assertEqual(found.valid_replicates, 60)
        for value, exact in zip(sorted(found.statistics), sorted(drawn), strict=True):
            self.assertAlmostEqual(value, exact, delta=2e-5)
        assert found.quantile is not None
        self.assertAlmostEqual(
            found.quantile, sorted(drawn)[found.quantile_rank - 1], delta=2e-5
        )
        self.assertEqual(found.quantile_rank, math.ceil(0.9 * 61))


class ParameterTests(unittest.TestCase):
    """Regularization, model error and posteriors with closed forms."""

    def test_grouped_cross_validation_of_one_parameter(self) -> None:
        """Every fold is a quotient of sums over the other group."""
        column, data = (1.0, 2.0, 0.5, 1.5), (1.2, 1.9, 0.8, 1.0)
        groups, grid = (0, 0, 1, 1), (0.1, 1.0, 3.0)
        problem = LinearInverseProblem.create([[a] for a in column], data)
        found = grouped_cross_validation(problem, grid, groups)
        for j, weight in enumerate(grid):
            folds = []
            for g in (0, 1):
                train = [i for i in range(4) if groups[i] != g]
                test = [i for i in range(4) if groups[i] == g]
                top = math.fsum(column[i] * data[i] for i in train)
                value = top / (math.fsum(column[i] ** 2 for i in train) + weight**2)
                folds.append(
                    math.fsum((column[i] * value - data[i]) ** 2 for i in test) / 2.0
                )
            self.assertAlmostEqual(found.scores[j], 0.5 * sum(folds), places=13)
        self.assertEqual(
            found.selected_index, min(range(3), key=found.scores.__getitem__)
        )

    def test_approximation_error_from_four_pairs(self) -> None:
        """Mean, covariance, shrunk covariance and cross term by hand."""
        points = ((0.0,), (1.0,), (2.0,), (5.0,))

        def fine(x: Sequence[float]) -> tuple[float, float]:
            return x[0] ** 2, 3.0 * x[0]

        def coarse(x: Sequence[float]) -> tuple[float, float]:
            return x[0], 2.0 * x[0] - 1.0

        found = estimate_approximation_error(
            fine, coarse, points, shrinkage=0.25, cross_covariance=True
        )
        # Errors (0, 1), (0, 2), (2, 3), (20, 6), with means 5.5 and 3.
        top = (30.25 + 30.25 + 12.25 + 210.25) / 3.0
        side = (11.0 + 5.5 + 0.0 + 43.5) / 3.0
        low = (4.0 + 1.0 + 0.0 + 9.0) / 3.0
        self.assertEqual(found.mean, (5.5, 3.0))
        expected = ((top, 0.75 * side), (0.75 * side, low))
        for row, exact in zip(found.covariance, expected, strict=True):
            for value, entry in zip(row, exact, strict=True):
                self.assertAlmostEqual(value, entry, places=13)
        assert found.cross_covariance is not None
        # Points minus their mean 2: (-2, -1, 0, 3).
        for row, entry in zip(
            found.cross_covariance,
            ((11.0 + 5.5 + 43.5) / 3.0, (4.0 + 1.0 + 9.0) / 3.0),
            strict=True,
        ):
            self.assertAlmostEqual(row[0], entry, places=13)

    def test_regularized_gauss_newton_of_a_line(self) -> None:
        """For a linear map each step forgets the last, so the end is known."""
        slope, data, reference = 2.0, 3.0, 0.5
        model = CallbackForward(
            1,
            1,
            lambda x: (slope * x[0],),
            jvp=lambda x, v: (slope * v[0],),
            vjp=lambda x, w: (slope * w[0],),
        )
        level, weight, factor, steps = 0.05, 4.0, 0.5, 0
        value = reference
        while abs(slope * value - data) > level:
            value = (slope * data + weight**2 * reference) / (slope**2 + weight**2)
            weight *= factor
            steps += 1
        found = iteratively_regularized_gauss_newton(
            model,
            (data,),
            initial_regularization=4.0,
            decrease=factor,
            reference=(reference,),
            discrepancy=level,
        )
        self.assertTrue(found.converged)
        self.assertEqual(found.iterations, steps)
        self.assertAlmostEqual(found.estimate[0], value, places=10)

    def test_standard_log_posterior_of_a_rate(self) -> None:
        """Differences of the density against products written out here."""
        model = ProbabilisticModel(
            JointInput.independent(RandomInput("k", Uniform(0.0, 4.0))),
            lambda p: {"y": p["k"] * p["t"]},
            (QuantityOfInterest("y", "response"),),
            fixed={"t": 1.0},
        )
        data = ((2.1, 1.0), (3.9, 2.0))
        problem = CalibrationProblem(
            model,
            tuple(Experiment({"y": y}, {"t": t}) for y, t in data),
            (NoiseModel("y", standard_deviation_prior=LogNormal(-1.0, 1.0)),),
        )

        def log_density(u: float, s: float) -> float:
            rate = 4.0 * 0.5 * math.erfc(-u / math.sqrt(2.0))
            total = -0.5 * u * u - 0.5 * (s + 1.0) ** 2
            for y, t in data:
                total -= 0.5 * ((y - rate * t) / math.exp(s)) ** 2 + s
            return total

        base = (0.1, -0.5)
        for other in ((0.4, -1.2), (-0.7, 0.3)):
            change = problem.standard_log_posterior(other)
            change -= problem.standard_log_posterior(base)
            exact = log_density(*other) - log_density(*base)
            self.assertAlmostEqual(change, exact, places=11)

    def test_elliptic_vjp_against_differences(self) -> None:
        """The gradient of ``w' G(x)`` by central differences of the map."""
        model = EllipticDiffusion2D(
            4, 3, sensors=[(0.3, 0.4), (0.7, 0.6)], source=lambda x, y: 1.0 + x * y
        )
        rng = random.Random(4)
        point = [rng.gauss(0.0, 0.5) for _ in range(12)]
        weights = (0.7, -1.3)

        def goal(x: Sequence[float]) -> float:
            return math.fsum(
                w * g for w, g in zip(weights, model.value(x), strict=True)
            )

        found = model.vjp(point, weights)
        for i in range(12):
            ends = []
            for sign in (1.0, -1.0):
                moved = list(point)
                moved[i] += sign * 1e-4
                ends.append(goal(moved))
            self.assertAlmostEqual(found[i], (ends[0] - ends[1]) / 2e-4, places=8)


class SamplerTests(unittest.TestCase):
    """Samplers on one normal parameter with a normal reading."""

    reading, noise = 1.2, 0.5

    def exact(self) -> tuple[float, float, float]:
        """Return the mean and deviation of the posterior and the log evidence."""
        gain = 1.0 / (1.0 + self.noise**2)
        spread = 1.0 + self.noise**2
        evidence = -0.5 * (math.log(2.0 * math.pi * spread) + self.reading**2 / spread)
        return gain * self.reading, math.sqrt(1.0 - gain), evidence

    def log_likelihood(self, z: Sequence[float]) -> float:
        """Return the log density of the reading."""
        gap = (self.reading - z[0]) / self.noise
        return -0.5 * gap**2 - math.log(self.noise * math.sqrt(2.0 * math.pi))

    def check(self, draws: Sequence[float], share: float) -> None:
        """Compare the mean and the deviation of draws with the exact ones."""
        mean, deviation, _ = self.exact()
        average = math.fsum(draws) / len(draws)
        spread = math.sqrt(math.fsum((x - average) ** 2 for x in draws) / len(draws))
        self.assertLess(abs(average - mean), share * deviation)
        self.assertLess(abs(spread / deviation - 1.0), share)

    def test_tempered_smc_posterior(self) -> None:
        """Evidence and moments of the conjugate problem."""
        found = tempered_smc_posterior(
            lambda g: (g.gauss(0.0, 1.0),),
            self.log_likelihood,
            particles=2000,
            seed=11,
        )
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.log_evidence, self.exact()[2], delta=0.08)
        self.check([x[0] for x in found.samples], 0.08)

    def test_local_approximations(self) -> None:
        """Both chains on a quadratic surrogate that is exact for this map."""

        def log_prior(x: Sequence[float]) -> float:
            return -0.5 * x[0] ** 2

        chain = local_approximation_metropolis(
            lambda x: (x[0],),
            (self.reading,),
            noise_std=self.noise,
            log_prior=log_prior,
            initial=(0.5,),
            step=1.1,
            samples=6000,
            burn_in=300,
            seed=3,
        )
        self.check([x[0] for x in chain.samples], 0.08)
        delayed = local_approximation_delayed_acceptance(
            lambda x: (x[0],),
            (self.reading,),
            noise_std=self.noise,
            log_prior=log_prior,
            initial=(0.5,),
            design=[(-1.0,), (0.0,), (0.8,), (1.5,), (2.5,)],
            step=1.1,
            samples=6000,
            burn_in=300,
            seed=3,
        )
        self.assertTrue(delayed.exact_target)
        self.check([x[0] for x in delayed.chain.samples], 0.08)


if __name__ == "__main__":
    unittest.main()
