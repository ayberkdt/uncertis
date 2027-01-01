"""Statistics and uncertainty functions, each against a reference written out here.

Their contracts cited only tests of error messages or stored values. The
references are exact fractions, sums of squares of a balanced layout, decimal
arithmetic with fifty digits, closed forms and quadrature (ADR-0768).
"""

from __future__ import annotations

import decimal
import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction

from uncertis.stats.descriptive.streaming import RunningCovariance
from uncertis.stats.distributions import Uniform
from uncertis.stats.inference.mcmc.core import tail_effective_sample_size
from uncertis.stats.inference.mcmc.hamiltonian import adaptation_windows
from uncertis.stats.inference.regression.linear_models import design_matrix
from uncertis.stats.inference.regression.mixed_models import (
    fit_linear_mixed_model,
    kenward_roger_test,
    random_effect,
)
from uncertis.stats.information.divergences import alpha_divergence_gaussian
from uncertis.stats.multivariate.wishart import multivariate_log_gamma
from uncertis.stats.probability import (
    FiniteProbabilityMeasure,
    FiniteRandomVariable,
    FiniteSampleSpace,
)
from uncertis.stats.processes.score_diffusion import (
    GaussianScore,
    VariancePreservingSDE,
    predictor_corrector_sample,
    reverse_sde_sample,
)
from uncertis.uq.bayesian.output import (
    common_variance_inputs,
    linear_output_posterior,
)
from uncertis.uq.bayesian.type_a import (
    NormalInverseGamma,
    bayesian_standard_uncertainty,
)
from uncertis.uq.modeling import JointInput, RandomInput
from uncertis.uq.modeling.benchmarks import four_branch_model
from uncertis.uq.monte_carlo.multifidelity import mfmc_admissible
from uncertis.uq.monte_carlo.two_phase_importance import (
    check_selection_support,
    defensive_mixture,
)
from uncertis.uq.pbox.intervals import (
    interval_log,
    interval_sqrt,
    pbox_from_quantile_bounds,
    rectangular_law,
    triangular_law,
)
from uncertis.uq.sources.linear_model import shared_offset_model
from uncertis.uq.surrogates.gaussian_process import fit_gaussian_process
from uncertis.uq.surrogates.pc_kriging import pc_kriging_from_samples
from uncertis.uq.validation.functional_calibration import gaussian_bump_basis
from uncertis.uq.verification.solution import classify_convergence


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


def normal_pdf(x: float, mean: float = 0.0, sd: float = 1.0) -> float:
    """Return a normal density."""
    z = (x - mean) / sd
    return math.exp(-0.5 * z * z) / (sd * math.sqrt(2.0 * math.pi))


def solve(matrix: Sequence[Sequence[float]], right: Sequence[float]) -> list[float]:
    """Return the solution of a definite system by elimination."""
    rows = [[*row, b] for row, b in zip(matrix, right, strict=True)]
    size = len(rows)
    for k in range(size):
        for i in range(k + 1, size):
            factor = rows[i][k] / rows[k][k]
            rows[i] = [a - factor * b for a, b in zip(rows[i], rows[k], strict=True)]
    found = [0.0] * size
    for k in reversed(range(size)):
        rest = math.fsum(rows[k][j] * found[j] for j in range(k + 1, size))
        found[k] = (rows[k][size] - rest) / rows[k][k]
    return found


class SampleTests(unittest.TestCase):
    """Running moments and Markov chains."""

    def test_running_covariance_with_fractions(self) -> None:
        """Means and covariances after every observation but the first."""
        rows = ((1.5, -2.0), (0.25, 4.0), (3.0, 1.0), (-1.0, 0.5), (2.0, 2.0))
        running = RunningCovariance(2)
        for count, row in enumerate(rows, start=1):
            running.push(row)
            if count < 2:
                continue
            seen = [[Fraction(v) for v in r] for r in rows[:count]]
            mean = [sum(r[i] for r in seen) / count for i in range(2)]
            for i, j in itertools.product(range(2), repeat=2):
                total = sum((r[i] - mean[i]) * (r[j] - mean[j]) for r in seen)
                self.assertAlmostEqual(
                    running.covariance(i, j, ddof=1),
                    float(total / (count - 1)),
                    places=13,
                )

    def test_tail_effective_sample_size(self) -> None:
        """The estimator of Vehtari et al. for two indicators, written as sums."""
        rng = random.Random(12)
        chains = []
        for _ in range(3):
            x, chain = rng.gauss(0.0, 1.0), []
            for _ in range(240):
                x = 0.6 * x + 0.8 * rng.gauss(0.0, 1.0)
                chain.append(x)
            chains.append(chain)

        def size(limit: float) -> float:
            parts = []
            for chain in chains:
                marks = [1.0 if x <= limit else 0.0 for x in chain]
                parts += [marks[:120], marks[120:]]
            n, m = 120, len(parts)
            means = [math.fsum(p) / n for p in parts]

            def autocovariance(j: int, lag: int) -> float:
                part, mean = parts[j], means[j]
                products = (
                    (part[i] - mean) * (part[i + lag] - mean) for i in range(n - lag)
                )
                return math.fsum(products) / n

            within = math.fsum(autocovariance(j, 0) for j in range(m)) / m * n / (n - 1)
            grand = math.fsum(means) / m
            between = math.fsum((v - grand) ** 2 for v in means) / (m - 1)
            plus = (n - 1) / n * within + between

            def correlation(lag: int) -> float:
                mean = math.fsum(autocovariance(j, lag) for j in range(m)) / m
                return 1.0 - (within - mean * n / (n - 1)) / plus

            total, last, lag = 0.0, math.inf, 0
            while lag + 1 < n:
                first = 1.0 if lag == 0 else correlation(lag)
                pair = first + correlation(lag + 1)
                if pair <= 0.0:
                    break
                last = min(last, pair)
                total += last
                lag += 2
            return n * m / max(2.0 * total - 1.0, 1.0 / math.log10(n * m))

        pooled = sorted(x for chain in chains for x in chain)

        def quantile(p: float) -> float:
            at = p * (len(pooled) - 1)
            low = math.floor(at)
            return pooled[low] + (at - low) * (pooled[low + 1] - pooled[low])

        exact = min(size(quantile(0.05)), size(quantile(0.95)))
        found = tail_effective_sample_size(chains)
        self.assertLess(abs(found / exact - 1.0), 0.02)

    def test_adaptation_windows_of_stan(self) -> None:
        """Lengths 75, then 25, 50, 100, 200, 500, then 50 for 1000 iterations."""
        first, last, ends = adaptation_windows(1000)
        self.assertEqual((first, last), (75, 50))
        starts = (75, *ends[:-1])
        lengths = [b - a for a, b in zip(starts, ends, strict=True)]
        self.assertEqual(lengths, [25, 50, 100, 200, 500])


class RegressionTests(unittest.TestCase):
    """Model matrices and tests in mixed models."""

    def test_design_matrix_by_hand(self) -> None:
        """Columns of a number and of a factor with its first level left out."""
        found = design_matrix(
            {"x": [1.0, 2.0, 3.0], "site": ["b", "a", "c"]}, categorical=["site"]
        )
        self.assertEqual(
            [tuple(row) for row in found.rows],
            [(1.0, 1.0, 1.0, 0.0), (1.0, 2.0, 0.0, 0.0), (1.0, 3.0, 0.0, 1.0)],
        )

    def test_kenward_roger_test_of_a_block_design(self) -> None:
        """In complete blocks it is the F test of the analysis of variance."""
        table = (
            (10.1, 11.9, 13.2),
            (9.0, 10.2, 12.9),
            (11.5, 12.1, 14.8),
            (8.7, 10.9, 11.2),
        )
        blocks, treatments = len(table), 3
        grand = sum(map(sum, table)) / 12.0
        by_block = [sum(row) / treatments for row in table]
        by_treatment = [sum(row[t] for row in table) / blocks for t in range(3)]
        effect = blocks * sum((m - grand) ** 2 for m in by_treatment) / 2.0
        rest = (
            sum(
                (table[b][t] - by_block[b] - by_treatment[t] + grand) ** 2
                for b in range(blocks)
                for t in range(treatments)
            )
            / 6.0
        )
        rows, y, labels = [], [], []
        for b, t in itertools.product(range(blocks), range(treatments)):
            rows.append((1.0, float(t == 1), float(t == 2)))
            y.append(table[b][t])
            labels.append(b)
        fit = fit_linear_mixed_model(rows, y, random_effect(labels))
        found = kenward_roger_test(fit, ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        self.assertEqual(found.numerator_df, 2)
        self.assertAlmostEqual(found.denominator_df, 6.0, places=4)
        self.assertAlmostEqual(found.scaled_statistic, effect / rest, places=4)
        # With two degrees of freedom above, the tail of F is a power.
        self.assertAlmostEqual(
            found.p_value, (1.0 + effect / rest / 3.0) ** -3, places=6
        )


class LawTests(unittest.TestCase):
    """Divergences, special functions and samplers."""

    def test_alpha_divergence_gaussian_by_quadrature(self) -> None:
        """``(int p^a q^(1 - a) - 1) / (a (a - 1))`` for two normal laws."""
        m0, s0, m1, s1 = 0.3, 1.2, -0.5, 0.9
        for alpha in (0.5, -0.4, 1.7):

            def product(x: float, a: float = alpha) -> float:
                return normal_pdf(x, m0, s0) ** a * normal_pdf(x, m1, s1) ** (1.0 - a)

            exact = (simpson(product, -22.0, 22.0, 6000) - 1.0) / (
                alpha * (alpha - 1.0)
            )
            found = alpha_divergence_gaussian(
                (m0,), ((s0**2,),), (m1,), ((s1**2,),), alpha
            )
            self.assertAlmostEqual(found, exact, places=10)

    def test_multivariate_log_gamma(self) -> None:
        """Order two and three from ordinary gamma functions."""
        a = 3.7
        two = math.sqrt(math.pi) * math.gamma(a) * math.gamma(a - 0.5)
        three = math.pi**1.5 * math.gamma(a) * math.gamma(a - 0.5) * math.gamma(a - 1.0)
        self.assertAlmostEqual(multivariate_log_gamma(a, 2), math.log(two), places=12)
        self.assertAlmostEqual(multivariate_log_gamma(a, 3), math.log(three), places=12)

    def test_characteristic_function_by_hand(self) -> None:
        """Sums of cosines and sines over three outcomes."""
        weights, values = {"a": 0.2, "b": 0.5, "c": 0.3}, {"a": -1.0, "b": 0.5, "c": 2}
        variable = FiniteRandomVariable.from_function(
            FiniteProbabilityMeasure(FiniteSampleSpace(tuple(weights)), weights),
            lambda outcome: values[outcome],
        )
        for t in (0.0, 0.8, -2.5):
            found = variable.characteristic_function(t)
            real = math.fsum(weights[k] * math.cos(t * values[k]) for k in weights)
            imaginary = math.fsum(weights[k] * math.sin(t * values[k]) for k in weights)
            self.assertAlmostEqual(found.real, real, places=15)
            self.assertAlmostEqual(found.imag, imaginary, places=15)

    def test_reverse_diffusion_returns_the_data_law(self) -> None:
        """With the exact score of a normal law the samples follow that law."""
        mean, sd, count = 1.0, 0.5, 2500
        sde = VariancePreservingSDE()
        score = GaussianScore(sde, mean, sd**2)
        for sampler in (reverse_sde_sample, predictor_corrector_sample):
            points = [
                p[0] for p in sampler(sde, score, count, steps=200, seed=9).points
            ]
            average = math.fsum(points) / count
            spread = math.sqrt(math.fsum((x - average) ** 2 for x in points) / count)
            self.assertLess(abs(average - mean), 4.0 * sd / math.sqrt(count) + 0.01)
            self.assertLess(abs(spread / sd - 1.0), 0.08)


class UncertaintyTests(unittest.TestCase):
    """Laws of inputs, intervals and designs."""

    def test_bayesian_laws_of_normal_readings(self) -> None:
        """Student laws of a mean and of a sum of two inputs."""
        readings = (10.1, 9.8, 10.4, 10.0, 9.9, 10.3)
        n = len(readings)
        mean = math.fsum(readings) / n
        variance = math.fsum((v - mean) ** 2 for v in readings) / (n - 1)
        exact = math.sqrt(variance / n * (n - 1) / (n - 3))
        self.assertAlmostEqual(bayesian_standard_uncertainty(readings), exact, 13)
        joint = common_variance_inputs(
            (
                NormalInverseGamma(1.0, 4.0, 3.0, 2.0),
                NormalInverseGamma(-2.0, 10.0, 3.0, 2.0),
            )
        )
        law = linear_output_posterior((2.0, 1.0), joint)
        # Y | s^2 is normal with variance s^2 (4 / 4 + 1 / 10), and 2 a = 6.
        self.assertAlmostEqual(law.location, 0.0, places=14)
        self.assertEqual(law.dof, 6.0)
        self.assertAlmostEqual(law.scale, math.sqrt(2.0 * 1.1 / 3.0), places=14)
        assert law.standard_deviation is not None
        self.assertAlmostEqual(law.standard_deviation, math.sqrt(1.1), places=14)

    def test_four_branch_model(self) -> None:
        """The smallest of two parabolas and two planes."""
        model = four_branch_model(6.0)
        function = model.scalar_function("g")
        root = math.sqrt(2.0)
        for u, v in ((0.0, 0.0), (2.0, 1.0), (-1.5, 2.5), (3.0, -2.0)):
            branches = (
                3.0 + 0.1 * (u - v) ** 2 - (u + v) / root,
                3.0 + 0.1 * (u - v) ** 2 + (u + v) / root,
                (u - v) + 6.0 / root,
                (v - u) + 6.0 / root,
            )
            self.assertAlmostEqual(function((u, v)), min(branches), places=13)

    def test_mfmc_admissible_for_two_models(self) -> None:
        """The cheap model is run more often only if it pays."""
        for rho, cost in itertools.product((0.3, 0.6, 0.9), (0.05, 0.3, 0.9)):
            ratio = math.sqrt(rho**2 / (cost * (1.0 - rho**2)))
            covariance = ((1.0, rho), (rho, 1.0))
            self.assertEqual(mfmc_admissible(covariance, (1.0, cost)), ratio > 1.0)

    def test_selection_and_mixture_of_two_phase_sampling(self) -> None:
        """Counts of points without selection, and a mixture that integrates to 1."""
        points = (0.0, 1.0, 2.0, 3.0)
        found = check_selection_support(
            points,
            lambda z: 0.0,
            lambda z: float(z >= 2.0),
            lambda z: 0.0 if z < 2.0 else 0.5,
        )
        self.assertEqual(found, 2)
        mixture = defensive_mixture(
            0.25,
            normal_pdf,
            lambda g: g.gauss(0.0, 1.0),
            lambda z: normal_pdf(z, 3.0, 0.5),
            lambda g: g.gauss(3.0, 0.5),
        )
        self.assertAlmostEqual(
            simpson(mixture.density, -9.0, 9.0, 1000), 1.0, places=12
        )
        self.assertEqual(mixture.weight_bound, 4.0)
        for z in (-2.0, 0.0, 3.0):
            self.assertLessEqual(normal_pdf(z) / mixture.density(z), 4.0)
        rng = random.Random(2)
        draws = [mixture.sample(rng) for _ in range(8000)]
        share = sum(z > 1.5 for z in draws) / len(draws)
        exact = simpson(mixture.density, 1.5, 9.0, 1000)
        self.assertLess(abs(share - exact), 4.0 * math.sqrt(0.25 / len(draws)))

    def test_intervals_with_fifty_digits(self) -> None:
        """The ends enclose the exact values and are at most ten units apart."""
        with decimal.localcontext() as context:
            context.prec = 50
            for x in (0.1, 2.0, 3.7e5, 1e-300):
                exact = decimal.Decimal(x)
                for found, value in (
                    (interval_log(x), exact.ln()),
                    (interval_sqrt(x), exact.sqrt()),
                ):
                    self.assertLess(decimal.Decimal(found.lo), value)
                    self.assertGreater(decimal.Decimal(found.hi), value)
                    self.assertLessEqual(
                        found.hi - found.lo, 10.0 * math.ulp(abs(found.lo))
                    )

    def test_cells_of_a_box_between_two_uniform_laws(self) -> None:
        """Lower ends from the smaller law, upper ends from the larger one."""
        box = pbox_from_quantile_bounds(lambda p: 2.0 * p, lambda p: 1.0 + 2.0 * p, 4)
        self.assertEqual(box.lower, (0.0, 0.5, 1.0, 1.5))
        self.assertEqual(box.upper, (1.5, 2.0, 2.5, 3.0))

    def test_rectangular_and_triangular_laws(self) -> None:
        """Variances ``a^2 / 3`` and ``a^2 / 6`` around the centre."""
        for law, share in (
            (rectangular_law(5.0, 0.6), 3.0),
            (triangular_law(5, 0.6), 6),
        ):
            self.assertAlmostEqual(law.mean, 5.0, places=14)
            self.assertAlmostEqual(law.variance, 0.36 / share, places=14)

    def test_shared_offset_model_by_its_covariances(self) -> None:
        """Every pair shares the offset, and only the readings see the value."""
        v, offset, noise, calibration = 2.0, 0.5, 0.3, 0.2
        model = shared_offset_model(
            2,
            1,
            prior_variance=v,
            offset_uncertainty=offset,
            noise_uncertainty=noise,
            calibration_uncertainty=calibration,
        )
        # Readings 1, 2 and the calibration: covariance b^2 1 1' + diag.
        own = (noise**2, noise**2, calibration**2)
        rows = [
            [offset**2 + (own[i] if i == j else 0.0) for j in range(3)]
            for i in range(3)
        ]
        weights = solve(rows, (1.0, 1.0, 0.0))
        information = weights[0] + weights[1]
        self.assertAlmostEqual(model.fisher_information()[0][0], information, 11)
        self.assertAlmostEqual(
            model.expected_information_gain().expected_information_gain,
            0.5 * math.log1p(v * information),
            places=12,
        )

    def test_gaussian_process_prediction(self) -> None:
        """Mean and variance from the kernel, by elimination."""
        points = ((0.0,), (0.7,), (1.1,), (2.0,), (2.9,))
        values = (0.1, 0.8, 0.9, 0.2, -0.6)
        fit = fit_gaussian_process(points, values, kernel="squared_exponential", seed=1)
        signal = fit.hyperparameters.signal_variance
        length = fit.hyperparameters.length_scales[0]

        def kernel(a: float, b: float) -> float:
            return signal * math.exp(-0.5 * ((a - b) / length) ** 2)

        centre = math.fsum(values) / len(values)
        own = fit.nugget + fit.hyperparameters.noise_variance
        rows = [
            [
                kernel(a[0], b[0]) + (own if i == j else 0.0)
                for j, b in enumerate(points)
            ]
            for i, a in enumerate(points)
        ]
        weights = solve(rows, [y - centre for y in values])
        for x in (0.3, 1.5, 3.5):
            cross = [kernel(x, p[0]) for p in points]
            mean = centre + math.fsum(
                c * w for c, w in zip(cross, weights, strict=True)
            )
            gains = solve(rows, cross)
            variance = signal - math.fsum(
                c * g for c, g in zip(cross, gains, strict=True)
            )
            found = fit.predict_with_variance((x,))
            self.assertAlmostEqual(found[0], mean, places=6)
            self.assertAlmostEqual(found[1], variance, places=6)

    def test_chaos_kriging_of_a_polynomial(self) -> None:
        """A model inside the trend is returned exactly between the samples."""
        inputs = JointInput.independent(
            RandomInput("x", Uniform(-1.0, 1.0)), RandomInput("y", Uniform(0.0, 4.0))
        )
        rng = random.Random(3)
        points = [(rng.uniform(-1.0, 1.0), rng.uniform(0.0, 4.0)) for _ in range(30)]

        def function(x: float, y: float) -> float:
            return 1.0 + 2.0 * x - y + 0.5 * x * y

        fit = pc_kriging_from_samples(
            inputs,
            points,
            [function(*p) for p in points],
            basis="legendre",
            seed=1,
        )
        for point in ((0.2, 0.4), (-0.7, 3.1)):
            self.assertAlmostEqual(fit.predict(point), function(*point), places=6)

    def test_bumps_and_convergence(self) -> None:
        """Gaussian bumps by hand, and the three kinds of convergence."""
        rows = gaussian_bump_basis((0.0, 0.5), (0.0, 1.0), 0.5)
        half = math.exp(-0.5)
        for row, exact in zip(rows, ((1.0, math.exp(-2.0)), (half, half)), strict=True):
            for value, entry in zip(row, exact, strict=True):
                self.assertAlmostEqual(value, entry, places=15)
        spacings = (1.0, 2.0, 4.0)
        for values, kind in (
            ((1.0 + h**2 for h in spacings), "monotone"),
            ((1.0, 1.2, 0.9), "oscillatory"),
            ((1.0, 3.0, 3.5), "divergent"),
        ):
            found = classify_convergence(spacings, tuple(values))
            self.assertIn(kind, str(getattr(found, "value", found)).lower())


if __name__ == "__main__":
    unittest.main()
