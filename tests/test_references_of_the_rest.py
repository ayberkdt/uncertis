"""References for numeric functions that no independent test had.

Their tests checked messages, stored values or a property. Each test below computes the
value in another way that uses no function of the library: fractions, a list of all
outcomes, a closed form, or quadrature with a rule and a normal law of its own.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import cmath
import decimal
import itertools
import math
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction

from uncertis.inverse.benchmarks.gravity import (
    depth_weighted_tikhonov,
    distinguishability,
    null_space_element,
    sensitivity_depth_exponent,
)
from uncertis.inverse.forward.elliptic_2d import (
    HeatExplicitEuler1D,
    explicit_mode_growth,
)
from uncertis.measurement.calibration.calibration_bayes import (
    dark_uncertainty_posterior,
)
from uncertis.measurement.comparison.meta_heterogeneity import tau2_boundary_lr
from uncertis.measurement.design.bayesian.optimization import (
    constrained_expected_improvement,
)
from uncertis.measurement.design.blocking.incomplete_blocks import extreme_vertices
from uncertis.measurement.design.metrology.joint_calibration import (
    SharedNuisanceModel,
    design_effective_variance,
)
from uncertis.measurement.design.power.mixed_cluster_response import (
    gaussian_limit_power,
)
from uncertis.measurement.design.power.spending_cost import (
    cost_by_replicates,
    cost_precision_frontier,
)
from uncertis.measurement.design.sequential.betting import (
    empirical_bernstein_log_supermartingale,
    hedged_capital_log_process,
)
from uncertis.measurement.design.sequential.wald import (
    conditional_power_futility_boundaries,
)
from uncertis.measurement.design.universal_inference.normal_mean import (
    universal_t_log_e_process,
    universal_t_log_numerator,
)
from uncertis.measurement.design.universal_inference.rates import rate_log_grid
from uncertis.measurement.dynamics.state_space_id import armax_to_state_space
from uncertis.measurement.dynamics.timing_calibration import first_order_parameters
from uncertis.measurement.estimation.bias_reversion_estimate import reversion_score
from uncertis.measurement.estimation.fusion_correlated import assemble_block_covariance
from uncertis.measurement.inference.imputation_vector import rubin_pool_vector
from uncertis.measurement.quality_control.monitor_ewma_baseline import (
    ewma_width_for_arl,
)
from uncertis.measurement.quality_control.monitor_two_sided_ar1 import (
    cusum_lattice_dar1_limit,
)
from uncertis.measurement.signal.instrument_chain_influence import (
    NoiseComponent,
    quantized_log_likelihood,
)
from uncertis.measurement.signal.instruments import Quantizer
from uncertis.measurement.signal.multitaper import slepian_concentration
from uncertis.measurement.signal.signal import stability_suite
from uncertis.measurement.traceability.oot_frailty_quadrature import (
    frailty_variance_slope,
)
from uncertis.measurement.traceability.oot_interval_brownian import (
    IntervalOotRecord,
)
from uncertis.numerics.linalg.incomplete_factorization import (
    sparse_convection_diffusion_2d,
)
from uncertis.numerics.linalg.sparse import from_triplets
from uncertis.stats.probability.limit_theorems import (
    bernoulli_summand,
    exponential_summand,
    sample_mean_upper_tail,
)
from uncertis.uq.modeling.copulas import GaussianCopula
from uncertis.visualization.hierarchical_plots import simultaneous_binomial_band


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


def solve(
    matrix: Sequence[Sequence[Fraction]], right: Sequence[Fraction]
) -> list[Fraction]:
    """Solve a linear system in fractions."""
    n = len(matrix)
    rows = [[*row, b] for row, b in zip(matrix, right, strict=True)]
    for k in range(n):
        pivot = next(i for i in range(k, n) if rows[i][k] != 0)
        rows[k], rows[pivot] = rows[pivot], rows[k]
        rows[k] = [x / rows[k][k] for x in rows[k]]
        for i in range(n):
            if i != k and rows[i][k] != 0:
                f = rows[i][k]
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[k], strict=True)]
    return [row[n] for row in rows]


class LinearTests(unittest.TestCase):
    """Small linear systems in fractions."""

    MATRIX = ((1, 2, 0, -1), (0, 1, 3, 2))

    def test_part_that_the_data_do_not_see(self) -> None:
        """Take the part in the span of the rows away."""
        v = [Fraction(x) for x in (3, -1, 2, 5)]
        rows = [[Fraction(x) for x in row] for row in self.MATRIX]
        gram = [
            [sum(x * y for x, y in zip(p, q, strict=True)) for q in rows] for p in rows
        ]
        seen = [sum(x * y for x, y in zip(p, v, strict=True)) for p in rows]
        weights = solve(gram, seen)
        exact = [
            v[j] - sum(w * row[j] for w, row in zip(weights, rows, strict=True))
            for j in range(4)
        ]
        found = null_space_element(self.MATRIX, (3.0, -1.0, 2.0, 5.0))
        for x, y in zip(found, exact, strict=True):
            self.assertAlmostEqual(x, float(y), delta=1e-13)

    def test_penalty_with_weights(self) -> None:
        """Solve the normal equations in fractions."""
        y, lam, weights = (2, 7), Fraction(1, 2), (1, 2, 1, 3)
        matrix = [
            [
                Fraction(sum(row[a] * row[b] for row in self.MATRIX))
                + (lam**2 * weights[a] ** 2 if a == b else 0)
                for b in range(4)
            ]
            for a in range(4)
        ]
        right = [
            Fraction(sum(row[a] * v for row, v in zip(self.MATRIX, y, strict=True)))
            for a in range(4)
        ]
        found = depth_weighted_tikhonov(self.MATRIX, y, 0.5, weights)
        for x, exact in zip(found, solve(matrix, right), strict=True):
            self.assertAlmostEqual(x, float(exact), delta=1e-13)

    def test_distance_of_two_densities(self) -> None:
        """The data differ by ``(1, 6)``."""
        found = distinguishability(
            self.MATRIX, 0.5, (1.0, 1.0, 2.0, 0.0), (0.0, 1.0, 0.0, 0.0)
        )
        self.assertAlmostEqual(found, 2.0 * math.sqrt(37.0), delta=1e-13)

    def test_slope_of_the_sensitivity(self) -> None:
        """Columns that fall like a power, and then one that does not."""
        depths = (1.0, 2.0, 4.0, 8.0)
        row = [z**-1.5 for z in depths]
        self.assertAlmostEqual(
            sensitivity_depth_exponent([row], depths), -1.5, delta=1e-13
        )
        row[3] *= 2.0
        # one value moved by log 2 changes the slope by 1.5 / 5 of it
        self.assertAlmostEqual(
            sensitivity_depth_exponent([row], depths), -1.2, delta=1e-13
        )

    def test_blocks_of_a_covariance(self) -> None:
        """Write the matrix of two laboratories down."""
        found = assemble_block_covariance(
            (((2.0, 0.5), (0.5, 1.0)), ((3.0,),)), {(0, 1): ((0.25,), (-0.5,))}
        )
        exact = ((2.0, 0.5, 0.25), (0.5, 1.0, -0.5), (0.25, -0.5, 3.0))
        self.assertEqual(tuple(tuple(row) for row in found), exact)

    def test_sparse_matrix_with_convection(self) -> None:
        """Every row from the neighbours of its point."""
        nx, ny, b = 4, 3, 0.5
        matrix = sparse_convection_diffusion_2d(nx, ny, convection=b)
        for i in range(nx * ny):
            span = range(matrix.indptr[i], matrix.indptr[i + 1])
            entries = {matrix.indices[p]: matrix.data[p] for p in span}
            exact = {i: 4.0}
            for dx, dy, value in (
                (1, 0, -0.75),
                (-1, 0, -1.25),
                (0, 1, -1),
                (0, -1, -1),
            ):
                x, y = i % nx + dx, i // nx + dy
                if 0 <= x < nx and 0 <= y < ny:
                    exact[x + nx * y] = value
            self.assertEqual(entries, exact)

    def test_triplets_with_repeated_places(self) -> None:
        """Add the values of one place in a dictionary."""
        triplets = [(1, 2, 0.5), (0, 0, 1.0), (1, 2, 0.25), (2, 1, -3.0), (1, 0, 2.0)]
        matrix = from_triplets((3, 4), triplets)
        total: dict[tuple[int, int], float] = {}
        for i, j, value in triplets:
            total[i, j] = total.get((i, j), 0.0) + value
        entries = {
            (i, matrix.indices[p]): matrix.data[p]
            for i in range(3)
            for p in range(matrix.indptr[i], matrix.indptr[i + 1])
        }
        self.assertEqual(entries, total)

    def test_pooled_vector_in_fractions(self) -> None:
        """Mean, spread within and spread between three estimates."""
        estimates = ((1, 4), (3, 5), (2, 9))
        parts = (((2, 1), (1, 3)), ((4, 0), (0, 1)), ((3, 2), (2, 5)))
        mean = [Fraction(sum(q[i] for q in estimates), 3) for i in range(2)]
        for i, j in itertools.product(range(2), repeat=2):
            within = Fraction(sum(u[i][j] for u in parts), 3)
            between = sum((q[i] - mean[i]) * (q[j] - mean[j]) for q in estimates) / 2
            total = within + Fraction(4, 3) * between
            found = rubin_pool_vector(estimates, parts)
            self.assertAlmostEqual(found.estimate[i], float(mean[i]), delta=1e-14)
            self.assertAlmostEqual(found.total[i][j], float(total), delta=1e-14)

    def test_corners_of_a_mixture(self) -> None:
        """Try every pair of bounds and keep the points that meet all of them."""
        low = [Fraction(x, 10) for x in (1, 2, 1, 0)]
        high = [Fraction(x, 10) for x in (5, 6, 4, 3)]
        corners = set()
        for free in range(4):
            others = [i for i in range(4) if i != free]
            for ends in itertools.product((low, high), repeat=3):
                point = [Fraction(0)] * 4
                for i, end in zip(others, ends, strict=True):
                    point[i] = end[i]
                point[free] = 1 - sum(point)
                if low[free] <= point[free] <= high[free]:
                    corners.add(tuple(point))
        found = extreme_vertices(low, high)
        self.assertEqual(len(found), len(corners))
        for row, exact in zip(found, sorted(corners), strict=True):
            for x, y in zip(row, exact, strict=True):
                self.assertAlmostEqual(x, float(y), delta=1e-15)


class ProcessTests(unittest.TestCase):
    """Time series, charts and instruments."""

    def test_states_of_a_difference_equation(self) -> None:
        """Run both forms in fractions."""
        a, c = (0.5, -0.25), (0.75, 0.125)
        u = [Fraction(x, 4) for x in (4, -3, 7, 1, -6, 2, 5)]
        e = [Fraction(x, 8) for x in (1, -2, 3, 0, 4, -1, 2)]
        for delay, b in ((1, (1.0, 0.5)), (0, (2.0, 1.0, 0.5))):
            ar, gain, noise, direct = armax_to_state_space(a, b, c, delay)
            x = [Fraction(0), Fraction(0)]
            y: list[Fraction] = []
            for t in range(len(u)):
                equation = e[t]
                for i in range(1, 3):
                    if t >= i:
                        equation += Fraction(c[i - 1]) * e[t - i]
                        equation -= Fraction(a[i - 1]) * y[t - i]
                for i, weight in enumerate(b):
                    if t >= delay + i:
                        equation += Fraction(weight) * u[t - delay - i]
                out = x[0] + Fraction(direct) * u[t] + e[t]
                self.assertEqual(out, equation)
                y.append(out)
                x = [
                    (x[1] if i == 0 else 0)
                    - Fraction(ar[i]) * x[0]
                    + Fraction(gain[i]) * u[t]
                    + Fraction(noise[i]) * e[t]
                    for i in range(2)
                ]

    def test_gain_and_time_constant(self) -> None:
        """Read amplitude and angle off a complex number."""
        response = 2.5 / (1.0 + 1j * 4.0 * 0.3)
        gain, tau = first_order_parameters(4.0, abs(response), cmath.phase(response))
        self.assertAlmostEqual(gain, 2.5, delta=1e-14)
        self.assertAlmostEqual(tau, 0.3, delta=1e-15)

    def test_gradient_of_a_likelihood_with_fifty_digits(self) -> None:
        """Central differences of the normal density in the plane."""
        with decimal.localcontext() as context:
            context.prec = 50
            r = decimal.Decimal("0.1")

            def value(
                mu: decimal.Decimal, log_tau: decimal.Decimal, log_sd: decimal.Decimal
            ) -> decimal.Decimal:
                s2 = (2 * log_sd).exp()
                p = s2 + r
                q = s2 * (-decimal.Decimal("0.5") / log_tau.exp()).exp()
                x, y = decimal.Decimal("0.8") - mu, decimal.Decimal("0.3") - mu
                det = p * p - q * q
                form = (p * x * x - 2 * q * x * y + p * y * y) / det
                return -(det.ln() + form) / 2

            point = [
                decimal.Decimal("0.2"),
                decimal.Decimal(2).ln(),
                decimal.Decimal("0.7").ln(),
            ]
            h = decimal.Decimal("1e-15")
            exact = []
            for i in range(3):
                up, down = list(point), list(point)
                up[i] += h
                down[i] -= h
                exact.append(float((value(*up) - value(*down)) / (2 * h)))
            level = float(value(*point)) - math.log(2.0 * math.pi)
        found, slopes = reversion_score((1.0, 1.5), (0.8, 0.3), 0.1, 0.2, 2.0, 0.7)
        self.assertAlmostEqual(found, level, delta=1e-13)
        for x, y in zip(slopes, exact, strict=True):
            self.assertAlmostEqual(x, y, delta=1e-13)

    def test_energy_of_a_taper_in_its_band(self) -> None:
        """Integrate the squared transform over the band."""
        taper = (0.3, 0.5, math.sqrt(1.0 - 0.3**2 - 0.5**2 - 0.2**2), 0.2)

        def energy(f: float) -> float:
            total = sum(
                v * cmath.exp(-2j * math.pi * f * n) for n, v in enumerate(taper)
            )
            return abs(total) ** 2

        area = simpson(energy, -0.15, 0.15, 200)
        self.assertAlmostEqual(slepian_concentration(taper, 0.15), area, delta=1e-10)

    def test_seven_deviations_from_their_definitions(self) -> None:
        """Differences of the phase, one average at a time."""
        y = (0.3, -0.1, 0.4, 0.2, -0.5, 0.1, 0.7, -0.2, 0.3, 0.0, -0.4, 0.6)
        m, tau0 = 2, 0.5
        tau = m * tau0
        x = [0.0]
        for value in y:
            x.append(x[-1] + tau0 * value)
        n = len(x)
        found = stability_suite(y, tau0, m)
        second = [x[i + 2 * m] - 2.0 * x[i + m] + x[i] for i in range(n - 2 * m)]
        third = [
            x[i + 3 * m] - 3.0 * x[i + 2 * m] + 3.0 * x[i + m] - x[i]
            for i in range(n - 3 * m)
        ]

        def root(values: Sequence[float], factor: float) -> float:
            return math.sqrt(math.fsum(v * v for v in values) / (factor * len(values)))

        self.assertAlmostEqual(found["OADEV"], root(second, 2.0) / tau, delta=1e-14)
        self.assertAlmostEqual(found["ADEV"], root(second[::m], 2.0) / tau, delta=1e-14)
        self.assertAlmostEqual(found["OHDEV"], root(third, 6.0) / tau, delta=1e-14)
        self.assertAlmostEqual(found["HDEV"], root(third[::m], 6.0) / tau, delta=1e-14)
        means = [
            math.fsum(second[j + i] for i in range(m)) / m
            for j in range(len(second) - m + 1)
        ]
        modified = root(means, 2.0) / tau
        self.assertAlmostEqual(found["MDEV"], modified, delta=1e-14)
        self.assertAlmostEqual(
            found["TDEV"], tau * modified / math.sqrt(3.0), delta=1e-14
        )
        # the total deviation continues the phase by reflection at both ends
        longer = (
            [2.0 * x[0] - x[j] for j in range(n - 2, 0, -1)]
            + x
            + [2.0 * x[-1] - x[n - 1 - j] for j in range(1, n - 1)]
        )
        start = n - 2
        total = [
            longer[start + i - m] - 2.0 * longer[start + i] + longer[start + i + m]
            for i in range(1, n - 1)
        ]
        self.assertAlmostEqual(found["TOTDEV"], root(total, 2.0) / tau, delta=1e-14)

    def test_growth_of_a_sine_wave(self) -> None:
        """One step multiplies a sine wave by a number."""
        operator = HeatExplicitEuler1D(9, final_time=0.02, steps=10)
        r = 0.002 * 100.0
        for mode in (1, 4):
            factor = 1.0 - 4.0 * r * math.sin(mode * math.pi / 20.0) ** 2
            found = explicit_mode_growth(operator, mode)
            self.assertAlmostEqual(found, abs(factor) ** 10, delta=1e-13)

    def test_width_of_a_chart_from_an_integral_equation(self) -> None:
        """Solve for the run length with Simpson's rule instead of cells."""
        smoothing, target = 0.25, 200.0
        width = ewma_width_for_arl(smoothing, target, n_states=101)
        limit = width * math.sqrt(smoothing / (2.0 - smoothing))
        count = 60
        h = limit / count
        nodes = [-limit + i * h for i in range(2 * count + 1)]
        weights = [
            h / 3.0 * (1.0 if i in (0, 2 * count) else 4.0 if i % 2 else 2.0)
            for i in range(2 * count + 1)
        ]
        size = len(nodes)
        rows = [
            [
                float(i == j)
                - weights[j]
                * normal_density(nodes[j], (1.0 - smoothing) * nodes[i], smoothing)
                for j in range(size)
            ]
            + [1.0]
            for i in range(size)
        ]
        for k in range(size):
            for i in range(k + 1, size):
                f = rows[i][k] / rows[k][k]
                for j in range(k, size + 1):
                    rows[i][j] -= f * rows[k][j]
        lengths = [0.0] * size
        for i in reversed(range(size)):
            known = math.fsum(rows[i][j] * lengths[j] for j in range(i + 1, size))
            lengths[i] = (rows[i][size] - known) / rows[i][i]
        self.assertAlmostEqual(lengths[count] / target, 1.0, delta=2e-3)

    def test_threshold_of_a_chart_on_whole_numbers(self) -> None:
        """Solve for the run length at every threshold, beginning with one."""
        steps = ((-2, Fraction(1, 4)), (0, Fraction(1, 4)), (1, Fraction(1, 4)))
        steps += ((3, Fraction(1, 4)),)
        phi, target = Fraction(1, 5), 12

        def run_length(h: int) -> Fraction:
            """Follow the sum and the last reading until the threshold is reached."""
            states = [(c, i) for c in range(h) for i in range(len(steps))]
            place = {state: n for n, state in enumerate(states)}
            matrix = [
                [Fraction(a == b) for b in range(len(states))]
                for a in range(len(states))
            ]
            for (c, i), n in place.items():
                for j, (x, p) in enumerate(steps):
                    chance = (1 - phi) * p + (phi if i == j else 0)
                    after = max(0, c + x - 1)
                    if after < h:
                        matrix[n][place[after, j]] -= chance
            lengths = solve(matrix, [Fraction(1)] * len(states))
            return 1 + sum(
                p * lengths[place[max(0, x - 1), j]]
                for j, (x, p) in enumerate(steps)
                if max(0, x - 1) < h
            )

        h = next(h for h in range(1, 30) if run_length(h) >= target)
        found = cusum_lattice_dar1_limit(steps, phi, 1, target, side="upper")
        self.assertEqual(found, (h, run_length(h)))

    def test_codes_read_through_mixed_noise(self) -> None:
        """Differences of a normal law for three codes."""
        parts = (NoiseComponent(0.75, 0.3, 0.2), NoiseComponent(0.25, 0.8, 0.0, 0.15))
        codes, levels = (0, 1, -1), (0.1, 0.4, -0.3)
        exact = 0.0
        for k, level in zip(codes, levels, strict=True):
            low, high = 0.5 * (k - 0.5), 0.5 * (k + 0.5)
            sd = 0.3 + 0.2 * abs(level)
            one = normal_cdf((high - level) / sd) - normal_cdf((low - level) / sd)
            shifted = level + 0.15
            two = normal_cdf((high - shifted) / 0.8) - normal_cdf((low - shifted) / 0.8)
            exact += math.log(0.75 * one + 0.25 * two)
        found = quantized_log_likelihood(Quantizer(0.5), codes, levels, parts)
        self.assertAlmostEqual(found, exact, delta=1e-12)

    def test_first_effect_of_a_frailty(self) -> None:
        """Half of the second derivative at a frailty of one, with fifty digits."""
        groups = (((1.0, 2.0), (1.5, math.inf)), ((0.0, 0.5), (2.0, 2.5), (1.0, 3.0)))
        with decimal.localcontext() as context:
            context.prec = 50

            def hazard(t: float) -> decimal.Decimal:
                return (decimal.Decimal(t) / 2) ** 2

            def chance(
                group: Sequence[tuple[float, float]], z: decimal.Decimal
            ) -> decimal.Decimal:
                product = decimal.Decimal(1)
                for a, b in group:
                    after = (
                        decimal.Decimal(0) if math.isinf(b) else (-z * hazard(b)).exp()
                    )
                    product *= (-z * hazard(a)).exp() - after
                return product

            one, h = decimal.Decimal(1), decimal.Decimal("1e-15")
            exact = float(
                sum(
                    (chance(g, one + h) - 2 * chance(g, one) + chance(g, one - h))
                    / (2 * h * h * chance(g, one))
                    for g in groups
                )
            )
        records = [[IntervalOotRecord(a, b) for a, b in group] for group in groups]
        self.assertAlmostEqual(
            frailty_variance_slope(records, 2.0, 2.0), exact, delta=1e-12
        )


class DecisionTests(unittest.TestCase):
    """Costs, powers, bets and posteriors."""

    def test_futility_at_the_returned_boundary(self) -> None:
        """At the boundary the conditional power is the threshold."""
        looks, critical, drift = (0.25, 0.6, 1.0), 2.0, 3.0
        found = conditional_power_futility_boundaries(critical, looks, drift, 0.15)
        for t, z in zip(looks[:-1], found[:-1], strict=True):
            value = z * math.sqrt(t)  # the sum of the increments so far
            rest = (critical - value - drift * (1.0 - t)) / math.sqrt(1.0 - t)
            self.assertAlmostEqual(1.0 - normal_cdf(rest), 0.15, delta=1e-13)
        self.assertEqual(found[-1], critical)

    def test_cheapest_designs_by_counting(self) -> None:
        """Count the setups up until the spread is small enough."""
        between, within, setup, run, bias = 0.5, 1.5, 20.0, 3.0, 0.1

        def units(m: int, target: float) -> int:
            return next(
                a
                for a in range(1, 5000)
                if (between**2 + within**2 / m) / a + bias**2 <= target**2
            )

        points = cost_by_replicates(
            between, within, setup, run, 0.25, (1, 3, 8), shared_bias_sd=bias
        )
        for m, point in zip((1, 3, 8), points, strict=True):
            count = units(m, 0.25)
            self.assertEqual(point.units, count)
            self.assertAlmostEqual(point.cost, count * (setup + run * m), delta=1e-9)
        frontier = cost_precision_frontier(
            between, within, setup, run, (0.25, 0.4), shared_bias_sd=bias
        )
        for target, entry in zip((0.25, 0.4), frontier, strict=True):
            best = min(units(m, target) * (setup + run * m) for m in range(1, 60))
            assert entry.design is not None
            self.assertAlmostEqual(entry.design.cost, best, delta=1e-9)

    def test_variance_of_a_corrected_mean(self) -> None:
        """The precision of the offset grows with every calibration."""
        model = SharedNuisanceModel(2.0, 1.0, 0.5, 0.25)
        exact = Fraction(1, 4) + 1 / (Fraction(2) + 3 * Fraction(4))
        found = design_effective_variance(model, 4, 3)
        self.assertAlmostEqual(found, float(exact), delta=1e-15)

    def test_improvement_that_must_be_feasible(self) -> None:
        """Integrate the improvement and multiply with two normal tails."""
        gain = simpson(
            lambda f: (1.0 - f) * normal_density(f, 1.2, 0.5), 1.2 - 5.0, 1.0, 1500
        )
        exact = gain * normal_cdf((0.5 - 0.2) / 0.4) * normal_cdf((0.0 + 0.3) / 0.6)
        found = constrained_expected_improvement(
            1.2, 0.5, 1.0, (0.2, -0.3), (0.4, 0.6), thresholds=(0.5, 0.0)
        )
        self.assertAlmostEqual(found, exact, delta=1e-12)

    def test_power_of_counts_with_a_normal_cluster_effect(self) -> None:
        """Two clusters per arm: integrate over the law of the variance."""
        rates = (math.exp(1.0), math.exp(1.9))
        variance = math.fsum((g * 0.2) ** 2 + g / 5.0 for g in rates) / 2.0
        shift = (rates[1] - rates[0]) / math.sqrt(variance)
        critical = math.sqrt(2.0) * 0.95 / math.sqrt(1.0 - 0.95**2)

        def rejected(w: float) -> float:
            """Weight the power with an exponential law of ``w^2``."""
            edge = critical * w / math.sqrt(2.0)
            inside = normal_cdf(edge - shift) - normal_cdf(-edge - shift)
            return (1.0 - inside) * w * math.exp(-w * w / 2.0)

        power = simpson(rejected, 0.0, 9.0, 2000)
        found = gaussian_limit_power("count", 1.0, 0.9, 0.2, 5, 2)
        self.assertAlmostEqual(found, power, delta=1e-9)

    def test_spread_beyond_the_stated_one(self) -> None:
        """Weight the spreads with the restricted likelihood of a line."""
        x, z = (0.0, 1.0, 2.0, 3.0, 5.0), (0.1, 1.3, 1.8, 3.5, 4.9)
        u = (0.1, 0.1, 0.2, 0.1, 0.2)

        def likelihood(tau: float) -> float:
            w = [1.0 / (s * s + tau * tau) for s in u]
            sw = math.fsum(w)
            mx = math.fsum(a * b for a, b in zip(w, x, strict=True)) / sw
            mz = math.fsum(a * b for a, b in zip(w, z, strict=True)) / sw
            sxx = math.fsum(a * (b - mx) ** 2 for a, b in zip(w, x, strict=True))
            sxz = math.fsum(
                a * (b - mx) * (c - mz) for a, b, c in zip(w, x, z, strict=True)
            )
            rest = math.fsum(
                a * (c - mz - sxz / sxx * (b - mx)) ** 2
                for a, b, c in zip(w, x, z, strict=True)
            )
            return math.exp(-rest / 2.0) * math.sqrt(math.prod(w) / (sw * sxx))

        area = simpson(likelihood, 0.0, 2.0, 1000)
        mean = simpson(lambda t: t * likelihood(t), 0.0, 2.0, 1000) / area
        found = dark_uncertainty_posterior(x, z, u, 2.0)
        self.assertAlmostEqual(found.mean, mean, delta=1e-5)
        below = simpson(likelihood, 0.0, found.median, 1000) / area
        self.assertAlmostEqual(below, 0.5, delta=1e-5)

    def test_likelihood_ratio_of_a_spread_between_studies(self) -> None:
        """Maximise the restricted likelihood on a fine grid."""
        y, v = (0.1, 0.9, 0.4, 1.6, 0.2), (0.04, 0.09, 0.05, 0.08, 0.06)

        def value(t: float) -> float:
            w = [1.0 / (a + t) for a in v]
            mean = math.fsum(a * b for a, b in zip(w, y, strict=True)) / math.fsum(w)
            form = math.fsum(a * (b - mean) ** 2 for a, b in zip(w, y, strict=True))
            return (
                math.fsum(math.log(a) for a in w) - math.log(math.fsum(w)) - form
            ) / 2.0

        low, high = 0.0, 3.0
        for _ in range(12):
            step = (high - low) / 20.0
            best = max((low + i * step for i in range(21)), key=value)
            low, high = max(0.0, best - step), best + step
        ratio, tau2 = tau2_boundary_lr(y, v)
        self.assertAlmostEqual(ratio, 2.0 * (value(best) - value(0.0)), delta=1e-10)
        self.assertAlmostEqual(tau2, best, delta=1e-6)

    def test_capital_of_two_bets(self) -> None:
        """Multiply the capital reading by reading."""
        x, m, alpha = (0.6, 0.8, 0.3, 0.9, 0.7), 0.4, 0.05
        mean, variance = 0.5, 0.25
        total, squares = 0.5, 0.25
        up = down = 1.0
        martingale = 0.0
        hedged = hedged_capital_log_process(x, m, alpha)
        bernstein = empirical_bernstein_log_supermartingale(x, m, alpha)
        for t, value in enumerate(x, 1):
            plain = math.sqrt(
                2.0 * math.log(2.0 / alpha) / (variance * t * math.log(1.0 + t))
            )
            up *= 1.0 + min(plain, 0.5 / m) * (value - m)
            down *= 1.0 - min(plain, 0.5 / (1.0 - m)) * (value - m)
            bet = min(plain, 0.5)
            martingale += (
                bet * (value - m)
                - 4.0 * (value - mean) ** 2 * (-math.log(1.0 - bet) - bet) / 4.0
            )
            self.assertAlmostEqual(
                hedged[t - 1], math.log(max(up, down) / 2.0), delta=1e-13
            )
            self.assertAlmostEqual(bernstein[t - 1], martingale, delta=1e-13)
            total += value
            mean = total / (t + 1)
            squares += (value - mean) ** 2
            variance = squares / (t + 1)

    READINGS, NULL = (0.4, 1.9, -0.3, 1.1), 0.25

    def prediction(self, k: int) -> float:
        """Return the log density of reading ``k`` given the earlier ones."""
        past = self.READINGS[:k]
        centre = (2.0 * 0.5 + sum(past)) / (2.0 + k)
        mean = sum(past) / k if k else 0.0
        spread = (3.0 * 1.5**2 + sum((p - mean) ** 2 for p in past)) / (3.0 + k)
        return math.log(normal_density(self.READINGS[k], centre, math.sqrt(spread)))

    def test_predictions_from_the_past(self) -> None:
        """Mean and variance of the earlier readings predict the next one."""
        found = universal_t_log_numerator(
            self.READINGS,
            prior_mean=0.5,
            prior_scale=1.5,
            prior_weight=2.0,
            prior_df=3.0,
        )
        for k, value in enumerate(found):
            exact = sum(self.prediction(i) for i in range(k + 1))
            self.assertAlmostEqual(value, exact, delta=1e-13)

    def test_predictions_against_the_best_normal_law(self) -> None:
        """The spread of the readings about the null mean fits them best."""
        found = universal_t_log_e_process(
            self.READINGS,
            self.NULL,
            prior_mean=0.5,
            prior_scale=1.5,
            prior_weight=2.0,
            prior_df=3.0,
        )
        for k, value in enumerate(found):
            seen = self.READINGS[: k + 1]
            sd = math.sqrt(sum((p - self.NULL) ** 2 for p in seen) / (k + 1))
            best = sum(math.log(normal_density(p, self.NULL, sd)) for p in seen)
            ratio = sum(self.prediction(i) for i in range(k + 1)) - best
            self.assertAlmostEqual(value, ratio, delta=1e-13)


class LawTests(unittest.TestCase):
    """Tails, copulas and grids."""

    def test_tail_of_a_mean(self) -> None:
        """Sums over counts for two laws."""
        exact = sum(
            Fraction(math.comb(12, k))
            * Fraction(1, 4) ** k
            * Fraction(3, 4) ** (12 - k)
            for k in range(6, 13)
        )
        found = sample_mean_upper_tail(bernoulli_summand(0.25), 12, 0.25)
        self.assertAlmostEqual(found, float(exact), delta=1e-15)
        # the sum of five waiting times passes x when fewer than five events fall in it
        x = 5.0 * (1.0 + 2.0 * 0.3)
        tail = math.exp(-x) * math.fsum(x**k / math.factorial(k) for k in range(5))
        other = sample_mean_upper_tail(exponential_summand(2.0), 5, 0.3)
        self.assertAlmostEqual(other, tail, delta=1e-14)

    def test_point_of_a_copula(self) -> None:
        """The second value has a normal law that depends on the first."""
        q = [normal_quantile(w) for w in (0.3, 0.8)]
        exact = (0.3, normal_cdf(0.6 * q[0] + 0.8 * q[1]))
        found = GaussianCopula(((1.0, 0.6), (0.6, 1.0))).inverse_rosenblatt((0.3, 0.8))
        for x, y in zip(found, exact, strict=True):
            self.assertAlmostEqual(x, y, delta=1e-14)

    def test_band_for_all_bins(self) -> None:
        """Add exact probabilities of a count until the level is reached."""
        count, bins = 40, 5
        level = Fraction(1, 20) / bins
        p = Fraction(1, bins)
        steps = [
            math.comb(count, k) * p**k * (1 - p) ** (count - k)
            for k in range(count + 1)
        ]
        sums = list(itertools.accumulate(steps))
        exact = tuple(
            next(k for k, s in enumerate(sums) if s >= goal)
            for goal in (level / 2, 1 - level / 2)
        )
        self.assertEqual(simultaneous_binomial_band(count, bins, 0.95), exact)

    def test_grid_of_powers_of_two(self) -> None:
        """Every rate is twice the one before."""
        for rate, exact in zip(rate_log_grid(0.25, 8.0, 6), range(-2, 4), strict=True):
            self.assertAlmostEqual(rate, 2.0**exact, delta=1e-14)


if __name__ == "__main__":
    unittest.main()
