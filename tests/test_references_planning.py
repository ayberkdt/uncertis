"""Sequential tests, sample sizes and values of information by enumeration.

The references are lists of every outcome, exact fractions, closed forms for two
degrees of freedom, or quadrature with its own rule. Nothing of the library
enters them (ADR-0768).
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from statistics import NormalDist

from uncertis.engineering.risk.decision.partial_evpi import nested_evsi_expectation
from uncertis.engineering.risk.decision.value_of_information import (
    lognormal_optimal_sample_size,
)
from uncertis.engineering.risk.measures.cvar_optimization import (
    mean_variance_objective,
)
from uncertis.engineering.risk.sequential.off_policy import (
    logged_bandit_data,
    self_normalized_ips,
)
from uncertis.measurement.design.information.ar1 import ar1_information
from uncertis.measurement.design.information.quantized_tails import log_bin_mass
from uncertis.measurement.design.power.assurance import (
    unknown_variance_width_assurance,
)
from uncertis.measurement.design.power.mixed_cluster_response import (
    cluster_summary_power,
)
from uncertis.measurement.design.power.mixed_informative_dropout import (
    InformativeDropout,
)
from uncertis.measurement.design.power.sample_size import shared_bias_sample_size
from uncertis.measurement.design.sequential.betting import (
    hedged_capital_confidence_sequence,
)
from uncertis.measurement.design.sequential.wald import (
    binomial_sequential_decide,
    binomial_sequential_exact,
    binomial_sequential_plan,
    normal_sequential_decide,
    normal_sequential_plan,
)
from uncertis.measurement.design.split_plot.d_optimal import split_plot_d_criterion
from uncertis.measurement.design.universal_inference.one_sided import (
    bernoulli_exact_crossing,
    one_sided_t_log_e_process,
)

_NORMAL = NormalDist()


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


def inverse(matrix: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Return the inverse of a small matrix in exact fractions."""
    n = len(matrix)
    rows = [
        [*row, *(Fraction(int(i == j)) for j in range(n))]
        for i, row in enumerate(matrix)
    ]
    for k in range(n):
        pivot = next(i for i in range(k, n) if rows[i][k] != 0)
        rows[k], rows[pivot] = rows[pivot], rows[k]
        rows[k] = [value / rows[k][k] for value in rows[k]]
        for i in range(n):
            if i != k:
                factor = rows[i][k]
                rows[i] = [
                    a - factor * b for a, b in zip(rows[i], rows[k], strict=True)
                ]
    return [row[n:] for row in rows]


def determinant(matrix: Sequence[Sequence[Fraction]]) -> Fraction:
    """Return the determinant of a small matrix by expansion along the first row."""
    if len(matrix) == 1:
        return matrix[0][0]
    return sum(
        (
            (-1) ** j
            * matrix[0][j]
            * determinant([[*r[:j], *r[j + 1 :]] for r in matrix[1:]])
            for j in range(len(matrix))
        ),
        Fraction(0),
    )


class SequentialTests(unittest.TestCase):
    """Sequential tests, by listing every path of their readings."""

    def test_binomial_outcome_law_over_all_paths(self) -> None:
        """All 1024 paths of ten readings, decided by the likelihood ratio."""
        p0, p1, alpha, beta, rate, size = 0.1, 0.4, 0.1, 0.15, 0.25, 10
        plan = binomial_sequential_plan(p0, p1, alpha=alpha, beta=beta)
        low, high = math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)
        step = (math.log((1.0 - p1) / (1.0 - p0)), math.log(p1 / p0))
        share = {"accept": 0.0, "reject": 0.0}
        cut = {"accept": 0.0, "reject": 0.0}
        mean = 0.0
        for path in itertools.product((0, 1), repeat=size):
            weight = math.prod(rate if x else 1.0 - rate for x in path)
            ratio, verdict, length = 0.0, None, size
            for n, x in enumerate(path, start=1):
                ratio += step[x]
                if ratio <= low or ratio >= high:
                    verdict, length = "accept" if ratio <= low else "reject", n
                    break
            if verdict is None:
                cut["accept" if ratio <= 0.5 * (low + high) else "reject"] += weight
            else:
                share[verdict] += weight
            mean += weight * length
            decision = binomial_sequential_decide(plan, path, size)
            self.assertEqual(decision.n, length)
            self.assertEqual(decision.truncated, verdict is None)
            if verdict is not None:
                self.assertEqual(decision.decision, verdict)
        found = binomial_sequential_exact(plan, rate, size)
        self.assertAlmostEqual(found.accept_at_boundary, share["accept"], places=13)
        self.assertAlmostEqual(found.reject_at_boundary, share["reject"], places=13)
        self.assertAlmostEqual(found.accept_at_truncation, cut["accept"], places=13)
        self.assertAlmostEqual(found.reject_at_truncation, cut["reject"], places=13)
        self.assertAlmostEqual(found.expected_sample_size, mean, places=12)

    def test_normal_decisions_by_the_ratio_of_densities(self) -> None:
        """Two hundred records, decided by the product of two normal densities."""
        plan = normal_sequential_plan(0.0, 1.0, 1.5, alpha=0.05, beta=0.1)
        low, high = math.log(0.1 / 0.95), math.log(0.9 / 0.05)
        null, other = NormalDist(0.0, 1.5), NormalDist(1.0, 1.5)
        rng = random.Random(5)
        seen = set()
        for _ in range(200):
            record = [rng.gauss(0.5, 1.5) for _ in range(12)]
            ratio, verdict, length = 1.0, None, 12
            for n, x in enumerate(record, start=1):
                ratio *= other.pdf(x) / null.pdf(x)
                if not math.exp(low) < ratio < math.exp(high):
                    verdict, length = "accept" if ratio < 1.0 else "reject", n
                    break
            last = verdict or (
                "accept" if math.log(ratio) <= 0.5 * (low + high) else "reject"
            )
            found = normal_sequential_decide(plan, record, 12)
            self.assertEqual(
                (found.decision, found.n, found.truncated),
                (last, length, verdict is None),
            )
            seen.add((last, verdict is None))
        self.assertEqual(len(seen), 4)

    def test_bernoulli_crossing_over_all_paths(self) -> None:
        """All 512 paths of nine readings, with the e-value in exact fractions.

        For a uniform prior the numerator after ``s`` successes among ``n`` is
        ``s! (n - s)! / (n + 1)!``.
        """
        true, null, size, level = Fraction(7, 10), Fraction(3, 10), 9, Fraction(1, 5)

        def value(n: int, s: int, side: str) -> Fraction:
            top = Fraction(
                math.factorial(s) * math.factorial(n - s), math.factorial(n + 1)
            )
            best = null if side == "two-sided" else min(null, Fraction(s, n))
            return top / (best**s * (1 - best) ** (n - s))

        for side in ("two-sided", "greater"):
            crossed = [Fraction(0)] * (size + 1)
            for path in itertools.product((0, 1), repeat=size):
                weight = math.prod(
                    (true if x else 1 - true for x in path), start=Fraction(1)
                )
                for n in range(1, size + 1):
                    if value(n, sum(path[:n]), side) >= 1 / level:
                        crossed[n] += weight
                        break
            total = sum(crossed)
            mean = sum(n * c for n, c in enumerate(crossed)) / total
            found = bernoulli_exact_crossing(
                float(true), float(null), size, alternative=side, alpha=float(level)
            )
            self.assertAlmostEqual(found.crossing_probability, float(total), places=13)
            self.assertAlmostEqual(found.mean_stop, float(mean), places=12)
            growth = sum(
                math.comb(size, s)
                * true**s
                * (1 - true) ** (size - s)
                * value(size, s, side)
                for s in range(size + 1)
            )
            self.assertAlmostEqual(
                found.expected_e_value / float(growth), 1.0, places=12
            )

    def test_one_sided_e_process_by_its_densities(self) -> None:
        """Predictive normal densities over the best normal density of the null.

        The numerator multiplies, for each reading, the normal density at the
        mean and the variance that the prior and the readings before it give.
        """
        data = (0.8, 1.9, -0.4, 2.2, 1.1)
        prior_mean, weight, df, scale = 0.2, 1.0, 1.0, 1.3
        found = one_sided_t_log_e_process(
            data,
            0.5,
            prior_mean=prior_mean,
            prior_scale=scale,
            prior_weight=weight,
            prior_df=df,
        )
        top = 0.0
        for n, x in enumerate(data, start=1):
            before = data[: n - 1]
            k = weight + len(before)
            centre = (weight * prior_mean + math.fsum(before)) / k
            mean = math.fsum(before) / len(before) if before else 0.0
            spread = df * scale**2 + math.fsum((v - mean) ** 2 for v in before)
            variance = spread / (df + len(before))
            top += math.log(NormalDist(centre, math.sqrt(variance)).pdf(x))
            now = data[:n]
            best = min(math.fsum(now) / n, 0.5)
            fitted = math.fsum((v - best) ** 2 for v in now) / n
            if fitted > 0.0:
                law = NormalDist(best, math.sqrt(fitted))
                bottom = math.fsum(math.log(law.pdf(v)) for v in now)
                self.assertAlmostEqual(found[n - 1], top - bottom, places=12)

    def test_hedged_capital_by_its_products(self) -> None:
        """The hull of the grid points whose capital stays below ``1 / alpha``.

        The bets are read from the result; capitals, limits and hull are formed
        here.
        """
        rng = random.Random(8)
        data = [rng.betavariate(6.0, 2.0) for _ in range(60)]
        found = hedged_capital_confidence_sequence(
            data, 0.1, grid_size=50, running_intersection=False
        )
        for t in (10, 30, 60):
            inside = []
            for j in range(51):
                m = j / 50
                up = down = 1.0
                for x, bet in zip(data[:t], found.bets, strict=False):
                    up *= 1.0 + min(bet, 0.5 / m if m > 0.0 else math.inf) * (x - m)
                    down *= 1.0 - min(bet, 0.5 / (1.0 - m) if m < 1.0 else math.inf) * (
                        x - m
                    )
                if max(0.5 * up, 0.5 * down) < 10.0:
                    inside.append(m)
            self.assertAlmostEqual(
                found.lower[t - 1], max(0.0, min(inside) - 0.02), places=12
            )
            self.assertAlmostEqual(
                found.upper[t - 1], min(1.0, max(inside) + 0.02), places=12
            )


class SampleSizeTests(unittest.TestCase):
    """Sample sizes and powers with closed forms."""

    def test_shared_bias_sample_size_by_counting_up(self) -> None:
        """The first size whose variance, as an exact fraction, meets the target."""
        for sigma, shared, target in (
            ("3", "0.5", "0.7"),
            ("1.2", "0", "0.4"),
            ("2", "0.3", "0.5"),
        ):
            s, b, u = (Fraction(v) for v in (sigma, shared, target))
            n = next(n for n in itertools.count(1) if s**2 / n + b**2 <= u**2)
            found = shared_bias_sample_size(float(s), float(b), float(u))
            self.assertEqual(found.n, n)
            self.assertAlmostEqual(
                found.achieved_u**2, float(s**2 / n + b**2), places=14
            )
        self.assertFalse(shared_bias_sample_size(1.0, 0.5, 0.5).feasible)

    def test_width_assurance_with_two_degrees_of_freedom(self) -> None:
        """For three readings the quantile of t and the law of s^2 are elementary.

        With two degrees of freedom ``t_p = (2p - 1) / sqrt(2 p (1 - p))`` and
        ``P(chi^2 <= x) = 1 - exp(-x / 2)``.
        """
        sigma, width, level = 1.4, 5.0, 0.1
        p = 1.0 - level / 2.0
        t = (2.0 * p - 1.0) / math.sqrt(2.0 * p * (1.0 - p))
        largest = (width * math.sqrt(3.0) / (2.0 * t)) ** 2
        exact = 1.0 - math.exp(-largest / sigma**2)
        found = unknown_variance_width_assurance(sigma, 3, width, alpha=level)
        self.assertAlmostEqual(found / exact, 1.0, places=12)

    def test_cluster_summary_power_of_poisson_counts(self) -> None:
        """The moments of a log-normal mean are closed, and so is the power.

        For a cluster mean of ``m`` counts with ``log rate ~ N(b, s^2)`` the
        mean is ``exp(b + s^2 / 2)`` and the variance is ``mean / m + mean^2
        (exp(s^2) - 1)``.
        """
        base, effect, spread, size, arms = 0.4, 0.5, 0.3, 12, 9
        moments = []
        for shift in (0.0, effect):
            mean = math.exp(base + shift + 0.5 * spread**2)
            moments.append((mean, mean / size + mean**2 * math.expm1(spread**2)))
        error = math.sqrt((moments[0][1] + moments[1][1]) / arms)
        shift = (moments[1][0] - moments[0][0]) / error
        z = _NORMAL.inv_cdf(0.975)
        exact = _NORMAL.cdf(shift - z) + _NORMAL.cdf(-shift - z)
        found = cluster_summary_power(
            "count", base, effect, spread, size, arms, test="wald"
        )
        self.assertAlmostEqual(found, exact, places=10)

    def test_dropout_probability(self) -> None:
        """Odds of ``exp(a + b y_before + g y_now + c arm)``, written out."""
        rule = InformativeDropout(-2.0, 0.4, 0.3, 0.7)
        for before, now, arm in ((1.0, -0.5, 0), (-2.0, 1.5, 1), (0.0, 0.0, 1)):
            odds = math.exp(-2.0 + 0.4 * before + 0.7 * now + 0.3 * arm)
            self.assertAlmostEqual(
                rule.probability(before, now, arm), odds / (1.0 + odds), places=14
            )


class InformationTests(unittest.TestCase):
    """Informations and likelihoods of designs."""

    def test_ar1_information_by_the_inverse_covariance(self) -> None:
        """For four readings the covariance is inverted in exact fractions."""
        rows = ((1, 0), (1, 2), (1, 3), (1, 7))
        rho, sigma = Fraction(1, 2), Fraction(3, 2)
        covariance = [
            [sigma**2 * rho ** abs(i - j) for j in range(4)] for i in range(4)
        ]
        weight = inverse(covariance)
        found = ar1_information(rows, float(rho), float(sigma))
        for a, b in itertools.product(range(2), repeat=2):
            exact = sum(
                rows[i][a] * weight[i][j] * rows[j][b]
                for i, j in itertools.product(range(4), repeat=2)
            )
            self.assertAlmostEqual(found[a][b], float(exact), places=12)

    def test_log_bin_mass_by_quadrature(self) -> None:
        """Mass by the trapezoid rule, derivatives by differences of it."""

        def mass(low: float, high: float, mu: float, sigma: float) -> float:
            return simpson(NormalDist(mu, sigma).pdf, low, high, 400)

        for low, high, mu, sigma in ((0.3, 0.9, 0.1, 0.5), (-2.0, -1.2, 0.4, 0.8)):
            found = log_bin_mass(low, high, mu, sigma)
            exact = mass(low, high, mu, sigma)
            self.assertAlmostEqual(found.log_mass, math.log(exact), places=12)
            h = 1e-4
            by_mu = mass(low, high, mu + h, sigma) - mass(low, high, mu - h, sigma)
            by_sigma = mass(low, high, mu, sigma + h) - mass(low, high, mu, sigma - h)
            self.assertAlmostEqual(found.d_mu, by_mu / (2.0 * h * exact), places=6)
            self.assertAlmostEqual(
                found.d_sigma, by_sigma / (2.0 * h * exact), places=6
            )

    def test_split_plot_criterion_by_the_covariance_of_the_runs(self) -> None:
        """Three whole plots of two runs: the information in exact fractions.

        With a variance ratio ``eta`` the covariance of the runs is the identity
        plus ``eta`` between runs of one whole plot.
        """
        plots = (((-1, -1), (-1, 1)), ((1, -1), (1, 1)), ((1, 1), (1, 1)))
        eta = Fraction(3, 4)
        runs = [
            (plot, (1, whole, sub, whole * sub))
            for plot, rows in enumerate(plots)
            for whole, sub in rows
        ]
        covariance = [
            [
                Fraction(int(i == j)) + (eta if a[0] == b[0] else 0)
                for j, b in enumerate(runs)
            ]
            for i, a in enumerate(runs)
        ]
        weight = inverse(covariance)
        size = range(len(runs))
        information = [
            [
                sum(
                    (
                        runs[i][1][a] * weight[i][j] * runs[j][1][b]
                        for i in size
                        for j in size
                    ),
                    Fraction(0),
                )
                for b in range(4)
            ]
            for a in range(4)
        ]
        exact = math.log(determinant(information))
        self.assertAlmostEqual(
            split_plot_d_criterion(plots, float(eta)), exact, places=12
        )


class ValueTests(unittest.TestCase):
    """Objectives, policies and values of information."""

    def test_mean_variance_objective_with_fractions(self) -> None:
        """The objective is quadratic in each loss, so a difference is exact."""
        losses = (Fraction(1), Fraction(4), Fraction(-2))
        weights = (Fraction(1, 2), Fraction(1, 8), Fraction(3, 8))
        penalty = Fraction(3, 4)

        def value(values: Sequence[Fraction]) -> Fraction:
            mean = sum(
                (p * v for p, v in zip(weights, values, strict=True)), Fraction(0)
            )
            return mean + penalty * sum(
                (p * (v - mean) ** 2 for p, v in zip(weights, values, strict=True)),
                Fraction(0),
            )

        found = mean_variance_objective(
            [float(v) for v in losses],
            float(penalty),
            weights=[float(p) for p in weights],
        )
        self.assertAlmostEqual(found.value, float(value(losses)), places=14)
        for i in range(3):
            up, down = list(losses), list(losses)
            up[i] += 1
            down[i] -= 1
            slope = (value(up) - value(down)) / 2
            self.assertAlmostEqual(found.loss_gradient[i], float(slope), places=14)

    def test_self_normalized_ips_with_fractions(self) -> None:
        """Four logged actions: weights, value and error worked out exactly."""
        records = (
            (0, 0, 1, "1/2"),
            (0, 1, 3, "1/4"),
            (1, 0, 2, "1/5"),
            (1, 1, 5, "1/2"),
        )
        target = ((Fraction(1, 4), Fraction(3, 4)), (Fraction(3, 5), Fraction(2, 5)))
        weights = [target[c][a] / Fraction(p) for c, a, _, p in records]
        total = sum(weights, Fraction(0))
        value = (
            sum((w * r[2] for w, r in zip(weights, records, strict=True)), Fraction(0))
            / total
        )
        spread = sum(
            ((w * (r[2] - value)) ** 2 for w, r in zip(weights, records, strict=True)),
            Fraction(0),
        )
        data = logged_bandit_data(
            [(c, a, float(r), float(Fraction(p))) for c, a, r, p in records],
            n_actions=2,
        )
        found = self_normalized_ips(data, lambda c: [float(v) for v in target[c]])
        self.assertAlmostEqual(found.value, float(value), places=14)
        self.assertAlmostEqual(
            found.standard_error, math.sqrt(spread) / float(total), places=14
        )
        size = total**2 / sum((w**2 for w in weights), Fraction(0))
        self.assertAlmostEqual(found.effective_sample_size, float(size), places=13)

    def test_nested_expectation_by_quadrature(self) -> None:
        """Both expectations of the nested estimators as integrals over two normals."""
        mean, prior, noise, inner = 0.3, 1.2, 0.8, 7
        tau = math.sqrt(prior**2 / (prior + noise))
        inside = math.sqrt(prior * noise / (prior + noise) / inner)
        best = NormalDist(mean, tau)
        found = nested_evsi_expectation(mean, prior, noise, inner)

        def positive(m: float) -> float:
            """Return ``P(m + e > 0)`` for the inner error ``e``."""
            return _NORMAL.cdf(m / inside)

        def part(m: float) -> float:
            """Return ``E[max(m + e, 0)]`` for the inner error ``e``."""
            return m * positive(m) + inside * _NORMAL.pdf(m / inside)

        low, high = mean - 10.0 * tau, mean + 10.0 * tau
        upper = simpson(lambda m: best.pdf(m) * part(m), low, high, 2000)
        policy = simpson(lambda m: best.pdf(m) * m * positive(m), low, high, 2000)
        value = simpson(lambda m: best.pdf(m) * m, 0.0, high, 2000)
        self.assertAlmostEqual(found.expected_upper, upper - mean, places=11)
        self.assertAlmostEqual(found.expected_policy, policy - mean, places=11)
        self.assertAlmostEqual(found.evsi, value - mean, places=11)

    def test_lognormal_sample_size_by_quadrature(self) -> None:
        """The value of every size from the quadrature over the posterior mean."""
        centre, prior, noise, limit = 0.1, 0.25, 0.6, 1.3
        unit, fixed, scale = 0.004, 0.01, 2.0
        found = lognormal_optimal_sample_size(
            centre,
            prior,
            noise,
            limit,
            max_n=15,
            cost_per_unit=unit,
            fixed_cost=fixed,
            scale=scale,
        )

        def gain(spread: float, rest: float) -> float:
            """Return the value of knowing the log up to a variance ``rest``."""
            law = NormalDist(centre, math.sqrt(spread))

            def choice(m: float) -> float:
                return law.pdf(m) * max(limit - math.exp(m + 0.5 * rest), 0.0)

            # The integrand has its kink where the posterior mean is the limit.
            kink = math.log(limit) - 0.5 * rest
            return scale * simpson(choice, centre - 10.0 * law.stdev, kink, 2000)

        now = scale * max(limit - math.exp(centre + 0.5 * prior), 0.0)
        nets = [0.0]
        for n in range(1, 16):
            error = noise / n
            rest = prior * error / (prior + error)
            nets.append(gain(prior - rest, rest) - now - fixed - unit * n)
        best = max(nets)
        self.assertEqual(found.best_n, nets.index(best))
        self.assertAlmostEqual(found.best_net_value, best, places=10)
        self.assertTrue(0 < found.best_n < 15)


if __name__ == "__main__":
    unittest.main()
