"""Engineering and risk functions, each against a reference written out here.

Their contracts cited only tests of error messages or stored values. The
references are closed forms, sums over all outcomes, exact fractions, a table of
MIL-STD-882E typed from the standard, or quadrature with its own rule (ADR-0768).
"""

from __future__ import annotations

import itertools
import math
import unittest
from collections.abc import Callable
from fractions import Fraction

from uncertis.engineering.aerospace.combustion_instability import (
    ChamberConfig,
    acoustic_mode_guess,
)
from uncertis.engineering.aerospace.nozzle_cooling import (
    NozzleContour,
    conical_contour,
)
from uncertis.engineering.aerospace.shell_buckling import (
    compare_knockdowns,
    design_thickness_for_reliability,
    lognormal_from_mean_cov,
)
from uncertis.engineering.aerospace.turbopump import clausius_clapeyron_model
from uncertis.engineering.reliability.model_based import second_order_probabilities
from uncertis.engineering.risk.conformity.nonnormal import (
    GaussianItems,
    TwoSidedSpec,
    items_common_correlation,
    lookahead_decision,
)
from uncertis.engineering.risk.decision.analysis import DecisionProblem
from uncertis.engineering.risk.hazard.extremes import fit_gpd
from uncertis.engineering.risk.regions.bivariate import ConvexPolygon
from uncertis.engineering.risk.regions.retest_stopping import simulate_region_retest
from uncertis.engineering.risk.safety.hazard_matrix import (
    hazard_risk_level,
    mil_std_882e_risk_matrix,
)
from uncertis.engineering.risk.safety.register import (
    DiscreteImpact,
    Risk,
    RiskRegister,
)
from uncertis.stats.distributions import LogNormal


def normal_cdf(x: float) -> float:
    """Return the standard normal distribution function."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def normal_pdf(x: float) -> float:
    """Return the standard normal density."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


class PropulsionTests(unittest.TestCase):
    """Chamber modes, nozzle walls and vapour pressure."""

    def test_acoustic_mode_guess_solves_the_damped_oscillator(self) -> None:
        """Without a flame ``w^2 + i a w - w_m^2 = 0``, with the root that decays."""
        length, speed, damping = 0.8, 1100.0, 90.0
        for outlet, shift in (("closed", 0.0), ("open", 0.5)):
            chamber = ChamberConfig(
                length, speed, 0.1, 1.0, 1e-3, damping_rate=damping, outlet=outlet
            )
            for mode in (1, 2, 5):
                lossless = (mode - shift) * math.pi * speed / length
                guess = acoustic_mode_guess(chamber, mode)
                left = guess * guess + 1j * damping * guess - lossless**2
                self.assertLess(abs(left), 1e-11 * lossless**2)
                self.assertGreater(guess.real, 0.0)
                self.assertAlmostEqual(guess.imag, -damping / 2.0, places=12)

    def test_radius_at_is_linear_between_the_stations(self) -> None:
        """Values by hand on a wall of five stations."""
        wall = NozzleContour((0.0, 1.0, 2.0, 4.0, 5.0), (3.0, 2.0, 1.0, 2.0, 4.0), 1.0)
        expected = {0.0: 3.0, 0.25: 2.75, 2.0: 1.0, 2.5: 1.25, 4.5: 3.0, 5.0: 4.0}
        for position, radius in expected.items():
            self.assertAlmostEqual(wall.radius_at(position), radius, places=14)

    def test_conical_contour_against_plane_geometry(self) -> None:
        """Length, end radii, cone slopes and the throat arcs as circles."""
        throat, chamber, barrel, ratio = 0.05, 0.09, 0.2, 15.0
        contour = conical_contour(
            throat_radius=throat,
            chamber_radius=chamber,
            cylinder_length=barrel,
            expansion_ratio=ratio,
        )
        up, down = math.radians(30.0), math.radians(15.0)
        r_up, r_down = 1.5 * throat, 0.382 * throat
        exit_radius = throat * math.sqrt(ratio)
        before = (chamber - throat - r_up * (1.0 - math.cos(up))) / math.tan(up)
        after = (exit_radius - throat - r_down * (1.0 - math.cos(down))) / math.tan(
            down
        )
        x_throat = barrel + before + r_up * math.sin(up)
        end = x_throat + r_down * math.sin(down) + after
        self.assertAlmostEqual(contour.x_throat, x_throat, places=12)
        self.assertAlmostEqual(contour.x[-1], end, places=12)
        self.assertAlmostEqual(contour.radius[-1], exit_radius, places=12)
        self.assertAlmostEqual(contour.radius_at(0.5 * barrel), chamber, places=14)
        middle = barrel + 0.5 * before
        slope = contour.radius_at(middle + 1e-3) - contour.radius_at(middle - 1e-3)
        self.assertAlmostEqual(slope / 2e-3, -math.tan(up), places=9)
        middle = end - 0.5 * after
        slope = contour.radius_at(middle + 1e-3) - contour.radius_at(middle - 1e-3)
        self.assertAlmostEqual(slope / 2e-3, math.tan(down), places=9)
        for radius, offset in ((r_up, -0.02), (r_down, 0.003)):
            circle = throat + radius - math.sqrt(radius**2 - offset**2)
            self.assertAlmostEqual(
                contour.radius_at(x_throat + offset), circle, delta=1e-7
            )

    def test_clausius_clapeyron_model(self) -> None:
        """The reference point, and ``d ln p / dT = (L / R) / T^2``."""
        ratio = 820.0
        law = clausius_clapeyron_model(
            reference_pressure=1.0e5,
            reference_temperature=90.0,
            latent_heat_over_gas_constant=ratio,
            t_min=70.0,
            t_max=110.0,
        )
        self.assertAlmostEqual(law.pressure(90.0) / 1.0e5, 1.0, places=12)
        for warm in (75.0, 100.0):
            rise = math.log(law.pressure(warm + 1e-3) / law.pressure(warm - 1e-3))
            self.assertAlmostEqual(rise / 2e-3, ratio / warm**2, places=7)


class BucklingTests(unittest.TestCase):
    """Knockdown factors and thickness of a cylinder in compression."""

    def test_compare_knockdowns(self) -> None:
        """The root of Koiter's quadratic and the formula of SP-8007."""
        mean, cov, radius, ratios = 0.3e-3, 0.5, 1.5, (200.0, 700.0)
        slope = 2.2
        table = compare_knockdowns(
            lognormal_from_mean_cov(mean, cov), radius, ratios, 0.01, slope
        )
        spread = math.sqrt(math.log1p(cov**2))
        # The 99 % point of the standard normal law.
        amplitude = mean * math.exp(2.3263478740408408 * spread - 0.5 * spread**2)
        for ratio, koiter, nasa in zip(
            ratios, table.probabilistic, table.sp8007, strict=True
        ):
            d = slope * amplitude * ratio / radius
            root = 1.0 + 0.5 * d - math.sqrt(d + 0.25 * d * d)
            self.assertAlmostEqual(koiter, root, places=12)
            phi = math.sqrt(ratio) / 16.0
            self.assertAlmostEqual(nasa, 1.0 - 0.901 * (1.0 - math.exp(-phi)), 12)

    def test_design_thickness_without_imperfection(self) -> None:
        """With a lognormal modulus and wall the index has a closed form.

        ``P = 2 pi E t^2 / sqrt(3 (1 - nu^2))``, so ``ln P`` is normal.
        """
        modulus, s_e, cov, load, nu = 70.0e9, 0.05, 0.03, 0.6e6, 0.33
        design = design_thickness_for_reliability(
            target_probability=1e-3,
            youngs_modulus=LogNormal(math.log(modulus), s_e),
            radius=1.5,
            imperfection=0.0,
            applied_load=load,
            thickness_cov=cov,
            poisson_ratio=nu,
            lower=1.5e-3,
            upper=5.0e-3,
        )
        s_t = math.sqrt(math.log1p(cov**2))
        beta = 3.090232306167813
        factor = 2.0 * math.pi * modulus / math.sqrt(3.0 * (1.0 - nu**2))
        log_median = 0.5 * (math.log(load / factor) + beta * math.hypot(s_e, 2.0 * s_t))
        wall = math.exp(log_median + 0.5 * s_t**2)
        self.assertAlmostEqual(design.thickness / wall, 1.0, places=7)


class ReliabilityTests(unittest.TestCase):
    """Curvature corrections of the reliability index."""

    def test_second_order_probabilities_of_a_paraboloid(self) -> None:
        """``P(u_n > b + sum k_i u_i^2 / 2)`` by quadrature over the other axes."""
        beta, first, second = 3.0, 0.08, -0.04

        def inner(x: float) -> float:
            def density(y: float) -> float:
                edge = beta + 0.5 * (first * x * x + second * y * y)
                return normal_pdf(y) * normal_cdf(-edge)

            return simpson(density, -9.0, 9.0, 120) * normal_pdf(x)

        exact = simpson(inner, -9.0, 9.0, 120)
        breitung, improved = second_order_probabilities(beta, (first, second))
        self.assertLess(abs(improved / exact - 1.0), 0.006)
        self.assertLess(abs(breitung / exact - 1.0), 0.03)
        self.assertLess(abs(improved - exact), abs(breitung - exact))
        self.assertGreater(abs(normal_cdf(-beta) / exact - 1.0), 0.04)


class ConformityTests(unittest.TestCase):
    """Decisions on items and readings."""

    def test_items_common_correlation(self) -> None:
        """A covariance built from one correlation, and one that is not."""
        sd, rho = (1.0, 2.0, 0.5), 0.3
        rows = tuple(
            tuple(a * b * (1.0 if i == j else rho) for j, b in enumerate(sd))
            for i, a in enumerate(sd)
        )
        found = items_common_correlation(GaussianItems((0.0, 1.0, 2.0), rows))
        assert found is not None
        self.assertAlmostEqual(found, rho, places=14)
        other = ((1.0, 0.1, 0.2), (0.1, 1.0, 0.1), (0.2, 0.1, 1.0))
        self.assertIsNone(items_common_correlation(GaussianItems((0.0,) * 3, other)))

    def test_lookahead_decision(self) -> None:
        """The value of one more reading by quadrature over its outcome."""
        low, high, accept_loss, reject_loss, cost = 0.0, 2.0, 10.0, 4.0, 0.05

        def loss(mean: float, sd: float) -> tuple[float, float]:
            good = normal_cdf((high - mean) / sd) - normal_cdf((low - mean) / sd)
            return accept_loss * (1.0 - good), reject_loss * good

        spec = TwoSidedSpec(low, high, accept_loss, reject_loss, cost)
        seen = set()
        for mean, sd, noise in ((1.7, 0.4, 0.3), (1.0, 0.3, 0.3), (3.5, 0.5, 0.2)):
            after = sd * noise / math.hypot(sd, noise)
            move = sd * sd / math.hypot(sd, noise)

            def later(z: float, m: float = mean, s: float = after, d: float = move):
                return normal_pdf(z) * min(loss(m + d * z, s))

            gain = min(loss(mean, sd)) - simpson(later, -9.0, 9.0, 4000) - cost
            found = lookahead_decision(mean, sd, noise, spec)
            self.assertAlmostEqual(found.gain, gain, places=6)
            accept, reject = loss(mean, sd)
            stop = "accept" if accept <= reject else "reject"
            self.assertEqual(found.action, "continue" if gain > 0.0 else stop)
            seen.add(found.action)
        self.assertEqual(seen, {"continue", "accept", "reject"})

    def test_simulated_region_risks_of_a_rectangle(self) -> None:
        """One reading on a rectangle: the axes separate into normal bands."""
        half, sd, noise = (1.0, 0.8), (0.9, 0.7), (0.3, 0.4)
        corners = ((-1.0, -0.8), (1.0, -0.8), (1.0, 0.8), (-1.0, 0.8))
        box = ConvexPolygon(corners)
        count = 40_000
        found = simulate_region_retest(
            box,
            box,
            (0.0, 0.0),
            ((sd[0] ** 2, 0.0), (0.0, sd[1] ** 2)),
            ((noise[0] ** 2, 0.0), (0.0, noise[1] ** 2)),
            count,
            7,
        )
        accept = conform = both = 1.0
        for a, s, e in zip(half, sd, noise, strict=True):
            accept *= 1.0 - 2.0 * normal_cdf(-a / math.hypot(s, e))
            conform *= 1.0 - 2.0 * normal_cdf(-a / s)

            def joint(q: float, a: float = a, s: float = s, e: float = e) -> float:
                band = normal_cdf((a - q) / e) - normal_cdf((-a - q) / e)
                return normal_pdf(q / s) / s * band

            both *= simpson(joint, -a, a, 400)
        self.assertEqual(found.expected_readings, 1.0)
        for value, exact in (
            (found.probability_accept, accept),
            (found.consumer_risk, accept - both),
            (found.producer_risk, conform - both),
        ):
            error = math.sqrt(exact * (1.0 - exact) / count)
            self.assertLess(abs(value - exact), 4.0 * error)


class DecisionTests(unittest.TestCase):
    """Experiments, hazards and sums of risks."""

    def test_preposterior_with_fractions(self) -> None:
        """Value of a test for a decision, by sums of exact fractions."""
        prior = (Fraction(3, 4), Fraction(1, 4))
        payoff = ((Fraction(10), Fraction(-20)), (Fraction(0), Fraction(5)))
        table = ((Fraction(7, 8), Fraction(1, 8)), (Fraction(1, 4), Fraction(3, 4)))
        problem = DecisionProblem(
            ("launch", "wait"),
            ("good", "bad"),
            tuple(map(float, prior)),
            tuple(tuple(map(float, row)) for row in payoff),
        )
        found = problem.preposterior(
            ("green", "red"), tuple(tuple(map(float, row)) for row in table)
        )
        before = max(
            sum(p * u for p, u in zip(prior, row, strict=True)) for row in payoff
        )
        informed = Fraction(0)
        for o, label in enumerate(("green", "red")):
            joint = [p * table[s][o] for s, p in enumerate(prior)]
            values = [
                sum(j * u for j, u in zip(joint, row, strict=True)) for row in payoff
            ]
            informed += max(values)
            best = ("launch", "wait")[values.index(max(values))]
            self.assertEqual(found.decision_rule[label], best)
            self.assertAlmostEqual(
                found.outcome_probabilities[label], float(sum(joint)), places=15
            )
        self.assertEqual((before, informed), (Fraction(5, 2), Fraction(25, 4)))
        self.assertAlmostEqual(found.evsi, float(informed - before), places=14)

    def test_hazard_risk_level_against_the_standard(self) -> None:
        """Table III of MIL-STD-882E, typed from the standard."""
        table = {
            "A": "High High Serious Medium",
            "B": "High High Serious Medium",
            "C": "High Serious Medium Low",
            "D": "Serious Medium Medium Low",
            "E": "Medium Medium Medium Low",
        }
        matrix = mil_std_882e_risk_matrix()
        for level, row in table.items():
            for category, expected in enumerate(row.split(), start=1):
                self.assertEqual(hazard_risk_level(matrix, category, level), expected)

    def test_exposure_distribution_by_enumeration(self) -> None:
        """Every combination of three risks with its probability."""
        register = RiskRegister(
            (
                Risk("a", 0.4, 100.0),
                Risk("b", 0.1, 50.0),
                Risk("c", 0.5, DiscreteImpact((50.0, 200.0), (0.25, 0.75))),
            )
        )
        laws = (
            ((0.0, 0.6), (100.0, 0.4)),
            ((0.0, 0.9), (50.0, 0.1)),
            ((0.0, 0.5), (50.0, 0.125), (200.0, 0.375)),
        )
        totals: dict[float, float] = {}
        for atoms in itertools.product(*laws):
            total = sum(value for value, _ in atoms)
            weight = math.prod(p for _, p in atoms)
            totals[total] = totals.get(total, 0.0) + weight
        found = register.exposure_distribution()
        self.assertEqual(found.values, tuple(sorted(totals)))
        for value, p in zip(found.values, found.probabilities, strict=True):
            self.assertAlmostEqual(p, totals[value], places=15)

    def test_fit_gpd_against_the_profile_in_one_number(self) -> None:
        """Grimshaw's reduction: with ``t = xi / sigma`` the shape is a mean."""
        data = [0.11, 0.25, 0.4, 0.47, 0.8, 1.02, 1.4, 1.9, 2.3, 3.1, 4.4, 7.9]

        def profile(t: float) -> float:
            shape = math.fsum(math.log1p(t * y) for y in data) / len(data)
            return -len(data) * (math.log(shape / t) + shape + 1.0)

        low, high = 1e-3, 5.0
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(120):
            left, right = high - ratio * (high - low), low + ratio * (high - low)
            if profile(left) > profile(right):
                high = right
            else:
                low = left
        t = 0.5 * (low + high)
        shape = math.fsum(math.log1p(t * y) for y in data) / len(data)
        fit = fit_gpd(data)
        self.assertTrue(fit.converged)
        self.assertAlmostEqual(fit.xi, shape, places=5)
        self.assertAlmostEqual(fit.sigma, shape / t, places=5)
        self.assertAlmostEqual(fit.log_likelihood, profile(t), places=9)


if __name__ == "__main__":
    unittest.main()
