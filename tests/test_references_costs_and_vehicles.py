"""Costs, decisions, shells, engines and orbits against references written here.

Closed forms, sums over outcomes in exact fractions, quadrature with its own rule
and small steps of the equations of motion (ADR-0768).
"""

from __future__ import annotations

import itertools
import math
import unittest
from collections.abc import Callable
from fractions import Fraction
from statistics import NormalDist

from uncertis.dynamics.control.trajectory import runge_kutta_step
from uncertis.engineering.aerospace.ascent import coast_arc
from uncertis.engineering.aerospace.attitude_estimation import (
    GyroStarTrackerModel,
    steady_state_attitude_riccati,
)
from uncertis.engineering.aerospace.conjunction import foster_probability
from uncertis.engineering.aerospace.engine_reliability import (
    smallest_plan_for_producer_risk,
    weibull_demonstration_units,
)
from uncertis.engineering.aerospace.health_monitoring import (
    wiener_first_passage_quantile,
)
from uncertis.engineering.aerospace.liquid_engine import (
    PumpSpec,
    ideal_rocket_performance,
    power_balance,
)
from uncertis.engineering.aerospace.nozzle_cooling import (
    GasProperties,
    bartz_heat_transfer_coefficient,
)
from uncertis.engineering.aerospace.power_budget import (
    PowerDesign,
    battery_capacity,
    binomial_mixture_probability,
    eclipse_duration,
    orbital_period,
)
from uncertis.engineering.aerospace.shell_buckling import (
    classical_buckling_load,
    koiter_imperfection_for_knockdown,
    sp8007_buckling_load,
    sp8007_design_thickness,
    weibull_from_mean_cov,
)
from uncertis.engineering.aerospace.solid_motor import burn_rate
from uncertis.engineering.aerospace.turbopump import (
    npsh_required_from_suction_specific_speed,
    suction_specific_speed_from_dimensional,
)
from uncertis.engineering.cost.discounting import capital_recovery_factor, nominal_rate
from uncertis.engineering.cost.learning import LearningCurve
from uncertis.engineering.cost.maintenance import optimize_periodic_overhaul
from uncertis.engineering.reliability.design_points import find_design_points
from uncertis.engineering.reliability.learning import (
    bounds_satisfied,
    probability_bounds,
)
from uncertis.engineering.reliability.model_based import ModelLimitState
from uncertis.engineering.reliability.simulation import model_monte_carlo
from uncertis.engineering.risk.conformity.nonnormal import (
    global_risks_nonnormal,
    normal_error,
)
from uncertis.engineering.risk.conformity.scalar import (
    acceptance_limit_for_producer_risk,
    global_conformity_risks_relative_noise,
    specific_conformity_risks_relative_noise,
)
from uncertis.engineering.risk.conformity.two_sided import (
    TwoSidedSpec,
    two_sided_decision,
)
from uncertis.engineering.risk.decision.value_of_information import (
    beta_binomial_optimal_sample_size,
)
from uncertis.engineering.risk.hazard.extremes import gev_return_level_gradient
from uncertis.engineering.risk.measures.dro import kl_dual_objective
from uncertis.engineering.risk.measures.wasserstein_dro import wasserstein_dual_bound
from uncertis.engineering.risk.sequential.markov_decision import (
    FiniteMDP,
    action_values,
    bellman_residual,
    greedy_policy,
)
from uncertis.engineering.systems.ccf import BetaFactorGroup, normalisation
from uncertis.stats.distributions import Normal
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput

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


def limit_state(response: Callable[..., float], names: str) -> ModelLimitState:
    """Return the event that ``response`` of standard normal inputs is not positive."""
    model = ProbabilisticModel(
        JointInput.independent(*(RandomInput(n, Normal(0.0, 1.0)) for n in names)),
        lambda v: {"g": response(*(v[n] for n in names))},
        (QuantityOfInterest("g", "limit state"),),
        name="limit state",
    )
    return ModelLimitState(model, "g", 0.0, "below")


class CostTests(unittest.TestCase):
    """Annuities, learning and maintenance."""

    def test_rates_and_annuities_in_fractions(self) -> None:
        """Five payments of the factor are worth one today."""
        rate = Fraction(1, 20)
        worth = sum((1 / (1 + rate) ** k for k in range(1, 6)), Fraction(0))
        found = capital_recovery_factor(float(rate), 5)
        self.assertAlmostEqual(found, float(1 / worth), places=14)
        self.assertEqual(capital_recovery_factor(0.0, 5), 0.2)
        self.assertAlmostEqual(nominal_rate(0.04, 0.025), 1.04 * 1.025 - 1.0, places=15)

    def test_lot_by_its_integral(self) -> None:
        """Units 11 to 30 of a curve of 80 %: the integral and the exact sum."""
        curve = LearningCurve(100.0, 0.8, "unit")
        b = math.log(0.8) / math.log(2.0)
        whole = (30.5 ** (b + 1.0) - 10.5 ** (b + 1.0)) / (b + 1.0)
        found = curve.lot_midpoint_approximation(11, 30)
        self.assertAlmostEqual(found.approximate_cost, 100.0 * whole, places=9)
        exact = math.fsum(100.0 * k**b for k in range(11, 31))
        self.assertAlmostEqual(found.exact_cost, exact, places=9)
        self.assertAlmostEqual(
            found.lot_midpoint, (whole / 20.0) ** (1.0 / b), places=10
        )

    def test_overhaul_of_a_power_law(self) -> None:
        """The best interval and its rate in closed form for the shape 2.4."""
        found = optimize_periodic_overhaul(
            lambda t: (t / 10.0) ** 2.4, 5.0, 2.0, upper=60.0
        )
        interval = 10.0 * (5.0 / (1.4 * 2.0)) ** (1.0 / 2.4)
        self.assertAlmostEqual(found.interval / interval, 1.0, places=6)
        self.assertAlmostEqual(found.cost_rate, 2.4 * 5.0 / (1.4 * interval), places=10)


class DecisionTests(unittest.TestCase):
    """Conformity, robust bounds and decision processes."""

    def test_risks_with_noise_that_grows(self) -> None:
        """A flat prior on ``[0, 2]`` and an error of 8 % of the reading.

        For a flat prior the integral over the true value is a difference of two
        normal probabilities, so one integral over the reading is left.
        """
        share, limit, accept = 0.08, 1.2, 1.1

        def weight(q: float, m: float) -> float:
            return 0.5 * NormalDist(q, share * m).pdf(m) if m > 0.0 else 0.0

        measured = 1.15
        above = simpson(lambda q: weight(q, measured), limit, 2.0, 400)
        whole = above + simpson(lambda q: weight(q, measured), 0.0, limit, 400)
        found = specific_conformity_risks_relative_noise(
            lambda q: 0.5 if 0.0 <= q <= 2.0 else 0.0, share, limit, measured, 2.0
        )
        self.assertAlmostEqual(found.consumer_risk, above / whole, places=7)

        def column(m: float, low: float, high: float) -> float:
            law = NormalDist(m, share * m)
            return 0.5 * (law.cdf(high) - law.cdf(low))

        parts = [
            simpson(lambda m, c=c: column(m, *c), 1e-9, accept, 2000)
            for c in ((0.0, limit), (limit, 2.0))
        ]
        rest = [
            simpson(lambda m, c=c: column(m, *c), accept, 4.0, 2000)
            for c in ((0.0, limit), (limit, 2.0))
        ]
        total = math.fsum(parts) + math.fsum(rest)
        found = global_conformity_risks_relative_noise(
            lambda q: 0.5 if 0.0 <= q <= 2.0 else 0.0, share, limit, accept, 2.0
        )
        self.assertAlmostEqual(found.consumer_risk, parts[1] / total, places=7)
        self.assertAlmostEqual(found.producer_risk, rest[0] / total, places=7)
        # The limit for a given producer's risk gives this risk back.
        level = acceptance_limit_for_producer_risk(
            lambda q: 0.5 if 0.0 <= q <= 2.0 else 0.0,
            share,
            limit,
            found.producer_risk,
            (0.8, 1.6),
            2.0,
        )
        self.assertAlmostEqual(level, accept, places=4)

    def test_risks_of_a_normal_process(self) -> None:
        """Both risks by quadrature over the true value."""
        mean, spread, noise = 0.1, 1.0, 0.3
        item, error = NormalDist(mean, spread), NormalDist(0.0, noise)

        def accepted(q: float) -> float:
            return error.cdf(1.6 - q) - error.cdf(-1.7 - q)

        inside = simpson(lambda q: item.pdf(q) * accepted(q), -2.0, 1.8, 800)
        outside = simpson(lambda q: item.pdf(q) * accepted(q), 1.8, 6.0, 800)
        outside += simpson(lambda q: item.pdf(q) * accepted(q), -6.0, -2.0, 800)
        good = item.cdf(1.8) - item.cdf(-2.0)
        found = global_risks_nonnormal(
            mean,
            spread,
            normal_error(noise),
            lower=-2.0,
            upper=1.8,
            accept_lower=-1.7,
            accept_upper=1.6,
        )
        self.assertAlmostEqual(found.consumer_risk, outside, places=10)
        self.assertAlmostEqual(found.producer_risk, good - inside, places=10)

    def test_two_sided_decision_by_its_losses(self) -> None:
        """The smaller of both expected losses, and its action."""
        spec = TwoSidedSpec(0.0, 2.0, 10.0, 4.0, 0.0)
        for mean in (1.0, 1.9, 2.6):
            law = NormalDist(mean, 0.4)
            good = law.cdf(2.0) - law.cdf(0.0)
            accept, reject = 10.0 * (1.0 - good), 4.0 * good
            found = two_sided_decision(mean, 0.4, spec)
            self.assertAlmostEqual(found.expected_loss, min(accept, reject), places=13)
            self.assertEqual(found.action, "accept" if accept <= reject else "reject")
            self.assertAlmostEqual(
                found.nonconformance_probability, 1.0 - good, places=13
            )

    def test_sample_size_of_a_share_in_fractions(self) -> None:
        """A flat prior and the value ``max(1/3 - share, 0)``: all sums exact."""
        cost, limit = Fraction(1, 2000), Fraction(1, 3)
        nets = [Fraction(0)]
        for n in range(1, 13):
            # Every number of failures has the probability 1 / (n + 1).
            value = sum(
                (
                    max(limit - Fraction(1 + x, n + 2), Fraction(0))
                    for x in range(n + 1)
                ),
                Fraction(0),
            ) / (n + 1)
            nets.append(value - max(limit - Fraction(1, 2), Fraction(0)) - cost * n)
        found = beta_binomial_optimal_sample_size(
            1.0, 1.0, max_n=12, cost_per_unit=float(cost), break_even=float(limit)
        )
        best = max(nets)
        self.assertEqual(found.best_n, nets.index(best))
        self.assertAlmostEqual(found.best_net_value, float(best), places=13)

    def test_dual_bounds_by_hand(self) -> None:
        """A tilted mean of two losses, and a transport bound of three."""
        found = kl_dual_objective(2.0, (1.0, 3.0), (0.25, 0.75), 0.1)
        exact = 0.2 + 2.0 * math.log(0.25 * math.exp(0.5) + 0.75 * math.exp(1.5))
        self.assertAlmostEqual(found, exact, places=14)
        distances = ((0.0, 1.0, 2.0), (1.0, 0.0, 1.0), (2.0, 1.0, 0.0))
        # Rows: max(0, 2 - 1.5, 3 - 3), max(0 - 1.5, 2, 3 - 1.5), 3.
        found = wasserstein_dual_bound(
            (0.0, 2.0, 3.0), distances, (0.5, 0.25, 0.25), 0.2, 1.5
        )
        self.assertAlmostEqual(found, 1.5 * 0.2 + 0.25 + 0.5 + 0.75, places=14)

    def test_decision_process_of_two_states(self) -> None:
        """Values of both actions in both states by hand."""
        mdp = FiniteMDP(
            (((0.9, 0.1), (0.4, 0.6)), ((0.2, 0.8), (0.0, 1.0))),
            ((1.0, 0.0), (2.0, 0.5)),
            0.9,
            None,
            None,
        )
        values = (10.0, 5.0)
        exact = (
            (1.0 + 0.9 * 9.5, 2.0 + 0.9 * 6.0),
            (0.9 * 7.0, 0.5 + 0.9 * 5.0),
        )
        found = action_values(mdp, values)
        for row, line in zip(found, exact, strict=True):
            for value, entry in zip(row, line, strict=True):
                self.assertAlmostEqual(value, entry, places=13)
        self.assertEqual(greedy_policy(mdp, values), (0, 0))
        self.assertAlmostEqual(bellman_residual(mdp, values), 6.3 - 5.0, places=13)

    def test_slopes_of_a_return_level(self) -> None:
        """Differences of ``mu + s ((-ln(1 - 1/T))^-x - 1) / x``."""
        theta = (10.0, 2.0, 0.15)

        def level(mu: float, s: float, x: float) -> float:
            return mu + s * ((-math.log(1.0 - 1.0 / 50.0)) ** -x - 1.0) / x

        for i, slope in enumerate(gev_return_level_gradient(*theta, 50.0)):
            up = [v + 1e-5 * (k == i) for k, v in enumerate(theta)]
            down = [v - 1e-5 * (k == i) for k, v in enumerate(theta)]
            self.assertAlmostEqual(slope, (level(*up) - level(*down)) / 2e-5, places=5)


class ReliabilityTests(unittest.TestCase):
    """Failure probabilities and demonstration plans."""

    def test_mixture_over_failed_strings(self) -> None:
        """Six strings: the sum over their failures in fractions."""
        q = Fraction(1, 10)
        fails = [Fraction(k * k, 40) for k in range(7)]
        exact = sum(
            (math.comb(6, k) * q**k * (1 - q) ** (6 - k) * fails[k] for k in range(7)),
            Fraction(0),
        )
        found = binomial_mixture_probability(
            lambda k: float(fails[k]), 6, 0.1, tail=1e-15
        )
        self.assertAlmostEqual(found.probability, float(exact), places=14)

    def test_common_causes_of_one_component(self) -> None:
        """The orders of a group count each failure of one component once."""
        self.assertAlmostEqual(
            normalisation(BetaFactorGroup(("a", "b", "c"), 0.1)), 1.0, places=14
        )

    def test_plans_by_counting_up(self) -> None:
        """Units of a longer test, and the smallest plan for both risks."""
        # R = 0.95 at time 1; twice the time with the shape 1.5.
        survive = 0.95 ** (2.0**1.5)
        units = next(n for n in itertools.count(1) if survive**n <= 0.1)
        self.assertEqual(weibull_demonstration_units(0.95, 0.9, 1.0, 2.0, 1.5), units)

        def accepted(n: int, r: int, fail: Fraction) -> Fraction:
            return sum(
                (
                    math.comb(n, k) * fail**k * (1 - fail) ** (n - k)
                    for k in range(r + 1)
                ),
                Fraction(0),
            )

        for r in range(50):
            tests = next(
                n
                for n in itertools.count(r + 1)
                if accepted(n, r, Fraction(1, 10)) <= Fraction(1, 10)
            )
            if 1 - accepted(tests, r, Fraction(1, 50)) <= Fraction(1, 10):
                break
        found = smallest_plan_for_producer_risk(0.9, 0.9, 0.98, 0.1)
        self.assertEqual((found.tests, found.allowed_failures), (tests, r))

    def test_two_planes_have_two_design_points(self) -> None:
        """The distances 2.5 and 3 of two planes at a right angle."""
        event = limit_state(lambda x, y: min(2.5 - x, 3.0 - y), "xy")
        found = find_design_points(event, 2)
        self.assertEqual(len(found.betas), 2)
        for value, exact in zip(sorted(found.betas), (2.5, 3.0), strict=True):
            self.assertAlmostEqual(value, exact, places=4)
        exact = 1.0 - _NORMAL.cdf(2.5) * _NORMAL.cdf(3.0)
        plain = limit_state(lambda x, y: min(1.0 - x, 1.5 - y), "xy")
        draws = model_monte_carlo(plain, 20_000, seed=1)
        exact = 1.0 - _NORMAL.cdf(1.0) * _NORMAL.cdf(1.5)
        error = math.sqrt(exact * (1.0 - exact) / 20_000)
        self.assertLess(abs(draws.probability - exact), 4.0 * error)

    def test_bounds_of_predicted_signs(self) -> None:
        """Five predictions: certain, possible and impossible failures counted."""
        means, variances = (-2.0, -0.5, 0.5, 1.0, 4.0), (1.0, 1.0, 1.0, 0.01, 1.0)
        found = probability_bounds(means, variances, 1.5)
        self.assertEqual(found, (0.2, 0.4, 0.6))
        self.assertTrue(bounds_satisfied(0.38, 0.4, 0.42, 0.11))
        self.assertFalse(bounds_satisfied(0.38, 0.4, 0.42, 0.09))


class VehicleTests(unittest.TestCase):
    """Orbits, shells, engines and estimators."""

    def test_period_and_shadow(self) -> None:
        """Kepler's law, and the shadow counted along the orbit."""
        radius = _RADIUS_EARTH + 600e3
        period = 2.0 * math.pi * math.sqrt(radius**3 / _MU_EARTH)
        self.assertAlmostEqual(orbital_period(600e3) / period, 1.0, places=9)
        beta, count = 0.4, 200_000
        dark = 0
        for k in range(count):
            # The distance from the axis of the shadow, behind the Earth.
            along = (
                radius * math.cos(beta) * math.cos(2.0 * math.pi * (k + 0.5) / count)
            )
            dark += along < 0.0 and radius**2 - along**2 < _RADIUS_EARTH**2
        found = eclipse_duration(600e3, beta)
        self.assertAlmostEqual(found / period, dark / count, delta=1e-5)

    def test_battery_after_three_years(self) -> None:
        """One cycle per orbit, and a loss that grows with the count or its root."""
        cycles = 3.0 * 365.25 * 86400.0 / orbital_period(600e3)
        for law, exact in (
            ("linear", 100.0 * (1.0 - 1e-5 * cycles)),
            ("sqrt", 100.0 * (1.0 - 1e-3 * math.sqrt(cycles))),
        ):
            design = PowerDesign(
                altitude=600e3,
                beta=0.0,
                incidence_angle=0.0,
                temperature_coefficient=0.0,
                temperature_offset=0.0,
                total_strings=4,
                bus_efficiency=0.9,
                battery_capacity_wh=100.0,
                degradation_law="linear",
                fade_law=law,
                dod_max=0.4,
                load_sunlit=50.0,
                load_eclipse=50.0,
            )
            rate = 1e-5 if law == "linear" else 1e-3
            found = battery_capacity(design, 3.0, fade_rate=rate)
            self.assertAlmostEqual(found, exact, places=9)

    def test_shell_formulas(self) -> None:
        """Classical and reduced loads, the wall for a load, and an imperfection."""
        modulus, wall, radius, nu = 70e9, 2e-3, 1.0, 0.3
        classical = 2.0 * math.pi * modulus * wall**2 / math.sqrt(3.0 * (1.0 - nu**2))
        found = classical_buckling_load(modulus, wall, radius, nu)
        self.assertAlmostEqual(found / classical, 1.0, places=14)

        def reduced(t: float) -> float:
            factor = 1.0 - 0.901 * (1.0 - math.exp(-math.sqrt(radius / t) / 16.0))
            return factor * classical * (t / wall) ** 2

        found = sp8007_buckling_load(modulus, wall, radius, nu)
        self.assertAlmostEqual(found / reduced(wall), 1.0, places=14)
        needed = sp8007_design_thickness(5e5, modulus, radius, nu, safety_factor=1.4)
        self.assertAlmostEqual(reduced(needed) / 7e5, 1.0, places=9)
        # Koiter: (1 - k)^2 = c d k.
        d = koiter_imperfection_for_knockdown(0.45, 2.2)
        self.assertAlmostEqual(0.55**2, 2.2 * d * 0.45, places=14)
        law = weibull_from_mean_cov(3.0, 0.3)
        first = math.gamma(1.0 + 1.0 / law.shape)
        second = math.gamma(1.0 + 2.0 / law.shape)
        self.assertAlmostEqual(law.scale * first, 3.0, places=10)
        self.assertAlmostEqual(math.sqrt(second / first**2 - 1.0), 0.3, places=9)

    def test_pump_and_propellant_formulas(self) -> None:
        """Both conversions of the suction speed, a power law and a balance."""
        omega, flow, head = 3000.0, 0.05, 25.0
        s_star = omega * math.sqrt(flow) / (9.80665 * head) ** 0.75
        found = npsh_required_from_suction_specific_speed(
            speed=omega, volumetric_flow=flow, s_star=s_star
        )
        self.assertAlmostEqual(found, head, places=10)
        turns = omega * 60.0 / (2.0 * math.pi)
        metric = turns * math.sqrt(flow) / head**0.75
        self.assertAlmostEqual(
            suction_specific_speed_from_dimensional(metric), s_star, places=11
        )
        found = burn_rate(7e6, 4e-3, 0.35, reference_pressure=1e6)
        self.assertAlmostEqual(found, 4e-3 * 7.0**0.35, places=16)
        pumps = (PumpSpec(40.0, 1140.0, 9e6, 0.7), PumpSpec(16.0, 810.0, 11e6, 0.65))
        power = 40.0 * 9e6 / 1140.0 / 0.7 + 16.0 * 11e6 / 810.0 / 0.65
        work = 0.6 * 2200.0 * 900.0 * (1.0 - 12.0 ** (-0.1 / 1.1))
        balance = power_balance(
            pumps,
            56.0,
            specific_heat=2200.0,
            inlet_temperature=900.0,
            pressure_ratio=12.0,
            gamma=1.1,
            turbine_efficiency=0.6,
        )
        self.assertAlmostEqual(balance.pump_power / power, 1.0, places=14)
        self.assertAlmostEqual(
            balance.turbine_mass_flow / (power / work), 1.0, places=13
        )

    def test_ideal_engine_from_its_exit_mach_number(self) -> None:
        """Thrust from momentum and pressure at the exit, and the flow."""
        gamma, mach, chamber, throat, outside = 1.2, 3.2, 7e6, 0.02, 1e5
        gas = 8314.462618 / 22.0
        hot = 1.0 + 0.5 * (gamma - 1.0) * mach**2
        power = (gamma + 1.0) / (2.0 * (gamma - 1.0))
        ratio = (2.0 / (gamma + 1.0) * hot) ** power / mach
        flow = chamber * throat * math.sqrt(gamma / (gas * 3500.0))
        flow *= (2.0 / (gamma + 1.0)) ** power
        pressure = chamber * hot ** (-gamma / (gamma - 1.0))
        speed = mach * math.sqrt(gamma * gas * 3500.0 / hot)
        thrust = flow * speed + (pressure - outside) * ratio * throat
        found = ideal_rocket_performance(
            gamma=gamma,
            molecular_weight=22.0,
            chamber_temperature=3500.0,
            chamber_pressure=chamber,
            throat_area=throat,
            expansion_ratio=ratio,
            ambient_pressure=outside,
        )
        self.assertAlmostEqual(found.mass_flow / flow, 1.0, places=8)
        self.assertAlmostEqual(found.exit_mach, mach, places=10)
        self.assertAlmostEqual(found.thrust / thrust, 1.0, places=8)
        self.assertAlmostEqual(
            found.specific_impulse / (thrust / flow / 9.80665), 1.0, places=8
        )

    def test_bartz_formula(self) -> None:
        """The correlation written out for one station."""
        gas = GasProperties(1.2, 22.0, 3400.0, 9e-5, 0.8, None, 0.6)
        heat = 1.2 / 0.2 * 8314.462618 / 22.0
        z = 1.0 + 0.1 * 1.5**2
        sigma = 1.0 / ((0.5 * 900.0 / 3400.0 * z + 0.5) ** 0.68 * z**0.12)
        exact = 0.026 / 0.1**0.2 * (9e-5**0.2 * heat / 0.8**0.6) * (7e6 / 1750.0) ** 0.8
        exact *= (0.1 / 0.05) ** 0.1 * (1.0 / 1.4) ** 0.9 * sigma
        found = bartz_heat_transfer_coefficient(
            gas=gas,
            chamber_pressure=7e6,
            characteristic_velocity=1750.0,
            throat_diameter=0.1,
            curvature_radius=0.05,
            area_ratio=1.4,
            mach=1.5,
            wall_temperature=900.0,
        )
        self.assertAlmostEqual(found / exact, 1.0, places=8)

    def test_first_passage_quantile(self) -> None:
        """The law of the first passage at the quantile found."""
        d, v, s = 0.05, 4e-4, 5e-4
        for p in (0.05, 0.5, 0.99):
            t = wiener_first_passage_quantile(p, d, v, s)
            scale = s * math.sqrt(2.0 * t)
            value = math.erfc((d - v * t) / scale)
            value += math.exp(2.0 * v * d / s**2) * math.erfc((d + v * t) / scale)
            self.assertAlmostEqual(0.5 * value, p, places=9)

    def test_collision_with_a_centred_miss(self) -> None:
        """For equal variances and no miss distance ``1 - exp(-R^2 / 2 s^2)``.

        Away from the centre the value agrees with a sum over rings.
        """
        found = foster_probability((0.0, 0.0), ((400.0, 0.0), (0.0, 400.0)), 15.0)
        self.assertAlmostEqual(
            found.probability, -math.expm1(-0.5 * (15.0 / 20.0) ** 2), places=10
        )
        side, other = NormalDist(30.0, 20.0), NormalDist(0.0, 10.0)

        def strip(angle: float) -> float:
            half = 15.0 * math.cos(angle)
            return (
                side.pdf(15.0 * math.sin(angle)) * (2.0 * other.cdf(half) - 1.0) * half
            )

        exact = simpson(strip, -0.5 * math.pi, 0.5 * math.pi, 400)
        found = foster_probability((30.0, 0.0), ((400.0, 0.0), (0.0, 100.0)), 15.0)
        self.assertAlmostEqual(found.probability / exact, 1.0, places=7)

    def test_attitude_filter_at_rest(self) -> None:
        """The covariance after 4,000 steps of its recursion, written out."""
        drift, walk, reading, dt = 1e-4, 1e-5, 5e-4, 0.5
        q11 = drift**2 * dt + walk**2 * dt**3 / 3.0
        q12, q22 = -0.5 * walk**2 * dt**2, walk**2 * dt
        a, b, c = 1e-6, 0.0, 1e-6
        for _ in range(4000):
            s = a + reading**2
            a, b, c = a - a * a / s, b - a * b / s, c - b * b / s
            # F P F' + Q for F = [[1, -dt], [0, 1]].
            a, b, c = a - 2.0 * dt * b + dt * dt * c + q11, b - dt * c + q12, c + q22
        found = steady_state_attitude_riccati(
            GyroStarTrackerModel(drift, walk, reading, dt)
        )
        for value, exact in zip(
            (found.predicted_covariance[0][0], found.predicted_covariance[0][1]),
            (a, b),
            strict=True,
        ):
            self.assertAlmostEqual(value / exact, 1.0, places=9)
        self.assertAlmostEqual(found.predicted_covariance[1][1] / c, 1.0, places=9)

    def test_coasting_keeps_energy_and_momentum(self) -> None:
        """An arc of 300 s against the equations of motion in the plane."""
        height, speed, angle = 300e3, 7000.0, 0.3
        found = coast_arc(height, speed, angle, 300.0)
        x, y = 0.0, _RADIUS_EARTH + height
        u, w = speed * math.cos(angle), speed * math.sin(angle)
        step = 0.05

        def pull(a: float, b: float) -> tuple[float, float]:
            r3 = (a * a + b * b) ** 1.5
            return -_MU_EARTH * a / r3, -_MU_EARTH * b / r3

        for _ in range(6000):
            # Velocity Verlet: second order, with an error near 1e-4 m here.
            gx, gy = pull(x, y)
            u, w = u + 0.5 * step * gx, w + 0.5 * step * gy
            x, y = x + step * u, y + step * w
            gx, gy = pull(x, y)
            u, w = u + 0.5 * step * gx, w + 0.5 * step * gy
        radius = math.hypot(x, y)
        values = {"height": radius - _RADIUS_EARTH, "speed": math.hypot(u, w)}
        self.assertTrue(any(abs(v - values["height"]) < 0.1 for v in found))
        self.assertTrue(any(abs(v - values["speed"]) < 1e-3 for v in found))

    def test_runge_kutta_step_of_a_linear_equation(self) -> None:
        """One step for ``x' = -2 x + u`` is the Taylor polynomial of order four."""
        stage = runge_kutta_step(lambda t, x, u: [-2.0 * x[0] + u[0]], 0.1)
        z = -0.2
        factor = 1.0 + z + z**2 / 2.0 + z**3 / 6.0 + z**4 / 24.0
        found = stage(0, [3.0], [1.0])
        self.assertAlmostEqual(found[0], 0.5 + (3.0 - 0.5) * factor, places=14)


if __name__ == "__main__":
    unittest.main()
