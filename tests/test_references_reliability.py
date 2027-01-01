"""Failure, age and motor calculations against references written out here.

Systems are resolved by listing every state in exact fractions, renewal cycles by
following each failure to the check that finds it, likelihoods by differences of
densities written out, and geometry by closed forms (ADR-0768).
"""

from __future__ import annotations

import itertools
import math
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from statistics import NormalDist

from uncertis.engineering.aerospace.debris_risk import (
    ImpactEnvironment,
    PowerLawBallisticLimit,
    PowerLawFlux,
    SingleWallShield,
    Surface,
    penetration_risk,
)
from uncertis.engineering.aerospace.engine_reliability import (
    EngineClusterModel,
    LaunchVehicleDesign,
    vehicle_outcome_probabilities,
    vehicle_reliability,
)
from uncertis.engineering.aerospace.health_monitoring import (
    EnginePhmSpec,
    predict_rul,
)
from uncertis.engineering.aerospace.power_budget import PowerDesign, power_lifetime
from uncertis.engineering.aerospace.reentry_casualty import Material, sphere_fragment
from uncertis.engineering.aerospace.shell_buckling import probabilistic_knockdown
from uncertis.engineering.aerospace.solid_motor import (
    EndBurningGrain,
    SolidMotorParameters,
    simulate_solid_motor,
)
from uncertis.engineering.reliability.directional import directional_simulation
from uncertis.engineering.reliability.model_based import ModelLimitState, form_hlrf
from uncertis.engineering.reliability.systems import series_system_bounds
from uncertis.engineering.risk.conformity.nonnormal import normal_error
from uncertis.engineering.risk.lot.common_error import lot_risks_common_error
from uncertis.engineering.risk.lot.correlated import normal_box_probability
from uncertis.engineering.systems.importance import importance_measures
from uncertis.engineering.systems.structure import SystemStructure, k_out_of_n
from uncertis.inverse.filtering.kalman import GaussianState
from uncertis.measurement.traceability.oot_check_count_detection import (
    CheckCountDetection,
    optimal_check_count_age,
)
from uncertis.measurement.traceability.oot_cure_checked import (
    CheckedReplacementCosts,
    CovariatePath,
    optimal_checked_age,
    tv_cure_weibull_scores,
)
from uncertis.measurement.traceability.oot_frailty_imperfect import (
    ImperfectCheckCosts,
    optimal_imperfect_checked_age,
)
from uncertis.measurement.traceability.oot_interval_brownian import IntervalOotRecord
from uncertis.measurement.traceability.oot_shape_replacement import (
    shape_covariate_weibull_information,
    shape_covariate_weibull_scores,
)
from uncertis.stats.distributions import Normal, Uniform
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import (
    JointInput,
    ProbabilisticModel,
    RandomInput,
)

_NORMAL = NormalDist()


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


def limit_state(response: Callable[..., float], dimension: int) -> ModelLimitState:
    """Return the event that ``response`` of standard normal inputs is not positive."""
    names = [f"u{i}" for i in range(dimension)]
    model = ProbabilisticModel(
        JointInput.independent(*(RandomInput(n, Normal(0.0, 1.0)) for n in names)),
        lambda v: {"g": response(*(v[n] for n in names))},
        (QuantityOfInterest("g", "limit state"),),
        name="limit state",
    )
    return ModelLimitState(model, "g", 0.0, "below")


class SystemTests(unittest.TestCase):
    """Systems of components and engines."""

    def test_importance_measures_of_two_out_of_three(self) -> None:
        """All eight states in exact fractions, and the cut sets by hand."""
        works = {"a": Fraction(9, 10), "b": Fraction(4, 5), "c": Fraction(7, 10)}

        def failure(
            fixed: dict[str, int], event: Callable[[dict[str, int]], bool]
        ) -> Fraction:
            total = Fraction(0)
            for state in itertools.product((0, 1), repeat=3):
                values = dict(zip("abc", state, strict=True))
                if any(values[k] != v for k, v in fixed.items()):
                    continue
                if event(values):
                    total += math.prod(
                        (
                            works[k] if v else 1 - works[k]
                            for k, v in values.items()
                            if k not in fixed
                        ),
                        start=Fraction(1),
                    )
            return total

        def down(values: dict[str, int]) -> bool:
            return sum(values.values()) < 2

        found = importance_measures(
            SystemStructure(k_out_of_n(2, "a", "b", "c")),
            {k: float(v) for k, v in works.items()},
        )
        whole = failure({}, down)
        for name in "abc":
            lost, kept = failure({name: 0}, down), failure({name: 1}, down)
            others = [k for k in "abc" if k != name]

            def in_cut(
                values: dict[str, int], name: str = name, others: list[str] = others
            ) -> bool:
                """Return whether a minimal cut set with ``name`` has failed."""
                return not values[name] and not all(values[k] for k in others)

            cut = failure({}, in_cut)
            result = found[name]
            self.assertAlmostEqual(result.birnbaum, float(lost - kept), places=14)
            self.assertAlmostEqual(
                result.criticality,
                float((lost - kept) * (1 - works[name]) / whole),
                places=14,
            )
            self.assertAlmostEqual(result.fussell_vesely, float(cut / whole), places=14)
            self.assertAlmostEqual(
                result.risk_achievement_worth, float(lost / whole), places=13
            )
            self.assertAlmostEqual(
                result.risk_reduction_worth, float(whole / kept), places=13
            )
            self.assertAlmostEqual(result.structural, 0.5, places=15)

    def test_launch_vehicle_over_all_engine_states(self) -> None:
        """A cluster of three and one upper engine, each state in fractions.

        An engine runs, fails benignly or fails with loss of the vehicle; a
        common cause stops all engines of a cluster, each in one of both ways.
        """

        def cluster(
            engines: int, needed: int, q: Fraction, beta: Fraction, c: Fraction
        ) -> tuple[Fraction, Fraction]:
            alone = (1 - beta) * q
            weight = {"ok": 1 - alone, "benign": alone * (1 - c), "loss": alone * c}
            success = loss = Fraction(0)
            for state in itertools.product(weight, repeat=engines):
                p = math.prod((weight[s] for s in state), start=1 - beta * q)
                if "loss" in state:
                    loss += p
                elif state.count("ok") >= needed:
                    success += p
            loss += beta * q * (1 - (1 - c) ** engines)
            return success, loss

        first = (3, 2, Fraction(1, 20), Fraction(1, 10), Fraction(1, 4))
        upper = (1, 1, Fraction(1, 50), Fraction(0), Fraction(1, 5))
        separation, ignition = Fraction(1, 200), Fraction(1, 100)
        design = LaunchVehicleDesign(
            EngineClusterModel(first[0], first[1], *(float(v) for v in first[2:])),
            float(separation),
            float(ignition),
            EngineClusterModel(upper[0], upper[1], *(float(v) for v in upper[2:])),
        )
        s1, l1 = cluster(*first)
        s2, l2 = cluster(*upper)
        reach = s1 * (1 - separation) * (1 - ignition)
        found = vehicle_outcome_probabilities(design)
        self.assertAlmostEqual(found["success"], float(reach * s2), places=14)
        self.assertAlmostEqual(
            found["loss_of_vehicle"], float(l1 + reach * l2), places=14
        )
        rest = 1 - reach * s2 - l1 - reach * l2
        self.assertAlmostEqual(found["loss_of_mission"], float(rest), places=14)
        self.assertAlmostEqual(
            vehicle_reliability(design), float(reach * s2), places=14
        )

    def test_series_bounds_of_three_planes(self) -> None:
        """Bounds of Ditlevsen with joint probabilities by quadrature."""
        planes = ((2.0, (1.0, 0.0)), (2.3, (0.6, 0.8)), (2.5, (-0.8, 0.6)))
        forms = [
            form_hlrf(limit_state(lambda x, y, b=b, a=a: b - a[0] * x - a[1] * y, 2))
            for b, a in planes
        ]

        def joint(i: int, j: int) -> float:
            (b, a), (c, d) = planes[i], planes[j]
            rho = a[0] * d[0] + a[1] * d[1]
            rest = NormalDist(0.0, math.sqrt(1.0 - rho * rho))
            return simpson(
                lambda z: _NORMAL.pdf(z) * rest.cdf(rho * z - c), b, b + 9.0, 800
            )

        p = [_NORMAL.cdf(-b) for b, _ in planes]
        lower = p[0] + max(0.0, p[1] - joint(1, 0))
        lower += max(0.0, p[2] - joint(2, 0) - joint(2, 1))
        upper = p[0] + p[1] - joint(1, 0) + p[2] - max(joint(2, 0), joint(2, 1))
        found = series_system_bounds(forms)
        self.assertAlmostEqual(found.ditlevsen_lower / lower, 1.0, places=7)
        self.assertAlmostEqual(found.ditlevsen_upper / upper, 1.0, places=7)
        self.assertAlmostEqual(found.unimodal_lower / p[0], 1.0, places=7)


class NormalSpaceTests(unittest.TestCase):
    """Probabilities of sets under normal laws."""

    def test_outside_of_a_sphere_in_four_dimensions(self) -> None:
        """``P(|u| > r) = exp(-r^2 / 2) (1 + r^2 / 2)``, the same on every ray."""
        radius = 3.2
        event = limit_state(lambda *u: radius**2 - math.fsum(v * v for v in u), 4)
        found = directional_simulation(event, 12, seed=1)
        exact = math.exp(-0.5 * radius**2) * (1.0 + 0.5 * radius**2)
        self.assertAlmostEqual(found.probability / exact, 1.0, places=9)
        self.assertLess(found.standard_error / exact, 1e-9)

    def test_orthant_probability_of_three_normals(self) -> None:
        """``1/8 + (asin r + asin s + asin t) / (4 pi)`` for zero means."""
        r, s, t = 0.5, -0.2, 0.3
        scale = (2.0, 0.5, 1.5)
        unit = ((1.0, r, s), (r, 1.0, t), (s, t, 1.0))
        covariance = [
            [unit[i][j] * scale[i] * scale[j] for j in range(3)] for i in range(3)
        ]
        found = normal_box_probability(
            (0.0,) * 3, covariance, (0.0,) * 3, (math.inf,) * 3
        )
        exact = 0.125 + (math.asin(r) + math.asin(s) + math.asin(t)) / (4.0 * math.pi)
        self.assertAlmostEqual(found.value, exact, places=9)

    def test_lot_with_a_common_normal_error(self) -> None:
        """Three items: one integral over the common error, one over each item."""
        mean, spread, own, shared = 0.2, 1.0, 0.25, 0.3
        low, high, accept_low, accept_high = -2.0, 2.2, -1.8, 1.9
        item, error, common = (
            NormalDist(mean, spread),
            NormalDist(0.0, own),
            NormalDist(0.0, shared),
        )
        reading = NormalDist(0.0, math.hypot(spread, own))

        def accepted(u: float) -> float:
            upper = reading.cdf(accept_high - mean - u)
            return upper - reading.cdf(accept_low - mean - u)

        def both(u: float) -> float:
            def part(q: float) -> float:
                chance = error.cdf(accept_high - q - u) - error.cdf(accept_low - q - u)
                return item.pdf(q) * chance

            return simpson(part, low, high, 200)

        ends = (-8.0 * shared, 8.0 * shared)
        accept = simpson(lambda u: common.pdf(u) * accepted(u) ** 3, *ends, 100)
        joint = simpson(lambda u: common.pdf(u) * both(u) ** 3, *ends, 100)
        conforming = (item.cdf(high) - item.cdf(low)) ** 3
        found = lot_risks_common_error(
            3,
            mean,
            spread,
            normal_error(own),
            normal_error(shared),
            lower=low,
            upper=high,
            accept_lower=accept_low,
            accept_upper=accept_high,
        )
        self.assertAlmostEqual(found.probability_accept, accept, places=9)
        self.assertAlmostEqual(found.probability_all_conforming, conforming, places=12)
        self.assertAlmostEqual(found.consumer_risk, accept - joint, places=9)
        self.assertAlmostEqual(found.producer_risk, conforming - joint, places=9)


class RenewalTests(unittest.TestCase):
    """Replacement ages, found again by a dense search."""

    eta, beta, interval = 10.0, 2.5, 1.5

    def survival(self, t: float) -> float:
        """Return the survival of the Weibull law."""
        return math.exp(-((t / self.eta) ** self.beta))

    def rate(
        self, age: float, chance: Callable[[int], float], costs: Sequence[float]
    ) -> float:
        """Return the cost per unit time, following the failures of each cell.

        ``chance(n)`` is the probability that the ``n``-th check after a failure
        finds it. The costs are those of a renewal, of a failure, of the time out
        of tolerance, and of downtime with its two lengths.
        """
        renewal, failure, undetected, down, after, planned = costs
        checks = math.floor(age / self.interval + 1e-12)
        length, found = age * self.survival(checks * self.interval), 0.0
        for cell in range(1, checks + 1):
            start, end = (cell - 1) * self.interval, cell * self.interval
            hidden = self.survival(start) - self.survival(end)
            for check in range(cell, checks + 1):
                seen = hidden * chance(check - cell + 1)
                length += check * self.interval * seen
                found += seen
                hidden -= seen
            length += age * hidden
        working = simpson(self.survival, 0.0, age, 300)
        idle = after * found + planned * (1.0 - found)
        spent = renewal + failure * (1.0 - self.survival(age))
        spent += undetected * (length - working) + down * idle
        return spent / (length + idle)

    def compare(
        self, found: object, chance: Callable[[int], float], costs: Sequence[float]
    ) -> None:
        """Check the rate at the age found, and that no age of 600 is better."""
        age, rate = found.age, found.cost_rate  # type: ignore[attr-defined]
        self.assertAlmostEqual(rate, self.rate(age, chance, costs), places=9)
        ages = [0.05 * i for i in range(10, 610)]
        ages += [k * self.interval for k in range(1, 20)]
        lowest = min(self.rate(t, chance, costs) for t in ages)
        self.assertLessEqual(rate, lowest + 1e-9)
        self.assertLess(age, 25.0)

    def test_perfect_checks(self) -> None:
        """Every failure is found at the next check."""
        costs = CheckedReplacementCosts(1.0, 6.0, 0.8)
        found = optimal_checked_age(self.interval, self.eta, self.beta, costs)
        self.compare(found, lambda n: 1.0, (1.0, 6.0, 0.8, 0.0, 0.0, 0.0))

    def test_imperfect_checks_with_downtime(self) -> None:
        """Each check finds a failure with probability 0.7."""
        costs = ImperfectCheckCosts(1.0, 6.0, 0.8, 0.5, 0.2, 0.3)
        found = optimal_imperfect_checked_age(
            self.interval, 0.7, self.eta, self.beta, costs
        )
        self.compare(found, lambda n: 0.7, (1.0, 6.0, 0.8, 0.3, 0.5, 0.2))

    def test_checks_that_learn(self) -> None:
        """The probability grows with the number of checks a failure has passed."""
        table = (0.3, 0.6, 0.9)
        costs = ImperfectCheckCosts(1.0, 6.0, 0.8, 0.5, 0.2, 0.3)
        found = optimal_check_count_age(
            self.interval, CheckCountDetection(table), self.eta, self.beta, costs
        )
        self.compare(
            found, lambda n: table[min(n, 3) - 1], (1.0, 6.0, 0.8, 0.3, 0.5, 0.2)
        )


class IntervalRecordTests(unittest.TestCase):
    """Weibull times known only between two checks."""

    bounds = ((0.0, 2.0), (1.0, 3.5), (4.0, math.inf), (2.5, 2.5), (3.0, 6.0))

    def differences(
        self, f: Callable[[Sequence[float]], float], at: Sequence[float]
    ) -> list[float]:
        """Return the slopes of ``f`` by central differences of fourth order."""
        slopes, h = [], 1e-3
        for i in range(len(at)):

            def along(step: float, i: int = i) -> float:
                return f([v + step * (k == i) for k, v in enumerate(at)])

            near, far = along(h) - along(-h), along(2.0 * h) - along(-2.0 * h)
            slopes.append((8.0 * near - far) / (12.0 * h))
        return slopes

    def test_covariates_on_scale_and_shape(self) -> None:
        """Scores and information by differences of a likelihood written out here."""
        z = (0.0, 1.0, 1.0, 0.0, 0.5)
        w = (1.0, 0.0, 1.0, 0.0, 0.3)

        def value(theta: Sequence[float]) -> float:
            total = 0.0
            for (low, high), a, b in zip(self.bounds, z, w, strict=True):
                eta = math.exp(theta[0] + theta[1] * a)
                beta = math.exp(theta[2] + theta[3] * b)

                def hazard(t: float, eta: float = eta, beta: float = beta) -> float:
                    return (t / eta) ** beta

                if low == high:
                    total += math.log(
                        beta / eta * (low / eta) ** (beta - 1.0)
                    ) - hazard(low)
                elif high == math.inf:
                    total -= hazard(low)
                else:
                    total += math.log(math.exp(-hazard(low)) - math.exp(-hazard(high)))
            return total

        theta = (1.2, -0.3, 0.4, 0.2)
        arguments = (
            [IntervalOotRecord(*b) for b in self.bounds],
            [(a,) for a in z],
            [(b,) for b in w],
            math.exp(theta[0]),
            math.exp(theta[2]),
            (theta[1],),
            (theta[3],),
        )
        scores = shape_covariate_weibull_scores(*arguments)
        for found, slope in zip(scores, self.differences(value, theta), strict=True):
            self.assertAlmostEqual(found, slope, places=9)
        information = shape_covariate_weibull_information(*arguments)
        for i in range(4):
            second = self.differences(
                lambda t, i=i: -self.differences(value, t)[i], theta
            )
            for found, slope in zip(information[i], second, strict=True):
                self.assertAlmostEqual(found, slope, places=5)

    def test_changing_covariate_and_a_cured_share(self) -> None:
        """A covariate that changes at 1.5, and a share that never fails."""
        before, after, change = (
            (0.0, 1.0, 0.0, 1.0, 0.5),
            (1.0, 1.0, 0.0, 0.2, 0.0),
            1.5,
        )

        def value(theta: Sequence[float]) -> float:
            eta, gamma, beta = math.exp(theta[0]), theta[1], math.exp(theta[2])
            cured = 1.0 / (1.0 + math.exp(-theta[3]))
            total = 0.0
            for (low, high), a, b in zip(self.bounds, before, after, strict=True):

                def hazard(t: float, a: float = a, b: float = b) -> float:
                    first = (min(t, change) / eta) ** beta
                    return math.exp(gamma * a) * first + math.exp(gamma * b) * (
                        (t / eta) ** beta - first
                    )

                if low == high:
                    speed = (
                        beta / eta * (low / eta) ** (beta - 1.0) * math.exp(gamma * b)
                    )
                    density = (1.0 - cured) * speed * math.exp(-hazard(low))
                elif high == math.inf:
                    density = cured + (1.0 - cured) * math.exp(-hazard(low))
                else:
                    density = (1.0 - cured) * (
                        math.exp(-hazard(low)) - math.exp(-hazard(high))
                    )
                total += math.log(density)
            return total

        theta = (1.3, 0.4, 0.5, -1.0)
        log_likelihood, scores = tv_cure_weibull_scores(
            [IntervalOotRecord(*b) for b in self.bounds],
            [
                CovariatePath((change,), ((a,), (b,)))
                for a, b in zip(before, after, strict=True)
            ],
            math.exp(theta[0]),
            math.exp(theta[2]),
            (theta[1],),
            cure_coefficients=(theta[3],),
        )
        self.assertAlmostEqual(log_likelihood, value(theta), places=12)
        for found, slope in zip(scores, self.differences(value, theta), strict=True):
            self.assertAlmostEqual(found, slope, places=9)


class VehicleTests(unittest.TestCase):
    """Debris, shells, batteries, motors and engines."""

    def test_penetration_risk_by_its_sum(self) -> None:
        """Two walls and four impact bins, each critical diameter written out."""
        limit = PowerLawBallisticLimit(50.0, 1.0, -0.5, 0.5, -0.5, 0.5)
        flux = PowerLawFlux(2e-6, 0.01, 2.6, None)
        walls = (("a", 12.0, 0.002), ("b", 5.0, 0.004))
        angles, shares = (0.2, 0.9), (0.6, 0.4)
        speeds, weights = (7000.0, 11000.0), (0.3, 0.7)
        environment = ImpactEnvironment.product(angles, shares, speeds, weights, 2800.0)
        found = penetration_risk(
            [
                Surface(n, a, SingleWallShield(limit, t, 2700.0), flux)
                for n, a, t in walls
            ],
            environment,
            10.0,
            flux_factor=1.3,
            limit_factor=0.9,
        )
        total = 0.0
        for _, area, thickness in walls:
            for (angle, p), (speed, q) in itertools.product(
                zip(angles, shares, strict=True), zip(speeds, weights, strict=True)
            ):
                size = (
                    50.0
                    * thickness
                    * math.sqrt(2700.0 / 2800.0 / speed * math.cos(angle))
                )
                total += area * 10.0 * 1.3 * p * q * 2e-6 * (0.9 * size / 0.01) ** -2.6
        self.assertAlmostEqual(found.expected_penetrations / total, 1.0, places=12)
        self.assertAlmostEqual(found.pnp, math.exp(-total), places=14)

    def test_knockdown_of_a_uniform_imperfection(self) -> None:
        """The quantile of a uniform law and the root of Koiter's quadratic."""
        thickness, coefficient, probability = 1.5e-3, 2.0, 0.05
        found = probabilistic_knockdown(
            Uniform(0.0, 1.0e-3), thickness, probability, coefficient
        )
        d = coefficient * (1.0 - probability) * 1.0e-3 / thickness
        self.assertAlmostEqual(
            found, 1.0 + 0.5 * d - math.sqrt(d + 0.25 * d * d), places=13
        )

    def test_power_lifetime_of_both_limits(self) -> None:
        """Each limit crosses its bound at a time known in closed form."""
        radius, mu = 6378.137 + 500.0, 398600.4418
        period = 2.0 * math.pi * math.sqrt(radius**3 / mu)
        dark = math.asin(6378.137 / radius) / math.pi * period
        bright = period - dark
        design = PowerDesign(
            altitude=500.0e3,
            beta=0.0,
            incidence_angle=0.0,
            temperature_coefficient=0.0,
            temperature_offset=0.0,
            total_strings=10,
            bus_efficiency=0.9,
            battery_capacity_wh=400.0,
            degradation_law="compound",
            fade_law="linear",
            dod_max=0.4,
            load_sunlit=200.0,
            load_eclipse=150.0,
        )
        stored = 150.0 * dark / 3600.0
        needed = 200.0 * bright / 3600.0 + stored / (0.95 * 0.9)
        cycles = 365.25 * 86400.0 / period
        for fade in (1e-6, 2e-5):
            power = needed / (600.0 * 0.9 * bright / 3600.0)
            by_array = math.log(power) / math.log(1.0 - 0.03)
            by_battery = (1.0 - stored / (400.0 * 0.95 * 0.4)) / (fade * cycles)
            found = power_lifetime(
                design,
                60.0,
                bol_power=600.0,
                degradation_rate=0.03,
                fade_rate=fade,
                charge_efficiency=0.9,
                discharge_efficiency=0.95,
            )
            self.assertAlmostEqual(found.years, min(by_array, by_battery), places=5)

    def test_end_burner_in_vacuum(self) -> None:
        """Pressure, time and impulse of a motor with a constant burning area.

        The area ratio is formed from an exit Mach number of 3, so the thrust
        coefficient needs no root.
        """
        gamma, mach, grain, throat = 1.2, 3.0, (0.1, 0.3), 0.01
        rate, exponent, speed, density = 5e-3, 0.35, 1550.0, 1750.0
        hot = 1.0 + 0.5 * (gamma - 1.0) * mach**2
        power = (gamma + 1.0) / (2.0 * (gamma - 1.0))
        ratio = (2.0 / (gamma + 1.0) * hot) ** power / mach
        drop = hot ** (-gamma / (gamma - 1.0))
        flow = math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** power
        thrust = flow * math.sqrt(
            2.0 * gamma / (gamma - 1.0) * (1.0 - drop ** ((gamma - 1.0) / gamma))
        )
        thrust += drop * ratio
        parameters = SolidMotorParameters(
            burn_rate_coefficient=rate,
            pressure_exponent=exponent,
            characteristic_velocity=speed,
            propellant_density=density,
            throat_diameter=throat,
            chamber_volume=0.01,
            expansion_ratio=ratio,
            gamma=gamma,
            reference_pressure=7e6,
            ambient_pressure=0.0,
        )
        found = simulate_solid_motor(EndBurningGrain(*grain), parameters)
        area, hole = math.pi * grain[0] ** 2, 0.25 * math.pi * throat**2
        # rho A_b a (p / p_ref)^n = p A_t / c*, solved for p.
        pressure = (density * speed * rate * area / hole / 7e6**exponent) ** (
            1.0 / (1.0 - exponent)
        )
        time = grain[1] / (rate * (pressure / 7e6) ** exponent)
        self.assertAlmostEqual(found.meop / pressure, 1.0, places=10)
        self.assertAlmostEqual(found.burn_time / time, 1.0, places=10)
        impulse = thrust * pressure * hole * time
        self.assertAlmostEqual(found.total_impulse / impulse, 1.0, places=6)

    def test_sphere_fragment(self) -> None:
        """A surface of ``pi d^2``, four times the disc that is seen."""
        metal = Material("metal", 500.0, 1700.0, 2.7e5, 0.7)
        found = sphere_fragment("ball", metal, 3.0, 0.4)
        self.assertAlmostEqual(found.surface_area, 0.16 * math.pi, places=15)

    def test_remaining_life_of_a_known_state(self) -> None:
        """Without uncertainty the life has the law of a first passage.

        ``P(T <= t) = Phi((v t - d) / s) + exp(2 v d / q) Phi(-(v t + d) / s)``
        with ``s^2 = q t`` for the distance ``d``, speed ``v`` and diffusion ``q``.
        """
        spec = EnginePhmSpec()
        zero = tuple(
            tuple(1e-22 if i == j else 0.0 for j in range(4)) for i in range(4)
        )
        state = GaussianState((0.95, 1.0, 0.93, -4e-4), zero)
        found = predict_rul(
            spec, state, failure_threshold=0.88, draws=20, discrete_correction=False
        )
        distance, speed, diffusion = 0.05, 4e-4, spec.eta_process_std**2
        for steps in (60.0, 120.0, 180.0):
            scale = math.sqrt(2.0 * diffusion * steps)
            exact = math.erfc((distance - speed * steps) / scale)
            exact += math.exp(2.0 * speed * distance / diffusion) * math.erfc(
                (speed * steps + distance) / scale
            )
            value = found.cdf(steps * spec.step_seconds)
            self.assertAlmostEqual(value, 0.5 * exact, places=6)


if __name__ == "__main__":
    unittest.main()
