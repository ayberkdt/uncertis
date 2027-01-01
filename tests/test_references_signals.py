"""Records, clocks and rotations against definitions written out here.

Transforms are formed from their defining sums, fits from normal equations in
exact fractions or from a search of the test, and times with the calendar of the
standard library (ADR-0768).
"""

from __future__ import annotations

import cmath
import datetime
import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction

from uncertis.measurement.data.structural_chain import rayleigh_coefficients
from uncertis.measurement.design.metrology.joint_calibration import (
    LinearStateSpaceModel,
    state_space_negative_log_likelihood,
)
from uncertis.measurement.dynamics.armax import output_error_fit, sections_from_zpk
from uncertis.measurement.dynamics.arx import arx_fit
from uncertis.measurement.estimation.fusion_student_t import solve_dof_equation
from uncertis.measurement.frames.attitude_interpolation import rotation_vector_of
from uncertis.measurement.frames.leap_seconds import utc_text_to_tai
from uncertis.measurement.frames.posix_time_zone import local_to_utc, parse_posix_tz
from uncertis.measurement.frames.rotations import Quaternion
from uncertis.measurement.quality_control.monitor_baseline_ar1 import fit_ar1
from uncertis.measurement.signal.signal import dft
from uncertis.stats.timeseries.garch import garch_log_likelihood

_EULER_GAMMA = 0.5772156649015329


def solve(
    matrix: Sequence[Sequence[Fraction]], right: Sequence[Fraction]
) -> tuple[list[Fraction], Fraction]:
    """Return the solution of a small system and the determinant, exactly."""
    n = len(right)
    rows = [[*row, b] for row, b in zip(matrix, right, strict=True)]
    det = Fraction(1)
    for k in range(n):
        pivot = next(i for i in range(k, n) if rows[i][k] != 0)
        if pivot != k:
            rows[k], rows[pivot] = rows[pivot], rows[k]
            det = -det
        det *= rows[k][k]
        for i in range(n):
            if i != k:
                factor = rows[i][k] / rows[k][k]
                rows[i] = [
                    a - factor * b for a, b in zip(rows[i], rows[k], strict=True)
                ]
    return [rows[i][n] / rows[i][i] for i in range(n)], det


def golden(f: Callable[[float], float], low: float, high: float) -> float:
    """Return the point of the largest value of ``f`` by a golden-section search."""
    share = 0.5 * (math.sqrt(5.0) - 1.0)
    while high - low > 1e-10:
        left, right = high - share * (high - low), low + share * (high - low)
        if f(left) < f(right):
            low = left
        else:
            high = right
    return 0.5 * (low + high)


class TransformTests(unittest.TestCase):
    """Transforms and digital filters."""

    def test_dft_by_its_defining_sum(self) -> None:
        """Lengths with and without a fast algorithm, real and complex records."""
        rng = random.Random(1)
        for n in (1, 2, 7, 12, 16, 15):
            for real in (True, False):
                data = [
                    complex(rng.gauss(0, 1), 0.0 if real else rng.gauss(0, 1))
                    for _ in range(n)
                ]
                found = dft(data)
                for k in range(n):
                    exact = sum(
                        x * cmath.exp(-2j * math.pi * ((j * k) % n) / n)
                        for j, x in enumerate(data)
                    )
                    self.assertLess(abs(found[k] - exact), 1e-13)

    def test_sections_from_zpk_by_their_transfer_function(self) -> None:
        """At four points the product of the sections is the product of the roots."""
        zeros = (0.5 + 0.4j, 0.5 - 0.4j, -0.9)
        poles = (0.3 + 0.6j, 0.3 - 0.6j, 0.8, -0.2, 0.1)
        sections = sections_from_zpk(zeros, poles, 2.5)
        for z in (1.0, -1.0, cmath.exp(0.7j), 1.4 * cmath.exp(2.0j)):
            exact = 2.5 + 0j
            for root in zeros:
                exact *= 1.0 - root / z
            for root in poles:
                exact /= 1.0 - root / z
            found = 1.0 + 0j
            for s in sections:
                found *= (s.b[0] + s.b[1] / z + s.b[2] / z**2) / (
                    1.0 + s.a[0] / z + s.a[1] / z**2
                )
            self.assertLess(abs(found / exact - 1.0), 1e-13)

    def test_rayleigh_coefficients_give_both_ratios(self) -> None:
        """``zeta = alpha / (2 w) + beta w / 2`` at both frequencies."""
        alpha, beta = rayleigh_coefficients(12.0, 0.02, 45.0, 0.05)
        for omega, ratio in ((12.0, 0.02), (45.0, 0.05)):
            self.assertAlmostEqual(
                alpha / (2.0 * omega) + beta * omega / 2.0, ratio, places=15
            )


class SeriesTests(unittest.TestCase):
    """Models of records and their likelihoods."""

    def test_arx_fit_by_exact_normal_equations(self) -> None:
        """Nine readings and two coefficients, solved in fractions."""
        u = (1, 0, 2, -1, 3, 1, 0, -2, 1)
        y = (0, 2, 1, 4, 0, 5, 4, 1, -3)
        rows = [(Fraction(-y[t - 1]), Fraction(u[t - 1])) for t in range(1, 9)]
        target = [Fraction(y[t]) for t in range(1, 9)]
        gram = [[sum(r[i] * r[j] for r in rows) for j in range(2)] for i in range(2)]
        right = [
            sum(r[i] * b for r, b in zip(rows, target, strict=True)) for i in range(2)
        ]
        theta, det = solve(gram, right)
        rest = sum(
            (b - r[0] * theta[0] - r[1] * theta[1]) ** 2
            for r, b in zip(rows, target, strict=True)
        )
        found = arx_fit(y, u, 1, 1)
        self.assertAlmostEqual(found.a[0], float(theta[0]), places=13)
        self.assertAlmostEqual(found.b[0], float(theta[1]), places=13)
        self.assertAlmostEqual(found.residual_variance, float(rest / 6), places=12)
        self.assertAlmostEqual(
            found.covariance[0][1], float(-rest / 6 * gram[0][1] / det), places=13
        )

    def test_output_error_fit_is_a_minimum(self) -> None:
        """A noisy record of ``w_t = b u_(t-1) - f w_(t-1)``, simulated here.

        The sum of squares at the estimate is below its values at eight points
        around it, and without noise both coefficients come back.
        """
        rng = random.Random(3)
        u = [rng.choice((-1.0, 1.0)) for _ in range(120)]

        def simulate(b: float, f: float) -> list[float]:
            w = [0.0]
            for t in range(1, len(u)):
                w.append(b * u[t - 1] - f * w[-1])
            return w

        clean = simulate(0.7, -0.6)
        exact = output_error_fit(clean, u, 1, 1)
        self.assertAlmostEqual(exact.b[0], 0.7, places=10)
        self.assertAlmostEqual(exact.f[0], -0.6, places=10)
        noisy = [w + rng.gauss(0.0, 0.1) for w in clean]
        fit = output_error_fit(noisy, u, 1, 1)

        def loss(b: float, f: float) -> float:
            return math.fsum(
                (y - w) ** 2 for y, w in zip(noisy, simulate(b, f), strict=True)
            )

        best = loss(fit.b[0], fit.f[0])
        self.assertAlmostEqual(
            fit.residual_variance, best / (fit.n_rows - 2), places=12
        )
        for db, df in itertools.product((-1e-4, 0.0, 1e-4), repeat=2):
            if (db, df) != (0.0, 0.0):
                self.assertGreater(loss(fit.b[0] + db, fit.f[0] + df), best)

    def test_fit_ar1_by_a_search_over_the_dense_likelihood(self) -> None:
        """Mean, variance and correlation of 40 readings by a search in ``phi``.

        The likelihood is a product of the law of the first reading and of the
        laws of the steps.
        """
        rng = random.Random(11)
        x = [3.0 + rng.gauss(0.0, 2.0)]
        for _ in range(39):
            x.append(
                3.0
                + 0.55 * (x[-1] - 3.0)
                + rng.gauss(0.0, 2.0 * math.sqrt(1 - 0.55**2))
            )
        n = len(x)

        def profile(phi: float) -> tuple[float, float, float]:
            rest = 1.0 - phi * phi
            steps = [b - phi * a for a, b in itertools.pairwise(x)]
            top = x[0] + math.fsum(steps) * (1.0 - phi) / rest
            mean = top / (1.0 + (n - 1) * (1.0 - phi) ** 2 / rest)
            q = (x[0] - mean) ** 2
            q += math.fsum((s - (1.0 - phi) * mean) ** 2 for s in steps) / rest
            value = -0.5 * n * (math.log(2.0 * math.pi * q / n) + 1.0)
            return value - 0.5 * (n - 1) * math.log(rest), mean, q / n

        phi = golden(lambda p: profile(p)[0], 0.0, 0.95)
        value, mean, variance = profile(phi)
        fit = fit_ar1(x)
        self.assertAlmostEqual(fit.phi, phi, places=6)
        self.assertAlmostEqual(fit.mean, mean, places=6)
        self.assertAlmostEqual(fit.variance, variance, places=5)
        self.assertAlmostEqual(fit.log_likelihood, value, places=10)

    def test_garch_log_likelihood_by_its_recursion(self) -> None:
        """A GARCH(1, 1) record with normal and with Student-t shocks."""
        rng = random.Random(4)
        series = [rng.gauss(0.1, 1.0) for _ in range(30)]
        mean, omega, alpha, beta, dof = 0.05, 0.2, 0.15, 0.7, 6.5
        shocks = [y - mean for y in series]
        start = math.fsum(e * e for e in shocks) / len(shocks)
        before, variance = start, start
        normal = student = 0.0
        scale = math.gamma(0.5 * (dof + 1.0)) / math.gamma(0.5 * dof)
        scale /= math.sqrt(math.pi * (dof - 2.0))
        for e in shocks:
            variance = omega + alpha * before + beta * variance
            normal += math.log(
                math.exp(-0.5 * e * e / variance) / math.sqrt(2.0 * math.pi * variance)
            )
            power = (1.0 + e * e / ((dof - 2.0) * variance)) ** (-0.5 * (dof + 1.0))
            student += math.log(scale * power / math.sqrt(variance))
            before = e * e
        arguments = (series, mean, omega, (alpha,), (beta,))
        self.assertAlmostEqual(garch_log_likelihood(*arguments), normal, places=11)
        found = garch_log_likelihood(*arguments, distribution="t", shape=dof)
        self.assertAlmostEqual(found, student, places=11)

    def test_state_space_likelihood_by_its_dense_covariance(self) -> None:
        """One state, four readings and an offset, solved in exact fractions."""
        a, h, q, s = Fraction(4, 5), Fraction(2), Fraction(3, 10), Fraction(1, 5)
        readings = (Fraction(1), Fraction(3), Fraction(5, 2), Fraction(-1))
        model = LinearStateSpaceModel(
            ((float(a),),), (float(h),), float(s), ((float(q),),)
        )
        value = state_space_negative_log_likelihood(model, [float(z) for z in readings])
        covariance = [
            [
                (s if t == r else 0)
                + sum(
                    (
                        h * a ** (t - j - 1) * q * a ** (r - j - 1) * h
                        for j in range(min(t, r))
                    ),
                    Fraction(0),
                )
                for r in range(4)
            ]
            for t in range(4)
        ]
        for start, offset in (
            (Fraction(1, 2), Fraction(1, 4)),
            (Fraction(-1), Fraction(2)),
        ):
            rest = [z - h * a**t * start - offset for t, z in enumerate(readings)]
            weighted, det = solve(covariance, rest)
            square = sum(
                (r * w for r, w in zip(rest, weighted, strict=True)), Fraction(0)
            )
            exact = 0.5 * (float(square) + math.log(det)) + 2.0 * math.log(
                2.0 * math.pi
            )
            self.assertAlmostEqual(
                value((float(start), float(offset))), exact, places=12
            )

    def test_dof_equation_at_known_digammas(self) -> None:
        """``psi(1/2)``, ``psi(1)`` and ``psi(2)`` are known in closed form."""
        for dof, digamma in (
            (1.0, -_EULER_GAMMA - 2.0 * math.log(2.0)),
            (2.0, -_EULER_GAMMA),
            (4.0, 1.0 - _EULER_GAMMA),
        ):
            statistic = digamma - math.log(0.5 * dof) - 1.0
            self.assertAlmostEqual(solve_dof_equation(statistic), dof, places=11)


class ClockTests(unittest.TestCase):
    """Calendar times and rotations."""

    def test_utc_text_against_the_calendar_of_python(self) -> None:
        """Days counted by ``datetime``, and the published offsets 32 and 37."""
        epoch = datetime.datetime(1900, 1, 1)
        for moment, offset in (
            (datetime.datetime(2000, 2, 29, 12, 30, 15), 32),
            (datetime.datetime(2026, 10, 5, 3, 4, 5), 37),
        ):
            found = utc_text_to_tai(moment.isoformat() + "Z")
            self.assertEqual(found.seconds, (moment - epoch).total_seconds() + offset)

    def test_local_times_around_both_changes(self) -> None:
        """Central Europe in 2024: clocks change at 01:00 UTC on two Sundays."""
        zone = parse_posix_tz("CET-1CEST,M3.5.0,M10.5.0/3")

        def utc(*parts: int) -> int:
            return int(datetime.datetime(*parts, tzinfo=datetime.UTC).timestamp())

        winter = local_to_utc(zone, 2024, 1, 15, 12)
        self.assertEqual(winter.instants, (utc(2024, 1, 15, 11),))
        summer = local_to_utc(zone, 2024, 7, 15, 12)
        self.assertEqual(summer.instants, (utc(2024, 7, 15, 10),))
        twice = local_to_utc(zone, 2024, 10, 27, 2, 30)
        self.assertEqual(
            twice.instants, (utc(2024, 10, 27, 0, 30), utc(2024, 10, 27, 1, 30))
        )
        never = local_to_utc(zone, 2024, 3, 31, 2, 30)
        self.assertEqual(
            never.instants, (utc(2024, 3, 31, 1, 30), utc(2024, 3, 31, 0, 30))
        )
        self.assertEqual(len({winter.status, twice.status, never.status}), 3)

    def test_rotation_vector_of_an_axis_and_an_angle(self) -> None:
        """A quaternion built from axis and angle gives both back, with either sign."""
        axis = (2.0 / 7.0, -3.0 / 7.0, 6.0 / 7.0)
        for angle in (1e-9, 0.8, 3.1):
            half = math.sin(0.5 * angle)
            for sign in (1.0, -1.0):
                q = Quaternion(
                    sign * math.cos(0.5 * angle), *(sign * half * n for n in axis)
                )
                for value, n in zip(rotation_vector_of(q), axis, strict=True):
                    self.assertAlmostEqual(value / angle, n, places=14)


if __name__ == "__main__":
    unittest.main()
