"""Clocks, attitudes, covariances and reliability records, written out here.

Dates use the calendar of the standard library, matrices their definitions, and
likelihoods quadrature over what is not seen, with differences for their slopes
(ADR-0768).
"""

from __future__ import annotations

import cmath
import datetime
import itertools
import math
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from statistics import NormalDist

from uncertis.measurement.calibration.calibration_gain_cubic import cubic_gain_fit
from uncertis.measurement.calibration.calibration_gain_eiv import (
    eiv_gain_gradient,
    eiv_gain_negative_log_likelihood,
    eiv_gain_observed_information,
)
from uncertis.measurement.calibration.calibration_models import origin_line_fit
from uncertis.measurement.comparison.proficiency import classify_score
from uncertis.measurement.data.laboratories import node_energy_balance
from uncertis.measurement.data.quality import interpolate_with_covariance
from uncertis.measurement.data.structural_chain import ThreeDofChain
from uncertis.measurement.design.blocking.mixture_crossover import (
    from_pseudo_components,
)
from uncertis.measurement.design.factorial.mixed_aberration import (
    is_hadamard,
    orthonormal_contrasts,
)
from uncertis.measurement.design.factorial.mixtures import (
    check_mixture,
    pseudo_components,
    simplex_centroid,
)
from uncertis.measurement.design.factorial.two_level import paley_conference_matrix
from uncertis.measurement.design.factorial.word_length_pattern import j_characteristic
from uncertis.measurement.design.information.heteroscedastic import (
    HeteroscedasticModel,
    heteroscedastic_log_density,
    heteroscedastic_score,
    point_information,
)
from uncertis.measurement.design.information.quantized import subtractive_density
from uncertis.measurement.design.sequential.confidence_sequences import (
    normal_mean_e_process,
)
from uncertis.measurement.design.sequential.wald import conditional_power
from uncertis.measurement.design.universal_inference.gamma_negative_binomial import (
    gamma_rate_log_numerator,
    negative_binomial_e_process,
)
from uncertis.measurement.design.universal_inference.rates import (
    exponential_e_process,
    poisson_e_process,
)
from uncertis.measurement.dynamics.deconvolution_filter_design import (
    butterworth_lowpass,
    rational_sensor_response,
)
from uncertis.measurement.dynamics.timing_calibration import first_order_response
from uncertis.measurement.dynamics.timing_transient import step_response_sensitivities
from uncertis.measurement.dynamics.timing_uncertainty import delay_phase_uncertainty
from uncertis.measurement.dynamics.tv_reconstruction import tv_objective
from uncertis.measurement.estimation.fusion import random_walk_riccati
from uncertis.measurement.frames.attitude_trajectory import euler_rate_matrix
from uncertis.measurement.frames.date_forms import (
    format_reduced_date,
    month_interval,
    parse_ordinal_date,
)
from uncertis.measurement.frames.earth_time import (
    besselian_year,
    mjd_of_utc,
    ut2_minus_ut1,
)
from uncertis.measurement.frames.leap_seconds import (
    UtcCalendar,
    tai_to_utc_calendar,
    utc_text_to_tai,
)
from uncertis.measurement.frames.posix_time_zone import unix_seconds_from_civil
from uncertis.measurement.frames.rotations import rotation_to_quaternion
from uncertis.measurement.frames.sidereal_time import (
    local_sidereal_time,
    polar_motion_longitude_degrees,
)
from uncertis.measurement.frames.time_calendar import (
    offset_text_to_tai,
    parse_iso8601_date,
)
from uncertis.measurement.inference.correlation_builders import (
    ar1_index_covariance,
    exponential_decay_covariance,
)
from uncertis.measurement.inference.gibbs_matern import gibbs_matern_covariance
from uncertis.measurement.inference.imputation_stacked_lr import (
    multivariate_normal_loglik,
)
from uncertis.measurement.inference.nonstationary_correlation import (
    gibbs_covariance,
    squared_exponential_correlation,
    warped_covariance,
)
from uncertis.measurement.quality_control.monitor_baseline_ar1 import (
    ar1_observed_information,
    ar1_score,
)
from uncertis.measurement.quality_control.msa_bayes_arl import (
    crossed_layout,
    one_way_layout,
)
from uncertis.measurement.signal.multitaper_line_jackknife import harmonic_f_pvalue
from uncertis.measurement.signal.noise_models import Dither, Quantizer, dither_moments
from uncertis.measurement.signal.spectral import sine_tapers
from uncertis.measurement.signal.theo1 import theo1_tau
from uncertis.measurement.traceability.oot_frailty_imperfect import (
    frailty_weibull_scores,
)
from uncertis.measurement.traceability.oot_frailty_inverse_gaussian import (
    gamma_frailty_covariate_loglikelihood,
    gamma_frailty_covariate_scores,
    inverse_gaussian_frailty_density,
    inverse_gaussian_frailty_scores,
)
from uncertis.measurement.traceability.oot_interval_brownian import IntervalOotRecord

_NORMAL = NormalDist()


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


def slopes(
    f: Callable[[Sequence[float]], float], at: Sequence[float], h: float = 1e-3
) -> list[float]:
    """Return the slopes of ``f`` by central differences of fourth order."""
    found = []
    for i in range(len(at)):

        def along(step: float, i: int = i) -> float:
            return f([v + step * (k == i) for k, v in enumerate(at)])

        near, far = along(h) - along(-h), along(2.0 * h) - along(-2.0 * h)
        found.append((8.0 * near - far) / (12.0 * h))
    return found


class ClockTests(unittest.TestCase):
    """Calendar dates and time scales."""

    def test_dates_against_the_calendar_of_python(self) -> None:
        """Day numbers, ordinal dates, weeks and months counted by ``datetime``."""
        for day in (datetime.date(2000, 1, 1), datetime.date(2024, 2, 29)):
            number, seconds = mjd_of_utc(UtcCalendar(day, 6, 30, 15, 0.5))
            # The day number 0 is 17 November 1858.
            self.assertEqual(number, (day - datetime.date(1858, 11, 17)).days)
            self.assertEqual(seconds, 6 * 3600 + 30 * 60 + 15.5)
            order = day.timetuple().tm_yday
            self.assertEqual(parse_ordinal_date(f"{day.year}-{order:03d}"), day)
            year, week, weekday = day.isocalendar()
            self.assertEqual(parse_iso8601_date(f"{year}-W{week:02d}-{weekday}"), day)
            self.assertEqual(parse_iso8601_date(day.strftime("%Y%m%d")), day)
        for month in range(1, 13):
            found = month_interval(2023, month)
            after = datetime.date(2023 + month // 12, month % 12 + 1, 1)
            self.assertEqual(found.first, datetime.date(2023, month, 1))
            self.assertEqual(found.last, after - datetime.timedelta(days=1))
            self.assertEqual(format_reduced_date(found), f"2023-{month:02d}")
        for parts in ((1969, 7, 20, 20, 17, 40), (2038, 1, 19, 3, 14, 8)):
            moment = datetime.datetime(*parts, tzinfo=datetime.UTC)
            self.assertEqual(unix_seconds_from_civil(*parts), int(moment.timestamp()))

    def test_offsets_and_the_way_back(self) -> None:
        """An offset of 5:30 hours, and a calendar time that comes back."""
        shifted = offset_text_to_tai("2024-03-31T02:30:00+05:30")
        plain = datetime.datetime(2024, 3, 30, 21) - datetime.datetime(1900, 1, 1)
        self.assertEqual(shifted.seconds, plain.total_seconds() + 37.0)
        back = tai_to_utc_calendar(shifted)
        self.assertEqual(
            (back.day, back.hour, back.minute), (datetime.date(2024, 3, 30), 21, 0)
        )
        # The last second of 2016 is a leap second.
        last = tai_to_utc_calendar(utc_text_to_tai("2016-12-31T23:59:60Z"))
        self.assertEqual((last.hour, last.minute, last.second), (23, 59, 60))

    def test_small_terms_of_earth_time(self) -> None:
        """The year of Bessel, a seasonal term and the largest term of TDB."""
        for mjd in (51544.03, 60000.0):
            exact = 2000.0 + (mjd - 51544.03) / 365.2422
            # The published epoch is rounded to 0.01 days.
            self.assertAlmostEqual(besselian_year(mjd), exact, delta=3e-5)
        for t in (2024.1, 2024.6):
            angle = 2.0 * math.pi * t
            exact = 0.022 * math.sin(angle) - 0.012 * math.cos(angle)
            exact += -0.006 * math.sin(2.0 * angle) + 0.007 * math.cos(2.0 * angle)
            self.assertAlmostEqual(ut2_minus_ut1(t), exact, places=13)
        self.assertEqual(local_sidereal_time(86000.0, 15.0), 86000.0 + 3600.0 - 86400.0)
        # At the latitude 45 degrees the tangent is one.
        found = polar_motion_longitude_degrees(90.0, 45.0, 0.36, 0.72)
        self.assertAlmostEqual(found - 90.0, 1e-4, places=12)


class AttitudeTests(unittest.TestCase):
    """Rotations by their matrices."""

    def rotation(self, axis: int, angle: float) -> list[list[float]]:
        """Return the rotation by ``angle`` about one axis."""
        c, s = math.cos(angle), math.sin(angle)
        i, j = (axis + 1) % 3, (axis + 2) % 3
        m = [[float(a == b) for b in range(3)] for a in range(3)]
        m[i][i], m[i][j], m[j][i], m[j][j] = c, -s, s, c
        return m

    def product(
        self, a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]
    ) -> list[list[float]]:
        """Return the product of two matrices of order three."""
        return [
            [math.fsum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]

    def test_euler_rates_by_differences_of_the_rotation(self) -> None:
        """The axial vector of ``R' R^T`` for ``R = Rz Ry Rx``."""
        angles = (0.7, -0.4, 1.1)

        def whole(a: Sequence[float]) -> list[list[float]]:
            first = self.product(self.rotation(2, a[0]), self.rotation(1, a[1]))
            return self.product(first, self.rotation(0, a[2]))

        found = euler_rate_matrix(angles[0], angles[1])
        h = 1e-6
        for column in range(3):
            up = whole([a + h * (k == column) for k, a in enumerate(angles)])
            down = whole([a - h * (k == column) for k, a in enumerate(angles)])
            change = [
                [(u - d) / (2.0 * h) for u, d in zip(r, s, strict=True)]
                for r, s in zip(up, down, strict=True)
            ]
            back = [list(r) for r in zip(*whole(angles), strict=True)]
            spin = self.product(change, back)
            for row, value in enumerate((spin[2][1], spin[0][2], spin[1][0])):
                self.assertAlmostEqual(found[row][column], value, places=9)

    def test_quaternion_of_a_rotation(self) -> None:
        """Half-angle formulas about each axis, also beyond a right angle."""
        for axis in range(3):
            for angle in (0.5, 2.9):
                q = rotation_to_quaternion(self.rotation(axis, angle))
                exact = [math.cos(0.5 * angle), 0.0, 0.0, 0.0]
                exact[axis + 1] = math.sin(0.5 * angle)
                sign = math.copysign(1.0, q.w)
                for value, entry in zip((q.w, q.x, q.y, q.z), exact, strict=True):
                    self.assertAlmostEqual(sign * value, entry, places=14)


class DesignTests(unittest.TestCase):
    """Mixtures, sign matrices and models of readings."""

    def test_mixtures_in_fractions(self) -> None:
        """Seven centroids, and lower bounds there and back."""
        points = simplex_centroid(3)
        exact = {
            tuple(float(Fraction(int(i in s), len(s))) for i in range(3))
            for k in (1, 2, 3)
            for s in itertools.combinations(range(3), k)
        }
        self.assertEqual({tuple(p) for p in points}, exact)
        check_mixture(points)
        with self.assertRaises(ValueError):
            check_mixture(((0.5, 0.4, 0.2),))
        lower = (0.1, 0.2, 0.0)
        inner = tuple(float(Fraction(k, 7)) for k in (2, 1, 4))
        for function in (pseudo_components, from_pseudo_components):
            row = function((inner,), lower)[0]
            for value, entry in zip(row, (0.3, 0.3, 0.4), strict=True):
                self.assertAlmostEqual(value, entry, places=15)

    def test_sign_matrices_by_their_products(self) -> None:
        """A conference matrix of order 6, contrasts of four levels, and signs."""
        matrix = paley_conference_matrix(6)
        for i, j in itertools.product(range(6), repeat=2):
            total = sum(row[i] * row[j] for row in matrix)
            self.assertEqual(total, 5 if i == j else 0)
            self.assertEqual(abs(matrix[i][j]), int(i != j))
        contrasts = orthonormal_contrasts(4)
        self.assertEqual(len(contrasts), 3)
        for a, b in itertools.product(range(3), repeat=2):
            mean = (
                math.fsum(
                    x * y for x, y in zip(contrasts[a], contrasts[b], strict=True)
                )
                / 4.0
            )
            self.assertAlmostEqual(mean, float(a == b), places=14)
        for c in contrasts:
            self.assertAlmostEqual(math.fsum(c), 0.0, places=14)
        design = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
        self.assertEqual(j_characteristic(design, (0, 1, 2)), 4)
        self.assertEqual(j_characteristic(design, (0, 1)), 0)
        self.assertTrue(is_hadamard([(1, *row) for row in design]))
        self.assertFalse(is_hadamard([(1, 1), (1, 1)]))

    def test_readings_with_changing_noise(self) -> None:
        """Density, score and information of one model, written out.

        The mean is ``a exp(-b d)`` and the deviation ``0.1 + 0.2 a d``.
        """

        def mean(t: Sequence[float], d: float) -> float:
            return t[0] * math.exp(-t[1] * d)

        def noise(t: Sequence[float], d: float) -> float:
            return 0.1 + 0.2 * t[0] * d

        model = HeteroscedasticModel(mean, noise, 2)
        design, data, theta = (0.3, 1.0, 2.0), (1.1, 0.9, 0.2), (1.4, 0.6)

        def value(t: Sequence[float]) -> float:
            return math.fsum(
                math.log(NormalDist(mean(t, d), noise(t, d)).pdf(y))
                for d, y in zip(design, data, strict=True)
            )

        found = heteroscedastic_log_density(model, theta, design, data)
        self.assertAlmostEqual(found, value(theta), places=13)
        for a, b in zip(
            heteroscedastic_score(model, theta, design, data),
            slopes(value, theta),
            strict=True,
        ):
            self.assertAlmostEqual(a, b, places=6)
        first, second = point_information(model, theta, 1.0)
        s, decay = noise(theta, 1.0), math.exp(-0.6)
        g, n = (decay, -1.4 * decay), (0.2, 0.0)
        for i, j in itertools.product(range(2), repeat=2):
            self.assertAlmostEqual(first[i][j], g[i] * g[j] / s**2, places=6)
            self.assertAlmostEqual(second[i][j], 2.0 * n[i] * n[j] / s**2, places=6)

    def test_density_of_a_dithered_reading(self) -> None:
        """A uniform error on a normal reading by quadrature, with its slopes."""

        def density(z: float, mean: float, sd: float) -> float:
            law = NormalDist(mean, sd)
            return simpson(lambda e: law.pdf(z - e), -0.4, 0.4, 200) / 0.8

        value, by_mean, by_sd = subtractive_density(0.9, 0.5, 0.6, 0.8)
        self.assertAlmostEqual(value, density(0.9, 0.5, 0.6), places=12)
        exact = slopes(lambda t: density(0.9, t[0], t[1]), (0.5, 0.6))
        self.assertAlmostEqual(by_mean, exact[0], places=9)
        self.assertAlmostEqual(by_sd, exact[1], places=9)


class SequentialTests(unittest.TestCase):
    """Processes that average a likelihood over a prior."""

    def test_normal_process_as_an_integral(self) -> None:
        """The ratio averaged over a normal law of the tilt, by quadrature."""
        data, sigma, count = (0.4, 1.9, -0.3), 1.2, 2.0
        found = normal_mean_e_process(
            data, null_mean=0.2, sigma=sigma, prior_count=count
        )
        law = NormalDist(0.0, 1.0 / (sigma * math.sqrt(count)))
        total = 0.0
        for n, x in enumerate(data, start=1):
            total += x - 0.2
            exact = simpson(
                lambda t, s=total, n=n: (
                    law.pdf(t) * math.exp(t * s - 0.5 * n * (t * sigma) ** 2)
                ),
                -8.0,
                8.0,
                800,
            )
            self.assertAlmostEqual(
                found.log_e_values[n - 1], math.log(exact), places=11
            )

    def test_mixtures_over_a_gamma_prior(self) -> None:
        """Counts, waiting times and gamma times with the prior density ``exp(-r)``."""

        def average(f: Callable[[float], float]) -> float:
            return simpson(lambda r: math.exp(-r) * f(r), 0.0, 60.0, 30_000)

        counts = (2, 0, 3)
        found = poisson_e_process(counts, null_rate=0.8, numerator="mixture")
        top = average(lambda r: r**5 * math.exp(-3.0 * r))
        self.assertAlmostEqual(
            found.log_e_values[-1], math.log(top / (0.8**5 * math.exp(-2.4))), places=9
        )
        times = (0.5, 2.0, 0.7)
        found = exponential_e_process(times, null_rate=0.8, numerator="mixture")
        top = average(lambda r: r**3 * math.exp(-3.2 * r))
        self.assertAlmostEqual(
            found.log_e_values[-1], math.log(top / (0.8**3 * math.exp(-2.56))), places=9
        )
        found = gamma_rate_log_numerator(times, shape=2.0, numerator="mixture")
        top = average(lambda r: r**6 * math.exp(-3.2 * r))
        self.assertAlmostEqual(found[-1], math.log(top), places=9)

    def test_mixture_over_a_share(self) -> None:
        """Negative binomial counts of size 2 with a flat prior on the share."""
        counts = (1, 4, 0)
        found = negative_binomial_e_process(
            counts, size=2.0, null_mean=1.5, numerator="mixture"
        )
        top = simpson(lambda p: p**6 * (1.0 - p) ** 5, 0.0, 1.0, 2000)
        share = 2.0 / 3.5
        exact = math.log(top / (share**6 * (1.0 - share) ** 5))
        self.assertAlmostEqual(found.log_e_values[-1], exact, places=11)

    def test_conditional_power_of_a_drift(self) -> None:
        """The rest of a Brownian path has mean and variance one minus ``t``."""
        found = conditional_power(0.9, 0.4, 1.96, 2.5)
        rest = NormalDist(0.9 + 2.5 * 0.6, math.sqrt(0.6))
        self.assertAlmostEqual(found, 1.0 - rest.cdf(1.96), places=14)


class SignalTests(unittest.TestCase):
    """Dither, tapers and sensors."""

    def test_moments_of_dithered_codes(self) -> None:
        """A rectangular dither has mean zero, a triangular one constant spread.

        For a reading at the share ``f`` of a step the variances are
        ``f (1 - f) h^2`` and ``h^2 / 4``.
        """
        quantizer = Quantizer(0.5, 0.0, None, None)
        for x, share in ((0.6, 0.2), (1.15, 0.3)):
            flat = dither_moments(quantizer, x, Dither("rectangular", False))
            self.assertAlmostEqual(flat.mean_error, 0.0, places=14)
            self.assertAlmostEqual(
                flat.variance, share * (1.0 - share) * 0.25, places=14
            )
            tent = dither_moments(quantizer, x, Dither("triangular", False))
            self.assertAlmostEqual(tent.mean_error, 0.0, places=14)
            self.assertAlmostEqual(tent.variance, 0.0625, places=14)

    def test_tapers_and_lines(self) -> None:
        """Sines of unit length, and the tail of ``F`` with two degrees."""
        found = sine_tapers(9, 3)
        for k, taper in enumerate(found, start=1):
            for n, value in enumerate(taper):
                exact = math.sqrt(0.2) * math.sin(math.pi * k * (n + 1) / 10.0)
                self.assertAlmostEqual(value, exact, places=15)
        for a, b in itertools.product(found, repeat=2):
            total = math.fsum(x * y for x, y in zip(a, b, strict=True))
            self.assertAlmostEqual(total, float(a is b), places=14)
        # For 2 and 2 (K - 1) degrees the tail is (1 + F / (K - 1))^-(K - 1).
        self.assertAlmostEqual(harmonic_f_pvalue(4.5, 7), (1.0 + 0.75) ** -6, places=13)
        self.assertEqual(theo1_tau(20, 0.5), 7.5)

    def test_sensor_responses(self) -> None:
        """Quotients of polynomials, a low pass, and a first-order sensor."""
        b, a, grid = (0.2, 0.3), (1.0, -0.7, 0.2), (0.0, 0.9, 3.0)
        found = rational_sensor_response(b, a, grid)
        for value, w in zip(found.response, grid, strict=True):
            z = cmath.exp(-1j * w)
            exact = (0.2 + 0.3 * z) / (1.0 - 0.7 * z + 0.2 * z * z)
            self.assertLess(abs(value - exact), 1e-14)
        for value, w in zip(
            butterworth_lowpass((0.5, 2.0, 3.0), 2.0, 3), (0.5, 2.0, 3.0), strict=True
        ):
            self.assertAlmostEqual(
                value, 1.0 / math.sqrt(1.0 + (w / 2.0) ** 6), places=14
            )
        size, phase = first_order_response(3.0, 2.0, 0.5)
        exact = 2.0 / (1.0 + 1.5j)
        self.assertAlmostEqual(size, abs(exact), places=14)
        self.assertAlmostEqual(phase, cmath.phase(exact), places=14)
        self.assertAlmostEqual(delay_phase_uncertainty(40.0, 1e-3), 0.04, places=16)

    def test_step_response_slopes(self) -> None:
        """A first-order step by differences in its gain, time constant and time."""

        def value(t: float, theta: Sequence[float]) -> float:
            return 1.5 * theta[0] * (1.0 - math.exp(-t / theta[1]))

        theta = (2.0, 0.8)
        found = step_response_sensitivities("first_order", (0.3, 1.0), theta, step=1.5)
        for k, t in enumerate((0.3, 1.0)):
            self.assertAlmostEqual(found.values[k], value(t, theta), places=14)
            exact = slopes(lambda p, t=t: value(t, p), theta)
            for a, b in zip(found.jacobian[k], exact, strict=True):
                self.assertAlmostEqual(a, b, places=10)
            exact = slopes(lambda s: value(s[0], theta), (t,))
            self.assertAlmostEqual(found.time_derivative[k], exact[0], places=10)

    def test_objective_of_a_reconstruction(self) -> None:
        """Half the squared misfit plus the weighted sum of jumps."""
        found = tv_objective((1.0, 3.0, 2.0), (1.5, 2.0, 2.0), 0.4)
        self.assertAlmostEqual(found, 0.5 * (0.25 + 1.0) + 0.4 * 3.0, places=14)


class CovarianceTests(unittest.TestCase):
    """Covariances of positions, entry by entry."""

    points = (0.0, 0.7, 2.0)
    spread = (1.0, 2.0, 0.5)

    def compare(
        self, found: Sequence[Sequence[float]], law: Callable[[float, float], float]
    ) -> None:
        """Compare all entries with the correlation ``law`` of two positions."""
        for i, j in itertools.product(range(3), repeat=2):
            exact = (
                self.spread[i] * self.spread[j] * law(self.points[i], self.points[j])
            )
            self.assertAlmostEqual(found[i][j], exact, places=14)

    def test_entries_of_six_covariances(self) -> None:
        """Steady, varying and warped length scales."""

        def scale(x: Sequence[float]) -> float:
            return 0.5 + 0.3 * x[0]

        def parts(x: float, y: float) -> tuple[float, float]:
            a, b = 0.5 + 0.3 * x, 0.5 + 0.3 * y
            return math.sqrt(2.0 * a * b / (a * a + b * b)), 2.0 * (x - y) ** 2 / (
                a * a + b * b
            )

        self.compare(
            ar1_index_covariance(self.spread, 0.6, indices=(0, 1, 4)),
            lambda x, y: 0.6 ** abs(self.index(x) - self.index(y)),
        )
        self.compare(
            exponential_decay_covariance(self.spread, self.points, 1.3),
            lambda x, y: math.exp(-abs(x - y) / 1.3),
        )
        self.compare(
            gibbs_covariance(self.spread, self.points, scale),
            lambda x, y: parts(x, y)[0] * math.exp(-0.5 * parts(x, y)[1]),
        )
        self.compare(
            gibbs_matern_covariance(self.spread, self.points, scale, 1.5),
            lambda x, y: (
                parts(x, y)[0]
                * (1.0 + math.sqrt(3.0 * parts(x, y)[1]))
                * math.exp(-math.sqrt(3.0 * parts(x, y)[1]))
            ),
        )
        self.compare(
            warped_covariance(
                self.spread, self.points, lambda x: math.log1p(x[0]), 0.9
            ),
            lambda x, y: math.exp(-0.5 * ((math.log1p(x) - math.log1p(y)) / 0.9) ** 2),
        )
        found = squared_exponential_correlation(self.points, 0.8)
        for i, j in itertools.product(range(3), repeat=2):
            exact = math.exp(-0.5 * ((self.points[i] - self.points[j]) / 0.8) ** 2)
            self.assertAlmostEqual(found[i][j], exact, places=15)

    def index(self, x: float) -> int:
        """Return the index 0, 1 or 4 that stands for a position."""
        return (0, 1, 4)[self.points.index(x)]

    def test_interpolated_readings_in_fractions(self) -> None:
        """Two new times between three readings, with a shared error."""
        covariance = ((4, 1, 0), (1, 2, 1), (0, 1, 3))
        found = interpolate_with_covariance(
            (0.0, 2.0, 5.0),
            (1.0, 4.0, 1.0),
            covariance,
            (0.5, 3.5),
            shared_variance=0.25,
        )
        half = Fraction(1, 2)
        rows = (
            (Fraction(3, 4), Fraction(1, 4), Fraction(0)),
            (Fraction(0), half, half),
        )
        for a, value in zip(rows, found.values, strict=True):
            self.assertAlmostEqual(value, float(a[0] + 4 * a[1] + a[2]), places=14)
        for (i, a), (j, b) in itertools.product(enumerate(rows), repeat=2):
            exact = sum(
                (a[p] * covariance[p][q] * b[q] for p in range(3) for q in range(3)),
                Fraction(1, 4),
            )
            self.assertAlmostEqual(found.covariance[i][j], float(exact), places=14)

    def test_normal_likelihood_of_pairs(self) -> None:
        """Three pairs against the bivariate density written out."""
        rows = ((0.1, 1.0), (-0.5, 0.2), (1.3, 0.8))
        total = 0.0
        for x, y in rows:
            a, b = x - 0.2, y - 0.5
            square = (1.0 * a * a - 2.0 * 0.6 * a * b + 2.0 * b * b) / 1.64
            total -= 0.5 * square + math.log(2.0 * math.pi * math.sqrt(1.64))
        found = multivariate_normal_loglik(rows, (0.2, 0.5), ((2.0, 0.6), (0.6, 1.0)))
        self.assertAlmostEqual(found, total, places=13)


class FitTests(unittest.TestCase):
    """Fits, filters and layouts."""

    def test_line_through_the_origin_in_fractions(self) -> None:
        """Weights by the number of repeats, with the degrees of freedom."""
        x, y, n = (1, 2, 4), (Fraction(3, 2), Fraction(5, 2), Fraction(9, 2)), (3, 2, 4)
        s = (Fraction(1, 5), Fraction(3, 10), Fraction(1, 2))
        base = sum(k * a * a for k, a in zip(n, x, strict=True))
        slope = (
            sum((k * a * b for k, a, b in zip(n, x, y, strict=True)), Fraction(0))
            / base
        )
        parts = [
            (Fraction(k * a, base) * e) ** 2 / k
            for k, a, e in zip(n, x, s, strict=True)
        ]
        dof = sum(parts) ** 2 / sum(
            p * p / (k - 1) for p, k in zip(parts, n, strict=True)
        )
        found = origin_line_fit(x, [float(v) for v in y], [float(v) for v in s], n)
        self.assertAlmostEqual(found.slope, float(slope), places=14)
        self.assertAlmostEqual(
            found.standard_uncertainty**2, float(sum(parts)), places=14
        )
        self.assertAlmostEqual(found.effective_dof, float(dof), places=11)

    def test_errors_in_both_variables(self) -> None:
        """Value, slopes and curvature of a line with both errors known.

        With the true references removed the value is a sum of ``(y - g x - b)^2
        / (2 (e^2 + g^2 d^2))``.
        """
        x, y = ((0.0,), (1.0,), (2.0,), (3.5,)), ((0.1,), (1.3,), (1.9,), (3.6,))
        d2, e2 = 0.04, 0.09

        def value(t: Sequence[float]) -> float:
            return math.fsum(
                (b[0] - t[0] * a[0] - t[1]) ** 2 / (2.0 * (e2 + t[0] ** 2 * d2))
                for a, b in zip(x, y, strict=True)
            )

        theta = (1.1, -0.05)
        arguments = (((theta[0],),), (theta[1],), x, y, ((d2,),), ((e2,),))
        found = eiv_gain_negative_log_likelihood(*arguments)
        self.assertAlmostEqual(found, value(theta), places=13)
        for a, b in zip(
            eiv_gain_gradient(*arguments), slopes(value, theta), strict=True
        ):
            self.assertAlmostEqual(a, b, places=9)
        information = eiv_gain_observed_information(*arguments)
        for i in range(2):
            second = slopes(lambda t, i=i: slopes(value, t)[i], theta)
            for a, b in zip(information[i], second, strict=True):
                self.assertAlmostEqual(a, b, places=6)

    def test_cubic_response_comes_back(self) -> None:
        """A cubic without noise on seven points returns its coefficients."""
        x = [(-1.5 + 0.5 * k,) for k in range(7)]
        y = [(0.3 + 2.0 * a + 0.1 * a**2 - 0.4 * a**3,) for (a,) in x]
        found = cubic_gain_fit(
            x, y, ((0, 0, 0),), quadratic_terms=((0, 0),), error_covariance=((1.0,),)
        )
        for value, exact in (
            (found.offset[0], 0.3),
            (found.gain[0][0], 2.0),
            (found.quadratic[0][0], 0.1),
            (found.cubic[0][0], -0.4),
        ):
            self.assertAlmostEqual(value, exact, places=12)

    def test_steady_state_of_a_random_walk(self) -> None:
        """Two hundred steps of the recursion end at the same variances."""
        found = random_walk_riccati(0.3, 2.0)
        before = 5.0
        for _ in range(200):
            before = before * 2.0 / (before + 2.0) + 0.3
        self.assertAlmostEqual(found.prior_variance, before, places=12)
        self.assertAlmostEqual(found.gain, before / (before + 2.0), places=12)

    def test_slopes_of_an_autoregressive_likelihood(self) -> None:
        """Score and information of eight readings by differences."""
        x = (1.2, 0.4, 0.9, 2.0, 1.7, 0.2, -0.3, 0.8)

        def value(t: Sequence[float]) -> float:
            mean, variance, phi = t
            total = math.log(NormalDist(mean, math.sqrt(variance)).pdf(x[0]))
            step = math.sqrt(variance * (1.0 - phi * phi))
            for a, b in itertools.pairwise(x):
                total += math.log(NormalDist(mean + phi * (a - mean), step).pdf(b))
            return total

        theta = (0.9, 0.7, 0.35)
        for a, b in zip(ar1_score(x, *theta), slopes(value, theta), strict=True):
            self.assertAlmostEqual(a, b, places=8)
        information = ar1_observed_information(x, *theta)
        for i in range(3):
            second = slopes(lambda t, i=i: -slopes(value, t)[i], theta)
            for a, b in zip(information[i], second, strict=True):
                self.assertAlmostEqual(a, b, places=4)

    def test_layouts_by_hand(self) -> None:
        """Levels of each reading in a one-way and a crossed study."""
        found = one_way_layout(((1.0, 2.0), (3.0, 4.0), (5.0, 7.0)))
        self.assertEqual(tuple(found.y), (1.0, 2.0, 3.0, 4.0, 5.0, 7.0))
        self.assertEqual(tuple(found.index["group"]), (0, 0, 1, 1, 2, 2))
        found = crossed_layout((((1.0, 2.0), (3.0, 4.0)), ((5.0, 6.0), (7.0, 8.0))))
        self.assertEqual(tuple(found.y), tuple(float(k) for k in range(1, 9)))
        self.assertEqual(tuple(found.index["part"]), (0, 0, 0, 0, 1, 1, 1, 1))
        self.assertEqual(tuple(found.index["operator"]), (0, 0, 1, 1, 0, 0, 1, 1))
        self.assertEqual(tuple(found.index["interaction"]), (0, 0, 1, 1, 2, 2, 3, 3))

    def test_scores_heat_and_masses(self) -> None:
        """Bands of a score, the energy of a node, and a rigid third spring."""
        words = [str(classify_score(z)).lower() for z in (1.9, -2.5, 3.0)]
        self.assertEqual(len(set(words)), 3)
        self.assertEqual(classify_score(-1.9), classify_score(2.0))
        stored, lost = node_energy_balance(300.0, 50.0, 2.0, 400.0)
        rise = 25.0 * (1.0 - math.exp(-1.5))
        self.assertAlmostEqual(stored, 400.0 * rise, places=9)
        exact = simpson(lambda t: 1.0 - math.exp(-t / 200.0), 0.0, 300.0, 200)
        self.assertAlmostEqual(lost, 50.0 * exact, places=5)
        # The heater gave 15 kJ.
        self.assertAlmostEqual(stored + lost, 15_000.0, places=9)
        chain = ThreeDofChain(1.0, 2.0, 3.0, 10.0, 20.0, 30.0).two_mass_limit()
        self.assertEqual(
            (chain.m1, chain.m2, chain.k1, chain.k2), (1.0, 5.0, 10.0, 20.0)
        )


class FrailtyTests(unittest.TestCase):
    """Groups of instruments that share a hidden factor."""

    groups = (
        ((0.0, 2.0), (1.0, 3.5), (4.0, math.inf)),
        ((2.5, 2.5), (3.0, math.inf)),
    )
    records = tuple(tuple(IntervalOotRecord(*r) for r in g) for g in groups)

    def likelihood(
        self, group: int, eta: float, beta: float, density: Callable[[float], float]
    ) -> float:
        """Return the density of a group averaged over its hidden factor.

        The factor is ``exp(u)``, and the integral over ``u`` is by Simpson.
        """

        def product(u: float) -> float:
            z = math.exp(u)
            total = density(z) * z
            for low, high in self.groups[group]:
                a = z * (low / eta) ** beta
                if low == high:
                    total *= z * beta / eta * (low / eta) ** (beta - 1.0) * math.exp(-a)
                elif high == math.inf:
                    total *= math.exp(-a)
                else:
                    total *= math.exp(-a) - math.exp(-z * (high / eta) ** beta)
            return total

        return simpson(product, -14.0, 5.0, 600)

    @staticmethod
    def gamma(theta: float) -> Callable[[float], float]:
        """Return the gamma density of mean one and variance ``theta``."""
        k = 1.0 / theta
        return lambda z: z ** (k - 1.0) * math.exp(-z * k) * k**k / math.gamma(k)

    @staticmethod
    def wald(theta: float) -> Callable[[float], float]:
        """Return the inverse Gaussian density of mean one and variance ``theta``."""
        return lambda z: (
            math.exp(-((z - 1.0) ** 2) / (2.0 * theta * z))
            / math.sqrt(2.0 * math.pi * theta * z**3)
        )

    def test_density_of_the_factor(self) -> None:
        """Formula, mass, mean and variance of the inverse Gaussian law."""
        for z in (0.2, 1.0, 3.0):
            self.assertAlmostEqual(
                inverse_gaussian_frailty_density(z, 0.5), self.wald(0.5)(z), places=14
            )
        moments = [
            simpson(
                lambda u, p=p: (
                    inverse_gaussian_frailty_density(math.exp(u), 0.5) * math.exp(u * p)
                ),
                -7.0,
                4.5,
                2000,
            )
            for p in (1, 2, 3)
        ]
        for value, exact in zip(moments, (1.0, 1.0, 1.5), strict=True):
            self.assertAlmostEqual(value, exact, places=10)

    def test_scores_of_shared_factors(self) -> None:
        """Slopes in ``log eta``, ``log beta`` and ``log theta`` for both laws."""
        theta = (math.log(3.0), math.log(1.4), math.log(0.6))
        for law, scores in (
            (self.gamma, frailty_weibull_scores),
            (self.wald, inverse_gaussian_frailty_scores),
        ):

            def value(t: Sequence[float], law: Callable = law) -> float:
                eta, beta, spread = map(math.exp, t)
                return math.fsum(
                    math.log(self.likelihood(g, eta, beta, law(spread)))
                    for g in range(2)
                )

            found = scores(self.records, *map(math.exp, theta))
            for a, b in zip(found, slopes(value, theta, 1e-2), strict=True):
                self.assertAlmostEqual(a, b, places=6)

    def test_factors_whose_variance_depends_on_the_group(self) -> None:
        """``theta = exp(a + b x)`` for the covariates 0 and 1."""
        covariates = (0.0, 1.0)
        theta = (math.log(3.0), math.log(1.4), -0.5, 0.4)

        def value(t: Sequence[float]) -> float:
            eta, beta = math.exp(t[0]), math.exp(t[1])
            return math.fsum(
                math.log(
                    self.likelihood(g, eta, beta, self.gamma(math.exp(t[2] + t[3] * x)))
                )
                for g, x in enumerate(covariates)
            )

        arguments = (self.records, covariates, 3.0, 1.4, -0.5, 0.4)
        found = gamma_frailty_covariate_loglikelihood(*arguments)
        self.assertAlmostEqual(found, value(theta), places=9)
        for a, b in zip(
            gamma_frailty_covariate_scores(*arguments),
            slopes(value, theta, 1e-2),
            strict=True,
        ):
            self.assertAlmostEqual(a, b, places=6)


if __name__ == "__main__":
    unittest.main()
