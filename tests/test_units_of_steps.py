"""Iterations that stop at a short step, and searches for a root, in other units.

A test ``|p| <= 1e-8 (1 + |x|)`` is met by every step of an unknown of ``1e-12``. Each
question here is asked in units from ``2^-40`` to ``2^40``. Eleven of the twenty had
a wrong answer in some unit before ADR-0697, among them a fit that was its own start and
a violation bound that counted no support constraint.

References:
    [EQ-OPT-UNIT-003], [EQ-OPT-FD-006], [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.core._dense import relative_step
from uncertis.engineering import reliability
from uncertis.engineering.reliability.robust import minimize_scenario_maximum
from uncertis.engineering.risk.hazard.extremes import fit_gev
from uncertis.inverse import LinearInverseProblem
from uncertis.inverse.linear.flexible_hybrid import flexible_hybrid_lsqr
from uncertis.inverse.linear.sparse_penalties import irls_regularized_least_squares
from uncertis.measurement.calibration.calibration_functional_prior import (
    functional_calibration_posterior,
)
from uncertis.measurement.design.information.heteroscedastic import (
    HeteroscedasticModel,
    heteroscedastic_information,
)
from uncertis.measurement.design.metrology.tail_gain import NonlinearForwardProblem
from uncertis.measurement.signal import instruments
from uncertis.measurement.signal.instrument_chain_rounded_aging import (
    fit_rounded_aging,
)
from uncertis.measurement.traceability.drift_nonlinear import (
    DriftHistory,
    fit_exponential_drift,
)
from uncertis.measurement.traceability.oot_age_detection_piecewise import (
    fit_piecewise_brownian,
)
from uncertis.measurement.traceability.oot_stay_uncertainty_break import (
    fit_at_break_time,
)
from uncertis.numerics.fractional import solve_fractional
from uncertis.numerics.linalg import (
    DenseOperator,
    DiagonalCovariance,
    IdentityOperator,
)
from uncertis.uq.bayesian.reading_laws import triangular_posterior

RNG = random.Random(8)
ROWS = [[RNG.gauss(0.0, 1.0) for _ in range(5)] for _ in range(12)]
DATA = [
    math.fsum(a * b for a, b in zip(row, (1.0, 0.0, -2.0, 0.0, 0.5), strict=True))
    + RNG.gauss(0.0, 0.1)
    for row in ROWS
]
TIMES = [0.5 * i for i in range(1, 20)]
WALKS = [[RNG.gauss(0.0, 1.0) for _ in range(20)] for _ in range(4)]
ERRORS = [RNG.gauss(0.0, 1.0) for _ in range(30)]
FLOODS = [10.0 - 2.0 * math.log(-math.log(RNG.random())) for _ in range(60)]


def by(values: Sequence[float], s: float) -> list[float]:
    """Return numbers divided by a unit.

    References:
        [EQ-OPT-UNIT-003]. A change of units.

    """
    return [v / s for v in values]


def operator(s: float) -> DenseOperator:
    """Return a design for unknowns in other units.

    References:
        [EQ-OPT-UNIT-003]. A change of units.

    """
    return DenseOperator([by(row, s) for row in ROWS])


def limit_state(u: Sequence[float], t: Sequence[float], s: float) -> float:
    """Return a limit state of two standard normal variables and two parameters.

    References:
        [EQ-REL-RSENS-001]. An invented limit state.

    """
    strength = t[0] / s * (1.0 + 0.1 * u[0])
    return strength - t[1] / s * (1.0 + 0.2 * u[1]) - 0.1 * u[0] * u[1]


def histories(s: float) -> list[DriftHistory]:
    """Return four histories whose drift and noise change at the time five.

    References:
        [EQ-MEAS-TRC-092]. Seeded increments.

    """
    out = []
    for walk in WALKS:
        times, values = [0.0], [0.0]
        for z in walk:
            times.append(times[-1] + 0.5)
            late = times[-1] > 5.0
            values.append(
                values[-1] + (0.5 if late else 0.15) + (0.35 * z) / (2 - late)
            )
        out.append(DriftHistory(tuple(times), tuple(s * v for v in values)))
    return out


def rounded(s: float) -> list[float]:
    """Return the fit of an aging sensitivity to rounded readings.

    References:
        [EQ-MEAS-INST-043]. Seeded readings.

    """
    step, times = 0.1 * s, [0.5 * i for i in range(30)]
    inputs = [10.0 + 2.0 * math.sin(t) for t in times]
    codes = [
        round((x * (0.5 + 0.01 * t) + 0.05 * z) * s / step)
        for t, x, z in zip(times, inputs, ERRORS, strict=True)
    ]
    fit = fit_rounded_aging(times, inputs, codes, step)
    return by((fit.s0, fit.rate, fit.sd), s)


def scenarios(s: float) -> list[float]:
    """Return the design for the worst of three cases, and how many are active.

    References:
        [EQ-REL-ROBUST-003]. Two parabolas and a line.

    """
    found = minimize_scenario_maximum(
        [
            lambda x: s * (x[0] - 1.0) ** 2,
            lambda x: s * (x[0] + 1.0) ** 2,
            lambda x: s * (0.2 * x[0] - 0.5),
        ],
        (0.3,),
    )
    return [found.x[0], float(len(found.active))]


def information(s: float) -> list[float]:
    """Return the information of readings whose noise follows the mean.

    References:
        [EQ-MEAS-DES-104]. An exponential decay.

    """

    def mean(t: Sequence[float], d: float) -> float:
        """Return the decay."""
        return t[0] / s * math.exp(-t[1] * s * d)

    model = HeteroscedasticModel(mean, lambda t, d: 0.1 + 0.2 * mean(t, d), 2)
    rows = heteroscedastic_information(model, (1.3 * s, 0.7 / s), [0.5, 1.0, 2.0]).total
    return [rows[0][0] * s * s, rows[0][1], rows[1][1] / s / s]


def slopes(s: float) -> list[float]:
    """Return the gradient of a response, by differences.

    References:
        [EQ-MEAS-DES-123]. An exponential decay.

    """
    case = NonlinearForwardProblem(
        candidates=[0.5, 1.0, 2.0],
        response=lambda x, t: t[0] / s * math.exp(-t[1] * s * x[0]),
        noise_variance=lambda x: 0.1,
    )
    first, second = case.gradient_at((1.0,), (1.3 * s, 0.7 / s))
    return [first * s, second / s]


def supported(s: float) -> list[float]:
    """Return a design for random limits, and the number of limits that hold it.

    References:
        [EQ-REL-SCENARIO-001]. The solution is the largest limit in each direction.

    """
    found = reliability.solve_chance_constrained(
        lambda x: (x[0] + x[1]) / s,
        lambda x, xi: [1.0 + xi[0] - x[0] / s, 1.0 + xi[1] - x[1] / s],
        lambda g: (g.random(), g.random()),
        (3.0 * s, 3.0 * s),
        samples=40,
        validation_samples=50,
        count_support_constraints=True,
    )
    assert found.support_constraints is not None
    return [*by(found.design, s), float(found.support_constraints)]


QUESTIONS: dict[str, Callable[[float], Sequence[float]]] = {
    "sparse penalty": lambda s: by(
        irls_regularized_least_squares(
            operator(s), DATA, 0.3 / s, epsilon=1e-3 * s
        ).solution,
        s,
    ),
    "flexible Krylov method": lambda s: by(
        flexible_hybrid_lsqr(
            LinearInverseProblem(
                operator(s),
                DATA,
                DiagonalCovariance([0.01] * 12),
                IdentityOperator(5),
                (0.0,) * 5,
            ),
            epsilon=1e-3 * s,
            rule="fixed",
            regularization=0.5 / math.sqrt(s),
        ).estimate,
        s,
    ),
    "design with constraints": lambda s: by(
        reliability.minimize_constrained(
            lambda x: (
                (x[0] / s - 2.0) ** 2
                + (x[1] / s + 1.0) ** 2
                + 0.3 * x[0] * x[1] / s / s
            ),
            lambda x: [(x[0] + x[1]) / s - 0.5, -x[1] / s - 0.8],
            (0.4 * s, 0.3 * s),
        ).x,
        s,
    ),
    "design from zero": lambda s: by(
        reliability.minimize_constrained(
            lambda x: (x[0] / s - 2.0) ** 2 + (x[1] / s + 1.0) ** 2,
            lambda x: [(x[0] + x[1]) / s - 0.5],
            (0.0, 0.0),
            bounds=[(-5.0 * s, 5.0 * s)] * 2,
        ).x,
        s,
    ),
    "support constraints": supported,
    "reliability sensitivity": lambda s: [
        v * s
        for v in reliability.form_sensitivities(
            lambda u, t: limit_state(u, t, s), (3.0 * s, 1.2 * s), 2
        ).dbeta
    ],
    "reliability sensitivity, repeated searches": lambda s: [
        v * s
        for v in reliability.form_sensitivities_finite_difference(
            lambda u, t: limit_state(u, t, s), (3.0 * s, 1.2 * s), 2
        )
    ],
    "worst case of three": scenarios,
    "drift, values": lambda s: [
        v / unit
        for fit in [
            fit_exponential_drift(
                TIMES,
                [
                    s * (0.37 - 0.35 * math.exp(-0.25 * t) + 0.01 * math.sin(9.0 * t))
                    for t in TIMES
                ],
            )
        ]
        for v, unit in ((fit.intercept, s), (fit.amplitude, s), (fit.rate, 1.0))
    ],
    "two pieces": lambda s: by(fit_at_break_time(histories(s), 5.2).drifts, s),
    "pieces": lambda s: by(fit_piecewise_brownian(histories(s), (5.2,)).drifts, s),
    "rounded readings": rounded,
    "inverse of a response": lambda s: [
        instruments.PolynomialResponse(
            (0.1, 2.0 / s, 0.3 / s / s), (0.0, 3.0 * s)
        ).inverse(2.7)
        / s
    ],
    "value behind codes": lambda s: [
        instruments.GaussianQuantizedChain(
            instruments.AffineResponse(1.0 / s, 0.0), 0.07, instruments.Quantizer(0.1)
        )
        .fit_latent([12, 13, 12, 14, 13, 12], (0.0, 5.0 * s))
        .estimate
        / s
    ],
    "quantiles of a reading": lambda s: [
        triangular_posterior([1.0 * s, 1.3 * s, 0.9 * s], 0.8 * s).quantile(p) / s
        for p in (0.025, 0.3, 0.975)
    ],
    "profile interval": lambda s: [
        v / s
        for level in [fit_gev([s * v for v in FLOODS]).profile_return_level(50.0)]
        for v in (level.lower, level.upper)
    ],
    "inverse prediction": lambda s: [
        functional_calibration_posterior(
            [0.5 * i * s for i in range(9)],
            [0.6 * i + 0.3 + 0.05 * math.sin(1.5 * i) for i in range(9)],
            0.02,
            0.01,
            1.5 * s,
        )
        .inverse_prediction(2.9, 0.01)
        .x
        / s
    ],
    "fractional equation": lambda s: [
        solve_fractional(lambda t, y: (-y[0] - y[0] ** 2 / s,), 0.7, (1.0 * s,), 2.0)(
            2.0
        )[0]
        / s
    ],
    "heteroscedastic information": information,
    "gradient of a response": slopes,
}


class UnitsOfStepsTests(unittest.TestCase):
    """The same questions in units that differ by twelve orders each way."""

    def test_the_same_answers(self) -> None:
        """Every answer is the same number up to the accuracy of its iteration."""
        for name, question in QUESTIONS.items():
            wanted = [float(v) for v in question(1.0)]
            size = max(map(abs, wanted))
            for k in (-40, -17, 17, 40):
                with self.subTest(question=name, unit=f"2^{k}"):
                    found = [float(v) for v in question(2.0**k)]
                    self.assertEqual(len(found), len(wanted))
                    for a, b in zip(found, wanted, strict=True):
                        self.assertAlmostEqual(a / size, b / size, delta=1e-4)

    def test_known_answers(self) -> None:
        """Agreement between units is not enough; some answers are known."""
        s = 1e-12
        self.assertEqual(QUESTIONS["support constraints"](s)[2], 2.0)
        self.assertEqual(scenarios(s)[1], 2.0)
        self.assertAlmostEqual(scenarios(s)[0], 0.0, delta=1e-6)
        # The nearest point of x + y = 1/2 to (2, -1).
        for a, b in zip(QUESTIONS["design from zero"](s), (1.75, -1.25), strict=True):
            self.assertAlmostEqual(a, b, delta=1e-5)
        # 0.1 + 2 q + 0.3 q^2 = 2.7
        root = (math.sqrt(4.0 + 1.2 * 2.6) - 2.0) / 0.6
        self.assertAlmostEqual(
            QUESTIONS["inverse of a response"](s)[0], root, delta=1e-14
        )

    def test_a_step_and_a_size(self) -> None:
        """Sizes above one change nothing, and smaller ones replace the one."""
        self.assertEqual(relative_step((3.0,), (2.0,), (7.0,)), 1.0)
        self.assertEqual(relative_step((3.0,), (2.0,), (0.0,)), 1.0)
        self.assertEqual(relative_step((1.0, 2.0), (0.0, 0.0), (0.5, 0.25)), 8.0)
        self.assertEqual(relative_step((), (), ()), 0.0)


if __name__ == "__main__":
    unittest.main()
