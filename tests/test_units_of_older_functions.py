"""Fits and derivatives of older modules give the same answer in other units.

The tests in ``test_change_of_units.py`` ask new functions the same question in units
that differ by thirty orders. Here older functions are asked, over the twelve orders
that data can have. Each entry was wrong in some unit, without a word, or refused for a
false reason.

References:
    [EQ-OPT-FD-006], [EQ-OPT-UNIT-002], [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import math
import random
import unittest
import warnings
from collections.abc import Callable, Sequence
from typing import Any

from uncertis import inverse, measurement
from uncertis.inverse import filtering
from uncertis.measurement.calibration.calibration_eiv import (
    RegressionModel,
    orthogonal_distance_regression,
)
from uncertis.measurement.inference.profile_likelihood_sbc import numerical_hessian
from uncertis.numerics import admath
from uncertis.stats import inference, information
from uncertis.stats.distributions import Normal
from uncertis.stats.multivariate import delta_method
from uncertis.uq import implicit_propagation
from uncertis.uq.surrogates.latent_force import fit_latent_force_model
from uncertis.uq.validation import energy_distance_test

RNG = random.Random(4)
A = [RNG.gauss(0.0, 1.0) for _ in range(80)]
B = [RNG.gauss(0.0, 1.0) for _ in A]
GROUPS = [i % 10 for i in range(len(A))]
SHIFTS = [RNG.gauss(0.0, 0.8) for _ in range(10)]
Y = [
    1.0 + 0.5 * a - 0.3 * b + SHIFTS[g] + RNG.gauss(0.0, 0.6)
    for a, b, g in zip(A, B, GROUPS, strict=True)
]
HITS = [
    int(RNG.random() < 1.0 / (1.0 + math.exp(-0.3 - 0.9 * a - SHIFTS[g])))
    for a, g in zip(A, GROUPS, strict=True)
]
LATER = [1.0 + 2.0 * RNG.random() for _ in range(60)]
CHECKS = [
    (0.0, late) if k % 3 else (float(k % 4), 4.0 + k % 5)
    for k, late in enumerate(LATER)
]
CURVES = [
    [math.sin(0.3 * j) + RNG.gauss(0.0, 0.2) for j in range(12)] for _ in range(9)
]
TIMES = [0.4 * i for i in range(12)]
GENES = [
    [
        math.exp(-0.2 * t) * (1.0 + 0.5 * k) + 0.4 * math.sin(t) + RNG.gauss(0.0, 0.02)
        for t in TIMES
    ]
    for k in range(2)
]

Question = Callable[[float], Sequence[Any]]


def rows(s: float) -> list[tuple[float, ...]]:
    """Return a design whose second column has other units.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    return [(1.0, s * a, b) for a, b in zip(A, B, strict=True)]


def slopes(fit: Any, s: float, column: int = 1) -> list[float]:
    """Return coefficients and their errors, that of the scaled column times ``s``.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    units = [s if j == column else 1.0 for j in range(len(fit.coefficients))]
    return [
        *(b * u for b, u in zip(fit.coefficients, units, strict=True)),
        *(e * u for e, u in zip(fit.standard_errors, units, strict=True)),
        *fit.p_values,
    ]


def mixed_response(s: float) -> list[float]:
    """Return a mixed model of a response in other units.

    References:
        [EQ-LMM-006].

    """
    fit = inference.fit_linear_mixed_model(
        rows(1.0), [s * v for v in Y], [inference.random_effect(GROUPS)]
    )
    return [
        *(b / s for b in fit.coefficients),
        *(e / s for e in fit.standard_errors),
        *fit.p_values,
        *(d / 100.0 for d in fit.degrees_of_freedom),
    ]


def weibull(s: float, *, shape: bool) -> list[float]:
    """Return a Weibull fit with a covariate in other units.

    References:
        [EQ-MEAS-TRC-050], [EQ-MEAS-TRC-080].

    """
    records = [measurement.IntervalOotRecord(a, b) for a, b in CHECKS]
    column = [(s * v,) for v in A[:60]]
    if shape:
        both = measurement.fit_shape_covariate_weibull(records, column, column)
        assert both.converged
        return [
            both.eta,
            both.beta,
            both.scale_coefficients[0] * s,
            both.shape_coefficients[0] * s,
        ]
    fit = measurement.fit_covariate_weibull(records, column)
    assert fit.converged and fit.covariance is not None
    return [
        fit.eta,
        fit.beta,
        fit.coefficients[0] * s,
        math.sqrt(fit.covariance[1][1]) * s,
    ]


def latent(s: float, clock: float) -> list[float]:
    """Return a model of two genes with values and times in other units.

    References:
        [EQ-SUR-LFM-004].

    """
    fit = fit_latent_force_model(
        [[clock * t for t in TIMES]] * 2, [[s * v for v in row] for row in GENES]
    )
    assert fit.converged
    return [
        *(v * clock for v in fit.decays),
        *(v * clock / s for v in fit.sensitivities),
        *(v * clock / s for v in fit.basals),
        fit.lengthscale / clock,
    ]


def moving(s: float) -> list[float]:
    """Return a filtered position in other units, with derivatives by differences.

    References:
        [EQ-FILT-EKF-001].

    """
    model = filtering.NonlinearStateSpace(
        transition_function=lambda x: (
            x[0] + 0.1 * x[1],
            x[1] - 0.1 * s * math.sin(x[0] / s),
        ),
        observation_function=lambda x: (math.tanh(x[0] / s),),
        process_covariance=((1e-4 * s * s, 0.0), (0.0, 1e-4 * s * s)),
        observation_covariance=((1e-3,),),
        initial_mean=(0.5 * s, 0.0),
        initial_covariance=((0.1 * s * s, 0.0), (0.0, 0.1 * s * s)),
        state_dimension=2,
        observation_dimension=1,
    )
    seen = [(math.tanh(0.5 * math.cos(0.1 * k)),) for k in range(20)]
    found = filtering.extended_kalman_filter(model, seen)
    return [v / s for state in found.filtered for v in state.mean]


QUESTIONS: dict[str, Question] = {
    "mixed model, response": mixed_response,
    "mixed model, covariate": lambda s: slopes(
        inference.fit_linear_mixed_model(rows(s), Y, [inference.random_effect(GROUPS)]),
        s,
    ),
    "generalized mixed model": lambda s: slopes(
        inference.fit_generalized_linear_mixed_model(
            [(1.0, s * a) for a in A], HITS, [inference.random_effect(GROUPS)]
        ),
        s,
    ),
    "quantile, response": lambda s: [
        b / s
        for b in inference.fit_quantile_regression(
            rows(1.0), [s * v for v in Y], quantile=0.3
        ).coefficients
    ],
    "quantile, covariate": lambda s: [
        b * u
        for b, u in zip(
            inference.fit_quantile_regression(rows(s), Y, quantile=0.3).coefficients,
            (1.0, s, 1.0),
            strict=True,
        )
    ],
    "delta method": lambda s: [
        v
        for row in delta_method(
            lambda v: (math.exp(v[0] / s) * v[1], v[1] ** 2 + v[0] / s),
            (0.4 * s, 1.3),
            ((0.01 * s * s, 0.002 * s), (0.002 * s, 0.04)),
        ).covariance
        for v in row
    ],
    "Fisher information of scores": lambda s: [
        v * s * s
        for row in information.numerical_fisher_information(
            lambda t: Normal(t[0], t[1]), (0.3 * s, 1.2 * s)
        )
        for v in row
    ],
    "Fisher information of curvatures": lambda s: [
        v * s * s
        for row in information.numerical_fisher_information(
            lambda t: Normal(t[0], t[1]), (0.3 * s, 1.2 * s), method="hessian"
        )
        for v in row
    ],
    "implicit equation": lambda s: [
        *(
            v / s
            for v in implicit_propagation(
                lambda y, x: [
                    (y[0] / s) ** 3 + y[1] / s - x[0] / s,
                    y[1] / s - (x[1] / s) * (y[0] / s),
                ],
                [0.5 * s, 1.0 * s],
                [2.0 * s, 1.5 * s],
                [[0.01 * s * s, 0.0], [0.0, 0.04 * s * s]],
            ).standard_uncertainties
        )
    ],
    "implicit equation, residual": lambda s: (
        implicit_propagation(
            lambda y, x: [s * (y[0] * y[0] - x[0])], [1.0], [2.0], [[0.01]]
        ).estimate
    ),
    "Weibull with a covariate": lambda s: weibull(s, shape=False),
    "Weibull with two covariates": lambda s: weibull(s, shape=True),
    "latent force, values": lambda s: latent(s, 1.0),
    "latent force, times": lambda s: latent(1.0, s),
    "total variation": lambda s: [
        v / s
        for v in measurement.tv_reconstruction([s * v for v in CURVES[0]], 0.3 * s).x
    ],
    "band of a mean": lambda s: [
        v / s
        for v in measurement.simultaneous_mean_band(
            [[s * v for v in row] for row in CURVES], draws=200
        ).lower
    ],
    "two samples": lambda s: [
        energy_distance_test(
            [s * v for v in A[:30]], [s * (v + 0.3) for v in B[:40]], seed=3
        ).p_value
    ],
    "transient with a short time constant": lambda s: [
        v / u
        for v, u in zip(
            measurement.step_timing_effect(
                "first_order",
                [0.2 * s * k for k in range(1, 12)],
                (1.5, 0.7 * s),
                sd_delay=0.02 * s,
                sd_jitter=0.03 * s,
                order=2,
            ).bias,
            (1.0, s),
            strict=True,
        )
    ],
    "regression with errors in both": lambda s: [
        b * u
        for b, u in zip(
            orthogonal_distance_regression(
                RegressionModel(lambda x, b: b[0] * math.exp(-b[1] * x)),
                [0.2 * s * k for k in range(1, 11)],
                [2.0 * math.exp(-0.1 * k) + 0.01 * A[k] for k in range(1, 11)],
                (1.8, 0.4 / s),
                u_x=[0.01 * s] * 10,
                u_y=[0.01] * 10,
            ).beta,
            (1.0, s),
            strict=True,
        )
    ],
    "curvature of a likelihood": lambda s: [
        v * s * s
        for row in numerical_hessian(
            lambda t: 7.0 + 0.5 * (t[0] / s - 1.0) ** 2 + 0.1 * (t[0] * t[1] / s / s),
            (1.0 * s, 0.0),
        )
        for v in row
    ],
    "filter with differences": moving,
    "directional difference": lambda s: inverse.CallbackForward(
        2,
        2,
        lambda x: (math.exp(x[0] / s), math.sin(x[1] / s) * x[0] / s),
        derivative="central_difference",
    ).jvp((0.3 * s, 0.8 * s), (1.0 * s, -2.0 * s)),
}


class OlderFunctionsTests(unittest.TestCase):
    """The same data in units that differ by up to twelve orders each way."""

    def test_the_same_answers(self) -> None:
        """Every answer is the same number up to the accuracy of its iteration."""
        for name, question in QUESTIONS.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wanted = [float(v) for v in question(1.0)]
                size = max(map(abs, wanted))
                for k in (-40, -17, 17, 40):
                    with self.subTest(question=name, unit=f"2^{k}"):
                        found = [float(v) for v in question(2.0**k)]
                        self.assertEqual(len(found), len(wanted))
                        for a, b in zip(found, wanted, strict=True):
                            self.assertAlmostEqual(a / size, b / size, delta=3e-5)

    def test_known_answers(self) -> None:
        """Agreement between units is not enough; some answers are known."""
        s = 1e-9
        found = information.numerical_fisher_information(
            lambda t: Normal(t[0], t[1]), (0.3 * s, 1.2 * s)
        )
        for a, b in zip(
            (found[0][0], found[0][1], found[1][1]),
            (1.0 / 1.44, 0.0, 2.0 / 1.44),
            strict=True,
        ):
            self.assertAlmostEqual(a * s * s, b, delta=1e-6)
        spread = delta_method(
            lambda v: (admath.exp(v[0] / s),), (0.4 * s,), ((0.01 * s * s,),)
        ).covariance[0][0]
        self.assertAlmostEqual(spread, 0.01 * math.exp(0.8), delta=1e-8)
        root = implicit_propagation(
            lambda y, x: [y[0] * y[0] - x[0]], [s], [2.0 * s * s], [[0.04 * s**4]]
        )
        self.assertTrue(root.converged)
        self.assertAlmostEqual(root.estimate[0] / s, math.sqrt(2.0), delta=1e-9)
        wanted = 0.2 / (2.0 * math.sqrt(2.0))
        self.assertAlmostEqual(root.standard_uncertainties[0] / s, wanted, delta=1e-9)

    def test_exact_ties_still_count(self) -> None:
        """Samples that cannot be told apart have a p-value of one in every unit."""
        for s in (1e-12, 1.0, 1e12):
            with self.subTest(s=s):
                same = [s * v for v in (1.0, 2.0, 3.0, 4.0)]
                found = energy_distance_test(same, same, seed=1, permutations=99)
                self.assertGreater(found.p_value, 0.5)


if __name__ == "__main__":
    unittest.main()
