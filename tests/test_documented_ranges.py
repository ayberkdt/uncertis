"""A number outside of the documented range must not lead to an answer.

The docstring of every function below gives a range for an argument that an earlier
version did not check: the formula gave a number for a negative variance, a
probability below zero for a negative age, and so on. Every call is made once with good
numbers. Then one argument after the other leaves its range, and the call must refuse.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from uncertis.engineering.cost import cost_for_joint_confidence
from uncertis.engineering.reliability.design_points import bulge_value
from uncertis.inverse.nonlinear.discrepancy import discrepancy_kernel
from uncertis.inverse.nonlinear.error_correlation import error_correlation_kernel
from uncertis.measurement.calibration.calibration import deming_slope
from uncertis.measurement.data.structural_chain import rayleigh_coefficients
from uncertis.measurement.inference.profile_likelihood_sbc import (
    sbc_from_ranks,
    simulation_based_calibration,
)
from uncertis.measurement.inference.sbc_vector import vector_sbc
from uncertis.measurement.traceability.oot_age_detection_piecewise import AgeDetection
from uncertis.numerics.autodiff.reverse import reverse_gradient
from uncertis.numerics.transforms.planning import prime_factors
from uncertis.stats.inference.testing.edf import (
    kolmogorov_exact_sf,
    smirnov_one_sided_sf,
)
from uncertis.uq import QuantityOfInterest
from uncertis.uq.bayesian.output import summarize_draws
from uncertis.uq.gum.functional import simultaneous_band
from uncertis.uq.modeling.benchmarks import four_branch
from uncertis.uq.modeling.fitting import archimedean_theta_from_tau
from uncertis.uq.surrogates.gaussian_process import (
    gaussian_process_log_marginal_likelihood,
    kernel_value,
)
from uncertis.uq.surrogates.gp_advanced import (
    LinearDifferentialOperator,
    derivative_kernel_blocks,
    operator_covariances,
)
from uncertis.uq.verification.experiment import refinement_study
from uncertis.workflow.measurement_report import round_to_uncertainty

NAN = math.nan


class Trial(NamedTuple):
    """A call, arguments inside of their ranges, and values outside of them."""

    call: Callable[..., Any]
    good: Mapping[str, Any]
    bad: Mapping[str, tuple[Any, ...]]


CURVES = [[0.0, 1.0], [0.2, 0.7], [0.1, 1.4], [-0.1, 0.9]]
PAIR = {"left": (0.1, 0.4), "right": (0.3, 0.2), "length_scales": (0.5, 0.8)}
SCALES = ((0.5, 0.0), (-0.5, 0.8), (NAN, 0.8))


def _normal(rng: random.Random) -> float:
    return rng.gauss(0.0, 1.0)


TRIALS = {
    "detection by age": Trial(
        AgeDetection(0.2, 0.9, 3.0).probability, {"age": 1.0}, {"age": (-1.0, NAN)}
    ),
    "copula": Trial(
        archimedean_theta_from_tau,
        {"family": "clayton", "tau": 0.5, "dimension": 3},
        {"dimension": (1, 0, -2)},
    ),
    "damping": Trial(
        rayleigh_coefficients,
        {"omega_a": 2.0, "omega_b": 9.0, "zeta_a": 0.02, "zeta_b": 0.05},
        {"zeta_a": (-0.01, NAN), "zeta_b": (-0.01, NAN)},
    ),
    "joint confidence": Trial(
        cost_for_joint_confidence,
        {
            "costs": [1.0, 2.0, 3.0],
            "schedules": [1.0, 1.0, 2.0],
            "schedule_target": 1.5,
            "level": 0.5,
        },
        {"level": (0.0, 1.0, NAN)},
    ),
    "slope": Trial(
        deming_slope,
        {"sxx": 4.0, "szz": 9.0, "sxz": 5.0, "variance_ratio": 1.0},
        {"sxx": (0.0, -1.0, NAN), "szz": (-1.0, NAN)},
    ),
    "discrepancy": Trial(
        discrepancy_kernel,
        {"kernel": "matern52", "variance": 1.7, **PAIR},
        {"variance": (-1.0, NAN), "length_scales": SCALES},
    ),
    "correlation of errors": Trial(
        error_correlation_kernel,
        {"kernel": "exponential", "scaled_distance": 0.7},
        {"scaled_distance": (-1.0, NAN)},
    ),
    "kernel": Trial(
        kernel_value,
        {"kernel": "matern32", "signal_variance": 2.0, **PAIR},
        {"signal_variance": (0.0, -1.0, NAN), "length_scales": SCALES},
    ),
    "derivatives of a kernel": Trial(
        derivative_kernel_blocks,
        {
            "kernel": "matern52",
            "x": (0.1, 0.4),
            "y": (0.3, 0.2),
            "length_scales": (0.5, 0.8),
            "signal_variance": 1.7,
        },
        {"signal_variance": (0.0, -1.0, NAN), "length_scales": SCALES},
    ),
    "operator": Trial(
        operator_covariances,
        {
            "operator": LinearDifferentialOperator((0.0, 1.0)),
            "delta": 0.3,
            "length_scale": 0.9,
            "signal_variance": 1.4,
        },
        {"length_scale": (0.0, -1.0, NAN), "signal_variance": (0.0, -1.0, NAN)},
    ),
    "likelihood": Trial(
        gaussian_process_log_marginal_likelihood,
        {
            "points": [[0.0], [1.0], [2.5]],
            "targets": [0.1, 0.4, -0.3],
            "log_parameters": [0.0, 0.0],
            "nugget": 0.0,
        },
        {"nugget": (-1e-12, NAN)},
    ),
    "rounding": Trial(
        round_to_uncertainty,
        {"value": 12.3, "uncertainty": 0.04},
        {"uncertainty": (-1.0,)},
    ),
    "ranks": Trial(
        sbc_from_ranks,
        {"ranks": [0, 1, 2, 3], "draws": 3, "bins": 2, "alpha": 0.01},
        {"alpha": (0.0, 1.0, NAN)},
    ),
    "calibration by simulation": Trial(
        simulation_based_calibration,
        {
            "prior_draw": _normal,
            "simulate": lambda theta, rng: theta + rng.gauss(0.0, 1.0),
            "posterior_draws": lambda y, rng, count: [
                rng.gauss(0.5 * y, math.sqrt(0.5)) for _ in range(count)
            ],
            "replications": 10,
            "draws": 3,
            "bins": 2,
            "seed": 1,
            "alpha": 0.01,
        },
        {"alpha": (0.0, 1.0, NAN)},
    ),
    "calibration of vectors": Trial(
        vector_sbc,
        {
            "prior_draw": lambda rng: [rng.gauss(0.0, 1.0)],
            "simulate": lambda theta, rng: theta[0] + rng.gauss(0.0, 1.0),
            "posterior_draws": lambda y, rng, count: [
                [rng.gauss(0.5 * y, math.sqrt(0.5))] for _ in range(count)
            ],
            "replications": 10,
            "draws": 3,
            "bins": 2,
            "seed": 1,
            "alpha": 0.01,
        },
        {"alpha": (0.0, 1.0, NAN)},
    ),
    "one-sided tail": Trial(
        smirnov_one_sided_sf, {"count": 5, "statistic": 0.3}, {"count": (0, -1)}
    ),
    "tail of no number": Trial(
        smirnov_one_sided_sf, {"count": 5, "statistic": 0.3}, {"statistic": (NAN,)}
    ),
    "band": Trial(
        simultaneous_band,
        {"draws": CURVES, "probability": 0.9},
        {"probability": (0.0, 1.0, NAN)},
    ),
    "limit state": Trial(
        four_branch, {"u1": 0.5, "u2": -0.2, "k": 7.0}, {"k": (0.0, -1.0, NAN)}
    ),
    "factors": Trial(prime_factors, {"n": 12}, {"n": (0, -6)}),
    "summary of draws": Trial(
        summarize_draws,
        {"values": (1.0, 2.0, 4.0), "probabilities": (0.1, 0.5)},
        {"probabilities": ((0.0, 0.5), (0.1, 1.0), (0.1, NAN))},
    ),
    "bulges": Trial(
        bulge_value,
        {
            "u": (0.5,),
            "centers": ((1.0,), (3.0,)),
            "radii": (2.0, 1.0),
            "heights": (3.0, 1.0),
        },
        {
            "radii": ((0.0, 1.0), (2.0, -1.0), (NAN, 1.0)),
            "heights": ((-1.0, 1.0), (3.0, NAN)),
        },
    ),
}


class RangeTests(unittest.TestCase):
    """The ranges that the docstrings give."""

    def test_arguments_outside_of_their_ranges(self) -> None:
        """Good arguments give an answer, and one bad argument ends the call."""
        for name, trial in TRIALS.items():
            self.assertIsNotNone(trial.call(**trial.good), name)
            for argument, values in trial.bad.items():
                for value in values:
                    with (
                        self.subTest(name, argument=argument, value=value),
                        self.assertRaises(ValueError),
                    ):
                        trial.call(**{**trial.good, argument: value})

    def test_the_ends_that_belong_to_a_range(self) -> None:
        """Zero stays allowed where the docstring allows it."""
        self.assertAlmostEqual(AgeDetection(0.2, 0.9, 3.0).probability(0.0), 0.2)
        self.assertEqual(rayleigh_coefficients(2.0, 0.0, 9.0, 0.0), (0.0, 0.0))
        self.assertEqual(
            discrepancy_kernel("matern52", (0.1,), (0.2,), (1.0,), 0.0), 0.0
        )
        self.assertEqual(error_correlation_kernel("matern32", 0.0), 1.0)
        self.assertEqual(round_to_uncertainty(2.5, 0.0), ("2.5", "0"))
        self.assertEqual(prime_factors(1), ())
        self.assertAlmostEqual(archimedean_theta_from_tau("clayton", 0.5, 2), 2.0)

    def test_tails_beyond_the_range_of_the_statistic(self) -> None:
        """The tail is one below the smallest distance and zero above the largest."""
        for tail in (smirnov_one_sided_sf, kolmogorov_exact_sf):
            self.assertEqual([tail(5, d) for d in (-1.0, 0.0, 1.0, 2.0)], [1, 1, 0, 0])

    def test_spacing_before_any_run(self) -> None:
        """A wrong spacing ends the study before the model runs."""
        runs = []

        def model(inputs: Mapping[str, float]) -> dict[str, float]:
            runs.append(inputs["h"])
            return {"y": 1.0 + inputs["h"] ** 2}

        quantity = QuantityOfInterest("y", "value")
        refinement_study(model, quantity, {}, [0.4, 0.2, 0.1])
        self.assertEqual(runs, [0.4, 0.2, 0.1])
        for spacing in (0.0, -0.1, NAN):
            with self.subTest(spacing), self.assertRaises(ValueError):
                refinement_study(model, quantity, {}, [0.4, 0.2, spacing])
        self.assertEqual(runs, [0.4, 0.2, 0.1])

    def test_correlation_of_a_variable(self) -> None:
        """An uncertain correlation length still has a derivative."""
        for kernel, slope in (
            ("exponential", lambda h: -math.exp(-h)),
            ("matern32", lambda h: -3.0 * h * math.exp(-math.sqrt(3.0) * h)),
        ):
            (found,) = reverse_gradient(
                lambda point, name=kernel: error_correlation_kernel(
                    name, 0.6 / point[0]
                ),
                [1.5],
            )
            self.assertAlmostEqual(found, slope(0.4) * -0.6 / 1.5**2, places=14)


if __name__ == "__main__":
    unittest.main()
