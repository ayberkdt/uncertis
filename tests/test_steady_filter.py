"""The covariance to which a Kalman filter settles."""

import math
import random
import unittest

from uncertis.inverse.filtering import (
    GaussianState,
    LinearGaussianStateSpace,
    kalman_predict,
    steady_state_kalman,
)
from uncertis.inverse.filtering.kalman import linear_gaussian_update

Matrix = tuple[tuple[float, ...], ...]


def diagonal(*values: float) -> Matrix:
    """Return a diagonal matrix."""
    return tuple(
        tuple(v if i == j else 0.0 for j in range(len(values)))
        for i, v in enumerate(values)
    )


def random_walk(noise: float, error: float) -> float:
    """Return the settled variance of a random walk that is measured in every step."""
    return 0.5 * (noise + math.sqrt(noise * noise + 4.0 * noise * error))


def relative_difference(a: Matrix, b: Matrix) -> float:
    """Return the largest difference relative to the deviations of both states."""
    sizes = [math.sqrt(row[i]) for i, row in enumerate(b)]
    return max(
        abs(v - w) / (x * y)
        for *rows, x in zip(a, b, sizes, strict=True)
        for v, w, y in zip(*rows, sizes, strict=True)
    )


class SteadyStateTests(unittest.TestCase):
    """The limit of the recursion, and the steps before it."""

    def test_a_large_and_a_small_state(self) -> None:
        """A slow state in small units is not settled when a fast large one is.

        After ten steps the change of the small variance was below ``1e-12`` of the
        large one. The function said that it had converged, with 909 times the variance.
        """
        for unit in (1.0, 1e-3, 1e-6, 1e-9, 1e6):
            size = unit * unit
            model = LinearGaussianStateSpace(
                diagonal(0.5, 1.0),
                diagonal(1.0, 1e-8 * size),
                diagonal(1.0, 1.0),
                diagonal(1.0, size),
                (0.0, 0.0),
                diagonal(1.0, size),
            )
            with self.subTest(unit=unit):
                found = steady_state_kalman(model)
                self.assertTrue(found.converged)
                self.assertAlmostEqual(
                    found.predicted_covariance[1][1] / size / random_walk(1e-8, 1.0),
                    1.0,
                    delta=1e-11,
                )
                # p = p / (4 (1 + p)) + 1
                p = found.predicted_covariance[0][0]
                self.assertAlmostEqual(p, 0.25 * p / (1.0 + p) + 1.0, delta=1e-14)
                self.assertEqual(found.predicted_covariance[0][1], 0.0)
                rough = steady_state_kalman(model, tolerance=1e-3)
                self.assertLess(rough.iterations, found.iterations)
                self.assertLess(
                    relative_difference(
                        rough.predicted_covariance, found.predicted_covariance
                    ),
                    1e-3,
                )

    def test_very_slow_filters(self) -> None:
        """A billion steps are thirty doublings. They cost some digits."""
        for noise, digits in ((1e-6, 1e-12), (1e-12, 1e-10), (1e-18, 1e-7)):
            model = LinearGaussianStateSpace(
                ((1.0,),), ((noise,),), ((1.0,),), ((1.0,),), (0.0,), ((100.0,),)
            )
            with self.subTest(noise=noise):
                found = steady_state_kalman(model)
                self.assertTrue(found.converged)
                self.assertGreater(found.iterations, 1.0 / math.sqrt(noise))
                self.assertAlmostEqual(
                    found.predicted_covariance[0][0] / random_walk(noise, 1.0),
                    1.0,
                    delta=digits,
                )

    def test_a_constant_that_is_measured(self) -> None:
        """The variance of a mean falls like ``r/k`` and never settles."""
        model = LinearGaussianStateSpace(
            ((1.0,),), ((0.0,),), ((1.0,),), ((4.0,),), (0.0,), ((1.0,),)
        )
        found = steady_state_kalman(model, max_iterations=1000)
        self.assertFalse(found.converged)
        self.assertEqual(found.iterations, 512)
        self.assertAlmostEqual(
            found.predicted_covariance[0][0], 1.0 / (1.0 + 512 / 4.0), delta=1e-15
        )
        self.assertFalse(steady_state_kalman(model).converged)

    def test_steps_of_the_recursion(self) -> None:
        """Eight steps at once are eight steps one after the other."""
        stream = random.Random(754)
        for turn in range(40):
            n, m = stream.randint(1, 4), stream.randint(1, 2)
            units = [10.0 ** stream.uniform(-6.0, 6.0) for _ in range(n)]
            f = tuple(
                tuple(stream.gauss(0.0, 0.7) * a / b for b in units) for a in units
            )
            half = [[stream.gauss(0.0, 1.0) * a for _ in range(n)] for a in units]
            q = tuple(
                tuple(math.fsum(map(float.__mul__, x, y)) for y in half) for x in half
            )
            h = tuple(
                tuple(stream.gauss(0.0, 1.0) / b for b in units) for _ in range(m)
            )
            model = LinearGaussianStateSpace(
                f,
                q,
                h,
                diagonal(*(1.0 + k for k in range(m))),
                (0.0,) * n,
                diagonal(*(3.0 * u * u for u in units)),
            )
            state = kalman_predict(
                model, GaussianState(model.initial_mean, model.initial_covariance)
            )
            zero = (0.0,) * m
            for _ in range(8):
                update = linear_gaussian_update(
                    state, zero, zero, h, model.observation_covariance
                )
                state = kalman_predict(model, update.state)
            with self.subTest(turn=turn):
                found = steady_state_kalman(model, max_iterations=8, tolerance=1e-300)
                self.assertTrue(found.iterations == 8 or found.converged)
                self.assertLess(
                    relative_difference(found.predicted_covariance, state.covariance),
                    1e-11,
                )

    def test_an_unstable_state_that_nobody_sees(self) -> None:
        """The covariance grows without a limit, and the result says so."""
        model = LinearGaussianStateSpace(
            diagonal(1.5, 0.5),
            diagonal(1.0, 1.0),
            ((0.0, 1.0),),
            ((1.0,),),
            (0.0, 0.0),
            diagonal(1.0, 1.0),
        )
        found = steady_state_kalman(model)
        self.assertFalse(found.converged)
        self.assertGreater(found.predicted_covariance[0][0], 1e100)


if __name__ == "__main__":
    unittest.main()
