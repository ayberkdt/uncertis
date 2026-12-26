"""How much information a controller needs: rates, designs and bounds."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from uncertis.dynamics.control import (
    ControlInformation,
    information_for_control,
    least_data_rate,
    solve_discrete_riccati,
)

Rows = Sequence[Sequence[float]]


def times(a: Rows, b: Rows) -> list[list[float]]:
    """Return the product of two matrices."""
    columns = list(zip(*b, strict=True))
    return [
        [
            math.fsum(p * q for p, q in zip(row, column, strict=True))
            for column in columns
        ]
        for row in a
    ]


def plus(a: Rows, b: Rows, factor: float = 1.0) -> list[list[float]]:
    """Return a sum of two matrices."""
    return [
        [p + factor * q for p, q in zip(r, s, strict=True)]
        for r, s in zip(a, b, strict=True)
    ]


def turned(a: Rows) -> list[list[float]]:
    """Return the transposed matrix."""
    return [list(column) for column in zip(*a, strict=True)]


def determinant(a: Rows) -> float:
    """Return a determinant by elimination."""
    rows, value = [list(row) for row in a], 1.0
    for i in range(len(rows)):
        k = max(range(i, len(rows)), key=lambda r, i=i: abs(rows[r][i]))
        if k != i:
            rows[i], rows[k], value = rows[k], rows[i], -value
        value *= rows[i][i]
        for r in range(i + 1, len(rows)):
            share = rows[r][i] / rows[i][i]
            rows[r] = [p - share * q for p, q in zip(rows[r], rows[i], strict=True)]
    return value


def plant(
    rng: random.Random, size: int
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """Return a random plant with one input, and a covariance of its noise."""
    a = [[rng.gauss(0, 0.6) for _ in range(size)] for _ in range(size)]
    b = [[rng.gauss(0, 1)] for _ in range(size)]
    g = [[rng.gauss(0, 1) for _ in range(size)] for _ in range(size)]
    w = [
        [v + 0.1 * (i == j) for j, v in enumerate(row)]
        for i, row in enumerate(times(g, turned(g)))
    ]
    return a, b, w


class RateTests(unittest.TestCase):
    """The rate that stability needs."""

    def test_unstable_modes_count(self) -> None:
        """Only eigenvalues outside of the unit circle need information."""
        self.assertAlmostEqual(least_data_rate([[2, 1], [0, 0.5]]), 1.0, places=14)
        turning = [[1.2, 1.0], [-1.0, 1.2]]
        self.assertAlmostEqual(least_data_rate(turning), math.log2(2.44), places=14)
        self.assertEqual(least_data_rate([[0.9, 5.0], [0.0, -0.9]]), 0.0)
        self.assertAlmostEqual(
            least_data_rate([[3.0]], unit="nats"), math.log(3.0), places=14
        )

    def test_wrong_arguments(self) -> None:
        """Matrices that are not square and unknown units are refused."""
        with self.assertRaises(ValueError):
            least_data_rate([[1.0, 2.0]])
        with self.assertRaises(ValueError):
            least_data_rate([[1.0]], unit="bytes")  # type: ignore[arg-type]


class DesignTests(unittest.TestCase):
    """The least information for a cost."""

    def test_one_state(self) -> None:
        """For one state the information is known."""
        for a, cost in ((1.2, 4.0), (0.7, 1.4), (-2.0, 30.0)):
            found = information_for_control(
                [[a]], [[1.0]], [[1.0]], [[1.0]], [[0.5]], cost, unit="nats"
            )
            s = found.least_cost
            self.assertAlmostEqual(s, 1.0 + a * a * s * 0.5 / (0.5 + s), places=12)
            weight = (a * s) ** 2 / (0.5 + s)
            exact = 0.5 * math.log(a * a + weight / (cost - s))
            self.assertAlmostEqual(found.information, exact, places=13)
            self.assertAlmostEqual(found.lower, exact, places=12)

    def loop(self, found: ControlInformation, a: Rows, b: Rows, w: Rows) -> list[Rows]:
        """Return the covariances of state and estimate of the closed loop."""
        size = len(a)
        gain, sensor = found.filter_gain, found.sensor
        closed = plus(a, times(b, found.feedback), -1.0)
        read = times(times(gain, sensor), a)
        # The error e = x - z obeys e+ = (A - G C A) e + (I - G C) w - G v.
        own = plus(a, read, -1.0)
        keep = plus(
            [[float(i == j) for j in range(size)] for i in range(size)],
            times(gain, sensor),
            -1.0,
        )
        noise = plus(times(times(keep, w), turned(keep)), times(gain, turned(gain)))
        error = [[0.0] * size for _ in range(size)]
        estimate = [[0.0] * size for _ in range(size)]
        for _ in range(3000):
            # z+ = (A - B K) z + G (C (A e + w) + v), and z is independent of e.
            fresh = plus(times(times(a, error), turned(a)), w)
            jump = times(gain, times(times(sensor, fresh), turned(sensor)))
            jump = plus(times(jump, turned(gain)), times(gain, turned(gain)))
            estimate = plus(times(times(closed, estimate), turned(closed)), jump)
            error = plus(times(times(own, error), turned(own)), noise)
        return [error, estimate]

    def test_designs_keep_their_promise(self) -> None:
        """Sensor, filter and feedback have the promised cost and information."""
        rng = random.Random(4)
        for size in (2, 2, 3):
            a, b, w = plant(rng, size)
            q = [[float(i == j) for j in range(size)] for i in range(size)]
            regulator = solve_discrete_riccati(a, b, q, [[0.3]])
            least = math.fsum(
                math.fsum(p * v for p, v in zip(r, s, strict=True))
                for r, s in zip(regulator.cost, w, strict=True)
            )
            cost = 1.3 * least
            found = information_for_control(a, b, w, q, [[0.3]], cost, unit="nats")
            self.assertAlmostEqual(found.least_cost, least, places=9)
            self.assertLessEqual(found.cost, cost)
            self.assertLessEqual(found.information - found.lower, 1.1e-9)
            error, estimate = self.loop(found, a, b, w)
            state = plus(error, estimate)
            force = times(times(found.feedback, estimate), turned(found.feedback))
            paid = math.fsum(state[i][i] for i in range(size)) + 0.3 * force[0][0]
            self.assertAlmostEqual(paid / found.cost, 1.0, places=9)
            ahead = plus(times(times(a, error), turned(a)), w)
            used = 0.5 * math.log(determinant(ahead) / determinant(error))
            self.assertAlmostEqual(used, found.information, places=9)

    def test_no_random_design_is_better(self) -> None:
        """Other covariances with the same cost need more information."""
        rng = random.Random(8)
        a, b, w = plant(rng, 2)
        q = [[1.0, 0.0], [0.0, 1.0]]
        cost = 1.5 * information_for_control(a, b, w, q, [[1.0]], 1e9).least_cost
        found = information_for_control(a, b, w, q, [[1.0]], cost, unit="nats")
        tried = 0
        for _ in range(4000):
            g = [[rng.gauss(0, 1) for _ in range(2)] for _ in range(2)]
            p = times(g, turned(g))
            weight = self.weight(found, a, b, q)
            share = math.fsum(
                math.fsum(u * v for u, v in zip(r, s, strict=True))
                for r, s in zip(weight, p, strict=True)
            )
            p = [[v * (cost - found.least_cost) / share for v in row] for row in p]
            ahead = plus(times(times(a, p), turned(a)), w)
            rest = plus(ahead, p, -1.0)
            if rest[0][0] <= 0.0 or determinant(rest) <= 0.0:
                continue
            tried += 1
            used = 0.5 * math.log(determinant(ahead) / determinant(p))
            self.assertGreaterEqual(used, found.lower - 1e-12)
        self.assertGreater(tried, 100)

    @staticmethod
    def weight(found: ControlInformation, a: Rows, b: Rows, q: Rows) -> Rows:
        """Return the cost of a unit of the covariance of the error."""
        s = solve_discrete_riccati(a, b, q, [[1.0]]).cost
        inner = 1.0 + times(times(turned(b), s), b)[0][0]
        k = found.feedback
        return [[v * inner for v in row] for row in times(turned(k), k)]

    def test_states_of_very_different_size(self) -> None:
        """The proof does not get lost if the last steps spoil it."""
        plant = [
            [0.0984, -3970.0, 3380.0, 8380.0],
            [0.00014, 1.76, -0.49, -0.157],
            [5.55e-05, -0.127, 0.077, 1.73],
            [-3.05e-06, 0.172, 0.76, 0.0686],
        ]
        noise = [
            [3.72e8, -6290.0, 4810.0, -6780.0],
            [-6290.0, 0.358, 0.288, 0.847],
            [4810.0, 0.288, 2.56, 1.36],
            [-6780.0, 0.847, 1.36, 9.4],
        ]
        weights = [7.24e-09, 0.0, 454.0, 1.0]
        found = information_for_control(
            plant,
            [[-1220.0], [0.646], [-0.16], [-0.145]],
            noise,
            [[w if i == j else 0.0 for j in range(4)] for i, w in enumerate(weights)],
            [[444.0]],
            1.56e7,
            unit="nats",
        )
        self.assertLessEqual(found.lower, found.information)
        self.assertLess(found.information - found.lower, 1e-5)

    def test_limits(self) -> None:
        """More cost needs less information, down to the rate of stability."""
        a, b = [[1.01, 0.05], [0.5, 1.01]], [[0.001], [0.05]]
        w, q = [[1e-6, 0.0], [0.0, 1e-4]], [[1.0, 0.0], [0.0, 0.0]]
        least = information_for_control(a, b, w, q, [[0.001]], 1.0).least_cost
        values = [
            information_for_control(a, b, w, q, [[0.001]], factor * least)
            for factor in (1.01, 1.5, 5.0, 100.0, 1e9)
        ]
        for more, less in zip(values, values[1:], strict=False):
            self.assertGreater(more.information, less.information)
        rate = least_data_rate(a)
        self.assertGreaterEqual(values[-1].information, rate)
        self.assertAlmostEqual(values[-1].information, rate, places=4)
        # One reading is enough here: the second row of the sensor is nearly zero.
        sizes = [math.hypot(*row) for row in values[1].sensor]
        self.assertLess(sizes[1], 1e-3 * sizes[0])

    def test_stable_plant_without_information(self) -> None:
        """If the cost allows it, nothing has to be measured."""
        found = information_for_control(
            [[0.5, 0.2], [0.0, 0.6]],
            [[0.0], [1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0]],
            100.0,
        )
        self.assertLess(found.information, 1e-8)
        self.assertEqual(found.lower, 0.0)

    def test_wrong_arguments(self) -> None:
        """Costs that nobody can reach and noise on some states only are refused."""
        one, two = [[1.0]], [[1.0, 0.0], [0.0, 1.0]]
        with self.assertRaises(ValueError):
            information_for_control([[1.2]], one, one, one, one, 0.5)
        with self.assertRaises(ValueError):
            information_for_control(
                [[1.0, 0.1], [0.0, 1.0]],
                [[0.0], [0.1]],
                [[0, 0], [0, 1]],
                two,
                one,
                9.0,
            )
        with self.assertRaises(ArithmeticError):
            information_for_control(
                [[2.0, 0], [0, 0.5]], [[0], [1]], two, two, one, 9.0
            )


if __name__ == "__main__":
    unittest.main()
