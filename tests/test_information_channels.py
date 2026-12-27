"""Capacity of channels, codes of finite length and best levels."""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.stats.information import (
    best_quantizer,
    channel_capacity,
    code_error_bound,
    vector_channel_capacity,
    water_filling,
)


def binary_entropy(p: float) -> float:
    """Return the entropy of a biased coin."""
    return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)


def random_law(rng: random.Random, size: int, sharp: int = 1) -> list[float]:
    """Return a random law, uneven for a large ``sharp``."""
    parts = [rng.expovariate(1.0) ** sharp for _ in range(size)]
    return [v / sum(parts) for v in parts]


def alternating(channel: list[list[float]], rounds: int) -> float:
    """Return the information after some rounds of the classical iteration."""
    p = [1.0 / len(channel)] * len(channel)
    value = 0.0
    for _ in range(rounds):
        q = [
            sum(a * row[y] for a, row in zip(p, channel, strict=True))
            for y in range(len(channel[0]))
        ]
        far = [
            sum(w * math.log(w / b) for w, b in zip(row, q, strict=True) if w > 0)
            for row in channel
        ]
        value = sum(a * d for a, d in zip(p, far, strict=True))
        weights = [a * math.exp(d) for a, d in zip(p, far, strict=True)]
        p = [w / sum(weights) for w in weights]
    return value


class CapacityTests(unittest.TestCase):
    """The two bounds and what they enclose."""

    def assert_encloses(self, result: object, exact: float) -> None:
        """Check that a value lies between narrow bounds."""
        self.assertLessEqual(result.lower, exact + 1e-15)
        self.assertGreaterEqual(result.upper, exact - 1e-15)
        self.assertLessEqual(result.upper - result.lower, 1e-9)
        self.assertTrue(result.converged)

    def test_closed_forms(self) -> None:
        """Families whose capacity is known lie inside the bounds."""
        e, z, q, n = 0.11, 0.3, 5, 6
        cases = [
            ([[1 - e, e], [e, 1 - e]], math.log(2) - binary_entropy(e)),
            ([[1 - e, e, 0], [0, e, 1 - e]], (1 - e) * math.log(2)),
            ([[1, 0], [z, 1 - z]], math.log(1 + (1 - z) * z ** (z / (1 - z)))),
            (
                [
                    [1 - e if i == j else e / (q - 1) for j in range(q)]
                    for i in range(q)
                ],
                math.log(q) - binary_entropy(e) - e * math.log(q - 1),
            ),
            (
                [[0.5 * (j in (i, (i + 1) % n)) for j in range(n)] for i in range(n)],
                math.log(n / 2),
            ),
            ([[0.2, 0.3, 0.5]] * 4, 0.0),
            ([[float(i == j) for j in range(4)] for i in range(4)], math.log(4)),
            ([[1, 0], [0, 1], [0.5, 0.5], [0.2, 0.8]], math.log(2)),
        ]
        for channel, exact in cases:
            with self.subTest(exact=exact):
                self.assert_encloses(channel_capacity(channel), exact)

    def test_random_channels(self) -> None:
        """The classical iteration never leaves the bounds."""
        rng = random.Random(4)
        for _ in range(25):
            size, width = rng.randint(2, 7), rng.randint(2, 7)
            channel = [random_law(rng, width, rng.choice([1, 3])) for _ in range(size)]
            result = channel_capacity(channel)
            self.assertLessEqual(result.upper - result.lower, 1e-9)
            value = alternating(channel, 400)
            self.assertLessEqual(value, result.upper + 1e-14)
            self.assertLessEqual(result.lower - value, 2e-2)
            self.assertAlmostEqual(math.fsum(result.inputs), 1.0, places=12)

    def test_costs(self) -> None:
        """The budget is kept, and its price is the slope of the capacity."""
        e, b = 0.1, 0.2
        channel = [[1 - e, e], [e, 1 - e]]
        result = channel_capacity(channel, costs=[0, 1], budget=b)
        ones = b * (1 - e) + (1 - b) * e
        self.assert_encloses(result, binary_entropy(ones) - binary_entropy(e))
        self.assertLessEqual(result.cost, b * (1 + 1e-12))
        slope = (1 - 2 * e) * math.log((1 - ones) / ones)
        self.assertAlmostEqual(result.price, slope, delta=1e-4)
        free = channel_capacity(channel, costs=[3, 5], budget=4.5)
        self.assert_encloses(free, math.log(2) - binary_entropy(e))
        self.assertLess(free.price, 1e-6)
        only = channel_capacity(channel, costs=[0, 1], budget=0)
        self.assertLess(only.upper, 1e-14)
        self.assertEqual(only.inputs, (1.0, 0.0))

    def test_costs_of_random_channels(self) -> None:
        """The bounds meet for budgets far below and near the free optimum."""
        rng = random.Random(9)
        for _ in range(25):
            size = rng.randint(2, 6)
            channel = [random_law(rng, 5, 2) for _ in range(size)]
            costs = [rng.random() * 10 ** rng.randint(-3, 3) for _ in range(size)]
            free = channel_capacity(channel)
            mean = sum(p * c for p, c in zip(free.inputs, costs, strict=True))
            budget = min(costs) + rng.choice([1e-6, 0.3, 0.99, 1.5]) * (
                mean - min(costs)
            )
            result = channel_capacity(channel, costs=costs, budget=budget)
            self.assertTrue(result.converged)
            self.assertLessEqual(result.lower, free.upper)
            self.assertLessEqual(result.cost, budget * (1 + 1e-12))

    def test_many_inputs(self) -> None:
        """Channels with many inputs use the other solver, with the same bounds."""
        n, e = 130, 0.2
        channel = [
            [1 - e if i == j else e / (n - 1) for j in range(n)] for i in range(n)
        ]
        exact = math.log(n) - binary_entropy(e) - e * math.log(n - 1)
        result = channel_capacity(channel, tolerance=1e-8)
        self.assertLessEqual(result.lower, exact + 1e-14)
        self.assertGreaterEqual(result.upper, exact - 1e-14)
        self.assertLessEqual(result.upper - result.lower, 1e-8)

    def test_units(self) -> None:
        """Bits are nats divided by the logarithm of two."""
        channel = [[0.9, 0.1], [0.3, 0.7]]
        nats, bits = channel_capacity(channel), channel_capacity(channel, unit="bits")
        self.assertAlmostEqual(bits.value * math.log(2), nats.value, places=12)
        self.assertAlmostEqual(
            bits.dispersion() * math.log(2) ** 2, nats.dispersion(), places=9
        )

    def test_wrong_arguments(self) -> None:
        """Tables that are no channel are refused."""
        good = [[0.5, 0.5], [0.1, 0.9]]
        for channel in ([], [[0.5, 0.6]], [[1.0], [0.5, 0.5]], [[math.nan, 1.0]]):
            with self.assertRaises(ValueError):
                channel_capacity(channel)
        for options in (
            {"costs": [0, 1]},
            {"costs": [1, 2], "budget": 0.5},
            {"costs": [1], "budget": 2},
            {"tolerance": 0.0},
        ):
            with self.assertRaises(ValueError):
                channel_capacity(good, **options)


class CodeTests(unittest.TestCase):
    """Codes of finite length."""

    def test_errors_of_random_codes(self) -> None:
        """The mean error of random codes, by enumeration, is below the bound."""
        channel = [[0.9, 0.1], [0.3, 0.7]]
        law = [0.5, 0.5]
        for length, messages in ((2, 2), (5, 2), (3, 3)):
            words = list(itertools.product(range(2), repeat=length))
            weight = {
                (w, y): math.prod(channel[a][b] for a, b in zip(w, y, strict=True))
                for w in words
                for y in words
            }
            total = 0.0
            for code in itertools.product(words, repeat=messages):
                chance = math.prod(law[a] for w in code for a in w)
                right = sum(max(weight[w, y] for w in code) for y in words) / messages
                total += chance * (1.0 - right)
            bound = code_error_bound(channel, messages, length, inputs=law)
            self.assertLessEqual(total, bound)

    def test_sizes(self) -> None:
        """The three numbers are ordered and grow towards the capacity."""
        e = 0.11
        capacity = channel_capacity([[1 - e, e], [e, 1 - e]], unit="bits")
        spread = e * (1 - e) * math.log2((1 - e) / e) ** 2
        self.assertAlmostEqual(capacity.dispersion(), spread, places=9)
        for length in (100, 1000, 10000):
            size = capacity.code_size(length, 1e-3)
            self.assertLess(size.guaranteed, size.estimate)
            self.assertLess(size.estimate, size.limit)
        self.assertGreater(size.guaranteed / 10000, 0.9 * capacity.value)
        # The guaranteed size is one that the bound of the error accepts.
        size = capacity.code_size(200, 1e-2)
        count = int(2**size.guaranteed)
        channel = [[1 - e, e], [e, 1 - e]]
        self.assertLessEqual(code_error_bound(channel, count, 200), 1e-2 * (1 + 1e-9))
        self.assertGreater(code_error_bound(channel, 2 * count, 200), 1e-2)

    def test_more_messages_than_the_channel_can_tell_apart(self) -> None:
        """Without noise the best error is known, and the limit allows for it."""
        noiseless = channel_capacity([[1.0, 0.0], [0.0, 1.0]])
        for length in (1, 5, 40):
            for error in (0.05, 0.4):
                # M messages in 2^n words: a share 2^n / M arrives.
                reached = length * math.log(2) - math.log1p(-error)
                self.assertLessEqual(reached, noiseless.code_size(length, error).limit)

    def test_wrong_arguments(self) -> None:
        """Errors outside the range and budgets are refused."""
        channel = [[0.9, 0.1], [0.3, 0.7]]
        with self.assertRaises(ValueError):
            channel_capacity(channel).code_size(10, 0.6)
        with self.assertRaises(ValueError):
            channel_capacity(channel, costs=[0, 1], budget=0.1).code_size(10, 0.1)
        with self.assertRaises(ValueError):
            code_error_bound(channel, 2, 10, inputs=[0.5, 0.6])


class QuantizerTests(unittest.TestCase):
    """The best levels for two hypotheses."""

    def test_exhaustive_search(self) -> None:
        """No other map of the readings keeps more information."""
        rng = random.Random(2)
        for _ in range(20):
            width, levels = rng.randint(2, 6), rng.randint(1, 3)
            parts = [random_law(rng, width, 2) for _ in range(2)]
            joint = [[0.4 * v for v in parts[0]], [0.6 * v for v in parts[1]]]
            best = 0.0
            for groups in itertools.product(range(levels), repeat=width):
                value = 0.0
                for level in range(levels):
                    cells = [
                        sum(row[y] for y in range(width) if groups[y] == level)
                        for row in joint
                    ]
                    for cell, prior in zip(cells, (0.4, 0.6), strict=True):
                        if cell > 0:
                            value += cell * math.log(cell / (prior * sum(cells)))
                best = max(best, value)
            result = best_quantizer(joint, levels)
            self.assertAlmostEqual(result.information, best, places=13)
            self.assertLessEqual(result.information, result.full + 1e-15)

    def test_equal_readings_cost_nothing(self) -> None:
        """Readings with the same meaning share a level without a loss."""
        joint = [[0.1, 0.2, 0.05, 0.05], [0.15, 0.3, 0.075, 0.075]]
        result = best_quantizer(joint, 1)
        self.assertAlmostEqual(result.information, 0.0, places=15)
        self.assertAlmostEqual(result.full, 0.0, places=15)


class PowerTests(unittest.TestCase):
    """Power for normal channels."""

    def test_water_level(self) -> None:
        """Powers fill up to a level, and weak channels get none."""
        result = water_filling([1.0, 2.0, 4.0], 3.0)
        for power, wanted in zip(result.powers, (2.0, 1.0, 0.0), strict=True):
            self.assertAlmostEqual(power, wanted, places=12)
        self.assertAlmostEqual(result.level, 3.0, places=12)
        self.assertAlmostEqual(
            result.information, 0.5 * math.log(3) + 0.5 * math.log(1.5), places=12
        )

    def test_vector_channel(self) -> None:
        """The covariance has the power, and no other one does better."""
        gain, noise = [[1.0, 0.5], [0.2, 0.8]], [[1.0, 0.3], [0.3, 0.5]]
        capacity, covariance = vector_channel_capacity(gain, noise, 2.0)
        self.assertAlmostEqual(covariance[0][0] + covariance[1][1], 2.0, places=12)

        def information(s: list[list[float]]) -> float:
            """Return the information for a covariance of the input."""
            out = [
                [
                    sum(
                        gain[i][a] * s[a][b] * gain[j][b]
                        for a in range(2)
                        for b in range(2)
                    )
                    + noise[i][j]
                    for j in range(2)
                ]
                for i in range(2)
            ]
            size = out[0][0] * out[1][1] - out[0][1] * out[1][0]
            rest = noise[0][0] * noise[1][1] - noise[0][1] * noise[1][0]
            return 0.5 * math.log(size / rest)

        self.assertAlmostEqual(
            information([list(row) for row in covariance]), capacity, places=12
        )
        rng = random.Random(1)
        for _ in range(300):
            a = rng.uniform(0, 2)
            c = rng.uniform(-1, 1) * math.sqrt(a * (2 - a))
            self.assertLessEqual(information([[a, c], [c, 2 - a]]), capacity + 1e-12)


if __name__ == "__main__":
    unittest.main()
