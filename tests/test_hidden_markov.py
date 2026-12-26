"""Hidden Markov chains against sums over all sequences of states."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from typing import Any

from uncertis.stats.information import channel_capacity
from uncertis.stats.processes import (
    HiddenMarkovModel,
    NormalReadings,
    PoissonReadings,
    TableReadings,
    fit_hidden_markov,
)

START = (0.6, 0.3, 0.1)
MOVES = ((0.8, 0.2, 0.0), (0.0, 0.7, 0.3), (0.1, 0.0, 0.9))


class HiddenTests(unittest.TestCase):
    """Probabilities, sequences, entropy and fits."""

    def models(self) -> list[tuple[HiddenMarkovModel, tuple[Any, ...]]]:
        """Return three models with readings."""
        return [
            (
                HiddenMarkovModel(
                    START,
                    MOVES,
                    TableReadings(((0.9, 0.1), (0.4, 0.6), (0.0, 1.0))),
                ),
                (0, 1, 1, 0, 1, 1),
            ),
            (
                HiddenMarkovModel(
                    START, MOVES, NormalReadings((0.0, 1.0, 4.0), (1.0, 0.5, 2.0))
                ),
                (0.3, 1.2, 0.9, 5.0, 40.0, -1.0),
            ),
            (
                HiddenMarkovModel(START, MOVES, PoissonReadings((1.0, 4.0, 9.0))),
                (0, 3, 5, 9, 12, 1),
            ),
        ]

    def test_all_sequences(self) -> None:
        """Likelihood, probabilities, changes and the best sequence."""
        for model, seen in self.models():
            logs = [model.readings.logs(y) for y in seen]
            paths = {}
            for path in itertools.product(range(3), repeat=len(seen)):
                weight = START[path[0]] * math.prod(
                    MOVES[a][b] for a, b in itertools.pairwise(path)
                )
                total = math.fsum(row[s] for row, s in zip(logs, path, strict=True))
                paths[path] = weight * math.exp(total)
            whole = math.fsum(paths.values())
            found = model.probabilities(seen)
            self.assertAlmostEqual(
                found.log_likelihood / math.log(whole), 1.0, places=13
            )
            for t, k in itertools.product(range(len(seen)), range(3)):
                exact = math.fsum(w for p, w in paths.items() if p[t] == k) / whole
                self.assertAlmostEqual(found.states[t][k], exact, places=13)
            for i, j in itertools.product(range(3), repeat=2):
                exact = math.fsum(
                    w * sum(pair == (i, j) for pair in itertools.pairwise(p))
                    for p, w in paths.items()
                )
                self.assertAlmostEqual(found.changes[i][j], exact / whole, places=13)
            path, value = model.most_probable(seen)
            self.assertEqual(path, max(paths, key=paths.__getitem__))
            self.assertAlmostEqual(value, math.log(paths[path]), places=11)
            last = found.states[-1]
            ahead = model.forecast(seen, 1)
            for j in range(3):
                exact = math.fsum(last[i] * MOVES[i][j] for i in range(3))
                self.assertAlmostEqual(ahead[j], exact, places=13)

    def test_long_sequences(self) -> None:
        """Thousands of readings neither vanish nor overflow."""
        model = self.models()[1][0]
        states, seen = model.sample(5000, seed=3)
        value = model.log_likelihood(seen)
        self.assertTrue(-15_000.0 < value < -5_000.0)
        path, _ = model.most_probable(seen)
        hits = sum(a == b for a, b in zip(path, states, strict=True))
        self.assertGreater(hits, 4000)
        for a, b in itertools.pairwise(path):
            self.assertGreater(MOVES[a][b], 0.0)

    def test_impossible_readings(self) -> None:
        """Readings that the model forbids are named."""
        model = HiddenMarkovModel(
            (1.0, 0.0),
            ((0.0, 1.0), (1.0, 0.0)),
            TableReadings(((1.0, 0.0), (0.0, 1.0))),
        )
        self.assertEqual(model.log_likelihood((0, 1, 0, 1)), 0.0)
        with self.assertRaisesRegex(ValueError, "from number 2"):
            model.log_likelihood((0, 1, 1))
        with self.assertRaises(ValueError):
            model.most_probable((1, 0))
        with self.assertRaises(ValueError):
            model.log_likelihood((0, 5))
        with self.assertRaises(ValueError):
            HiddenMarkovModel(
                (0.5, 0.4), ((1.0, 0.0), (0.0, 1.0)), PoissonReadings((1.0, 2.0))
            )

    def test_entropy(self) -> None:
        """Bounds of the entropy: known values and a simulation."""
        # If the states are seen, the entropy is that of the chain.
        plain = HiddenMarkovModel(
            (0.5, 0.5),
            ((0.9, 0.1), (0.3, 0.7)),
            TableReadings(((1.0, 0.0), (0.0, 1.0))),
        )
        chain = -math.fsum(
            p * math.fsum(q * math.log(q) for q in row)
            for p, row in zip((0.75, 0.25), ((0.9, 0.1), (0.3, 0.7)), strict=True)
        )
        low, high = plain.entropy_rate(3)
        self.assertAlmostEqual(low, chain, places=13)
        self.assertAlmostEqual(high, chain, places=13)
        noisy = HiddenMarkovModel(
            (0.5, 0.5),
            ((0.9, 0.1), (0.3, 0.7)),
            TableReadings(((0.8, 0.2), (0.1, 0.9))),
        )
        widths = []
        for length in (2, 5, 10):
            low, high = noisy.entropy_rate(length)
            widths.append(high - low)
        self.assertEqual(widths, sorted(widths, reverse=True))
        self.assertLess(widths[-1], 1e-4)
        self.assertGreater(widths[0], 1e-3)
        rate = -noisy.log_likelihood(noisy.sample(100_000, seed=1)[1]) / 100_000
        self.assertAlmostEqual(rate, low, delta=0.006)
        with self.assertRaises(TypeError):
            self.models()[1][0].entropy_rate(3)

    def test_link_with_bursts(self) -> None:
        """One minus the entropy of the flips is the capacity of a block of bits."""
        link = HiddenMarkovModel(
            (5 / 6, 1 / 6),
            ((0.98, 0.02), (0.10, 0.90)),
            TableReadings(((0.999, 0.001), (0.75, 0.25))),
        )
        words = list(itertools.product((0, 1), repeat=3))
        chances = {w: math.exp(link.log_likelihood(w)) for w in words}
        table = [
            [chances[tuple(a ^ b for a, b in zip(x, y, strict=True))] for y in words]
            for x in words
        ]
        block = channel_capacity(table)
        surprise = -math.fsum(p * math.log(p) for p in chances.values())
        self.assertAlmostEqual(block.value, 3 * math.log(2) - surprise, places=9)

    def test_fit(self) -> None:
        """A fit finds the law of the readings and never loses likelihood."""
        truth = HiddenMarkovModel(
            (0.5, 0.5),
            ((0.95, 0.05), (0.1, 0.9)),
            NormalReadings((0.0, 3.0), (1.0, 0.5)),
        )
        parts = [truth.sample(600, seed=k)[1] for k in range(2)]
        first = HiddenMarkovModel(
            (0.5, 0.5), ((0.5, 0.5), (0.5, 0.5)), NormalReadings((0.0, 1.0), (1.0, 1.0))
        )
        found = fit_hidden_markov(parts, first, starts=3, seed=2)
        for one, two in itertools.pairwise(found.history):
            self.assertGreaterEqual(two, one - 1e-9)
        truth_value = math.fsum(truth.log_likelihood(s) for s in parts)
        self.assertGreater(found.log_likelihood, truth_value)
        means = found.model.readings
        assert isinstance(means, NormalReadings)
        for a, b in zip(sorted(means.means), (0.0, 3.0), strict=True):
            self.assertAlmostEqual(a, b, delta=0.12)
        self.assertEqual(found.parameters, 7)
        self.assertEqual(max(found.starts), found.log_likelihood)
        # One more state does not pay.
        wide = HiddenMarkovModel(
            (1 / 3,) * 3,
            ((1 / 3,) * 3,) * 3,
            NormalReadings((0.0, 1.0, 2.0), (1.0,) * 3, 0.1),
        )
        more = fit_hidden_markov(parts, wide, starts=3, rounds=100, seed=2)
        self.assertGreater(more.criterion, found.criterion)

    def test_fits_of_tables_and_counts(self) -> None:
        """The two other kinds of readings."""
        rng = random.Random(1)
        for readings in (
            TableReadings(((0.8, 0.1, 0.1), (0.1, 0.2, 0.7))),
            PoissonReadings((1.0, 8.0)),
        ):
            truth = HiddenMarkovModel((0.5, 0.5), ((0.9, 0.1), (0.2, 0.8)), readings)
            seen = truth.sample(1500, seed=rng.randrange(1000))[1]
            found = fit_hidden_markov([seen], truth, starts=1)
            self.assertGreaterEqual(found.log_likelihood, truth.log_likelihood(seen))
            self.assertAlmostEqual(found.model.transitions[0][0], 0.9, delta=0.05)
            self.assertAlmostEqual(found.model.transitions[1][1], 0.8, delta=0.08)


if __name__ == "__main__":
    unittest.main()
