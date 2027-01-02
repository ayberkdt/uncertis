"""Convergence diagnostics in compiled code and in Python (ADR-0733)."""

from __future__ import annotations

import math
import random
import statistics
import unittest

from test_kernels import MODULE

from uncertis.core import use_kernels
from uncertis.stats.inference import (
    bulk_effective_sample_size,
    quantile_effective_sample_size,
    tail_effective_sample_size,
)
from uncertis.stats.inference.mcmc import core

MODES = ("off", "on", "check") if MODULE is not None else ("off",)


class Diagnostics(unittest.TestCase):
    """The convergence diagnostics from their parts."""

    @staticmethod
    def slow_above(seed: int) -> tuple[tuple[float, ...], ...]:
        """Return chains that seldom enter and leave their upper tail."""
        stream = random.Random(seed)
        found = []
        for _ in range(3):
            high, chain = False, []
            for _ in range(400):
                if stream.random() < 0.02:
                    high = stream.random() < 0.15
                chain.append(stream.gauss(9.0, 0.1) if high else stream.gauss(0.0, 1.0))
            found.append(tuple(chain))
        return tuple(found)

    def test_both_tails_from_one_sort(self) -> None:
        """The smaller size of the two quantiles, in every mode."""
        for seed in range(4):
            chains = self.slow_above(seed)
            found = []
            for mode in MODES:
                with use_kernels(mode):
                    sizes = [
                        quantile_effective_sample_size(chains, p) for p in (0.05, 0.95)
                    ]
                    self.assertLess(3.0 * sizes[1], sizes[0])
                    self.assertEqual(tail_effective_sample_size(chains), min(sizes))
                    found.append(sizes)
            self.assertEqual(found, found[:1] * len(MODES))

    def test_equal_draws(self) -> None:
        """Without any spread there is no size and no scale reduction."""
        same = ((0.1,) * 40,) * 2
        for mode in MODES:
            with use_kernels(mode), self.subTest(mode=mode):
                self.assertTrue(math.isnan(tail_effective_sample_size(same)))
                self.assertTrue(math.isnan(quantile_effective_sample_size(same, 0.3)))
                self.assertTrue(math.isnan(bulk_effective_sample_size(same)))

    def test_scores_of_ties(self) -> None:
        """Equal draws share the score of the mean of their ranks."""
        law = statistics.NormalDist()
        for size in (2, 7, 30):
            table = core._known_scores(size)
            expected = [
                law.inv_cdf((0.5 * k - 0.375) / (size + 0.25))
                for k in range(2, 2 * size + 1)
            ]
            self.assertEqual(list(table), expected)
        found = core._rank_normalize(((1.0, 2.0, 2.0), (0.0, 2.0, 5.0)))
        self.assertEqual(found[0][1], found[0][2])
        self.assertEqual(found[0][1], law.inv_cdf((4.0 - 0.375) / 6.25))


if __name__ == "__main__":
    unittest.main()
