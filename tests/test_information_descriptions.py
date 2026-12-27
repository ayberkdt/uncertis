"""Rate and distortion, description length and context trees."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction

from uncertis.stats.distributions import Exponential, Normal, Uniform
from uncertis.stats.information import (
    best_quantizer,
    description_length,
    fit_context_trees,
    information_bottleneck,
    multinomial_regret,
    parametric_complexity,
    rate_distortion,
    reverse_water_filling,
    shortest_histogram,
    squared_error_rate,
)


def binary_entropy(p: float) -> float:
    """Return the entropy of a biased coin."""
    return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)


class RateDistortionTests(unittest.TestCase):
    """The least information for a given mean error."""

    def assert_encloses(self, result: object, exact: float) -> None:
        """Check that a value lies between narrow bounds."""
        self.assertLessEqual(result.lower, exact + 1e-15)
        self.assertGreaterEqual(result.upper, exact - 1e-15)
        self.assertLessEqual(result.upper - result.lower, 1e-9)
        self.assertTrue(result.converged)

    def test_closed_forms(self) -> None:
        """Known rates lie inside the bounds."""
        p, m = 0.3, 5
        wrong = [[0, 1], [1, 0]]
        others = [[float(i != j) for j in range(m)] for i in range(m)]
        erased = [[0, math.inf, 1], [math.inf, 0, 1]]
        cases = [
            ([0.7, p], wrong, 0.1, binary_entropy(p) - binary_entropy(0.1)),
            ([0.7, p], wrong, 0.0, binary_entropy(p)),
            ([0.7, p], wrong, 0.3, 0.0),
            (
                [1 / m] * m,
                others,
                0.2,
                math.log(m) - binary_entropy(0.2) - 0.2 * math.log(m - 1),
            ),
            ([0.5, 0.5], erased, 0.4, 0.6 * math.log(2)),
        ]
        for source, errors, limit, exact in cases:
            with self.subTest(limit=limit, exact=exact):
                result = rate_distortion(source, errors, limit)
                self.assert_encloses(result, exact)
                self.assertLessEqual(result.distortion, limit * (1 + 1e-12))

    def test_slope(self) -> None:
        """The slope is that of the curve."""
        result = rate_distortion([0.7, 0.3], [[0, 1], [1, 0]], 0.1)
        self.assertAlmostEqual(result.slope, math.log(9.0), places=4)

    def test_random_sources(self) -> None:
        """The bounds meet, and the curve falls and is convex."""
        rng = random.Random(6)
        for _ in range(15):
            size, width = rng.randint(2, 6), rng.randint(2, 6)
            source = [rng.expovariate(1.0) for _ in range(size)]
            source = [v / sum(source) for v in source]
            scale = 10.0 ** rng.randint(-4, 4)
            errors = [[scale * rng.random() for _ in range(width)] for _ in source]
            low = sum(p * min(row) for p, row in zip(source, errors, strict=True))
            high = min(
                sum(p * row[j] for p, row in zip(source, errors, strict=True))
                for j in range(width)
            )
            values = []
            for share in (0.2, 0.5, 0.8):
                limit = low + share * (high - low)
                result = rate_distortion(source, errors, limit)
                self.assertLessEqual(result.upper - result.lower, 1e-9)
                mean = math.fsum(
                    p * q * d
                    for p, row, line in zip(
                        source, result.conditional, errors, strict=True
                    )
                    for q, d in zip(row, line, strict=True)
                )
                self.assertLessEqual(mean, limit * (1 + 1e-12))
                values.append(0.5 * (result.lower + result.upper))
            self.assertGreaterEqual(values[0], values[1] - 1e-9)
            self.assertGreaterEqual(values[0] + values[2], 2 * values[1] - 3e-9)

    def test_normal_vectors(self) -> None:
        """Weak components are not described."""
        result = reverse_water_filling([4.0, 1.0, 0.25], 1.0)
        self.assertAlmostEqual(result.level, 0.375, places=12)
        self.assertAlmostEqual(math.fsum(result.errors), 1.0, places=12)
        exact = 0.5 * math.log(4 / 0.375) + 0.5 * math.log(1 / 0.375)
        self.assertAlmostEqual(result.information, exact, places=12)

    def test_laws_with_a_density(self) -> None:
        """Both bounds agree for the normal law and are ordered for others."""
        low, high = squared_error_rate(Normal(0, 2), 0.5)
        self.assertAlmostEqual(low, 0.5 * math.log(8), places=12)
        self.assertAlmostEqual(high, 0.5 * math.log(8), places=12)
        for law in (Exponential(1.0), Uniform(0.0, 1.0)):
            low, high = squared_error_rate(law, 1e-3)
            self.assertLess(low, high)
        self.assertEqual(squared_error_rate(Normal(0, 1), 2.0), (0.0, 0.0))

    def test_bottleneck_for_two_hypotheses(self) -> None:
        """For a large weight the summary is never better than the best levels."""
        rng = random.Random(3)
        for trial in range(5):
            joint = [[rng.expovariate(1.0) for _ in range(6)] for _ in range(2)]
            total = sum(map(sum, joint))
            joint = [[v / total for v in row] for row in joint]
            found = information_bottleneck(
                [list(column) for column in zip(*joint, strict=True)],
                2,
                1e4,
                starts=5,
                seed=trial,
            )
            best = best_quantizer(joint, 2)
            self.assertLessEqual(found.relevance, best.information + 1e-9)
            self.assertGreater(found.relevance, 0.8 * best.information)

    def test_wrong_arguments(self) -> None:
        """Limits below the smallest error and wrong tables are refused."""
        for source, errors, limit in (
            ([0.5, 0.5], [[1, 2], [2, 1]], 0.5),
            ([0.5, 0.6], [[0, 1], [1, 0]], 0.1),
            ([0.5, 0.5], [[0, 1]], 0.1),
            ([0.5, 0.5], [[0, math.nan], [1, 0]], 0.1),
        ):
            with self.assertRaises(ValueError):
                rate_distortion(source, errors, limit)


def exact_regret(observations: int, classes: int) -> float:
    """Return the price of a law of classes by enumeration in fractions."""
    n = observations
    total = Fraction(0)
    for cuts in itertools.combinations(range(n + classes - 1), classes - 1):
        ends = (-1, *cuts, n + classes - 1)
        counts = [b - a - 1 for a, b in itertools.pairwise(ends)]
        term = Fraction(math.factorial(n))
        for c in counts:
            term *= Fraction(c, n) ** c / math.factorial(c)
        total += term
    return math.log(total)


class DescriptionLengthTests(unittest.TestCase):
    """The price of a model and the best histogram."""

    def test_enumeration(self) -> None:
        """The recursion equals the sum over all counts."""
        for n in (1, 2, 5, 9):
            for k in (1, 2, 3, 4):
                self.assertAlmostEqual(
                    multinomial_regret(n, k), exact_regret(n, k), places=13
                )
        self.assertEqual(multinomial_regret(0, 5), 0.0)

    def test_length_of_counts(self) -> None:
        """Data and price are added; the unit can be bits."""
        data = -7 * math.log(0.7) - 3 * math.log(0.3)
        length = description_length([7, 3])
        self.assertAlmostEqual(length, data + multinomial_regret(10, 2), places=12)
        bits = description_length([7, 3], unit="bits")
        self.assertAlmostEqual(bits * math.log(2), length, places=12)

    def test_many_observations(self) -> None:
        """The volume of the simplex gives the price for many observations."""
        n, k = 200000, 4
        volume = math.pi ** (k / 2) / math.gamma(k / 2)
        self.assertAlmostEqual(
            parametric_complexity(n, k - 1, volume), multinomial_regret(n, k), places=2
        )

    def test_histogram_by_exhaustive_search(self) -> None:
        """No histogram on the grid has a shorter description."""
        rng = random.Random(8)
        for _ in range(12):
            size, cells = rng.randint(4, 30), 8
            sample = [rng.betavariate(0.7, 2.0) for _ in range(size)]
            best = math.inf
            for k in range(1, cells + 1):
                choice = math.log(math.comb(cells - 1, k - 1))
                for cuts in itertools.combinations(range(1, cells), k - 1):
                    edges = [e / cells for e in (0, *cuts, cells)]
                    length = choice + multinomial_regret(size, k)
                    for a, b in itertools.pairwise(edges):
                        count = sum(a <= v < b or v == b == 1.0 for v in sample)
                        if count:
                            length -= count * math.log(count / size / cells / (b - a))
                    best = min(best, length)
            found = shortest_histogram(
                sample, cells=cells, max_bins=cells, limits=(0.0, 1.0)
            )
            self.assertAlmostEqual(found.length, best, places=9)
            self.assertEqual(sum(found.counts), size)

    def test_histogram_of_a_step(self) -> None:
        """A step in the density gives one inner edge, and equal data none."""
        sample = [i / 1000 for i in range(200)] + [0.2 + i / 125 for i in range(100)]
        found = shortest_histogram(sample, limits=(0.0, 1.0), cells=100)
        self.assertEqual(len(found.edges), 3)
        self.assertAlmostEqual(found.edges[1], 0.2, places=12)
        self.assertAlmostEqual(found.density(0.1), 200 / 300 / 0.2, places=9)
        self.assertLess(found.length, found.single)
        flat = shortest_histogram([i / 100 for i in range(100)], limits=(0.0, 1.0))
        self.assertEqual(len(flat.counts), 1)


def all_trees(symbols: int, depth: int) -> list[tuple[tuple[int, ...], ...]]:
    """Return the leaves of every context tree up to a depth."""
    if depth == 0:
        return [((),)]
    below = all_trees(symbols, depth - 1)
    found: list[tuple[tuple[int, ...], ...]] = [((),)]
    for choice in itertools.product(below, repeat=symbols):
        found.append(
            tuple((j, *leaf) for j, tree in enumerate(choice) for leaf in tree)
        )
    return found


def likelihood(
    sequence: Sequence[int], tree: Sequence[tuple[int, ...]], symbols: int, depth: int
) -> float:
    """Return the logarithm of the mean likelihood of all laws on a tree."""
    counts = {leaf: [0] * symbols for leaf in tree}
    total = 0.0
    for t in range(depth, len(sequence)):
        past = tuple(sequence[t - 1 - i] for i in range(depth))
        leaf = next(s for s in tree if past[: len(s)] == s)
        row = counts[leaf]
        total += math.log((row[sequence[t]] + 0.5) / (sum(row) + 0.5 * symbols))
        row[sequence[t]] += 1
    return total


class ContextTreeTests(unittest.TestCase):
    """The memory of a sequence of symbols."""

    def test_sum_over_all_trees(self) -> None:
        """One sweep gives the sum over all trees and the most likely one."""
        rng = random.Random(1)
        for symbols, depth in ((2, 3), (2, 2), (3, 2), (2, 0)):
            keep = 1.0 - 2.0 ** (1 - symbols)
            trees = all_trees(symbols, depth)
            for _ in range(4):
                data = [rng.randrange(symbols)]
                for _ in range(30):
                    stay = rng.random() < 0.7
                    data.append(data[-1] if stay else rng.randrange(symbols))
                values = []
                for tree in trees:
                    inner = (len(tree) - 1) // (symbols - 1)
                    short = sum(len(leaf) < depth for leaf in tree)
                    prior = inner * math.log1p(-keep) + short * math.log(keep)
                    values.append(prior + likelihood(data, tree, symbols, depth))
                top = max(values)
                total = top + math.log(math.fsum(math.exp(v - top) for v in values))
                found = fit_context_trees(data, depth, symbols=symbols)
                self.assertAlmostEqual(found.log_likelihood, total, places=11)
                self.assertAlmostEqual(
                    found.posterior, math.exp(top - total), places=11
                )
                if sorted(values)[-2:-1] and top - sorted(values)[-2] > 1e-9:
                    best = trees[values.index(top)]
                    self.assertEqual(set(found.contexts), set(best))

    def test_prediction(self) -> None:
        """The next symbol has the ratio of two likelihoods as its probability."""
        data = [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0]
        found = fit_context_trees(data, 3)
        law = found.next_symbol()
        for symbol, p in enumerate(law):
            longer = fit_context_trees([*data, symbol], 3)
            ratio = math.exp(longer.log_likelihood - found.log_likelihood)
            self.assertAlmostEqual(p, ratio, places=12)

    def test_memory_of_variable_length(self) -> None:
        """A memory that differs between contexts is found."""
        rng = random.Random(12)
        data = [0, 1, 0]
        while len(data) < 6000:
            if data[-1] == 0:
                chance = 0.1
            else:
                chance = 0.8 if data[-2] == 0 else 0.3
            data.append(int(rng.random() < chance))
        found = fit_context_trees(data, 6)
        self.assertEqual(found.contexts, ((0,), (1, 0), (1, 1)))
        self.assertEqual(found.memory, 2)
        self.assertAlmostEqual(found.law((1, 0))[1], 0.8, delta=0.05)
        self.assertGreater(found.evidence, 100.0)
        with self.assertRaises(ValueError):
            found.law((0, 1))

    def test_evidence_without_memory(self) -> None:
        """Independent symbols rarely give evidence, wherever one stops."""
        rng = random.Random(5)
        alarms = 0
        for _ in range(150):
            data = [int(rng.random() < 0.3) for _ in range(60)]
            alarms += any(
                fit_context_trees(data[:n], 2).evidence > math.log(5.0)
                for n in range(10, 61, 10)
            )
        self.assertLess(alarms, 45)

    def test_wrong_arguments(self) -> None:
        """Sequences that are too short and impossible symbols are refused."""
        for sequence, depth, options in (
            ([0, 1], 2, {}),
            ([0, 3, 1], 1, {"symbols": 2}),
            ([0, 1, 1], 1, {"keep": 0.4}),
        ):
            with self.assertRaises(ValueError):
                fit_context_trees(sequence, depth, **options)


if __name__ == "__main__":
    unittest.main()
