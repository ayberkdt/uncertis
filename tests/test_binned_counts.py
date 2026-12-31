"""Counts of bins hold the quantiles of data between two floats (EQ-STAT-BINS-001)."""

from __future__ import annotations

import json
import math
import pickle
import random
import sys
import unittest
from collections.abc import Callable, Iterator
from fractions import Fraction
from typing import Any

from uncertis.core.kernels import use_kernels
from uncertis.stats.descriptive import AccumulatorStateError, BinnedCounts
from uncertis.uq.propagation import order_statistic_interval

MODES = ("off", "on", "check")
LARGEST, SMALLEST = sys.float_info.max, 5e-324


def samples() -> Iterator[list[float]]:
    """Yield data of many kinds, and the ends of the range of floats."""
    stream = random.Random(3)
    yield [1.0]
    yield [0.0, -0.0, 0.0]
    yield [SMALLEST, -SMALLEST, 0.0, 2.0 * SMALLEST, 2.0**-1022, -(2.0**-1022)]
    yield [LARGEST, -LARGEST, math.nextafter(LARGEST, 0.0), 1.0]
    yield [2.0**k for k in range(-1074, 1024, 7)]
    yield [-(1.0 + k * 2.0**-52) for k in range(20)]
    for size in (2, 3, 10, 500):
        yield [stream.gauss(0.0, 1.0) for _ in range(size)]
        yield [stream.gauss(5.0, 1e-3) for _ in range(size)]
        yield [
            stream.choice((-1, 1)) * 10.0 ** stream.uniform(-300, 300)
            for _ in range(size)
        ]
        yield [float(stream.randrange(-3, 4)) for _ in range(size)]


class Bounds(unittest.TestCase):
    """What the counts say about the sorted data."""

    def test_order_statistics(self) -> None:
        """Every number of the sorted sample lies between two close floats."""
        for data in samples():
            ordered = sorted(data)
            for digits in (1, 4, 10, 20):
                counts = BinnedCounts(data, digits=digits)
                self.assertEqual(counts.count, len(data))
                self.assertEqual((counts.minimum, counts.maximum), extremes(data))
                for rank, x in enumerate(ordered, 1):
                    low, high = counts.order_statistic(rank)
                    self.assertTrue(low <= x <= high, (digits, low, x, high))
                    if min(abs(low), abs(high)) >= 2.0**-1022 and low * high > 0.0:
                        near = min(abs(Fraction(low)), abs(Fraction(high)))
                        width = (Fraction(high) - Fraction(low)) / near
                        self.assertLess(width, Fraction(1, 2**digits))

    def test_bins(self) -> None:
        """The bins are separate, and nothing lies between two neighbours."""
        for data in samples():
            counts = BinnedCounts(data, digits=6)
            bins = counts.bins()
            self.assertEqual(sum(count for _, _, count in bins), len(data))
            for low, high, count in bins:
                inside = [x for x in data if low <= x <= high]
                self.assertEqual(len(inside), count)
                for beside in (
                    math.nextafter(low, -math.inf),
                    math.nextafter(high, 9e999),
                ):
                    if math.isfinite(beside):
                        other = BinnedCounts([beside, low, high], digits=6)
                        self.assertEqual(len(other.bins()), 2, (low, high, beside))
            for one, two in zip(bins, bins[1:], strict=False):
                self.assertLess(one[1], two[0])

    def test_quantiles(self) -> None:
        """The bounds hold both neighbours of a quantile of type 7."""
        for data in samples():
            ordered, counts = sorted(data), BinnedCounts(data)
            for p in (0.0, 0.1, 0.25, 1.0 / 3.0, 0.5, 0.9, 0.999, 1.0):
                place = (len(data) - 1) * Fraction(p)
                low, high = counts.quantile(p)
                self.assertLessEqual(low, ordered[math.floor(place)])
                self.assertGreaterEqual(high, ordered[math.ceil(place)])
            self.assertEqual(counts.quantile(0.0), (ordered[0], ordered[0]))
            self.assertEqual(counts.quantile(1.0), (ordered[-1], ordered[-1]))

    def test_numbers_above(self) -> None:
        """The true number lies between both, and they agree at the ends of a bin."""
        stream = random.Random(4)
        for data in samples():
            counts = BinnedCounts(data, digits=5)
            limits = [*data, 0.0, -1.0, LARGEST, -LARGEST, stream.gauss(0.0, 1.0)]
            limits += [math.nextafter(x, 0.0) for x in data]
            limits += [end for low, high, _ in counts.bins() for end in (low, high)]
            for limit in limits:
                true = sum(x > limit for x in data)
                least, most = counts.count_above(limit)
                self.assertTrue(least <= true <= most, (limit, least, true, most))
            for _, high, _ in counts.bins():
                least, most = counts.count_above(high)
                self.assertEqual(least, most)
        self.assertEqual(BinnedCounts().count_above(0.0), (0, 0))

    def test_intervals(self) -> None:
        """The ranks are those of the interval between order statistics."""
        stream = random.Random(5)
        for size in (60, 200, 3000):
            data = [stream.lognormvariate(0.0, 1.0) for _ in range(size)]
            counts = BinnedCounts(data)
            for p in (0.2, 0.5, 0.9):
                for confidence in (0.5, 0.9, 0.95):
                    exact = order_statistic_interval(data, p, confidence=confidence)
                    low, high = counts.quantile_interval(p, confidence=confidence)
                    self.assertEqual(low, counts.order_statistic(exact.lower_rank)[0])
                    self.assertEqual(high, counts.order_statistic(exact.upper_rank)[1])
        with self.assertRaisesRegex(ValueError, "too few"):
            BinnedCounts(data[:20]).quantile_interval(0.999)
        with self.assertRaisesRegex(ValueError, "too few"):
            BinnedCounts(data[:20]).quantile_interval(0.001)

    def test_coverage_with_many_values(self) -> None:
        """The ranks for a hundred million values, from counts that are made up."""
        size, p = 10**8, 0.999
        counts = BinnedCounts(digits=20)
        # Every value has a bin of its own near the ranks that matter.
        first = 99_890_000
        rest = size - first - 20_000
        keys = [0, *range(1, 20_001), 30_000]
        counts._add(keys, [first, *[1] * 20_000, rest], 0.0, counts._ends_of(30_000)[1])
        self.assertEqual(counts.count, size)
        low, high = counts.quantile_interval(p, confidence=0.95)
        ranks = [
            first + 1 + [counts._ends_of(k)[0] for k in range(1, 20_001)].index(low),
            first + 1 + [counts._ends_of(k)[1] for k in range(1, 20_001)].index(high),
        ]
        # The normal approximation of the binomial law, with a correction for its skew
        spread = math.sqrt(size * p * (1.0 - p))
        for rank, side in zip(ranks, (-1.0, 1.0), strict=True):
            skew = (1.0 - 2.0 * p) * (1.959964**2 - 1.0) / 6.0
            expected = size * p + side * 1.959964 * spread + skew
            self.assertAlmostEqual(rank, expected, delta=2.0)


class Accumulation(unittest.TestCase):
    """Parts of the data in any order."""

    def test_order_and_division(self) -> None:
        """All ways lead to the same counts."""
        stream = random.Random(6)
        data = [
            stream.gauss(0.0, 1.0) * 10.0 ** stream.randrange(5) for _ in range(900)
        ]
        data += [0.0, -0.0]
        whole = BinnedCounts(data)
        for _ in range(5):
            stream.shuffle(data)
            cuts = sorted([0, *(stream.randrange(900) for _ in range(6)), len(data)])
            parts = [
                BinnedCounts(data[a:b]) for a, b in zip(cuts, cuts[1:], strict=False)
            ]
            stream.shuffle(parts)
            merged = parts[0]
            for part in parts[1:]:
                merged = merged.merge(part)
            self.assertEqual(merged, whole)
            self.assertEqual(repr(merged), repr(whole))
            self.assertEqual(merged.to_state(), whole.to_state())
        single = BinnedCounts()
        for value in data:
            single.extend([value])
        self.assertEqual(single, whole)
        self.assertEqual(BinnedCounts(iter(data * 80)).count, 80 * len(data))

    def test_modes(self) -> None:
        """The kernel and the Python function count the same."""
        for data in samples():
            found = []
            for mode in MODES:
                with use_kernels(mode):
                    found.append(BinnedCounts(data, digits=9).to_state())
            self.assertEqual(found[1:], found[:1] * 2)

    def test_other_numbers(self) -> None:
        """Integers and fractions are converted; other values are refused as a whole."""
        counts = BinnedCounts([1, Fraction(1, 4), 2.5])
        self.assertEqual(counts, BinnedCounts([1.0, 0.25, 2.5]))
        bad: list[tuple[type[Exception], Any]] = [
            (ValueError, math.nan),
            (ValueError, math.inf),
            (TypeError, "1"),
            (TypeError, None),
            (TypeError, True),
        ]
        for error, value in bad:
            with self.assertRaises(error):
                counts.extend([5.0, value, 6.0])
            self.assertEqual(counts.count, 3)

    def test_arguments(self) -> None:
        """Wrong numbers are refused."""
        counts = BinnedCounts([1.0, 2.0])
        wrong: list[tuple[type[Exception], Callable[[], Any]]] = [
            (ValueError, lambda: BinnedCounts(digits=0)),
            (ValueError, lambda: BinnedCounts(digits=21)),
            (TypeError, lambda: BinnedCounts(digits=2.0)),  # type: ignore[arg-type]
            (ValueError, lambda: counts.order_statistic(0)),
            (ValueError, lambda: counts.order_statistic(3)),
            (ValueError, lambda: counts.quantile(1.5)),
            (ValueError, lambda: counts.quantile(math.nan)),
            (ValueError, lambda: counts.quantile_interval(1.0)),
            (ValueError, lambda: counts.quantile_interval(0.5, confidence=1.0)),
            (ValueError, lambda: counts.count_above(math.inf)),
            (ValueError, lambda: BinnedCounts().minimum),
            (ValueError, lambda: BinnedCounts().maximum),
            (ValueError, lambda: BinnedCounts().quantile(0.5)),
            (ValueError, lambda: BinnedCounts().quantile_interval(0.5)),
            (ValueError, lambda: BinnedCounts().order_statistic(1)),
            (ValueError, lambda: counts.merge(BinnedCounts(digits=9))),
            (TypeError, lambda: counts.merge([1.0])),  # type: ignore[arg-type]
            (TypeError, lambda: hash(counts)),
        ]
        for error, work in wrong:
            with self.assertRaises(error):
                work()
        self.assertNotEqual(counts, BinnedCounts([1.0, 2.0], digits=9))
        self.assertNotEqual(counts, [1.0, 2.0])
        self.assertEqual(repr(BinnedCounts()), "BinnedCounts(count=0, digits=10)")

    def test_states(self) -> None:
        """A state goes through JSON without loss."""
        for data in ([], *samples()):
            counts = BinnedCounts(data, digits=7)
            state = json.loads(json.dumps(counts.to_state()))
            again = BinnedCounts.from_state(state)
            self.assertEqual(again, counts)
            self.assertEqual(pickle.loads(pickle.dumps(counts)), counts)
            self.assertEqual(again.merge(counts).count, 2 * len(data))

    def test_states_that_are_not_possible(self) -> None:
        """Each of them is refused with the name of the field."""
        good = BinnedCounts([-1.5, 1.0, 1.001, 3.0]).to_state()
        rows: Any = good["bins"]
        changes: list[tuple[str, dict[str, Any]]] = [
            ("digits", {"digits": 0}),
            ("digits", {"digits": 21}),
            ("minimum", {"minimum": 1.0}),
            ("bins", {"bins": 5}),
            ("bins", {"bins": [[1]]}),
            ("bins", {"bins": [[1.0, 2]]}),
            ("bins", {"bins": rows[::-1]}),
            ("bins", {"bins": [[*rows[0][:-1], 0], *rows[1:]]}),
            ("bins", {"bins": rows[1:]}),
            ("bins", {"bins": rows[:-1]}),
            ("bins", {"bins": [*rows, [2047 << 10, 1]]}),
            ("bins", {"bins": [[-(2047 << 10) - 1, 1], *rows]}),
        ]
        for name, change in changes:
            with self.subTest(change=change):
                with self.assertRaisesRegex(AccumulatorStateError, name):
                    BinnedCounts.from_state({**good, **change})


def extremes(data: list[float]) -> tuple[float, float]:
    """Return the smallest and the largest value."""
    return min(data), max(data)


if __name__ == "__main__":
    unittest.main()
