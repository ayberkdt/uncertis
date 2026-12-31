"""Variances and standard deviations of the module ``statistics`` (ADR-0720)."""

from __future__ import annotations

import math
import random
import statistics
import struct
import unittest
from collections.abc import Callable, Iterable
from decimal import Decimal
from fractions import Fraction
from typing import Any

from uncertis.core.kernels import use_kernels
from uncertis.stats.descriptive import _exact_spread
from uncertis.stats.descriptive.exact_moments import ExactMoments

PAIRS = tuple(
    (getattr(_exact_spread, name), getattr(statistics, name))
    for name in ("variance", "pvariance", "stdev", "pstdev")
)


def outcome(function: Callable[[Iterable[Any]], Any], values: Iterable[Any]) -> Any:
    """Return type and bits of a result, or the kind of the error."""
    try:
        found = function(values)
    except Exception as error:
        return type(error)
    if isinstance(found, float) and found == found:
        return type(found), struct.pack("d", found)
    return type(found), str(found)


def number(stream: random.Random) -> Any:
    """Return a number of any size, now and then one that is not a finite float."""
    kind = stream.random()
    if kind < 0.6:
        return stream.gauss(0.0, 1.0)
    if kind < 0.8:
        return stream.random() * 2.0 ** stream.randrange(-1074, 1020)
    if kind < 0.9:
        return 5e-324 * stream.randrange(-9, 9)
    if kind < 0.97:
        return stream.choice((0.0, -0.0, 1.0, 1e300, -1e300))
    others = (math.inf, -math.inf, math.nan, 3, True, Fraction(1, 3), Decimal("0.1"))
    return stream.choice(others)


class SameAsStatistics(unittest.TestCase):
    """The same numbers, types and kinds of errors."""

    def compare(self, values: Iterable[Any]) -> None:
        """Compare all four functions with and without the kernel."""
        for ours, theirs in PAIRS:
            expected = outcome(theirs, values)
            for mode in ("off", "on", "check"):
                with use_kernels(mode):
                    self.assertEqual(outcome(ours, values), expected, (ours, values))

    def test_random_data(self) -> None:
        """Numbers of all sizes, near each other or not."""
        stream = random.Random(41)
        for size in (0, 1, 2, 3, 5, 17, 64):
            for _ in range(60):
                self.compare([number(stream) for _ in range(size)])
                self.compare(tuple(1e6 + stream.gauss(0.0, 1e-9) for _ in range(size)))

    def test_ties_and_ends_of_the_range(self) -> None:
        """Equal numbers, results between two floats, and results that are too large."""
        for values in (
            [0.1] * 7,
            [1.0, 2.0],
            [1.0, 1.0 + 2.0**-52, 1.0],
            [5e-324, 0.0],
            [1.5e308, -1.5e308],
            [1.7976931348623157e308, -1.7976931348623157e308, 0.0],
            [2.0**-538, 0.0, 2.0**-537],
        ):
            with self.subTest(values=values):
                self.compare(values)

    def test_an_iterator_and_other_sequences(self) -> None:
        """Everything that ``statistics`` takes."""
        stream = random.Random(42)
        data = [stream.gauss(3.0, 1.0) for _ in range(50)]
        for ours, theirs in PAIRS:
            self.assertEqual(ours(iter(data)), theirs(data))
            self.assertEqual(ours(range(9)), theirs(range(9)))

    def test_the_moments_agree(self) -> None:
        """``ExactMoments`` rounds the same exact numbers."""
        stream = random.Random(43)
        data = [stream.gauss(3.0, 1.0) for _ in range(500)]
        moments = ExactMoments(data)
        self.assertEqual(moments.variance(ddof=1), _exact_spread.variance(data))
        self.assertEqual(moments.standard_deviation(), _exact_spread.pstdev(data))


if __name__ == "__main__":
    unittest.main()
