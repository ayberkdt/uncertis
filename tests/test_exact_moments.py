"""Moments that do not depend on the order or on the blocks (ADR-0704)."""

from __future__ import annotations

import json
import math
import random
import unittest
from fractions import Fraction
from typing import Any

from uncertis.core import RandomStream, run_blocks
from uncertis.stats.descriptive import AccumulatorStateError, ExactMoments

LARGEST = Fraction(1.7976931348623157e308) + Fraction(2) ** 970


def value(stream: random.Random) -> float:
    """Return a number of any size, sometimes at the end of the range."""
    kind = stream.random()
    if kind < 0.05:
        return stream.choice((0.0, -0.0))
    if kind < 0.1:
        return stream.choice(
            (5e-324, -5e-324, 1e-310, 1.7e308, -1.7e308, 1e200, 1e-170)
        )
    spread = 0 if kind < 0.6 else 60
    return stream.gauss(0.0, 1.0) * 2.0 ** stream.randint(-spread, spread)


def rounded(exact: Fraction) -> float | str:
    """Return a fraction as a float, or the name of the error."""
    return float(exact) if abs(exact) < LARGEST else "OverflowError"


def outcome(call: Any) -> float | str:
    """Return a result, or the name of the error."""
    try:
        found: float = call()
        return found
    except OverflowError:
        return "OverflowError"


class Values(unittest.TestCase):
    """Every result against rational arithmetic."""

    def is_root(self, found: float, exact: Fraction) -> None:
        """Assert that a float is the nearest one to the root of a fraction."""
        below = Fraction(math.nextafter(found, 0.0))
        above = Fraction(math.nextafter(found, math.inf))
        if exact == 0:
            self.assertEqual(found, 0.0)
            return
        self.assertLessEqual(((Fraction(found) + below) / 2) ** 2, exact)
        self.assertLessEqual(exact, ((Fraction(found) + above) / 2) ** 2)

    def test_all_results_are_rounded_once(self) -> None:
        """2,000 samples with values from the whole range."""
        stream = random.Random(1)
        for _ in range(2_000):
            x = [value(stream) for _ in range(stream.randint(1, 30))]
            found, n = ExactMoments(x), len(x)
            total = sum(map(Fraction, x), Fraction(0))
            spread = sum((Fraction(v) - total / n) ** 2 for v in x)
            self.assertEqual(found.count, n)
            self.assertEqual(outcome(lambda f=found: f.sum), rounded(total))
            self.assertEqual(found.mean, rounded(total / n))
            self.assertEqual(outcome(found.variance), rounded(spread / n))
            self.is_root(found.standard_deviation(), spread / n)
            if n > 1:
                self.assertEqual(
                    outcome(lambda f=found: f.variance(ddof=1)),
                    rounded(spread / (n - 1)),
                )
                self.is_root(found.standard_error(), spread / (n - 1) / n)

    def test_a_deviation_whose_square_is_not_representable(self) -> None:
        """The root exists where the variance does not."""
        large = ExactMoments([1e200, 3e200])
        self.assertEqual(large.standard_deviation(), 1e200)
        with self.assertRaisesRegex(OverflowError, "the variance"):
            large.variance()
        small = ExactMoments([1e-200, 3e-200])
        self.assertAlmostEqual(small.standard_deviation() / 1e-200, 1.0, places=14)
        self.assertEqual(small.variance(), 0.0)

    def test_equal_values_have_no_spread(self) -> None:
        """No rounding error is left, whatever the value is."""
        for v in (0.1, 1e9 + 0.1, 1e-300, 1e300):
            moments = ExactMoments([v] * 7)
            self.assertEqual((moments.mean, moments.variance()), (v, 0.0))
            self.assertEqual(moments.standard_error(), 0.0)


class Orders(unittest.TestCase):
    """The state is a function of the set of values alone."""

    def test_a_thousand_divisions_and_orders(self) -> None:
        """One state, however the data are cut, ordered and merged."""
        stream = random.Random(2)
        x = [stream.gauss(0, 1) * 10.0 ** stream.randint(-20, 20) for _ in range(300)]
        whole = ExactMoments(x)
        for _ in range(1_000):
            stream.shuffle(x)
            parts, start = [], 0
            while start < len(x):
                stop = start + stream.randint(1, 80)
                parts.append(ExactMoments(x[start:stop]))
                start = stop
            while len(parts) > 1:
                parts.append(
                    parts.pop(stream.randrange(len(parts))).merge(
                        parts.pop(stream.randrange(len(parts)))
                    )
                )
            self.assertEqual(parts[0], whole)
            self.assertEqual(parts[0].variance().hex(), whole.variance().hex())

    def test_one_by_one_and_from_an_iterator(self) -> None:
        """The way in does not matter; an iterator is read once."""
        stream = random.Random(3)
        x = [value(stream) for _ in range(500)]
        single = ExactMoments()
        for v in x:
            single.push(v)
        self.assertEqual(single, ExactMoments(x))
        self.assertEqual(ExactMoments(iter(x)), ExactMoments(x))
        many = [0.1] * 70_000  # more than one portion
        self.assertEqual(ExactMoments(many).sum, float(Fraction(0.1) * 70_000))

    def test_blocks_of_a_run(self) -> None:
        """The states go through JSON, and the blocks through any number of workers."""

        def block(index: int, stream: RandomStream) -> dict[str, object]:
            """Return the moments of the values 0.1 k of one block."""
            return ExactMoments([0.1 * k for k in range(index, 1000, 8)]).to_state()

        def combine(a: Any, b: Any) -> dict[str, object]:
            """Merge two states."""
            return (
                ExactMoments.from_state(a).merge(ExactMoments.from_state(b)).to_state()
            )

        for workers in (1, 3):
            run = run_blocks(
                block,
                8,
                root_seed=1,
                executor="serial" if workers == 1 else "thread",
                workers=workers,
                combine=combine,
            )
            self.assertEqual(
                ExactMoments.from_state(run.reduced),
                ExactMoments([0.1 * k for k in range(1000)]),
            )


class Refusals(unittest.TestCase):
    """What is not accepted."""

    def test_values_that_are_not_finite_numbers(self) -> None:
        """Nothing is added if one value of a list is refused."""
        moments = ExactMoments([1.0, 2.0])
        for wrong in ([3.0, math.nan], [math.inf], [3.0, "4"], [True]):
            with self.assertRaises((TypeError, ValueError)):
                moments.extend(wrong)  # type: ignore[arg-type]
            with self.assertRaises((TypeError, ValueError)):
                moments.push(wrong[-1])  # type: ignore[arg-type]
        self.assertEqual(moments, ExactMoments([1.0, 2.0]))
        self.assertEqual(ExactMoments([1, Fraction(1, 2)]), ExactMoments([1.0, 0.5]))

    def test_too_few_values_and_wrong_arguments(self) -> None:
        """The message says how many are needed."""
        empty = ExactMoments()
        self.assertEqual((empty.count, empty.sum), (0, 0.0))
        self.assertEqual(repr(empty), "ExactMoments(count=0)")
        with self.assertRaisesRegex(ValueError, "at least 1"):
            _ = empty.mean
        with self.assertRaisesRegex(ValueError, "at least 2"):
            ExactMoments([1.0]).standard_error()
        with self.assertRaisesRegex(ValueError, "non-negative"):
            ExactMoments([1.0]).variance(ddof=-1)
        for wrong in (True, 1.0):
            with self.assertRaises(TypeError):
                ExactMoments([1.0, 2.0]).variance(ddof=wrong)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            empty.merge(1.0)  # type: ignore[arg-type]
        with self.assertRaises(OverflowError):
            _ = ExactMoments([1.7e308, 1.7e308]).sum
        with self.assertRaises(TypeError):
            hash(empty)

    def test_states(self) -> None:
        """A state survives JSON; a changed one is refused."""
        stream = random.Random(4)
        for size in (0, 1, 2, 30):
            moments = ExactMoments([value(stream) for _ in range(size)])
            state = json.loads(json.dumps(moments.to_state()))
            self.assertEqual(ExactMoments.from_state(state), moments)
        good = ExactMoments([1.0, 2.0]).to_state()
        for change in (
            {"count": 1},
            {"count": 0},
            {"count": -1},
            {"count": 2.0},
            {"total": "0x0p0", "squares": "-0x1p0"},
            {"total": "0x2p1074"},
            {"total": "0x3p+1074"},
            {"total": "3"},
            {"total": 3},
            {"total": "0x3p99999"},
            {"squares": "0x1p2148"},
            {"type": "RunningMoments"},
            {"schema_version": 2},
            {"more": 1},
        ):
            with self.subTest(change=change), self.assertRaises(AccumulatorStateError):
                ExactMoments.from_state({**good, **change})


if __name__ == "__main__":
    unittest.main()
