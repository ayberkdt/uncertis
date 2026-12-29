"""Records at many points at the same time (ADR-0721, EQ-AD-REPLAY-001).

The reference is the function itself, called with floats at one point after the other.
"""

from __future__ import annotations

import math
import random
import threading
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

from test_kernel_interrupts import stopped_inside, watch
from test_recorded_functions import (
    ALL_SIGNS,
    MODES,
    Quiet,
    bits,
    outcome,
    points,
    random_function,
)

from uncertis.core._followed import on_floats
from uncertis.core.kernels import compiled_module, use_kernels
from uncertis.numerics import RecordingError, admath, recorded
from uncertis.stats.distributions import Normal, Uniform
from uncertis.uq.modeling import JointInput, RandomInput


def neighbours(stream: random.Random, n: int, size: int) -> list[tuple[float, ...]]:
    """Return points around a few others, so that most of them share a path."""
    centres = [tuple(stream.uniform(-3, 3) for _ in range(n)) for _ in range(3)]
    return [
        tuple(v * (1.0 + 0.01 * stream.gauss(0.0, 1.0)) for v in stream.choice(centres))
        for _ in range(size)
    ]


def passed(function: Callable[[float], float], x: Any) -> Any:
    """Call a function with the first number, which a record does as well."""
    return on_floats(function, x[0])


class Many(Quiet):
    """``RecordedFunction.many`` returns what single calls return."""

    def test_the_bits_of_single_calls(self) -> None:
        """Random functions with branches, at points that fail or not."""
        for mode in MODES:
            stream, answered = random.Random(28), 0
            with use_kernels(mode):
                for case in range(120):
                    n = stream.randrange(1, 5)
                    function = random_function(stream, n, ALL_SIGNS)
                    record = recorded(function, n)
                    where = [*neighbours(stream, n, 150), *points(stream, n)]
                    results = [outcome(partial(function, point)) for point in where]
                    good = [k for k, r in enumerate(results) if type(r) is bytes]
                    found = record.many([where[k] for k in good])
                    with self.subTest(mode=mode, case=case):
                        self.assertEqual(
                            [bits([v]) for v in found], [results[k] for k in good]
                        )
                        answered += record.report().answered
                        failed = set(range(len(where))) - set(good)
                        first = results[min(failed, default=0)]
                        if type(first) is tuple:  # an error
                            work = partial(record.many, where)
                            self.assertEqual(outcome(work), first)
            self.assertGreater(answered, 5000, mode)

    def test_all_sizes(self) -> None:
        """Blocks of 64 and of 1024 points end anywhere."""

        def function(x: Any) -> Any:
            large = admath.exp(x[0]) if x[0] > 0.5 else x[1] % 0.3
            return large + x[2], admath.fsum([x[0], x[1], x[2], 1e16, -1e16])

        stream = random.Random(29)
        where = [tuple(stream.random() for _ in range(3)) for _ in range(2100)]
        expected = [function(point) for point in where]
        sizes = (0, 1, 2, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2100)
        for mode in MODES:
            with use_kernels(mode):
                for size in sizes:
                    record = recorded(function, 3)
                    self.assertEqual(record.many(where[:size]), expected[:size])
                    self.assertEqual(record.many(where[:size]), expected[:size])
                    report = record.report()
                    self.assertLessEqual(report.paths, 2)
                    # A comparison may count as one more use of the record.
                    self.assertGreaterEqual(report.answered, 2 * size - report.paths)
                    self.assertLessEqual(report.answered, 2 * size + 13)

    def test_records_that_call_others(self) -> None:
        """Functions without an operation of their own, and other records."""
        inner = recorded(lambda x: x[0] * x[1] if x[0] > 0.0 else x[1], 2)

        def function(x: Any) -> Any:
            return math.gamma(1.5 + abs(x[0])) + inner((x[1], x[2])) * math.asinh(x[0])

        where = neighbours(random.Random(30), 3, 700)
        expected = [function(point) for point in where]
        for mode in MODES:
            record = recorded(function, 3)
            with use_kernels(mode):
                self.assertEqual(record.many(where), expected)
            self.assertGreater(record.report().answered, 600)

    def test_other_points(self) -> None:
        """Lists, integers and iterators; wrong lengths are refused."""

        def function(x: Any) -> Any:
            return x[0] * x[1] + 0.1

        some: list[Any] = [(1.0, 2.0), [3.0, 4.0], (1, 2), (True, 0.5), (1.5, 2.5)]
        where = some * 20
        for mode in MODES:
            with use_kernels(mode):
                record = recorded(function, 2)
                expected = [function(point) for point in where]
                self.assertEqual(record.many(where), expected)
                self.assertEqual(record.many(iter(where)), expected)
                self.assertEqual(record.many(tuple(where)), expected)
                with self.assertRaisesRegex(ValueError, "length 2, got 3"):
                    record.many([*where, (1.0, 2.0, 3.0)])
        with self.assertRaisesRegex(TypeError, "one vector"):
            recorded(lambda t, y: t * y, (None, None)).many([(1.0, 2.0)])

    def test_data_that_change(self) -> None:
        """The comparisons come after 1, 2, 4, 8, ... uses here as well."""
        where = neighbours(random.Random(31), 1, 5000)
        for mode in MODES:
            data = [1.0]
            record = recorded(lambda x, d=data: x[0] * d[0], 1)
            with use_kernels(mode):
                record.many(where[:1000])
                data[0] = 3.0
                with self.assertRaises(RecordingError):
                    record.many(where)
                self.assertLess(record.report().answered, 2100)

    def test_a_list_that_a_call_changes(self) -> None:
        """A function that a record calls may empty the list of the points."""
        for mode in ("off", "on"):
            where = [(0.1 * k,) for k in range(200)]
            count = [0]

            def spoil(x: float, w: list[Any] = where, n: list[int] = count) -> float:
                n[0] += 1
                if n[0] == 150:
                    w.clear()
                return x + 1.0

            record = recorded(partial(passed, spoil), 1)
            with use_kernels(mode):
                first = record.many(where[:20])
                self.assertEqual(first, [0.1 * k + 1.0 for k in range(20)])
                found = record.many(where)
            self.assertEqual(where, [])
            self.assertEqual(found, [0.1 * k + 1.0 for k in range(200)])

    def test_threads(self) -> None:
        """Long blocks run without the lock of the interpreter."""

        def function(x: Any) -> Any:
            total = 0.0 * x[0]
            for k in range(30):
                total = total + (x[0] * k if x[k % 3] > 0.1 * k else x[1] - k)
            return total

        where = neighbours(random.Random(32), 3, 3000)
        expected = [function(point) for point in where]
        record = recorded(function, 3)
        with use_kernels("on"), ThreadPoolExecutor(max_workers=4) as pool:
            for found in pool.map(record.many, [where] * 8):
                self.assertEqual(found, expected)


@unittest.skipIf(
    compiled_module("record") is None
    or threading.current_thread() is not threading.main_thread(),
    "the loops are in the compiled kernels, and signals need the main thread",
)
class Interrupts(Quiet):
    """The loops over the points end when the user wants to stop."""

    def test_a_study(self) -> None:
        """It looks for signals after every 65,536 points."""
        record = recorded(lambda x: x[0] * x[1], 2)
        record.many([(0.1, 0.2)] * 3)
        laws = JointInput(
            (RandomInput("a", Normal(0.0, 1.0)), RandomInput("b", Uniform(0.0, 1.0)))
        )._for_points()
        state = random.Random(1).getstate()
        paths = record.compiled
        paths.check_at = 10**9
        watch(self, 1.0)
        for size in (100, 200_000):
            work = partial(paths.survey, state, *laws, (), size, ((),), 10)
            with use_kernels("on"):
                self.assertTrue(stopped_inside(self, work))
                self.assertEqual(work()[0], size)

    def test_a_pending_signal(self) -> None:
        """The error of the handler comes out, and the outputs have no gaps."""
        where = [(0.1 * k, 0.2) for k in range(3000)]
        plain = recorded(lambda x: x[0] * x[1], 2)
        with_calls = recorded(lambda x: math.gamma(x[0] + 1.0) * x[1], 2)
        watch(self, 1.0)
        for record in (plain, with_calls):
            expected = record.many(where[:1500])
            paths = record.compiled
            column: list[float] = []
            with use_kernels("on"):
                for work in (
                    partial(paths.many, where, (), 0, 3000),
                    partial(paths.enter, where, (), 0, 3000, (column,)),
                ):
                    self.assertTrue(stopped_inside(self, work))
                self.assertLess(len(column), 3000)
                self.assertEqual(column[:1500], expected[: len(column)])


if __name__ == "__main__":
    unittest.main()
