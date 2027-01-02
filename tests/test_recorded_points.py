"""Records at many points at the same time (ADR-0721, EQ-AD-REPLAY-001).

The reference is the function itself, called with floats at one point after the other.
"""

from __future__ import annotations

import math
import random
import threading
import unittest
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product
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

from uncertis.core import kernels
from uncertis.core._followed import on_floats
from uncertis.core.kernels import compiled_module, use_kernels
from uncertis.numerics import RecordingError, admath, recorded
from uncertis.numerics.optimize import central_jacobian
from uncertis.stats.distributions import Normal, Uniform
from uncertis.uq.modeling import JointInput, RandomInput

needs_kernels = unittest.skipIf(
    compiled_module("record") is None, "the compiled kernels are not built"
)
#: Whether records with functions have differences: there is a module, and its functions
#: are those of Python. One that MinGW has built for Windows has others.
WITH_FUNCTIONS = compiled_module("record") is not None and not kernels._layer.different
needs_functions = unittest.skipUnless(
    WITH_FUNCTIONS, "there is no module with the functions of Python"
)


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


def differences(record: Any, x: Any, steps: Any) -> Any:
    """Return what a record says about the central differences around a point."""
    return record._central_differences(x, steps)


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

    def test_errors_in_their_places(self) -> None:
        """``outcomes`` goes on after an error, unless the record is wrong."""
        for mode in MODES:
            stream, failed = random.Random(31), 0
            with use_kernels(mode):
                for case in range(60):
                    n = stream.randrange(1, 5)
                    function = random_function(stream, n, ALL_SIGNS)
                    where = [*neighbours(stream, n, 70), *points(stream, n)]
                    expected = [outcome(partial(function, point)) for point in where]
                    real = [k for k, r in enumerate(expected) if r is not complex]
                    where, expected = ([v[k] for k in real] for v in (where, expected))
                    found = recorded(function, n).outcomes(where)
                    results = [
                        (type(v), str(v)) if isinstance(v, Exception) else bits([v])
                        for v in found
                    ]
                    with self.subTest(mode=mode, case=case):
                        self.assertEqual(results, expected)
                    failed += sum(isinstance(v, Exception) for v in found)
            self.assertGreater(failed, 20, mode)
        with self.assertRaises(TypeError):
            recorded(lambda x, y: x + y, (None, None)).outcomes([(1.0,)])

    def test_differences_around_a_point(self) -> None:
        """They have the bits of quotients of single calls, or there are none."""
        for mode in MODES:
            stream, answered = random.Random(32), 0
            with use_kernels(mode), warnings.catch_warnings():
                warnings.simplefilter("ignore")  # Some functions cannot be recorded.
                for case in range(600):
                    n = stream.randrange(1, 5)
                    function = random_function(stream, n, ALL_SIGNS)
                    record = recorded(function, n)
                    x = tuple(stream.uniform(0.1, 3.0) for _ in range(n))
                    steps = tuple(10.0 ** stream.uniform(-7, 0) for _ in range(n))
                    record.outcomes([x] * 50)  # The next comparison is far away.
                    found = differences(record, x, steps)
                    if found is None:
                        continue
                    answered += 1
                    rows = found if isinstance(found[0], tuple) else (found,)
                    with self.subTest(mode=mode, case=case):
                        for i, h in enumerate(steps):
                            above, below = (
                                function((*x[:i], place, *x[i + 1 :]))
                                for place in (x[i] + h, x[i] - h)
                            )
                            if isinstance(above, float | int):
                                above, below = (above,), (below,)
                            expected = [
                                (u - v) / (2.0 * h)
                                for u, v in zip(above, below, strict=True)
                            ]
                            self.assertEqual(bits([r[i] for r in rows]), bits(expected))
            least = 150 if WITH_FUNCTIONS and mode != "off" else -1
            self.assertGreater(answered, least, mode)

    def test_differences_for_many_inputs(self) -> None:
        """They are formed in blocks, and most functions depend on two inputs."""

        def function(x: Any) -> Any:
            pairs = zip(x, x[1:], strict=False)
            terms = [admath.exp(-a) * admath.sin(b) for a, b in pairs]
            return admath.fsum(terms), terms[5], x[7], admath.hypot(*x[30:34]), 2.0

        stream = random.Random(33)
        for n in (34, 62, 63, 70):
            x = tuple(stream.gauss(0.0, 1.0) for _ in range(n))
            plain = central_jacobian(function, x)
            for mode in MODES:
                with self.subTest(n=n, mode=mode), use_kernels(mode):
                    record = recorded(function, n)
                    record.outcomes([x] * 400)
                    self.assertEqual(central_jacobian(record, x), plain)
                    found = differences(record, x, (1e-6,) * n)
                    answers = WITH_FUNCTIONS and mode != "off"
                    self.assertEqual(found is not None, answers)

    @needs_functions
    def test_a_centre_without_a_value(self) -> None:
        """The sides are enough, and they share a function with the centre."""

        def function(x: Any) -> Any:
            return 1.0 / (x[0] - x[1]) * admath.exp(x[1])

        with use_kernels("on"):
            record = recorded(function, 2)
            record.outcomes([(2.0, 3.0)] * 50)
            slope = (function((1.125, 1.0)) - function((0.875, 1.0))) / 0.25
            other = (function((1.0, 1.125)) - function((1.0, 0.875))) / 0.25
            found = differences(record, (1.0, 1.0), (0.125, 0.125))
        self.assertEqual(found, (slope, other))

    @needs_functions
    def test_where_there_are_no_differences(self) -> None:
        """Without kernels, before a comparison, at a kink, and for wrong arguments."""

        def function(x: Any) -> Any:
            return (x[0] if x[0] > 0.0 else -x[0]) * admath.log(x[1])

        record = recorded(function, 2)
        steps = (1e-3, 1e-3)
        with use_kernels("on"):
            self.assertIsNone(
                differences(record, (1.0, 2.0), steps)
            )  # nothing recorded
            record.outcomes([(1.0, 2.0)] * 50)
            uses = record.report().answered
            self.assertIsNotNone(differences(record, (1.0, 2.0), steps))
            self.assertEqual(record.report().answered - uses, 4)
            for x in ((0.0, 2.0), (1.0, 1e-3), (1.0, math.nan), (1.0, math.inf)):
                self.assertIsNone(differences(record, x, steps), x)
            self.assertIsNone(differences(record, (1.0, 2.0), (1e-3, 0.0)))
            self.assertIsNone(differences(record, (1.0, 2), steps))
            found = [differences(record, (1.0, 2.0), steps) for _ in range(40)]
            self.assertIsNone(found[-1])  # The next use is compared with the function.
        with use_kernels("off"):
            self.assertIsNone(differences(record, (1.0, 2.0), steps))
        record = recorded(lambda x, y: x * y, (None, None))
        self.assertEqual([record(2.0, 3.0) for _ in range(20)], [6.0] * 20)
        self.assertIsNone(differences(record, (2.0, 3.0), steps))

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
        for mode, name in product(MODES, ("many", "outcomes")):
            data = [1.0]
            record = recorded(lambda x, d=data: x[0] * d[0], 1)
            with self.subTest(mode=mode, method=name), use_kernels(mode):
                ask = getattr(record, name)
                ask(where[:1000])
                data[0] = 3.0
                with self.assertRaises(RecordingError):
                    ask(where)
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

    @needs_kernels
    def test_differences_in_threads(self) -> None:
        """A long record gives the lock back for every block of inputs."""

        def function(x: Any) -> Any:
            total = x[0]
            for k in range(6000):
                total = total * 0.75 + x[k % 40] * x[0]
            return total, x[1] - total

        stream = random.Random(34)
        places = [tuple(stream.uniform(1, 2) for _ in range(40)) for _ in range(6)]
        record = recorded(function, 40)
        with use_kernels("on"), ThreadPoolExecutor(max_workers=4) as pool:
            record.many(places * 300)  # The next comparison is far away.
            found = list(
                pool.map(partial(differences, record), places, [(0.125,) * 40] * 6)
            )
        for x, (rows, _) in zip(places, found, strict=True):
            for i in range(40):
                above, below = (
                    function((*x[:i], x[i] + h, *x[i + 1 :]))[0]
                    for h in (0.125, -0.125)
                )
                self.assertEqual(rows[i], (above - below) / 0.25)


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
                    partial(paths.central, (1.0, 0.2), (0.1, 0.1)),
                )[: 3 if record is plain else 2]:
                    self.assertTrue(stopped_inside(self, work))
                self.assertLess(len(column), 3000)
                self.assertEqual(column[:1500], expected[: len(column)])


if __name__ == "__main__":
    unittest.main()
