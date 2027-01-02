"""Recorded functions return the bits of the functions (ADR-0715, EQ-AD-REPLAY-001).

The reference is always the function itself, called with floats, and the reverse mode
without a record. The tests run with and without the compiled kernels.
"""

from __future__ import annotations

import copy
import math
import pickle
import random
import statistics
import struct
import sys
import threading
import unittest
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

from test_kernel_interrupts import stopped_inside, watch

from uncertis.core._followed import on_floats
from uncertis.core.kernels import kernel_answers, use_kernels
from uncertis.numerics import (
    Dual,
    GradientEvaluator,
    NonDifferentiableError,
    RecordedFunction,
    RecordingError,
    UnresolvedEventError,
    admath,
    hessian,
    integrate_fixed_step,
    integrate_to_event,
    jacobian,
    recorded,
    reverse_value_and_gradient,
    reverse_value_gradient_and_hessian,
    strict_kinks,
)
from uncertis.numerics.autodiff import recording
from uncertis.stats import distributions as laws
from uncertis.stats.inference import ppl

MODES = ("off", "on", "check")
ANSWERS = [2.0 * k + 2.0 for k in range(9)]
FUNCTIONS = (
    *("sqrt", "exp", "expm1", "log", "log1p", "log2", "log10", "sin", "cos", "tan"),
    *("asin", "acos", "atan", "sinh", "cosh", "tanh", "erf", "erfc", "lgamma"),
    *("digamma", "trigamma"),
)
TESTS: dict[str, Callable[[Any, Any], bool]] = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}
SIGNS: dict[str, Callable[[Any, Any], Any]] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
    "%": lambda a, b: a % b,
    "//": lambda a, b: a // b,
}
#: Every fifth operation has no derivatives.
ALL_SIGNS = (*"+-*/" * 2, "%", "//")


def bits(numbers: Sequence[float]) -> bytes:
    """Return the bits of numbers; all missing numbers count as the same."""
    plain = [v if v == v else math.nan for v in numbers]
    return struct.pack(f"{len(plain)}d", *plain)


def random_function(
    stream: random.Random, n: int, signs: Sequence[str] = "+-*/"
) -> Callable[[Any], Any]:
    """Return a function of ``n`` numbers: random operations with branches."""
    steps: list[tuple[Any, ...]] = []
    size = n
    for _ in range(stream.randrange(2, 40)):
        kind, a, b = stream.random(), stream.randrange(size), stream.randrange(size)
        usual = (0.0, 1.0, 2.0, -1.0, 0.5, 3, 2, -2, 1, stream.uniform(-3, 3))
        few = [stream.randrange(size) for _ in range(stream.randrange(1, 6))]
        if kind < 0.42:
            steps.append(("two", stream.choice(signs), a, b))
        elif kind < 0.56:
            swapped = stream.random() < 0.5
            steps.append(("number", stream.choice(signs), a, stream.choice(usual)))
            steps[-1] += (swapped,)
        elif kind < 0.64:
            exponent = stream.choice((2, 3, 0.5, -1, 2.0, 1.5, -0.5, 0, 1))
            steps.append(("power", a, exponent))
        elif kind < 0.66:
            steps.append(("powers", a, b))
        elif kind < 0.80:
            steps.append(("function", stream.choice(FUNCTIONS), a))
        elif kind < 0.85:
            both = stream.randrange(size), stream.randrange(size)
            steps.append(("branch", stream.choice(tuple(TESTS)), a, b, *both))
        elif kind < 0.90:
            steps.append((stream.choice(("abs", "neg")), a))
        elif kind < 0.96:
            name = stream.choice(("fsum", "hypot", "loop", "sum"))
            steps.append((name, few[:3], few))
        elif kind < 0.98:
            steps.append(("angle", a, b))
        else:
            steps.append((stream.choice(("max", "min")), a, b))
        size += 1
    last = stream.randrange(max(n, size - 3), size)

    def function(x: Any) -> Any:
        v = list(x)
        for step in steps:
            v.append(performed(v, *step))
        return v[last]

    return function


def performed(v: list[Any], kind: str, *given: Any) -> Any:
    """Return the result of one operation of a random function."""
    if kind == "two":
        return SIGNS[given[0]](v[given[1]], v[given[2]])
    if kind == "number":
        pair = (given[2], v[given[1]]) if given[3] else (v[given[1]], given[2])
        return SIGNS[given[0]](*pair)
    if kind == "power":
        return v[given[0]] ** given[1]
    if kind == "powers":
        return v[given[0]] ** v[given[1]]
    if kind == "function":
        return getattr(admath, given[0])(v[given[1]])
    if kind == "branch":
        test, a, b, yes, no = given
        return v[yes] * 1.5 if TESTS[test](v[a], v[b]) else v[no] - 0.25
    if kind == "fsum":
        return admath.fsum([v[k] for k in given[1]])
    if kind == "hypot":
        return admath.hypot(*[v[k] for k in given[0]])
    if kind == "sum":
        return sum([v[k] for k in given[1]])
    if kind == "loop":
        total: Any = 0
        for k in given[1]:
            total = total + v[k]
        return total
    if kind == "angle":
        return admath.atan2(v[given[0]], v[given[1]])
    if kind in ("max", "min"):
        return (max if kind == "max" else min)(v[given[0]], v[given[1]])
    return abs(v[given[0]]) if kind == "abs" else -v[given[0]]


def points(stream: random.Random, n: int) -> Iterator[tuple[float, ...]]:
    """Yield points of all sizes, neighbours of the first one, and repetitions."""

    def number() -> float:
        kind = stream.randrange(4)
        if kind == 0:
            return float(stream.randrange(-2, 3))
        if kind == 1:
            return stream.uniform(-1.0, 1.0) * 10.0 ** stream.randrange(-8, 8)
        return stream.uniform(0.0, 1.0) if kind == 2 else stream.uniform(-3.0, 3.0)

    several = [tuple(number() for _ in range(n)) for _ in range(4)]
    yield from several
    yield tuple(v * (1.0 + 1e-3 * stream.gauss(0.0, 1.0)) for v in several[0])
    yield from several[:2]


def outcome(work: Callable[[], Any]) -> Any:
    """Return the bits of a result or the error."""
    try:
        found = work()
    except (ArithmeticError, ValueError, TypeError) as error:
        return type(error), str(error)
    if any(isinstance(v, complex) for v in (found if type(found) is list else [found])):
        return complex
    if isinstance(found, tuple) and len(found) == 2 and isinstance(found[1], tuple):
        value, slopes = found
        return bits([value]), bits(slopes) if math.isfinite(value) else None
    if isinstance(found, tuple) and len(found) == 2 and found[1] is None:
        return bits([found[0]]), None
    return bits([found] if isinstance(found, float | int) else found)

    """Warnings about functions that are not recorded are tested where they matter."""


class Quiet(unittest.TestCase):
    """Values and gradients at points with the same and with other branches."""

    def setUp(self) -> None:
        """Ignore them."""
        self.enterContext(warnings.catch_warnings())
        warnings.simplefilter("ignore", RuntimeWarning)


class RandomFunctions(Quiet):
    """Values and gradients at points with the same and with other branches."""

    def test_same_bits_or_same_error(self) -> None:
        """The record holds, or the function is asked."""
        for mode in MODES:
            stream, seen = random.Random(7), Counter[str]()
            with use_kernels(mode):
                for case in range(150):
                    n = stream.randrange(1, 5)
                    function = random_function(stream, n)
                    record = recorded(function, n)
                    for point in points(stream, n):
                        value = outcome(partial(function, point))
                        if value is complex:
                            continue
                        with self.subTest(mode=mode, case=case, point=point):
                            self.assertEqual(outcome(partial(record, point)), value)
                            reverse = partial(
                                reverse_value_and_gradient, function, point
                            )
                            self.assertEqual(
                                outcome(partial(record.value_and_gradient, point)),
                                outcome(reverse),
                            )
                    seen["values"] += record.report().answered
                    seen["paths"] += record.report().paths
                    seen["gradients"] += record.report(derivatives=True).answered
            for name in ("values", "paths", "gradients"):
                self.assertGreater(seen[name], 100, (mode, name))

    def test_several_results(self) -> None:
        """A function that returns a sequence gives a tuple of floats."""
        stream = random.Random(8)
        for _ in range(60):
            parts = [random_function(stream, 3) for _ in range(3)]

            def function(x: Any, parts: Any = parts) -> list[Any]:
                return [part(x) for part in parts]

            record = recorded(function, 3)
            for point in points(stream, 3):
                value = outcome(partial(function, point))
                if value is not complex:
                    self.assertEqual(outcome(partial(record, point)), value)

    def test_operations_without_derivatives(self) -> None:
        """Remainders, whole quotients and the built-in sum."""
        for mode in MODES:
            stream, answered = random.Random(18), 0
            with use_kernels(mode):
                for case in range(200):
                    n = stream.randrange(1, 5)
                    function = random_function(stream, n, ALL_SIGNS)
                    record = recorded(function, n)
                    for point in points(stream, n):
                        value = outcome(partial(function, point))
                        if value is not complex:
                            with self.subTest(mode=mode, case=case, point=point):
                                self.assertEqual(outcome(partial(record, point)), value)
                    answered += record.report().answered
            self.assertGreater(answered, 300, mode)

    def test_remainders(self) -> None:
        """Signs, zeros and the ends of the range, as Python defines them."""
        numbers = (
            *(0.0, -0.0, 1.0, -1.0, 0.3, -0.3, 2.5, -7.0, 1e300, -1e300, 5e-324),
            *(2.0**53, 1e16 + 2.0, math.inf, -math.inf, math.nan, 0.1, 1e-17),
        )
        cases: tuple[Callable[[Any], Any], ...] = (
            lambda x: x[0] % x[1],
            lambda x: x[0] // x[1],
            lambda x: 7.5 % x[1] + x[0] * 0.0,
            lambda x: -7.5 // x[1] + x[0] * 0.0,
            lambda x: x[0] % 3 - x[1] * 0.0,
        )
        where = [(x, y) for x in numbers for y in numbers]
        # A large quotient may be rounded to a number just below the whole one.
        stream = random.Random(17)
        for _ in range(300):
            x = stream.uniform(-1.0, 1.0) * 10.0 ** stream.randrange(5, 17)
            where.append((x, stream.uniform(-1.0, 1.0)))
        for mode in MODES:
            for case, function in enumerate(cases):
                record = recorded(function, 2)
                with use_kernels(mode):
                    record((1.0, 2.0))
                    for point in where:
                        with self.subTest(mode=mode, case=case, point=point):
                            self.assertEqual(
                                outcome(partial(record, point)),
                                outcome(partial(function, point)),
                            )

    def test_the_built_in_sum(self) -> None:
        """From Python 3.12 on it corrects its errors; a record does the same."""
        cases: tuple[Callable[[Any], Any], ...] = (
            sum,
            lambda x: sum(x, 0.1),
            lambda x: sum([v * 0.1 for v in x], x[0]),
            lambda x: sum([x[0], 1, x[1], 2**60, *x[2:]]),
            lambda x: sum(x) - sum(x[:-1]) - x[-1],
        )
        stream = random.Random(19)
        where = [
            tuple(stream.uniform(-1, 1) * 10.0 ** stream.randrange(20) for _ in "12345")
            for _ in range(60)
        ]
        special = (math.inf, -math.inf, math.nan, 1e308, -0.0)
        where += [(v, w, 1.0, 1e308, -0.0) for v in special for w in special]
        for mode in MODES:
            for case, function in enumerate(cases):
                record = recorded(function, 5)
                with use_kernels(mode):
                    for point in where:
                        with self.subTest(mode=mode, case=case, point=point):
                            self.assertEqual(
                                outcome(partial(record, point)),
                                outcome(partial(function, point)),
                            )
                self.assertEqual(record.report().refusals, {})


class Paths(Quiet):
    """What is recorded, when, and what the report says."""

    def test_a_branch_is_a_path(self) -> None:
        """Every outcome of the comparisons is recorded once."""

        def function(x: Any) -> Any:
            return x[0] ** 2 if x[0] > 1.0 else admath.exp(x[0])

        for mode in MODES:
            with use_kernels(mode):
                record = recorded(function, 1)
                for k in range(40):
                    point = (0.05 * k + 0.02,)
                    self.assertEqual(record(point), function(point))
                report = record.report()
                self.assertEqual((report.paths, report.refusals), (2, {}))
                self.assertEqual(report.answered, 38)
                # Two runs for each record, and comparisons at 1, 2, 4, ... 32 uses.
                self.assertEqual(report.called, 2 * 2 + 6)

    def test_operations_that_are_performed_twice(self) -> None:
        """They are written down once, and a zero keeps its sign."""

        def function(x: Any) -> Any:
            first = (x[0] * x[1] + 1.0) / (x[1] * x[0] + 1.0)
            return first + admath.exp(x[0]) * admath.exp(x[0]), x[0] * 0.0, x[0] * -0.0

        record = recorded(function, 2)
        for point in ((0.3, 0.7), (-0.3, 0.7)):
            self.assertEqual(bits(record(point)), bits(function(point)))
        # one product, one sum, a quotient, exp, its square, a sum, and two zeros
        self.assertEqual(record.report().operations, 8)

    def test_more_paths_than_are_kept(self) -> None:
        """A path of its own at every point: the function is called as it is."""
        limits = [0.01 * k for k in range(300)]

        def function(x: Any) -> Any:
            return admath.fsum([x[0] - v if x[0] > v else 0.5 * x[0] for v in limits])

        record = recorded(function, 1)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            for k in range(290):
                point = (0.01 * k + 0.005,)
                self.assertEqual(record(point), function(point))
        self.assertEqual(record.report().paths, recording.MOST_PATHS)
        self.assertEqual(len(said), 1)
        self.assertIn("function of its own", str(said[0].message))

    def test_paths_that_are_not_kept(self) -> None:
        """A point on such a path costs one call of the function."""
        calls = [0]

        def function(x: Any) -> Any:
            calls[0] += 1
            total = x[0]
            for k in range(200):
                if x[0] > k:
                    total = total + 1.0
            return total * 1.5

        record = recorded(function, 1)
        for k in range(recording.MOST_PATHS):
            record((k + 0.5,))
        for _ in range(300):  # Most points have records.
            record((3.5,))
        calls[0] = 0
        for k in range(70, 190):
            self.assertEqual(record((k + 0.5,)), 1.5 * (2.0 * k + 1.5))
        self.assertLessEqual(calls[0], 120 + 2)
        self.assertEqual(record.report().paths, recording.MOST_PATHS)

    def test_operations_that_are_left_to_python(self) -> None:
        """The record holds, although a power is too small for the compiled module."""
        calls = [0]

        def function(x: Any) -> Any:
            calls[0] += 1
            part = x[0] ** 40 + 1.0 if x[1] > 0.0 else x[0]
            return part, x[1] / x[0] if x[0] else x[1]

        for mode in ("off", "on", "check"):
            record = recorded(function, 2)
            with use_kernels(mode):
                for sign in (1.0, -1.0):  # Python also finds the right path.
                    calls[0] = 0
                    for k in range(1, 200):
                        point = 1e-12 * k, sign * k
                        self.assertEqual(record(point), function(point))
                    self.assertLess(calls[0] - 199, 16)
            self.assertEqual(record.report().paths, 2)

    def test_part_with_the_comparison(self) -> None:
        """The advice of the warning: two paths for any number of data."""
        limits = [0.01 * k for k in range(300)]
        term = recorded(lambda x, v: x - v if x > v else 0.5 * x, (None, None))

        def function(x: Any) -> Any:
            return admath.fsum([term(x[0], v) for v in limits])

        record = recorded(function, 1)
        for k in range(290):
            point = (0.01 * k + 0.005,)
            self.assertEqual(record(point), function(point))
            self.assertEqual(
                record.value_and_gradient(point),
                reverse_value_and_gradient(function, point),
            )
        self.assertEqual(record.report().paths, 1)
        self.assertLessEqual(record.report().called, 20)

    def test_a_value_without_derivatives(self) -> None:
        """Minus infinity outside of the support is no reason for a warning."""

        def log_density(x: Any) -> Any:
            return -math.inf if x[0] < 0.0 else -x[0] + 0.0 * x[1]

        for mode in MODES:
            with use_kernels(mode), warnings.catch_warnings():
                warnings.simplefilter("error")
                record = recorded(log_density, 2)
                for x in (-1.0, 2.0, -3.0, 4.0, 5.0):
                    value, slopes = record.value_and_gradient((x, 1.0))
                    expected = (-math.inf, None) if x < 0.0 else (-x, (-1.0, 0.0))
                    self.assertEqual((value, slopes), expected)

    def test_nodes_without_an_adjoint(self) -> None:
        """The reverse mode does not look at them, and their slope may be infinite."""

        def function(x: Any) -> Any:
            return x[2] * admath.log(x[0]) + x[1]

        for mode in MODES:
            with use_kernels(mode):
                record = recorded(function, 3)
                for point in ((0.5, 2.0, 3.0), (0.25, 2.0, 0.0), (1e-310, 2.0, 0.0)):
                    found = record.value_and_gradient(point)
                    self.assertEqual(found, reverse_value_and_gradient(function, point))
                self.assertEqual(found, (2.0, (0.0, 1.0, math.log(1e-310))))
                self.assertEqual(record.report(derivatives=True).paths, 1)


class Refusals(unittest.TestCase):
    """What cannot be recorded is called as it is, with a warning."""

    def test_conversions(self) -> None:
        """The warning names the reason and the line."""
        cases: list[tuple[str, Callable[[Any], Any]]] = [
            ("function of math", lambda x: math.floor(x[0]) + 1.0),
            ("function of math", lambda x: statistics.NormalDist().cdf(x[0])),
            ("float", lambda x: [1.0, 2.0][int(x[0])]),
            ("float", lambda x: divmod(x[0], 2.0)[1]),
            ("text", lambda x: float(f"{x[0]}")),
            ("text", lambda x: len(repr(x[0])) + x[0]),
        ]
        for reason, function in cases:
            record = recorded(function, 1)
            with self.assertWarnsRegex(RuntimeWarning, reason):
                self.assertEqual(record((0.5,)), function((0.5,)))
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # The same reason is given once.
                for k in range(20):
                    self.assertEqual(record((0.05 * k,)), function((0.05 * k,)))
            self.assertEqual(record.report().paths, 0)
            self.assertLess(sum(record.report().refusals.values()), 10)

    def test_errors_of_the_function(self) -> None:
        """They come out, also after the function was recorded."""

        def function(x: Any) -> Any:
            return admath.log(x[0]) / x[1]

        for mode in MODES:
            with use_kernels(mode), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                record = recorded(function, 2)
                self.assertEqual(record((2.0, 4.0)), math.log(2.0) / 4.0)
                self.assertEqual(record((3.0, 4.0)), math.log(3.0) / 4.0)
                with self.assertRaises(ZeroDivisionError):
                    record((2.0, 0.0))
                with self.assertRaisesRegex(ValueError, "positive|domain"):
                    record((-2.0, 1.0))
                with self.assertRaises(ZeroDivisionError):
                    record.value_and_gradient((2.0, 0.0))

    def test_errors_in_parts_that_are_not_used(self) -> None:
        """An operation that can fail stays in the record, without its result."""

        def function(x: Any) -> Any:
            x[0] / x[1]
            return x[0] + 1.0

        for mode in MODES:
            with use_kernels(mode), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                record = recorded(function, 2)
                for x in (1.0, 2.0, 3.0):
                    self.assertEqual(record((x, 4.0)), x + 1.0)
                with self.assertRaises(ZeroDivisionError):
                    record((1.0, 0.0))

    def test_arguments(self) -> None:
        """Shapes are checked, integers become floats."""
        record = recorded(lambda t, y, p: t * y[0] + y[1] * p, (None, 2, None))
        self.assertEqual(record(2, (3, 4), 5.0), 26.0)
        self.assertEqual(record(2.0, [3.0, 4.0], 5.0), 26.0)
        self.assertEqual((record.dimension, record.shape), (4, (None, 2, None)))
        with self.assertRaisesRegex(ValueError, "length 2, got 3"):
            record(1.0, (1.0, 2.0, 3.0), 1.0)
        with self.assertRaisesRegex(TypeError, "3 arguments, got 2"):
            record(1.0, (1.0, 2.0))
        with self.assertRaisesRegex(TypeError, "one vector"):
            record.value_and_gradient((1.0, 2.0, 3.0, 4.0))
        with self.assertRaisesRegex(ValueError, "one result"):
            recorded(lambda x: (x[0], x[1]), 2).value_and_gradient((1.0, 2.0))
        bad: list[Any] = [0, (), (2, 0), -1]
        for shape in bad:
            with self.assertRaises(ValueError):
                recorded(lambda x: x[0], shape)
        with self.assertRaisesRegex(TypeError, "callable"):
            recorded(1.0, 2)  # type: ignore[arg-type]


class Dishonest(Quiet):
    """Functions that depend on something else than their arguments."""

    def test_a_random_number(self) -> None:
        """There is no record, and the function is called as it is."""
        for mode in MODES:
            stream = random.Random(1)
            record = recorded(lambda x, s=stream: x[0] + s.random(), 1)
            with use_kernels(mode), self.assertWarnsRegex(RuntimeWarning, "random"):
                found = [record((1.0,)) for _ in range(20)]
            self.assertEqual(len(set(found)), 20)
            self.assertEqual((record.report().paths, record.report().answered), (0, 0))

    def test_a_random_number_now_and_then(self) -> None:
        """It is found when the number of uses has doubled."""
        for mode in MODES:
            count = [0]

            def function(x: Any, count: list[int] = count) -> Any:
                count[0] += 1
                return x[0] + (0.5 if count[0] % 5 == 0 else 0.0)

            record = recorded(function, 1)
            with use_kernels(mode):
                with self.assertRaisesRegex(RecordingError, "something else"):
                    for _ in range(100):
                        record((1.0,))
                self.assertEqual(record.report().paths, 1)

    def test_the_type_of_the_argument(self) -> None:
        """A function that asks for it takes another way, and this is noticed."""

        def function(x: Any) -> Any:
            return x[0] * 2.0 if type(x[0]) is float else x[0] * 3.0

        for mode in MODES:
            record = recorded(function, 1)
            with use_kernels(mode), self.assertWarnsRegex(RuntimeWarning, "type of a"):
                self.assertEqual([record((k + 1.0,)) for k in range(9)], ANSWERS)

    def test_data_that_change(self) -> None:
        """The change is found when the number of uses has doubled."""
        for mode in MODES:
            with use_kernels(mode):
                data = [1.0]
                record = recorded(lambda x, d=data: x[0] * d[0], 1)
                for _ in range(21):  # 20 uses; the next comparison is due at 32
                    record((2.0,))
                data[0] = 3.0
                with self.assertRaises(RecordingError):
                    for _ in range(12):
                        record((2.0,))
                data[0] = 1.0
                gradient = recorded(lambda x, d=data: x[0] * d[0], 1)
                for _ in range(21):
                    gradient.value_and_gradient((2.0,))
                data[0] = 3.0
                with self.assertRaises(RecordingError):
                    for _ in range(12):
                        gradient.value_and_gradient((2.0,))

    def test_missing_memory_is_no_other_number(self) -> None:
        """The comparison has no result then, and the error says what is missing."""
        for mode in MODES:
            full = [False]

            def function(x: Any, full: list[bool] = full) -> Any:
                if full[0]:
                    raise MemoryError("no room for the matrix")
                return x[0] * 2.0

            record = recorded(function, 1)
            with use_kernels(mode), self.subTest(mode=mode):
                for _ in range(21):  # 20 uses; the next comparison is due at 32
                    record((2.0,))
                full[0] = True
                with self.assertRaisesRegex(MemoryError, "no room"):
                    for _ in range(12):
                        record((2.0,))


class InsideOfOthers(Quiet):
    """Recorded functions in recorded functions, and in the modes of differentiation."""

    @staticmethod
    def outer(term: Any) -> Callable[[Any], Any]:
        """Return a function that uses another one twice, with two results."""

        def function(x: Any) -> Any:
            a, b = term(x[0], x[1])
            c, d = term(a * x[2], x[0])
            return admath.sin(a + c) * b - d

        return function

    @staticmethod
    def term(u: Any, v: Any) -> Any:
        """Return two numbers, on two paths."""
        return (u * v, u / (1.0 + v * v)) if u > v else (u - v, admath.exp(v - u))

    def test_a_function_inside_that_changes(self) -> None:
        """A comparison of the outer function calls the inner one as well."""
        shift = [0.0]

        def inside(x: float) -> float:
            return x * x + shift[0]

        for mode in MODES[:2]:
            shift[0] = 0.0
            inner = recorded(inside, (None,))
            outer = recorded(lambda x, f=inner: 1.0 + f(x), (None,))
            with use_kernels(mode), self.subTest(mode=mode):
                for k in range(10):
                    self.assertEqual(outer(0.1 * k), 1.0 + (0.1 * k) ** 2)
                shift[0] = 0.5  # The next comparison is due at the sixteenth use.
                with self.assertRaisesRegex(RecordingError, "inside"):
                    for k in range(20):
                        outer(0.1 * k)

    def test_a_call_behind_a_comparison(self) -> None:
        """A function that takes only floats is not called on the other branch."""
        table = {1.0: 3.0, 2.0: 5.0}

        def look_up(x: float) -> float:
            return table[x]

        def function(x: Any, y: Any) -> Any:
            most = x * y + math.sin(y)
            if most * y < 0.0:
                return most
            found = on_floats(look_up, x)
            return found + most if found > 4.0 else found - y

        for mode in MODES[:2]:
            wrapped = recorded(function, (None, None))
            with use_kernels(mode), self.subTest(mode=mode):
                for x in (1.0, 2.0, 1.0, -1.0, 2.0, -7.0, 1.0):
                    self.assertEqual(wrapped(x, 0.3), function(x, 0.3))
                self.assertEqual(wrapped.report().paths, 3)

    def test_values_and_gradients(self) -> None:
        """The same bits as without any record."""
        stream = random.Random(3)
        for mode in MODES:
            with use_kernels(mode):
                inner = recorded(self.term, (None, None))
                plain, mixed = self.outer(self.term), self.outer(inner)
                both = recorded(mixed, 3)
                for _ in range(60):
                    point = tuple(stream.uniform(-2.0, 2.0) for _ in range(3))
                    self.assertEqual(both(point), plain(point))
                    expected = reverse_value_and_gradient(mixed, point)
                    self.assertEqual(both.value_and_gradient(point), expected)
                    exact = reverse_value_and_gradient(plain, point)
                    self.assertEqual(expected[0], exact[0])
                    for a, b in zip(expected[1], exact[1], strict=True):
                        self.assertAlmostEqual(a, b, delta=1e-13 * (1.0 + abs(b)))
                self.assertLessEqual(both.report().paths, 4)

    def test_operands_of_other_kinds(self) -> None:
        """Dual numbers and second derivatives go through the function itself."""

        def function(x: Any) -> Any:
            return x[0] ** 3 * admath.exp(x[1])

        record = recorded(function, 2)
        point = (1.5, 0.25)
        slope = record((Dual(1.5, (1.0,)), 0.25))
        self.assertEqual(slope.tangent, function((Dual(1.5, (1.0,)), 0.25)).tangent)
        self.assertEqual(
            reverse_value_gradient_and_hessian(record, point),
            reverse_value_gradient_and_hessian(function, point),
        )

    def test_math_with_dual_numbers(self) -> None:
        """The derivatives of a function with ``math`` are those with ``admath``."""

        def plain(t: Any, y: Any) -> Any:
            speed = 1e3 * math.exp(-5.0 / (1.0 + y[1]))
            return -speed * y[0], speed * y[0] - math.sin(t) * float(y[1])

        def other(t: Any, y: Any) -> Any:
            speed = 1e3 * admath.exp(-5.0 / (1.0 + y[1]))
            return -speed * y[0], speed * y[0] - admath.sin(t) * y[1]

        function, point = recorded(plain, (None, 2)), (0.3, 0.7)
        with self.assertRaises(TypeError):
            jacobian(partial(plain, 0.4), point)
        self.assertEqual(
            jacobian(partial(function, 0.4), point),
            jacobian(partial(other, 0.4), point),
        )
        # The reverse mode asks for second derivatives in this way.
        single = recorded(lambda y: math.exp(y[0] * y[1]), 2)
        self.assertEqual(
            hessian(single, point),
            hessian(lambda y: admath.exp(y[0] * y[1]), point),
        )

    def test_kinks(self) -> None:
        """Under the strict policy a kink is an error, before and after."""
        record = recorded(lambda x: abs(x[0]) + x[1], 2)
        for _ in range(3):
            self.assertEqual(record.value_and_gradient((0.0, 1.0)), (1.0, (0.0, 1.0)))
            with strict_kinks(), self.assertRaises(NonDifferentiableError):
                record.value_and_gradient((0.0, 1.0))
            with strict_kinks():
                value = record.value_and_gradient((-2.0, 1.0))
            self.assertEqual(value, (3.0, (-1.0, 1.0)))


def walled(x: Any) -> Any:
    """Return the logarithm of a density that is zero outside of a region."""
    if x[0] <= 0.0 or x[0] + x[1] > 2.0:
        return -math.inf
    return admath.log(x[0]) - x[1] * x[1]


class InfiniteValues(Quiet):
    """Where a value is infinite there is a record, but no derivative (ADR-0747)."""

    def test_values_and_gradients(self) -> None:
        """Every path is recorded once, also those without a gradient."""
        for mode in MODES:
            calls = Counter[str]()

            def counted(x: Any, calls: Counter[str] = calls) -> Any:
                calls["all"] += 1
                return walled(x)

            stream = random.Random(3)
            with use_kernels(mode), self.subTest(mode=mode):
                function = recorded(counted, 2)
                kinds = set()
                for _ in range(500):
                    x = (stream.gauss(0.5, 1.0), stream.gauss(0.0, 1.0))
                    value, slopes = function.value_and_gradient(x)
                    self.assertEqual(value, walled(x))
                    kinds.add(slopes is None)
                    if slopes is None:
                        self.assertEqual(value, -math.inf)
                    else:
                        found = reverse_value_and_gradient(walled, x)
                        self.assertEqual((value, slopes), found)
                self.assertEqual(kinds, {True, False})
                self.assertEqual(function.report(derivatives=True).paths, 3)
                self.assertLess(calls["all"], 30)

    def test_a_function_of_an_infinite_value(self) -> None:
        """A function that uses such a value has derivatives of its own."""

        def outside(value: Callable[[Any], Any]) -> Callable[[Any], Any]:
            def function(x: Any) -> Any:
                density = value((x[0], x[1]))
                return admath.exp(density) * x[0] + 3.0 * x[1]

            return function

        for mode in MODES:
            inner = recorded(walled, 2)
            function = recorded(outside(inner), 2)
            stream = random.Random(4)
            with use_kernels(mode), self.subTest(mode=mode):
                for _ in range(300):
                    x = (stream.gauss(0.5, 1.0), stream.gauss(0.0, 1.0))
                    # The inner function is one step of the reverse mode here as well.
                    expected = reverse_value_and_gradient(outside(inner), x)
                    self.assertEqual(function.value_and_gradient(x), expected)
                    plain = reverse_value_and_gradient(outside(walled), x)
                    self.assertAlmostEqual(expected[0], plain[0], delta=1e-13)
                    for one, two in zip(expected[1], plain[1], strict=True):
                        self.assertAlmostEqual(one, two, delta=1e-13)

    def test_one_infinite_result_of_several(self) -> None:
        """A row of derivatives is missing only where a value is infinite."""

        def both(x: Any) -> tuple[Any, Any]:
            return x[0] * x[1], (x[0] if x[1] > 0.0 else math.inf)

        for mode in MODES:
            with use_kernels(mode), self.subTest(mode=mode):
                paths = recorded(both, 2)._derivatives
                for sign in (1.0, -1.0) * 20:
                    found = paths.run((3.0, 2.0 * sign))
                    expected = (6.0, 3.0, 2.0, 3.0, 1.0, 0.0)
                    self.assertEqual(found, expected if sign > 0 else (-6.0, math.inf))
                self.assertEqual(len(paths.records), 2)


def rates(t: Any, y: Any) -> tuple[Any, ...]:
    """Return a fall with a parachute that opens at a height, and with wind."""
    speed = admath.hypot(y[2], y[3])
    drag = 0.02 if y[1] > 40.0 else 0.35
    return (
        y[2] + 0.3 * admath.sin(t),
        y[3],
        -drag * speed * y[2],
        -9.81 - drag * speed * y[3],
    )


class Arguments(Quiet):
    """Functions of several numbers and vectors."""

    def test_every_number_gets_to_its_place(self) -> None:
        """Vectors of several lengths, as tuples and lists, with whole numbers too."""

        def mixed(a: Any, t: Any, b: Any) -> tuple[Any, ...]:
            return (a[0] - 2.0 * a[1] * t, b[2] / (1.0 + b[0] ** 2) - b[1] * a[0])

        stream = random.Random(4)
        for mode in MODES:
            record = recorded(mixed, (2, None, 3))
            with use_kernels(mode):
                for k in range(40):
                    a, b = ([stream.gauss(0.0, 1.0) for _ in range(n)] for n in (2, 3))
                    t: Any = k if k % 7 == 5 else stream.random()
                    given = (a, t, b) if k % 2 else (tuple(a), t, tuple(b))
                    self.assertEqual(record(*given), mixed(a, float(t), b), (mode, k))
                self.assertLess(record.report().called, 10)
                for wrong in ((a, b, t), (a, t), (a, t, a), (b, t, b), (a, t, b, t)):
                    with self.assertRaises((TypeError, ValueError)):
                        record(*wrong)


class Integrators(Quiet):
    """The loops over the steps with recorded functions."""

    START = (0.0, 100.0, 12.0, 9.0)

    def test_fixed_steps(self) -> None:
        """All methods, across a change of the path, with the same bits and counts."""
        for mode in MODES:
            for method in ("euler", "heun", "rk4"):
                for steps in (0, 1, 2, 300):
                    options = {"step": 0.02, "steps": steps, "method": method}
                    expected = integrate_fixed_step(rates, 0.5, self.START, **options)
                    with use_kernels(mode), self.subTest(mode=mode, method=method):
                        record = recorded(rates, (None, 4))
                        for _ in range(3):
                            found = integrate_fixed_step(
                                record, 0.5, self.START, **options
                            )
                            self.assertEqual(found, expected)
                        # Without kernels the function itself is called.
                        paths = 2 if steps and kernel_answers("record") else 0
                        if steps in (0, 300):
                            self.assertEqual(record.report().paths, paths)

    def test_until_an_event(self) -> None:
        """Every way to locate it, with and without the path."""

        def height(t: Any, y: Any) -> Any:
            return y[1]

        for mode in MODES:
            for method in ("euler", "heun", "rk4"):
                for location in ("step", "linear", "hermite"):
                    for samples, kept in ((0, True), (3, False), (5, True)):
                        options: dict[str, Any] = {
                            "step": 0.05,
                            "method": method,
                            "location": location,
                            "event_samples": samples,
                            "record": kept,
                            "start": 0.25,
                        }
                        expected = integrate_to_event(
                            rates, self.START, height, **options
                        )
                        with (
                            use_kernels(mode),
                            self.subTest(mode=mode, options=options),
                        ):
                            pair = (
                                recorded(rates, (None, 4)),
                                recorded(height, (None, 4)),
                            )
                            for _ in range(3):
                                found = integrate_to_event(
                                    pair[0], self.START, pair[1], **options
                                )
                                self.assertEqual(found, expected)

    def test_errors(self) -> None:
        """No event, a dip inside of a step, a state that grows without a limit."""

        def cases(wrap: Callable[[Any], Any]) -> list[Callable[[], Any]]:
            grow = wrap(lambda t, y: (y[0] * y[0],))
            turn = wrap(lambda t, y: (admath.cos(t),))
            return [
                lambda: integrate_to_event(
                    grow, (0.1,), wrap(lambda t, y: y[0]), step=0.1, max_steps=30
                ),
                lambda: integrate_to_event(
                    grow, (1.0,), wrap(lambda t, y: 2.0 + y[0]), step=0.1
                ),
                lambda: integrate_to_event(
                    turn, (0.5,), wrap(lambda t, y: 1.4 - y[0]), step=3.0
                ),
                lambda: integrate_to_event(
                    turn,
                    (0.5,),
                    wrap(lambda t, y: y[0] + 0.6 + (math.inf if t > 5.0 else 0.0)),
                    step=0.5,
                ),
                lambda: integrate_fixed_step(grow, 0.0, (1.0,), step=0.1, steps=400),
                lambda: integrate_fixed_step(turn, 1e17, (1.0,), step=0.1, steps=4),
            ]

        def error(work: Callable[[], Any]) -> tuple[Any, str]:
            try:
                return None, repr(work())
            except (ArithmeticError, RuntimeError, UnresolvedEventError) as found:
                return type(found), str(found)
            except ValueError as found:
                return type(found), str(found)

        expected = [error(work) for work in cases(lambda f: f)]
        self.assertGreater(sum(kind is not None for kind, _ in expected), 4)
        for mode in MODES:
            with use_kernels(mode):
                found = [error(w) for w in cases(lambda f: recorded(f, (None, 1)))]
                self.assertEqual(found, expected, mode)

    def test_a_dishonest_right_hand_side(self) -> None:
        """The uses inside of the loop count. Without kernels the function is called."""
        grid: dict[str, Any] = {"step": 0.1, "steps": 100}
        for mode in MODES:
            data = [1.0]
            record = recorded(lambda t, y, d=data: (-d[0] * y[0],), (None, 1))
            with use_kernels(mode):
                first = integrate_fixed_step(record, 0.0, (1.0,), **grid).states
                if not kernel_answers("record"):
                    self.assertEqual(record.report().answered, 0)
                    data[0] = 2.0
                    second = integrate_fixed_step(record, 0.0, (1.0,), **grid).states
                    self.assertLess(second[-1][0], 1e-3 * first[-1][0])
                    continue
                self.assertGreater(record.report().answered, 390)
                data[0] = 2.0
                with self.assertRaises(RecordingError):
                    for _ in range(3):
                        integrate_fixed_step(record, 0.0, (1.0,), **grid)


@unittest.skipUnless(
    recording.compiled_module("steps") is not None
    and threading.current_thread() is threading.main_thread(),
    "the loops are in the compiled kernels, and signals need the main thread",
)
class Interrupts(Quiet):
    """The loops over the steps end when the user wants to stop."""

    def test_a_pending_signal(self) -> None:
        """The error of the handler comes out of the loop."""
        module: Any = recording.compiled_module("steps")
        fall, height = (
            recorded(rates, (None, 4)),
            recorded(lambda t, y: y[1], (None, 4)),
        )
        start = (0.0, 100.0, 12.0, 9.0)
        slope = fall(0.0, start)
        height(0.0, start)
        watch(self, 1.0)
        steps = (fall.compiled, 2, 0.0, 0, 0.0, start, 0.01, 50)
        event = (fall.compiled, height.compiled, 2, 0.0, 0, 0.0, start, slope, 100.0)
        with use_kernels("on"):
            for work in (
                partial(module.fixed_steps, *steps),
                partial(module.steps_to_event, *event, 0.01, 50, [], 0.13, False),
            ):
                self.assertTrue(stopped_inside(self, work))
            self.assertEqual(len(module.fixed_steps(*steps)[0]), 50)


class Laws(Quiet):
    """Log densities of the laws, with their parameters and the point recorded."""

    @staticmethod
    def cases() -> Iterator[tuple[str, Callable[[Any], Any], Callable[[Any], Any]]]:
        """Yield a name, a function of parameters and point, and a maker of points."""

        def positive(s: random.Random) -> float:
            return s.uniform(0.2, 6.0)

        def real(s: random.Random) -> float:
            return s.uniform(-3.0, 3.0)

        def large(s: random.Random) -> float:
            return s.choice((s.uniform(0.3, 6.0), s.uniform(30.0, 900.0)))

        def share(s: random.Random) -> float:
            return s.uniform(0.05, 0.95)

        places = {
            "Normal": (real, positive, real),
            "LogNormal": (real, positive, positive),
            "Cauchy": (real, positive, real),
            "Laplace": (real, positive, real),
            "Logistic": (real, positive, real),
            "Gumbel": (real, positive, real),
            "StudentT": (large, real, positive, real),
            "Exponential": (positive, positive),
            "Gamma": (large, positive, positive),
            "ChiSquare": (positive, positive),
            "Weibull": (positive, positive, positive),
            "FisherF": (large, large, positive),
            "Rayleigh": (positive, positive),
            "Beta": (large, large, share),
        }
        for name, makers in places.items():
            law = getattr(laws, name)
            yield (
                name,
                lambda v, law=law: law(*v[:-1]).log_pdf(v[-1]),
                lambda s, makers=makers: tuple(make(s) for make in makers),
            )
        yield (
            "TruncatedNormal",
            lambda v: laws.TruncatedNormal(v[0], v[1], v[2] - 3.0, v[2] + 1.0).log_pdf(
                v[2]
            ),
            lambda s: (real(s), positive(s), real(s)),
        )
        yield (
            "GeneralizedExtremeValue",
            lambda v: laws.GeneralizedExtremeValue(v[0], v[1], v[2]).log_pdf(v[3]),
            lambda s: (0.1 * real(s), 1.0 + positive(s), 0.1 * real(s), 0.3 * real(s)),
        )
        yield (
            "GeneralizedPareto",
            lambda v: laws.GeneralizedPareto(0.0, v[0], v[1]).log_pdf(v[2]),
            lambda s: (1.0 + positive(s), 0.1 * real(s), 0.3 * positive(s)),
        )
        for name in ("Poisson", "Bernoulli", "Geometric"):
            law, top = getattr(laws, name), 2 if name == "Bernoulli" else 9
            for k in range(name == "Geometric", top, 3 if top > 2 else 1):
                yield (
                    f"{name}({k})",
                    lambda v, law=law, k=k: law(v[0]).log_pmf(k),
                    lambda s: (share(s),),
                )
        yield (
            "Binomial",
            lambda v: laws.Binomial(40, v[0]).log_pmf(11),
            lambda s: (share(s),),
        )
        yield (
            "NegativeBinomial",
            lambda v: laws.NegativeBinomial(5, v[0]).log_pmf(11),
            lambda s: (share(s),),
        )

    def test_values_and_gradients(self) -> None:
        """Every law can be recorded, with the bits of its accurate formula."""
        for mode in MODES:
            stream = random.Random(5)
            for name, function, make in self.cases():
                record = recorded(function, len(make(stream)))
                with use_kernels(mode), self.subTest(law=name, mode=mode):
                    for _ in range(25):
                        point = make(stream)
                        self.assertEqual(record(point), function(point))
                        self.assertEqual(
                            record.value_and_gradient(point),
                            reverse_value_and_gradient(function, point),
                        )
                    for derivatives in (False, True):
                        report = record.report(derivatives=derivatives)
                        self.assertEqual(report.refusals, {})
                        self.assertGreater(report.answered, 15)

    def test_parameters_outside_of_their_domain(self) -> None:
        """The checks of the laws are comparisons of the record."""
        record = recorded(lambda v: laws.Normal(v[0], v[1]).log_pdf(0.5), 2)
        self.assertEqual(record((0.0, 2.0)), laws.Normal(0.0, 2.0).log_pdf(0.5))
        for bad in ((0.0, -1.0), (math.inf, 1.0), (0.0, 0.0), (math.nan, 1.0)):
            with self.assertRaises(ValueError):
                record(bad)


def eight_schools(m: Any) -> None:
    """Declare a hierarchical model with non-centred effects."""
    effects = (28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0)
    errors = (15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0)
    mean = m.sample("mean", laws.Normal(0.0, 5.0))
    spread = m.sample("spread", laws.Gamma(2.0, 0.2))
    school = m.sample("s", laws.Normal(mean, spread), shape=8, reparam="noncentered")
    m.observe("effect", ppl.elementwise(laws.Normal, school, errors), effects)


class Samplers(Quiet):
    """The option ``"recorded"`` of everything that needs gradients."""

    def test_the_evaluator(self) -> None:
        """The reverse mode at first, then the record; the same bits all the time."""
        program = ppl.trace(eight_schools)
        stream = random.Random(6)
        reverse = program.gradient_evaluator("reverse")
        for mode in MODES:
            with use_kernels(mode):
                evaluator = program.gradient_evaluator("recorded")
                self.assertEqual(evaluator.method, "recorded")
                for _ in range(40):
                    point = tuple(stream.gauss(0, 1) for _ in range(program.dimension))
                    self.assertEqual(
                        evaluator.value_and_gradient(point),
                        reverse.value_and_gradient(point),
                    )
                self.assertEqual(evaluator.gradient_evaluations, 40)

    def test_draws_of_a_sampler(self) -> None:
        """Not one digit of a chain is different."""
        options: dict[str, Any] = {"draws": 30, "warmup": 30, "chains": 1, "seed": 3}
        found = {}
        for gradient in ("reverse", "recorded"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = ppl.sample(eight_schools, gradient=gradient, **options)
            found[gradient] = result.draws()
            self.assertEqual(result.gradient_method, gradient)
        self.assertEqual(found["recorded"], found["reverse"])

    def test_a_function_that_accepts_floats_only(self) -> None:
        """There is no fallback to finite differences."""
        law = statistics.NormalDist()
        evaluator = GradientEvaluator(lambda x: law.cdf(x[0]), "recorded")
        with self.assertRaises(TypeError):
            evaluator.value_and_gradient((0.5,))


class Objects(Quiet):
    """Copies, threads, and the compiled objects by themselves."""

    def test_copies_begin_without_a_record(self) -> None:
        """The function is copied and not what was written down."""
        record = recorded(rates, (None, 4))
        point = (0.1, (0.0, 50.0, 1.0, 2.0))
        expected = record(*point)
        for other in (copy.copy(record), pickle.loads(pickle.dumps(record))):
            self.assertEqual(other.report().paths, 0)
            self.assertEqual(other(*point), expected)
            self.assertEqual(other.shape, record.shape)

    def test_the_number_of_results(self) -> None:
        """It is the same at every point, also for a function that is not recorded."""
        for refused in (False, True):

            def pair(x: Any, refused: bool = refused) -> list[Any]:
                return [x[0], (abs(int(x[0])) if refused else x[0]) + 1.0]

            record = recorded(pair, 1)
            for x in (1.0, 2.0, 3.0):
                self.assertEqual(record((x,)), (x, x + 1.0))

            def changing(x: Any, refused: bool = refused) -> Any:
                first = float(int(x[0])) if refused else x[0]
                return first if x[0] > 0.0 else (first, 1.0)

            record = recorded(changing, 1)
            self.assertEqual(record((1.0,)), 1.0)
            with self.assertRaisesRegex(RecordingError, "number of results"):
                record((-1.0,))
        with self.assertRaisesRegex(ValueError, "no number"):
            recorded(lambda x: (), 1)((1.0,))

    def test_threads(self) -> None:
        """Threads that record and repeat the same function."""

        def function(x: Any) -> Any:
            total = 0.0 * x[0]
            for k in range(20):
                total = total + (x[0] * k if x[k % 3] > 0.1 * k else x[1] - k)
            return total

        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        sys.setswitchinterval(1e-6)
        stream = random.Random(9)
        where = [tuple(stream.gauss(0, 1) for _ in range(3)) for _ in range(200)]
        expected = [
            (function(p), reverse_value_and_gradient(function, p)) for p in where
        ]
        for mode in ("off", "on"):
            record = recorded(function, 3)

            def work(
                p: tuple[float, ...], record: RecordedFunction = record
            ) -> tuple[Any, Any]:
                return record(p), record.value_and_gradient(p)

            with use_kernels(mode), ThreadPoolExecutor(max_workers=6) as pool:
                self.assertEqual(list(pool.map(work, where)), expected)

    def test_records_with_places_that_are_not_there(self) -> None:
        """The constructor of the compiled module checks every index."""
        module = recording.compiled_module("record")
        if module is None:
            self.skipTest("the compiled kernels are not built")
        from array import array

        codes = module.REPLAYED

        def make(
            operations: list[int], operands: list[int], *called: Any, places: int = 4
        ) -> Any:
            return module.Record(
                *(2, (1.5,), places),
                *(
                    array("i", operations),
                    array("i", operands),
                    array("i", [3]),
                    called,
                ),
            )

        self.enterContext(use_kernels("on"))  # There is no function to compare with.
        good = make([codes["add"], 3, 0, 2, 0], [])
        paths = module.Paths((2,), 1, True, lambda point: None)
        paths.add(good)
        self.assertEqual(paths.run((2.0, 0.0)), 3.5)
        both = module.Paths((-1, 1), 1, True, None)
        both.add(good)
        both.check_at = 9
        self.assertEqual(both(2.0, (0.0,)), 3.5)
        others: list[Any] = [(2.0,), (2.0, 0.0), ((2.0,), (0.0,)), (2, (0.0,))]
        for arguments in (*others, (2.0, (0.0, 1.0)), (2.0, (0,)), (2.0, (0.0,), 1.0)):
            self.assertIs(both(*arguments), False)
        bad: list[Callable[[], Any]] = [
            lambda: make([codes["add"], 4, 0, 1, 0], []),
            lambda: make([codes["add"], 3, -1, 1, 0], []),
            lambda: make([codes["add"], 3, 0, 9, 0], []),
            lambda: make([99, 3, 0, 1, 0], []),
            lambda: make([codes["add"], 3, 0, 1], []),
            lambda: make([codes["function"], 3, 0, 0, 99], []),
            lambda: make([codes["accumulate"], 3, 0, 1, 4], []),
            lambda: make([codes["fsum"], 3, 0, 0, 0], [3, 0, 1]),
            lambda: make([codes["fsum"], 3, 0, 0, 7], [2, 0, 1]),
            lambda: make([codes["fsum"], 3, 0, 0, 0], [2, 0, 5]),
            lambda: make([codes["call"], 3, 0, 0, 0], [1, 0, 0]),
            lambda: make([codes["call"], 3, 0, 0, 0], [1, 0, 0], 5),
            lambda: make([codes["step"], 3, 0, 0, 0], [1, 0, 0], math.sin),
            lambda: make([], [], places=2),
            lambda: module.Paths((2,), 0, True, None),
            lambda: module.Paths((2, -2), 1, True, None),
            lambda: module.Paths((2, 1.0), 1, True, None),
            lambda: module.Paths((2**70,), 1, True, None),
            lambda: module.Paths(2, 1, True, None),
            lambda: module.Paths((1,), 1, True, None).add(good),
            lambda: paths((2.0, 0.0), extra=1),
            lambda: paths.add(3),
        ]
        for k, attempt in enumerate(bad):
            errors = (ValueError, TypeError, OverflowError)
            with self.subTest(case=k), self.assertRaises(errors):
                attempt()


if __name__ == "__main__":
    unittest.main()
