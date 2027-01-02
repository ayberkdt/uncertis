"""Recorded programs, Taylor series and enclosures in compiled loops (ADR-0701).

The reference is always the Python path. The tests are skipped without the compiled
module; ``tests/test_kernels.py`` says how to build it.
"""

from __future__ import annotations

import copy
import math
import pickle
import random
import unittest
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from program_helpers import SPECIAL, outcome, random_function

from uncertis.core import kernels
from uncertis.core.kernels import KernelMismatchError, use_kernels
from uncertis.numerics import admath
from uncertis.numerics.autodiff._straight import (
    PATIENCE_COMPILED,
    by_list,
    compiled_program,
)
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.autodiff.recurrences import SolutionSeries
from uncertis.numerics.verified import Interval, compiled_enclosure
from uncertis.numerics.verified.compiled import _by_class, _in_a_loop

needs_kernels = unittest.skipIf(
    kernels.compiled_module("wrap") is None, "the compiled kernels are not built"
)
#: For tests that count on all functions. A module that MinGW has built for Windows has
#: exp, sin and the like from its own library, and they are left to Python (ADR-0717).
needs_functions = unittest.skipIf(
    kernels._layer.different, "the functions of this module differ from those of Python"
)


def same(value: Any) -> Any:
    """Return a constant as it is."""
    return value


def long_program(rounds: int) -> Program:
    """Return a program of 9 operations a round; its values stay between bounds."""

    def turned(x: Sequence[Any]) -> list[Any]:
        a, b = x[0], x[1]
        for _ in range(rounds):
            a, b = admath.sin(a * x[2] + b), admath.cos(a) - b / (3.0 + a * a)
        return [a, b]

    return trace_program(turned, 3)


def pairs(call: Callable[[], Any]) -> Any:
    """Return the bits of pairs of bounds, or the error with its text."""
    try:
        return [(a.hex(), b.hex()) for a, b in call()]
    except (ArithmeticError, ValueError, TypeError) as error:
        return type(error).__name__, str(error)


@needs_kernels
class Programs(unittest.TestCase):
    """The loop over recorded operations on floats."""

    def run_of(self, program: Program) -> tuple[Any, Any]:
        """Return the compiled loop of a program and its reference."""
        tape, places = program._compiled()
        run = compiled_program(tape, places, same, program.dimension)
        return run, partial(by_list, tape, places, same)

    @needs_functions
    def test_random_programs(self) -> None:
        """The loop returns the same bits and types, or it steps aside."""
        stream = random.Random(3)
        answered = aside = left = 0
        while answered < 4_000:
            try:
                program = trace_program(
                    random_function(stream, stream.randrange(4, 40)), 3
                )
            except ZeroDivisionError:
                continue
            run, reference = self.run_of(program)
            if run is None:
                left += 1
                continue
            for _ in range(20):
                point = [
                    stream.choice(SPECIAL)
                    if stream.random() < 0.1
                    else stream.uniform(-3.0, 3.0)
                    for _ in range(3)
                ]
                with use_kernels("on"):
                    found = run(point)
                if found is None:
                    aside += 1
                    continue
                answered += 1
                self.assertEqual(
                    outcome(lambda f=found: f), outcome(partial(reference, point))
                )
                with use_kernels("check"):
                    self.assertEqual(
                        outcome(partial(run, tuple(point))), outcome(lambda f=found: f)
                    )
        self.assertGreater(aside, 100)
        self.assertLess(left, 60)

    def test_long_programs(self) -> None:
        """More values than fit into the small array of the loop."""
        for rounds in (13, 14, 15, 28, 29, 30, 100):
            program = long_program(rounds)
            run, reference = self.run_of(program)
            point = [0.3, -0.2, 1.1]
            for mode in ("on", "check"):
                with self.subTest(rounds=rounds, mode=mode), use_kernels(mode):
                    found = run(point)
                    self.assertIsNotNone(found)
                    self.assertEqual(
                        outcome(lambda f=found: f), outcome(partial(reference, point))
                    )
        self.assertGreater(len(program._compiled()[0]), 800)

    def test_derivatives(self) -> None:
        """Signs and polygamma functions of Jacobian matrices."""
        stream, answered = random.Random(4), 0
        for _ in range(80):
            try:
                program = trace_program(random_function(stream, 12), 3).jacobian()
            except ZeroDivisionError:
                continue
            run, reference = self.run_of(program)
            for _ in range(8 if run is not None else 0):
                point = [stream.uniform(0.1, 2.0) for _ in range(3)]
                with use_kernels("on"):
                    found = run(point)
                if found is not None:
                    answered += 1
                    self.assertEqual(
                        outcome(lambda f=found: f), outcome(partial(reference, point))
                    )
        self.assertGreater(answered, 300)

    def test_what_the_loop_leaves_to_python(self) -> None:
        """Other numbers, wrong lengths and operations that raise an error."""
        program = trace_program(lambda x: 1.0 / x[0] + admath.log(x[1]), 2)
        run, _ = self.run_of(program)
        with use_kernels("on"):
            self.assertIsNotNone(run([1.0, 2.0]))
            for point in (
                [0.0, 1.0],
                [1.0, -1.0],
                [1, 2.0],
                [1.0],
                [1.0, 2.0, 3.0],
                [],
            ):
                self.assertIsNone(run(point), point)
            self.assertIsNone(run(iter([1.0, 2.0])))
        with use_kernels("off"):
            self.assertIsNone(run([1.0, 2.0]))
        with self.assertRaises(TypeError):
            run([1.0, 2.0], [3.0])

    def test_the_program_uses_the_loop_after_some_evaluations(self) -> None:
        """Results, types and errors do not change when the loop takes over."""
        with use_kernels("on"):
            program = trace_program(lambda x: x[0] * admath.sin(x[1]) / x[2], 3)
            first = program.evaluate([0.5, 0.25, 3.0])
            for _ in range(PATIENCE_COMPILED - 1):
                program.evaluate([0.5, 0.25, 3.0])
            self.assertIsNone(program._straight.compiled)
            self.assertEqual(program.evaluate([0.5, 0.25, 3.0]), first)
            self.assertIsNotNone(program._straight.compiled)
            self.assertEqual(program.evaluate((0.5, 0.25, 3.0)), first)
            with self.assertRaises(ZeroDivisionError):
                program.evaluate([0.5, 0.25, 0.0])
            self.assertIs(type(program.evaluate([2, 0, 1])[0]), float)
            with self.assertRaises(ValueError):
                program.evaluate([0.5, 0.25])
            for again in (copy.copy(program), pickle.loads(pickle.dumps(program))):
                self.assertEqual(again.evaluate([0.5, 0.25, 3.0]), first)

    def test_a_loop_that_differs_is_found(self) -> None:
        """The checked mode compares with the list of operations."""
        module = kernels.compiled_module("program")
        assert module is not None
        run = module.Program(
            numbers=[0.0, 0.0],
            steps=[(module.OPERATIONS["neg"], 1, 0, 0, 0, 0, 0, 0.0)],
            inputs=[0],
            outputs=[1],
            constants=(None,),
            called=(),
            reference=lambda point: (point[0],),
        )
        with use_kernels("on"):
            self.assertEqual(run([1.0]), (-1.0,))
        with use_kernels("check"), self.assertRaises(KernelMismatchError):
            run([1.0])


def pendulum(x: Sequence[Any]) -> list[Any]:
    """Return the slopes of a damped pendulum with a parameter."""
    return [x[1], -admath.sin(x[0]) - x[2] * x[1]]


def three_bodies(x: Sequence[Any]) -> list[Any]:
    """Return the slopes of a small body near two large ones, with powers."""
    a = ((x[0] + 0.1) ** 2 + x[1] ** 2) ** -1.5
    b = ((x[0] - 0.9) ** 2 + x[1] ** 2) ** -1.5
    return [
        x[2],
        x[3],
        2.0 * x[3] + x[0] - 0.9 * (x[0] + 0.1) * a - 0.1 * (x[0] - 0.9) * b,
        -2.0 * x[2] + x[1] - 0.9 * x[1] * a - 0.1 * x[1] * b,
    ]


def every_function(x: Sequence[Any]) -> list[Any]:
    """Return slopes with every operation that has a recurrence."""
    u, v, w = x[0], x[1], x[2]
    s = admath.exp(-u) + admath.log(2.0 + v * v) + admath.sqrt(1.5 + admath.cos(w))
    t = admath.tanh(u) + admath.atan(v) + admath.atan2(u + 3.0, w + 3.0)
    r = admath.erf(w) + admath.sinh(0.1 * u) + admath.asin(0.1 * v) + abs(u + 9.0)
    return [
        s / (4.0 + t),
        t * 0.25 - u,
        (r - w) / 3.0 + (5.0 + v) ** 0.5 - 7.0 / (8.0 + u),
    ]


@needs_kernels
class Series(unittest.TestCase):
    """The recurrences of Taylor coefficients."""

    CASES = (
        (pendulum, 3, (0, 1)),
        (three_bodies, 4, (0, 1, 2, 3)),
        (every_function, 3, (0, 1, 2)),
        (lambda x: [2.0, x[0], 0.0], 3, (0, 1, 2)),
        (lambda x: [x[1] * x[1], 3], 2, (0, 1)),
        (lambda x: [abs(x[0]) * x[1], -x[0] / x[1]], 2, (0, 1)),
    )

    def test_all_orders(self) -> None:
        """Every coefficient has the same bits as in Python."""
        stream = random.Random(9)
        for k, (field, dimension, states) in enumerate(self.CASES):
            program = trace_program(field, dimension)
            for order in (0, 1, 2, 3, 7, 8, 9, 20, 41):
                values = [stream.uniform(0.2, 1.5) for _ in range(dimension)]
                found = {}
                for mode in ("off", "on", "check"):
                    series = SolutionSeries(program, states=states)
                    with use_kernels(mode):
                        found[mode] = [
                            [float(c).hex() for c in s]
                            for s in series.expand(values, order)
                        ]
                with self.subTest(case=k, order=order):
                    self.assertEqual(found["on"], found["off"])
                    self.assertEqual(found["check"], found["off"])

    @needs_functions
    def test_the_loop_answers(self) -> None:
        """The test above would pass without a compiled loop."""
        with use_kernels("on"):
            before = kernels.kernel_report().calls["series"][0]
            for field, dimension, states in self.CASES[:3]:
                program = trace_program(field, dimension)
                SolutionSeries(program, states=states).expand([0.5] * dimension, 12)
            self.assertEqual(kernels.kernel_report().calls["series"][0] - before, 3)

    def test_what_stays_in_python(self) -> None:
        """Integers, the time as an input, errors, and numbers beyond the range."""
        program = trace_program(pendulum, 3)
        series = SolutionSeries(program, states=(0, 1))
        with use_kernels("on"):
            by_float = series.expand([1.0, 2.0, 3.0], 6)
            for a, b in zip(series.expand([1, 2, 3], 6), by_float, strict=True):
                self.assertEqual(list(map(float, a)), b)
        clock = trace_program(lambda x: [x[0] * x[1]], 2)
        timed = SolutionSeries(clock, states=(0,), time=1)
        off = timed.expand([1.0, 0.5], 6)
        with use_kernels("off"):
            self.assertEqual(timed.expand([1.0, 0.5], 6), off)
        inverse = SolutionSeries(trace_program(lambda x: [1.0 / x[0]], 1), states=(0,))
        for mode in ("on", "off"):
            with use_kernels(mode), self.assertRaises(ZeroDivisionError):
                inverse.expand([0.0], 4)
        square = SolutionSeries(trace_program(lambda x: [x[0] * x[0]], 1), states=(0,))
        results = []
        for mode in ("on", "off"):
            with use_kernels(mode):
                results.append(repr(square.expand([1e200], 5)))
        self.assertEqual(*results)


@needs_kernels
class Boxes(unittest.TestCase):
    """The loop over operations on intervals."""

    def test_random_programs(self) -> None:
        """The loop encloses with the same bounds as the class, or steps aside."""
        stream = random.Random(6)
        answered = aside = 0
        while answered < 2_000:
            try:
                program = trace_program(
                    random_function(stream, stream.randrange(4, 25)), 3
                )
            except ZeroDivisionError:
                continue
            if any(
                name in ("lgamma", "polygamma") for name, _, _ in program._compiled()[0]
            ):
                continue  # These functions have no enclosure.
            run = _in_a_loop(program)
            assert run is not None
            for _ in range(12):
                box = []
                for _ in range(3):
                    a = stream.uniform(-2.0, 2.0)
                    wide = stream.choice((0.0, 1e-9, 0.1, 1.0, math.inf))
                    box.append((0.0 if stream.random() < 0.05 else a, a + wide))
                    if box[-1][0] > box[-1][1]:
                        box[-1] = box[-1][::-1]
                with use_kernels("on"):
                    found = run(box)
                if found is None:
                    aside += 1
                    continue
                answered += 1
                with use_kernels("off"):
                    expected = pairs(partial(_by_class, program, box))
                self.assertEqual(pairs(lambda f=found: f), expected)
                with use_kernels("check"):
                    self.assertEqual(pairs(partial(run, tuple(box))), expected)
        self.assertGreater(aside, 50)

    def test_long_programs(self) -> None:
        """More intervals than fit into the small array of the loop."""
        for rounds in (13, 14, 15, 100):
            program = long_program(rounds)
            run = _in_a_loop(program)
            assert run is not None
            box = [(0.3, 0.3 + 1e-12), (-0.2, -0.2), (1.1, 1.1 + 1e-12)]
            with self.subTest(rounds=rounds), use_kernels("on"):
                found = run(box)
                self.assertIsNotNone(found)
                with use_kernels("off"):
                    expected = pairs(partial(_by_class, program, box))
                self.assertEqual(pairs(lambda f=found: f), expected)

    def test_errors_come_from_the_class(self) -> None:
        """A divisor with zero and a logarithm of a negative number."""
        formula = compiled_enclosure(lambda x: [1.0 / x[0] + admath.log(x[1])], 2)
        fine = [Interval(1.0, 2.0), Interval(1.0, 2.0)]
        for _ in range(20):
            value = formula(fine)
        self.assertEqual(value, formula.__reduce__()[0](formula._program)(fine))
        with self.assertRaises(ZeroDivisionError):
            formula([Interval(-1.0, 2.0), Interval(1.0, 2.0)])
        with self.assertRaises(ValueError):
            formula([Interval(1.0, 2.0), Interval(-2.0, -1.0)])
        with self.assertRaises(ValueError):
            formula([Interval(1.0, 2.0)])
        self.assertEqual(pickle.loads(pickle.dumps(formula))(fine), value)


if __name__ == "__main__":
    unittest.main()
