"""Taylor integration in compiled code has the bits of the loop in Python (ADR-0714)."""

from __future__ import annotations

import _thread
import math
import random
import signal
import threading
import time
import unittest
from collections.abc import Callable
from functools import partial
from operator import call
from types import FrameType
from typing import Any

from test_kernels import MODULE, bits, needs_kernels

from uncertis.core import kernels
from uncertis.core.kernels import use_kernels
from uncertis.numerics import admath
from uncertis.numerics.ode.taylor_series import TaylorFlow

MODES = ("off", "on", "check")


def random_field(stream: random.Random, n: int, m: int) -> Callable[..., Any]:
    """Return a right-hand side of random terms; its solutions do not run away."""
    picks = []
    for _ in range(n):
        terms = []
        for _ in range(stream.randint(1, 4)):
            kind = stream.choice(("linear", "product", "sine", "root", "ratio", "time"))
            places = [stream.randrange(n) for _ in range(2)]
            terms.append((kind, *places, stream.uniform(-0.7, 0.7)))
        picks.append((terms, stream.randrange(m) if m else None))

    def field(t: Any, x: Any, p: Any = ()) -> list[Any]:
        rates = []
        for i, (terms, parameter) in enumerate(picks):
            total = -0.3 * x[i]
            for kind, a, b, c in terms:
                u, v = x[a], x[b]
                if kind == "linear":
                    total = total + c * u
                elif kind == "product":
                    total = total + c * u * v / (1.0 + u**2 + v**2)
                elif kind == "sine":
                    total = total + c * admath.sin(u - v)
                elif kind == "root":
                    total = total - c / admath.sqrt(1.0 + u * u)
                elif kind == "ratio":
                    total = total + c * admath.exp(-u * u) * v
                else:
                    total = total + c * admath.cos(1.3 * t) + 0.01 * t * t * u
            if parameter is not None:
                total = total * p[parameter] + 0.1 * p[parameter] ** 2
            rates.append(total)
        return rates

    return field


def outcome(work: Callable[[], Any]) -> Any:
    """Return the bits of a result, or the error."""
    try:
        return bits(work())
    except (ArithmeticError, ValueError) as error:
        return type(error), str(error)


def solution(flow: TaylorFlow, *arguments: Any, **options: Any) -> Any:
    """Return everything a solution holds."""
    found = flow.integrate(*arguments, **options)
    return (
        *(found.times, found.coefficients, found.final),
        *(found.derivative, found.parameter_derivative),
    )


@needs_kernels
class OneSolution(unittest.TestCase):
    """``integrate`` with and without the kernels."""

    def test_random_systems(self) -> None:
        """States, polynomials, derivatives and parameters, forward and backward."""
        stream = random.Random(1)
        for case in range(60):
            n, m = stream.randint(1, 3), stream.choice((0, 0, 1, 2))
            order, tolerance = stream.choice(
                ((2, 1e-4), (5, 1e-7), (12, 1e-13), (20, 1e-16), (21, 1e-9))
            )
            flow = TaylorFlow(
                random_field(stream, n, m),
                n,
                parameters=m,
                order=order,
                tolerance=tolerance,
            )
            start = [stream.uniform(-1.5, 1.5) for _ in range(n)]
            options = {
                "start": stream.choice((0.0, 0.7)),
                "parameters": [stream.uniform(0.3, 1.2) for _ in range(m)],
                "derivative": n + m < 4 and stream.random() < 0.5,
                "dense": stream.random() < 0.5,
            }
            if stream.random() < 0.2:
                options["derivative"] = False
                options["tangents"] = [[stream.gauss(0, 1)] for _ in range(n)]
            span = stream.choice((-0.8, 0.3, 1.2))
            found = []
            for mode in MODES:
                with use_kernels(mode):
                    found.append(
                        outcome(partial(solution, flow, start, span, **options))
                    )
            with self.subTest(case=case, n=n, m=m, span=span):
                self.assertEqual(found[1], found[0])
                self.assertEqual(found[2], found[0])

    def test_the_loop_answers(self) -> None:
        """The test above would pass without a compiled loop."""
        flow = TaylorFlow(random_field(random.Random(2), 3, 0), 3)
        with use_kernels("on"):
            flow.integrate([0.1, 0.2, 0.3], 1.0)
            before = kernels.kernel_report().calls["flow"]
            flow.integrate([0.1, 0.2, 0.3], 1.0)
            flow.final_states([[0.1, 0.2, 0.3]] * 5, 1.0)
            after = kernels.kernel_report().calls["flow"]
            self.assertEqual((after[0] - before[0], after[1] - before[1]), (6, 0))

    def test_quantities_that_begin_at_zero(self) -> None:
        """A small quantity is measured by itself and not by the large one beside it."""

        def field(t: Any, x: Any) -> list[Any]:
            return [x[1], -x[0], 1e-9 * x[0] * x[2] + 1e-12, 0.0 * x[0]]

        flow = TaylorFlow(field, 4)
        for start in ([1e6, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 1e-300, 0, 1]):
            found = []
            for mode in MODES:
                with use_kernels(mode):
                    found.append(outcome(partial(solution, flow, start, 5.0)))
            self.assertEqual(found[1:], found[:1] * 2)

    def test_errors_are_those_of_python(self) -> None:
        """A singularity, bad input, and a number of another type."""
        flow = TaylorFlow(lambda t, x: [x[0] * x[0]], 1)
        root = TaylorFlow(lambda t, x: [admath.sqrt(x[0]) / t], 1)
        cases: list[Callable[[], Any]] = [
            lambda: flow.integrate([1.0], 2.0),
            lambda: flow.integrate([1.0], math.inf),
            lambda: flow.integrate([1.0, 2.0], 1.0),
            lambda: flow.integrate([math.nan], 1.0),
            lambda: flow.integrate([1e200], 1.0),
            lambda: root.integrate([1.0], 1.0),
            lambda: root.integrate([-1.0], 1.0, start=0.5),
            lambda: flow.final_states([[0.1], [1.0], [0.2]], 2.0),
        ]
        for case in cases:
            found = []
            for mode in MODES:
                with use_kernels(mode):
                    found.append(outcome(case))
            self.assertIsInstance(found[0][0], type)
            self.assertEqual(found[1:], found[:1] * 2)
        for mode in MODES:
            with use_kernels(mode):
                nothing = flow.integrate([0.5], 0.0)
                self.assertEqual((nothing.times, nothing.final), ((0.0,), (0.5,)))
                self.assertEqual(
                    flow.integrate([1], 0.25).final, flow.integrate([1.0], 0.25).final
                )


@needs_kernels
class ManySolutions(unittest.TestCase):
    """``final_states`` against ``integrate`` for every start."""

    def test_every_number_of_starts(self) -> None:
        """Lanes without work, and lanes that go on with the next start."""
        stream = random.Random(3)
        for case in range(25):
            n, m = stream.randint(1, 3), stream.choice((0, 1, 2))
            flow = TaylorFlow(random_field(stream, n, m), n, parameters=m, order=14)
            count = (0, 1, 2, 3, 4, 5, 7, 8, 9, 21)[case % 10]
            starts = [[stream.uniform(-2, 2) for _ in range(n)] for _ in range(count)]
            own = m > 0 and stream.random() < 0.6
            rows = [[stream.uniform(0.3, 1.2) for _ in range(m)] for _ in range(count)]
            if not own:
                rows = [[0.7] * m for _ in range(count)]
            parameters: Any = rows if own else [0.7] * m
            span = stream.choice((-1.5, 2.5))
            with use_kernels("off"):
                expected = tuple(
                    flow.integrate(s, span, start=0.2, parameters=p, dense=False).final
                    for s, p in zip(starts, rows, strict=True)
                )
            for mode in MODES:
                for workers in (1, 3):
                    with use_kernels(mode), self.subTest(case=case, mode=mode):
                        found = flow.final_states(
                            starts,
                            span,
                            start=0.2,
                            parameters=parameters,
                            workers=workers,
                        )
                        self.assertEqual(bits(found), bits(expected))

    def test_starts_that_python_integrates(self) -> None:
        """A start that the loop refuses does not disturb the others."""
        # abs has no Taylor series at zero, and the solution 0 stays there.
        flow = TaylorFlow(lambda t, x: [admath.fabs(x[0]) * 0.5 + 0.0 * t], 1)
        starts = [[0.1 * k] for k in range(1, 12)]
        with use_kernels("on"):
            alone = tuple(flow.integrate(s, 1.0).final for s in starts)
            self.assertEqual(flow.final_states(starts, 1.0), alone)
            with self.assertRaises(ValueError):
                flow.final_states([*starts, [0.0]], 1.0)

    def test_arguments(self) -> None:
        """Shapes and numbers are checked before anything runs."""
        flow = TaylorFlow(lambda t, x, p: [p[0] * x[0]], 1, parameters=1)
        with self.assertRaisesRegex(ValueError, "one row for each start"):
            flow.final_states([[1.0], [2.0]], 1.0, parameters=[[1.0]])
        with self.assertRaisesRegex(ValueError, "wrong length"):
            flow.final_states([[1.0], [2.0, 3.0]], 1.0, parameters=[1.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            flow.final_states([[1.0], [math.inf]], 1.0, parameters=[1.0])
        with self.assertRaises(ValueError):
            flow.final_states([[1.0]], 1.0, parameters=[1.0], workers=0)
        self.assertEqual(flow.final_states([], 1.0, parameters=[1.0]), ())


class StopError(BaseException):
    """What the handler raises."""


def stop(number: int, frame: FrameType | None) -> None:
    """Handle a signal."""
    raise StopError


@needs_kernels
@unittest.skipUnless(
    threading.current_thread() is threading.main_thread(),
    "signals need the main thread",
)
class Interrupts(unittest.TestCase):
    """The loops end when the user wants to stop."""

    def test_a_pending_signal(self) -> None:
        """The error of the handler comes out of the loop."""
        self.addCleanup(MODULE.look_after, MODULE.look_after(1.0))
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        signal.signal(signal.SIGINT, stop)
        flow = TaylorFlow(random_field(random.Random(4), 2, 0), 2)
        starts = [[0.1, 0.2]] * 6
        with use_kernels("on"):
            often = bits(flow.final_states(starts, 3.0))
            MODULE.look_after(1e9)
            self.assertEqual(bits(flow.final_states(starts, 3.0)), often)
            MODULE.look_after(1.0)
            for work in (
                partial(flow.integrate, starts[0], 3.0),
                partial(flow.final_states, starts, 3.0),
            ):
                ended: list[int] = []
                series = flow._plain.compiled
                quick: Any = (
                    partial(series.flow, starts[0], ((),), 0.0, 3.0, 2, 0, 20)
                    if work.func == flow.integrate
                    else partial(series.flows, starts, ((),), 0.0, 3.0, 2, 0, 20)
                )
                more = (
                    (1e-16, 100, False) if work.func == flow.integrate else (1e-16, 100)
                )
                steps = [
                    partial(_thread.interrupt_main),
                    partial(quick, *more),
                    partial(ended.append, 1),
                ]
                in_turn: Any = call
                with self.assertRaises(StopError):
                    list(map(in_turn, steps))
                    time.sleep(0.0)
                self.assertEqual(ended, [])


if __name__ == "__main__":
    unittest.main()
