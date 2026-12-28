"""The written loop of the integrator with event detection (ADR-0708)."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from typing import Any

from uncertis.numerics.ode import _event_loop, fixed_step
from uncertis.numerics.ode.fixed_step import (
    EVENT_LOCATIONS,
    ODE_METHODS,
    UnresolvedEventError,
    integrate_fixed_step,
    integrate_to_event,
)

Vector = list[float]
Slope = Callable[[float, Any], Sequence[float]]


def plain_loop(
    rhs: Slope, event: Callable[[float, Any], float], y: Vector, **options: Any
) -> tuple[int, float, Vector, float, Vector]:
    """Follow the formulas step by step, without any care for the time it takes.

    Returns the number of steps and the time and state before and after the event.
    """
    h, start, samples = options["step"], options["start"], options["samples"]
    method, t, g = options["method"], start, event(start, y)
    k1 = list(rhs(t, y))
    for count in range(1, 400):
        after = start + count * h
        if method == "euler":
            new = [a + h * b for a, b in zip(y, k1, strict=True)]
        elif method == "heun":
            k2 = list(rhs(t + h, [a + h * b for a, b in zip(y, k1, strict=True)]))
            both = zip(y, k1, k2, strict=True)
            new = [a + 0.5 * h * (b + c) for a, b, c in both]
        else:
            half = 0.5 * h
            k2 = list(rhs(t + half, [a + half * b for a, b in zip(y, k1, strict=True)]))
            k3 = list(rhs(t + half, [a + half * b for a, b in zip(y, k2, strict=True)]))
            k4 = list(rhs(t + h, [a + h * b for a, b in zip(y, k3, strict=True)]))
            new = [
                a + h / 6.0 * (b + 2.0 * c + 2.0 * d + e)
                for a, b, c, d, e in zip(y, k1, k2, k3, k4, strict=True)
            ]
        g_new = event(after, new)
        if g_new <= 0.0:
            return count, t, y, after, new
        end = list(rhs(after, new))
        seen = [g]
        for j in range(1, samples + 1):
            theta = j / (samples + 1)
            seen.append(
                event(t + theta * h, fixed_step._hermite(theta, h, y, k1, new, end))
            )
        if any(v <= 0.0 for v in seen):
            raise UnresolvedEventError("a dip")
        t, y, k1, g = after, new, end, g_new
    raise RuntimeError("no event")


def problem(stream: random.Random, size: int) -> tuple[Slope, Any, Vector]:
    """Return a linear system, an event function and a start."""
    rates = [[stream.gauss(0.0, 0.3) for _ in range(size)] for _ in range(size)]
    drift = [stream.gauss(0.0, 1.0) for _ in range(size)]
    weights = [stream.gauss(0.0, 1.0) for _ in range(size)]
    level = abs(stream.gauss(0.0, 0.5)) + 0.05
    start = [stream.gauss(0.0, 1.0) for _ in range(size)]

    def rhs(t: float, y: Any) -> Vector:
        return [
            math.fsum([b + 0.1 * t, *(r * v for r, v in zip(row, y, strict=True))])
            for row, b in zip(rates, drift, strict=True)
        ]

    def event(t: float, y: Any) -> float:
        return level + math.fsum(
            w * (v - s) for w, v, s in zip(weights, y, start, strict=True)
        )

    return rhs, event, start


def shared(function: Slope) -> Slope:
    """Return the function with one list for all its results."""
    kept: Vector = []

    def call(t: float, y: Any) -> Vector:
        kept[:] = function(t, y)
        return kept

    return call


class SameResults(unittest.TestCase):
    """The written loop, the formulas, and both ways to write vectors."""

    def test_against_the_formulas(self) -> None:
        """Every method, short and long states, all numbers of samples."""
        stream, found = random.Random(1), 0
        for _ in range(400):
            size = stream.choice((1, 2, 3, 5, 18))
            rhs, event, start = problem(stream, size)
            options = {
                "method": stream.choice(ODE_METHODS),
                "step": stream.choice((0.02, 0.1)),
                "start": stream.choice((0.0, -1.5)),
            }
            samples = stream.choice((0, 1, 3, 9))

            def solve(
                rhs: Slope = rhs,
                start: Vector = start,
                event: Any = event,
                samples: int = samples,
                options: Any = options,
            ) -> fixed_step.EventSolution:
                return integrate_to_event(
                    rhs,
                    start,
                    event,
                    location="step",
                    event_samples=samples,
                    record=True,
                    max_steps=400,
                    **options,
                )

            try:
                expected = plain_loop(rhs, event, start, samples=samples, **options)
            except UnresolvedEventError:
                self.assertRaises(UnresolvedEventError, solve)
                continue
            except RuntimeError:
                continue
            try:
                got = solve()
            except UnresolvedEventError as error:  # the parabola sees more
                self.assertIn("parabola", str(error))
                continue
            found += 1
            count, before, y, after, new = expected
            self.assertEqual((got.steps, got.time, got.state), (count, after, (*new,)))
            self.assertEqual(got.path[-3], (before, tuple(y)))
            self.assertEqual(got.path[-2], (after, tuple(new)))
            slopes = {"euler": 1, "heun": 2, "rk4": 4}[options["method"]]
            self.assertEqual(got.evaluations, count * slopes)
        self.assertGreater(found, 150)

    def test_a_dip_between_the_ends(self) -> None:
        """Both ends lie above zero, and a sample between them does not."""
        for method in ODE_METHODS:
            for samples in (1, 3, 9):
                for rise in (-0.01, 0.0, 0.01):

                    def event(t: float, y: Any, rise: float = rise) -> float:
                        return 40.0 * (t - 0.25) ** 2 + rise * t - 0.01

                    with self.assertRaisesRegex(UnresolvedEventError, "inside the"):
                        integrate_to_event(
                            lambda t, y: (1.0,),
                            (0.0,),
                            event,
                            step=0.1,
                            method=method,
                            event_samples=samples,
                        )

    def test_names_and_lists(self) -> None:
        """A name for every component or a list for every vector: the same bits."""
        stream, events = random.Random(2), 0
        weights = fixed_step._weights
        for _ in range(300):
            size, samples = stream.randint(1, 6), stream.choice((0, 1, 2, 9))
            rhs, event, start = problem(stream, size)
            h, method = stream.choice((0.02, 0.1)), stream.choice(ODE_METHODS)
            places = [weights(j / (samples + 1), h) for j in range(1, samples + 1)]
            answers = []
            for longest in (0, 16):
                run = _event_loop.written_loop(
                    *(method, size, samples, 0.13),
                    *(fixed_step._check_advance, fixed_step._judge_samples),
                    longest=longest,
                )
                path: list[Any] = []
                slope, value = rhs(0.0, start), event(0.0, start)
                try:
                    answer: Any = run(
                        *(rhs, event, 0.0, 0, 0.0),
                        *(start, slope, value, h, 200, places, path),
                    )
                except UnresolvedEventError as error:
                    answer = str(error)
                answers.append(repr((answer, path)))
                events += isinstance(answer, tuple) and answer[2] is not None
            self.assertEqual(answers[0], answers[1])
        self.assertGreater(events, 200)


class FunctionsOfTheUser(unittest.TestCase):
    """What a right-hand side may do."""

    def test_the_same_list_every_time(self) -> None:
        """A list that is written again and again does not change older slopes."""
        stream, found = random.Random(3), 0
        for k in range(90):
            size = 20 if k % 5 == 0 else 1 + k % 4
            rhs, event, start = problem(stream, size)
            for location in EVENT_LOCATIONS:
                options = {
                    "step": 0.05,
                    "method": ODE_METHODS[k % 3],
                    "location": location,
                    "max_steps": 200,
                }
                try:
                    expected = integrate_to_event(rhs, start, event, **options)
                except (RuntimeError, UnresolvedEventError):
                    continue
                got = integrate_to_event(shared(rhs), start, event, **options)
                self.assertEqual(got, expected)
                found += 1
            over = {"step": 0.05, "steps": 30, "method": ODE_METHODS[k % 3]}
            self.assertEqual(
                integrate_fixed_step(shared(rhs), 0.0, start, **over).states,
                integrate_fixed_step(rhs, 0.0, start, **over).states,
            )
        self.assertGreater(found, 60)

    def test_order_four_with_one_list(self) -> None:
        """The error of the oscillator is that of the method, not of the list."""
        for size, method, bound in ((2, "rk4", 1e-9), (2, "heun", 1e-4)):
            kept = [0.0] * size

            def rhs(t: float, y: Any, kept: Vector = kept) -> Vector:
                kept[0], kept[1] = y[1], -y[0]
                return kept

            found = integrate_to_event(
                rhs, (1.0, 0.0), lambda t, y: y[0], step=0.01, method=method
            )
            self.assertLess(abs(found.time - math.pi / 2), bound)

    def test_a_state_that_is_changed(self) -> None:
        """The loop goes on from the state as the functions of the user left it."""
        for size in (2, 20):
            for method in ODE_METHODS:

                def rhs(t: float, y: Any, size: int = size) -> Vector:
                    y[1] = max(y[1], -3.0)  # a parachute that limits the speed
                    return [y[1], -9.81] + [0.0] * (size - 2)

                start = [10.0, 0.0] + [0.0] * (size - 2)
                options = {"step": 0.01, "method": method}
                found = integrate_to_event(
                    rhs, start, lambda t, y: y[0], location="step", **options
                )
                expected = plain_loop(
                    rhs, lambda t, y: y[0], start, start=0.0, samples=3, **options
                )
                self.assertEqual((found.steps, found.time), (expected[0], expected[3]))
                self.assertEqual(found.state, tuple(expected[4]))
                self.assertGreater(found.time, 3.0)


class Refusals(unittest.TestCase):
    """The errors of the loop, with states of both kinds."""

    def test_slopes_of_another_length(self) -> None:
        """At the start, inside of a step and at its end."""
        for size in (2, 20):
            for method in ODE_METHODS:
                for wrong in range(1, 6):
                    calls = [0]

                    def rhs(
                        t: float, y: Any, calls: list[int] = calls, wrong: int = wrong
                    ) -> Vector:
                        calls[0] += 1
                        return [-0.01] * (len(y) + (calls[0] == wrong))

                    with self.assertRaisesRegex(
                        ValueError, rf"has length {size + 1}, expected {size}"
                    ):
                        integrate_to_event(
                            rhs,
                            [1.0] * size,
                            lambda t, y: y[0],
                            step=0.1,
                            method=method,
                        )
                    self.assertEqual(calls[0], wrong)

    def test_numbers_that_are_not_finite(self) -> None:
        """A state, the event function at the end of a step and inside of it."""
        for size in (2, 20):
            start = [1.0] * size

            def steep(t: float, y: Any) -> Vector:
                return [0.0] * (len(y) - 1) + [math.inf if t > 0.25 else 0.0]

            with self.assertRaisesRegex(ValueError, "state is not finite after step 4"):
                integrate_to_event(
                    steep, start, lambda t, y: 1.0, step=0.1, method="euler"
                )
            for bad, name in ((0.3, r"t=0\.3"), (0.35, r"t=0\.35")):

                def event(t: float, y: Any, bad: float = bad) -> float:
                    return math.nan if abs(t - bad) < 1e-9 else 1.0

                with self.assertRaisesRegex(ValueError, "event function .* " + name):
                    integrate_to_event(
                        lambda t, y: [0.0] * len(y), start, event, step=0.1
                    )

    def test_large_components(self) -> None:
        """Their sum overflows, and none of them is infinite."""
        for size in (3, 20):
            found = integrate_to_event(
                lambda t, y: [0.0] * (len(y) - 1) + [-1.0],
                [1.5e308] * (size - 1) + [1.0],
                lambda t, y: y[-1] - 0.55,
                step=0.1,
            )
            self.assertAlmostEqual(found.time, 0.45, places=12)

    def test_no_event_and_no_progress(self) -> None:
        """The end of the steps, and a time that does not change."""
        flat: Any = (lambda t, y: (0.0,), (1.0,), lambda t, y: 1.0)
        with self.assertRaisesRegex(RuntimeError, "no event within 7 steps"):
            integrate_to_event(*flat, step=0.1, max_steps=7)
        with self.assertRaisesRegex(ValueError, "does not advance the time"):
            integrate_to_event(*flat, step=0.1, start=1e18)


if __name__ == "__main__":
    unittest.main()
