"""Stiff equations, constraints, events and derivatives by the method of Radau."""

from __future__ import annotations

import itertools
import math
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.numerics import (
    StiffEvent,
    admath,
    consistent_start,
    integrate_stiff,
)
from uncertis.numerics.ode import _radau
from uncertis.numerics.ode._elimination import PivotedFactor, SingularMatrixError
from uncertis.numerics.ode._implicit_system import ImplicitSystem, OutsideError


def robertson(t: Any, y: Any, k: Any = (0.04, 1e4, 3e7)) -> list[Any]:
    """Return a reaction with three speeds."""
    one, two, three = k[0] * y[0], k[1] * y[1] * y[2], k[2] * y[1] * y[1]
    return [two - one, one - two - three, three]


def pendulum(t: Any, y: Any) -> list[Any]:
    """Return a pendulum with the force in its rod as an unknown."""
    x, z, u, v, force = y
    balance = u * u + v * v - force * (x * x + z * z) - 9.81 * z
    return [u, v, -force * x, -force * z - 9.81, balance]


class MethodTests(unittest.TestCase):
    """Coefficients, elimination and accuracy."""

    def test_coefficients(self) -> None:
        """The nodes integrate polynomials up to the degree four exactly."""
        nodes = _radau.NODES
        whole = _radau._inverse(_radau._INVERSE)
        for power in range(5):
            total = math.fsum(
                w * c**power for w, c in zip(whole[2], nodes, strict=True)
            )
            self.assertAlmostEqual(total, 1.0 / (power + 1), places=15)
        # The estimate vanishes for solutions up to the degree three.
        for power in range(3):
            change = [c ** (power + 1) / (power + 1) for c in nodes]
            estimate = (1.0 if power == 0 else 0.0) + math.fsum(
                w * z for w, z in zip(_radau._WEIGHTS, change, strict=True)
            )
            self.assertAlmostEqual(estimate, 0.0, places=14)

    def test_elimination(self) -> None:
        """Real and complex matrices with exchanges of rows."""
        rows = [{1: 2.0, 2: 1.0}, {0: 1e-9, 1: 1.0}, {0: 3.0, 3: 1.0}, {2: 1.0, 3: 5.0}]
        for turn in (1.0, 1.0 + 2.0j):
            table = [{j: turn * v for j, v in row.items()} for row in rows]
            wanted = [1.0, -2.0, 3.0, 0.5]
            right = [sum(v * wanted[j] for j, v in row.items()) for row in table]
            for a, b in zip(PivotedFactor(table).solve(right), wanted, strict=True):
                self.assertAlmostEqual(abs(a - b), 0.0, places=14)
        with self.assertRaises(SingularMatrixError):
            PivotedFactor([{0: 1.0, 1: 2.0}, {0: 2.0, 1: 4.0}])

    def test_a_fast_part_costs_nothing(self) -> None:
        """The number of steps does not grow with the speed of a fast process."""
        steps = []
        for speed in (1e2, 1e5, 1e8):
            found = integrate_stiff(
                lambda t, y, s=speed: [-s * (y[0] - admath.cos(t)) - admath.sin(t)],
                (1.0,),
                (0.0, 10.0),
                relative=1e-8,
                absolute=1e-8,
            )
            steps.append(len(found.times))
            self.assertAlmostEqual(found.final[0], math.cos(10.0), delta=1e-7)
        self.assertEqual(max(steps), steps[0])
        self.assertLess(steps[0], 200)

    def test_reaction(self) -> None:
        """The reaction of Robertson at the time 40."""
        exact = (0.7158270687194, 9.185534764554e-6, 0.2841637457458)
        for tolerance in (1e-5, 1e-8):
            found = integrate_stiff(
                robertson,
                (1.0, 0.0, 0.0),
                (0.0, 40.0),
                relative=tolerance,
                absolute=1e-6 * tolerance,
            )
            for a, b in zip(found.final, exact, strict=True):
                self.assertAlmostEqual(a / b, 1.0, delta=tolerance)
            self.assertLess(found.evaluations, 1800)
            self.assertAlmostEqual(math.fsum(found.final), 1.0, places=14)

    def test_between_the_steps(self) -> None:
        """The polynomial meets the ends, and stops are ends."""
        found = integrate_stiff(
            lambda t, y: [y[1], -y[0]],
            (0.0, 1.0),
            (0.0, 6.0),
            stops=(1.0, 2.5),
            relative=1e-10,
        )
        self.assertIn(1.0, found.times)
        self.assertIn(2.5, found.times)
        for time, state in zip(found.times, found.states, strict=True):
            self.assertAlmostEqual(found.at(time)[0], state[0], places=13)
            self.assertAlmostEqual(state[0], math.sin(time), places=9)
        for k in range(60):
            self.assertAlmostEqual(found.at(0.1 * k)[0], math.sin(0.1 * k), places=6)
        with self.assertRaises(ValueError):
            found.at(6.5)

    def test_backwards(self) -> None:
        """The end may be earlier than the begin."""
        found = integrate_stiff(lambda t, y: [y[0]], (1.0,), (2.0, 0.0))
        self.assertAlmostEqual(found.final[0], math.exp(-2.0), places=8)
        self.assertAlmostEqual(found.at(1.0)[0], math.exp(-1.0), places=6)

    def test_derivatives_of_the_right_side(self) -> None:
        """Exact derivatives, differences and those of the user give the same."""

        def plain(t: float, y: Sequence[float]) -> list[float]:
            """Return values without support of dual numbers."""
            return [-50.0 * (float(y[0]) - math.cos(t)), float(y[0]) - float(y[1])]

        def exact(t: Any, y: Any) -> list[Any]:
            """Return the same with dual numbers."""
            return [-50.0 * (y[0] - admath.cos(t)), y[0] - y[1]]

        one = integrate_stiff(exact, (0.0, 0.0), (0.0, 3.0))
        two = integrate_stiff(plain, (0.0, 0.0), (0.0, 3.0))
        three = integrate_stiff(
            plain,
            (0.0, 0.0),
            (0.0, 3.0),
            jacobian=lambda t, y: [[-50.0, 0.0], [1.0, -1.0]],
        )
        self.assertTrue(one.exact_jacobian)
        self.assertFalse(two.exact_jacobian)
        for a, b, c in zip(one.final, two.final, three.final, strict=True):
            self.assertAlmostEqual(a, b, places=8)
            self.assertAlmostEqual(a, c, places=8)

    def test_many_unknowns(self) -> None:
        """Heat along a rod: few derivatives, and the decay of the discrete rod."""
        cells = 150

        def heat(t: Any, y: Any) -> list[Any]:
            """Return the flow of heat between neighbours."""
            row = (0.0, *y, 0.0)
            return [
                (cells + 1) ** 2 * (a - 2.0 * b + c)
                for a, b, c in zip(row, row[1:], row[2:], strict=False)
            ]

        angle = math.pi / (cells + 1)
        start = [math.sin(angle * (k + 1)) for k in range(cells)]
        found = integrate_stiff(heat, start, (0.0, 0.1), absolute=1e-10)
        rate = (2 * (cells + 1) * math.sin(angle / 2)) ** 2
        for a, b in zip(found.final, start, strict=True):
            self.assertAlmostEqual(a, b * math.exp(-0.1 * rate), delta=2e-9)
        self.assertLess(found.jacobians, 5)

    def test_accuracy_near_rounding(self) -> None:
        """A small voltage beside large ones: rounding does not stop the steps."""

        def current(u: Any) -> Any:
            """Return the current of a transistor."""
            return 1e-6 * (admath.exp(u / 0.026) - 1.0)

        def amplifier(t: Any, y: Any) -> list[Any]:
            """Return a circuit with two transistors."""
            one, two, big = current(y[1] - y[2]), current(y[4] - y[5]), 9000.0
            return [
                (y[0] - 0.1 * admath.sin(200.0 * math.pi * t)) / 1000.0,
                (2.0 * y[1] - 6.0) / big + 0.01 * one,
                y[2] / big - one,
                (y[3] - 6.0) / big + 0.99 * one,
                (2.0 * y[4] - 6.0) / big + 0.01 * two,
                y[5] / big - two,
                (y[6] - 6.0) / big + 0.99 * two,
                y[7] / big,
            ]

        mass = [[0.0] * 8 for _ in range(8)]
        for i, k, size in ((0, 1, 1e-6), (3, 4, 3e-6), (6, 7, 5e-6)):
            mass[i][i] = mass[k][k] = -size
            mass[i][k] = mass[k][i] = size
        mass[2][2], mass[5][5] = -2e-6, -4e-6
        guess = (0.0, 3.0, 3.0, 6.0, 3.0, 3.0, 6.0, 0.0)
        start = consistent_start(amplifier, guess, mass)
        one, two = (
            integrate_stiff(
                amplifier, start, (0.0, 0.02), mass=mass, relative=r, absolute=1e-3 * r
            ).final
            for r in (1e-10, 1e-7)
        )
        for a, b in zip(one, two, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-7)

    def test_end_of_a_solution(self) -> None:
        """A solution that ends early gives an error with the time."""
        with self.assertRaisesRegex(ArithmeticError, "at the time (0.99999|1.00000)"):
            integrate_stiff(lambda t, y: [y[0] * y[0]], (1.0,), (0.0, 2.0))
        with self.assertRaisesRegex(ArithmeticError, "not reached in 5 steps"):
            integrate_stiff(robertson, (1.0, 0.0, 0.0), (0.0, 40.0), max_steps=5)

    def test_values_at_the_end_of_the_range(self) -> None:
        """Infinite values are refused, large ones with an infinite sum are not."""
        for values, fine in (
            ((math.inf, 1.0), False),
            ((math.inf, -math.inf), False),
            ((math.nan, 1.0), False),
            ((1.5e308, 1.5e308), True),
            ((-0.0, 1e-320), True),
        ):
            system = ImplicitSystem(
                lambda t, y, v=values: v, 2, None, None, None, (1.0, 1.0)
            )
            with self.subTest(values=values):
                if fine:
                    self.assertEqual(system.value(0.0, (0.0, 0.0)), list(values))
                else:
                    with self.assertRaises(OutsideError):
                        system.value(0.0, (0.0, 0.0))

    def test_wrong_arguments(self) -> None:
        """Wrong numbers are refused before anything is computed."""
        for words, changes in (
            ("different", {"span": (1.0, 1.0)}),
            ("relative", {"relative": 1e-20}),
            ("absolute", {"absolute": 0.0}),
            ("absolute needs", {"absolute": (1e-9, 1e-9)}),
            ("stops", {"stops": (2.0,)}),
            ("mass", {"mass": (1.0, 1.0)}),
            ("initial_derivatives", {"parameters": (1.0,), "initial_derivatives": ()}),
            ("at least one", {"initial": ()}),
        ):
            given: dict[str, Any] = {"initial": (1.0,), "span": (0.0, 1.0), **changes}
            with self.assertRaisesRegex(ValueError, words):
                integrate_stiff(lambda t, y, *p: [-y[0]], **given)
        with self.assertRaisesRegex(TypeError, "2 values for 1 unknowns"):
            integrate_stiff(lambda t, y: [y[0], y[0]], (1.0,), (0.0, 1.0))


class ConstraintTests(unittest.TestCase):
    """Equations with a singular matrix in front of the derivative."""

    def test_sum_as_a_constraint(self) -> None:
        """The third substance follows from the sum."""
        one = integrate_stiff(robertson, (1.0, 0.0, 0.0), (0.0, 1e4), absolute=1e-14)
        two = integrate_stiff(
            lambda t, y: [*robertson(t, y)[:2], y[0] + y[1] + y[2] - 1.0],
            (1.0, 0.0, 0.0),
            (0.0, 1e4),
            mass=(1.0, 1.0, 0.0),
            absolute=1e-14,
        )
        for a, b in zip(one.final, two.final, strict=True):
            self.assertAlmostEqual(a / b, 1.0, places=7)

    def test_pendulum(self) -> None:
        """The force in the rod keeps the length and the energy."""
        mass = (1.0, 1.0, 1.0, 1.0, 0.0)
        start = consistent_start(pendulum, (0.6, -0.8, 0.0, 0.0, 50.0), mass)
        self.assertEqual(start[:4], (0.6, -0.8, 0.0, 0.0))
        self.assertAlmostEqual(start[4], 0.8 * 9.81, places=13)
        found = integrate_stiff(pendulum, start, (0.0, 3.0), mass=mass, relative=1e-10)
        for x, z, u, v, force in found.states:
            self.assertAlmostEqual(math.hypot(x, z), 1.0, places=8)
            energy = 0.5 * (u * u + v * v) + 9.81 * z
            self.assertAlmostEqual(energy, -0.8 * 9.81, places=7)
            self.assertAlmostEqual(force, u * u + v * v - 9.81 * z, places=6)

    def test_full_matrix(self) -> None:
        """A matrix with rank two among three coupled unknowns."""
        # The sums a = x + y and b = y + z fall, and x + y + z = sin t.
        mass = [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 2.0, 1.0]]

        def mixed(t: Any, v: Any) -> list[Any]:
            """Return the equations; the third minus both others is the constraint."""
            x, y, z = v
            one, two = -(x + y), -100.0 * (y + z)
            return [one, two, one + two + x + y + z - admath.sin(t)]

        start = consistent_start(mixed, (1.0, 0.0, 0.5), mass)
        self.assertAlmostEqual(math.fsum(start), 0.0, places=14)
        self.assertAlmostEqual(start[0] + start[1], 1.0, places=14)
        self.assertAlmostEqual(start[1] + start[2], 0.5, places=14)
        found = integrate_stiff(mixed, start, (0.0, 2.0), mass=mass, relative=1e-9)
        x, y, z = found.final
        self.assertAlmostEqual(x + y, math.exp(-2.0), places=8)
        self.assertAlmostEqual(y + z, 0.0, places=8)
        self.assertAlmostEqual(x + y + z, math.sin(2.0), places=9)

    def test_refusals(self) -> None:
        """Higher index and wrong initial values are refused."""
        mass = (1.0, 1.0, 1.0, 1.0, 0.0)
        for left in (
            lambda y: y[0] * y[0] + y[1] * y[1] - 1.0,
            lambda y: y[0] * y[2] + y[1] * y[3],
        ):
            with self.assertRaisesRegex(ValueError, "index is higher than one"):
                integrate_stiff(
                    lambda t, y, c=left: [*pendulum(t, y)[:4], c(y)],
                    (1.0, 0.0, 0.0, 0.0, 0.0),
                    (0.0, 1.0),
                    mass=mass,
                )
        with self.assertRaisesRegex(ValueError, "consistent_start"):
            integrate_stiff(pendulum, (1.0, 0.0, 0.0, 0.0, 3.0), (0.0, 1.0), mass=mass)

    def test_nearly_higher_index(self) -> None:
        """A constraint that depends on its unknown by rounding only is refused."""
        for share, wrong in ((1e-3, False), (1e-15, True)):
            settings: dict[str, Any] = {
                "initial": (1.0, 0.0, 0.0),
                "span": (0.0, 0.1),
                "mass": (1.0, 0.0, 0.0),
            }

            def pair(t: Any, y: Any, e: float = share) -> list[Any]:
                """Return two constraints that are nearly the same."""
                return [-y[0], y[1] + y[2], y[1] + (1.0 + e) * y[2]]

            if wrong:
                with self.assertRaisesRegex(ValueError, "index is higher"):
                    integrate_stiff(pair, **settings)
            else:
                final = integrate_stiff(pair, **settings).final
                self.assertAlmostEqual(final[0], math.exp(-0.1), places=8)

    def test_end_of_a_constraint(self) -> None:
        """A constraint that loses its solution on the way is reported."""
        with self.assertRaisesRegex((ArithmeticError, ValueError), r"time (0\.99|1\b)"):
            integrate_stiff(
                lambda t, y: [-1.0, y[0] - y[1] * y[1]],
                (1.0, 1.0),
                (0.0, 2.0),
                mass=(1.0, 0.0),
            )


class EventTests(unittest.TestCase):
    """Times at which something happens."""

    def test_zeros_of_a_wave(self) -> None:
        """All zeros are found, at the accuracy of the ends of steps."""
        for direction, first in ((0, 0.5), (-1, 0.5), (1, 1.5)):
            found = integrate_stiff(
                lambda t, y: [y[1], -y[0]],
                (1.0, 0.0),
                (0.0, 20.0),
                events=[StiffEvent(lambda t, y: y[0], direction)],
                relative=1e-8,
                absolute=1e-8,
            )
            step = 1.0 if direction == 0 else 2.0
            times = [e.time / math.pi for e in found.events]
            self.assertEqual(len(times), 6 if direction == 0 else 3)
            for k, time in enumerate(times):
                self.assertAlmostEqual(time, first + step * k, delta=1e-11)

    def test_stop(self) -> None:
        """The integration ends at an event."""
        found = integrate_stiff(
            lambda t, y: [y[0]],
            (1.0,),
            (0.0, 10.0),
            events=[StiffEvent(lambda t, y: y[0] - 5.0, stop=True)],
            relative=1e-10,
        )
        self.assertTrue(found.stopped)
        self.assertAlmostEqual(found.times[-1], math.log(5.0), places=10)
        self.assertAlmostEqual(found.final[0], 5.0, places=12)
        self.assertAlmostEqual(found.at(1.0)[0], math.e, places=6)

    def test_event_of_a_constraint(self) -> None:
        """The time of an event that depends on an unknown without a derivative."""
        # The second unknown is cos(2 t) + p x; its zero moves with p.
        found = integrate_stiff(
            lambda t, y, p: [-y[0], y[1] - admath.cos(2.0 * t) - p[0] * y[0]],
            (1.0, 1.3),
            (0.0, 1.2),
            mass=(1.0, 0.0),
            parameters=(0.3,),
            events=[StiffEvent(lambda t, y, p: y[1])],
            relative=1e-10,
        )
        (event,) = found.events
        time = event.time
        self.assertAlmostEqual(
            math.cos(2.0 * time) + 0.3 * math.exp(-time), 0.0, places=10
        )
        slope = -2.0 * math.sin(2.0 * time) - 0.3 * math.exp(-time)
        self.assertAlmostEqual(
            event.time_derivatives[0], -math.exp(-time) / slope, places=8
        )

    def test_ball(self) -> None:
        """A ball that jumps, with the derivatives by gravity and by the loss."""
        gravity, bounce, end = 9.81, 0.8, 1.5
        ball = StiffEvent(
            lambda t, y, p: y[0], -1, change=lambda t, y, p: (0.0, -p[1] * y[1])
        )
        found = integrate_stiff(
            lambda t, y, p: [y[1], -p[0]],
            (1.0, 0.0),
            (0.0, end),
            parameters=(gravity, bounce),
            events=[ball],
        )

        def closed(g: float, b: float) -> tuple[float, float, float]:
            """Return the second time and the state at the end."""
            fall = math.sqrt(2.0 / g)
            second = fall * (1.0 + 2.0 * b)
            speed, rest = b * b * g * fall, end - second
            return second, rest * (speed - 0.5 * g * rest), speed - g * rest

        second, height, speed = closed(gravity, bounce)
        self.assertEqual(len(found.events), 2)
        self.assertAlmostEqual(found.events[1].time, second, places=12)
        self.assertEqual(found.events[1].after[0], 0.0)
        self.assertAlmostEqual(found.final[0], height, places=11)
        self.assertAlmostEqual(found.final[1], speed, places=11)
        for q, (dg, db) in enumerate(((1e-5, 0.0), (0.0, 1e-5))):
            up, down = (closed(gravity + s * dg, bounce + s * db) for s in (1.0, -1.0))
            slopes = [(a - b) / 2e-5 for a, b in zip(up, down, strict=True)]
            self.assertAlmostEqual(
                found.events[1].time_derivatives[q], slopes[0], places=8
            )
            for row, slope in zip(found.derivatives[-1], slopes[1:], strict=True):
                self.assertAlmostEqual(row[q], slope, places=7)

    def test_two_events_in_a_step(self) -> None:
        """Events of one long step come in the order of their times."""
        found = integrate_stiff(
            lambda t, y: [1.0],
            (0.0,),
            (0.0, 10.0),
            events=[
                StiffEvent(lambda t, y: y[0] - 7.0),
                StiffEvent(lambda t, y: y[0] - 3.0),
            ],
            first_step=5.0,
        )
        self.assertEqual([e.number for e in found.events], [1, 0])
        self.assertAlmostEqual(found.events[0].time, 3.0, places=13)
        self.assertAlmostEqual(found.events[1].time, 7.0, places=13)


class DerivativeTests(unittest.TestCase):
    """Derivatives of the solution by parameters."""

    def test_closed_form(self) -> None:
        """A fast relaxation to a slow function, with parameters in both."""

        def follow(t: Any, y: Any, p: Any) -> list[Any]:
            """Return the way back to ``p1 * t``."""
            return [-p[0] * (y[0] - p[1] * t)]

        k, slope, start, end = 50.0, 2.0, 3.0, 0.2
        found = integrate_stiff(
            follow,
            (start,),
            (0.0, end),
            parameters=(k, slope, start),
            initial_derivatives=((0.0, 0.0, 1.0),),
            relative=1e-10,
        )
        fade = math.exp(-k * end)
        # y = p t - p / k + (y0 + p / k) exp(-k t)
        exact = (
            slope / k**2 * (1.0 - fade) - (start + slope / k) * end * fade,
            end - (1.0 - fade) / k,
            fade,
        )
        for a, b in zip(found.derivatives[-1][0], exact, strict=True):
            self.assertAlmostEqual(a, b, places=9)
        middle = found.derivatives_at(0.1)[0]
        fade = math.exp(-0.1 * k)
        self.assertAlmostEqual(middle[1], 0.1 - (1.0 - fade) / k, places=6)

    def test_constraint(self) -> None:
        """Unknowns without a derivative of their own have the right derivatives."""
        found = integrate_stiff(
            lambda t, y, p: [-p[0] * y[0], y[1] - p[1] * y[0] * y[0]],
            (1.0, 2.0),
            (0.0, 1.0),
            mass=(1.0, 0.0),
            parameters=(0.7, 2.0),
            relative=1e-10,
        )
        self.assertAlmostEqual(found.derivatives[0][1][1], 1.0, places=12)
        x = math.exp(-0.7)
        exact = ((-x, 0.0), (2.0 * 2.0 * x * -x, x * x))
        for row, wanted in zip(found.derivatives[-1], exact, strict=True):
            for a, b in zip(row, wanted, strict=True):
                self.assertAlmostEqual(a, b, places=9)

    def test_reaction(self) -> None:
        """Derivatives of the reaction agree with differences."""
        rates = (0.04, 1e4, 3e7)
        settings: dict[str, Any] = {"relative": 1e-10, "absolute": 1e-16}
        found = integrate_stiff(
            robertson, (1.0, 0.0, 0.0), (0.0, 40.0), parameters=rates, **settings
        )
        for q, rate in enumerate(rates):
            ends = []
            for sign in (1.0, -1.0):
                moved = [
                    v * (1.0 + sign * 1e-3 * (i == q)) for i, v in enumerate(rates)
                ]
                ends.append(
                    integrate_stiff(
                        lambda t, y, m=moved: robertson(t, y, m),
                        (1.0, 0.0, 0.0),
                        (0.0, 40.0),
                        **settings,
                    ).final
                )
            for i in range(3):
                slope = (ends[0][i] - ends[1][i]) / (2e-3 * rate)
                self.assertAlmostEqual(
                    found.derivatives[-1][i][q] / slope, 1.0, delta=2e-5
                )

    def test_sums(self) -> None:
        """The derivatives keep the sum of the substances."""
        found = integrate_stiff(
            robertson, (1.0, 0.0, 0.0), (0.0, 1e3), parameters=(0.04, 1e4, 3e7)
        )
        for table in found.derivatives:
            for column in zip(*table, strict=True):
                self.assertAlmostEqual(math.fsum(column), 0.0, places=12)
        for one, two in itertools.pairwise(found.times):
            self.assertLess(one, two)


if __name__ == "__main__":
    unittest.main()
