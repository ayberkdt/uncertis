"""Stiff equations with branches or from records (ADR-0742, ADR-0743)."""

from __future__ import annotations

import cmath
import math
import random
import signal
import threading
import unittest
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any
from unittest import mock

from test_kernel_interrupts import stopped_inside, watch
from test_kernel_memory import loses_memory

from uncertis.core import kernels
from uncertis.core.kernels import use_kernels
from uncertis.numerics import admath, jacobian, recorded, strict_kinks
from uncertis.numerics.autodiff.recording import RecordingError
from uncertis.numerics.autodiff.sparse import SparsityPattern, plan_jacobian
from uncertis.numerics.autodiff.sparse.compression import (
    MissingEntryError,
    forward_entries,
)
from uncertis.numerics.ode import _stiff_loop, stiff
from uncertis.numerics.ode._rows_by_duals import RowsByDuals
from uncertis.numerics.ode.stiff import (
    StiffEvent,
    StiffSolution,
    consistent_start,
    integrate_stiff,
)

HAS_KERNELS = kernels.compiled_module("stiff") is not None
DIAGONAL = SparsityPattern((6, 6), [[k] for k in range(6)])
MODES = ("on", "check") if HAS_KERNELS else ()
Function = Callable[..., Sequence[Any]]


def bits(value: Any) -> str:
    """Return a solution as text with all bits."""
    if isinstance(value, StiffSolution):
        begin, end = value.times[0], value.times[-1]
        between = [value.at(begin + part * (end - begin)) for part in (0.1, 0.37, 0.9)]
        fields = [
            *(value.times, value.states, value.evaluations, value.jacobians),
            *(value.factorizations, value.rejected, value.exact_jacobian),
            *(value.final, [event.time for event in value.events], between),
        ]
        return repr(fields)
    return repr(value)


def outcome(call: Callable[[], Any]) -> str:
    """Return a solution or an error as text."""
    try:
        return bits(call())
    except (ArithmeticError, ValueError) as error:
        return repr(error)


def ones(state: Sequence[float]) -> list[float]:
    """Return the size one for every unknown."""
    return [1.0] * len(state)


def ring(size: int, slow: float, fast: float, opened: Callable[..., Any]) -> Function:
    """Return tanks that empty and exchange with their neighbours behind valves."""

    def rates(t: Any, y: Any) -> list[Any]:
        share, found = opened(t, y), [-slow * v for v in y]
        if share > 0.0:
            speed = fast * share
            found = [
                v + speed * (y[(k + 1) % size] - y[k]) for k, v in enumerate(found)
            ]
        return found

    return rates


def ring_solution(
    start: Sequence[float], slow: float, exchanged: float, time: float
) -> list[float]:
    """Return the exact state of the ring from its waves.

    ``exchanged`` is the integral of the speed of the exchange over the time.
    """
    n = len(start)
    waves = [
        sum(v * cmath.exp(-2j * math.pi * k * m / n) for k, v in enumerate(start)) / n
        for m in range(n)
    ]
    grown = [
        w * cmath.exp(exchanged * (cmath.exp(2j * math.pi * m / n) - 1.0) - slow * time)
        for m, w in enumerate(waves)
    ]
    return [
        sum(w * cmath.exp(2j * math.pi * k * m / n) for m, w in enumerate(grown)).real
        for k in range(n)
    ]


def all_directions(rates: Function) -> Function:
    """Return the derivative of a right-hand side with a direction for each column."""
    return lambda t, y: jacobian(lambda v: rates(t, v), y)


class EntriesThatAppearLater(unittest.TestCase):
    """The derivative of the right-hand side gets entries that it had not at first."""

    def test_valves_that_open_at_a_time(self) -> None:
        """A stiff ring behind the valves takes some hundred steps, not millions."""
        start = tuple([1.0 + k for k in range(6)])
        for fast in (3.0, 1e2, 1e4, 1e6, 1e9):
            rates = ring(6, 1.0, fast, lambda t, y: t - 0.5 if t > 0.5 else 0.0)
            exact = ring_solution(start, 1.0, 0.5 * fast * 0.5**2, 1.0)
            given = integrate_stiff(
                rates, start, (0.0, 1.0), jacobian=all_directions(rates)
            )
            for a, b in zip(given.final, exact, strict=True):
                self.assertAlmostEqual(a / b, 1.0, delta=1e-6)
            self.assertLess(len(given.times), 300)
            for function in (rates, recorded(rates, (None, 6))):
                found = integrate_stiff(function, start, (0.0, 1.0))
                self.assertEqual(bits(found), bits(given))

    def test_valves_that_open_at_a_level(self) -> None:
        """The same if an unknown decides."""
        start = tuple([1.0 + 0.1 * k for k in range(8)])
        for level, fast in ((0.5, 1e2), (0.2, 1e5), (0.9, 1e8)):

            def opened(t: Any, y: Any, level: float = level) -> Any:
                return level - y[0] if y[0] < level else 0.0

            rates = ring(8, 1.0, fast, opened)
            given = integrate_stiff(
                rates, start, (0.0, 3.0), jacobian=all_directions(rates)
            )
            self.assertLess(len(given.times), 500)
            for function in (rates, recorded(rates, (None, 8))):
                found = integrate_stiff(function, start, (0.0, 3.0))
                self.assertEqual(bits(found), bits(given))

    def test_constraints(self) -> None:
        """Without the new entries this would look like a higher index."""
        n = 5

        def rates(t: Any, y: Any) -> list[Any]:
            u, w = y[:n], y[n:]
            share = 2.0 * (t - 1.0) if t > 1.0 else 0.0
            rest = [share * v for v in (*w[1:], 0.0)] if t > 1.0 else [0.0] * n
            sums = [a - b - v for a, b, v in zip(w, rest, u, strict=True)]
            return [*[-v for v in u], *sums]

        mass, start = [1.0] * n + [0.0] * n, (*[1.0, 2.0, 3.0, 4.0, 5.0], *[0.0] * n)
        for function in (rates, recorded(rates, (None, 2 * n))):
            begin = consistent_start(function, start, mass)
            found = integrate_stiff(function, begin, (0.0, 2.0), mass=mass)
            self.assertLess(found.jacobians, 40)
            total = 0.0
            for k in reversed(range(n)):
                exact = (k + 1.0) * math.exp(-2.0)
                self.assertAlmostEqual(found.final[k], exact, delta=1e-7)
                total = exact + 2.0 * total
                self.assertAlmostEqual(found.final[n + k], total, delta=1e-5)

    def test_rows_at_random_points(self) -> None:
        """Against all directions, in any order of the points."""
        stream = random.Random(4)
        for trial in range(40):
            n = stream.randint(2, 14)
            links = [
                (stream.randrange(n), stream.randrange(n), stream.randrange(n))
                for _ in range(n)
            ]

            def rates(t: Any, y: Any, links: Any = links) -> list[Any]:
                found = [v * v for v in y]
                for i, j, k in links:
                    if y[k] > 0.5 or t > 0.8:
                        found[i] = found[i] + admath.exp(y[j]) * y[k]
                return found

            def full(t: float, y: Any, rates: Any = rates) -> list[dict[int, float]]:
                rows = jacobian(lambda v: rates(t, v), y)
                return [{j: v for j, v in enumerate(row) if v != 0.0} for row in rows]

            both = recorded(rates, (None, n))
            ways = [RowsByDuals(f, n, ones) for f in (rates, both, both)]
            for _ in range(25):
                t, y = stream.random(), tuple([stream.random() for _ in range(n)])
                for way in ways:
                    with self.subTest(trial=trial):
                        self.assertEqual(way(t, y), full(t, y))
                with strict_kinks():
                    self.assertEqual(ways[1](t, y), full(t, y))

    def test_unknowns_with_their_own_units(self) -> None:
        """An entry is found whatever the units are."""
        for unit in (1e-15, 1.0, 1e15):

            def rates(t: Any, y: Any, unit: float = unit) -> list[Any]:
                found = [-2.0 * v for v in y]
                if t > 1.0:
                    found[0] = found[0] + 1e-3 * y[3] / unit
                return found

            rows = RowsByDuals(rates, 6, lambda y: [abs(v) for v in y])
            state = (1.0, 1.0, 1.0, unit, 1.0, 1.0)
            self.assertEqual(rows(0.0, state)[0], {0: -2.0})
            self.assertEqual(rows(2.0, state)[0], {0: -2.0, 3: 1e-3 / unit})

    def test_sums_that_cancel(self) -> None:
        """Rounding looks like an unknown entry, and nothing else happens."""

        def rates(t: Any, y: Any) -> list[Any]:
            return [(1e14 * v + 0.3 * v) - 1e14 * v for v in y]

        rows = RowsByDuals(rates, 6, ones)
        state = tuple([0.1 * k + 0.3 for k in range(6)])
        full = jacobian(partial(rates, 0.0), state)
        for _ in range(3):
            self.assertEqual(rows(0.0, state), [{k: full[k][k]} for k in range(6)])
        entries = forward_entries(rates, plan_jacobian(DIAGONAL, method="forward"))
        with self.assertRaises(MissingEntryError):
            entries(0.0, state, units=ones(state))

    def test_branches_that_alternate(self) -> None:
        """After one look at each of them their entries are known."""
        for wrapped in (False, True):

            def rates(t: Any, y: Any) -> list[Any]:
                step = 1 if t < 0.5 else 2
                return [v - 2.0 * y[(k + step) % 6] for k, v in enumerate(y)]

            function = recorded(rates, (None, 6)) if wrapped else rates
            rows, state = RowsByDuals(function, 6, ones), (1.0,) * 6
            for t in (0.0, 1.0):
                rows(t, state)
            known = rows.entries
            for t in (0.0, 1.0, 0.2, 0.7):
                found = rows(t, state)
                step = 1 if t < 0.5 else 2
                self.assertEqual(found[5], {5: 1.0, (5 + step) % 6: -2.0})
                self.assertIs(rows.entries, known)

    def test_the_time_alone(self) -> None:
        """No entry at all, and then one."""

        def rates(t: Any, y: Any) -> list[Any]:
            return [t, 2.0 * t] if t < 1.0 else [t - 4.0 * y[1], 2.0 * t]

        for function in (rates, recorded(rates, (None, 2))):
            rows = RowsByDuals(function, 2, ones)
            self.assertEqual(rows(0.0, (1.0, 1.0)), [{}, {}])
            self.assertEqual(rows(1.5, (1.0, 1.0)), [{1: -4.0}, {}])
            found = integrate_stiff(function, (0.0, 0.0), (0.0, 0.8))
            self.assertAlmostEqual(found.final[0], 0.32, delta=1e-12)

    def test_strict_kinks(self) -> None:
        """A derivative that has to be refused at a kink is refused."""
        function = recorded(lambda t, y: (-1e3 * abs(y[0] - 1.0),), (None, 1))
        run = partial(integrate_stiff, function, (1.0,), (0.0, 1.0))
        for _ in range(2):  # The second time there is a record.
            self.assertEqual(run().final, (1.0,))
            with strict_kinks(), self.assertRaises(ValueError):
                run()

    def test_the_comparison_of_a_direction(self) -> None:
        """The function that gives the entries, with a plan that lacks one."""
        plan = plan_jacobian(SparsityPattern((2, 2), [[0], [1]]), method="forward")
        entries = forward_entries(lambda y: (y[0] + 3.0 * y[1], y[1]), plan)
        self.assertEqual(entries((1.0, 2.0)), (4.0, 1.0))
        with self.assertRaises(MissingEntryError):
            entries((1.0, 2.0), units=(1.0, 1.0))
        right = forward_entries(lambda y: (y[0], 5.0 * y[1]), plan)
        self.assertEqual(right((1.0, 2.0), units=(1e-9, 1e9)), (1.0, 5.0))
        self.assertEqual(right((1.0, 2.0)), (1.0, 5.0))


def problem(stream: random.Random) -> tuple[Function, tuple[float, ...], Any, Any]:
    """Return a random right-hand side with a start, an end and options."""
    kind, n = stream.randrange(8), stream.choice([1, 2, 3, 5, 13])
    speeds = [10.0 ** stream.uniform(-1.0, 4.0) for _ in range(n)]
    start = tuple([stream.uniform(0.1, 1.0) for _ in range(n)])
    end, options = stream.choice([0.01, 1.0, 30.0]), {}
    if kind == 0:
        speed = 10.0 ** stream.uniform(0.0, 4.0)
        n, start = 2, (2.0, 0.0)

        def rates(t: Any, y: Any) -> Any:
            return y[1], speed * (1.0 - y[0] * y[0]) * y[1] - y[0]

    elif kind == 1:
        when = end * stream.random()
        rates = ring(n, 1.0, speeds[0], lambda t, y: float(t > when))
    elif kind == 2:

        def rates(t: Any, y: Any) -> Any:
            e = (1.0, *y, math.cos(t))
            return [
                speeds[0] * (e[k - 1] - 2.0 * e[k] + e[k + 1]) - math.exp(e[k])
                for k in range(1, n + 1)
            ]

    elif kind == 3:
        n, start = 3, (1.0, 0.0, 1.0)
        options["mass"] = stream.choice([[1.0, 1.0, 0.0], [2.0, 0.5, 0.0]])

        def rates(t: Any, y: Any) -> Any:
            first = speeds[0] * y[0]
            return y[2] - first, first - 0.5 * y[1], y[0] + 0.5 * y[1] - y[2]

    elif kind == 4:
        n, start = 3, (1.0, -1.0, 0.3)
        options["mass"] = [[2.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 1.0]]

        def rates(t: Any, y: Any) -> Any:
            return -speeds[0] * y[0], y[0] - y[1], -0.1 * y[2] * y[2]

    elif kind == 5:  # A rod whose elements have no order
        n = stream.choice([14, 17])
        places = stream.sample(range(n), n)
        start = tuple([stream.uniform(0.1, 1.0) for _ in range(n)])
        near = dict(zip(places, [None, *places[:-1]], strict=True))
        far = dict(zip(places, [*places[1:], None], strict=True))
        mass = [[0.0] * n for _ in range(n)]
        for k in range(n):
            mass[k][k] = 4.0
            for j in (near[k], far[k]):
                if j is not None:
                    mass[k][j] = 1.0
        if stream.random() < 0.5:
            mass[places[0]] = [0.0] * n  # The first end has no mass.
            mass[places[1]][places[0]] = 0.0
            start = tuple([v if k != places[0] else 0.0 for k, v in enumerate(start)])
        options["mass"] = mass

        def rates(t: Any, y: Any) -> Any:
            found = []
            for k in range(n):
                if k == places[0]:
                    found.append(-speeds[0] * y[k])
                    continue
                left, right = near[k], far[k]
                total = y[left] - 2.0 * y[k]
                if right is not None:
                    total = total + y[right]
                found.append(speeds[0] * total - y[k] * y[k])
            return found

    elif kind == 6:
        n, start, end = 1, (1.0,), stream.choice([0.5, 3.0])

        def rates(t: Any, y: Any) -> Any:
            return (y[0] * y[0],)  # It ends in finite time.

    else:

        def rates(t: Any, y: Any) -> Any:
            total = sum(y)
            return [
                -s * v if v > 0.2 else 0.1 * total - v
                for s, v in zip(speeds, y, strict=True)
            ]

    options["relative"] = 10.0 ** -stream.randint(3, 9)
    options["absolute"] = 10.0 ** -stream.randint(5, 11)
    if stream.random() < 0.3:
        options["stops"] = sorted(end * stream.random() for _ in range(3))
    if stream.random() < 0.2:
        options["first_step"] = 1e-4 * end
    if stream.random() < 0.2:
        options["longest_step"] = 0.1 * end
    options["max_steps"] = stream.choice([5, 40, 600, 600, 600, 600])
    if stream.random() < 0.25:
        place, level = stream.randrange(n), stream.uniform(0.0, 0.9)
        options["events"] = [
            StiffEvent(lambda t, y: y[place] - level, stop=stream.random() < 0.5)
        ]
    return rates, start, (0.0, end), options


@unittest.skipUnless(HAS_KERNELS, "there is no compiled module")
class StepsInCompiledCode(unittest.TestCase):
    """The loop over the steps has the bits, the counts and the errors of Python."""

    def setUp(self) -> None:
        """Use the loop, whatever the environment says; some tests change that."""
        self.enterContext(use_kernels("on"))

    def test_random_problems(self) -> None:
        """All modes, for the first and for the second use of a record."""
        stream, before = random.Random(8), answered()
        failed = 0
        for trial in range(300):
            rates, start, span, options = problem(stream)

            def run(function: Any, a: Any = (start, span), o: Any = options) -> str:
                return outcome(lambda: integrate_stiff(function, *a, **o))

            with use_kernels("off"):
                expected = run(recorded(rates, (None, len(start))))
            failed += not expected.startswith("[")
            for mode in MODES:
                function = recorded(rates, (None, len(start)))
                with use_kernels(mode), self.subTest(trial=trial, mode=mode):
                    self.assertEqual(run(function), expected)
                    self.assertEqual(run(function), expected)
        self.assertGreater(failed, 30)
        self.assertLess(failed, 120)
        self.assertGreater(answered() - before, 300)

    def test_the_function_is_hardly_called(self) -> None:
        """Python makes the first steps only, and the comparisons."""
        calls = [0]

        def rates(t: Any, y: Any) -> Any:
            calls[0] += 1
            slow, fast, square = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
            return fast - slow, slow - fast - square, square

        function = recorded(rates, (None, 3))
        for limit in (60, 10):
            calls[0] = 0
            found = integrate_stiff(function, (1.0, 0.0, 0.0), (0.0, 1e6))
            self.assertGreater(found.evaluations, 1500)
            self.assertLess(calls[0], limit)
        self.assertAlmostEqual(sum(found.final), 1.0, delta=1e-12)

    def test_a_function_with_math(self) -> None:
        """Its derivatives are exact, and its steps are made in the loop as well."""

        def plain(t: Any, y: Any) -> Any:
            speed = 1e3 * math.exp(-5.0 / (1.0 + y[1]))
            return -speed * y[0], speed * y[0] - math.sin(t) * float(y[1])

        def other(t: Any, y: Any) -> Any:
            speed = 1e3 * admath.exp(-5.0 / (1.0 + y[1]))
            return -speed * y[0], speed * y[0] - admath.sin(t) * y[1]

        before, found = answered(), []
        for rates in (plain, other):
            function = recorded(rates, (None, 2))
            found.append(integrate_stiff(function, (0.3, 0.7), (0.0, 5.0)))
        self.assertTrue(found[0].exact_jacobian)
        self.assertEqual(bits(found[0]), bits(found[1]))
        self.assertGreater(answered(), before + 1)

    def test_new_entries_make_a_new_loop(self) -> None:
        """Python makes a few steps when valves open, and the loop goes on."""
        rates = ring(6, 1.0, 1e4, lambda t, y: t - 0.5 if t > 0.5 else 0.0)
        tried = stiff._Walker.tried
        with mock.patch.object(stiff._Walker, "tried", autospec=True) as counted:
            counted.side_effect = tried
            function = recorded(rates, (None, 6))
            found = integrate_stiff(function, (1.0, *[0.0] * 5), (0.0, 1.0))
        self.assertGreater(len(found.times), 100)
        self.assertLess(counted.call_count, 25)

    def test_a_derivative_that_is_missing(self) -> None:
        """At the end Python does not ask for it, so the loop must not either."""

        def rates(t: Any, y: Any) -> Any:
            fast = -1e6 * y[2] * (1.0 + y[2])
            return -1e6 * y[0], admath.sqrt(y[0] * y[0]) - y[1], fast

        with self.assertRaises((ArithmeticError, ValueError)):
            jacobian(partial(rates, 0.0), (0.0, 1.0, 0.0))
        for mode in ("off", *MODES):
            with use_kernels(mode):
                function = recorded(rates, (None, 3))
                found = integrate_stiff(function, (1.0, 1.0, 3.0), (0.0, 1e3))
                self.assertEqual(found.final[0], 0.0)
                self.assertGreater(found.jacobians, 1)

    def test_a_derivative_that_overflows(self) -> None:
        """The value is finite, and the error is that of Python."""

        def rates(t: Any, y: Any) -> Any:
            x = 1e6 * y[0]
            share = 0.5 - 0.5 * x / admath.sqrt(1.0 + x * x)
            for _ in range(5):
                share = share * share  # It is zero, and then one.
            wave = 50.0 * (1.0 - y[0] * y[0]) * y[1] - y[0]
            large = 1e200 * share
            return y[1], wave, -y[2], (large * y[2]) * large - y[3]

        start, span = (2.0, 0.0, 0.0, 0.0), (0.0, 100.0)
        for mode in ("off", *MODES):
            before = answered()
            with use_kernels(mode):
                function = recorded(rates, (None, 4))
                found = outcome(partial(integrate_stiff, function, start, span))
            self.assertRegex(found, r"^OutsideError\(.the derivative .* not finite.\)$")
            self.assertEqual(answered() > before, mode != "off")

    def test_constraints_that_end(self) -> None:
        """The loop leaves the constraints to Python when their derivative changes."""

        def fading(t: Any, y: Any) -> Any:
            first = y[1] + y[2] - 1.0
            return -y[0], first, first + y[0] * (y[2] - 1.0 - y[0])

        def ending(t: Any, y: Any) -> Any:
            return -1.0, y[0] - y[1] * y[1]

        for rates, start, end, words in (
            (fading, (1.0, -1.0, 2.0), 60.0, r"time 30.*index is higher than one"),
            (ending, (1.0, 1.0), 2.0, r"time (0\.99|1\b)"),
        ):
            mass, found = [1.0, *[0.0] * (len(start) - 1)], []
            for mode in ("off", *MODES):
                function = recorded(rates, (None, len(start)))
                run = partial(integrate_stiff, function, start, (0.0, end), mass=mass)
                with use_kernels(mode):
                    found.append(outcome(run))
            self.assertRegex(found[0], words)
            self.assertEqual(found, found[:1] * len(found))

    def test_a_function_that_changes(self) -> None:
        """A record that is not right any more is found by a comparison."""
        level = [1.0]
        function = recorded(lambda t, y: (level[0] - 1e3 * y[0],), (None, 1))
        run = partial(integrate_stiff, function, (1.0,), (0.0, 10.0))
        run()
        level[0] = 2.0
        with self.assertRaises(RecordingError):
            for _ in range(20):
                run()

    def arguments(self) -> tuple[Any, ...]:
        """Return arguments that the loop answers, for a system with a mass."""
        found: list[tuple[Any, ...]] = []
        real = kernels.compiled_module("stiff")

        class Module:
            """The module, with a list of its calls."""

            @staticmethod
            def stiff_steps(*arguments: Any) -> Any:
                """Call the loop."""
                made = real.stiff_steps(*arguments)
                if made is not None:
                    found.append(arguments)
                return made

        def rates(t: Any, y: Any) -> Any:
            return y[2] - 50.0 * y[0], 50.0 * y[0] - 0.5 * y[1] * y[1], y[0] - y[2]

        with mock.patch.object(_stiff_loop, "compiled_module", lambda part: Module):
            integrate_stiff(
                *(recorded(rates, (None, 3)), (1.0, 0.0, 1.0), (0.0, 1.0)),
                mass=[[1.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0] * 3],
                stops=(0.1, 0.5),
            )
        return found[-1]

    def test_spoiled_arguments(self) -> None:
        """Anything else than what Python hands over is refused or passed on."""
        good, loop = self.arguments(), kernels.compiled_module("stiff").stiff_steps
        expected = repr(loop(*good))
        strange = (None, "a", -1, 2**70, 0.5, math.nan, (), (1.0,), (0, 1, 2, 3), [])
        tried = refused = 0

        def spoiled(value: Any) -> list[Any]:
            """Return copies of nested tuples with one item that is something else."""
            if not isinstance(value, tuple) or len(value) > 60:
                return list(strange)
            made: list[Any] = [*strange, value[:-1], (*value, 1.0)]
            for k, item in enumerate(value):
                made += [(*value[:k], v, *value[k + 1 :]) for v in spoiled(item)]
            return made

        for k, item in enumerate(good):
            for value in spoiled(item):
                tried += 1
                try:
                    found = loop(*good[:k], value, *good[k + 1 :])
                except (OverflowError, TypeError):
                    refused += 1
                else:
                    self.assertIsInstance(found, tuple | None)
                    refused += found is None
        self.assertGreater(tried, 700)
        self.assertGreater(refused, 0.6 * tried)
        self.assertEqual(repr(loop(*good)), expected)

    def test_nothing_is_left_behind(self) -> None:
        """No memory after steps, after a loop without a step, and after errors."""
        good, loop = self.arguments(), kernels.compiled_module("stiff").stiff_steps

        def failing() -> None:
            with self.assertRaises(TypeError):
                loop(*good[:3], None, *good[4:])

        for work in (
            lambda: loop(*good),
            lambda: loop(*good[:6], 0, *good[7:]),
            lambda: loop((*good[0][:-1], None), *good[1:]),
            failing,
        ):
            self.assertFalse(loses_memory(work, 40))

    @unittest.skipUnless(
        threading.current_thread() is threading.main_thread(),
        "signals need the main thread",
    )
    def test_the_user_can_stop(self) -> None:
        """The loop looks for Ctrl-C between the steps, and nothing is left behind."""
        good, loop = self.arguments(), kernels.compiled_module("stiff").stiff_steps
        expected = repr(loop(*good))
        watch(self, 1.0)
        self.assertEqual(repr(loop(*good)), expected)
        work = partial(stopped_inside, self, partial(loop, *good))
        self.assertTrue(work())
        self.assertFalse(loses_memory(work, 10))
        self.assertIsNot(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_threads(self) -> None:
        """Threads use the same function while its entries and records grow."""
        rates = ring(6, 1.0, 1e3, lambda t, y: float(t > 0.5 or y[2] < 0.3))

        def run(function: Any, k: int) -> str:
            start = tuple([1.0 + 0.1 * ((j * k) % 7) for j in range(6)])
            return bits(integrate_stiff(function, start, (0.0, 0.2 * (k % 6) + 0.1)))

        with use_kernels("off"):
            expected = [run(rates, k) for k in range(24)]
        for _ in range(3):
            shared = recorded(rates, (None, 6))
            with ThreadPoolExecutor(6) as pool:
                found = list(pool.map(partial(run, shared), range(24)))
            self.assertEqual(found, expected)


def answered() -> int:
    """Return how often the loop made steps."""
    return kernels.kernel_report().calls["stiff"][0]


if __name__ == "__main__":
    unittest.main()
