"""Stiff equations whose derivative gets new entries on the way (ADR-0742)."""

from __future__ import annotations

import cmath
import math
import random
import unittest
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from uncertis.numerics import admath, jacobian, recorded, strict_kinks
from uncertis.numerics.autodiff.sparse import SparsityPattern, plan_jacobian
from uncertis.numerics.autodiff.sparse.compression import (
    MissingEntryError,
    forward_entries,
)
from uncertis.numerics.ode._rows_by_duals import RowsByDuals
from uncertis.numerics.ode.stiff import (
    StiffSolution,
    consistent_start,
    integrate_stiff,
)

DIAGONAL = SparsityPattern((6, 6), [[k] for k in range(6)])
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


if __name__ == "__main__":
    unittest.main()
