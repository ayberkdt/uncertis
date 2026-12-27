"""Integer programs, fronts of several goals and the evolution strategy."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction
from operator import mul

from uncertis.numerics.optimize import (
    dominated_volume,
    evolve,
    front,
    minimize_goals,
    solve_integer_program,
)
from uncertis.numerics.optimize.several_goals import _alone


class WholeNumberTests(unittest.TestCase):
    """Linear programs with whole unknowns."""

    def test_enumeration(self) -> None:
        """Small problems agree with a list of all points."""
        rng = random.Random(4)
        kinds = {"optimal": 0, "infeasible": 0}
        for _ in range(150):
            n = rng.randint(1, 4)
            cost = [rng.randint(-9, 9) for _ in range(n)]
            less = [[rng.randint(-5, 9) for _ in range(n)] for _ in range(3)]
            right = [rng.randint(-4, 20) for _ in range(3)]
            equal = [[rng.randint(-3, 5) for _ in range(n)]]
            total = rng.randint(0, 9)
            values = [
                sum(a * v for a, v in zip(cost, x, strict=True))
                for x in itertools.product(range(4), repeat=n)
                if sum(a * v for a, v in zip(equal[0], x, strict=True)) == total
                and all(
                    sum(a * v for a, v in zip(row, x, strict=True)) <= b
                    for row, b in zip(less, right, strict=True)
                )
            ]
            found = solve_integer_program(
                cost, bounds=[(0, 3)] * n, less=(less, right), equal=(equal, [total])
            )
            kinds[found.status] += 1
            self.assertEqual(found.status, "optimal" if values else "infeasible")
            if values:
                self.assertEqual((found.value, found.bound), (min(values), min(values)))
        self.assertGreater(min(kinds.values()), 20)

    def test_rounding_is_not_the_answer(self) -> None:
        """The best whole point is far from the rounded linear one."""
        found = solve_integer_program(
            (-1.0, -0.64), bounds=[(0, 100)] * 2,
            less=(((50.0, 31.0), (-3.0, 2.0)), (250.0, 4.0)),
        )  # fmt: skip
        self.assertEqual(found.x, (5.0, 0.0))

    def test_mixed(self) -> None:
        """Continuous unknowns beside whole ones, with a fixed charge."""
        # Open plants at a price of 10 each; every open one makes up to 4 units.
        cost = [10.0, 10.0, 10.0, 1.0, 2.0, 1.5]
        less = [[0.0] * 6 for _ in range(3)]
        for k in range(3):
            less[k][k], less[k][3 + k] = -4.0, 1.0
        found = solve_integer_program(
            cost,
            bounds=[(0, 1)] * 3 + [(0, 4)] * 3,
            whole=(0, 1, 2),
            less=(less, (0.0,) * 3),
            equal=(((0.0, 0.0, 0.0, 1.0, 1.0, 1.0),), (6.5,)),
        )
        self.assertAlmostEqual(found.value, 20.0 + 4.0 + 1.5 * 2.5, places=9)
        self.assertAlmostEqual(found.bound, found.value, places=9)
        self.assertEqual(found.x[:3], (1.0, 0.0, 1.0))

    def test_limits(self) -> None:
        """A search that is stopped returns a true bound."""
        rng = random.Random(1)
        cost = [-rng.randint(10, 99) for _ in range(40)]
        less = [[rng.randint(5, 60) for _ in range(40)] for _ in range(10)]
        right = [sum(row) // 3 for row in less]
        short = solve_integer_program(
            cost, bounds=[(0, 1)] * 40, less=(less, right), max_cases=30
        )
        full = solve_integer_program(cost, bounds=[(0, 1)] * 40, less=(less, right))
        self.assertEqual((short.status, full.status), ("limit", "optimal"))
        self.assertLessEqual(short.bound, full.value)
        self.assertGreaterEqual(short.value, full.value)
        close = solve_integer_program(
            cost, bounds=[(0, 1)] * 40, less=(less, right), gap=40.0
        )
        self.assertLess(close.cases, full.cases)
        self.assertLessEqual(close.value, close.bound + 40.0)
        self.assertLessEqual(close.bound, full.value)

    def test_numbers_of_very_different_size(self) -> None:
        """A tiny factor with a wide range counts; no case is called empty wrongly."""
        for whole in (None, [0]):
            found = solve_integer_program(
                [0.0, 1.0],
                bounds=[(0, 1), (0, 1e12)],
                whole=whole,
                less=([[1.0, -1e-10]], [0.0]),
                equal=([[1.0, 0.0]], [1.0]),
            )
            self.assertEqual(found.status, "optimal")
            self.assertAlmostEqual(found.value / 1e10, 1.0, places=9)
        # Only the point (1, 0) is allowed. Its neighbour violates a limit by 5e-7.
        found = solve_integer_program(
            [0.0, -2e9],
            bounds=[(0, 1), (0, 1)],
            less=([[1e5, 0.05], [-8e9, -1e5]], [1e5, -8e9]),
        )
        self.assertEqual((found.status, found.x), ("optimal", (1.0, 0.0)))

    def test_hostile_numbers(self) -> None:
        """The answers for factors from 1e-9 to 1e9 are those of an enumeration."""
        rng = random.Random(12)

        def number() -> float:
            """Return zero or a number of any size."""
            size = rng.uniform(1.0, 9.0) * 10.0 ** rng.randint(-9, 9)
            return rng.choice((-size, size)) if rng.random() < 0.8 else 0.0

        for _ in range(300):
            high = [rng.randint(1, 3) for _ in range(rng.randint(1, 4))]
            cost = [number() for _ in high]
            rows = [[number() for _ in high] for _ in range(rng.randint(1, 3))]
            known = [rng.randint(0, h) for h in high]
            right = [math.fsum(map(mul, row, known)) for row in rows]
            found = solve_integer_program(
                cost, bounds=[(0, h) for h in high], less=(rows, right)
            )
            self.assertEqual(found.status, "optimal")
            for row, side in zip(rows, right, strict=True):
                terms = list(map(mul, row, found.x))
                size = abs(side) + math.fsum(map(abs, terms))
                self.assertLessEqual(math.fsum(terms) - side, 1.01e-9 * size)
            best = min(
                math.fsum(map(mul, cost, x))
                for x in itertools.product(*(range(h + 1) for h in high))
                if all(
                    math.fsum((*map(mul, row, x), -side))
                    <= 1e-15 * math.fsum((abs(side), *map(abs, map(mul, row, x))))
                    for row, side in zip(rows, right, strict=True)
                )
            )
            largest = max(abs(c * h) for c, h in zip(cost, high, strict=True))
            self.assertLessEqual(found.value, best + 1e-11 * largest)
            self.assertLessEqual(found.bound, found.value)

    def test_other_units(self) -> None:
        """The answer does not depend on the units of costs, limits and unknowns."""
        rows, right = [[2.0, 3.0, 1.0], [4.0, 1.0, 2.0], [3.0, 4.0, 2.0]], [5, 11, 8]
        for k in (-600, -100, -40, 40, 100, 600):
            unit = 2.0**k
            found = solve_integer_program(
                [-5.0 * unit, -4.0 * unit, -3.0 * unit],
                bounds=[(0, 10)] * 3,
                less=([[unit * v for v in r] for r in rows], [unit * v for v in right]),
            )
            self.assertEqual((found.status, found.value), ("optimal", -13.0 * unit))
        # Five parts of 0.1 nF would be too many: the total must not exceed 0.15 nF.
        found = solve_integer_program(
            [-1.0, 0.0],
            bounds=[(0, 5), (0.0, 1.5e-10)],
            whole=[0],
            equal=([[1e-10, -1.0]], [0.0]),
        )
        self.assertEqual((found.status, found.x[0]), ("optimal", 1.0))
        self.assertAlmostEqual(found.x[1] / 1e-10, 1.0, places=9)

    def test_wrong_input(self) -> None:
        """Sizes and numbers are checked."""
        with self.assertRaises(ValueError):
            solve_integer_program((1.0, 2.0), bounds=[(0, 1)])
        with self.assertRaises(ValueError):
            solve_integer_program((1.0,), bounds=[(0, math.inf)])
        with self.assertRaises(ValueError):
            solve_integer_program((1.0,), bounds=[(0, 1)], whole=(3,))
        empty = solve_integer_program((1.0,), bounds=[(0.2, 0.8)])
        self.assertEqual(empty.status, "infeasible")


class GoalTests(unittest.TestCase):
    """Fronts and volumes."""

    def test_front(self) -> None:
        """Points that nothing beats, with equal ones."""
        points = [(1, 5), (2, 3), (2, 4), (4, 1), (2, 3), (5, 5), (1, 6)]
        self.assertEqual(front(points), (0, 1, 3, 4))
        rng = random.Random(2)
        for size, high in itertools.product((1, 2, 3, 4), (6, 20, 1000)):
            cloud = [
                tuple(rng.randint(0, high) for _ in range(size)) for _ in range(40)
            ]
            slow = [
                i
                for i, p in enumerate(cloud)
                if not any(
                    q != p and all(a <= b for a, b in zip(q, p, strict=True))
                    for q in cloud
                )
            ]
            self.assertEqual(front(cloud), tuple(slow))

    def test_volume(self) -> None:
        """Volumes in rational numbers equal inclusion and exclusion."""
        rng = random.Random(3)
        for _ in range(40):
            size = rng.randint(1, 4)
            points = [
                tuple(Fraction(rng.randint(0, 12), 10) for _ in range(size))
                for _ in range(rng.randint(1, 6))
            ]
            exact = Fraction(0)
            for k in range(1, len(points) + 1):
                for chosen in itertools.combinations(points, k):
                    box = Fraction(1)
                    for values in zip(*chosen, strict=True):
                        box *= max(1 - max(values), Fraction(0))
                    exact += box if k % 2 else -box
            self.assertEqual(dominated_volume(points, (Fraction(1),) * size), exact)
        self.assertEqual(dominated_volume([], (1.0, 1.0)), 0)

    def test_volume_of_one_point(self) -> None:
        """The volume that a point dominates alone is what its loss costs."""
        rng = random.Random(4)
        for _ in range(60):
            size, number = rng.randint(2, 4), rng.randint(1, 8)
            points = [
                tuple(rng.choice((rng.random(), 0.25, 0.5)) for _ in range(size))
                for _ in range(number)
            ]
            whole = dominated_volume(points, (1.5,) * size)
            for k, share in enumerate(_alone(points, (1.5,) * size)):
                rest = points[:k] + points[k + 1 :]
                lost = whole - dominated_volume(rest, (1.5,) * size)
                self.assertAlmostEqual(share, lost, places=13)

    def test_population(self) -> None:
        """A population covers a known front."""
        found = minimize_goals(
            lambda x: (x[0] ** 2 + x[1] ** 2, (x[0] - 2.0) ** 2 + x[1] ** 2),
            [(-4.0, 4.0)] * 2,
            designs=30,
            evaluations=3000,
            seed=1,
        )
        line = [((k / 200) ** 2, (2.0 - k / 200) ** 2) for k in range(401)]
        whole = dominated_volume(line, (4.4, 4.4))
        self.assertGreater(dominated_volume(found.goals, (4.4, 4.4)), 0.98 * whole)
        self.assertEqual(front(found.goals), tuple(range(len(found.goals))))
        self.assertEqual(found.evaluations, 3000)
        again = minimize_goals(
            lambda x: (x[0] ** 2, (x[0] - 1.0) ** 2, x[1]),
            [(-4.0, 4.0), (0.0, 1.0)],
            designs=12,
            evaluations=600,
            start=[(0.5, 0.0)],
            seed=2,
        )
        self.assertLess(min(g[2] for g in again.goals), 0.01)

    def test_limits(self) -> None:
        """The front lies on a limit, and one of the limits has a large unit."""

        def limits(x: tuple[float, ...]) -> tuple[float, float]:
            """Return how far a product and a sum are beyond their limits."""
            return 1.0 - x[0] * x[1], 2.0**20 * (x[0] + x[1] - 6.0)

        found = minimize_goals(
            lambda x: x,
            [(0.1, 10.0)] * 2,
            limits=limits,
            designs=30,
            evaluations=4000,
            seed=1,
        )
        self.assertTrue(all(max(limits(x)) <= 0.0 for x in found.designs))
        end = 3.0 + math.sqrt(8.0)
        line = [(end ** (k / 200 - 1), end ** (1 - k / 200)) for k in range(401)]
        whole = dominated_volume(line, (6.0, 6.0))
        self.assertGreater(dominated_volume(found.goals, (6.0, 6.0)), 0.97 * whole)
        # Other units of the limits change nothing.
        other = minimize_goals(
            lambda x: x,
            [(0.1, 10.0)] * 2,
            limits=lambda x: (2.0**20 * limits(x)[0], limits(x)[1] / 2.0**20),
            designs=30,
            evaluations=4000,
            seed=1,
        )
        self.assertEqual(other.designs, found.designs)
        for wrong in (lambda x: (1.0,), lambda x: (math.nan,)):
            with self.assertRaises(ValueError):
                minimize_goals(
                    lambda x: x,
                    [(0, 1)] * 2,
                    limits=wrong,
                    designs=5,
                    evaluations=20,
                    seed=1,
                )

    def test_wrong_input(self) -> None:
        """Goals must be finite and more than one."""
        with self.assertRaises(ValueError):
            minimize_goals(lambda x: (x[0],), [(0, 1)])
        with self.assertRaises(ValueError):
            minimize_goals(lambda x: (x[0], math.nan), [(0, 1)])
        with self.assertRaises(ValueError):
            minimize_goals(lambda x: (x[0], x[0]), [(1, 0)])


class EvolutionTests(unittest.TestCase):
    """The search with a moving cloud."""

    def test_badly_scaled(self) -> None:
        """A long ellipsoid that is turned costs as much as one along the axes."""
        rng, n = random.Random(7), 5
        table = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(i):
                share = math.fsum(
                    a * b for a, b in zip(table[i], table[j], strict=True)
                )
                table[i] = [
                    a - share * b for a, b in zip(table[i], table[j], strict=True)
                ]
            size = math.hypot(*table[i])
            table[i] = [v / size for v in table[i]]

        def plain(x: tuple[float, ...]) -> float:
            """Return a function that is a million times steeper in one direction."""
            return math.fsum(10.0 ** (6 * i / (n - 1)) * v * v for i, v in enumerate(x))

        def turned(x: tuple[float, ...]) -> float:
            """Return the same after a rotation."""
            return plain(
                tuple(
                    math.fsum(a * b for a, b in zip(row, x, strict=True))
                    for row in table
                )
            )

        counts = []
        for function in (plain, turned):
            found = evolve(function, (3.0,) * n, 1.0, goal=1e-9, seed=3)
            self.assertEqual(found.status, "goal")
            self.assertLessEqual(found.value, 1e-9)
            self.assertAlmostEqual(function(found.x), found.value)
            counts.append(found.evaluations)
        self.assertLess(max(counts), 2600)
        self.assertLess(max(counts) / min(counts), 1.5)

    def test_order_is_all_that_counts(self) -> None:
        """A rising function of the values changes nothing."""
        ball = lambda x: math.fsum((v - 1.0) ** 2 for v in x)  # noqa: E731
        one = evolve(ball, (0.0,) * 4, 0.5, max_evaluations=400, seed=5)
        two = evolve(
            lambda x: math.log(1e-300 + ball(x)), (0.0,) * 4, 0.5,
            max_evaluations=400, seed=5,
        )  # fmt: skip
        self.assertEqual(one.x, two.x)
        self.assertEqual(one.status, "limit")

    def test_bounds(self) -> None:
        """An answer at the border is found, and no point lies outside."""
        seen = []

        def function(x: tuple[float, ...]) -> float:
            """Return a function whose lowest value lies outside of the bounds."""
            seen.append(x)
            return (x[0] - 3.0) ** 2 + (x[1] + 1.0) ** 2 + x[2] ** 2

        found = evolve(function, (0.5, 0.5, 0.5), 0.3, bounds=[(0.0, 1.0)] * 3, seed=1)
        for a, b in zip(found.x, (1.0, 0.0, 0.0), strict=True):
            self.assertAlmostEqual(a, b, places=5)
        self.assertTrue(all(0.0 <= v <= 1.0 for x in seen for v in x))

    def test_border_and_inside(self) -> None:
        """One unknown at a border does not disturb the others."""

        def function(x: tuple[float, ...]) -> float:
            """Return a function with one unknown at its bound."""
            rest = math.fsum((v - 0.7) ** 2 for v in x[2:])
            return (x[0] - 3.0) ** 2 - 4.0 + 1e3 * (x[1] - 0.3) ** 2 + rest

        for seed in range(5):
            found = evolve(
                function, (0.5,) * 6, 0.3, bounds=[(0.0, 1.0)] * 6, goal=1e-9, seed=seed
            )
            self.assertEqual(found.status, "goal")

    def test_many_valleys(self) -> None:
        """Restarts with larger clouds find the lowest of many valleys."""

        def waves(x: tuple[float, ...]) -> float:
            """Return a bowl with many small valleys."""
            return math.fsum(v * v + 10.0 * (1.0 - math.cos(math.tau * v)) for v in x)

        once = evolve(waves, (3.3, -2.7, 2.2), 1.0, goal=1e-8, seed=2)
        found = evolve(waves, (3.3, -2.7, 2.2), 1.0, goal=1e-8, seed=2, restarts=6)
        self.assertGreater(once.value, 0.5)
        self.assertEqual(found.status, "goal")

    def test_values_that_are_missing(self) -> None:
        """Points without a value are avoided."""
        found = evolve(
            lambda x: math.nan if x[0] < 0.0 else x[0] + x[1] ** 2,
            (2.0, 2.0),
            0.5,
            seed=4,
            goal=1e-6,
        )
        self.assertEqual(found.status, "goal")
        with self.assertRaises(ValueError):
            evolve(lambda x: math.inf, (0.0, 0.0), 1.0, max_evaluations=50)


if __name__ == "__main__":
    unittest.main()
