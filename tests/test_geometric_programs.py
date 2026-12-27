"""Geometric programs: the best design, its bound and its sensitivities."""

from __future__ import annotations

import math
import random
import unittest
from typing import Any

from uncertis.numerics.optimize import (
    Posynomial,
    minimize_posynomial,
    positive_variables,
    solve_geometric,
)


class DesignTests(unittest.TestCase):
    """Designs that are written as formulas."""

    def test_box(self) -> None:
        """The largest box for a given area of walls and floor."""
        h, w, d = positive_variables("h", "w", "d")
        found = minimize_posynomial(
            1 / (h * w * d),
            [2 * (h * w + h * d) <= 200, w * d <= 50, h / w <= 2, d / w >= 0.5],
        )
        self.assertEqual(found.status, "optimal")
        side = math.sqrt(50)
        for name in "hwd":
            self.assertAlmostEqual(found.values[name], side, delta=1e-6)
        self.assertAlmostEqual(1 / found.value, side**3, delta=1e-5)
        self.assertLessEqual(found.bound, found.value)
        self.assertLess(found.value / found.bound - 1, 2e-9)
        for value, wanted in zip(found.sensitivities, (1, 0.5, 0, 0), strict=True):
            self.assertAlmostEqual(value, wanted, places=6)

    def test_sensitivities_are_derivatives(self) -> None:
        """A limit that is loosened by a little changes the value as announced."""
        x, y = positive_variables("x", "y")

        def best(a: float, b: float) -> float:
            """Return the best value for two limits."""
            return minimize_posynomial(
                x + 2 * y, [1 / (x * y) <= a, x**2 / y <= b], tolerance=1e-11
            ).value

        found = minimize_posynomial(x + 2 * y, [1 / (x * y) <= 2.0, x**2 / y <= 0.5])
        for i, (p, q) in enumerate(((1e-4, 0.0), (0.0, 1e-4))):
            up = best(2.0 * math.exp(p), 0.5 * math.exp(q))
            down = best(2.0 * math.exp(-p), 0.5 * math.exp(-q))
            slope = math.log(up / down) / 2e-4
            self.assertAlmostEqual(found.sensitivities[i], -slope, places=5)

    def test_equations(self) -> None:
        """Two products can be set equal."""
        x, y = positive_variables("x", "y")
        found = minimize_posynomial(x + y, [(x * y).equals(4.0)])
        self.assertAlmostEqual(found.value, 4.0, places=8)
        self.assertAlmostEqual(found.values["x"] * found.values["y"], 4.0, places=11)
        self.assertAlmostEqual(abs(found.sensitivities[0]), 0.5, places=8)
        with self.assertRaises(ValueError):
            minimize_posynomial(x, [(x * y).equals(1), (x**2 * y**2).equals(1)])

    def test_contradiction(self) -> None:
        """The multipliers name the limits that contradict each other."""
        x, y = positive_variables("x", "y")
        found = minimize_posynomial(x, [y <= 50, x * y <= 1.0, y / x >= 0.5, x >= 3.0])
        self.assertEqual(found.status, "infeasible")
        self.assertEqual(found.sensitivities[0], 0.0)
        # The product of the powers of the named limits has no variable left.
        a, b, c = found.sensitivities[1:]
        self.assertAlmostEqual(a, b, places=6)
        self.assertAlmostEqual(c, a + b, places=6)
        self.assertEqual((found.value, found.values), (math.inf, {}))

    def test_quantity_without_a_limit(self) -> None:
        """A quantity that wants to vanish is reported."""
        x, y = positive_variables("x", "y")
        self.assertEqual(minimize_posynomial(x * y, [y >= 2.0]).status, "unbounded")
        self.assertEqual(minimize_posynomial(x + 1 / (x * y), []).status, "unbounded")

    def test_formulas(self) -> None:
        """Formulas follow the rules of algebra."""
        x, y = positive_variables("x", "y")
        values = {"x": 1.7, "y": 0.3}
        cases = [
            ((x + y) ** 2, 4.0),
            (sum([x, 2 * y, 3.0]), 5.3),
            ((x + y) * (x + 2.0) / (x * y), 2.0 * 3.7 / 0.51),
            (x**-0.5 * y, 0.3 / math.sqrt(1.7)),
        ]
        for formula, value in cases:
            self.assertIsInstance(formula, Posynomial)
            self.assertAlmostEqual(formula.at(values), value, places=12)
        for wrong in (
            lambda: x / (x + y),
            lambda: (x + y) ** 0.5,
            lambda: -1.0 * x,
            lambda: x + y >= 1.0,
            lambda: (x + y).equals(1.0),
            lambda: positive_variables("x", "x"),
        ):
            with self.assertRaises(ValueError):
                wrong()
        with self.assertRaises(TypeError):
            x + "y"
        with self.assertRaises(TypeError):
            minimize_posynomial(x, [True])


class SolverTests(unittest.TestCase):
    """The solver with matrices."""

    @staticmethod
    def problem(rng: random.Random, size: int) -> tuple[list[float], list[object]]:
        """Return a random problem with a point inside its limits and a box."""
        inside = [rng.gauss(0, 1) for _ in range(size)]
        limits = []
        for _ in range(rng.randint(1, 6)):
            terms = []
            for _ in range(rng.randint(1, 4)):
                chosen = rng.sample(range(size), rng.randint(1, size))
                terms.append(
                    (
                        rng.gauss(0, 1),
                        tuple((i, rng.choice([-2.0, -0.5, 1.0, 3.0])) for i in chosen),
                    )
                )
            value = math.log(
                sum(math.exp(b + sum(e * inside[i] for i, e in a)) for b, a in terms)
            )
            room = rng.choice([1e-4, 0.5, 2.0])
            limits.append([(b - value - room, a) for b, a in terms])
        for i in range(size):
            limits += [[(-6.0, ((i, 1.0),))], [(-6.0, ((i, -1.0),))]]
        return [rng.gauss(0, 1) for _ in range(size)], limits

    def test_random_problems(self) -> None:
        """Limits hold, the gap is closed, and no nearby point is better."""
        rng = random.Random(4)
        for _ in range(40):
            size = rng.randint(1, 5)
            cost, limits = self.problem(rng, size)
            found = solve_geometric(cost, limits)
            self.assertEqual(found.status, "optimal")
            self.assertLessEqual(abs(found.gap), 1e-9)

            def broken(point: list[float], limits: list[object] = limits) -> float:
                """Return the largest value of a limit."""
                return max(
                    math.log(
                        sum(math.exp(b + sum(e * point[i] for i, e in a)) for b, a in t)
                    )
                    for t in limits
                )

            self.assertLess(broken(list(found.logs)), 0.0)
            for _ in range(60):
                step = 10.0 ** rng.uniform(-6, 0)
                other = [u + step * rng.gauss(0, 1) for u in found.logs]
                if broken(other) <= 0.0:
                    value = sum(c * u for c, u in zip(cost, other, strict=True))
                    self.assertGreaterEqual(value, found.value - 1e-9)

    def test_hidden_contradictions(self) -> None:
        """Contradictions of any size are proved."""
        rng = random.Random(3)
        for _ in range(30):
            size, room = rng.randint(1, 5), rng.choice([1e-3, 0.1, 1.0])
            powers = tuple((i, rng.choice([-2.0, 1.0, 2.0])) for i in range(size))
            back = tuple((i, -e) for i, e in powers)
            limits = [[(room, powers)], [(room, back)]]
            limits += self.problem(rng, size)[1][:3]
            found = solve_geometric([1.0] * size, limits)
            self.assertEqual(found.status, "infeasible")
            self.assertAlmostEqual(math.fsum(found.multipliers), 1.0, places=6)

    def test_limits_that_can_only_just_be_satisfied(self) -> None:
        """Without room between the limits there is a design and no false bound."""
        x, y = positive_variables("x", "y")
        found = minimize_posynomial(x + y, [x <= 1.0, 1.0 <= x, y >= 2.0 * x])
        self.assertEqual(found.status, "stalled")
        self.assertAlmostEqual(found.values["x"], 1.0, places=6)
        self.assertLessEqual(found.bound, 3.0 + 1e-9)
        # An equation says the same and is solved.
        found = minimize_posynomial(x + y, [x.equals(1.0), y >= 2.0 * x])
        self.assertEqual(found.status, "optimal")
        self.assertAlmostEqual(found.value, 3.0, places=8)
        self.assertLessEqual(found.bound, 3.0)

    def test_the_bound_holds_for_a_known_design(self) -> None:
        """No bound lies above the value of a design that is allowed."""
        rng = random.Random(5)
        for _ in range(60):
            names = "abc"[: rng.randint(1, 3)]
            quantities = positive_variables(*names)
            place = {n: 10.0 ** rng.uniform(-6, 6) for n in names}

            def product(
                quantities: Any = quantities, place: Any = place, names: str = names
            ) -> tuple[Any, float]:
                """Return a random product and its value at the known design."""
                powers = [rng.choice((-2, -1, -0.5, 1, 2)) for _ in names]
                factor = 10.0 ** rng.uniform(-9, 9)
                term, value = factor, factor
                for q, n, e in zip(quantities, names, powers, strict=True):
                    term, value = term * q**e, value * place[n] ** e
                return term, value

            limits = []
            for _ in range(rng.randint(1, 3)):
                (first, a), (second, b) = product(), product()
                limits.append(first + second <= (a + b) * rng.choice((1.0, 1.01, 10)))
            for q, n in zip(quantities, names, strict=True):
                limits += [q <= 100.0 * place[n], q >= 0.01 * place[n]]
            (first, a), (second, b) = product(), product()
            found = minimize_posynomial(first + second, limits)
            self.assertIn(found.status, ("optimal", "stalled"))
            self.assertLessEqual(found.bound, (a + b) * (1.0 + 1e-9))

    def test_an_interrupted_search_proves_nothing(self) -> None:
        """Without enough steps nothing is claimed about the limits."""
        limits = [[(2.0, ((0, 1.0),))], [(-1.9, ((0, -1.0),))]]
        for steps in (1, 2):
            found = solve_geometric([1.0], limits, max_iterations=steps)
            self.assertEqual(found.status, "stalled")
        self.assertEqual(solve_geometric([1.0], limits).status, "infeasible")

    def test_known_start(self) -> None:
        """A start inside the limits is used, one outside is refused."""
        limits = [[(0.0, ((0, 1.0),))], [(-2.0, ((0, -1.0),))]]
        found = solve_geometric([1.0], limits, start=[-1.0])
        self.assertAlmostEqual(found.logs[0], -2.0, places=8)
        with self.assertRaises(ValueError):
            solve_geometric([1.0], limits, start=[0.5])

    def test_wrong_arguments(self) -> None:
        """Problems that do not fit together are refused."""
        for cost, limits, options in (
            ([1.0], [[]], {}),
            ([1.0], [[(0.0, ((1, 1.0),))]], {}),
            ([math.nan], [[(0.0, ((0, 1.0),))]], {}),
            ([1.0], [[(0.0, ((0, 1.0),))]], {"equations": [[1.0]]}),
        ):
            with self.assertRaises(ValueError):
                solve_geometric(cost, limits, **options)


if __name__ == "__main__":
    unittest.main()
