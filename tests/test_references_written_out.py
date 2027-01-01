"""References for functions whose claims compared them only with themselves.

A test that compares two results of one function, such as its value in bits with that
in nats, holds for many wrong functions too. Each test below writes the value out.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from uncertis.engineering.risk.sequential.contextual_bandits import (
    simulate_linear_bandit,
)
from uncertis.numerics.lie import named_algebra
from uncertis.numerics.lie.series import group_law
from uncertis.numerics.pde import (
    Goal,
    WeakForm,
    evaluate_goal,
    rectangle_mesh,
    solve_weak_form,
)
from uncertis.stats.causal.effects import fit_propensity_scores
from uncertis.stats.multivariate import largest_eigenvalue_test
from uncertis.uq.validation.scoring import brier_score

Square = list[list[Fraction]]


def product(a: Square, b: Square) -> Square:
    """Multiply two square tables of fractions."""
    columns = list(zip(*b, strict=True))
    return [
        [sum(x * y for x, y in zip(row, column, strict=True)) for column in columns]
        for row in a
    ]


def series(a: Square, weights: list[Fraction]) -> Square:
    """Return ``w_0 1 + w_1 a + w_2 a^2 + ...``."""
    size = len(a)
    power: Square = [[Fraction(i == j) for j in range(size)] for i in range(size)]
    total: Square = [[Fraction(0)] * size for _ in range(size)]
    for weight in weights:
        total = [
            [t + weight * p for t, p in zip(one, two, strict=True)]
            for one, two in zip(total, power, strict=True)
        ]
        power = product(power, a)
    return total


class WrittenOutTests(unittest.TestCase):
    """Values by matrices, sums and formulas of the tests."""

    def test_group_law_by_matrices(self) -> None:
        """In ``n(5)`` the exponential and the logarithm are sums of five terms."""
        places = list(itertools.combinations(range(5), 2))
        algebra = named_algebra("n(5)")
        self.assertEqual(algebra.names, tuple(f"e{i + 1}{j + 1}" for i, j in places))
        rng = random.Random(4)

        def table(x: list[Fraction]) -> Square:
            """Return the matrix with the entries ``x`` above its diagonal."""
            found = [[Fraction(0)] * 5 for _ in range(5)]
            for (i, j), value in zip(places, x, strict=True):
                found[i][j] = value
            return found

        exponential = [Fraction(1, math.factorial(k)) for k in range(5)]
        for _ in range(3):
            x, y = (
                [Fraction(rng.randint(-6, 6), rng.randint(1, 4)) for _ in places]
                for _ in range(2)
            )
            both = product(series(table(x), exponential), series(table(y), exponential))
            for i in range(5):
                both[i][i] -= 1
            # log(1 + a) = a - a^2/2 + a^3/3 - a^4/4, and a^5 = 0.
            logarithm = series(
                both,
                [Fraction(0), *(Fraction((-1) ** (k + 1), k) for k in range(1, 5))],
            )
            want = tuple(logarithm[i][j] for i, j in places)
            self.assertEqual(group_law(algebra, x, y), want)

    def test_brier_score_by_fractions(self) -> None:
        """The score is the mean of the squared differences."""
        rng = random.Random(7)
        forecasts = [rng.random() for _ in range(40)]
        outcomes = [rng.random() < 0.4 for _ in forecasts]
        squares = [
            (Fraction(f) - int(o)) ** 2
            for f, o in zip(forecasts, outcomes, strict=True)
        ]
        self.assertAlmostEqual(
            brier_score(forecasts, outcomes), float(sum(squares) / 40), places=15
        )
        self.assertEqual(brier_score([1.0, 0.0, 0.25], [1, 0, 1]), 0.1875)

    def test_scores_of_two_groups(self) -> None:
        """With one covariate of two values the scores are the shares of the groups."""
        groups = [0.0] * 30 + [1.0] * 50
        treated = [k < 12 for k in range(30)] + [k < 35 for k in range(50)]
        scores = fit_propensity_scores([[g] for g in groups], treated).scores
        for group, score in zip(groups, scores, strict=True):
            self.assertAlmostEqual(score, 35 / 50 if group else 12 / 30, places=10)

    def test_largest_eigenvalue_by_the_published_point(self) -> None:
        """The 95 percent point of Tracy and Widom's first law is 0.9793."""
        n, p = 39, 12  # one observation less, because the mean was removed
        first, second = math.sqrt(n - 0.5), math.sqrt(p - 0.5)
        center = (first + second) ** 2
        spread = (first + second) * (1.0 / first + 1.0 / second) ** (1.0 / 3.0)
        found = largest_eigenvalue_test(5.0, 40, 12, noise_variance=2.5)
        self.assertAlmostEqual(
            found.statistic, (5.0 * n / 2.5 - center) / spread, places=12
        )
        # The published point has four decimal places.
        self.assertAlmostEqual(
            (found.threshold * n / 2.5 - center) / spread, 0.9793, delta=5e-5
        )

    def test_regret_by_the_contexts(self) -> None:
        """Without noise every reward and the lost reward follow from the contexts."""
        rows = ((1.0, 0.0, 0.5), (0.0, 1.0, -0.5), (-1.0, 0.2, 0.0))
        seen: list[list[tuple[float, ...]]] = []

        def contexts(rng: random.Random) -> list[tuple[float, ...]]:
            """Return one vector of features for every arm and keep it."""
            drawn = [tuple(rng.gauss(0.0, 1.0) for _ in range(3)) for _ in rows]
            seen.append(drawn)
            return drawn

        run = simulate_linear_bandit(
            "uniform", rows, 200, noise_sd=0.0, context_sampler=contexts, seed=3
        )
        lost = 0.0
        for number, features in enumerate(seen):
            means = [
                math.fsum(a * b for a, b in zip(row, x, strict=True))
                for row, x in zip(rows, features, strict=True)
            ]
            chosen = means[run.actions[number]]
            lost += max(means) - chosen
            self.assertAlmostEqual(run.rewards[number], chosen, places=14)
            self.assertAlmostEqual(run.cumulative_regret[number], lost, places=12)
        self.assertEqual(len(seen), 200)

    def test_goals_of_a_straight_solution(self) -> None:
        """The elements hold ``u = 1 - x`` exactly, so sums and flows are known."""
        form = WeakForm(
            lambda x, u, g: [2.5 * g[0], 2.5 * g[1]], fixed={"left": 1.0, "right": 0.0}
        )
        mesh = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (3, 3))
        solution = solve_weak_form(form, mesh)
        goals = (
            (Goal(through={"left": 1.0}), 2.5),
            (Goal(through={"right": 1.0}), -2.5),
            (Goal(volume=lambda x, u, g: u), 0.5),
            (Goal(volume=lambda x, u, g: x[1] * u - g[0]), 1.25),
        )
        for goal, want in goals:
            self.assertAlmostEqual(
                evaluate_goal(solution, form, goal), want, delta=1e-13
            )


if __name__ == "__main__":
    unittest.main()
