"""Statistics of permuted samples against their definitions, in all modes (ADR-0723)."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from array import array
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from uncertis.core._draws import shuffles
from uncertis.core.kernels import use_kernels
from uncertis.stats.descriptive import dependence, distance_correlation
from uncertis.stats.descriptive._pairs import distance_table, mirrored
from uncertis.uq.sensitivity import hsic_indices
from uncertis.uq.sensitivity.hsic import _permuted_inners
from uncertis.uq.validation import energy_distance_test, mmd_squared, mmd_test, shift

MODES = ("off", "on", "check")
UNIT = 2.0**-53


def normal(stream: random.Random, rows: int, columns: int) -> tuple[Any, ...]:
    """Return rows of normal numbers."""
    return tuple(
        tuple(stream.gauss(0.0, 1.0) for _ in range(columns)) for _ in range(rows)
    )


def exact(values: Sequence[Fraction]) -> Fraction:
    """Return a sum without rounding."""
    return sum(values, Fraction(0))


class Tables(unittest.TestCase):
    """Matrices with a number for every pair."""

    def test_distances(self) -> None:
        """Entries are near to the exact ones; the matrix is symmetric."""
        stream = random.Random(1)
        for (n, d), scale in itertools.product(
            ((1, 1), (2, 1), (30, 1), (1, 3), (2, 2), (25, 4)), (1.0, 1e-150, 1e140)
        ):
            points = tuple(
                tuple(scale * v for v in row) for row in normal(stream, n, d)
            )
            tables = []
            for mode in MODES:
                with use_kernels(mode):
                    tables.append(distance_table(points))
            self.assertEqual(tables, tables[:1] * 3)
            for i, j in itertools.product(range(n), repeat=2):
                found = tables[0][i][j]
                self.assertEqual(found, tables[0][j][i])
                squared = exact(
                    [
                        (Fraction(a) - Fraction(b)) ** 2
                        for a, b in zip(points[i], points[j], strict=True)
                    ]
                )
                size = Fraction(found) ** 2
                self.assertLessEqual(abs(size - squared), 8 * Fraction(UNIT) * squared)

    def test_numbers_out_of_range_end_with_the_error_of_python(self) -> None:
        """The square of a very large difference is an error in every mode."""
        for mode in MODES:
            with use_kernels(mode), self.assertRaises(OverflowError):
                distance_table(((1e200, 0.0), (-1e200, 0.0)))

    def test_mirrored(self) -> None:
        """The rows behind the diagonal come back in the columns."""
        self.assertEqual(mirrored([[]]), ((0.0,),))
        self.assertEqual(
            mirrored([[1.0, 2.0], [3.0], []]),
            ((0.0, 1.0, 2.0), (1.0, 0.0, 3.0), (2.0, 3.0, 0.0)),
        )


class Sums(unittest.TestCase):
    """Sums over pairs against rational arithmetic."""

    def compare(
        self, call: Callable[[], Any], expected: Sequence[Fraction], size: Fraction
    ) -> None:
        """Compare a tuple of sums, in all modes, with exact values."""
        results = []
        for mode in MODES:
            with use_kernels(mode):
                results.append(call())
        self.assertEqual(results, results[:1] * 3)
        self.assertEqual(len(results[0]), len(expected))
        for found, value in zip(results[0], expected, strict=True):
            self.assertLessEqual(abs(Fraction(found) - value), size)

    def test_all_sums(self) -> None:
        """Matrices without symmetry, so that rows and columns are not the same."""
        stream = random.Random(2)
        for n, count in ((2, 1), (3, 9), (12, 8), (17, 20)):
            a, b = normal(stream, n, n), normal(stream, n, n)
            orders = tuple(shuffles(stream, tuple(range(n)), count))
            error = Fraction(n**3 * 100 * UNIT)
            of_a = [[Fraction(v) for v in row] for row in a]
            of_b = [[Fraction(v) for v in row] for row in b]
            self.compare(
                lambda a=a, b=b, o=orders: dependence._permuted_products(a, b, o),
                [
                    exact(
                        [
                            of_a[k][i] * of_b[p[k]][p[i]]
                            for k, i in itertools.product(range(n), repeat=2)
                        ]
                    )
                    for p in orders
                ],
                error,
            )
            first = n // 2 + 1
            parts = tuple(p[:first] for p in orders)
            self.compare(
                lambda a=a, o=parts: shift._sums_over_pairs(a, o),
                [
                    exact([of_a[i][j] for i, j in itertools.combinations(p, 2)])
                    for p in parts
                ],
                error,
            )
            upper = tuple(array("d", row[k:]) for k, row in enumerate(a[:-1], 1))
            full = tuple(array("d", row) for row in b)
            self.compare(
                lambda u=upper, f=full, o=orders: tuple(
                    row[0] for row in _permuted_inners((u, u), f, o)
                ),
                [
                    n
                    + 2
                    * exact(
                        [
                            of_a[k][i] * of_b[p[k]][p[i]]
                            for k, i in itertools.combinations(range(n), 2)
                        ]
                    )
                    for p in orders
                ],
                error,
            )


class Tests(unittest.TestCase):
    """The tests themselves."""

    def test_results_do_not_depend_on_the_mode(self) -> None:
        """Statistics and p-values have the same bits."""
        stream = random.Random(3)
        points, others = normal(stream, 30, 3), normal(stream, 26, 3)
        values = [math.sin(p[0]) + 0.2 * p[1] for p in points]
        first = [p[0] for p in points]
        calls: tuple[Callable[[], Any], ...] = (
            lambda: distance_correlation(first, values, permutations=60, seed=1),
            lambda: distance_correlation(points, values, permutations=9, seed=1),
            lambda: hsic_indices(points, values, permutations=60, seed=1),
            lambda: hsic_indices(
                points, values, permutations=20, seed=1, estimator="unbiased"
            ),
            lambda: energy_distance_test(points, others, permutations=60, seed=1),
            lambda: energy_distance_test(first, values, permutations=60, seed=1),
            lambda: mmd_test(points, others, permutations=60, seed=1),
            lambda: mmd_test(points, others, permutations=5, seed=1, bandwidth=0.7),
        )
        for call in calls:
            found = []
            for mode in MODES:
                with use_kernels(mode):
                    found.append(repr(call()))
            self.assertEqual(found, found[:1] * 3)

    def test_the_first_sums_are_those_of_the_given_samples(self) -> None:
        """The observed statistic is the one of the function without a test."""
        stream = random.Random(4)
        a, b = normal(stream, 9, 2), normal(stream, 14, 2)
        tested = mmd_test(a, b, permutations=3, seed=1)
        plain = mmd_squared(a, b)
        self.assertAlmostEqual(tested.statistic, plain, delta=1e-15)

    def test_a_part_with_one_point(self) -> None:
        """One point in the first sample has no pairs."""
        stream = random.Random(5)
        found = energy_distance_test(
            normal(stream, 1, 2), normal(stream, 12, 2), permutations=40, seed=1
        )
        self.assertGreaterEqual(found.p_value, 1 / 41)


if __name__ == "__main__":
    unittest.main()
