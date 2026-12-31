"""Exponentials of matrices, also of those whose squares lose all digits."""

import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction

from uncertis.core.kernels import use_kernels
from uncertis.numerics.linalg import matrix_exponential
from uncertis.numerics.linalg._exponential import (
    exponential_by_triangle,
    squared_series,
)
from uncertis.numerics.linalg.nonsymmetric import _prepared, balance

MODES = ("on", "off")
UNIT = 2.0**-53
BITS = 1600

Matrix = Sequence[Sequence[float | Fraction]]


def exact(matrix: Matrix) -> list[list[float]]:
    """Return ``exp(M)`` from whole numbers of about 500 digits."""
    one = 1 << BITS
    size = len(matrix)
    norm = max(sum(abs(float(v)) for v in row) for row in matrix)
    turns = max(0, math.frexp(norm)[1] + 6)
    small = [[int(Fraction(v) * one) >> turns for v in row] for row in matrix]

    def times(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
        columns = list(zip(*b, strict=True))
        return [
            [sum(x * y for x, y in zip(row, c, strict=True)) >> BITS for c in columns]
            for row in a
        ]

    term = [[one * (i == j) for j in range(size)] for i in range(size)]
    total = [row[:] for row in term]
    for k in range(1, 170):  # The norm is below 1/64, and 64^170 170! above 2^2000.
        term = [[v // k for v in row] for row in times(term, small)]
        total = [
            [a + b for a, b in zip(*rows, strict=True)]
            for rows in zip(total, term, strict=True)
        ]
    for _ in range(turns):
        total = times(total, total)
    return [[v / one for v in row] for row in total]


def length(rows: Sequence[Sequence[float]]) -> float:
    """Return the Frobenius norm."""
    return math.hypot(*(v for row in rows for v in row))


def difference(
    a: Sequence[Sequence[float]], b: Sequence[Sequence[float]], units: Sequence[float]
) -> float:
    """Return the length of ``D^(-1) (A - B) D``."""
    return length(
        [
            [
                (x - y) / units[i] * units[j]
                for j, (x, y) in enumerate(zip(*rows, strict=True))
            ]
            for i, rows in enumerate(zip(a, b, strict=True))
        ]
    )


def far_from_normal(stream: random.Random, size: int) -> list[list[float]]:
    """Return a stable matrix whose powers are much smaller than those of its norm."""
    strong = 10.0 ** stream.uniform(1.0, 4.5)
    slow = -(10.0 ** stream.uniform(-1.0, 1.5))
    rows = [
        [strong * stream.gauss(0.0, 1.0) if j > i else 0.0 for j in range(size)]
        for i in range(size)
    ]
    for i in range(size):
        rows[i][i] = slow * stream.choice((1.0, 1.0, 1.001, 3.0))
    return turned(stream, rows)


def turned(stream: random.Random, rows: list[list[float]]) -> list[list[float]]:
    """Return a matrix with the same eigenvalues after rotations in random planes."""
    size = len(rows)
    for _ in range(2 * size):
        i, j = sorted(stream.sample(range(size), 2))
        turn = stream.uniform(-3.0, 3.0)
        c, s = math.cos(turn), math.sin(turn)
        for row in rows:
            row[i], row[j] = c * row[i] - s * row[j], s * row[i] + c * row[j]
        first = [c * a - s * b for a, b in zip(rows[i], rows[j], strict=True)]
        second = [s * a + c * b for a, b in zip(rows[i], rows[j], strict=True)]
        rows[i], rows[j] = first, second
    return rows


def room(
    matrix: list[list[float]], answer: list[list[float]], seed: int, *, times: int = 3
) -> float:
    """Return what the error may be: that of a matrix with rounding errors, or more."""
    stream = random.Random(seed)
    balanced, units = balance(matrix)
    size = len(matrix)
    unit = UNIT * length(balanced)
    near = 0.0
    for _ in range(times):
        moved = [
            [
                Fraction(v)
                + Fraction(unit * stream.gauss(0.0, 1.0) * units[i] / units[j])
                for j, v in enumerate(row)
            ]
            for i, row in enumerate(matrix)
        ]
        near = max(near, difference(exact(moved), answer, units))
    zero = [[0.0] * size for _ in range(size)]
    return near + size * UNIT * difference(answer, zero, units)


class ExponentialTests(unittest.TestCase):
    """The function against arithmetic with many digits."""

    def test_a_double_eigenvalue(self) -> None:
        """``exp(-2 I + c N) = exp(-2) (I + c N)`` if ``N^2 = 0``.

        The squares lose all digits here: the result was twice as large.
        """
        c = 1e6
        for mode in MODES:
            with use_kernels(mode), self.subTest(mode=mode):
                found = matrix_exponential([[c - 2.0, c], [-c, -c - 2.0]])
                size = math.exp(-2.0)
                expected = ((1.0 + c, c), (-c, 1.0 - c))
                for row, other in zip(found, expected, strict=True):
                    for v, w in zip(row, other, strict=True):
                        self.assertAlmostEqual(v / (size * c), w / c, delta=1e-5)

    def test_matrices_far_from_normal(self) -> None:
        """Errors are not much larger than what rounding the matrix changes."""
        stream = random.Random(750)
        lossy = 0
        for turn in range(40):
            matrix = far_from_normal(stream, stream.randint(2, 6))
            answer = exact(matrix)
            allowed = 40.0 * room(matrix, answer, turn)
            units = balance(matrix)[1]
            for mode in MODES:
                with use_kernels(mode), self.subTest(turn=turn, mode=mode):
                    found = matrix_exponential(matrix)
                    self.assertLessEqual(difference(found, answer, units), allowed)
            lossy += squared_series(*_prepared(matrix), 19, math.inf)[1] > 2.0**16
        self.assertGreater(lossy, 15)

    def test_ordinary_matrices_with_units(self) -> None:
        """Units that differ by many powers of ten cost nothing."""
        stream = random.Random(751)
        for turn in range(30):
            size = stream.randint(1, 7)
            units = [10.0 ** stream.uniform(-9.0, 9.0) for _ in range(size)]
            strength = 10.0 ** stream.uniform(-2.0, 1.5)
            matrix = [
                [strength * stream.gauss(0.0, 1.0) * a / b for b in units]
                for a in units
            ]
            answer = exact(matrix)
            allowed = 20.0 * room(matrix, answer, turn)
            for mode in MODES:
                with use_kernels(mode), self.subTest(turn=turn, mode=mode):
                    found = matrix_exponential(matrix)
                    scales = balance(matrix)[1]
                    self.assertLessEqual(difference(found, answer, scales), allowed)

    def test_both_ways_agree(self) -> None:
        """The triangular form gives the same as the squares of ordinary matrices."""
        stream = random.Random(752)
        for turn in range(40):
            size = stream.randint(1, 12)
            matrix = tuple(
                tuple(stream.gauss(0.0, 1.0) for _ in range(size)) for _ in range(size)
            )
            parts = _prepared(matrix)
            found, lost = squared_series(*parts, 19, math.inf)
            other = exponential_by_triangle(*parts)
            with self.subTest(turn=turn):
                self.assertLess(lost, 1e4)
                ones = [1.0] * size
                self.assertLess(difference(found, other, ones), 1e-13 * length(found))

    def test_many_equal_eigenvalues(self) -> None:
        """One block of Jordan, with entries that grow like powers of the time."""
        for size, rate, link in ((5, -3.0, 40.0), (9, -20.0, 7.0), (24, -1.0, 2.0)):
            matrix = [
                [rate if i == j else link if j == i + 1 else 0.0 for j in range(size)]
                for i in range(size)
            ]
            for mode in MODES:
                with use_kernels(mode), self.subTest(size=size, mode=mode):
                    found = matrix_exponential(matrix)
                    for i in range(size):
                        for j in range(size):
                            power = j - i
                            expected = (
                                math.exp(rate) * link**power / math.factorial(power)
                                if power >= 0
                                else 0.0
                            )
                            self.assertAlmostEqual(
                                found[i][j], expected, delta=1e-13 * abs(expected)
                            )

    def test_triangles(self) -> None:
        """Every entry of a triangle has its digits, however strong the coupling is."""
        for matrix in (
            [[-1.0, 1e8], [0.0, -2.0]],
            [[-1.0, 1e7, 3e6], [0.0, -2.0, 1e7], [0.0, 0.0, -3.0]],
            [[0.5, 0.0, 0.0], [2e9, 0.5, 0.0], [-1e9, 5e8, -4.0]],
        ):
            answer = exact(matrix)
            for mode in MODES:
                with use_kernels(mode), self.subTest(matrix=matrix, mode=mode):
                    found = matrix_exponential(matrix)
                    for row, other in zip(found, answer, strict=True):
                        for v, w in zip(row, other, strict=True):
                            self.assertAlmostEqual(v, w, delta=2e-14 * abs(w))

    def test_one_number(self) -> None:
        """A matrix with one entry, from the smallest results to the largest ones."""
        for x in (-740.0, -300.0, -1.0, -1e-9, 0.0, 1e-320, 0.5, 1.0, 100.0, 709.0):
            for mode in MODES:
                with use_kernels(mode), self.subTest(x=x, mode=mode):
                    found = float(matrix_exponential([[x]])[0][0])
                    size = max(1.0, abs(x))
                    self.assertLessEqual(
                        abs(found - math.exp(x)), 1e-15 * size * math.exp(x) + 5e-324
                    )

    def test_matrices_of_any_size(self) -> None:
        """Very large and very small entries, with and without a finite result."""
        for mode in MODES:
            with use_kernels(mode), self.subTest(mode=mode):
                self.assertEqual(
                    matrix_exponential([[0.0, 1e200], [0.0, 0.0]]),
                    ((1.0, 1e200), (0.0, 1.0)),
                )
                self.assertEqual(matrix_exponential([[-1e300]]), ((0.0,),))
                self.assertEqual(
                    matrix_exponential([[-1e9, 1.0], [0.0, -1e9]]),
                    ((0.0, 0.0), (0.0, 0.0)),
                )
                for matrix in (
                    [[710.0]],
                    [[800.0, -900.0], [900.0, 800.0]],
                    [
                        [1000.0, 3000.0, -500.0],
                        [-3000.0, 1000.0, 2.0],
                        [40.0, 3.0, 9.0],
                    ],
                    [[0.0, 1e200], [1e200, 0.0]],
                ):
                    with self.assertRaisesRegex(OverflowError, "leaves the range"):
                        matrix_exponential(matrix)

    def test_larger_matrices(self) -> None:
        """Turned blocks of Jordan with twelve rows."""
        for rate, link in ((-30.0, 60.0), (-100.0, 60.0)):
            matrix = turned(
                random.Random(753),
                [
                    [rate if i == j else link if j == i + 1 else 0.0 for j in range(12)]
                    for i in range(12)
                ],
            )
            answer = exact(matrix)
            units = balance(matrix)[1]
            allowed = 10.0 * room(matrix, answer, 0, times=1)
            for mode in MODES:
                with use_kernels(mode), self.subTest(rate=rate, mode=mode):
                    found = matrix_exponential(matrix)
                    self.assertLessEqual(difference(found, answer, units), allowed)


class LossTests(unittest.TestCase):
    """The size of the squares shows what they lose."""

    def test_normal_matrices_lose_nothing(self) -> None:
        """Symmetric matrices, turns, and rates of jumps."""
        for size in (2, 3, 6):
            symmetric = [
                [-30.0 / (1 + abs(i - j)) - 50.0 * (i == j) for j in range(size)]
                for i in range(size)
            ]
            turning = [
                [100.0 / (1 + i + j) * ((i > j) - (i < j)) for j in range(size)]
                for i in range(size)
            ]
            for matrix in (symmetric, turning):
                for mode in MODES:
                    with use_kernels(mode), self.subTest(size=size, mode=mode):
                        found = squared_series(*_prepared(matrix), 19, math.inf)
                        self.assertLess(found[1], 1.0 + 1e-12)

    def test_the_loss_of_a_double_eigenvalue(self) -> None:
        """The factors of the squares follow from a formula.

        ``exp(h (-r I + c N)) = exp(-r h) (I + h c N)`` for ``N = [[1, 1], [-1, -1]]``,
        so the sum of its squares is ``exp(-2 r h) (2 + (2 h c)^2)``.
        """
        c = 1000.0
        for rate in (1.0, 700.0):  # The last squares are below the smallest float.
            balanced, units, size = _prepared(((c - rate, c), (-c, -c - rate)))
            self.assertEqual(units, (0, 0))
            turns = math.frexp(2.0 * c + rate)[1] + 1
            expected = 1.0
            for k in range(turns, 0, -1):
                a, b = (2.0 + (2.0 * c / 2.0**m) ** 2 for m in (k, k - 1))
                expected *= max(1.0, a / math.sqrt(2.0 * b))
            for mode in MODES:
                with use_kernels(mode), self.subTest(rate=rate, mode=mode):
                    lost = squared_series(balanced, units, size, 19, math.inf)[1]
                    self.assertAlmostEqual(lost / expected, 1.0, delta=1e-6)
                    early = squared_series(balanced, units, size, 19, 100.0)[1]
                    self.assertTrue(100.0 < early < lost)


if __name__ == "__main__":
    unittest.main()
