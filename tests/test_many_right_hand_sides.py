"""Many right-hand sides at once give the bits of the solves one by one (ADR-0710).

The references are the definitions written out: elimination of the matrix with one
right-hand side beside it, and one exact sum per component of a triangular system.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from uncertis.numerics.linalg import PythonBackend, dense

Rows = tuple[tuple[float, ...], ...]
Many = Callable[[Any, Any], Any]

#: The function for one vector, the one for many, and the shape of the matrix.
PAIRS: tuple[tuple[Many, Many, str], ...] = (
    (dense.solve_lower, dense.solve_lower_many, "lower"),
    (dense.solve_upper, dense.solve_upper_many, "upper"),
    (dense.cholesky_solve, dense.cholesky_solve_many, "lower"),
    (dense.lu_solve, dense.lu_solve_many, "full"),
)


def rows(stream: random.Random, m: int, n: int, spread: int = 0) -> Rows:
    """Return a random matrix; ``spread`` widens the range of the exponents."""
    return tuple(
        tuple(
            stream.gauss(0.0, 1.0) * 10.0 ** stream.randint(-spread, spread)
            for _ in range(n)
        )
        for _ in range(m)
    )


def shaped(matrix: Rows, shape: str) -> Rows:
    """Return a triangle of a matrix with zeros in the other one, or all of it."""
    if shape == "full":
        return matrix
    return tuple(
        tuple(
            v if j == i or (j > i) == (shape == "upper") else 0.0
            for j, v in enumerate(row)
        )
        for i, row in enumerate(matrix)
    )


def bits(value: Any) -> Any:
    """Return a nested result with every number in hexadecimal notation."""
    if isinstance(value, float):
        return "nan" if value != value else value.hex()
    return tuple(bits(v) for v in value)


def result(call: Callable[[], Any]) -> Any:
    """Return the bits of a result, or the error with its text."""
    try:
        return bits(call())
    except (ArithmeticError, LookupError, TypeError, ValueError) as error:
        return type(error), str(error)


def eliminated(matrix: Sequence[Sequence[float]], side: Sequence[float]) -> list[float]:
    """Solve by Gaussian elimination as it stands in a textbook."""
    n = len(matrix)
    work = [[*row, b] for row, b in zip(matrix, side, strict=True)]
    for k in range(n):
        best = max(range(k, n), key=lambda i: abs(work[i][k]))
        work[k], work[best] = work[best], work[k]
        for i in range(k + 1, n):
            ratio = work[i][k] / work[k][k]
            if ratio != 0.0:
                for j in range(k, n + 1):
                    work[i][j] = work[i][j] - ratio * work[k][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = math.fsum(work[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (work[i][n] - total) / work[i][i]
    return x


class ManyRightHandSides(unittest.TestCase):
    """The functions for many vectors against those for one."""

    def test_same_bits_for_every_size_and_number(self) -> None:
        """Also for no vector at all, and for more points than dimensions."""
        stream = random.Random(710)
        for one, many, shape in PAIRS:
            for _ in range(120):
                n = stream.choice((1, 2, 3, 4, 7, 8, 9, 13))
                count = stream.choice((0, 1, 2, 4, 5, 8, 11, 21, 40))
                spread = stream.choice((0, 0, 3, 120))
                matrix = shaped(rows(stream, n, n, spread), shape)
                sides = rows(stream, count, n, spread)
                self.assertEqual(
                    result(partial(many, matrix, sides)),
                    result(lambda f=one, a=matrix, b=sides: tuple(f(a, v) for v in b)),
                )

    def test_one_vector_beyond_the_range_does_not_spoil_the_others(self) -> None:
        """Infinities, missing numbers and overflow stay in their own solution."""
        stream = random.Random(711)
        for one, many, shape in PAIRS:
            for count in (3, 30):
                matrix = shaped(rows(stream, 3, 3), shape)
                sides = [list(side) for side in rows(stream, count, 3)]
                sides[1][0], sides[2][2] = math.inf, 1.7e308
                expected = tuple(result(partial(one, matrix, b)) for b in sides)
                found = result(partial(many, matrix, sides))
                if any(isinstance(e[0], type) for e in expected):
                    self.assertIsInstance(found[0], type)
                else:
                    self.assertEqual(found, expected)

    def test_an_infinite_component_does_not_spoil_independent_rows(self) -> None:
        """A coefficient that is exactly zero keeps an infinity away."""
        for _, many, _ in PAIRS:
            for count in (1, 30):
                with self.subTest(function=many.__name__, count=count):
                    sides = ((math.inf, 1.0, 2.0),) * count
                    self.assertEqual(many(dense.identity(3), sides), sides)

    def test_errors_are_those_of_a_single_solve(self) -> None:
        """A zero pivot, a vector of another length, a ragged matrix, a text."""
        good = ((2.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 4.0))
        zero = ((2.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 4.0))
        short = ((2.0, 0.0, 0.0), (0.0, 3.0), (0.0, 0.0, 4.0))
        side = (1.0, 2.0, 3.0)
        cases: tuple[tuple[Any, Any], ...] = (
            (zero, side),
            (good, (1.0, 2.0)),
            (good, (1.0, 2.0, 3.0, 4.0)),
            (short, side),
            (good, (1.0, "2", 3.0)),
            (good, (1.0, None, 3.0)),
        )
        for one, many, _ in PAIRS:
            for matrix, wrong in cases:
                for count in (1, 25):
                    with self.subTest(function=many.__name__, count=count, side=wrong):
                        expected = result(partial(one, matrix, wrong))
                        found = result(partial(many, matrix, (wrong,) * count))
                        if isinstance(expected[0], type):
                            self.assertEqual(found, expected)
                        else:
                            self.assertEqual(found, (expected,) * count)

    def test_elimination_follows_the_textbook(self) -> None:
        """The matrix is eliminated once; the bits are those of one elimination each."""
        stream = random.Random(712)
        for _ in range(150):
            n = stream.randint(1, 9)
            matrix, sides = rows(stream, n, n), rows(stream, n, n)
            expected = [eliminated(matrix, side) for side in sides]
            self.assertEqual(bits(dense.lu_solve_many(matrix, sides)), bits(expected))
            self.assertEqual(bits(dense.lu_solve(matrix, sides[0])), bits(expected[0]))

    def test_unit_vectors_give_the_inverse(self) -> None:
        """The solutions are the columns of the inverse."""
        matrix = rows(random.Random(713), 6, 6)
        columns = dense.lu_solve_many(matrix, dense.identity(6))
        product = dense.matmul(matrix, dense.transpose(columns))
        for i, row in enumerate(product):
            for j, value in enumerate(row):
                self.assertAlmostEqual(value, float(i == j), delta=1e-12)

    def test_a_retained_factor_uses_them(self) -> None:
        """``solve_many`` and ``whitened_squared_norms`` keep their bits."""
        stream = random.Random(714)
        root = rows(stream, 4, 4)
        matrix = dense.add(dense.matmul(root, dense.transpose(root)), dense.identity(4))
        factor = PythonBackend().factorize(matrix)
        sides = rows(stream, 30, 4)
        self.assertEqual(
            bits(factor.solve_many(sides)), bits([factor.solve(b) for b in sides])
        )
        self.assertEqual(
            bits(factor.whitened_squared_norms(sides)),
            bits(
                [
                    math.fsum(v * v for v in dense.solve_lower(factor.lower, b))
                    for b in sides
                ]
            ),
        )


if __name__ == "__main__":
    unittest.main()
