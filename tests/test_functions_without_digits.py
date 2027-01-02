"""Functions of matrices whose eigenvalues move far by a rounding error (ADR-0762)."""

from __future__ import annotations

import math
import operator
import random
import unittest
from fractions import Fraction
from typing import Any

from test_matrix_functions import minus, size, times, unit, whole_pair

from uncertis.dynamics.equilibria import find_equilibrium
from uncertis.numerics import admath
from uncertis.numerics.spectral import (
    BranchCutError,
    _digits,
    eigenvalues_with_errors,
    function_derivative,
    functions,
    matrix_function,
    matrix_logarithm,
    matrix_power,
    matrix_sign,
    matrix_square_root,
    spectral_projector,
)
from uncertis.numerics.spectral.schur import triangularized

Rows = list[list[Any]]


def above(stream: random.Random, heads: list[int], top: int, share: int = 1) -> Rows:
    """Return a triangle of whole numbers with a given diagonal."""
    n = len(heads)
    return [
        [
            heads[i] if i == j else share * stream.randint(-top, top) if j > i else 0
            for j in range(n)
        ]
        for i in range(n)
    ]


def exact_exponential(rows: Rows, share: Fraction) -> Rows:
    """Return ``exp(s N)`` for a matrix whose powers become zero."""
    n = len(rows)
    total = power = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for k in range(1, n):
        power = [[v * share / k for v in row] for row in times(power, rows)]
        total = [
            [a + b for a, b in zip(x, y, strict=True)]
            for x, y in zip(total, power, strict=True)
        ]
    return total


def floats(rows: Rows) -> list[list[float]]:
    """Return the entries as floats."""
    return [[float(v) for v in row] for row in rows]


def turned_by_planes(stream: random.Random, rows: Rows) -> list[list[float]]:
    """Return ``Q A Q'`` for a product of rotations, rounded."""
    rows = floats(rows)
    for _ in range(3 * len(rows)):
        i, j = stream.sample(range(len(rows)), 2)
        angle = stream.uniform(-3.0, 3.0)
        c, s = math.cos(angle), math.sin(angle)
        one, two = rows[i], rows[j]
        rows[i] = [c * x - s * y for x, y in zip(one, two, strict=True)]
        rows[j] = [s * x + c * y for x, y in zip(one, two, strict=True)]
        for row in rows:
            row[i], row[j] = c * row[i] - s * row[j], s * row[i] + c * row[j]
    return rows


class ExactResults(unittest.TestCase):
    """Matrices of whole numbers whose functions are known."""

    def test_roots_of_squares(self) -> None:
        """The root of ``R^2`` is ``R``, also where rounding errors decide it."""
        stream, worst, hard = random.Random(5), 0.0, 0
        for n, top in ((3, 300), (3, 1000), (4, 100), (5, 30)):
            for turn in range(60):
                s, back = whole_pair(stream, n)
                heads = [stream.choice((1, 1, 2)) for _ in range(n)]
                root = times(times(s, above(stream, heads, top)), back)
                matrix = floats(times(root, root))
                if max(abs(v) for row in matrix for v in row) >= 2.0**53:
                    continue
                with self.subTest(n=n, top=top, turn=turn):
                    found = matrix_square_root(matrix)
                    error = size(minus(found, root)) / size(root)
                    self.assertLess(error, 1e-3)
                    worst = max(worst, error)
                    hard += error > 1e-9
        self.assertGreater(hard, 5)
        self.assertGreater(worst, 1e-7)

    def test_logarithms_and_powers(self) -> None:
        """``exp(N)`` has the logarithm ``N`` if a power of ``N`` is zero."""
        stream = random.Random(6)
        answered = refused = hard = 0
        for n, top in ((3, 300), (4, 10), (4, 60), (5, 4), (5, 12)):
            for turn in range(40):
                s, back = whole_pair(stream, n)
                share = math.factorial(n - 1)
                inner = above(stream, [0] * n, top, share)
                known = times(times(s, inner), back)
                matrix = exact_exponential(known, Fraction(1))
                if max(abs(v) for row in matrix for v in row) >= 2**53:
                    continue
                if size(known) == 0.0:
                    continue
                for name, function, exact in (
                    ("logarithm", matrix_logarithm, known),
                    (
                        "function",
                        lambda a: matrix_function(admath.log, a),
                        known,
                    ),
                    (
                        "power",
                        lambda a: matrix_power(a, 0.25),
                        exact_exponential(known, Fraction(1, 4)),
                    ),
                ):
                    try:
                        found = function(floats(matrix))
                    except (ArithmeticError, ValueError):
                        refused += 1
                        continue
                    answered += 1
                    wanted = floats(exact)
                    error = size(minus(found, wanted)) / size(wanted)
                    with self.subTest(name=name, n=n, top=top, turn=turn):
                        self.assertLess(error, 0.02)
                    hard += error > 1e-9
        self.assertGreater(answered, 300)
        self.assertLess(refused, 0.4 * answered)
        self.assertGreater(hard, 30)

    def test_signs_and_projections(self) -> None:
        """``S diag(A, B) S^-1`` has the projection ``S diag(I, 0) S^-1``."""
        stream = random.Random(14)
        errors: tuple[list[float], list[float]] = ([], [])
        for n, top in ((3, 3000), (4, 1000), (5, 300)):
            for turn in range(40):
                k = stream.randint(1, n - 1)
                heads = [
                    -stream.choice((1, 1, 2)) if i < k else stream.choice((1, 1, 3))
                    for i in range(n)
                ]
                middle = above(stream, heads, top)
                for row in middle[:k]:
                    row[k:] = [0] * (n - k)
                s, back = whole_pair(stream, n)
                one, two = whole_pair(stream, n)
                s, back = times(s, one), times(two, back)
                matrix = floats(times(times(s, middle), back))
                chosen = [[int(i == j < k) for j in range(n)] for i in range(n)]
                known = times(times(s, chosen), back)
                sign = minus(unit(n), [[2 * v for v in row] for row in known])
                with self.subTest(n=n, top=top, turn=turn):
                    found = spectral_projector(matrix, lambda z: z.real < 0.0)
                    errors[0].append(size(minus(found, known)) / size(known))
                    found = matrix_sign(matrix)
                    errors[1].append(size(minus(found, sign)) / size(sign))
                    self.assertLess(max(errors[0][-1], errors[1][-1]), 1e-4)
        for name, numbers in zip(("projection", "sign"), errors, strict=True):
            with self.subTest(name=name):  # Without corrections the middle is 1e-7.
                self.assertLess(sorted(numbers)[len(numbers) // 2], 1e-11)

    def test_logarithms_without_a_digit(self) -> None:
        """Even corrected ones have errors of 0.35 and 0.27 of their size."""
        balanced = ((-3762, -5016, 2378), (4002, 5336, -1390), (-4722, -6296, -1574))
        given = (  # Its change is 0.18 of it, and 26 times as large in these units.
            *((396, 648, -1440, 1488), (546, 324, -1416, 1260)),
            *((-384, 324, 444, -420), (-582, 0, 1164, -1164)),
        )
        for rows in (balanced, given):
            matrix = floats(exact_exponential([list(v) for v in rows], Fraction(1)))
            for function in (
                matrix_logarithm,
                lambda a: matrix_function(admath.log, a),
            ):
                with self.assertRaisesRegex(ArithmeticError, "no digit"):
                    function(matrix)

    def test_a_group_of_small_eigenvalues(self) -> None:
        """Seven equal eigenvalues far below the size of a matrix are no zeros."""
        stream, errors, n = random.Random(7), [], 7
        for turn in range(60):
            chain = [
                [
                    0.125 * (i == j) + stream.choice((-1, 0, 1, 2)) * (j == i + 1)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            chain[stream.randrange(2, n - 2)][n - 2] = 3.0
            s, back = whole_pair(stream, n)
            root = floats(times(times(s, chain), back))
            with self.subTest(turn=turn):
                found = matrix_square_root(times(root, root))
                errors.append(size(minus(found, root)) / size(root))
                self.assertLess(errors[-1], 0.02)
        errors.sort()
        self.assertLess(errors[len(errors) // 2], 1e-10)  # Without corrections 3e-8

    def test_a_singular_matrix(self) -> None:
        """An eigenvalue zero stays zero while the rest is corrected."""
        stream, errors = random.Random(8), []
        for turn in range(120):
            n = stream.choice((3, 4))
            heads = [0, *(stream.choice((1, 2)) for _ in range(n - 1))]
            stream.shuffle(heads)
            s, back = whole_pair(stream, n)
            root = times(times(s, above(stream, heads, 200)), back)
            matrix = floats(times(root, root))
            if max(abs(v) for row in matrix for v in row) >= 2.0**53:
                continue
            with self.subTest(turn=turn):
                error = size(minus(matrix_square_root(matrix), root)) / size(root)
                self.assertLess(error, 1e-3)
                errors.append(error)
        errors.sort()
        self.assertLess(errors[len(errors) // 2], 1e-12)  # Without corrections 1e-7


class Sides(unittest.TestCase):
    """The side of a line on which an eigenvalue lies."""

    def system(self, stream: random.Random) -> tuple[list[list[float]], int]:
        """Return a position and a speed with other states that decay, turned."""
        n = stream.choice((3, 4, 5, 6))
        rows = [[0.0] * n for _ in range(n)]
        rows[0][1] = 1.0
        for i in range(2, n):
            rows[i][i] = -stream.uniform(0.1, 3.0)
            rows[1][i] = stream.gauss(0.0, 1.0)
        return turned_by_planes(stream, rows), n

    def test_positions_and_speeds(self) -> None:
        """Their two eigenvalues zero are computed as numbers of about ``1e-8``."""
        stream, far = random.Random(9), 0
        for turn in range(40):
            rows, n = self.system(stream)
            values = [row[i] for i, row in enumerate(triangularized(rows)[0])]
            far += max(abs(v) for v in sorted(values, key=abs)[:2]) > 1e-10
            with self.subTest(turn=turn):
                with self.assertRaisesRegex(BranchCutError, "rounding error"):
                    matrix_sign(rows)
                with self.assertRaisesRegex(ArithmeticError, "rounding error"):
                    spectral_projector(rows, lambda z: z.real < 0.0)
                found = spectral_projector(rows, lambda z: z.real < -0.05)
                self.assertLess(size(minus(times(found, found), found)), 1e-10)
                trace = sum(row[i] for i, row in enumerate(found))
                self.assertAlmostEqual(trace, n - 2, places=9)
        self.assertGreater(far, 20)

    def test_eigenvalues_with_errors(self) -> None:
        """The errors reach the exact values, and those of single ones are small."""
        stream, close = random.Random(12), 0
        for turn in range(40):
            rows, _ = self.system(stream)
            with self.subTest(turn=turn):
                pairs = sorted(eigenvalues_with_errors(rows), key=lambda p: abs(p[0]))
                for value, error in pairs[:2]:
                    self.assertLessEqual(abs(value), error)
                    close += abs(value) > 1e-3 * error
                self.assertLess(max((error for _, error in pairs[2:]), default=0), 1e-9)
        self.assertGreater(close, 40)
        for _, error in eigenvalues_with_errors(((1.0, 0.0), (0.0, 3.0)), 1e-3):
            self.assertAlmostEqual(error, 1e-3)
        for change in (-1.0, math.nan):
            with self.assertRaisesRegex(ValueError, "finite and not negative"):
                eigenvalues_with_errors(((1.0,),), change)
        self.assertEqual(eigenvalues_with_errors(((0.0,),)), ((0.0, 0.0),))

    def test_equilibria(self) -> None:
        """A body that nothing holds is neither stable nor unstable."""
        stream, below = random.Random(13), 0
        for turn in range(40):
            rows, n = self.system(stream)

            def field(x: Any, _: Any, a: Any = rows) -> Any:
                return [sum(map(operator.mul, row, x)) for row in a]

            found = find_equilibrium(field, (0.0,) * n, 0.0)
            below += all(v.real < 0.0 for v in found.eigenvalues)
            with self.subTest(turn=turn):
                self.assertFalse(found.stable)
                self.assertEqual(found.unstable, 0)
                self.assertEqual(len(found.margins), n)
        self.assertGreater(below, 3)

    def test_a_long_chain_beside_nothing(self) -> None:
        """Eight equal eigenvalues move by 0.01, and the border is far away."""
        stream = random.Random(10)
        n = 8
        chain = [
            [-1.0 * (i == j) + 1.0 * (j == i + 1) for j in range(n)] for i in range(n)
        ]
        rows = turned_by_planes(stream, chain)
        values = [row[i] for i, row in enumerate(triangularized(rows)[0])]
        self.assertGreater(max(abs(v + 1.0) for v in values), 1e-3)
        self.assertEqual(floats(matrix_sign(rows)), [[-v for v in r] for r in unit(n)])
        found = spectral_projector(rows, lambda z: z.real < 0.0)
        self.assertEqual(floats(found), unit(n))
        with self.assertRaisesRegex(ArithmeticError, "rounding error"):
            spectral_projector(rows, lambda z: z.real < -1.0)

    def test_an_estimate_that_is_too_large(self) -> None:
        """The product of two lengths says 13, and the resolvent less than one."""
        rows = [
            *([-1.0, 0.0, -900.0, -300.0], [0.0, -1.0, 300.0, 0.0]),
            *([0.0, 0.0, -301.0, -300.0], [0.0, 0.0, 300.0, 299.0]),
        ]
        t, _ = triangularized([[complex(v) for v in row] for row in rows])
        change = 4.0 * _digits.rounding(t)
        reach = [_digits.wandering(t, i, change) for i in range(4)]
        self.assertGreater(max(reach), 2.0)
        self.assertEqual(floats(matrix_sign(rows)), [[-v for v in r] for r in unit(4)])

    def test_how_far_an_eigenvalue_moves(self) -> None:
        """A chain of ``k`` vectors gives the root of the order ``k``."""
        for k in (1, 2, 3, 5):
            for coupling in (1.0, 100.0):
                chain = [
                    [complex((i == j) + coupling * (j == i + 1)) for j in range(k)]
                    for i in range(k)
                ]
                expected = (1e-15 * coupling ** (k - 1)) ** (1.0 / k)
                for i in range(k):
                    found = _digits.wandering(chain, i, 1e-15)
                    self.assertGreater(found, 0.9 * expected)
                    self.assertLess(found, 3.0 * expected)

    def test_one_eigenvalue_of_a_complex_matrix(self) -> None:
        """A rounding error moves it over the cut; a pair of a real matrix stays."""
        rows = [[-1.0 + 1e-6j, 1e7 + 0.0j], [0.0j, 2.0 + 0.0j]]
        one = [[0.6, 0.8], [-0.8, 0.6]]
        moved = times(times(one, rows), [list(v) for v in zip(*one, strict=True)])
        for function in (
            matrix_logarithm,
            matrix_square_root,
            lambda a: matrix_power(a, 0.5),
        ):
            with self.assertRaisesRegex(BranchCutError, "rounding error"):
                function(moved)
        pair = [[-1.0, 1e-7], [-1e-7, -1.0]]
        found = matrix_square_root(pair)
        self.assertLess(size(minus(times(found, found), pair)), 1e-14)


class Changes(unittest.TestCase):
    """The change of a function by a change of its triangle."""

    def test_against_the_derivative_from_blocks(self) -> None:
        """Roots, logarithms and powers, for matrices without hard eigenvalues."""
        stream = random.Random(11)
        third = 1.0 / 3.0
        for turn in range(20):
            n = stream.choice((2, 3, 4))
            t = [
                [
                    complex(
                        stream.uniform(0.5, 4.0) if i == j else stream.gauss(0.0, 1.0)
                    )
                    if j >= i
                    else 0.0j
                    for j in range(n)
                ]
                for i in range(n)
            ]
            change = [[complex(stream.gauss(0.0, 1.0)) for _ in t] for _ in t]
            roots = functions._roots(t) or [functions._triangular_root(t)]
            logarithm = functions._triangular_logarithm(t, roots)
            step = _digits.change_of_logarithm(roots, change, functions._GAUSS)
            for name, found, function in (
                ("root", _digits.change_of_root(roots[0], change), admath.sqrt),
                ("logarithm", step, admath.log),
                (
                    "power",
                    _digits.change_of_power(logarithm, step, third),
                    lambda x: x**third,
                ),
            ):
                with self.subTest(turn=turn, name=name):
                    exact = function_derivative(function, t, change)
                    # The sum for a power leaves out terms of the fourth order.
                    allowed = 1e-4 if name == "power" else 1e-11
                    self.assertLess(size(minus(found, exact)), allowed * size(exact))


if __name__ == "__main__":
    unittest.main()
