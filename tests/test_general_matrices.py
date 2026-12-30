"""The real Schur form and what is built on it (ADR-0736).

The checks do not use the way of the library: products are formed in rational
arithmetic, and equations of Lyapunov are compared with their rational solutions.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from typing import Any

import matrix_helpers
from test_kernels import MODULE

from uncertis.core import use_kernels
from uncertis.numerics.linalg import (
    balance,
    eigen_nonsymmetric,
    eigenvalues_nonsymmetric,
)
from uncertis.numerics.linalg._real_schur import (
    block_roots,
    complex_triangle,
    diagonal_values,
    real_schur,
    schur_vectors,
)
from uncertis.numerics.spectral import schur_form

MODES = ("off", "on", "check") if MODULE is not None else ("off",)
UNIT = 2.0**-53
Matrix = tuple[tuple[float, ...], ...]


def product(a: Any, b: Any) -> list[list[Fraction]]:
    """Return the exact product of two matrices of floats."""
    columns = [[Fraction(v) for v in c] for c in zip(*b, strict=True)]
    return [
        [sum(Fraction(x) * y for x, y in zip(row, c, strict=True)) for c in columns]
        for row in a
    ]


def size(rows: Any) -> float:
    """Return the root of the sum of the squares of all entries."""
    return math.sqrt(math.fsum(float(abs(v)) ** 2 for row in rows for v in row))


def distance(a: Any, b: Any) -> float:
    """Return the size of the difference of two matrices, one of them exact."""
    return size(
        [Fraction(x) - Fraction(y) for x, y in zip(r, s, strict=True)]
        for r, s in zip(a, b, strict=True)
    )


def matrices(count: int, start: int = 0) -> list[Matrix]:
    """Return random matrices of all kinds."""
    return [matrix_helpers.square(random.Random(start + k)) for k in range(count)]


class SchurForms(unittest.TestCase):
    """``A = Q T Q'`` with an orthogonal ``Q`` and small errors."""

    def check(self, a: Matrix, t: Any, turned: Any) -> None:
        """Compare the products with the matrix, all of it in rational arithmetic."""
        n = len(a)
        whole, bound = size(a), 20.0 * (n + 5) * UNIT
        unit = [[float(i == j) for j in range(n)] for i in range(n)]
        q = tuple(zip(*turned, strict=True))
        self.assertLessEqual(distance(product(turned, q), unit), bound * math.sqrt(n))
        left, right = product(a, q), product(q, t)
        self.assertLessEqual(distance(left, right), bound * whole)

    def test_products_and_shape(self) -> None:
        """The form is right to rounding errors, and its blocks have conjugate pairs."""
        for k, a in enumerate(matrices(60)):
            with self.subTest(seed=k):
                scaled, _ = balance(a)
                t, turned = real_schur(scaled, True)
                self.check(scaled, t, turned)
                values = diagonal_values(t)
                for i, row in enumerate(t):
                    self.assertEqual(row[: max(i - 1, 0)], (0.0,) * max(i - 1, 0))
                    if i and row[i - 1] != 0.0:
                        self.assertGreater(values[i - 1].imag, 0.0)
                        self.assertEqual(values[i], values[i - 1].conjugate())
                        self.assertEqual(i > 1 and t[i - 1][i - 2], 0.0 * (i > 1))

    def test_eigenvalues_alone_have_the_same_bits(self) -> None:
        """Only the parts that they need are changed."""
        for k, a in enumerate(matrices(60, 100)):
            with self.subTest(seed=k):
                scaled, _ = balance(a)
                values = diagonal_values(real_schur(scaled, True)[0])
                alone = diagonal_values(real_schur(scaled, False)[0])
                self.assertEqual(values, alone)
                whole = eigen_nonsymmetric(a)[0]
                self.assertEqual(eigenvalues_nonsymmetric(a), whole)

    def test_blocks(self) -> None:
        """The two roots for all signs, and for numbers of very different size."""
        self.assertEqual(block_roots(1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0))
        self.assertEqual(block_roots(3.0, 7.0, 0.0, 1.0), (2.0, 0.0, 0.0))
        self.assertEqual(block_roots(0.0, 1.0, -1.0, 0.0), (0.0, 0.0, 1.0))
        stream = random.Random(3)
        for _ in range(300):
            a, b, c, d = (
                stream.gauss(0.0, 1.0) * 10.0 ** stream.randint(-9, 9) for _ in range(4)
            )
            far, near, turn = block_roots(a, b, c, d)
            exact = [Fraction(v) for v in (a, b, c, d)]
            half = (exact[0] - exact[3]) / 2
            level = half * half + exact[1] * exact[2]
            scale = max(half * half, abs(exact[1] * exact[2]))
            if turn:
                self.assertLess(level, 0)
                self.assertAlmostEqual(far, float(half), delta=1e-15 * abs(half))
                error = Fraction(turn) ** 2 + level
            else:
                # The product of the two distances is -b c, and their sum is a - d.
                error = Fraction(far) * Fraction(near) + exact[1] * exact[2]
                total = Fraction(far) + Fraction(near) - 2 * half
                self.assertLessEqual(abs(total), 4 * scale**0.5 * 1e-15)
            self.assertLessEqual(abs(error), scale * 1e-14)

    def test_the_complex_triangle(self) -> None:
        """It has the eigenvalues of the blocks on its diagonal and the same product."""
        for k, a in enumerate(matrices(40, 200)):
            scaled, _ = balance(a)
            t, turned = real_schur(scaled, True)
            upper, q = complex_triangle(t, turned)
            n = len(a)
            with self.subTest(seed=k):
                self.assertEqual(
                    [row[i] for i, row in enumerate(upper)], diagonal_values(t)
                )
                for i, row in enumerate(upper):
                    self.assertEqual(row[:i], (0j,) * i)
                for i in range(n):
                    for j in range(n):
                        left = sum(scaled[i][m] * q[m][j] for m in range(n))
                        right = sum(q[i][m] * upper[m][j] for m in range(n))
                        self.assertAlmostEqual(left, right, delta=1e-13 * n)

    def test_numbers_near_the_limits(self) -> None:
        """The form of a matrix with entries near the largest and smallest numbers."""
        a = ((1.0, 2.0, 0.5), (-3.0, 1.0, 0.25), (0.5, 0.5, -1.0))
        plain = schur_form(a)
        for exponent in (900, -900, 1021):
            large = [[math.ldexp(v, exponent) for v in row] for row in a]
            found = schur_form(large)
            self.assertEqual(found.unitary, plain.unitary)
            for x, y in zip(found.eigenvalues, plain.eigenvalues, strict=True):
                self.assertEqual(x.real, math.ldexp(y.real, exponent))
                self.assertEqual(x.imag, math.ldexp(y.imag, exponent))


class Eigenvectors(unittest.TestCase):
    """Residuals, and what the vectors promise."""

    def test_residuals(self) -> None:
        """``A x = z x`` to rounding errors of the balanced matrix, for every vector."""
        for k, a in enumerate(matrices(60, 300)):
            scaled, _ = balance(a)
            n, whole = len(a), size(scaled) or 1.0
            t, turned = real_schur(scaled, True)
            vectors = schur_vectors(t, turned, (1.0,) * n)
            for value, x in zip(diagonal_values(t), vectors, strict=True):
                with self.subTest(seed=k, value=value):
                    self.assertAlmostEqual(size([x]), 1.0, delta=1e-14)
                    top = max(x, key=abs)
                    self.assertEqual(top.imag, 0.0)
                    self.assertGreater(top.real, 0.0)
                    if value.imag == 0.0:
                        self.assertEqual({v.imag for v in x}, {0.0})
                    rest = [
                        sum(v * w for v, w in zip(row, x, strict=True)) - value * y
                        for row, y in zip(scaled, x, strict=True)
                    ]
                    self.assertLessEqual(size([rest]), 20.0 * (n + 5) * UNIT * whole)

    def test_matrices_without_a_basis(self) -> None:
        """Equal eigenvalues have nearly the same vector and no missing number."""
        for n in (2, 5, 40):
            shift = [[float(j == i + 1) for j in range(n)] for i in range(n)]
            for mode in MODES:
                with use_kernels(mode), self.subTest(size=n, mode=mode):
                    values, vectors = eigen_nonsymmetric(shift)
                    self.assertEqual(set(values), {0j})
                    for x in vectors:
                        self.assertAlmostEqual(abs(x[0]), 1.0, delta=1e-12)

    def test_units_of_the_states(self) -> None:
        """The vectors have the units of the states, and the values do not change."""
        a = ((0.0, 1.0, 0.0), (-2.0, -0.3, 0.1), (0.4, 0.0, -1.0))
        units = (2.0**40, 1.0, 2.0**-30)
        changed = [
            [v * r / c for v, c in zip(row, units, strict=True)]
            for row, r in zip(a, units, strict=True)
        ]
        values, vectors = eigen_nonsymmetric(a)
        others, scaled = eigen_nonsymmetric(changed)
        for z, w in zip(values, others, strict=True):
            self.assertAlmostEqual(z, w, delta=1e-14)
        for x, y in zip(vectors, scaled, strict=True):
            back = [v / u for v, u in zip(y, units, strict=True)]
            factor = x[0] / back[0]
            for v, w in zip(x, back, strict=True):
                self.assertAlmostEqual(v, w * factor, delta=1e-13)


if __name__ == "__main__":
    unittest.main()
