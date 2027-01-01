"""The real Schur form and what is built on it (ADR-0736, ADR-0737).

The checks do not use the way of the library: products are formed in rational
arithmetic, and equations of Lyapunov are compared with their rational solutions.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from operator import mul
from typing import Any

import matrix_helpers
from test_kernels import MODULE

from uncertis.core import kernel_report, use_kernels
from uncertis.core.kernels import kernel_answers
from uncertis.numerics.linalg import (
    balance,
    eigen_nonsymmetric,
    eigenvalues_nonsymmetric,
    matrix_exponential,
    solve_continuous_lyapunov,
    stationary_covariance,
)
from uncertis.numerics.linalg._real_schur import (
    block_roots,
    complex_triangle,
    diagonal_values,
    real_schur,
    schur_vectors,
)
from uncertis.numerics.linalg._rounded_products import rounded_products
from uncertis.numerics.linalg.lyapunov import _is_settled
from uncertis.numerics.spectral import schur_form

MODES = ("off", "on", "check") if MODULE is not None else ("off",)
UNIT = 2.0**-53
UNIT_MATRIX = ((1.0, 0.0), (0.0, 1.0))
Matrix = tuple[tuple[float, ...], ...]


# All eigenvalues of these matrices are two and one, up to rounding errors of an earlier
# product. The eigenvalues of the second blocks differ from those of the first ones by
# less than a step of the iteration changes them.
NEARLY_EQUAL: tuple[Matrix, ...] = (
    (
        (1.9999999999999678, 1.0000000000000127, 4.115703059628338e-14)
        + (-7.228294796989388e-14,),
        (-3.2668885152350637e-14, 2.0000000000001443, -3.51250839648352e-14)
        + (3.6277109221909956e-14,),
        (9.012014161562578e-14, 1.1081337734195026e-13, 1.9999999999999698)
        + (1.0000000000000422,),
        (-1.8174807144505047e-15, 1.823339406599476e-14, -3.4139376718143714e-14)
        + (1.9999999999999882,),
    ),
    (
        (1.0000000000000018, 1.0000000000000027, -1.5724118883625546e-15)
        + (-4.019656786345926e-15, 7.750510227133615e-15),
        (-3.815106841278894e-15, 0.9999999999999997, -1.7513007958293554e-15)
        + (2.4687425904383817e-15, -2.8056115779927765e-15),
        (2.932764790292709e-15, -1.4188704120358798e-15, 0.9999999999999986)
        + (3.2054667004702667e-16, -7.924247458613538e-17),
        (-3.668075681395681e-15, -9.842287393196738e-16, 4.141983145175584e-15)
        + (0.9999999999999999, 1.0),
        (-3.9571833910500077e-16, -3.21045733895261e-15, -5.067734198341164e-16)
        + (-1.4383602754043211e-15, 0.9999999999999934),
    ),
)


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


def graded(stream: random.Random) -> tuple[Any, Any]:
    """Return a drift and a diffusion with rates and units that are far apart."""
    n = stream.randint(1, 4)
    units, rates = (
        [10.0 ** stream.uniform(low, high) for _ in range(n)]
        for low, high in ((-9, 9), (-9, 3))
    )
    f = [
        [
            0.3 * stream.gauss(0.0, 1.0) * math.sqrt(a * b) * u / v
            for b, v in zip(rates, units, strict=True)
        ]
        for a, u in zip(rates, units, strict=True)
    ]
    for i, rate in enumerate(rates):
        f[i][i] = -rate * (0.1 + 3.0 * abs(stream.gauss(0.0, 1.0)))
    width = stream.choice((1, n))
    noise = [[stream.gauss(0.0, 1.0) * u for _ in range(width)] for u in units]
    return f, [[math.fsum(map(mul, a, b)) for b in noise] for a in noise]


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

    def test_eigenvalues_that_are_equal_to_rounding(self) -> None:
        """The iteration ends, with the errors of an ordinary matrix."""
        for a in NEARLY_EQUAL:
            for mode in MODES:
                with self.subTest(size=len(a), mode=mode), use_kernels(mode):
                    self.check(a, *real_schur(a, True))
                    alone = diagonal_values(real_schur(a, False)[0])
                    self.assertEqual(alone, diagonal_values(real_schur(a, True)[0]))
                    for value in alone:
                        self.assertAlmostEqual(abs(value - a[0][0]), 0.0, delta=1e-6)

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

    @unittest.skipUnless(kernel_answers("schur_vectors"), "there is no such kernel")
    def test_vectors_that_grow_stay_in_the_kernel(self) -> None:
        """Between equal eigenvalues a vector grows 52 binary digits for each of them.

        The kernel divides in time, as the function does. If it did not, the numbers
        would leave the range, and the function would have to do the work.
        """
        n = 48
        real = [[float(j == i + 1) for j in range(n)] for i in range(n)]
        turning = [[float(j == i + 2) for j in range(n)] for i in range(n)]
        for i in range(0, n, 2):
            turning[i][i + 1], turning[i + 1][i] = 1.0, -1.0
        for name, a in (("real", real), ("complex", turning)):
            with self.subTest(name):
                with use_kernels("off"):
                    expected = eigen_nonsymmetric(a)
                with use_kernels("on"):
                    before = kernel_report().calls
                    found = eigen_nonsymmetric(a)
                    after = kernel_report().calls
                self.assertEqual(found, expected)
                kernel = next(k for k in after if k.endswith("schur_vectors"))
                taken, aside = before.get(kernel, (0, 0))
                self.assertEqual(after[kernel], (taken + 1, aside))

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


class Equations(unittest.TestCase):
    """Lyapunov equations and exponentials."""

    @staticmethod
    def problem(seed: int) -> tuple[Matrix, Matrix]:
        """Return a stable matrix and a symmetric one, with whole numbers."""
        stream = random.Random(seed)
        n = stream.randint(1, 6)
        rows = [[float(stream.randint(-3, 3)) for _ in range(n)] for _ in range(n)]
        for i in range(n):
            rows[i][i] -= 1.0 + sum(map(abs, rows[i]))
        root = [[float(stream.randint(-2, 2)) for _ in range(n)] for _ in range(n)]
        weight = [
            [sum(root[i][k] * root[j][k] for k in range(n)) for j in range(n)]
            for i in range(n)
        ]
        return tuple(map(tuple, rows)), tuple(map(tuple, weight))

    def test_against_rational_solutions(self) -> None:
        """Every entry is right to a few units of the largest one."""
        for seed in range(40):
            f, q = self.problem(seed)
            exact = solve_continuous_lyapunov(f, q, exact=True)
            top = max(abs(float(v)) for row in exact for v in row)
            for mode in MODES:
                with use_kernels(mode), self.subTest(seed=seed, mode=mode):
                    found = solve_continuous_lyapunov(f, q)
                    self.assertLessEqual(distance(found, exact), 1e-14 * (top + 1e-300))
                    self.assertEqual(found, tuple(zip(*found, strict=True)))

    def test_units_of_the_states(self) -> None:
        """Another unit of a state changes its row and its column and no digit."""
        f, q = ((-1.0, 2.0), (0.5, -3.0)), ((2.0, 0.3), (0.3, 1.0))
        plain = solve_continuous_lyapunov(f, q)
        u = (2.0**60, 1.0)
        found = solve_continuous_lyapunov(
            [[f[i][j] * u[i] / u[j] for j in range(2)] for i in range(2)],
            [[q[i][j] * u[i] * u[j] for j in range(2)] for i in range(2)],
        )
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    found[i][j] / (u[i] * u[j]), plain[i][j], delta=1e-15
                )

    def test_no_unique_solution(self) -> None:
        """Eigenvalues whose sum is zero, also up to rounding errors."""
        cases = {
            "zero": ((0.0, 1.0), (0.0, 0.0)),
            "turn": ((0.0, 1.0), (-1.0, 0.0)),
            "opposite": ((1.0, 0.3), (0.0, -1.0)),
            # The triangular form of these two has a sum near 1e-16 instead of zero.
            "whirl": ((-2.0, 1.0, 1.0), (1.0, -2.0, 1.0), (1.0, 1.0, -2.0)),
            "turned": ((0.75, 1.0, 0.5), (1.0, -0.75, 0.0), (0.0, 0.0, -2.0)),
        }
        for name, f in cases.items():
            for mode in MODES:
                with (
                    use_kernels(mode),
                    self.subTest(case=name, mode=mode),
                    self.assertRaisesRegex(ValueError, "no unique solution"),
                ):
                    n = len(f)
                    solve_continuous_lyapunov(
                        f, [[float(i == j) for j in range(n)] for i in range(n)]
                    )

    def test_nearly_singular(self) -> None:
        """Two slow states close to the limit of stability keep their digits."""
        f = ((-1e-9, 1.0), (0.0, -2e-9))
        q = ((0.0, 0.0), (0.0, 1.0))
        exact = solve_continuous_lyapunov(f, q, exact=True)
        found = stationary_covariance(f, q)
        for row, other in zip(found, exact, strict=True):
            for v, w in zip(row, other, strict=True):
                self.assertLessEqual(abs(Fraction(v) - w), abs(w) * Fraction(1, 10**6))

    def test_solutions_that_are_not_the_only_ones(self) -> None:
        """An eigenvalue is zero, and the diffusion has no part in its direction.

        Every solution plus a multiple of one matrix is a solution as well. The residual
        does not show this, so the drift is tested with a second right-hand side.
        """
        for seed in range(60):
            stream = random.Random(seed)
            n = stream.randint(2, 4)
            root = [[stream.randint(-3, 3) for _ in range(n)] for _ in range(n - 1)]
            shares = [stream.randint(-2, 2) for _ in range(n - 1)]
            f = [
                [-float(sum(row[i] * row[j] for row in root)) for j in range(n)]
                for i in range(n)
            ]
            c = [sum(map(mul, shares, column)) for column in zip(*root, strict=True)]
            q = [[float(a * b) for b in c] for a in c]
            with self.assertRaisesRegex(ValueError, "no unique solution"):
                solve_continuous_lyapunov(f, q, exact=True)
            for mode in MODES:
                with (
                    use_kernels(mode),
                    self.subTest(seed=seed, mode=mode),
                    self.assertRaisesRegex(ValueError, "no unique solution"),
                ):
                    solve_continuous_lyapunov(f, q)

    def test_corrections_are_measured_state_by_state(self) -> None:
        """What is little beside one state can be all of another one."""
        found = ((1e-12, 0.0), (0.0, 1.0))
        self.assertFalse(_is_settled(found, ((1e-15, 0.0), (0.0, 0.0))))
        self.assertFalse(_is_settled(found, ((0.0, 1e-15), (1e-15, 0.0))))
        self.assertTrue(_is_settled(found, ((1e-25, 1e-19), (1e-19, 1e-13))))
        beside = ((0.0, 1.0), (1.0, 0.0))  # No covariance: the drift is not stable.
        self.assertTrue(_is_settled(beside, ((1e-13, 1e-13), (1e-13, 0.0))))
        self.assertFalse(_is_settled(beside, ((0.0, 1e-9), (1e-9, 0.0))))

    def test_slow_and_fast_states(self) -> None:
        """Rates and units between 1e-9 and 1e9 do not cost a state its digits.

        Every entry is measured by the deviations of its two states. Before ADR-0737 one
        in five of these systems was refused, and errors reached 6e-5.
        """
        for seed in range(60):
            f, q = graded(random.Random(seed))
            n = len(f)
            exact = solve_continuous_lyapunov(f, q, exact=True)
            roots = [math.sqrt(abs(float(exact[i][i]))) for i in range(n)]
            for mode in MODES:
                with use_kernels(mode):
                    found = solve_continuous_lyapunov(f, q)
                for i in range(n):
                    for j in range(n):
                        with self.subTest(seed=seed, mode=mode, i=i, j=j):
                            error = abs(float(Fraction(found[i][j]) - exact[i][j]))
                            size = max(roots[i] * roots[j], abs(float(exact[i][j])))
                            self.assertLessEqual(error, 1e-12 * size)

    def test_rates_far_apart(self) -> None:
        """States without a connection, and with a weak one in both directions."""
        for f in (
            ((-1.0, 0.0), (0.0, -1e-18)),
            ((-1e-18, 0.0), (0.0, -1.0)),
            ((-1e6, 1.0), (1e-9, -1e-12)),
            ((-1e-12, 1e-9), (1.0, -1e6)),
            ((-1e-17, 1.0), (-1.0, -1e-17)),
        ):
            exact = solve_continuous_lyapunov(f, UNIT_MATRIX, exact=True)
            found = stationary_covariance(f, UNIT_MATRIX)
            size = math.sqrt(float(exact[0][0]) * float(exact[1][1]))
            with self.subTest(f=f):
                for i in range(2):
                    self.assertAlmostEqual(
                        found[i][i] / float(exact[i][i]), 1.0, delta=1e-13
                    )
                self.assertAlmostEqual(
                    found[0][1] / size, float(exact[0][1]) / size, delta=1e-13
                )

    def test_numbers_of_very_different_size(self) -> None:
        """A small diffusion is not lost in the units in which the drift is balanced."""
        f = ((-2.0, 2.0**1000), (2.0**-1000, -2.0))
        q = ((2.0**-100, 0.0), (0.0, 0.0))
        exact = solve_continuous_lyapunov(f, q, exact=True)
        found = solve_continuous_lyapunov(f, q)
        self.assertAlmostEqual(found[0][0] / float(exact[0][0]), 1.0, delta=1e-14)
        with self.assertRaises(OverflowError):
            solve_continuous_lyapunov(f, UNIT_MATRIX)

    def test_a_state_that_grows_is_found(self) -> None:
        """Its negative variance does not hide behind the large one of another state."""
        for grows, slow in ((0.5, 5e-15), (5e9, 5e-11), (1e-3, 1e-9)):
            f = ((grows, 0.0), (0.0, -slow))
            with (
                self.subTest(f=f),
                self.assertRaisesRegex(ValueError, "not positive semidefinite"),
            ):
                stationary_covariance(f, UNIT_MATRIX)

    def test_states_without_noise(self) -> None:
        """Their variance is zero, with a rounding error of either sign."""
        plain = stationary_covariance(((-1.0, 1.0), (0.0, -2.0)), ((1.0, 0), (0, 0.0)))
        self.assertEqual(plain[0][0], 0.5)
        self.assertLess(abs(plain[1][1]), 1e-20)
        for seed in range(40):
            stream = random.Random(seed)
            n = stream.randint(2, 6)
            f = [[stream.gauss(0.0, 0.2) for _ in range(n)] for _ in range(n)]
            for i in range(n):
                f[i][i] -= 2.0
                f[-1][i] *= float(i == n - 1)  # Nothing acts on the last state.
            noise = [[stream.gauss(0.0, 1.0) for _ in range(2)] for _ in range(n)]
            noise[-1] = [0.0, 0.0]
            q = [[sum(map(mul, a, b)) for b in noise] for a in noise]
            for mode in MODES:
                with use_kernels(mode), self.subTest(seed=seed, mode=mode):
                    self.assertLess(abs(stationary_covariance(f, q)[-1][-1]), 1e-20)

    def test_arrays(self) -> None:
        """Arrays are matrices as well."""
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is not installed")
        f, q = self.problem(4)
        self.assertEqual(
            solve_continuous_lyapunov(numpy.array(f), numpy.array(q)),
            solve_continuous_lyapunov(f, q),
        )
        self.assertEqual(matrix_exponential(numpy.array(f)), matrix_exponential(f))


class Products(unittest.TestCase):
    """Sums of products that are rounded once."""

    def test_against_rational_numbers(self) -> None:
        """The exact number, rounded to the nearest float."""
        for seed in range(200):
            start, factors = matrix_helpers.products(random.Random(seed))
            total = [[Fraction(v) for v in row] for row in start]
            for a, b in factors:
                for row, more in zip(total, product(a, b), strict=True):
                    row[:] = [x + y for x, y in zip(row, more, strict=True)]
            expected = tuple(tuple(float(v) for v in row) for row in total)
            for mode in MODES:
                with use_kernels(mode), self.subTest(seed=seed, mode=mode):
                    self.assertEqual(rounded_products(start, factors), expected)


if __name__ == "__main__":
    unittest.main()
