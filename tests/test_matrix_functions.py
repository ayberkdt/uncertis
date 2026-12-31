"""Tests of the triangular form and of functions of matrices."""

from __future__ import annotations

import cmath
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any
from unittest import mock

from uncertis.core.kernels import use_kernels
from uncertis.numerics import AutodiffUnsupportedError, admath
from uncertis.numerics.differential_algebra import ComplexSeries, complex_expansion
from uncertis.numerics.linalg import singular_value_decomposition
from uncertis.numerics.spectral import (
    BranchCutError,
    function_condition,
    function_derivative,
    functions,
    matrix_function,
    matrix_function_with_error,
    matrix_logarithm,
    matrix_power,
    matrix_sign,
    matrix_square_root,
    schur_form,
    spectral_projector,
)
from uncertis.numerics.spectral.functions import _atomic, _realized

UNIT = 2.0**-53
Rows = Sequence[Sequence[Any]]


def times(a: Rows, b: Rows) -> list[list[Any]]:
    """Return a product of matrices."""
    columns = list(zip(*b, strict=True))
    return [
        [sum(x * y for x, y in zip(row, c, strict=True)) for c in columns] for row in a
    ]


def minus(a: Rows, b: Rows) -> list[list[Any]]:
    """Return a difference of matrices."""
    return [
        [x - y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def size(a: Rows) -> float:
    """Return the norm of Frobenius."""
    return math.sqrt(math.fsum(abs(v) ** 2 for row in a for v in row))


def turned(a: Rows) -> list[list[Any]]:
    """Return the transpose."""
    return [list(row) for row in zip(*a, strict=True)]


def unit(n: int) -> list[list[float]]:
    """Return the unit matrix."""
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def gaussian(rng: random.Random, n: int) -> list[list[float]]:
    """Return a matrix with normal entries."""
    return [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]


def whole_pair(rng: random.Random, n: int) -> tuple[list[list[int]], list[list[int]]]:
    """Return a matrix of whole numbers and its inverse, also of whole numbers."""
    a = [[int(i == j) for j in range(n)] for i in range(n)]
    b = [[int(i == j) for j in range(n)] for i in range(n)]
    for _ in range(2 * n):
        i, j = rng.sample(range(n), 2)
        c = rng.choice((-1, 1))
        a[i] = [x + c * y for x, y in zip(a[i], a[j], strict=True)]
        for row in b:
            row[j] -= c * row[i]
    return a, b


class SeriesTests(unittest.TestCase):
    """Power series with complex coefficients."""

    def test_against_integrals_of_cauchy(self) -> None:
        """Coefficients from values on a circle."""
        programs: dict[str, Callable[[Any], Any]] = {
            name: getattr(admath, name)
            for name in (
                "exp expm1 log log1p log2 log10 sqrt sin cos tan sinh cosh tanh "
                "asin acos atan"
            ).split()
        }
        programs |= {
            "power": lambda x: x**0.3,
            "whole": lambda x: x**-3 + x**4,
            "base": lambda x: 2.0**x,
            "both": lambda x: x**x,
            "quotient": lambda x: (1 + x) / (2 - x * x) - 3 / x,
        }
        center, radius, count = 0.4 + 0.7j, 0.15, 64
        turns = [cmath.exp(2j * math.pi * k / count) for k in range(count)]
        for name, program in programs.items():
            with self.subTest(function=name):
                found = complex_expansion(program, center, 5)
                values = [
                    complex_expansion(program, center + radius * z, 0)[0] for z in turns
                ]
                for k in range(6):
                    direct = sum(
                        v * z**-k for v, z in zip(values, turns, strict=True)
                    ) / (count * radius**k)
                    self.assertLess(abs(found[k] - direct), 1e-9)

    def test_operators_and_refusals(self) -> None:
        """Constants, orders and functions without a rule."""
        x = ComplexSeries((1.0, 1.0, 0.0))
        self.assertEqual((2 - x).coefficients, (1.0, -1.0, 0.0))
        self.assertEqual((+x - 1).coefficients, (0.0, 1.0, 0.0))
        self.assertEqual((Fraction(1, 2) * x).coefficients, (0.5, 0.5, 0.0))
        self.assertEqual(complex_expansion(lambda _: 3.0, 0.0, 2), (3.0, 0.0, 0.0))
        self.assertTrue(x)
        self.assertIn("ComplexSeries", repr(x))
        with self.assertRaises(ValueError):
            ComplexSeries(())
        with self.assertRaises(ValueError):
            x + ComplexSeries((1.0, 2.0))
        with self.assertRaises(ValueError):
            complex_expansion(admath.exp, 0.0, -1)
        with self.assertRaises(TypeError):
            float(x)
        with self.assertRaises(TypeError):
            x + "1"
        with self.assertRaises(ZeroDivisionError):
            1 / (x - 1)
        with self.assertRaises(ValueError):
            admath.log(x - 1)
        with self.assertRaises(ValueError):
            (x - 1) ** 0.5
        with self.assertRaises(AutodiffUnsupportedError):
            admath.lgamma(x)


class TriangularFormTests(unittest.TestCase):
    """``A = Q T Q*`` and projections."""

    def test_random_and_special_matrices(self) -> None:
        """Residual, unitary factor and triangle."""
        rng = random.Random(1)
        cases: list[Rows] = [gaussian(rng, n) for n in (1, 2, 3, 5, 8, 13, 25)]
        cases.append(
            [
                [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(9)]
                for _ in range(9)
            ]
        )
        n = 9
        cases.append([[float(j == (i + 1) % n) for j in range(n)] for i in range(n)])
        cases.append([[float(j == i - 1) for j in range(n)] for i in range(n)])
        cases.append([[0.0] * 4 for _ in range(4)])
        cases.append([[1e-200 * v for v in row] for row in gaussian(rng, 4)])
        cases.append(
            [
                [float(n - max(i, j)) if i <= j + 1 else 0.0 for j in range(n)]
                for i in range(n)
            ]
        )
        for a in cases:
            n = len(a)
            form = schur_form(a)
            q, t = form.unitary, form.triangular
            back = [[complex(v).conjugate() for v in c] for c in zip(*q, strict=True)]
            self.assertLessEqual(
                size(minus(times(times(q, t), back), a)), 10 * n * UNIT * size(a)
            )
            self.assertLess(
                size(minus(times(back, q), unit(n))), 10 * n * UNIT + 1e-300
            )
            self.assertFalse(any(t[i][j] for i in range(n) for j in range(i)))

    def test_order_of_eigenvalues(self) -> None:
        """Wanted eigenvalues come first, and the matrix stays the same."""
        rng = random.Random(2)
        a = gaussian(rng, 12)
        form = schur_form(a, first=lambda z: z.real < 0.0)
        signs = [z.real < 0.0 for z in form.eigenvalues]
        self.assertEqual(signs, sorted(signs, reverse=True))
        q, t = form.unitary, form.triangular
        back = [[v.conjugate() for v in c] for c in zip(*q, strict=True)]
        self.assertLess(size(minus(times(times(q, t), back), a)), 1e-13)
        self.assertAlmostEqual(
            sum(form.eigenvalues).real, sum(a[i][i] for i in range(12)), delta=1e-13
        )
        symmetric = [
            [x + y for x, y in zip(r, c, strict=True)]
            for r, c in zip(a, turned(a), strict=True)
        ]
        self.assertLess(schur_form(symmetric).departure, 1e-13)
        self.assertGreater(form.departure, 1.0)

    def test_projections(self) -> None:
        """A projection that commutes with the matrix and has the right rank."""
        rng = random.Random(3)
        for n in (2, 5, 10):
            a = gaussian(rng, n)
            p = spectral_projector(a, lambda z: z.real < 0.0)
            self.assertFalse(any(isinstance(v, complex) for row in p for v in row))
            self.assertLessEqual(size(minus(times(p, p), p)), 1e-12 * size(p) ** 2)
            self.assertLessEqual(size(minus(times(a, p), times(p, a))), 1e-12 * size(p))
            rank = sum(z.real < 0.0 for z in schur_form(a).eigenvalues)
            self.assertAlmostEqual(sum(p[i][i] for i in range(n)), rank, delta=1e-11)
        self.assertEqual(
            spectral_projector([[1.0, 2.0], [0.0, 3.0]], lambda _: True),
            ((1.0, 0.0), (0.0, 1.0)),
        )
        self.assertEqual(spectral_projector([[1.0]], lambda _: False), ((0.0,),))
        exact = spectral_projector([[1.0, 2.0], [0.0, 3.0]], lambda z: z.real < 2.0)
        self.assertLess(size(minus(exact, [[1.0, -1.0], [0.0, 0.0]])), 1e-15)
        with self.assertRaisesRegex(ArithmeticError, "rounding error"):
            spectral_projector([[1.0, 1.0], [0.0, 1.0]], lambda z: z.real < 1.0)

    def test_projections_that_a_rounding_error_decides(self) -> None:
        """Rates of jumps have the eigenvalue zero, which is computed with an error."""
        rates = ((-1.0, 0.7, 0.3), (0.2, -0.5, 0.3), (0.1, 0.4, -0.5))
        with self.assertRaisesRegex(ArithmeticError, "rounding error"):
            spectral_projector(rates, lambda z: z.real < 0.0)
        found = spectral_projector(rates, lambda z: z.real < -1e-9)
        self.assertAlmostEqual(sum(found[i][i] for i in range(3)), 2.0, delta=1e-14)
        # A complex eigenvalue can also move in the direction of the imaginary axis.
        spin = ((1.0, 1.0), (-1.0, 1.0))
        with self.assertRaisesRegex(ArithmeticError, "rounding error"):
            spectral_projector(spin, lambda z: z.imag > 1.0)
        # A real eigenvalue of a real matrix stays real.
        found = spectral_projector(((1.0, 2.0), (0.0, 3.0)), lambda z: z.imag >= 0.0)
        self.assertEqual(found, ((1.0, 0.0), (0.0, 1.0)))

    def test_wrong_input_is_refused(self) -> None:
        """Shapes and numbers."""
        for a in ([[1.0, 2.0]], [[math.nan]], []):
            with self.assertRaises(ValueError):
                schur_form(a)


class FunctionTests(unittest.TestCase):
    """Functions against closed forms."""

    def test_known_eigenvectors(self) -> None:
        """``V f(D) V^(-1)`` with whole numbers in ``V`` and its inverse."""
        rng = random.Random(4)
        programs = {
            "exp": (admath.exp, cmath.exp),
            "cos": (admath.cos, cmath.cos),
            "log": (admath.log, cmath.log),
            "root": (admath.sqrt, cmath.sqrt),
            "inverse": (lambda x: 1 / x, lambda x: 1 / x),
        }
        for number in range(40):
            n = rng.randint(2, 7)
            v, w = whole_pair(rng, n)
            values = [Fraction(rng.randint(1, 60), 16) for _ in range(n)]
            exact = times(
                [[x * d for x, d in zip(row, values, strict=True)] for row in v], w
            )
            a = [[float(x) for x in row] for row in exact]
            name = list(programs)[number % len(programs)]
            program, scalar = programs[name]
            wanted = times(
                [
                    [
                        x * scalar(float(d)).real
                        for x, d in zip(row, values, strict=True)
                    ]
                    for row in v
                ],
                w,
            )
            found = matrix_function(program, a)
            condition = function_condition(program, a).relative
            error = size(minus(found, wanted)) / size(wanted)
            self.assertLess(error, 50 * n * UNIT * max(condition, size(v) * size(w)))
            if name == "log":
                self.assertLess(
                    size(minus(matrix_logarithm(a), wanted)), 1e-11 * size(wanted)
                )
            if name == "root":
                self.assertLess(
                    size(minus(matrix_square_root(a), wanted)), 1e-11 * size(wanted)
                )

    def test_blocks_of_jordan(self) -> None:
        """Equal and nearly equal eigenvalues need derivatives."""
        for gap in (0.0, 1e-13, 1e-9, 1e-5, 1e-2):
            a = [[2.0, 1.0, 0.0], [0.0, 2.0 + gap, 1.0], [0.0, 0.0, 2.0 + 2.0 * gap]]
            found = matrix_function(admath.exp, a)
            top = math.exp(2.0)
            first = top * (math.expm1(gap) / gap if gap else 1.0)
            second = 0.5 * top * ((math.expm1(gap) / gap) ** 2 if gap else 1.0)
            self.assertAlmostEqual(found[0][1], first, delta=1e-13)
            self.assertAlmostEqual(found[0][2], second, delta=1e-13)
            self.assertEqual(found[2][0], 0.0)

    def test_matrices_far_from_normal(self) -> None:
        """An inverse against fractions, where one fixed grouping loses digits."""
        rng = random.Random(5)
        worst = 0.0
        for _ in range(40):
            n = 7
            a = [
                [
                    Fraction(rng.randint(-48, 48), 16)
                    if j > i
                    else Fraction(rng.randint(-24, 24), 16) * (i == j)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            shifted = [
                [v - 7 * (i == j) for j, v in enumerate(r)] for i, r in enumerate(a)
            ]
            exact = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
            for i in reversed(range(n)):
                for k in range(i + 1, n):
                    exact[i] = [
                        x - shifted[i][k] * y
                        for x, y in zip(exact[i], exact[k], strict=True)
                    ]
                exact[i] = [x / shifted[i][i] for x in exact[i]]
            found, error = matrix_function_with_error(lambda x: 1 / (x - 7), a)
            gap = size(
                [
                    [float(p - Fraction(q)) for p, q in zip(r, s, strict=True)]
                    for r, s in zip(exact, found, strict=True)
                ]
            )
            whole = size([[float(v) for v in row] for row in exact])
            self.assertLess(gap, 4.0 * error)
            worst = max(worst, gap / whole)
        self.assertLess(worst, 1e-13)

    def test_identities(self) -> None:
        """Logarithm, roots, powers, sine and cosine, and the sign."""
        rng = random.Random(6)
        for n in (2, 4, 9):
            g = gaussian(rng, n)
            a = minus(
                times(g, turned(g)),
                [[-0.3 * (i == j) for j in range(n)] for i in range(n)],
            )
            root = matrix_square_root(a)
            self.assertLess(size(minus(times(root, root), a)), 1e-13 * size(a))
            back = matrix_function(admath.exp, matrix_logarithm(a))
            self.assertLess(size(minus(back, a)), 1e-13 * size(a))
            third = matrix_power(a, 1.0 / 3.0)
            self.assertLess(
                size(minus(times(times(third, third), third), a)), 1e-12 * size(a)
            )
            inverse = matrix_power(a, -2)
            self.assertLess(
                size(minus(times(times(a, a), inverse), unit(n))),
                1e-11 * size(inverse) * size(a) ** 2,
            )
            s, c = matrix_function(admath.sin, g), matrix_function(admath.cos, g)
            total = minus(times(s, s), [[-v for v in row] for row in times(c, c)])
            self.assertLess(size(minus(total, unit(n))), 1e-13 * size(s) ** 2)
            sign = matrix_sign(g)
            self.assertLess(
                size(minus(times(sign, sign), unit(n))), 1e-11 * size(sign) ** 2
            )
            self.assertLess(
                size(minus(times(sign, g), times(g, sign))), 1e-11 * size(sign)
            )
        self.assertEqual(
            matrix_power([[2.0, 0.0], [0.0, 3.0]], 3), ((8.0, 0.0), (0.0, 27.0))
        )
        self.assertEqual(
            matrix_power([[0.0, 1.0], [0.0, 0.0]], 0), ((1.0, 0.0), (0.0, 1.0))
        )

    def test_rotations_and_complex_results(self) -> None:
        """A quarter turn has a real logarithm and a real root."""
        turn = ((0.0, -1.0), (1.0, 0.0))
        half = 0.5 * math.pi
        self.assertLess(
            size(minus(matrix_logarithm(turn), ((0.0, -half), (half, 0.0)))), 1e-14
        )
        root = matrix_square_root(turn)
        self.assertLess(
            size(
                minus(root, [[math.sqrt(0.5), -math.sqrt(0.5)], [math.sqrt(0.5)] * 2])
            ),
            1e-14,
        )
        found = matrix_function(lambda x: x**0.5, ((-4.0, 0.0), (0.0, 9.0)))
        self.assertAlmostEqual(abs(found[0][0] - 2j), 0.0, delta=1e-15)

    def test_branch_cuts_are_reported(self) -> None:
        """Logarithms and roots that do not exist, and signs on the axis."""
        for a in ([[-1.0, 0.0], [0.0, 2.0]], [[0.0, 1.0], [0.0, 0.0]], [[0.0]]):
            with self.assertRaises(BranchCutError):
                matrix_logarithm(a)
        with self.assertRaises(BranchCutError):
            matrix_square_root([[0.0, 1.0], [0.0, 0.0]])
        with self.assertRaises(BranchCutError):
            matrix_square_root([[-1.0]])
        with self.assertRaises(BranchCutError):
            matrix_power([[-1.0]], 0.5)
        with self.assertRaises(BranchCutError):
            matrix_sign([[0.0, -1.0], [1.0, 0.0]])
        with self.assertRaises(ZeroDivisionError):
            matrix_power([[1.0, 1.0], [1.0, 1.0]], -1)
        with self.assertRaises(ValueError):
            matrix_power([[1.0]], math.inf)
        root = matrix_square_root([[0.0, 1.0], [0.0, 4.0]])
        self.assertEqual(root, ((0.0, 0.5), (0.0, 2.0)))


class BranchCutTests(unittest.TestCase):
    """Eigenvalues on two sides of a branch cut (ADR-0746)."""

    #: Functions, their values, and a number on the cut
    CASES: tuple[tuple[str, Callable[[Any], Any], Callable[[Any], Any], complex], ...]
    CASES = (
        ("log", admath.log, cmath.log, -2.0),
        ("log2", admath.log2, lambda z: cmath.log(z) / math.log(2.0), -0.3),
        ("log1p", admath.log1p, lambda z: cmath.log(1.0 + z), -3.0),
        ("sqrt", admath.sqrt, cmath.sqrt, -2.0),
        ("power", lambda x: x ** (1.0 / 3.0), lambda z: z ** (1.0 / 3.0), -0.7),
        ("tiny power", lambda x: x**1e-9, lambda z: z**1e-9, -0.7),
        ("atan", admath.atan, cmath.atan, 2.0j),
        ("atan", admath.atan, cmath.atan, -1.5j),
        ("asin", admath.asin, cmath.asin, 1.7),
        ("acos", admath.acos, cmath.acos, -1.2),
        ("inside", lambda x: admath.sqrt(1.0 - x * x), None, 1.4),
    )

    def test_triangles_with_two_eigenvalues(self) -> None:
        """The corner is a quotient of differences of the function values."""
        for name, program, values, place in self.CASES:
            value = values or (lambda z: cmath.sqrt(1.0 - z * z))
            across = 1.0 if name == "atan" else 1.0j
            for distance in (0.2, 1e-2, 1e-4, 1e-6):
                one, two = place + distance * across, place - distance * across
                given = ((one, 3.0), (0.0, two))
                corner = 3.0 * (value(one) - value(two)) / (one - two)
                exact = ((value(one), corner), (0.0, value(two)))
                found, error = matrix_function_with_error(program, given)
                with self.subTest(name=name, distance=distance):
                    allowed = 1e-14 * (size(exact) + size(given) / distance)
                    self.assertLess(size(minus(found, exact)), allowed)
                    self.assertLess(error, 10.0 * allowed)

    def test_real_matrices_with_pairs(self) -> None:
        """Planes in which a matrix turns by almost half a turn, mixed with others."""
        rng = random.Random(7)
        third = 1.0 / 3.0
        for closeness in (0.3, 0.03, 1e-3, 1e-5):
            angles = [math.pi - closeness, math.pi - 0.4, 0.7]
            whole, logarithm, power = ([[0.0] * 6 for _ in range(6)] for _ in range(3))
            for k, angle in enumerate(angles):
                length, stretch = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
                turns = (
                    (whole, length * cmath.exp(1j * angle)),
                    (logarithm, complex(math.log(length), angle)),
                    (power, length**third * cmath.exp(1j * third * angle)),
                )
                for rows, v in turns:
                    rows[2 * k][2 * k : 2 * k + 2] = [v.real, -v.imag * stretch]
                    rows[2 * k + 1][2 * k : 2 * k + 2] = [v.imag / stretch, v.real]
            v = [rng.gauss(0.0, 1.0) for _ in range(6)]
            length = math.fsum(x * x for x in v)
            mirror = [
                [float(i == j) - 2.0 * v[i] * v[j] / length for j in range(6)]
                for i in range(6)
            ]
            given, exact_logarithm, exact_power = (
                times(times(mirror, rows), mirror) for rows in (whole, logarithm, power)
            )
            allowed = 2e-14 / closeness
            with self.subTest(closeness=closeness):
                for found in (
                    matrix_logarithm(given),
                    matrix_function(admath.log, given),
                ):
                    self.assertLess(size(minus(found, exact_logarithm)), allowed)
                cube_root = matrix_power(given, third)
                self.assertIsInstance(cube_root[0][0], float)
                self.assertLess(size(minus(cube_root, exact_power)), allowed)
                root = matrix_function(admath.sqrt, given)
                self.assertLess(size(minus(root, matrix_square_root(given))), allowed)

    def test_a_cut_that_cancels(self) -> None:
        """Close eigenvalues stay together if the whole program has no cut."""
        gap = 1e-9j
        given = ((-1.0 + gap, 1.0), (0.0, -1.0 - gap))
        for program in (
            lambda x: admath.sqrt(x) * admath.sqrt(x),
            lambda x: admath.exp(admath.log(x)),
            lambda x: (x**0.25) ** 4,
        ):
            found = matrix_function(program, given)
            self.assertLess(size(minus(found, given)), 1e-13)

    def test_series_across_a_cut_are_refused(self) -> None:
        """A block whose eigenvalues lie on two sides has no common power series."""
        block = [[-1.0 + 0.01j, 1.0 + 0j], [0.0j, -1.0 - 0.01j]]
        for program in (admath.log, lambda x: x**0.5):
            with self.assertRaisesRegex(ArithmeticError, "branch cut"):
                _atomic(program, block)
        found, _ = _atomic(admath.exp, block)
        self.assertAlmostEqual(found[0][0], cmath.exp(block[0][0]), delta=1e-15)

    def test_derivative_beside_a_cut(self) -> None:
        """A change in the direction of the matrix itself has a simple effect."""
        for closeness in (0.2, 1e-2, 1e-4):
            angle = math.pi - closeness
            c, s = math.cos(angle), math.sin(angle)
            given = ((c, -2.0 * s), (0.5 * s, c))
            found = function_derivative(lambda x: x**0.4, given, given)
            exact = [[0.4 * v for v in row] for row in matrix_power(given, 0.4)]
            with self.subTest(closeness=closeness):
                self.assertLess(size(minus(found, exact)), 1e-13 / closeness)
                changes = []
                for k in range(4):
                    change = [[float(2 * i + j == k) for j in range(2)] for i in (0, 1)]
                    image = function_derivative(lambda x: x**0.4, given, change)
                    changes.append([v for row in image for v in row])
                rows = tuple(map(tuple, turned(changes)))
                largest = singular_value_decomposition(rows).singular_values[0]
                condition = function_condition(lambda x: x**0.4, given)
                self.assertLess(condition.absolute, 1.000001 * largest)
                self.assertGreater(condition.absolute, 0.95 * largest)

    def test_a_real_matrix_has_a_real_root(self) -> None:
        """Imaginary parts that are no rounding errors are an error, not a result."""
        with self.assertRaisesRegex(ArithmeticError, "imaginary"):
            _realized([[1.0 + 0.1j]], (1.0,), ((1.0,),), None)
        self.assertEqual(_realized([[1.0 + 1e-9j]], (1.0,), ((1.0,),), None), ((1.0,),))
        # The value of another function may be complex.
        self.assertEqual(_realized([[1j]], (1.0,), ((1.0,),), admath.sqrt), ((1j,),))
        with mock.patch.object(functions, "exponential_of_triangle") as method:
            method.return_value = [[1.0 + 0.5j]]
            with self.assertRaisesRegex(ArithmeticError, "too close"):
                matrix_power(((2.0,),), 0.5)


class PowerTests(unittest.TestCase):
    """Powers of matrices that are far from normal, in rational arithmetic."""

    def test_a_third_power(self) -> None:
        """The cube of the root is the matrix, up to a few rounding errors.

        Ten eigenvalues lie close together here. Sums over groups of them lost two more
        digits than the exponential of the logarithm.
        """
        first = [-0.286198, -1.26649, -1.10946, -0.793396, -0.38708, -0.144788]
        first += [-0.0474296, -0.0118509, -0.00166272, -8.50668e-05]
        matrix = [first] + [
            [1.0 if j == i else 1.09915 if j == i + 1 else 0.0 for j in range(10)]
            for i in range(9)
        ]
        for mode in ("on", "off"):
            with use_kernels(mode), self.subTest(mode=mode):
                root = matrix_power(matrix, 1.0 / 3.0)
                exact = [[Fraction(v) for v in row] for row in root]
                cube = times(times(exact, exact), exact)
                rest = math.hypot(
                    *(
                        float(v - Fraction(w))
                        for rows in zip(cube, matrix, strict=True)
                        for v, w in zip(*rows, strict=True)
                    )
                )
                size = math.hypot(*(v for row in root for v in row))
                self.assertLess(rest, 5.0 * 10 * 2.0**-53 * size**3)

    def test_whole_powers_of_a_double_eigenvalue(self) -> None:
        """``(q I + d N)^k = q^k I + k d q^(k - 1) N`` for ``N^2 = 0``.

        The square of ``d N`` cancels in every product, and with it all digits.
        """
        q, d = 1.0 - 2.0**-6, 2.0**10
        matrix = ((q + d, d), (-d, q - d))
        for k in (100, 1024, -100):
            expected = [
                [q**k * (i == j) + k * d * q ** (k - 1) * v for j, v in enumerate(row)]
                for i, row in enumerate(((1.0, 1.0), (-1.0, -1.0)))
            ]
            for mode in ("on", "off"):
                with use_kernels(mode), self.subTest(k=k, mode=mode):
                    found = matrix_power(matrix, k)
                    for row, other in zip(found, expected, strict=True):
                        for v, w in zip(row, other, strict=True):
                            self.assertAlmostEqual(v / w, 1.0, delta=1e-3)

    def test_whole_powers_without_a_digit(self) -> None:
        """A rounding error of the matrix changes the power by more than itself."""
        for q, d, k in ((0.5, 2.0**27, 100), (0.875, 1e9, 60), (2.0, 1e9, -40)):
            matrix = ((q + d, d), (-d, q - d))
            for mode in ("on", "off"):
                with use_kernels(mode), self.subTest(q=q, k=k, mode=mode):
                    with self.assertRaises(ArithmeticError):
                        matrix_power(matrix, k)
        # What is nearly zero beside the matrix to the power zero is a result.
        d = 2.0**20
        found = matrix_power(((0.5 + d, d), (-d, 0.5 - d)), 900)
        self.assertLess(size(found), 1e-200)

    def test_whole_powers_of_whole_numbers(self) -> None:
        """Results below ``2^53`` are exact, whatever cancels on the way."""
        stream = random.Random(752)
        for turn in range(60):
            size = stream.randint(1, 5)
            matrix = [[stream.randint(-3, 3) for _ in range(size)] for _ in range(size)]
            k = stream.randint(1, 12)
            exact = [[Fraction(i == j) for j in range(size)] for i in range(size)]
            for _ in range(k):
                exact = times(exact, matrix)
            if max(abs(v) for row in exact for v in row) >= 2**40:
                continue
            with self.subTest(turn=turn):
                found = matrix_power([[float(v) for v in row] for row in matrix], k)
                self.assertEqual(found, tuple(tuple(map(float, r)) for r in exact))

    def test_whole_powers_with_units(self) -> None:
        """Units that differ by powers of ten change no digit relative to them."""
        rows = ((0.9, 0.3), (-0.2, 0.8))
        plain = matrix_power(rows, 200)
        for unit in (1e-9, 1e12):
            scaled = ((rows[0][0], rows[0][1] * unit), (rows[1][0] / unit, rows[1][1]))
            found = matrix_power(scaled, 200)
            for i in range(2):
                for j in range(2):
                    self.assertAlmostEqual(
                        found[i][j] / unit ** (j - i) / plain[i][j], 1.0, delta=1e-12
                    )


class UnitTests(unittest.TestCase):
    """States in metres and in nanometres have the same functions."""

    UNITS = (1.0, 2.0**30, 2.0**-27, 2.0**11)
    ROWS = (
        (2.0, 0.5, 0.25, -0.375),
        (-0.5, 1.5, 0.5, 0.125),
        (0.25, -0.25, 1.0, 0.5),
        (0.125, 0.375, -0.5, 1.25),
    )

    def scaled(self, rows: Rows, units: Sequence[float]) -> list[list[Any]]:
        """Return ``D A D^(-1)`` without rounding errors."""
        return [
            [v * x / y for v, y in zip(row, units, strict=True)]
            for row, x in zip(rows, units, strict=True)
        ]

    def same(self, found: Rows, expected: Rows, units: Sequence[float]) -> None:
        """Compare in the units of the balanced matrix."""
        plain = self.scaled(found, [1.0 / u for u in units])
        self.assertLess(size(minus(plain, expected)), 1e-13 * size(expected))

    def test_functions(self) -> None:
        """All functions of the matrix."""
        half = [[1.5 * (i == j) for j in range(4)] for i in range(4)]
        saddle = minus(self.ROWS, half)
        methods: tuple[tuple[Callable[[Rows], Rows], Rows], ...] = (
            (matrix_logarithm, self.ROWS),
            (matrix_square_root, self.ROWS),
            (lambda a: matrix_power(a, 1.0 / 3.0), self.ROWS),
            (lambda a: matrix_power(a, 7), self.ROWS),
            (lambda a: matrix_power(a, -2), self.ROWS),
            (lambda a: matrix_function(admath.sin, a), self.ROWS),
            (matrix_sign, saddle),
            (lambda a: spectral_projector(a, lambda z: z.real < 0.0), saddle),
        )
        given = self.scaled(self.ROWS, self.UNITS)
        self.assertGreater(size(given), 1e16)
        for k, (method, rows) in enumerate(methods):
            with self.subTest(k=k):
                found = method(self.scaled(rows, self.UNITS))
                self.same(found, method(rows), self.UNITS)

    def test_a_sign_without_errors(self) -> None:
        """With all eigenvalues on one side the sign is the unit matrix or its minus."""
        given = self.scaled(self.ROWS, self.UNITS)
        one = tuple(tuple(float(i == j) for j in range(4)) for i in range(4))
        self.assertEqual(matrix_sign(given), one)
        other = matrix_sign([[-v for v in row] for row in given])
        self.assertEqual(other, tuple(tuple(-v for v in row) for row in one))

    def test_the_estimated_error(self) -> None:
        """The error in given units is larger by the largest quotient of units."""
        value, error = matrix_function_with_error(admath.log, self.ROWS)
        other, larger = matrix_function_with_error(
            admath.log, self.scaled(self.ROWS, self.UNITS)
        )
        exact = self.scaled(value, self.UNITS)
        self.assertLess(size(minus(other, exact)), larger)
        self.assertLess(larger, 2.0**62 * error)

    def test_changes(self) -> None:
        """The derivative, and the largest one as the condition of the function."""
        rng = random.Random(756)
        change = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(4)]
        given = self.scaled(self.ROWS, self.UNITS)
        self.same(
            function_derivative(admath.log, given, self.scaled(change, self.UNITS)),
            function_derivative(admath.log, self.ROWS, change),
            self.UNITS,
        )
        for units in ((1.0, 1.0, 1.0, 1.0), (1.0, 2.0**9, 2.0**-7, 2.0**4)):
            given = self.scaled(self.ROWS, units)
            images = []
            for k in range(16):
                one = [[float(4 * i + j == k) for j in range(4)] for i in range(4)]
                image = function_derivative(admath.exp, given, one)
                images.append(tuple(v for row in image for v in row))
            values = singular_value_decomposition(tuple(images)).singular_values
            found = function_condition(admath.exp, given, steps=60)
            with self.subTest(units=units):
                self.assertLess(found.absolute, 1.000001 * values[0])
                self.assertGreater(found.absolute, 0.98 * values[0])
                whole = size(matrix_function(admath.exp, given)) / size(given)
                self.assertAlmostEqual(found.relative * whole / found.absolute, 1.0)
                moved = function_derivative(admath.exp, given, found.direction)
                self.assertAlmostEqual(size(moved) / found.absolute, 1.0, delta=1e-9)
                self.assertAlmostEqual(size(found.direction), 1.0, delta=1e-12)


class SmallEigenvalueTests(unittest.TestCase):
    """Eigenvalues that are zero, or as small as rounding errors of the matrix."""

    def singular(self, stream: random.Random, n: int, rank: int) -> list[list[float]]:
        """Return a product ``G H'`` of whole numbers with fewer columns than rows."""
        g, h = (
            [[stream.randint(-3, 3) for _ in range(rank)] for _ in range(n)]
            for _ in range(2)
        )
        return [[float(sum(map(int.__mul__, u, v))) for v in h] for u in g]

    def test_singular_matrices(self) -> None:
        """No sign of a rounding error makes an inverse or a logarithm."""
        stream = random.Random(757)
        for turn in range(40):
            n = stream.randint(2, 6)
            matrix = self.singular(stream, n, max(1, n - stream.randint(1, 2)))
            for mode in ("on", "off"):
                with use_kernels(mode), self.subTest(turn=turn, mode=mode):
                    with self.assertRaisesRegex(ZeroDivisionError, "no inverse"):
                        matrix_power(matrix, -1)
                    with self.assertRaises(BranchCutError):
                        matrix_logarithm(matrix)
                    with self.assertRaises(BranchCutError):
                        matrix_power(matrix, 0.5)
                    with self.assertRaises(ValueError):
                        matrix_function(admath.log, matrix)

    def test_chains_of_vectors(self) -> None:
        """All eigenvalues are zero, and computed ones are as large as ``1e-5``."""
        stream = random.Random(760)
        largest = 0.0
        for turn in range(20):
            n = 2 + turn % 3
            chain = [
                [stream.randint(1, 3) if j > i else 0 for j in range(n)]
                for i in range(n)
            ]
            for _ in range(6):
                i, j = stream.sample(range(n), 2)
                share = stream.choice((-1, 1))
                chain[i] = [
                    x + share * y for x, y in zip(chain[i], chain[j], strict=True)
                ]
                for row in chain:
                    row[j] -= share * row[i]
            matrix = [[float(v) for v in row] for row in chain]
            largest = max(largest, *map(abs, schur_form(matrix).eigenvalues))
            with self.subTest(turn=turn):
                with self.assertRaisesRegex(BranchCutError, "double"):
                    matrix_square_root(matrix)
                with self.assertRaises(ZeroDivisionError):
                    matrix_power(matrix, -1)
                with self.assertRaises(ValueError):
                    matrix_function(admath.log, matrix)
                # sin(N) = N - N^3/6, because the fourth power is zero.
                cube = times(times(matrix, matrix), matrix)
                exact = minus(matrix, [[v / 6.0 for v in row] for row in cube])
                found = matrix_function(admath.sin, matrix)
                rest = size(minus(found, exact))
                self.assertLess(rest, 1e-13 * (1.0 + size(matrix) ** 5))
        self.assertGreater(largest, 1e-6)

    def test_roots_of_singular_matrices(self) -> None:
        """One eigenvalue zero is no obstacle, whatever its computed sign is."""
        stream = random.Random(758)
        for turn in range(40):
            n = stream.randint(2, 6)
            g = [[stream.randint(-3, 3) for _ in range(n - 1)] for _ in range(n)]
            matrix = [[float(sum(map(int.__mul__, u, v))) for v in g] for u in g]
            if max(map(max, matrix)) == 0.0:
                continue
            with self.subTest(turn=turn):
                try:
                    root = matrix_square_root(matrix)
                except BranchCutError:  # The rank is smaller than n - 1.
                    self.assertLess(self.rank(matrix), n - 1)
                    continue
                rest = size(minus(times(root, root), matrix))
                self.assertLess(rest, 1e-14 * n * size(matrix))
                self.assertFalse(any(isinstance(v, complex) for r in root for v in r))

    def rank(self, matrix: Rows) -> int:
        """Return the rank of a matrix of whole numbers."""
        rows = [[Fraction(v) for v in row] for row in matrix]
        count = 0
        for j in range(len(rows)):
            place = next((i for i in range(count, len(rows)) if rows[i][j]), None)
            if place is None:
                continue
            rows[count], rows[place] = rows[place], rows[count]
            for i in range(count + 1, len(rows)):
                share = rows[i][j] / rows[count][j]
                rows[i] = [
                    a - share * b for a, b in zip(rows[i], rows[count], strict=True)
                ]
            count += 1
        return count

    def test_true_small_eigenvalues(self) -> None:
        """They are not mistaken for zero, and have digits relative to themselves."""
        found = matrix_logarithm(((1.0, 0.0), (0.0, 1e-30)))
        self.assertAlmostEqual(found[1][1], -30.0 * math.log(10.0), delta=1e-13)
        # Equal ones, of which some have a large condition number and others have not
        small = 2.0**-12
        rows = [[small * (i == j) for j in range(6)] for i in range(6)]
        rows[1][2], rows[2][3], rows[3][4], rows[5][5] = 1.0, 0.0625, 1.0, 1.375
        root = matrix_square_root(rows)
        self.assertEqual(root[0][0], 2.0**-6)
        self.assertEqual(root[5][5], math.sqrt(1.375))
        self.assertEqual(root[1][2], 2.0**5)  # The derivative of the root is 1/(2 r).
        stream = random.Random(759)
        for turn in range(30):
            n = stream.randint(2, 4)
            scales = [10.0 ** stream.uniform(-9.0, 0.0) for _ in range(n)]
            g = [[stream.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
            matrix = [[0.0] * n for _ in range(n)]
            for i in range(n):
                for j in range(i + 1):
                    value = sum(map(float.__mul__, g[i], g[j])) + (i == j)
                    matrix[i][j] = matrix[j][i] = value * scales[i] * scales[j]
            inverse = matrix_power(matrix, -1)
            exact = self.exact_inverse(matrix)
            rest = size(
                [
                    [float(Fraction(x) - y) for x, y in zip(r, s, strict=True)]
                    for r, s in zip(inverse, exact, strict=True)
                ]
            )
            whole = size([[float(v) for v in row] for row in exact])
            with self.subTest(turn=turn):
                self.assertLess(rest, 1e-9 * whole)

    def test_several_small_eigenvalues(self) -> None:
        """The smallest one is lost in the errors of the others at first."""
        shape = (
            (2.0, 1.0, 1.0, -0.5),
            (1.0, 3.0, -1.0, 0.25),
            (1.0, -1.0, 2.5, 1.0),
            (-0.5, 0.25, 1.0, 4.0),
        )
        for scales in ((1.0, 1e-5, 1e-9, 1e-11), (1e-5, 1e-12, 1.0, 1e-5)):
            matrix = [
                [v * x * y for v, y in zip(row, scales, strict=True)]
                for row, x in zip(shape, scales, strict=True)
            ]
            exact = self.exact_inverse(matrix)
            place = max(range(4), key=lambda i, e=exact: e[i][i])
            largest = exact[place][place]
            with self.subTest(scales=scales):
                self.assertGreater(largest, 1e21)
                found = Fraction(matrix_power(matrix, -1)[place][place])
                self.assertAlmostEqual(float(found / largest), 1.0, delta=1e-7)
                # The trace of the logarithm is the logarithm of the determinant.
                logarithm = matrix_logarithm(matrix)
                total = sum(logarithm[i][i] for i in range(4))
                expected = math.log(float(self.determinant(matrix) * 10**60))
                expected -= 60.0 * math.log(10.0)
                self.assertAlmostEqual(total, expected, delta=1e-7)

    def test_matrices_far_from_normal(self) -> None:
        """Eigenvalues with some digits are no zeros, although no residual helps them.

        ``R`` is the root of its square. The errors of the eigenvalues of ``R^2`` are
        many times larger than a rounding error of the matrix.
        """
        turn = ((1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 0.0, 0.0), (0.0, -1.0, 1.0, 0.0))
        turn = (*turn, (1.0, 0.0, 1.0, 1.0))
        back = ((1.0, 0.0, 0.0, 0.0), (-1.0, 1.0, 0.0, 0.0), (-1.0, 1.0, 1.0, 0.0))
        back = (*back, (0.0, -1.0, -1.0, 1.0))
        for diagonal, gains, digits in (
            ((2.0, 2.0, 1.0, 1.5), (30.0, 15.0), 9),
            ((1.0, 0.75, 0.625, 2.0), (30.0, 30.0), 7),
            ((1.0, 0.75, 0.625, 2.0), (300.0, 300.0), 2),
        ):
            rows = [[v * (i == j) for j in range(4)] for i, v in enumerate(diagonal)]
            rows[0][1], rows[1][2] = gains
            root = times(times(turn, rows), back)
            square = times(root, root)
            with self.subTest(gains=gains, diagonal=diagonal):
                found = matrix_square_root(square)
                rest = size(minus(found, root)) / size(root)
                self.assertLess(rest, 10.0**-digits)
                values = [v.real for v in schur_form(square).eigenvalues]
                self.assertLess(min(values), 1e-3 * size(square))

    def determinant(self, matrix: Rows) -> Fraction:
        """Return the determinant of a positive definite matrix in fractions."""
        rows = [[Fraction(v) for v in row] for row in matrix]
        total = Fraction(1)
        for j in range(len(rows)):
            total *= rows[j][j]
            for i in range(j + 1, len(rows)):
                share = rows[i][j] / rows[j][j]
                rows[i] = [a - share * b for a, b in zip(rows[i], rows[j], strict=True)]
        return total

    def exact_inverse(self, matrix: Rows) -> list[list[Fraction]]:
        """Return the inverse in fractions."""
        n = len(matrix)
        rows = [
            [Fraction(v) for v in row] + [Fraction(i == j) for j in range(n)]
            for i, row in enumerate(matrix)
        ]
        for j in range(n):
            place = next(i for i in range(j, n) if rows[i][j])
            rows[j], rows[place] = rows[place], rows[j]
            rows[j] = [v / rows[j][j] for v in rows[j]]
            for i in range(n):
                if i != j:
                    share = rows[i][j]
                    rows[i] = [
                        a - share * b for a, b in zip(rows[i], rows[j], strict=True)
                    ]
        return [row[n:] for row in rows]


class ChangeTests(unittest.TestCase):
    """Derivatives and condition numbers."""

    def test_derivatives_with_closed_forms(self) -> None:
        """Square, inverse and exponential."""
        rng = random.Random(7)
        for n in (1, 3, 6):
            a, e = gaussian(rng, n), gaussian(rng, n)
            found = function_derivative(lambda x: x * x, a, e)
            wanted = [
                [p + q for p, q in zip(r, s, strict=True)]
                for r, s in zip(times(a, e), times(e, a), strict=True)
            ]
            self.assertLess(size(minus(found, wanted)), 1e-13 * size(wanted))
            inverse = matrix_power(a, -1)
            found = function_derivative(lambda x: 1 / x, a, e)
            wanted = [[-v for v in row] for row in times(times(inverse, e), inverse)]
            self.assertLess(
                size(minus(found, wanted)), 1e-11 * size(inverse) ** 2 * size(e)
            )
            step = 1e-5
            up = matrix_function(
                admath.exp, minus(a, [[-step * v for v in row] for row in e])
            )
            down = matrix_function(
                admath.exp, minus(a, [[step * v for v in row] for row in e])
            )
            found = function_derivative(admath.exp, a, e)
            wanted = [[v / (2.0 * step) for v in row] for row in minus(up, down)]
            self.assertLess(size(minus(found, wanted)), 1e-8 * size(wanted))
        with self.assertRaises(ValueError):
            function_derivative(admath.exp, [[1.0]], unit(2))

    def test_condition(self) -> None:
        """Values that are known: a normal matrix and a small block."""
        # For normal matrices the largest divided difference of the eigenvalues.
        turn = ((0.6, -0.8), (0.8, 0.6))
        a = times(times(turn, [[1.0, 0.0], [0.0, 3.0]]), turned(turn))
        found = function_condition(admath.exp, a)
        self.assertAlmostEqual(found.absolute, math.exp(3.0), delta=1e-2)
        relative = (
            math.exp(3.0) * math.sqrt(10.0) / math.hypot(math.exp(1), math.exp(3))
        )
        self.assertAlmostEqual(found.relative, relative, delta=1e-2)
        self.assertAlmostEqual(size(found.direction), 1.0, delta=1e-12)
        # The identity function has the condition one.
        rng = random.Random(8)
        found = function_condition(lambda x: 1 * x, gaussian(rng, 5))
        self.assertAlmostEqual(found.relative, 1.0, delta=1e-12)
        # A change in the lower corner of a small block has the largest effect on x^2.
        found = function_condition(lambda x: x * x, [[0.0, 10.0], [0.0, 0.0]])
        self.assertAlmostEqual(found.absolute, 10.0 * math.sqrt(2.0), delta=0.05)
        with self.assertRaises(ValueError):
            function_condition(admath.exp, [[1.0]], steps=0)

    def test_condition_against_the_whole_map(self) -> None:
        """The largest singular value of the matrix of the derivative."""
        rng = random.Random(10)
        for program in (admath.sin, admath.exp, lambda x: 1 / (x - 5)):
            n = 4
            a = gaussian(rng, n)
            a[0][1], a[1][0] = 6.0, -3.0
            columns = []
            for i in range(n):
                for j in range(n):
                    e = [[float((p, q) == (i, j)) for q in range(n)] for p in range(n)]
                    image = function_derivative(program, a, e)
                    columns.append([v for row in image for v in row])
            exact = singular_value_decomposition(
                tuple(map(tuple, columns))
            ).singular_values[0]
            found = function_condition(program, a).absolute
            self.assertAlmostEqual(found / exact, 1.0, delta=2e-3)

    def test_the_condition_is_reached(self) -> None:
        """The direction in the result has the effect that is claimed."""
        rng = random.Random(9)
        a = gaussian(rng, 5)
        found = function_condition(admath.sin, a)
        effect = function_derivative(admath.sin, a, found.direction)
        self.assertAlmostEqual(size(effect) / found.absolute, 1.0, delta=1e-9)
        for _ in range(20):
            e = gaussian(rng, 5)
            self.assertLess(
                size(function_derivative(admath.sin, a, e)) / size(e),
                1.02 * found.absolute,
            )


if __name__ == "__main__":
    unittest.main()
