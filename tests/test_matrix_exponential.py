"""Exponentials of matrices and the noise of linear systems over a step."""

import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction

from uncertis.core.kernels import use_kernels
from uncertis.numerics.linalg import (
    discretize_linear_sde,
    matrix_exponential,
    stationary_covariance,
)
from uncertis.numerics.linalg._exponential import (
    MOST_LOST,
    squared_series,
    squared_triangle,
)
from uncertis.numerics.linalg.nonsymmetric import _prepared, balance

MODES = ("on", "off")
UNIT = 2.0**-53
BITS = 1600

Matrix = Sequence[Sequence[float | Fraction]]


def times(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    """Return a product of matrices whose entries are multiples of ``2^-BITS``."""
    columns = list(zip(*b, strict=True))
    return [
        [sum(x * y for x, y in zip(row, c, strict=True)) >> BITS for c in columns]
        for row in a
    ]


def whole(matrix: Matrix) -> list[list[int]]:
    """Return ``2^BITS exp(M)`` with about 500 digits."""
    one = 1 << BITS
    size = len(matrix)
    norm = max(sum(abs(float(v)) for v in row) for row in matrix)
    turns = max(0, math.frexp(norm)[1] + 6)
    small = [[int(Fraction(v) * one) >> turns for v in row] for row in matrix]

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
    return total


def exact(matrix: Matrix) -> list[list[float]]:
    """Return ``exp(M)``, every entry rounded once."""
    return [[v / (1 << BITS) for v in row] for row in whole(matrix)]


def exact_noise(drift: Matrix, load: Matrix) -> list[list[float]]:
    """Return ``int_0^1 exp(s F) W exp(s F') ds`` from the exponential of a block.

    ``exp([[F, W], [0, -F']]) = [[A, B], [0, A'^(-1)]]``, and the integral is ``B A'``.
    """
    size = len(drift)
    zero = [0.0] * size
    rows = [[*f, *w] for f, w in zip(drift, load, strict=True)]
    rows += [[*zero, *(-v for v in c)] for c in zip(*drift, strict=True)]
    block = whole(rows)[:size]
    first = [list(c) for c in zip(*(row[:size] for row in block), strict=True)]
    found = times([row[size:] for row in block], first)
    return [[v / (1 << BITS) for v in row] for row in found]


def loss(matrix: Matrix, most: float = math.inf) -> float:
    """Return what the squares of ``exp(M / 2^s)`` lose."""
    return squared_series(*_prepared(matrix), None, 19, most)[2]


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


def scaled(rows: Sequence[Sequence[float]], share: float) -> list[list[float]]:
    """Return a multiple of a matrix."""
    return [[share * v for v in row] for row in rows]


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
        lossy = refused = 0
        for turn in range(40):
            matrix = far_from_normal(stream, stream.randint(2, 6))
            answer = exact(matrix)
            allowed = 20.0 * room(matrix, answer, turn)
            units = balance(matrix)[1]
            for mode in MODES:
                with use_kernels(mode), self.subTest(turn=turn, mode=mode):
                    try:
                        found = matrix_exponential(matrix)
                    except ArithmeticError:  # Rounding errors change all digits.
                        whole = difference(answer, scaled(answer, 0.0), units)
                        self.assertGreater(allowed, whole)
                        refused += 1
                        continue
                    self.assertLessEqual(difference(found, answer, units), allowed)
            lossy += loss(matrix) > 2.0**10
        self.assertGreater(lossy, 15)
        self.assertLess(refused, 8)

    def test_no_digit_is_left(self) -> None:
        """A rounding error of the matrix moves both eigenvalues by more than one.

        ``exp(-I + d N) = exp(-1) (I + d N)`` for ``N^2 = 0``.
        """
        load = ((1.0, 0.0), (0.0, 1.0))
        for gain in (2.0**27, 1e9):
            matrix = ((gain - 1.0, gain), (-gain, -gain - 1.0))
            for mode in MODES:
                with use_kernels(mode), self.subTest(gain=gain, mode=mode):
                    with self.assertRaisesRegex(ArithmeticError, "no digit"):
                        matrix_exponential(matrix)
                    with self.assertRaisesRegex(ArithmeticError, "no digit"):
                        discretize_linear_sde(matrix, load, 1.0)

    def test_results_without_digits_that_are_nearly_zero(self) -> None:
        """After a long time nothing is left of a stable state, and this is known."""
        gain = 2.0**20
        matrix = scaled(((gain - 1.0, gain), (-gain, -gain - 1.0)), 300.0)
        for mode in MODES:
            with use_kernels(mode), self.subTest(mode=mode):
                found = matrix_exponential(matrix)
                self.assertLess(length(found), 1e-100)
                self.assertGreater(length(found), 0.0)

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
            found, _, lost = squared_series(*parts, None, 19, math.inf)
            other = squared_triangle(*parts, None)[0]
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


def rounded(stream: random.Random, matrix: Matrix) -> list[list[Fraction]]:
    """Return the matrix after a relative change of every entry by about 2^-53."""
    return [
        [Fraction(v) * (1 + Fraction(UNIT * stream.gauss(0.0, 1.0))) for v in row]
        for row in matrix
    ]


class StiffTests(unittest.TestCase):
    """Fast and slow states together: every entry has its own digits."""

    def assert_entries(self, matrix: list[list[float]], seed: int) -> None:
        """Compare every entry with what rounding the entries of the matrix changes."""
        stream = random.Random(seed)
        size = len(matrix)
        answer = exact(matrix)
        others = [exact(rounded(stream, matrix)) for _ in range(3)]
        for mode in MODES:
            with use_kernels(mode), self.subTest(seed=seed, mode=mode):
                found = matrix_exponential(matrix)
                for i in range(size):
                    for j in range(size):
                        value = answer[i][j]
                        near = max(abs(other[i][j] - value) for other in others)
                        self.assertLessEqual(
                            abs(found[i][j] - value),
                            30.0 * (near + size * UNIT * abs(value)) + 1e-300,
                        )

    def test_rates_of_jumps(self) -> None:
        """Probabilities of a process whose rates span twelve powers of ten."""
        stream = random.Random(755)
        for turn in range(40):
            size = stream.randint(2, 5)
            time = 10.0 ** stream.uniform(-6.0, 3.0)
            matrix = [
                [
                    time * 10.0 ** stream.uniform(-6.0, 6.0)
                    if i != j and stream.random() < 0.7
                    else 0.0
                    for j in range(size)
                ]
                for i in range(size)
            ]
            for i, row in enumerate(matrix):
                row[i] = -math.fsum(row)
            self.assert_entries(matrix, turn)
            self.assertGreaterEqual(min(map(min, matrix_exponential(matrix))), 0.0)

    def test_coupled_states(self) -> None:
        """Rates from 0.0001 to a million that push each other."""
        stream = random.Random(756)
        for turn in range(40):
            size = stream.randint(2, 5)
            rates = [10.0 ** stream.uniform(-4.0, 6.0) for _ in range(size)]
            time = 10.0 ** stream.uniform(-5.0, 2.0)
            matrix = [
                [
                    time * (-r if i == j else stream.gauss(0.0, 0.2) * min(r, s))
                    for j, s in enumerate(rates)
                ]
                for i, r in enumerate(rates)
            ]
            self.assert_entries(matrix, turn)

    def test_two_forms_of_the_diagonal(self) -> None:
        """``x_ii`` and ``x_ii - 1`` must not get errors of their own.

        The eigenvalue zero of these matrices belongs to no single state. The numbers on
        the diagonal go far away from one and come back to it. The first matrix is made
        by squares. The second one loses more and goes through its triangular form.
        """
        for matrix, squares in (
            (
                [
                    [-599.73, -1198.13, -1198.8],
                    [599.73, 1198.13, 1198.8],
                    [-799.87, -1599.07, -1599.4],
                ],
                True,
            ),
            (
                [
                    [-4636.69, -22863.0, -10179.4],
                    [-1104.83, -5561.61, -2485.17],
                    [3928.32, 19324.4, 8600.35],
                ],
                False,
            ),
        ):
            self.assertEqual(loss(matrix) <= MOST_LOST, squares)
            answer = exact(matrix)
            units = balance(matrix)[1]
            allowed = 10.0 * room(matrix, answer, 0)
            for mode in MODES:
                with use_kernels(mode), self.subTest(mode=mode, squares=squares):
                    found = matrix_exponential(matrix)
                    self.assertLessEqual(difference(found, answer, units), allowed)

    def test_a_slow_state_beside_a_lossy_block(self) -> None:
        """The triangular form keeps the digits of a slow state as well."""
        c = 1e6
        matrix = [[c - 2.0, c, 0.0], [-c, -c - 2.0, 0.0], [0.0, 0.0, -1e-3]]
        self.assertGreater(loss(matrix), 2.0**10)
        load = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]
        for mode in MODES:
            with use_kernels(mode), self.subTest(mode=mode):
                flow, noise = discretize_linear_sde(matrix, load, 1.0)
                self.assertAlmostEqual(flow[2][2], math.exp(-1e-3), delta=3e-16)
                self.assertAlmostEqual(
                    noise[2][2], -1e3 * math.expm1(-2e-3), delta=3e-15
                )


class LossTests(unittest.TestCase):
    """The size of the squares shows what they lose."""

    def test_normal_matrices_lose_nothing(self) -> None:
        """Symmetric matrices, turns, and matrices without negative couplings."""
        for size in (2, 3, 6):
            symmetric = [
                [-30.0 / (1 + abs(i - j)) - 50.0 * (i == j) for j in range(size)]
                for i in range(size)
            ]
            turning = [
                [100.0 / (1 + i + j) * ((i > j) - (i < j)) for j in range(size)]
                for i in range(size)
            ]
            jumps = [
                [
                    1e4 * (j + 1) if i < j else 1.0 if i > j else -1e4 * size**2
                    for j in range(size)
                ]
                for i in range(size)
            ]
            for matrix in (symmetric, turning, jumps):
                for mode in MODES:
                    with use_kernels(mode), self.subTest(size=size, mode=mode):
                        self.assertLess(loss(matrix), 1.0 + 1e-12)

    def test_the_loss_of_a_double_eigenvalue(self) -> None:
        """The factors of the squares follow from a formula.

        ``exp(h (-r I + c N)) = exp(-r h) (I + h c N)`` for ``N = [[1, 1], [-1, -1]]``,
        so the sum of its squares is ``exp(-2 r h) (2 + (2 h c)^2)``.
        """
        c = 1000.0
        for rate in (1.0, 700.0):  # The last squares are below the smallest float.
            matrix = ((c - rate, c), (-c, -c - rate))
            self.assertEqual(_prepared(matrix)[1], (0, 0))
            turns = math.frexp(2.0 * c + rate)[1] + 1
            expected = 1.0
            for k in range(turns, 0, -1):
                a, b = (2.0 + (2.0 * c / 2.0**m) ** 2 for m in (k, k - 1))
                expected *= max(1.0, a / math.sqrt(2.0 * b))
            for mode in MODES:
                with use_kernels(mode), self.subTest(rate=rate, mode=mode):
                    lost = loss(matrix)
                    self.assertAlmostEqual(lost / expected, 1.0, delta=1e-6)
                    self.assertTrue(100.0 < loss(matrix, 100.0) < lost)


class NoiseTests(unittest.TestCase):
    """The noise of a linear system over a step."""

    def assert_close(
        self, found: Matrix, answer: list[list[float]], limit: float
    ) -> None:
        """Compare every entry with the deviations of its two states."""
        deviations = [math.sqrt(row[i]) for i, row in enumerate(answer)]
        for i, rows in enumerate(zip(found, answer, strict=True)):
            for j, (v, w) in enumerate(zip(*rows, strict=True)):
                self.assertLessEqual(abs(v - w), limit * deviations[i] * deviations[j])

    def test_a_fast_and_a_slow_state(self) -> None:
        """A step that is long for one state and short for the other one.

        The formula with a block matrix gave a variance of a million instead of 0.44
        for the rate 60.
        """
        load = [[1.0, 0.2], [0.2, 1.0]]
        for rate in (2.0, 36.0, 60.0, 300.0):
            drift = [[-1.0, 1.0], [0.3, -rate]]
            answer = exact_noise(drift, load)
            for mode in MODES:
                with use_kernels(mode), self.subTest(rate=rate, mode=mode):
                    found = discretize_linear_sde(drift, load, 1.0)[1]
                    self.assert_close(found, answer, 1e-14)

    def test_random_systems(self) -> None:
        """Matrices far from normal, with units, for loads of any rank."""
        stream = random.Random(754)
        for turn in range(30):
            size = stream.randint(1, 5)
            drift = [
                [v / 30.0 for v in row] for row in far_from_normal(stream, max(2, size))
            ]
            size = len(drift)
            units = [2.0 ** stream.randint(-20, 20) for _ in range(size)]
            drift = [
                [v * a / b for v, b in zip(row, units, strict=True)]
                for row, a in zip(drift, units, strict=True)
            ]
            half = [
                [stream.gauss(0.0, 1.0) * a for _ in range(stream.choice((1, size)))]
                for a in units
            ]
            width = min(map(len, half))
            load = [
                [math.fsum(a[k] * b[k] for k in range(width)) for b in half]
                for a in half
            ]
            answer = exact_noise(drift, load)
            allowed = self.room(drift, load, answer, turn)
            for mode in MODES:
                with use_kernels(mode), self.subTest(turn=turn, mode=mode):
                    flow, noise = discretize_linear_sde(drift, load, 1.0)
                    self.assertEqual(flow, matrix_exponential(drift))
                    self.assertEqual(noise, tuple(zip(*noise, strict=True)))
                    self.assert_close(noise, answer, allowed)

    def room(
        self,
        drift: list[list[float]],
        load: list[list[float]],
        answer: list[list[float]],
        seed: int,
    ) -> float:
        """Return 20 times what rounding errors of the drift change, or more."""
        stream = random.Random(seed)
        balanced, units = balance(drift)
        unit = UNIT * length(balanced)
        deviations = [math.sqrt(row[i]) for i, row in enumerate(answer)]
        near = 0.0
        for _ in range(2):
            moved = [
                [
                    Fraction(v) + Fraction(unit * stream.gauss(0.0, 1.0) * a / b)
                    for v, b in zip(row, units, strict=True)
                ]
                for row, a in zip(drift, units, strict=True)
            ]
            other = exact_noise(moved, load)
            near = max(
                near,
                *(
                    abs(v - w) / (a * b)
                    for *rows, a in zip(other, answer, deviations, strict=True)
                    for v, w, b in zip(*rows, deviations, strict=True)
                ),
            )
        return 20.0 * (near + len(drift) * UNIT)

    def test_a_long_step_gives_the_stationary_covariance(self) -> None:
        """The solution of the Lyapunov equation, for rates from 0.001 to a million."""
        rates = (1e-3, 1.0, 50.0, 1e6)
        drift = [
            [-r if i == j else 0.3 * min(r, s) for j, s in enumerate(rates)]
            for i, r in enumerate(rates)
        ]
        load = [[1.0 + (i == j) for j in range(4)] for i in range(4)]
        expected = stationary_covariance(drift, load)
        for mode in MODES:
            with use_kernels(mode), self.subTest(mode=mode):
                found = discretize_linear_sde(drift, load, 1e5)[1]
                self.assert_close(
                    found, [[float(v) for v in row] for row in expected], 1e-11
                )

    def test_results_out_of_range(self) -> None:
        """An infinite variance is refused, also if the transition is finite."""
        for rate in (400.0, 800.0):
            for mode in MODES:
                with use_kernels(mode), self.subTest(rate=rate, mode=mode):
                    with self.assertRaisesRegex(OverflowError, "range"):
                        discretize_linear_sde([[rate]], [[1.0]], 1.0)

    def test_loads_of_any_size(self) -> None:
        """No load, and loads that are almost too small or too large for floats."""
        drift = [[-1.0, 0.5], [0.0, -2.0]]
        zero = [[0.0, 0.0], [0.0, 0.0]]
        one = discretize_linear_sde(drift, [[1.0, 0.0], [0.0, 2.0]], 0.5)[1]
        for mode in MODES:
            with use_kernels(mode), self.subTest(mode=mode):
                found = discretize_linear_sde(drift, zero, 0.5)[1]
                self.assertEqual(found, ((0.0, 0.0), (0.0, 0.0)))
                for size in (2.0**-1000, 2.0**1000):
                    load = [[size, 0.0], [0.0, 2.0 * size]]
                    found = discretize_linear_sde(drift, load, 0.5)[1]
                    self.assertEqual(
                        found, tuple(tuple(size * v for v in row) for row in one)
                    )
                still = discretize_linear_sde(zero, [[2.0, 1.0], [1.0, 3.0]], 0.25)[1]
                self.assertEqual(still, ((0.5, 0.25), (0.25, 0.75)))


if __name__ == "__main__":
    unittest.main()
