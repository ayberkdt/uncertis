"""Measure the errors of general matrices against ball arithmetic (ADR-0765).

Usage (from the repository root; needs ``python-flint``, which holds the library Arb,
NumPy and SciPy)::

    python tools/matrix_errors.py --matrices 10000 --workers 2 --out errors.json
    python tools/matrix_errors.py --only "random entries" --matrices 500
    python tools/matrix_errors.py --page errors.json

Every kind of matrix is drawn from its own stream of random numbers. The references are
formed for exactly the doubles that the library gets. Eigenvalues and exponentials are
balls, numbers with a proved bound of their error. Roots and logarithms are formed with
500 bits or more by another method than that of the library, and then the square of the
root and the exponential of the logarithm are compared with the matrix.

Errors are counted in units of ``n 2^-53`` for ``n`` rows, relative to what a change of
the matrix by one such unit can cause:

- the triangular form ``A = Q T Q'`` and an eigenvalue by the smallest change of ``A``
  for which they are exact,
- a simple eigenvalue also by its distance from the exact one, divided by its condition
  number,
- a function of a matrix by the distance from the exact value, divided by one plus the
  condition number of the function at this matrix,
- for long times and high powers in the units in which the matrix is balanced, and by
  three random changes of the matrix instead of its condition number,
- the noise of a system over a step entry by entry, relative to the deviations of the
  two states.

A change of the matrix by a few units can also put an eigenvalue on a branch cut or on
the imaginary axis. Such matrices are left out of the measures above, because a function
may refuse them. If it answers, its relative error is measured.

``--page`` writes the table of the results into the document that explains them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "research" / "computing-core" / "matrices.md"
BEGIN, END = "<!-- table: begin -->\n", "<!-- table: end -->\n"
UNIT = 2.0**-53
#: Bits of the references; the next number is taken if a check of a reference fails.
BITS = (500, 1500, 5000)
#: Numbers of rows; matrices with a pair of rows for every body have an even number.
SIZES = (2, 3, 4, 5, 6, 7, 8, 10)
#: Share of the matrices for which the condition number of the library is formed
SHARE = 0.05
#: Long times and high powers are measured for every fifth matrix. They need many bits.
EVERY = 5

Stream = random.Random
Rows = list[list[float]]
Ball = Any


# -- Kinds of matrices -----------------------------------------------------------------


def power_of_ten(r: Stream, low: float, high: float) -> float:
    """Return ten to a uniform exponent."""
    return 10.0 ** r.uniform(low, high)


def turned(r: Stream, rows: Rows) -> Rows:
    """Return ``Q M Q'`` for a random orthogonal matrix ``Q``, rounded."""
    for _ in range(2):
        v = [r.gauss(0.0, 1.0) for _ in rows]
        size = sum(x * x for x in v)
        heads = [
            2.0 / size * sum(map(float.__mul__, v, column))
            for column in zip(*rows, strict=True)
        ]
        rows = [
            [a - x * h for a, h in zip(row, heads, strict=True)]
            for x, row in zip(v, rows, strict=True)
        ]
        ends = [2.0 / size * sum(map(float.__mul__, v, row)) for row in rows]
        rows = [
            [a - e * x for a, x in zip(row, v, strict=True)]
            for e, row in zip(ends, rows, strict=True)
        ]
    return rows


def random_entries(r: Stream, n: int) -> Rows:
    """Return independent normal entries."""
    size = power_of_ten(r, -2, 2)
    return [[size * r.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]


def different_units(r: Stream, n: int) -> Rows:
    """Return a matrix whose states have units up to ten powers of ten apart."""
    units = [power_of_ten(r, -5, 5) for _ in range(n)]
    return [
        [r.gauss(0.0, 1.0) * units[j] / units[i] for j in range(n)] for i in range(n)
    ]


def equal_eigenvalues(r: Stream, n: int) -> Rows:
    """Return Jordan blocks with a small change, half of them turned."""
    values = [float(r.randint(-2, 2)) or r.gauss(0.0, 1.0) for _ in range(2)]
    noise = r.choice((0.0, power_of_ten(r, -16, -4)))
    rows = [[noise * r.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        rows[i][i] += values[i >= r.randint(1, n)] if i else values[0]
        if i and r.random() < 0.7:
            rows[i - 1][i] += r.choice((1.0, 1.0, power_of_ten(r, -3, 2)))
    return turned(r, rows) if r.random() < 0.5 else rows


def far_from_normal(r: Stream, n: int) -> Rows:
    """Return a triangle with large entries above the diagonal, half of them turned."""
    size = power_of_ten(r, 0, 3)
    rows = [
        [r.gauss(0.0, size if j > i else 1.0) if j >= i else 0.0 for j in range(n)]
        for i in range(n)
    ]
    return turned(r, rows) if r.random() < 0.5 else rows


def companion(r: Stream, n: int) -> Rows:
    """Return the matrix of a polynomial with roots on a circle or in a group."""
    centre, spread = r.uniform(-2, 2), power_of_ten(r, -2, 0.5)
    roots: list[complex] = []
    while len(roots) < n:
        x, y = centre + spread * r.gauss(0, 1), spread * r.gauss(0, 1)
        pair = n - len(roots) > 1 and r.random() < 0.5
        roots += [complex(x, y), complex(x, -y)] if pair else [complex(x, 0.0)]
    parts = [1.0 + 0.0j]
    for root in roots:
        longer = [*parts, 0.0j]
        for k, value in enumerate(parts):
            longer[k + 1] -= root * value
        parts = longer
    rows = [[float(j == i - 1) for j in range(n)] for i in range(n)]
    rows[0] = [-value.real for value in parts[1:]]
    return rows


def rates(r: Stream, n: int) -> Rows:
    """Return the rates of a process that jumps between states."""
    rows = [
        [
            power_of_ten(r, -3, 1) if i != j and r.random() < 0.6 else 0.0
            for j in range(n)
        ]
        for i in range(n)
    ]
    for i in range(n):
        rows[i][i] = -math.fsum(rows[i])
    return rows


def whole_numbers(r: Stream, n: int) -> Rows:
    """Return small whole numbers; many of these matrices are singular."""
    most = r.choice((1, 1, 3, 9))
    return [[float(r.randint(-most, most)) for _ in range(n)] for _ in range(n)]


def oscillators(r: Stream, n: int) -> Rows:
    """Return masses on a line with springs and dampers."""
    half = max(1, n // 2)
    springs = [power_of_ten(r, -1, 3) for _ in range(half + 1)]
    masses = [power_of_ten(r, -1, 1) for _ in range(half)]
    friction = power_of_ten(r, -4, 0.5)
    rows = [[0.0] * (2 * half) for _ in range(2 * half)]
    for i in range(half):
        rows[i][half + i] = 1.0
        near = {
            i: springs[i] + springs[i + 1],
            i - 1: -springs[i],
            i + 1: -springs[i + 1],
        }
        for j, value in near.items():
            if 0 <= j < half:
                rows[half + i][j] = -value / masses[i]
                rows[half + i][half + j] = -friction * value / masses[i]
    return rows


def rotations(r: Stream, n: int) -> Rows:
    """Return a rotation times a number close to one."""
    size = r.choice((1.0, r.uniform(0.5, 2.0)))
    rows = [[size * float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(2 * n):
        i, j = r.sample(range(n), 2)
        angle = r.uniform(-math.pi, math.pi)
        c, s = math.cos(angle), math.sin(angle)
        one, two = rows[i], rows[j]
        rows[i] = [c * a - s * b for a, b in zip(one, two, strict=True)]
        rows[j] = [s * a + c * b for a, b in zip(one, two, strict=True)]
    return rows


def low_rank(r: Stream, n: int) -> Rows:
    """Return a product of two columns with a small change of all entries."""
    u, v = ([r.gauss(0.0, 1.0) for _ in range(n)] for _ in range(2))
    noise = power_of_ten(r, -14, -1)
    return [[a * b + noise * r.gauss(0.0, 1.0) for b in v] for a in u]


KINDS: dict[str, Callable[[Stream, int], Rows]] = {
    "random entries": random_entries,
    "different units": different_units,
    "equal eigenvalues": equal_eigenvalues,
    "far from normal": far_from_normal,
    "polynomials": companion,
    "rates of jumps": rates,
    "small whole numbers": whole_numbers,
    "springs and dampers": oscillators,
    "rotations": rotations,
    "nearly of rank one": low_rank,
}


# -- References ------------------------------------------------------------------------


class NoReferenceError(ArithmeticError):
    """The reference cannot be formed for this matrix."""


def balls(rows: Sequence[Sequence[Any]]) -> Any:
    """Return a real matrix of balls with exactly these numbers."""
    from flint import arb_mat

    return arb_mat([list(row) for row in rows])


def centre(matrix: Any) -> Any:
    """Return the matrix without the radii of its balls."""
    return matrix.mid()


def unit_matrix(n: int) -> Any:
    """Return the unit matrix in balls."""
    return balls([[float(i == j) for j in range(n)] for i in range(n)])


def as_doubles(matrix: Any) -> Any:
    """Return the entries as an array of doubles."""
    import numpy

    return numpy.array([[float(v.mid()) for v in row] for row in matrix.tolist()])


def size(matrix: Any) -> float:
    """Return the length of a matrix of balls as a vector, a double."""
    return math.sqrt(sum(float((v * v).upper()) for v in matrix.entries()))


def exact_root(matrix: Any) -> Any:
    """Return the principal square root.

    The iteration of Denman and Beavers, scaled by determinants, meets the root from
    every matrix without an eigenvalue on the negative real axis.
    """
    from flint import arb, ctx

    n = matrix.nrows()
    x, y = matrix, unit_matrix(n)
    for _ in range(100):
        scale = arb(1)
        if n > 0:
            level = abs(centre_of(x.det() * y.det()))
            if level > 0:
                scale = centre_of(level.root(2 * n)) ** -1
        one, two = x * scale, y * scale
        x_next = centre((one + centre(two.inv())) * 0.5)
        y = centre((two + centre(one.inv())) * 0.5)
        change = size(x_next - x)
        x = x_next
        if change < 2.0 ** max(-ctx.prec // 2 - 20, -1000) * size(x):
            break
    else:
        raise NoReferenceError("the iteration for the root does not end")
    if size(x * x - matrix) > 1e-60 * size(x) ** 2:
        raise NoReferenceError("the square of the root is not the matrix")
    return x


def centre_of(number: Any) -> Any:
    """Return a ball without its radius."""
    return number.mid()


def exact_logarithm(matrix: Any) -> Any:
    """Return the principal logarithm."""
    from flint import ctx

    n = matrix.nrows()
    one = unit_matrix(n)
    near, count = matrix, 0
    while size(near - one) > 2.0**-8:
        near = exact_root(near)
        count += 1
        if count > 200:
            raise NoReferenceError("the roots do not approach the unit matrix")
    z = centre((near - one) * centre((near + one).inv()))
    square, power, total, k = centre(z * z), z, z, 1
    while size(power) > 2.0 ** max(20 - ctx.prec, -1000) * size(z):
        power = centre(power * square)
        k += 2
        total = centre(total + power * (balls([[1.0]])[0, 0] / k))
    total = total * 2.0 ** (count + 1)
    if size(centre(total.exp()) - matrix) > 1e-50 * size(matrix):
        raise NoReferenceError("the exponential of the logarithm is not the matrix")
    return total


def with_enough_bits(formed: Callable[[Any], Any], matrix: Any) -> Any | None:
    """Return a reference with as many bits as its check needs, or ``None``."""
    from flint import ctx

    before = ctx.prec
    try:
        for bits in BITS:
            ctx.prec = bits
            try:
                return formed(matrix)
            except (NoReferenceError, ZeroDivisionError):
                continue
        return None
    finally:
        ctx.prec = before


# -- Condition numbers -----------------------------------------------------------------


def nodes() -> tuple[Any, Any]:
    """Return a rule of Gauss on ``[0, 1]`` that is exact up to degree 95."""
    import numpy

    x, w = numpy.polynomial.legendre.leggauss(48)
    return 0.5 * (x + 1.0), 0.5 * w


def slope_of_exponential(rows: Any) -> Any:
    """Return the derivative of the exponential as a matrix for the changes in a line.

    It is the integral of ``exp((1 - s) A) E exp(s A)`` over ``s`` from zero to one.
    """
    import numpy
    from scipy.linalg import expm

    points, weights = nodes()
    ways = expm(points[:, None, None] * rows[None])
    # The points lie symmetrically, so the powers for 1 - s are the same in reverse.
    n = len(rows)
    found = numpy.einsum("k,kab,kcd->adbc", weights, ways[::-1], ways)
    return found.reshape(n * n, n * n)


def exact_slope(
    matrix: Any, function: Callable[[Any], Any], derivative: Callable[[Any], Any]
) -> float:
    """Return the size of the derivative of a function of a matrix.

    It is formed from eigenvalues and vectors with 1,000 bits, because doubles say
    nothing about it where a change of the matrix has a large effect. Equal eigenvalues
    are moved apart by a change of the matrix by ``2^-200``.

    Args:
        matrix: The matrix.
        function: The function of a number.
        derivative: Its derivative.

    """
    import numpy
    from flint import acb_mat, arb, ctx

    before = ctx.prec
    n = matrix.nrows()
    try:
        ctx.prec = 1000
        try:
            values, left, right = acb_mat(matrix).eig(left=True, right=True)
        except ValueError:
            ctx.prec = 1500
            r = random.Random(1)
            change = arb(2) ** -200 * size(matrix)
            moved = [
                [v + change * r.gauss(0.0, 1.0) for v in row] for row in matrix.tolist()
            ]
            values, left, right = acb_mat(moved).eig(left=True, right=True)
        images = [function(v) for v in values]
        slopes = [
            [
                derivative(values[i])
                if i == j
                else (images[i] - images[j]) / (values[i] - values[j])
                for j in range(n)
            ]
            for i in range(n)
        ]
        # The derivative maps E to V (F * (V^-1 E V)) V^-1 with the slopes F. The entry
        # E_cd changes the entry (a, b) by sum_i V_ai W_ic sum_j F_ij V_dj W_jb.
        places = [(a, c) for a in range(n) for c in range(n)]
        first = acb_mat(
            [[right[a, i] * left[i, c] for i in range(n)] for a, c in places]
        )
        last = acb_mat(
            [[right[d, j] * left[j, b] for b, d in places] for j in range(n)]
        )
        whole = (first * (acb_mat(slopes) * last)).tolist()
        rows = numpy.array([[complex(v.mid()) for v in row] for row in whole])
        square = rows.reshape(n, n, n, n).transpose(0, 2, 1, 3).reshape(n * n, n * n)
        return float(numpy.linalg.norm(square, 2))
    finally:
        ctx.prec = before


def inverse_size(rows: Any) -> float | None:
    """Return the size of an inverse matrix, or ``None`` if doubles do not show it."""
    import numpy

    values = numpy.linalg.svd(rows, compute_uv=False)
    return 1.0 / float(values[-1]) if values[-1] > 1e-6 * values[0] else None


def slope_of_root(root: Any) -> Any:
    """Return the inverse of the derivative of the square root at the root."""
    import numpy

    one = numpy.eye(len(root))
    return numpy.kron(root, one) + numpy.kron(one, root.T)


# -- Measures --------------------------------------------------------------------------


@dataclass(slots=True)
class Tally:
    """Errors of one measure for one kind of matrix."""

    count: int = 0
    total: float = 0.0
    largest: float = 0.0
    refused: int = 0
    without_need: int = 0
    left_out: int = 0
    unfounded: int = 0
    hardest: dict[str, Any] = field(default_factory=dict)

    def add(
        self, error: float, matrix: Rows, extra: Callable[[], dict[str, Any]]
    ) -> None:
        """Count one error and keep the matrix if it is the hardest one."""
        self.count += 1
        self.total += error
        if not error <= self.largest:
            self.largest = error
            self.hardest = {
                "matrix": [[v.hex() for v in row] for row in matrix],
                **extra(),
            }

    def join(self, other: Tally) -> None:
        """Add the counts of another part of the same campaign."""
        if not other.largest <= self.largest:
            self.largest, self.hardest = other.largest, other.hardest
        self.count += other.count
        self.total += other.total
        self.refused += other.refused
        self.without_need += other.without_need
        self.left_out += other.left_out
        self.unfounded += other.unfounded


def split(number: Any) -> list[str]:
    """Return an exact number as the sum of two doubles, as text."""
    high = float(number.mid())
    return [high.hex(), float((number - high).mid()).hex()]


def triangle_errors(matrix: Rows, triangle: Any, turns: Any) -> tuple[float, float]:
    """Return the errors of ``A = Q T Q'`` and of ``Q Q' = I`` in units.

    Args:
        matrix: The matrix ``A``.
        triangle: ``T``.
        turns: The transpose of ``Q``.

    """
    n = len(matrix)
    q = balls(turns).transpose()
    lost = size(balls(matrix) - q * balls(triangle) * q.transpose())
    apart = size(q * q.transpose() - unit_matrix(n))
    whole = size(balls(matrix))
    return (lost / whole if whole else lost) / (n * UNIT), apart / (n * UNIT)


def smallest_change(matrix: Any, value: complex) -> float:
    """Return how far a matrix is from one with this eigenvalue (spectral norm)."""
    import numpy
    from flint import acb, acb_mat, ctx

    n = matrix.nrows()
    before = ctx.prec
    try:
        for bits in (300, 900, 2700):
            ctx.prec = bits
            shift = acb(value.real, value.imag)
            moved = acb_mat(matrix) - acb_mat(
                [[shift if i == j else 0 for j in range(n)] for i in range(n)]
            )
            try:
                inverse = moved.inv()
            except ZeroDivisionError:
                continue
            entries = [complex(v.mid()) for v in inverse.entries()]
            if all(math.isfinite(abs(v)) for v in entries):
                rows = numpy.array(entries).reshape(n, n)
                return 1.0 / float(numpy.linalg.norm(rows, 2))
        return 0.0
    finally:
        ctx.prec = before


def exact_eigenvalues(
    matrix: Any,
) -> tuple[list[complex], list[Any], list[float]] | None:
    """Return simple eigenvalues with their condition numbers, or ``None``."""
    from flint import acb_mat, ctx

    before = ctx.prec
    try:
        for bits in (150, 400, 1000):
            ctx.prec = bits
            try:
                values, left, right = acb_mat(matrix).eig(left=True, right=True)
            except ValueError:
                continue
            n = matrix.nrows()
            conditions = []
            for k in range(n):
                one = sum(abs(complex(left[k, j].mid())) ** 2 for j in range(n))
                two = sum(abs(complex(right[j, k].mid())) ** 2 for j in range(n))
                conditions.append(math.sqrt(one) * math.sqrt(two))
            return [complex(v.mid()) for v in values], values, conditions
        return None
    finally:
        ctx.prec = before


def function_error(
    found: Any, exact: Any, slope: float, whole: float
) -> tuple[float, float]:
    """Return the error of a function in units, and the size of one unit."""
    n = exact.nrows()
    unit = n * UNIT * (size(exact) + slope * whole)
    real = [[complex(v).real for v in row] for row in found]
    beside = [[complex(v).imag for v in row] for row in found]
    return math.hypot(size(balls(real) - exact), size(balls(beside))) / unit, unit


# -- One matrix ------------------------------------------------------------------------


def library() -> dict[str, Callable[..., Any]]:
    """Return the functions of the library that are measured."""
    sys.path.insert(0, str(ROOT / "src"))
    from uncertis.numerics import admath, linalg, spectral
    from uncertis.numerics.linalg._real_schur import real_schur
    from uncertis.numerics.matrix_equations import solve_sylvester

    return {
        "triangle": lambda matrix: real_schur(tuple(map(tuple, matrix)), True),
        "eigenvalues": linalg.eigenvalues_nonsymmetric,
        "vectors": linalg.eigen_nonsymmetric,
        "exponential": linalg.matrix_exponential,
        "square root": spectral.matrix_square_root,
        "logarithm": spectral.matrix_logarithm,
        "power": lambda matrix: spectral.matrix_power(matrix, 1.0 / 3.0),
        "power series": lambda matrix: spectral.matrix_function_with_error(
            admath.log, matrix
        ),
        "condition": lambda matrix: (
            spectral.function_condition(admath.exp, matrix).absolute
        ),
        "sign": spectral.matrix_sign,
        "Sylvester": lambda a, b, c: solve_sylvester(a, b, c).solution,
        "Lyapunov": linalg.solve_continuous_lyapunov,
        "whole power": spectral.matrix_power,
        "noise": lambda a, load: linalg.discretize_linear_sde(a, load, 1.0)[1],
    }


#: Every measure with its name in the table
MEASURES = {
    "triangle": "`A = Q T Q'`",
    "turns": "`Q Q' = I`",
    "eigenvalues": "eigenvalues, as a change of `A`",
    "sums": "sum of the eigenvalues",
    "simple eigenvalues": "simple eigenvalues",
    "vectors": "eigenvectors",
    "exponential": "exponential",
    "square root": "square root",
    "logarithm": "logarithm",
    "power": "power 1/3",
    "power series": "logarithm with an estimate",
    "estimate": "error over the estimate",
    "condition": "condition number, exact over estimated",
    "sign": "sign",
    "Sylvester": "`A X + X B = C`",
    "Lyapunov": "`F P + P F' + Q = 0`",
    "long exponential": "exponential for a long time",
    "whole power": "power with a whole exponent",
    "noise": "noise of a step",
    "beside the cut": "roots, logarithms and powers beside the cut",
    "beside the axis": "signs beside the imaginary axis",
}
#: Measures whose errors are relative to the result and not in units
RELATIVE = ("beside the cut", "beside the axis")


#: Largest errors in units that the test allows. Eigenvalues, their sums and vectors
#: inherit those of the triangular form.
LIMITS = {
    **dict.fromkeys(("triangle", "turns", "eigenvalues", "sums"), 20.0),
    **dict.fromkeys(("simple eigenvalues", "vectors"), 20.0),
    "Sylvester": 1.0,
    "Lyapunov": 1.0,
    "condition": 2.0,
    "estimate": 5.0,
    **dict.fromkeys(RELATIVE, 0.1),
}
USUAL = 10.0
#: Larger errors that are known. The page has their reasons.
EXCEPTIONS: dict[tuple[str, str], float] = {
    # Balanced units that are far apart multiply the errors of some entries.
    ("equal eigenvalues", "square root"): 25.0,
    ("equal eigenvalues", "sign"): 15.0,
    ("rates of jumps", "square root"): 20.0,
    # One power series for ten close eigenvalues; its own estimate covers the error.
    ("polynomials", "power series"): 15.0,
    # Many doublings of a step, and states that are quiet beside others.
    ("random entries", "noise"): 30.0,
    ("springs and dampers", "noise"): 15.0,
    ("equal eigenvalues", "noise"): 300.0,
    ("polynomials", "noise"): 600.0,
    ("small whole numbers", "noise"): 7_000.0,
}


def limit(kind: str, measure: str) -> float:
    """Return the largest error that is allowed for one kind of matrices."""
    return EXCEPTIONS.get((kind, measure), LIMITS.get(measure, USUAL))


def balanced(matrix: Rows) -> tuple[Any, list[float]]:
    """Return ``D^-1 A D`` with powers of two that make rows and columns alike."""
    import numpy
    from scipy.linalg import matrix_balance

    _, (scales, _) = matrix_balance(numpy.array(matrix), permute=False, separate=True)
    # The entries are formed here, because the product in doubles may leave the range.
    n = len(matrix)
    exact = balls(matrix)
    from flint import arb, arb_mat

    rows = [
        [exact[i, j] * arb(float(scales[j])) / arb(float(scales[i])) for j in range(n)]
        for i in range(n)
    ]
    return arb_mat(rows), [float(v) for v in scales]


def spectrum(
    matrix: Rows, functions: dict[str, Callable[..., Any]], tallies: dict[str, Tally]
) -> None:
    """Measure the triangle, the eigenvalues and the vectors."""
    from flint import acb, acb_mat

    n = len(matrix)
    form = functions["triangle"](matrix)
    lost, apart = triangle_errors(matrix, *form)
    tallies["triangle"].add(lost, matrix, dict)
    tallies["turns"].add(apart, matrix, dict)

    level, scales = balanced(matrix)
    whole = size(level)
    unit = n * UNIT * whole
    values = functions["eigenvalues"](matrix)
    if whole == 0.0:
        tallies["eigenvalues"].add(max(map(abs, values)), matrix, dict)
        return
    for value in values:
        change = smallest_change(level, value) / unit
        tallies["eigenvalues"].add(change, matrix, dict)
    # No eigenvalue is missing if their sum is right.
    total = acb(sum((balls([[v.real]])[0, 0] for v in values), balls([[0.0]])[0, 0]))
    trace = sum((level[k, k] for k in range(n)), balls([[0.0]])[0, 0])
    tallies["sums"].add(float(abs(total - trace).upper()) / unit, matrix, dict)
    simple = exact_eigenvalues(level)
    if simple is None:
        tallies["simple eigenvalues"].left_out += n
    else:
        match_values(matrix, values, simple, unit, tallies["simple eigenvalues"])

    pairs, vectors = functions["vectors"](matrix)
    for value, vector in zip(pairs, vectors, strict=True):
        moved = acb_mat(
            [
                [acb(v.real, v.imag) / acb(s)]
                for v, s in zip(vector, scales, strict=True)
            ]
        )
        rest = acb_mat(level) * moved - moved * acb(value.real, value.imag)
        top = math.sqrt(sum(float((abs(v) ** 2).upper()) for v in rest.entries()))
        length = math.sqrt(sum(float((abs(v) ** 2).lower()) for v in moved.entries()))
        error = top / length / unit if length else math.inf
        tallies["vectors"].add(error, matrix, dict)


def match_values(
    matrix: Rows,
    values: Sequence[complex],
    simple: tuple[list[complex], list[Any], list[float]],
    unit: float,
    tally: Tally,
) -> None:
    """Compare every eigenvalue that stands apart with its exact value."""
    from flint import acb

    near, exact, conditions = simple
    for k, (place, condition) in enumerate(zip(near, conditions, strict=True)):
        gap = min((abs(place - v) for j, v in enumerate(near) if j != k), default=1e300)
        reach = 1e4 * condition * unit
        if not reach <= 0.25 * gap:
            tally.left_out += 1  # The first order says nothing about a group.
            continue
        closest = min(values, key=lambda v, x=place: abs(v - x))
        found = acb(closest.real, closest.imag)
        error = float(abs(exact[k] - found).upper()) / (condition * unit)
        value = exact[k]
        tally.add(
            error,
            matrix,
            lambda v=value, c=condition: {
                "exact": [split(v.real), split(v.imag)],
                "unit": c * unit,
            },
        )


def exponentials(
    r: Stream,
    matrix: Rows,
    functions: dict[str, Callable[..., Any]],
    tallies: dict[str, Tally],
) -> None:
    """Measure the exponential of a matrix with a size from 0.001 to 30."""
    import numpy

    length = math.sqrt(math.fsum(v * v for row in matrix for v in row))
    if length == 0.0:
        return
    factor = power_of_ten(r, -3, 1.5) / length
    scaled = [[v * factor for v in row] for row in matrix]
    exact = balls(scaled).exp()
    slope = float(numpy.linalg.norm(slope_of_exponential(numpy.array(scaled)), 2))
    record(tallies["exponential"], functions["exponential"], scaled, exact, slope)
    if r.random() < SHARE:  # The estimate is a lower bound of the exact number.
        found = functions["condition"](scaled)
        quotient = slope / found if found else math.inf
        tallies["condition"].add(quotient, scaled, dict)


def record(
    tally: Tally,
    function: Callable[..., Any],
    matrix: Rows,
    exact: Any,
    slope: float,
    estimate: Tally | None = None,
) -> None:
    """Call a function and add its error.

    With ``estimate`` the function returns its own estimate as well. The quotient of the
    error and of the estimate, plus one unit for the matrix itself, is added there.
    """
    whole = math.sqrt(math.fsum(v * v for row in matrix for v in row))
    try:
        found = function(matrix)
    except (ArithmeticError, ValueError):
        tally.refused += 1
        n = len(matrix)
        if slope * whole * n * UNIT < 1e-3 * size(exact):
            tally.without_need += 1
        return
    claimed = 0.0
    if estimate is not None:
        found, claimed = found
    error, unit = function_error(found, exact, slope, whole)
    if estimate is not None:
        estimate.add(error * unit / (claimed + unit), matrix, dict)
    tally.add(
        error,
        matrix,
        lambda: {
            "exact": [[split(v) for v in row] for row in exact.tolist()],
            "unit": unit,
        },
    )


def away_from_the_cut(r: Stream, matrix: Rows) -> Rows:
    """Return the square of a matrix, or its sum with a multiple of the unit matrix."""
    import numpy

    array = numpy.array(matrix)
    if r.random() < 0.5:
        array = array @ array
    else:
        values = numpy.linalg.eigvals(array)
        spread = float(numpy.abs(values).max()) or 1.0
        shift = max(0.0, -float(values.real.min())) + spread * power_of_ten(r, -4, 0)
        array = array + shift * numpy.eye(len(matrix))
    return [[float(v) for v in row] for row in array]


def distance_from_the_cut(matrix: Any) -> float:
    """Return a bound of the change that puts an eigenvalue on the negative axis."""
    import numpy

    rows = as_doubles(matrix)
    values = numpy.linalg.eigvals(rows)
    return min(
        smallest_change(matrix, complex(min(float(v.real), 0.0), 0.0)) for v in values
    )


def roots_and_logarithms(
    r: Stream,
    matrix: Rows,
    functions: dict[str, Callable[..., Any]],
    tallies: dict[str, Tally],
) -> None:
    """Measure functions with a cut along the negative real axis."""
    import numpy

    given = away_from_the_cut(r, matrix)
    exact = balls(given)
    whole = size(exact)
    n = len(given)
    if whole == 0.0:
        return
    close = distance_from_the_cut(exact) < 1e3 * n * UNIT * whole
    names = ("square root", "logarithm", "power", "power series")
    if close:
        for name in names:
            tallies[name].left_out += 1
        beside_the_cut(given, exact, functions, tallies["beside the cut"])
        return
    root = with_enough_bits(exact_root, exact)
    logarithm = with_enough_bits(exact_logarithm, exact)
    if root is None or logarithm is None:
        for name in names:
            tallies[name].left_out += 1
        return
    slope = inverse_size(slope_of_root(as_doubles(root)))
    if slope is None:
        slope = exact_slope(exact, lambda v: v.sqrt(), lambda v: 0.5 / v.sqrt())
    record(tallies["square root"], functions["square root"], given, root, slope)

    calm = size(logarithm) < 50.0
    steps = slope_of_exponential(as_doubles(logarithm)) if calm else None
    slope = inverse_size(steps) if calm else None
    known = slope is not None
    if slope is None:
        slope = exact_slope(exact, lambda v: v.log(), lambda v: 1 / v)
    record(tallies["logarithm"], functions["logarithm"], given, logarithm, slope)
    record(
        tallies["power series"],
        functions["power series"],
        given,
        logarithm,
        slope,
        tallies["estimate"],
    )

    third = 1.0 / 3.0
    power = sure(lambda rows: (rows * third).exp(), centre(logarithm))
    if known:
        change = slope_of_exponential(third * as_doubles(logarithm)) * third
        slope = float(numpy.linalg.norm(change @ numpy.linalg.inv(steps), 2))
    else:
        slope = exact_slope(
            exact,
            lambda v: (v.log() * third).exp(),
            lambda v: (v.log() * third).exp() * third / v,
        )
    record(tallies["power"], functions["power"], given, power, slope)


def beside_the_cut(
    matrix: Rows, exact: Any, functions: dict[str, Callable[..., Any]], tally: Tally
) -> None:
    """Measure functions of a matrix that a few rounding errors move over the cut."""
    root = with_enough_bits(exact_root, exact)
    if root is None:
        root = with_enough_bits(root_beside_zero, exact)
        logarithm = None  # Zero or a negative number is an eigenvalue.
    else:
        logarithm = with_enough_bits(exact_logarithm, exact)
    power = None
    if logarithm is not None:
        third = 1.0 / 3.0
        power = sure(lambda rows: (rows * third).exp(), centre(logarithm))
    for name, reference in (
        *(("square root", root), ("logarithm", logarithm)),
        ("power", power),
    ):
        compared(name, matrix, reference, functions, tally)


def compared(
    name: str,
    matrix: Rows,
    reference: Any | None,
    functions: dict[str, Callable[..., Any]],
    tally: Tally,
) -> None:
    """Add the relative error of a function that may refuse the matrix."""
    try:
        found = functions[name](matrix)
    except (ArithmeticError, ValueError):
        tally.refused += 1
        return
    if reference is None:
        tally.unfounded += 1
        return
    whole = size(reference) or 1.0
    error, unit = function_error(found, reference, 0.0, 0.0)
    tally.add(
        error * unit / whole,
        matrix,
        lambda: {
            "function": name,
            "exact": [[split(v) for v in row] for row in reference.tolist()],
            "unit": whole,
        },
    )


def root_beside_zero(matrix: Any) -> Any:
    """Return the root of a singular matrix whose eigenvalue zero is a single one.

    The root of ``A + 2^-400 |A| I`` differs from it by about ``2^-200``.

    Raises:
        NoReferenceError: If the matrix is not singular, or if the root is so large that
            zero must be a multiple eigenvalue.

    """
    from flint import arb, ctx

    if ctx.prec < 1500 or not matrix.det().contains(0):
        raise NoReferenceError("the matrix is not singular")
    whole = size(matrix)
    root = exact_root(matrix + unit_matrix(matrix.nrows()) * (arb(2) ** -400 * whole))
    if size(root) > 2.0**100 * math.sqrt(whole):
        raise NoReferenceError("zero is a multiple eigenvalue")
    return root


def signs_beside_the_axis(
    r: Stream, matrix: Rows, functions: dict[str, Callable[..., Any]], tally: Tally
) -> None:
    """Measure the sign of a matrix with an eigenvalue close to the imaginary axis."""
    import numpy

    array = numpy.array(matrix)
    values = numpy.linalg.eigvals(array)
    place = float(values[r.randrange(len(values))].real)
    place *= 1.0 + r.choice((-1.0, 1.0)) * power_of_ten(r, -16, -6)
    moved = array - place * numpy.eye(len(matrix))
    given = [[float(v) for v in row] for row in moved]
    exact = balls(given)
    if size(exact) == 0.0:
        return
    compared("sign", given, with_enough_bits(exact_sign, exact), functions, tally)


def exact_sign(matrix: Any) -> Any:
    """Return the matrix whose eigenvalues are the signs of the real parts."""
    from flint import arb, ctx

    n = matrix.nrows()
    x = matrix
    for _ in range(100):
        level = abs(centre_of(x.det()))
        scale = centre_of(level.root(n)) ** -1 if level > 0 else arb(1)
        moved = x * scale
        after = centre((moved + centre(moved.inv())) * 0.5)
        change = size(after - x)
        x = after
        if change < 2.0 ** max(-ctx.prec // 2 - 20, -1000) * size(x):
            break
    else:
        raise NoReferenceError("the iteration for the sign does not end")
    if size(x * x - unit_matrix(n)) > 1e-60 * size(x) ** 2:
        raise NoReferenceError("the square of the sign is not the unit matrix")
    return x


def signs(matrix: Rows, functions: dict[str, Callable[..., Any]], tally: Tally) -> None:
    """Measure the sign of a matrix without an eigenvalue near the imaginary axis."""
    import numpy

    exact = balls(matrix)
    whole = size(exact)
    if whole == 0.0:
        return
    values = numpy.linalg.eigvals(numpy.array(matrix))
    near = min(smallest_change(exact, complex(0.0, float(v.imag))) for v in values)
    if near < 1e3 * len(matrix) * UNIT * whole:
        tally.left_out += 1
        return
    sign = with_enough_bits(exact_sign, exact)
    if sign is None:
        tally.left_out += 1
        return
    # The derivative L solves N L + L N = E - S E S with N = S A.
    turns, sizes = as_doubles(sign), as_doubles(sign * exact)
    one = numpy.eye(len(matrix))
    steps = numpy.kron(sizes, one) + numpy.kron(one, sizes.T)
    right = numpy.eye(len(steps)) - numpy.kron(turns, turns.T)
    if inverse_size(steps) is None:
        slope = exact_slope(exact, lambda v: 1 if v.real > 0 else -1, lambda _: 0)
    else:
        slope = float(numpy.linalg.norm(numpy.linalg.solve(steps, right), 2))
    record(tally, functions["sign"], matrix, sign, slope)


def equations(
    r: Stream,
    kind: str,
    matrix: Rows,
    functions: dict[str, Callable[..., Any]],
    tallies: dict[str, Tally],
) -> None:
    """Measure solutions of ``A X + X B = C`` and of ``F P + P F' + Q = 0``."""
    import numpy
    from flint import arb_mat

    a = matrix
    n = len(a)
    if n > 5:
        return
    b = KINDS[kind](r, r.choice((2, 3, 4)))
    k = len(b)
    c = [[r.gauss(0.0, 1.0) for _ in range(k)] for _ in range(n)]
    half = [[r.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    q = [[sum(map(float.__mul__, u, v)) for v in half] for u in half]
    turned_a = [list(row) for row in zip(*a, strict=True)]
    jobs = (("Sylvester", b, c, 1.0), ("Lyapunov", turned_a, q, -1.0))
    for name, right, goal, way in jobs:
        m = len(right)
        # Row by row the unknowns have the matrix  A (x) I + I (x) B'.
        first = numpy.kron(numpy.array(a), numpy.eye(m))
        rows = [[float(v) for v in row] for row in first]
        whole = balls(rows) + balls(
            [
                [right[v][w] if i == j else 0.0 for j in range(n) for v in range(m)]
                for i in range(n)
                for w in range(m)
            ]
        )
        inverse = inverse_size(as_doubles(whole))
        if inverse is None:
            tallies[name].left_out += 1
            continue
        flat = balls([[way * goal[i][j]] for i in range(n) for j in range(m)])
        solved = whole.solve(flat)
        exact = arb_mat([[solved[i * m + j, 0] for j in range(m)] for i in range(n)])
        sizes = [math.hypot(*(v for row in x for v in row)) for x in (a, right, goal)]
        reach = inverse * ((sizes[0] + sizes[1]) * size(exact) + sizes[2])
        unit = max(n, m) * UNIT * (size(exact) + reach)
        arguments = (a, right, goal) if name == "Sylvester" else (a, goal)
        try:
            found = functions[name](*arguments)
        except (ArithmeticError, ValueError):
            tallies[name].refused += 1
            tallies[name].without_need += unit < 1e-3 * size(exact)
            continue
        tallies[name].add(
            size(balls(found) - exact) / unit,
            a,
            lambda right=right, goal=goal, exact=exact, unit=unit: {
                "right": [[v.hex() for v in row] for row in right],
                "goal": [[v.hex() for v in row] for row in goal],
                "exact": [[split(v) for v in row] for row in exact.tolist()],
                "unit": unit,
            },
        )


def sure(formed: Callable[[Any], Any], matrix: Any) -> Any:
    """Return a result with enough bits that its balls are small.

    Raises:
        NoReferenceError: If even the largest number of bits is too small.

    """
    from flint import ctx

    before = ctx.prec
    try:
        for bits in (1500, 6000, 24000):
            ctx.prec = bits
            found = formed(matrix)
            radius = max(float(v.rad()) for v in found.entries())
            if radius <= 1e-30 * size(found):
                return found
        raise NoReferenceError("the balls stay large")
    finally:
        ctx.prec = before


def small_change(r: Stream, matrix: Any) -> Any:
    """Return a random change that is ``2^-200`` times as long as the matrix."""
    from flint import arb

    n = matrix.nrows()
    rows = balls([[r.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)])
    return rows * (arb(2) ** -200 * size(matrix) / size(rows))


def in_units(rows: Any, scales: Sequence[float], *, load: bool = False) -> Any:
    """Return ``D^-1 X D``, or ``D^-1 X D^-1`` for a covariance or its load."""
    from flint import arb, arb_mat

    d = [arb(v) for v in scales]
    return arb_mat(
        [
            [v / x / y if load else v / x * y for v, y in zip(row, d, strict=True)]
            for row, x in zip(rows.tolist(), d, strict=True)
        ]
    )


def in_the_long_run(
    r: Stream,
    matrix: Rows,
    functions: dict[str, Callable[..., Any]],
    tallies: dict[str, Tally],
) -> None:
    """Measure exponentials for long times and powers with exponents up to 2,000.

    The matrix is moved and scaled first, so that the results neither grow nor vanish.
    Its entries can be much larger than those of the results.
    """
    import numpy

    array = numpy.array(matrix)
    length = float(numpy.linalg.norm(array))
    if length == 0.0:
        return
    n = len(matrix)
    values = numpy.linalg.eigvals(array)
    still = (array - float(values.real.max()) * numpy.eye(n)) / length
    slow = [[float(v) for v in row] for row in still * power_of_ten(r, 0, 5)]
    kept(r, tallies["long exponential"], functions["exponential"], slow, None)
    radius = float(abs(values).max())
    if radius > 1e-6 * length:
        near = [[float(v) for v in row] for row in array / radius]
        exponent = int(2.0 ** r.uniform(1.0, 11.0))
        kept(r, tallies["whole power"], functions["whole power"], near, exponent)
    noise_over_a_step(r, slow, functions["noise"], tallies["noise"])


def kept(
    r: Stream,
    tally: Tally,
    function: Callable[..., Any],
    matrix: Rows,
    exponent: int | None,
) -> None:
    """Add the error of an exponential, or of a power, in balanced units."""
    from flint import arb

    level, scales = balanced(matrix)
    form = (lambda a: a.exp()) if exponent is None else (lambda a: a**exponent)
    try:
        exact = sure(form, level)
        changes = [
            size((sure(form, level + small_change(r, level)) - exact) * arb(2) ** 200)
            for _ in range(3)
        ]
    except NoReferenceError:
        tally.left_out += 1
        return
    if size(exact) < 1e-280:
        tally.left_out += 1
        return
    unit = len(matrix) * UNIT * (size(exact) + max(changes))
    more = () if exponent is None else (exponent,)
    try:
        found = function(matrix, *more)
    except (ArithmeticError, ValueError):
        tally.refused += 1
        tally.without_need += unit < 1e-3 * size(exact)
        return
    tally.add(
        size(in_units(balls(found), scales) - exact) / unit,
        matrix,
        lambda: {
            "exponent": exponent,
            "scales": scales,
            "exact": [[split(v) for v in row] for row in exact.tolist()],
            "unit": unit,
        },
    )


def exact_noise(matrix: Any, load: Any) -> Any:
    """Return ``int_0^1 exp(s A) W exp(s A') ds`` by doubling a tiny step."""
    from flint import arb

    turns = max(0, math.frexp(size(matrix))[1] + 6)
    small, term = matrix * arb(2) ** -turns, load * arb(2) ** -turns
    flow, found = small.exp(), term
    for k in range(2, 400):
        half = small * term
        term = (half + half.transpose()) * (arb(1) / k)
        found = found + term
    for _ in range(turns):
        found = found + flow * found * flow.transpose()
        flow = flow * flow
    return found


def noise_over_a_step(
    r: Stream, matrix: Rows, function: Callable[..., Any], tally: Tally
) -> None:
    """Add the largest error of an entry, relative to the deviations of its states."""
    from flint import arb

    n = len(matrix)
    level, scales = balanced(matrix)
    width = r.choice((1, n))
    half = [
        [r.gauss(0.0, 1.0) * power_of_ten(r, -2, 2) * s for _ in range(width)]
        for s in scales
    ]
    load = [[math.fsum(map(float.__mul__, u, v)) for v in half] for u in half]
    weight = in_units(balls(load), scales, load=True)
    try:
        exact = sure(lambda a: exact_noise(a, weight), level)
        if min(float(exact[i, i].mid()) for i in range(n)) <= 0.0:
            raise NoReferenceError("a state has no noise")
        sizes = [math.sqrt(float(exact[i, i].mid())) for i in range(n)]

        def largest(rows: Any) -> float:
            return max(
                abs(float(v.mid())) / (x * y)
                for row, x in zip(rows.tolist(), sizes, strict=True)
                for v, y in zip(row, sizes, strict=True)
            )

        changes = []
        for _ in range(3):
            moved = level + small_change(r, level)
            other = sure(lambda a: exact_noise(a, weight), moved)
            changes.append(largest((other - exact) * arb(2) ** 200))
    except NoReferenceError:
        tally.left_out += 1
        return
    unit = n * UNIT * (1.0 + max(changes))
    try:
        found = function(matrix, load)
    except (ArithmeticError, ValueError):
        tally.refused += 1
        tally.without_need += unit < 1e-3
        return
    tally.add(
        largest(in_units(balls(found), scales, load=True) - exact) / unit,
        matrix,
        lambda: {
            "load": [[v.hex() for v in row] for row in load],
            "scales": scales,
            "exact": [[split(v) for v in row] for row in exact.tolist()],
            "unit": unit,
        },
    )


# -- The campaign ----------------------------------------------------------------------


def part(job: tuple[str, int, int]) -> dict[str, Tally]:
    """Measure the matrices of one kind with some seeds."""
    from flint import ctx

    kind, first, last = job
    ctx.prec = BITS[0]
    functions = library()
    tallies = {name: Tally() for name in MEASURES}
    for seed in range(first, last):
        r = random.Random(f"{kind} {seed}")
        matrix = KINDS[kind](r, r.choice(SIZES))
        spectrum(matrix, functions, tallies)
        exponentials(r, matrix, functions, tallies)
        roots_and_logarithms(r, matrix, functions, tallies)
        signs(matrix, functions, tallies["sign"])
        equations(r, kind, matrix, functions, tallies)
        if seed % EVERY == 0:
            late = random.Random(f"{kind} {seed} for long times")
            in_the_long_run(late, matrix, functions, tallies)
        if seed % (2 * EVERY) == 1:
            near = random.Random(f"{kind} {seed} beside the axis")
            signs_beside_the_axis(near, matrix, functions, tallies["beside the axis"])
    return tallies


def digits_of_the_system() -> str:
    """Return a digest of exponentials and other numbers of this system.

    The last digits of exponentials and logarithms depend on the C library, and those of
    sums of complex numbers on the version of Python: from 3.14 on ``sum`` keeps track
    of its rounding errors. The errors of a function of a matrix depend on both.
    """
    r = random.Random(1)
    found: list[str] = []
    for _ in range(2000):
        x, y = r.gauss(0.0, 5.0), math.exp(r.gauss(0.0, 5.0))
        values = (math.exp(x), math.expm1(x), math.log(y), math.log1p(y), y**0.3)
        turns = (math.sin(x), math.cos(x), math.atan2(x, y), math.hypot(x, y))
        whole = sum([complex(v, w) for v, w in zip(turns, values[1:], strict=True)])
        found += [v.hex() for v in (*values, *turns, whole.real, whole.imag)]
    return hashlib.sha256(" ".join(found).encode()).hexdigest()[:16]


def campaign(
    kinds: Iterable[str], matrices: int, workers: int, out: Path | None
) -> None:
    """Measure all kinds and store the results after each of them."""
    found: dict[str, Any] = {}
    step = 100
    with ProcessPoolExecutor(workers) as pool:
        for kind in kinds:
            started = time.perf_counter()
            jobs = [
                (kind, k, min(k + step, matrices)) for k in range(0, matrices, step)
            ]
            whole = {name: Tally() for name in MEASURES}
            for tallies in pool.map(part, jobs):
                for name, tally in tallies.items():
                    whole[name].join(tally)
            found[kind] = {
                name: {
                    "count": t.count,
                    "largest": t.largest,
                    "mean": t.total / t.count if t.count else 0.0,
                    "refused": t.refused,
                    "refused_without_need": t.without_need,
                    "left_out": t.left_out,
                    "answered_without_reference": t.unfounded,
                    "hardest": t.hardest,
                }
                for name, t in whole.items()
            }
            line = "  ".join(
                f"{name} {t.largest:.3g}"
                + (f" ({t.refused}/{t.without_need} refused)" if t.refused else "")
                for name, t in whole.items()
            )
            seconds = time.perf_counter() - started
            print(f"{kind}: {seconds:.0f} s  {line}", flush=True)
            if out:
                record = {
                    "matrices": matrices,
                    "digits_of_the_system": digits_of_the_system(),
                    "kinds": found,
                }
                text = json.dumps(record, indent=1)
                out.write_text(text + "\n", encoding="utf-8")


# -- The page --------------------------------------------------------------------------


def number(value: float) -> str:
    """Return an error with one digit behind the point, or as a whole number."""
    return f"{value:.1f}" if value < 100.0 else f"{value:,.0f}"


def table(
    data: dict[str, Any], cell: Callable[[dict[str, Any]], str], *, relative: bool
) -> list[str]:
    """Return a table with a line for every measure and a column for every kind."""
    kinds = data["kinds"]
    found = ["|  | " + " | ".join(kinds) + " |", "|---|" + "---:|" * len(kinds)]
    for measure, label in MEASURES.items():
        if (measure in RELATIVE) != relative:
            continue
        cells = [cell(numbers[measure]) for numbers in kinds.values()]
        if any(text not in ("", "0") for text in cells):
            found.append(f"| {label} | " + " | ".join(cells) + " |")
    return found


def refusals(numbers: dict[str, Any]) -> str:
    """Return how often a function refused, and how often without need."""
    count, needless = numbers["refused"], numbers["refused_without_need"]
    return f"{count:,d} ({needless:,d})" if needless else f"{count:,d}"


def lines(data: dict[str, Any]) -> list[str]:
    """Return the tables of the document."""
    parts: tuple[tuple[str, Callable[[dict[str, Any]], str], bool], ...] = (
        (
            "Largest errors in units:",
            lambda n: number(n["largest"]) if n["count"] else "",
            False,
        ),
        (
            "Mean errors in units:",
            lambda n: f"{n['mean']:.2f}" if n["count"] else "",
            False,
        ),
        ("Results that were compared:", lambda n: f"{n['count']:,d}", False),
        (
            "Matrices that were refused, and in parentheses those of them without "
            "need:",
            refusals,
            False,
        ),
        (
            "Left out of these measures: eigenvalues in groups, matrices beside a "
            "border, and equations whose condition doubles do not show:",
            lambda n: f"{n['left_out']:,d}",
            False,
        ),
        (
            "Largest relative errors of the answers for matrices beside a border:",
            lambda n: f"{n['largest']:.0e}" if n["count"] else "",
            True,
        ),
        (
            "Such matrices that were answered, and refused:",
            lambda n: f"{n['count']:,d}, {n['refused']:,d}",
            True,
        ),
    )
    found: list[str] = []
    for title, cell, relative in parts:
        found += [title, "", *table(data, cell, relative=relative), ""]
    return found[:-1]


def page(data: dict[str, Any], text: str) -> str:
    """Return the document with new tables."""
    head, _, rest = text.partition(BEGIN)
    _, _, tail = rest.partition(END)
    return head + BEGIN + "\n".join(lines(data)) + "\n" + END + tail


def main() -> None:
    """Run the campaign or write its table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--page", type=Path, help="write the tables of this JSON file")
    options = parser.parse_args()
    if options.page:
        data = json.loads(options.page.read_text(encoding="utf-8"))
        PAGE.write_text(page(data, PAGE.read_text(encoding="utf-8")), encoding="utf-8")
        return
    kinds = [k for k in KINDS if not options.only or k in options.only]
    campaign(kinds, options.matrices, options.workers, options.out)


if __name__ == "__main__":
    main()
