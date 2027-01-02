"""Random general matrices for the tests of the compiled kernels."""

from __future__ import annotations

import cmath
import math
import random
from collections.abc import Callable
from operator import mul
from typing import Any

from loop_helpers import gaussian

from uncertis.core.kernels import use_kernels
from uncertis.numerics.linalg._real_schur import real_schur

Matrix = tuple[tuple[float, ...], ...]
SIZES = (1, 2, 3, 4, 5, 8, 9, 14)


def table(stream: random.Random, rows: int, columns: int) -> Matrix:
    """Return a matrix of random numbers."""
    return tuple(gaussian(stream, columns) for _ in range(rows))


def blocks(stream: random.Random, size: int) -> Matrix:
    """Return a triangle of blocks of which many have the same pair of eigenvalues."""
    rows = [[0.0] * size for _ in range(size)]
    for k in range(0, size - 1, 2):
        rows[k][k] = rows[k + 1][k + 1] = 0.5
        rows[k][k + 1], rows[k + 1][k] = 1.0, stream.choice((-1.0, -1.0, 1.0, 0.0))
    for i in range(size):
        for j in range(i + 2, size):
            rows[i][j] = stream.choice((0.0, 1.0, -0.5))
    return tuple(map(tuple, rows))


def square(stream: random.Random) -> Matrix:
    """Return a square matrix: full, sparse, graded, symmetric or without a basis."""
    size, kind = stream.choice(SIZES), stream.randrange(9)
    rows = table(stream, size, size)
    if kind == 0:
        return tuple(tuple(float(round(v)) for v in row) for row in rows)
    if kind == 1:
        keep = stream.choice((0.2, 0.5))
        return tuple(
            tuple(v if stream.random() < keep else 0.0 for v in row) for row in rows
        )
    if kind == 2:
        step = stream.choice((0.5, 3.0))
        return tuple(
            tuple(v * 10.0 ** (step * (j - i)) for j, v in enumerate(row))
            for i, row in enumerate(rows)
        )
    if kind == 3:
        sign = stream.choice((1.0, -1.0))
        return tuple(
            tuple(rows[i][j] + sign * rows[j][i] for j in range(size))
            for i in range(size)
        )
    if kind == 4:
        return tuple(
            tuple(0.5 if i == j else float(j == i + 1) for j in range(size))
            for i in range(size)
        )
    if kind == 5:
        return blocks(stream, size)
    return rows


def schur(stream: random.Random) -> tuple[Matrix, Matrix]:
    """Return a real Schur form and the matrix that belongs to it."""
    with use_kernels("off"):
        return real_schur(square(stream), True)


def vectors(stream: random.Random) -> tuple[Any, ...]:
    """Return a real Schur form with powers of two as weights."""
    t, turned = schur(stream)
    weights = tuple([2.0 ** -stream.choice((0, 0, 1, 30)) for _ in t])
    return t, turned, weights


def number(stream: random.Random, kind: int) -> complex:
    """Return a complex number: any, real, whole, or often zero."""
    real, imaginary = stream.gauss(0.0, 1.0), stream.gauss(0.0, 1.0)
    if kind == 0:
        return complex(real, 0.0)
    if kind == 1:
        parts = (0.0, -0.0, 1.0, -2.0)
        return complex(stream.choice(parts), stream.choice(parts))
    if kind == 2 and stream.random() < 0.6:
        return 0j
    return complex(real, imaginary) * 10.0 ** stream.choice((0, 0, 0, 6, -30))


def grid(stream: random.Random, rows: int, columns: int) -> list[list[complex]]:
    """Return a matrix of complex numbers as lists."""
    kind = stream.randrange(5)
    return [[number(stream, kind) for _ in range(columns)] for _ in range(rows)]


def triangle(stream: random.Random, size: int) -> list[list[complex]]:
    """Return an upper triangular matrix; one in ten has a zero on its diagonal."""
    rows = grid(stream, size, size)
    for i, row in enumerate(rows):
        row[:i] = [0j] * i
        row[i] += complex(3.0, 0.5 * i)
    if stream.random() < 0.1:
        rows[-1][-1] = 0j
    return rows


def pair_of_grids(stream: random.Random) -> tuple[Any, ...]:
    """Return two matrices that can be multiplied."""
    rows, inner, columns = (stream.randint(1, 7) for _ in range(3))
    return grid(stream, rows, inner), grid(stream, inner, columns)


def sylvester(stream: random.Random) -> tuple[Any, ...]:
    """Return two triangles and a right-hand side between them."""
    p, r = stream.randint(1, 7), stream.randint(1, 7)
    below = [[-v for v in row] for row in triangle(stream, r)]
    return triangle(stream, p), below, grid(stream, p, r)


def combined(stream: random.Random) -> tuple[Any, ...]:
    """Return two matrices of the same shape, and perhaps a factor."""
    rows, columns = stream.randint(1, 6), stream.randint(1, 6)
    share = stream.choice(((), (-1.0,), (0.3,), (complex(0.1, -2.0),)))
    return grid(stream, rows, columns), grid(stream, rows, columns), *share


def solved(stream: random.Random) -> tuple[Any, ...]:
    """Return a triangle and some right-hand sides."""
    size = stream.randint(1, 8)
    return triangle(stream, size), grid(stream, size, stream.randint(1, 5))


def root(stream: random.Random) -> tuple[Any, ...]:
    """Return a triangle and the roots of its diagonal."""
    rows = triangle(stream, stream.randint(1, 8))
    return rows, [cmath.sqrt(row[i]) for i, row in enumerate(rows)]


def exponential(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix, its units, a factor, a load, a degree and the largest loss."""
    rows = square(stream)
    units = tuple(stream.choice((0, 0, 3, -7, 40)) for _ in rows)
    size = stream.choice((-1200, -3, 0, 0, 1, 5))
    load = None
    if stream.random() < 0.6:
        half = table(stream, len(rows), len(rows))
        load = tuple(
            tuple(a + b for a, b in zip(*pair, strict=True))
            for pair in zip(half, zip(*half, strict=True), strict=True)
        )
    most = stream.choice((math.inf, 1.0, 4.0, 1e5))
    return rows, units, size, load, stream.choice((0, 1, 7, 19, 23)), most


def remainder(a: Matrix, b: Matrix) -> Matrix:
    """Return ``-A B`` as floats give it, so that ``A B`` leaves its rounding errors."""
    turned = tuple(zip(*b, strict=True))
    return tuple(tuple(-sum(map(mul, row, c)) for c in turned) for row in a)


def products(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix and pairs of matrices whose products have its shape."""
    rows, columns = stream.randint(1, 5), stream.randint(1, 5)
    pairs = []
    for _ in range(stream.randint(0, 3)):
        inner = stream.randint(1, 6)
        pairs.append((table(stream, rows, inner), table(stream, inner, columns)))
    if pairs and stream.random() < 0.5:
        return remainder(*pairs[0]), tuple(pairs[:1])
    return table(stream, rows, columns), tuple(pairs)


def products_of_any_size(stream: random.Random) -> tuple[Any, ...]:
    """Return the same, sometimes with products whose errors are no floats."""
    start, pairs = products(stream)
    if not pairs or stream.random() < 0.8:
        return start, pairs
    small = 2.0 ** -stream.choice((440, 500, 530))
    a, b = (tuple(tuple(small * v for v in row) for row in m) for m in pairs[0])
    return remainder(a, b), ((a, b),)


MAKERS: dict[str, Callable[[random.Random], tuple[Any, ...]]] = {
    "balanced": lambda stream: (square(stream),),
    "complex_combined": combined,
    "complex_product": pair_of_grids,
    "complex_size": lambda stream: (grid(stream, stream.randint(1, 7), 5),),
    "complex_triangle": schur,
    "exponential_series": exponential,
    "real_schur": lambda stream: (square(stream), stream.random() < 0.7),
    "rounded_products": products_of_any_size,
    "schur_vectors": vectors,
    "triangular_root": root,
    "triangular_sylvester": sylvester,
    "upper_solved": solved,
}

#: The last arguments say how much is to be done. With 2**60 the function would not end.
UNTOUCHED = {"exponential_series": 4}
