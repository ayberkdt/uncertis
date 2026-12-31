"""Random sparse matrices as arrays, for the tests of the compiled kernels."""

from __future__ import annotations

import random
from typing import Any

from uncertis.core.kernels import use_kernels
from uncertis.numerics.linalg import sparse_factorization as factors

Arrays = tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]


def compressed(rows: list[dict[int, float]]) -> Arrays:
    """Return pointers, indices and values of rows with increasing indices."""
    pointer, index, data = [0], [], []
    for row in rows:
        for column in sorted(row):
            index.append(column)
            data.append(row[column])
        pointer.append(len(index))
    return tuple(pointer), tuple(index), tuple(data)


def rectangular(stream: random.Random) -> tuple[Arrays, int]:
    """Return a matrix with empty rows now and then, and its number of columns."""
    rows, columns = stream.randint(1, 12), stream.randint(1, 12)
    filled = stream.choice((0.1, 0.4, 0.9))
    found: list[dict[int, float]] = [
        {
            j: stream.choice(
                (0.0, -0.0, stream.gauss(0.0, 1.0), stream.gauss(0.0, 1.0))
            )
            for j in range(columns)
            if stream.random() < filled
        }
        for _ in range(rows)
    ]
    return compressed(found), columns


def symmetric(stream: random.Random, *, dual: int = 0) -> Arrays:
    """Return a symmetric matrix with a strong diagonal; one in six is not definite.

    The last ``dual`` diagonal entries are negative.
    """
    size = stream.choice((1, 2, 3, 5, 8, 13, 21)) + dual
    rows: list[dict[int, float]] = [{} for _ in range(size)]
    for i in range(size):
        for j in range(i):
            if stream.random() < 2.5 / size:
                rows[i][j] = rows[j][i] = stream.choice(
                    (0.0, *(stream.gauss(0, 1),) * 5)
                )
    for i in range(size):
        total = 0.5 + sum(map(abs, rows[i].values()))
        rows[i][i] = -total if i >= size - dual else total
    if stream.random() < 0.17:
        k = stream.randrange(size)
        rows[k][k] = stream.choice((0.0, -1.0, 1e-14, 1e300))
    if stream.random() < 0.1:
        del rows[size - 1][size - 1]
    return compressed(rows)


def permutation(stream: random.Random, size: int) -> tuple[int, ...]:
    """Return a random order."""
    return tuple(stream.sample(range(size), size))


def upper(stream: random.Random, *, dual: int = 0) -> tuple[Arrays, tuple[int, ...]]:
    """Return the upper triangle of a symmetric matrix in a random order."""
    arrays = symmetric(stream, dual=dual)
    order = permutation(stream, len(arrays[0]) - 1)
    with use_kernels("off"):
        return factors._upper_triangle(*arrays, order), order


def tree(stream: random.Random) -> tuple[Any, ...]:
    """Return the size and the pattern of an upper triangle."""
    (pointer, index, _), order = upper(stream)
    return len(order), pointer, index


def pattern(stream: random.Random) -> tuple[Any, ...]:
    """Return the pattern of an upper triangle and its elimination tree."""
    size, pointer, index = tree(stream)
    with use_kernels("off"):
        return pointer, index, tuple(factors._tree(size, pointer, index))


def layout(stream: random.Random) -> tuple[Any, ...]:
    """Return the size and the pattern of a factor."""
    pointer, index, parent = pattern(stream)
    with use_kernels("off"):
        found = factors._patterns(pointer, index, parent)
    return len(parent), found[0], found[1]


def factor(stream: random.Random, *, dual: int = 0) -> tuple[Any, ...]:
    """Return the arguments of a factorization, with signs if there are dual ones."""
    (pointer, index, values), order = upper(stream, dual=dual)
    size = len(order)
    with use_kernels("off"):
        parent = tuple(factors._tree(size, pointer, index))
        rows = factors._patterns(pointer, index, parent)
        shape = factors._factor_layout(size, rows[0], rows[1])
    tolerance = stream.choice((1e-12, 0.0, 0.3))
    found = (*shape, pointer, index, values, parent, tolerance)
    if not dual:
        return found
    return *found, [1.0 if old < size - dual else -1.0 for old in order]


def signed_factor(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of a factorization with pivots of both signs."""
    return factor(stream, dual=stream.randint(1, 4))


def solution(stream: random.Random) -> tuple[Any, ...]:
    """Return a factor and a right-hand side."""
    dual = stream.choice((0, 2))
    while True:
        arguments = factor(stream, dual=dual)
        size = len(arguments[5])
        with use_kernels("off"):
            found = (factors._ldl_values if dual else factors._cholesky_values)(
                *arguments
            )
        if found[0] < 0:
            break
    diagonal = found[5] if dual else None
    right = [stream.gauss(0.0, 1.0) for _ in range(size)]
    order = permutation(stream, size)
    return size, order, arguments[0], arguments[1], found[4], diagonal, right


def gather(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix and a vector with one number per column."""
    arrays, columns = rectangular(stream)
    return *arrays, tuple(stream.gauss(0.0, 1.0) for _ in range(columns))


def scatter(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix, a vector with one number per row and the number of columns."""
    arrays, columns = rectangular(stream)
    rows = len(arrays[0]) - 1
    return *arrays, [stream.gauss(0.0, 1.0) for _ in range(rows)], columns


def flip(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix and both sizes."""
    arrays, columns = rectangular(stream)
    return *arrays, len(arrays[0]) - 1, columns


def triangle(stream: random.Random) -> tuple[Any, ...]:
    """Return a symmetric matrix and an order."""
    arrays = symmetric(stream)
    return *arrays, permutation(stream, len(arrays[0]) - 1)


MAKERS = {
    "sparse_gather": gather,
    "sparse_scatter": scatter,
    "sparse_flip": flip,
    "sparse_ordering": symmetric,
    "sparse_minimum_degree": symmetric,
    "sparse_upper": triangle,
    "sparse_tree": tree,
    "sparse_pattern": pattern,
    "sparse_layout": layout,
    "sparse_cholesky": factor,
    "sparse_ldl": signed_factor,
    "sparse_solve": solution,
}
