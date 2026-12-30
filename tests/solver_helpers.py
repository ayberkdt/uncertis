"""Random linear systems for the tests of the compiled solvers."""

from __future__ import annotations

import random
from typing import Any

from loop_helpers import gaussian
from sparse_helpers import compressed, permutation

from uncertis.core.kernels import use_kernels
from uncertis.numerics.linalg import sparse_lu

Rows = list[dict[int, float]]
SIZES = (1, 2, 3, 5, 8, 9, 14, 21)


def rows_of(stream: random.Random, *, symmetric: bool = False) -> Rows:
    """Return the rows of a square matrix with few entries.

    Most have a diagonal that is larger than the other entries together. One in six has
    one weak entry on it, and one in fifteen has a gap there.
    """
    size, whole = stream.choice(SIZES), stream.random() < 0.3
    filled = stream.choice((1.0, 2.5, 5.0)) / size
    rows: Rows = [{} for _ in range(size)]
    for i in range(size):
        for j in range(i if symmetric else size):
            if i != j and stream.random() < filled:
                value = stream.gauss(0.0, 1.0)
                rows[i][j] = float(round(2.0 * value)) if whole else value
                if symmetric:
                    rows[j][i] = rows[i][j]
    for i in range(size):
        rows[i][i] = 0.5 + sum(map(abs, rows[i].values()))
    k = stream.randrange(size)
    if stream.random() < 1 / 6:
        rows[k][k] = stream.choice((0.0, -1.0, 1e-14, 0.1))
    elif stream.random() < 1 / 15:
        del rows[k][k]
    return rows


def by_columns(rows: Rows, *, zeros: bool = False) -> Any:
    """Return pointers, rows and values of the columns, with or without the zeros."""
    columns: Rows = [{} for _ in rows]
    for i, row in enumerate(rows):
        for j, value in row.items():
            if value != 0.0 or zeros:
                columns[j][i] = value
    return compressed(columns)


def matching(stream: random.Random) -> tuple[Any, ...]:
    """Return the pattern of a rectangle and an order of its columns."""
    size, rows = stream.choice(SIZES), stream.choice(SIZES)
    filled = stream.choice((1.0, 2.0, 4.0)) / rows
    columns: Rows = [
        {i: 1.0 for i in range(rows) if stream.random() < filled} for _ in range(size)
    ]
    pointer, index, _ = compressed(columns)
    return rows, pointer, index, permutation(stream, size)


def pattern(stream: random.Random) -> tuple[Any, ...]:
    """Return the pattern of a square matrix and what is asked of it."""
    pointer, index, _ = by_columns(rows_of(stream))
    return pointer, index, stream.random() < 0.5


def columns(stream: random.Random) -> tuple[Any, ...]:
    """Return a square matrix, an order of its columns and two tolerances."""
    arrays = by_columns(rows_of(stream))
    order = permutation(stream, len(arrays[0]) - 1)
    return *arrays, order, stream.choice((0.1, 1.0, 0.5)), stream.choice((1e-13, 0.0))


def factors(stream: random.Random) -> tuple[Any, ...]:
    """Return the factors of a matrix and a right-hand side."""
    while True:
        arguments = columns(stream)
        with use_kernels("off"):
            found = sparse_lu._lu_columns(*arguments)
        if found[0] is None:
            right = gaussian(stream, len(arguments[3]))
            return *found[3:], right, stream.random() < 0.5


MAKERS = {
    "matched_columns": matching,
    "ordering_pattern": pattern,
    "lu_columns": columns,
    "factors_solved": factors,
}
