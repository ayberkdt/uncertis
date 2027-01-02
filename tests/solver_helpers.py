"""Random linear systems for the tests of the compiled solvers."""

from __future__ import annotations

import random
import warnings
from typing import Any

from loop_helpers import gaussian
from sparse_helpers import compressed, permutation

from uncertis.core.kernels import use_kernels
from uncertis.numerics.linalg import sparse_lu
from uncertis.numerics.linalg.incomplete_factorization import (
    IncompleteFactorizationError,
    ic0,
    ilu0,
)
from uncertis.numerics.linalg.operators import (
    CallbackOperator,
    CountingOperator,
    DenseOperator,
    LinearOperator,
)
from uncertis.numerics.linalg.preconditioners import jacobi_preconditioner
from uncertis.numerics.linalg.sparse import CSCMatrix, CSRMatrix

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


def dense(rows: Rows) -> tuple[tuple[float, ...], ...]:
    """Return a matrix with all of its zeros."""
    size = len(rows)
    return tuple(tuple(row.get(j, 0.0) for j in range(size)) for row in rows)


def operator(stream: random.Random, rows: Rows) -> LinearOperator:
    """Return a matrix as an operator of one of the kinds."""
    shape, kind = (len(rows), len(rows)), stream.randrange(8)
    if kind < 4:
        return CSRMatrix(shape, *compressed(rows))
    if kind < 6:
        return CSCMatrix(shape, *by_columns(rows, zeros=True))
    table = DenseOperator(dense(rows))
    if kind == 6:
        return table
    return CallbackOperator(shape, table.matvec, table.rmatvec)


def preconditioner(stream: random.Random, rows: Rows) -> LinearOperator | None:
    """Return one of the preconditioners that a matrix has, or none."""
    matrix, kind = CSRMatrix((len(rows),) * 2, *compressed(rows)), stream.randrange(8)
    try:
        if kind == 0:
            return jacobi_preconditioner(operator=matrix)
        if kind in {1, 2}:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # Some need a shift of the diagonal.
                return ic0(matrix)
        if kind in {3, 4}:
            return ilu0(matrix)
    except (IncompleteFactorizationError, ValueError):
        return None
    return operator(stream, rows) if kind == 5 else None


def loop(stream: random.Random, *, symmetric: bool) -> tuple[Any, Any, int]:
    """Return what a loop needs of two operators, the operators and their size."""
    rows = rows_of(stream, symmetric=symmetric)
    with use_kernels("off"):
        first, second = operator(stream, rows), preconditioner(stream, rows)
        counted = CountingOperator(first)
        other = None if second is None else CountingOperator(second)
        parts = (counted._loop_parts(), None if other is None else other._loop_parts())
    return parts, (counted, other), len(rows)


def conjugate(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of steps of conjugate gradients."""
    parts, operators, size = loop(stream, symmetric=stream.random() < 0.9)
    x, r, p = (gaussian(stream, size) for _ in range(3))
    before = p if stream.random() < 0.3 else None
    return (
        (list(x), r, before),
        stream.choice((1.0, 0.3)),
        stream.choice((1e-10, 1e-3, 0.5)),
        stream.choice((1, 2, 7, 30)),
        parts,
        operators,
    )


def arnoldi(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of a cycle of GMRES."""
    parts, operators, size = loop(stream, symmetric=stream.random() < 0.3)
    r = gaussian(stream, size)
    return (
        r,
        sum(v * v for v in r) ** 0.5,
        stream.choice((1e-10, 1e-3, 0.5)),
        operators[1] is not None and stream.random() < 0.5,
        stream.random() < 0.4,
        stream.randint(1, size),
        parts,
        operators,
    )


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


def diagonal_places(pointer: Any, index: Any) -> tuple[int, ...]:
    """Return where the entries of the diagonal stand."""
    return tuple(
        index.index(i, pointer[i], pointer[i + 1]) for i in range(len(pointer) - 1)
    )


def complete(stream: random.Random, *, symmetric: bool = False) -> Rows:
    """Return the rows of a matrix without a gap on the diagonal."""
    while True:
        rows = rows_of(stream, symmetric=symmetric)
        if all(i in row for i, row in enumerate(rows)):
            return rows


def incomplete_lu(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix, the places of its diagonal and a tolerance."""
    pointer, index, values = compressed(complete(stream))
    tolerance = stream.choice((1e-14, 0.0, 0.3))
    return pointer, index, values, diagonal_places(pointer, index), tolerance


def lower(stream: random.Random) -> tuple[Any, ...]:
    """Return the entries below a diagonal, and the diagonal."""
    rows = complete(stream, symmetric=True)
    below = [{j: v for j, v in row.items() if j < i} for i, row in enumerate(rows)]
    return *compressed(below), tuple(row[i] for i, row in enumerate(rows))


def incomplete_cholesky(stream: random.Random) -> tuple[Any, ...]:
    """Return a symmetric matrix, a shift and the smallest pivot."""
    shift = stream.choice((0.0, 1e-3, 0.5))
    return *lower(stream), shift, stream.choice((1e-14, 0.0, 0.3))


def two_triangles(stream: random.Random) -> tuple[Any, ...]:
    """Return two factors in the places of one matrix, and a right-hand side."""
    pointer, index, values = compressed(complete(stream))
    places = diagonal_places(pointer, index)
    return pointer, index, values, places, gaussian(stream, len(places))


def one_triangle(stream: random.Random) -> tuple[Any, ...]:
    """Return a triangular factor and a right-hand side."""
    pointer, index, values, diagonal = lower(stream)
    return pointer, index, values, diagonal, gaussian(stream, len(diagonal))


MAKERS = {
    "axpy": lambda s: (s.gauss(0.0, 1.0), *(gaussian(s, 7) for _ in range(2))),
    "conjugate_steps": conjugate,
    "arnoldi_steps": arnoldi,
    "matched_columns": matching,
    "ordering_pattern": pattern,
    "lu_columns": columns,
    "factors_solved": factors,
    "lu_sweeps": two_triangles,
    "cholesky_sweeps": one_triangle,
    "ilu0_values": incomplete_lu,
    "ic0_values": incomplete_cholesky,
}
#: The operators belong to the numbers in front of them, and with a large limit the
#: loops of Python would not end.
UNTOUCHED = {"conjugate_steps": 3, "arnoldi_steps": 3}
