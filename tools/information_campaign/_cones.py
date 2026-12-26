"""Reference solutions by a conic solver that shares no code with the library.

References:
    [REF-UNCERTIS-REPORTING].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import clarabel
import numpy as np
from scipy import sparse


class ConeProgram:
    """``min q'x`` with equations, inequalities and exponential cones, row by row.

    References:
        [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

    """

    def __init__(self, size: int) -> None:
        """Start without rows.

        References:
            [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

        """
        self.size = size
        self.zero: list[tuple[Mapping[int, float], float]] = []
        self.positive: list[tuple[Mapping[int, float], float]] = []
        self.exponential: list[tuple[Mapping[int, float], float]] = []

    def cone(self, *rows: tuple[Mapping[int, float], float]) -> None:
        """Ask for ``y exp(x / y) <= z`` for three linear expressions.

        References:
            [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

        """
        self.exponential.extend(rows)

    def solve(self, cost: Sequence[float]) -> tuple[float, float, Any]:
        """Return the primal and the dual value and the point.

        References:
            [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

        """
        # Clarabel: A x + s = b with s in the cone. An expression a'x + c lies in
        # the cone for A = -a and b = c. Equations are written as a'x = c.
        rows, columns, values, right = [], [], [], []
        for sign, group in (
            (1.0, self.zero),
            (-1.0, self.positive),
            (-1.0, self.exponential),
        ):
            for entries, constant in group:
                for j, v in entries.items():
                    rows.append(len(right))
                    columns.append(j)
                    values.append(sign * v)
                right.append(constant)
        matrix = sparse.csc_matrix((values, (rows, columns)), (len(right), self.size))
        cones = []
        if self.zero:
            cones.append(clarabel.ZeroConeT(len(self.zero)))
        if self.positive:
            cones.append(clarabel.NonnegativeConeT(len(self.positive)))
        cones += [clarabel.ExponentialConeT()] * (len(self.exponential) // 3)
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-11
        solver = clarabel.DefaultSolver(
            sparse.csc_matrix((self.size, self.size)),
            np.array(cost, dtype=float),
            matrix,
            np.array(right, dtype=float),
            cones,
            settings,
        )
        found = solver.solve()
        return found.obj_val, found.obj_val_dual, np.array(found.x)


def capacity(
    channel: Sequence[Sequence[float]], costs: Sequence[float], budget: float
) -> float:
    """Return the capacity of a channel with a budget.

    References:
        [EQ-INFO-CAP-001].

    """
    inputs, outputs = len(channel), len(channel[0])
    program = ConeProgram(inputs + 2 * outputs)
    program.zero.append((dict.fromkeys(range(inputs), 1.0), 1.0))
    for y in range(outputs):
        q, t = inputs + y, inputs + outputs + y
        row = {x: -channel[x][y] for x in range(inputs) if channel[x][y]}
        program.zero.append(({**row, q: 1.0}, 0.0))
        program.cone(({t: 1.0}, 0.0), ({q: 1.0}, 0.0), ({}, 1.0))
    program.positive += [({x: 1.0}, 0.0) for x in range(inputs)]
    if math.isfinite(budget):
        program.positive.append((dict(enumerate(-c for c in costs)), budget))
    own = [sum(w * math.log(w) for w in row if w > 0.0) for row in channel]
    cost = [-v for v in own] + [0.0] * outputs + [-1.0] * outputs
    return -program.solve(cost)[0]


def rate(
    source: Sequence[float], errors: Sequence[Sequence[float]], limit: float
) -> float:
    """Return the least information for a mean error.

    References:
        [EQ-INFO-RD-001].

    """
    m, n = len(source), len(errors[0])
    pairs = list(itertools.product(range(m), range(n)))
    joint = {pair: i for i, pair in enumerate(pairs)}
    size = len(pairs)
    program = ConeProgram(2 * size)
    for x in range(m):
        program.zero.append(({joint[x, y]: 1.0 for y in range(n)}, source[x]))
    program.positive += [({i: 1.0}, 0.0) for i in range(size)]
    program.positive.append(
        ({joint[x, y]: -errors[x][y] for x, y in pairs}, limit),
    )
    for x, y in pairs:
        i = joint[x, y]
        program.cone(
            ({size + i: -1.0}, 0.0),
            ({i: 1.0}, 0.0),
            ({joint[a, y]: source[x] for a in range(m)}, 0.0),
        )
    return program.solve([0.0] * size + [1.0] * size)[0]


def least_information(table: Mapping[tuple[int, int, int], float]) -> float:
    """Return the least information of two sources with the given pairs.

    References:
        [EQ-INFO-MULTI-002].

    """
    one: dict[tuple[int, int], float] = {}
    two: dict[tuple[int, int], float] = {}
    whole: dict[int, float] = {}
    for (s, y, z), p in table.items():
        one[s, y] = one.get((s, y), 0.0) + p
        two[s, z] = two.get((s, z), 0.0) + p
        whole[s] = whole.get(s, 0.0) + p
    cells = {
        (s, y, z): i
        for i, (s, y, z) in enumerate(
            (s, y, z) for (s, y) in one for (t, z) in two if t == s
        )
    }
    size = len(cells)
    program = ConeProgram(2 * size)
    for (s, y), p in one.items():
        row = {i: 1.0 for (a, b, _), i in cells.items() if (a, b) == (s, y)}
        program.zero.append((row, p))
    for (s, z), p in two.items():
        row = {i: 1.0 for (a, _, c), i in cells.items() if (a, c) == (s, z)}
        program.zero.append((row, p))
    program.positive += [({i: 1.0}, 0.0) for i in range(size)]
    for (_, y, z), i in cells.items():
        group = {j: 1.0 for (_, b, c), j in cells.items() if (b, c) == (y, z)}
        program.cone(({size + i: 1.0}, 0.0), ({i: 1.0}, 0.0), (group, 0.0))
    value = program.solve([0.0] * size + [-1.0] * size)[0]
    entropy = -math.fsum(p * math.log(p) for p in whole.values() if p > 0.0)
    return entropy + value


def geometric(
    cost: Sequence[float], limits: Sequence[Sequence[tuple[float, Any]]]
) -> tuple[float, float]:
    """Return both values of a geometric program in logarithms.

    References:
        [EQ-OPT-GP-001].

    """
    size = len(cost)
    count = sum(map(len, limits))
    program = ConeProgram(size + count)
    place = size
    for terms in limits:
        program.positive.append(
            ({place + k: -1.0 for k in range(len(terms))}, 1.0),
        )
        for factor, exponents in terms:
            row: dict[int, float] = {}
            for i, e in exponents:
                row[i] = row.get(i, 0.0) + e
            program.cone((row, factor), ({}, 1.0), ({place: 1.0}, 0.0))
            place += 1
    low, high, _ = program.solve([*cost, *[0.0] * count])
    return low, high
