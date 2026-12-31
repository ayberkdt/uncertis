"""States of a small model that follow the others at once.

References:
    [REF-LIU-ANDERSON-1989].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.reduction.systems import LinearSystem
from uncertis.numerics.linalg import CSCMatrix, CSRMatrix, lu_solve_many
from uncertis.numerics.matrix_equations._rounding import Motion
from uncertis.numerics.matrix_equations.columns import inner

Block = Sequence[Sequence[float]]


@dataclass(frozen=True)
class Followed:
    """A model in which the last states follow the others at once.

    Args:
        model: The system for the states that are kept.
        share: The rows of ``-A22^(-1) A21``, the last states for given first ones.
        direct: The rows of ``-A22^(-1) B2``, the last states for given inputs.
        inverse: The rows of ``-A22^(-1)``.

    References:
        [EQ-REDUCE-BT-002]. No other equation is evaluated.

    """

    model: LinearSystem
    share: Block
    direct: Block
    inverse: Block


@_equation("EQ-REDUCE-BT-002")
@_source("REF-LIU-ANDERSON-1989", where=None, relation="background")
def settled(system: LinearSystem, keep: int) -> Followed:
    """Return the system whose last states follow the others at once.

    ``0 = A21 x + A22 z + B2 u`` gives ``z``.

    References:
        [EQ-REDUCE-BT-002], [REF-LIU-ANDERSON-1989]. No other equation is evaluated.

    """
    a, b, c = system.state, system.inputs, system.outputs
    assert not isinstance(a, CSRMatrix | CSCMatrix)
    last, count = [row[keep:] for row in a[keep:]], system.size - keep
    width = len(b[0])
    columns = [[row[j] for row in a[keep:]] for j in range(keep)]
    columns += [[row[j] for row in b[keep:]] for j in range(width)]
    columns += [[float(i == j) for i in range(count)] for j in range(count)]
    # The columns of ``-A22^(-1) [A21, B2, 1]``.
    solved = lu_solve_many(tuple(map(tuple, last)), tuple(map(tuple, columns)))
    followed = [[-v for v in column] for column in solved]
    direct = system.feedthrough or [[0.0] * width for _ in c]
    upper = [
        [
            p + inner(x[keep:], z)
            for p, z in zip([*x[:keep], *y], followed[: keep + width], strict=True)
        ]
        for x, y in zip(a[:keep], b[:keep], strict=True)
    ]
    lower = [
        [
            p + inner(x[keep:], z)
            for p, z in zip([*x[:keep], *y], followed[: keep + width], strict=True)
        ]
        for x, y in zip(c, direct, strict=True)
    ]
    model = LinearSystem(
        [row[:keep] for row in upper],
        [row[keep:] for row in upper],
        [row[:keep] for row in lower],
        [row[keep:] for row in lower],
    )
    rows = [list(row) for row in zip(*followed, strict=True)]
    return Followed(
        model,
        [row[:keep] for row in rows],
        [row[keep : keep + width] for row in rows],
        [row[keep + width :] for row in rows],
    )


class Late:
    """Bounds for all states if the last ones follow the others at once.

    References:
        [EQ-REDUCE-BT-002], [EQ-REDUCE-BT-003]. No other equation is evaluated.

    """

    @_equation("EQ-REDUCE-BT-002")
    def __init__(self, whole: LinearSystem, found: Followed, own: Motion) -> None:
        """Collect how the last states depend on the first ones.

        References:
            [EQ-REDUCE-BT-002]. No other equation is evaluated.

        """
        assert not isinstance(whole.state, CSRMatrix | CSCMatrix)
        keep, self._own = own.form.size, own
        columns = [*zip(*found.inverse, strict=True)]
        self._share = [[*map(abs, row)] for row in found.share]
        self._direct = [math.hypot(*row) for row in found.direct]
        self._inverse = [[*map(abs, row)] for row in found.inverse]
        # The same for the outputs: ``-A12 A22^(-1)`` and ``-C2 A22^(-1)``.
        self._back = [
            [abs(inner(row[keep:], c)) for c in columns] for row in whole.state[:keep]
        ]
        self._out = [
            math.hypot(*(inner(row[keep:], c) for row in whole.outputs))
            for c in columns
        ]

    @_equation("EQ-REDUCE-BT-002")
    def states(self, y: Sequence[float]) -> list[float]:
        """Return the bounds of all states for those of the first ones.

        References:
            [EQ-REDUCE-BT-002]. No other equation is evaluated.

        """
        rows = zip(self._share, self._direct, strict=True)
        return [*y, *(inner(row, y) + v for row, v in rows)]

    @_equation("EQ-REDUCE-BT-002")
    def outputs(self, z: Sequence[float]) -> list[float]:
        """Return the bounds of the outputs for signals on all states.

        References:
            [EQ-REDUCE-BT-002]. No other equation is evaluated.

        """
        rows = zip(zip(*self._back, strict=True), self._out, strict=True)
        return [*z, *(inner(c, z) + v for c, v in rows)]

    @_equation("EQ-REDUCE-BT-002")
    def answer(self, pushes: Sequence[float], careful: bool) -> list[float]:
        """Return the bounds of all states for signals on all of them.

        References:
            [EQ-REDUCE-BT-002]. No other equation is evaluated.

        """
        keep = len(self._back)
        late = pushes[keep:]
        push = [
            v + inner(row, late)
            for v, row in zip(pushes[:keep], self._back, strict=True)
        ]
        found = self._own.answer(push, careful)
        rows = zip(self._share, self._inverse, strict=True)
        return [*found, *(inner(s, found) + inner(i, late) for s, i in rows)]
