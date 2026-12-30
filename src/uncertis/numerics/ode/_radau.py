"""One step of the method of Radau with three stages and order five.

The nodes are the zeros of ``d^2/dx^2 (x^2 (1 - x)^3)``; the last one is the end of the
step. All coefficients are computed here from the nodes and from the eigenvalues of the
inverse matrix, which have a closed form ([EQ-ODE-RADAU-001]).

References:
    [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-002], [EQ-ODE-RADAU-004],
    [REF-HAIRER-WANNER-1996].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import add, mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled
from uncertis.numerics.ode._elimination import (
    Parts,
    PivotedFactor,
    SingularMatrixError,
    _solution,
)
from uncertis.numerics.ode._implicit_system import ImplicitSystem, OutsideError, Rows

__all__ = ["COEFFICIENTS", "NODES", "Newton", "Piece", "stage_derivatives"]

Matrix = tuple[tuple[float, ...], ...]
_ROOT6 = math.sqrt(6.0)
NODES = ((4.0 - _ROOT6) / 10.0, (4.0 + _ROOT6) / 10.0, 1.0)
_LIMIT = 7


@_equation("EQ-ODE-RADAU-001")
def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """Return the cross product of two rows, a vector that both make zero.

    References:
        [EQ-ODE-RADAU-001].

    """
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@_equation("EQ-ODE-RADAU-001")
def _inverse(rows: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    """Return the inverse of a matrix with three rows.

    References:
        [EQ-ODE-RADAU-001].

    """
    a, b, c = rows
    columns = _cross(b, c), _cross(c, a), _cross(a, b)
    size = math.fsum(map(mul, a, columns[0]))
    return tuple(tuple(column[i] / size for column in columns) for i in range(3))


@_equation("EQ-ODE-RADAU-001")
@_source("REF-HAIRER-WANNER-1996", where="Section IV.8", relation="background")
def _coefficients() -> tuple[
    tuple[tuple[float, ...], ...],
    float,
    complex,
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
]:
    """Return the inverse matrix, its eigenvalues, their vectors and the error weights.

    References:
        [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-002], [REF-HAIRER-WANNER-1996].

    """
    # The derivative of the polynomial through (0, 0) and the stages, at the nodes.
    inverse = []
    for i, x in enumerate(NODES):
        row = []
        for j, c in enumerate(NODES):
            others = [0.0, *(v for k, v in enumerate(NODES) if k != j)]
            below = math.prod(c - v for v in others)
            if i == j:
                row.append(math.fsum(1.0 / (c - v) for v in others))
            else:
                rest = [v for v in others if v != x]
                row.append(math.prod(x - v for v in rest) / below)
        inverse.append(row)
    one, two = 3.0 ** (1.0 / 3.0), 3.0 ** (2.0 / 3.0)
    real = 3.0 - one + two
    pair = complex(3.0 + 0.5 * (one - two), 0.5 * (3.0 ** (5 / 6) + 3.0 ** (7 / 6)))
    first = _cross(
        (inverse[0][0] - real, *inverse[0][1:]),
        (inverse[1][0], inverse[1][1] - real, inverse[1][2]),
    )
    # The complex vector: solve the first two rows with a last entry of one.
    (p, q, r), (s, t, w) = inverse[0], inverse[1]
    size = (p - pair) * (t - pair) - q * s
    u = (q * w - r * (t - pair)) / size
    v = (r * s - w * (p - pair)) / size
    table = (
        (first[0] / first[2], u.real, u.imag),
        (first[1] / first[2], v.real, v.imag),
        (1.0, 1.0, 0.0),
    )
    weights = (
        (-13.0 - 7.0 * _ROOT6) / 3.0,
        (-13.0 + 7.0 * _ROOT6) / 3.0,
        -1.0 / 3.0,
    )
    return (
        tuple(map(tuple, inverse)),
        real,
        pair.conjugate(),
        table,
        _inverse(table),
        weights,
    )


_INVERSE, _REAL, _PAIR, _TURN, _BACK, _WEIGHTS = _coefficients()
_BASES = tuple(
    c * math.prod(c - v for k, v in enumerate(NODES) if k != j)
    for j, c in enumerate(NODES)
)
#: All coefficients in the order in which the compiled loop reads them
COEFFICIENTS = NODES, _BASES, _WEIGHTS, _BACK, _TURN, _REAL, _PAIR


@dataclass(frozen=True, slots=True)
class Piece:
    """The solution during one step.

    Attributes:
        time: Begin of the step.
        step: Length of the step.
        state: State at the begin.
        stages: Changes of the state at the three nodes.
        tangents: Derivatives by the parameters at the begin, or none.
        tangent_stages: Their changes at the three nodes.

    References:
        [EQ-ODE-RADAU-001].

    """

    time: float
    step: float
    state: tuple[float, ...]
    stages: tuple[tuple[float, ...], ...]
    tangents: tuple[tuple[float, ...], ...] | None = None
    tangent_stages: tuple[tuple[tuple[float, ...], ...], ...] = ()

    @_equation("EQ-ODE-RADAU-001")
    def shares(self, x: float) -> tuple[float, float, float]:
        """Return the weights of the three stages at a part of the step.

        References:
            [EQ-ODE-RADAU-001]. The polynomial through the begin and the stages.

        """
        a, b, c = NODES
        return (
            x * (x - b) * (x - c) / _BASES[0],
            x * (x - a) * (x - c) / _BASES[1],
            x * (x - a) * (x - b) / _BASES[2],
        )

    @_equation("EQ-ODE-RADAU-001")
    def at(self, x: float) -> tuple[float, ...]:
        """Return the state at a part of the step.

        References:
            [EQ-ODE-RADAU-001].

        """
        a, b, c = self.shares(x)
        return tuple(
            [
                y + a * p + b * q + c * r
                for y, p, q, r in zip(self.state, *self.stages, strict=True)
            ]
        )

    @_equation("EQ-ODE-RADAU-004")
    def tangents_at_end(self) -> tuple[tuple[float, ...], ...]:
        """Return the derivatives by the parameters at the end of the step.

        References:
            [EQ-ODE-RADAU-004].

        """
        if self.tangents is None:
            raise ValueError("no parameters were given")
        return tuple(
            tuple(s + d for s, d in zip(row, change, strict=True))
            for row, change in zip(self.tangents, self.tangent_stages[2], strict=True)
        )


class Newton:
    """The iteration for the three stages of a step.

    References:
        [EQ-ODE-RADAU-001], [REF-HAIRER-WANNER-1996].

    """

    @_equation("EQ-ODE-RADAU-001")
    def __init__(self, system: ImplicitSystem, tolerance: float) -> None:
        """Store the system and the accuracy of the iteration.

        References:
            [EQ-ODE-RADAU-001].

        """
        self.system = system
        self.tolerance = tolerance
        self.factorizations = 0
        self.length = 0.0
        self.rate = 1.0
        self.rounds = 0
        self.trust = 1.0
        self.real: PivotedFactor | None = None
        self._pair: PivotedFactor | None = None
        #: Whether a compiled loop had the factors for the length and kept them
        self.known = False

    @_equation("EQ-ODE-RADAU-001")
    def forget(self) -> None:
        """Leave the factors, because the matrices are others now.

        References:
            [EQ-ODE-RADAU-001]. No equation is evaluated.

        """
        self.real, self.known = None, False

    @_equation("EQ-ODE-RADAU-001")
    def recall(self, rows: Rows) -> None:
        """Form the factors again that a compiled loop had; this is not counted.

        References:
            [EQ-ODE-RADAU-001].

        """
        if self.known:
            trust, count = self.trust, self.factorizations
            self.prepare(rows, self.length)
            self.trust, self.factorizations = trust, count

    @_equation("EQ-ODE-RADAU-001")
    def prepare(self, rows: Rows, step: float) -> bool:
        """Factor both matrices for a step length; false if one is singular.

        References:
            [EQ-ODE-RADAU-001].

        """
        self.length, self.trust, self.known = step, 1.0, False
        self.factorizations += 1
        try:
            self.real = self.system.combined(_REAL / step, rows)
            self._pair = self.system.combined(_PAIR / step, rows)
        except SingularMatrixError:
            self.real = None
            return False
        return True

    @_equation("EQ-ODE-RADAU-001")
    @_source("REF-HAIRER-WANNER-1996", where="Section IV.8", relation="background")
    def stages(
        self,
        time: float,
        state: Sequence[float],
        guess: Sequence[Sequence[float]],
        scale: Sequence[float],
    ) -> tuple[tuple[float, ...], ...] | None:
        """Return the changes of the state at the nodes, or none without convergence.

        References:
            [EQ-ODE-RADAU-001], [REF-HAIRER-WANNER-1996]. The three equations are
            separated into one real and one complex equation.

        """
        system, step = self.system, self.length
        real, pair = self.real, self._pair
        if real is None or pair is None:
            return None
        size = system.size
        stages: Matrix = tuple([tuple(z) for z in guess])
        turned = mixed_rows(stages, _BACK)
        self.trust = max(self.trust, 1e-16) ** 0.8
        self.rate, before, before_rate = 1e-3, 0.0, 0.0
        shares = _REAL / step, _PAIR / step
        calm = False
        for k in range(_LIMIT):
            self.rounds = k + 1
            try:
                slopes = [
                    system.value(time + node * step, tuple(map(add, state, row)))
                    for node, row in zip(NODES, stages, strict=True)
                ]
            except OutsideError:
                return None
            turned, stages, total = _round(
                slopes,
                [system.times_mass(row) for row in turned],
                turned,
                (real.parts, pair.parts),
                shares,
                (_BACK, _TURN),
                scale,
                system.order,
            )
            norm = math.sqrt(total / (3 * size))
            if not math.isfinite(norm):
                return None
            # Rounding errors may keep a change from falling to the wanted size. Then
            # the size that is enough for large tolerances has to be enough.
            calm = norm <= 0.03
            if k > 0 and before > 0.0:
                quotient = norm / before
                self.rate = quotient if k == 1 else math.sqrt(quotient * before_rate)
                before_rate = quotient
                if self.rate >= 0.99:
                    return stages if calm else None
                self.trust = self.rate / (1.0 - self.rate)
                left = self.rate ** (_LIMIT - 1 - k)
                if self.trust * norm * left > self.tolerance and not calm:
                    return None
            if self.trust * norm <= self.tolerance:
                return stages
            before = max(norm, 1e-300)
        return stages if calm else None

    @_equation("EQ-ODE-RADAU-002")
    @_source("REF-HAIRER-WANNER-1996", where="Section IV.8", relation="background")
    def error(
        self, slope: Sequence[float], stages: Sequence[Sequence[float]]
    ) -> list[float]:
        """Return the difference to a formula of the order three.

        References:
            [EQ-ODE-RADAU-002], [REF-HAIRER-WANNER-1996].

        """
        real = self.real
        if real is None:
            raise RuntimeError("the matrices are not prepared")
        weights = tuple([w / self.length for w in _WEIGHTS])
        mixed = self.system.times_mass(mixed_rows(stages, (weights,))[0])
        return self.system.solved(real, list(map(add, slope, mixed)))


@_compiled("mixed_rows")
@_equation("EQ-ODE-RADAU-001")
def mixed_rows(rows: Sequence[Sequence[float]], weights: Matrix) -> Matrix:
    """Return sums of three rows with the weights ``a, b, c`` of every other row.

    References:
        [EQ-ODE-RADAU-001]. The stages in other coordinates.

    """
    return tuple(
        [
            tuple([a * p + b * q + c * r for p, q, r in zip(*rows, strict=True)])
            for a, b, c in weights
        ]
    )


@_compiled("rows_ahead")
@_equation("EQ-ODE-RADAU-001")
def rows_ahead(
    state: Sequence[float],
    rows: Sequence[Sequence[float]],
    weights: Matrix,
    start: Sequence[float],
) -> Matrix:
    """Return the polynomial of a step at several places, counted from a new start.

    Args:
        state: State at the begin of the step.
        rows: Its changes at the three nodes.
        weights: The weights of the three changes at every place.
        start: The state from which the results are counted.

    References:
        [EQ-ODE-RADAU-001]. The guess for the stages of the next step.

    """
    return tuple(
        [
            tuple(
                [
                    y + a * p + b * q + c * r - s
                    for y, p, q, r, s in zip(state, *rows, start, strict=True)
                ]
            )
            for a, b, c in weights
        ]
    )


@_compiled("stage_round")
@_equation("EQ-ODE-RADAU-001")
@_source("REF-HAIRER-WANNER-1996", where="Section IV.8", relation="background")
def _round(
    slopes: Sequence[Sequence[float]],
    loads: Sequence[Sequence[float]],
    turned: Matrix,
    factors: tuple[Parts, Parts],
    shares: tuple[float, complex],
    weights: tuple[Matrix, Matrix],
    scale: Sequence[float],
    order: Sequence[int],
) -> tuple[Matrix, Matrix, float]:
    """Improve the stages once.

    Args:
        slopes: The right-hand side at the three nodes.
        loads: ``M`` times the turned stages.
        turned: The stages in the coordinates in which the three equations are one real
            and one complex equation.
        factors: The factors of both matrices.
        shares: What stands in front of ``M`` in them.
        weights: The matrices that turn the stages there and back.
        scale: The allowed error of every unknown.
        order: The order of the unknowns in the elimination.

    Returns:
        The turned stages, the stages, and the sum of the squares of the changes in
        units of the allowed errors.

    References:
        [EQ-ODE-RADAU-001], [REF-HAIRER-WANNER-1996, Section IV.8].

    """
    one, two = shares
    (a, b, c), (d, e, f), (g, h, i) = weights[0]
    first, second = [], []
    for n in order:
        p, q, r = slopes[0][n], slopes[1][n], slopes[2][n]
        first.append(a * p + b * q + c * r - one * loads[0][n])
        second.append(
            complex(d * p + e * q + f * r, g * p + h * q + i * r)
            - two * complex(loads[1][n], loads[2][n])
        )
    size = len(order)
    change, both = [0.0] * size, [0j] * size
    alone, pairs = _solution(factors[0], first), _solution(factors[1], second)
    for n, x, z in zip(order, alone, pairs, strict=True):
        change[n], both[n] = x, z
    total = 0.0
    for x, z, width in zip(change, both, scale, strict=True):
        square = x * x + z.real * z.real + z.imag * z.imag
        total += square / (width * width)
    moved = (
        tuple([v + x for v, x in zip(turned[0], change, strict=True)]),
        tuple([v + z.real for v, z in zip(turned[1], both, strict=True)]),
        tuple([v + z.imag for v, z in zip(turned[2], both, strict=True)]),
    )
    stages = [
        tuple([a * p + b * q + c * r for p, q, r in zip(*moved, strict=True)])
        for a, b, c in weights[1]
    ]
    return moved, tuple(stages), total


@_equation("EQ-ODE-RADAU-004")
def stage_derivatives(
    system: ImplicitSystem,
    step: float,
    tangents: Sequence[Sequence[float]],
    parts: Sequence[tuple[Rows, Sequence[Sequence[float]]]],
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Return the changes of the derivatives by the parameters at the three nodes.

    The equations of the stages are differentiated as they are, with the derivatives of
    the right-hand side at the stages. No iteration is needed.

    References:
        [EQ-ODE-RADAU-004].

    """
    size = system.size
    count = len(tangents[0])
    place = {old: new for new, old in enumerate(system.order)}
    table: list[dict[int, float]] = []
    for r in system.order:
        for i, (rows, _) in enumerate(parts):
            line: dict[int, float] = {}
            for s, value in system.mass[r].items():
                for j in range(3):
                    line[3 * place[s] + j] = _INVERSE[i][j] / step * value
            for s, value in rows[r].items():
                key = 3 * place[s] + i
                line[key] = line.get(key, 0.0) - value
            table.append(line)
    factor = PivotedFactor(table)
    found = [[[0.0] * count for _ in range(size)] for _ in range(3)]
    for q in range(count):
        right = [
            sum(v * tangents[s][q] for s, v in rows[r].items()) + own[r][q]
            for r in system.order
            for rows, own in parts
        ]
        solution = factor.solve(right)
        for new, old in enumerate(system.order):
            for i in range(3):
                found[i][old][q] = solution[3 * new + i]
    return tuple(tuple(map(tuple, rows)) for rows in found)
