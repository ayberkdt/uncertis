"""Linear-quadratic regulators from the algebraic Riccati equations.

A linear system with a quadratic cost has a linear optimal feedback. For an
infinite horizon its gain follows from the stabilizing solution of an algebraic
Riccati equation, in discrete time ([EQ-CTL-LQR-001]) or in continuous time
([EQ-CTL-LQR-002]). Both are solved by the structure-preserving doubling
algorithm. One step of it covers twice the horizon of the step before, so that it
converges quadratically where the plain recursion converges linearly.

Main entry points:
    ``solve_discrete_riccati``, ``solve_continuous_riccati``: solution, gain and
        closed-loop poles.

Assumptions:
    The pair ``(A, B)`` can be stabilized and every unstable or neutral mode is
    seen by the cost. Otherwise there is no stabilizing solution and an error is
    raised.

Common pitfalls:
    - ``K`` is the gain of ``u = -K x``.
    - The dual equation of a stationary Kalman filter is the same with ``A'``,
      ``H'`` and the two noise covariances.

References:
    [EQ-CTL-LQR-001], [EQ-CTL-LQR-002], [REF-LAUB-1979],
    [REF-CHU-FAN-LIN-2005].

"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from operator import mul
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import as_matrix
from uncertis.numerics.linalg.dense import cholesky_semidefinite, symmetric_eigen
from uncertis.numerics.linalg.nonsymmetric import eigen_nonsymmetric
from uncertis.numerics.special._double_double import two_product

__all__ = [
    "RiccatiSolution",
    "solve_continuous_riccati",
    "solve_discrete_riccati",
]

Matrix = tuple[tuple[float, ...], ...]
Rows = Sequence[Sequence[float]]

_NO_SOLUTION: Final = (
    "there is no stabilizing solution: a mode cannot be controlled or is not seen "
    "by the cost"
)


@_source("REF-LAUB-1979", where=None, relation="background")
def transposed(a: Rows) -> Matrix:
    """Return the transposed matrix.

    References:
        [REF-LAUB-1979]. No mathematical equation is evaluated.

    """
    return tuple(zip(*a, strict=True))


@_source("REF-LAUB-1979", where=None, relation="background")
def times(a: Rows, b: Rows) -> Matrix:
    """Return the product of two matrices.

    References:
        [REF-LAUB-1979]. No mathematical equation is evaluated.

    """
    columns = list(zip(*b, strict=True))
    return tuple(tuple(math.fsum(map(mul, row, c)) for c in columns) for row in a)


@_source("REF-DEKKER-1971", where=None, relation="background")
def rounded_once(factors: Iterable[tuple[float, float]], start: float = 0.0) -> float:
    """Return ``start`` plus a sum of products with a single rounding at the end.

    The residual of a nearly correct solution is a small difference of large
    products. Only without their rounding errors can Newton's method improve it.

    References:
        [REF-DEKKER-1971]. No equation is evaluated.

    """
    terms = [start]
    for x, y in factors:
        terms += two_product(x, y)
    return math.fsum(terms)


@_source("REF-LAUB-1979", where=None, relation="background")
def careful_times(a: Rows, b: Rows) -> Matrix:
    """Return a matrix product whose entries are rounded once.

    References:
        [REF-LAUB-1979]. No equation is evaluated.

    """
    columns = list(zip(*b, strict=True))
    return tuple(
        tuple(rounded_once(zip(row, c, strict=True)) for c in columns) for row in a
    )


@_source("REF-LAUB-1979", where=None, relation="background")
def plus(a: Rows, b: Rows, factor: float = 1.0) -> Matrix:
    """Return ``a + factor b``.

    References:
        [REF-LAUB-1979]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(x + factor * y for x, y in zip(row, other, strict=True))
        for row, other in zip(a, b, strict=True)
    )


@_source("REF-LAUB-1979", where=None, relation="background")
def shifted(a: Rows, shift: float) -> Matrix:
    """Return ``a + shift I``.

    References:
        [REF-LAUB-1979]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(v + shift if i == j else v for j, v in enumerate(row))
        for i, row in enumerate(a)
    )


@_source("REF-LAUB-1979", where=None, relation="background")
def even(a: Rows) -> Matrix:
    """Return the symmetric part of a matrix.

    References:
        [REF-LAUB-1979]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(0.5 * (a[i][j] + a[j][i]) for j in range(len(a))) for i in range(len(a))
    )


@_source("REF-LAUB-1979", where=None, relation="background")
def largest(a: Rows) -> float:
    """Return the largest entry in absolute value.

    References:
        [REF-LAUB-1979]. No mathematical equation is evaluated.

    """
    return max((abs(v) for row in a for v in row), default=0.0)


@_source("REF-LAUB-1979", where=None, relation="background")
def divided(a: Rows, b: Rows) -> Matrix:
    """Return ``a^(-1) b`` by elimination with pivoting on scaled rows.

    Raises:
        ArithmeticError: If the matrix is singular.

    References:
        [REF-LAUB-1979]. No equation of the registry is evaluated.

    """
    n = len(a)
    work = []
    for row, right in zip(a, b, strict=True):
        top = max(map(abs, row))
        if not 0.0 < top < math.inf:
            raise ArithmeticError("the matrix is singular")
        work.append([*(v / top for v in row), *(v / top for v in right)])
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(work[i][k]))
        work[k], work[p] = work[p], work[k]
        if abs(work[k][k]) < 1e-300:
            raise ArithmeticError("the matrix is singular")
        for i in range(k + 1, n):
            factor = work[i][k] / work[k][k]
            if factor:
                work[i] = [
                    u - factor * v for u, v in zip(work[i], work[k], strict=True)
                ]
    solution: list[list[float]] = [[] for _ in range(n)]
    for i in reversed(range(n)):
        line = work[i][n:]
        for j in range(i + 1, n):
            factor = work[i][j]
            if factor:
                line = [u - factor * v for u, v in zip(line, solution[j], strict=True)]
        solution[i] = [v / work[i][i] for v in line]
    return tuple(map(tuple, solution))


@dataclass(frozen=True, slots=True)
class RiccatiSolution:
    """The stabilizing solution of an algebraic Riccati equation.

    Attributes:
        cost: ``P``; ``x'P x`` is the optimal cost from the state ``x`` (for
            costs written without a factor one half).
        gain: ``K`` of the optimal feedback ``u = -K x``.
        closed_loop: ``A - B K``.
        poles: Eigenvalues of the closed loop.
        residual: Largest entry of the residual of the equation, relative to the
            largest entry of its terms, in units in which all states are comparable.
        iterations: Doubling steps.

    References:
        [EQ-CTL-LQR-001], [EQ-CTL-LQR-002].

    """

    cost: Matrix
    gain: Matrix
    closed_loop: Matrix
    poles: tuple[complex, ...]
    residual: float
    iterations: int


@_equation("EQ-CTL-LQR-001")
@_equation("EQ-LINALG-FACT-003")
def _require_semidefinite(weight: Matrix, sizes: Sequence[float], name: str) -> None:
    """Refuse a weight with a negative eigenvalue in units of its diagonal.

    Args:
        weight: A symmetric matrix.
        sizes: Sizes of the terms of its diagonal entries.
        name: Name for the message.

    Raises:
        ValueError: If the matrix has a negative eigenvalue.

    References:
        [EQ-CTL-LQR-001], [EQ-LINALG-FACT-003]. In the units of the diagonal a negative
        entry stands out, however small its numbers are.

    """
    n = len(weight)
    roots = [math.sqrt(size) or 1.0 for size in sizes]
    scaled = tuple(
        tuple(v / a / b for v, b in zip(row, roots, strict=True))
        for row, a in zip(weight, roots, strict=True)
    )
    empty = [i for i in range(n) if sizes[i] == 0.0]
    if any(v != 0.0 for i in empty for v in weight[i]) or (
        min(symmetric_eigen(even(scaled))[0]) < -1e-12 * n
    ):
        # A weight of lower rank, C'C in floating point, has eigenvalues near -1e-16.
        raise ValueError(f"{name} must be positive semidefinite")


@_equation("EQ-CTL-LQR-001")
@_source("REF-LAUB-1979", where=None, relation="background")
def _state_units(a: Matrix, g: Matrix, q: Matrix) -> list[int]:
    """Return exponents ``u`` so that the states ``x_i = 2^u_i z_i`` have good units.

    Each state in turn gets the unit in which the largest entry that grows with it and
    the largest one that falls are equal. States that are fine keep their unit.

    References:
        [EQ-CTL-LQR-001], [REF-LAUB-1979]. The matrix of the regulator, made of ``A``,
        ``B R^(-1) B'`` and ``Q``, is balanced.

    """
    n = len(a)
    tables = [
        [[math.log2(abs(v)) if v else -math.inf for v in row] for row in m]
        for m in (a, g, q)
    ]
    units = [0] * n
    for _ in range(50):
        moved = False
        for i in range(n):
            (la, lg, lq), u = tables, units
            others = [j for j in range(n) if j != i]
            # Entries that grow like the unit or its square, and those that fall.
            up = [max((la[j][i] + u[i] - u[j] for j in others), default=-math.inf)]
            up[0] = max(up[0], *(lq[i][j] + u[i] + u[j] for j in others), -math.inf)
            up.append(lq[i][i] + 2 * u[i])
            down = [max((la[i][j] + u[j] - u[i] for j in others), default=-math.inf)]
            down[0] = max(down[0], *(lg[i][j] - u[i] - u[j] for j in others), -math.inf)
            down.append(lg[i][i] - 2 * u[i])
            if max(up) == -math.inf or max(down) == -math.inf:
                continue
            best = max(
                min((d - c) / (x + y) for x, c in enumerate(up, 1) if c > -math.inf)
                for y, d in enumerate(down, 1)
                if d > -math.inf
            )
            if abs(best) >= 2.0:
                units[i] += round(best)
                moved = True
        if not moved:
            break
    return units


@dataclass(frozen=True, slots=True)
class _Regulator:
    """The data of a regulator in units in which its numbers are comparable.

    Attributes:
        a: ``A`` after the cross term has been removed.
        b: ``B``.
        q: Weight of the states without the cross term.
        r: Weight of the controls.
        shift: Gain that removes the cross term.
        g: ``B R^(-1) B'``.
        states: Exponents of the units of the states.
        controls: Exponents of the units of the controls.

    References:
        [EQ-CTL-LQR-001]. The units are powers of two, so nothing is rounded.

    """

    a: Matrix
    b: Matrix
    q: Matrix
    r: Matrix
    shift: Matrix
    g: Matrix
    states: Sequence[int]
    controls: Sequence[int]

    @_equation("EQ-CTL-LQR-001")
    def solution(
        self, cost: Matrix, gain: Matrix, closed: Matrix, residual: float, steps: int
    ) -> RiccatiSolution:
        """Return a solution in the units of the user.

        References:
            [EQ-CTL-LQR-001].

        """
        states, controls = self.states, self.controls
        inverse = [-u for u in states]
        return RiccatiSolution(
            cost=_in_units(cost, inverse, inverse),
            gain=_in_units(plus(gain, self.shift), controls, inverse),
            closed_loop=_in_units(closed, states, inverse),
            poles=tuple(eigen_nonsymmetric(closed)[0]),
            residual=residual,
            iterations=steps,
        )


@_equation("EQ-CTL-LQR-001")
def _in_units(a: Rows, rows: Sequence[int], columns: Sequence[int]) -> Matrix:
    """Return ``2^r_i a_ij 2^c_j``.

    References:
        [EQ-CTL-LQR-001].

    """
    return tuple(
        tuple(math.ldexp(v, r + c) for v, c in zip(row, columns, strict=True))
        for row, r in zip(a, rows, strict=True)
    )


@_equation("EQ-CTL-LQR-001")
@_equation("EQ-LINALG-FACT-003")
def _regulator(
    a: Rows, b: Rows, state_cost: Rows, control_cost: Rows, cross: Rows | None
) -> _Regulator:
    """Return checked data in good units after the cross term has been removed.

    Raises:
        ValueError: If shapes do not fit or a weight is not definite.

    References:
        [EQ-CTL-LQR-001], [EQ-LINALG-FACT-003]. The control is shifted by
        ``-R^(-1) S' x``.

    """
    a = as_matrix(a, name="A", square=True)
    b = as_matrix(b, name="B")
    q = as_matrix(state_cost, name="state_cost", square=True)
    r = as_matrix(control_cost, name="control_cost", square=True)
    n, m = len(a), len(b[0])
    if len(b) != n or len(q) != n or len(r) != m:
        raise ValueError("the shapes of A, B and the weights do not fit")
    for name, weight in (("state_cost", q), ("control_cost", r)):
        roots = [math.sqrt(abs(row[i])) for i, row in enumerate(weight)]
        for i, row in enumerate(weight):
            for j in range(i):
                if abs(row[j] - weight[j][i]) > 1e-9 * roots[i] * roots[j]:
                    raise ValueError(f"{name} must be symmetric")
    diagonal = [r[i][i] for i in range(m)]
    if min(diagonal) <= 0.0:
        raise ValueError("control_cost must be positive definite")
    controls = [-round(0.5 * math.log2(v)) for v in diagonal]
    same = [0] * n
    b, r = _in_units(b, same, controls), _in_units(r, controls, controls)
    factor = cholesky_semidefinite(r)
    if min(factor[i][i] for i in range(m)) <= 1e-12 * math.sqrt(largest(r)):
        raise ValueError("control_cost must be positive definite")
    shift: Matrix = tuple((0.0,) * n for _ in range(m))
    sizes = [abs(q[i][i]) for i in range(n)]
    if cross is not None:
        s = as_matrix(cross, name="cross_cost")
        if len(s) != n or len(s[0]) != m:
            raise ValueError("cross_cost needs one row per state")
        s = _in_units(s, same, controls)
        shift = divided(r, transposed(s))
        a = plus(a, times(b, shift), -1.0)
        less = times(s, shift)
        q = even(plus(q, less, -1.0))
        sizes = [v + abs(less[i][i]) for i, v in enumerate(sizes)]
    _require_semidefinite(q, sizes, "state_cost" if cross is None else "the weights")
    g = even(times(b, divided(r, transposed(b))))
    states = _state_units(a, g, q)
    back = [-u for u in states]
    return _Regulator(
        _in_units(a, back, states),
        _in_units(b, back, [0] * m),
        _in_units(q, states, states),
        r,
        _in_units(shift, [0] * m, states),
        _in_units(g, back, back),
        states,
        controls,
    )


@_equation("EQ-CTL-LQR-001")
@_source("REF-CHU-FAN-LIN-2005", where=None, relation="background")
def _double(a: Matrix, g: Matrix, h: Matrix, limit: int) -> tuple[Matrix, int]:
    """Return the limit of the doubling iteration.

    Raises:
        ArithmeticError: If it does not converge.

    Equation:
        [EQ-CTL-LQR-001].

    References:
        [EQ-CTL-LQR-001], [REF-CHU-FAN-LIN-2005].

    """
    for k in range(1, limit + 1):
        w = shifted(times(g, h), 1.0)
        try:
            left = divided(w, a)
            right = divided(w, times(g, transposed(a)))
        except ArithmeticError:
            break
        fresh = plus(h, times(transposed(a), times(h, left)))
        g = even(plus(g, times(a, right)))
        a = times(a, left)
        change = largest(plus(fresh, h, -1.0))
        h = even(fresh)
        if not change < math.inf:
            break
        if change <= 1e-15 * largest(h) or largest(a) < 1e-17:
            return h, k
    raise ArithmeticError(_NO_SOLUTION)


@_equation("EQ-CTL-LQR-001")
def _closed(a: Matrix, b: Matrix, gain: Matrix) -> Matrix:
    """Return ``A - B K`` with entries that are rounded once.

    References:
        [EQ-CTL-LQR-001]. The closed loop is formed.

    """
    columns = list(zip(*gain, strict=True))
    return tuple(
        tuple(
            rounded_once(((-x, y) for x, y in zip(row, column, strict=True)), start)
            for start, column in zip(line, columns, strict=True)
        )
        for line, row in zip(a, b, strict=True)
    )


@_equation("EQ-CTL-LQR-001")
def _summed(a: Matrix, start: Matrix) -> Matrix:
    """Return ``sum_k A'^k M A^k`` for a stable matrix by doubling.

    References:
        [EQ-CTL-LQR-001]. ``M <- M + A'M A``, ``A <- A^2``.

    """
    total = start
    for _ in range(60):
        more = times(transposed(a), times(total, a))
        total = plus(total, more)
        a = times(a, a)
        if largest(more) <= 1e-17 * largest(total):
            break
    return even(total)


@_equation("EQ-CTL-LQR-001")
@_source("REF-LAUB-1979", where=None, relation="background")
@_source("REF-CHU-FAN-LIN-2005", where=None, relation="background")
def solve_discrete_riccati(
    transition: Rows,
    control: Rows,
    state_cost: Rows,
    control_cost: Rows,
    *,
    cross_cost: Rows | None = None,
) -> RiccatiSolution:
    """Return the optimal regulator of ``x+ = A x + B u``.

    The cost is ``sum x'Q x + 2 x'S u + u'R u``.

    Args:
        transition: ``A``.
        control: ``B``.
        state_cost: ``Q``, symmetric and nonnegative.
        control_cost: ``R``, symmetric and positive.
        cross_cost: ``S``; zero by default.

    Returns:
        The stabilizing solution with the gain.

    Raises:
        ArithmeticError: If there is no stabilizing solution.
        ValueError: If shapes do not fit or a weight is not definite.

    Equation:
        [EQ-CTL-LQR-001].

    References:
        [EQ-CTL-LQR-001], [REF-LAUB-1979], [REF-CHU-FAN-LIN-2005].

    """
    data = _regulator(transition, control, state_cost, control_cost, cross_cost)
    a, b, q, r, g = data.a, data.b, data.q, data.r, data.g
    p, steps = _double(a, g, q, 60)
    turned = transposed(b)

    @_equation("EQ-CTL-LQR-001")
    def policy(p: Matrix) -> tuple[Matrix, Matrix, Matrix]:
        """Return gain, closed loop and residual of an approximate solution.

        References:
            [EQ-CTL-LQR-001]. The residual is ``A'P (A - B K) + Q - P``.

        """
        size = plus(r, careful_times(turned, careful_times(p, b)))
        gain = divided(size, careful_times(turned, careful_times(p, a)))
        closed = _closed(a, b, gain)
        # The form with K'R K has no cancellation of large terms.
        cost = plus(q, times(transposed(gain), times(r, gain)))
        carried = careful_times(transposed(closed), careful_times(p, closed))
        return gain, closed, plus(plus(carried, cost), p, -1.0)

    gain, closed, residual = policy(p)
    poles = eigen_nonsymmetric(closed)[0]
    if max(map(abs, poles)) >= 1.0:
        raise ArithmeticError(_NO_SOLUTION)
    # Newton's method squares the error in every step from a stabilizing start.
    for _ in range(20):
        better = even(plus(p, _summed(closed, residual)))
        trial = policy(better)
        if largest(trial[2]) >= largest(residual):
            break
        p = better
        gain, closed, residual = trial
    error = largest(residual) / max(largest(p), largest(q))
    return data.solution(p, gain, closed, error, steps)


@_equation("EQ-CTL-LQR-002")
@_source("REF-LAUB-1979", where=None, relation="background")
@_source("REF-CHU-FAN-LIN-2005", where=None, relation="background")
def solve_continuous_riccati(
    drift: Rows,
    control: Rows,
    state_cost: Rows,
    control_cost: Rows,
    *,
    cross_cost: Rows | None = None,
) -> RiccatiSolution:
    """Return the optimal regulator of ``x' = A x + B u``.

    The cost is ``int x'Q x + 2 x'S u + u'R u dt``. A Cayley transformation turns
    the equation into the discrete one.

    Args:
        drift: ``A``.
        control: ``B``.
        state_cost: ``Q``, symmetric and nonnegative.
        control_cost: ``R``, symmetric and positive.
        cross_cost: ``S``; zero by default.

    Returns:
        The stabilizing solution with the gain.

    Raises:
        ArithmeticError: If there is no stabilizing solution.
        ValueError: If shapes do not fit or a weight is not definite.

    Equation:
        [EQ-CTL-LQR-002].

    References:
        [EQ-CTL-LQR-002], [REF-LAUB-1979], [REF-CHU-FAN-LIN-2005].

    """
    data = _regulator(drift, control, state_cost, control_cost, cross_cost)
    a, b, q, r, g = data.a, data.b, data.q, data.r, data.g
    n = len(a)
    unit = shifted(tuple((0.0,) * n for _ in range(n)), 1.0)
    # The shift has the size of the closed-loop rates and exceeds those of A.
    rates = [math.sqrt(math.fsum(v * v for v in row)) for row in (*a, *transposed(a))]
    pull = math.sqrt(largest(g) * largest(q))
    gamma = 1.25 * max(1e-300, *rates, pull)
    moved = shifted(a, -gamma)
    # W = (A - c I) + G (A - c I)'^(-1) Q.
    w = plus(moved, times(g, divided(transposed(moved), q)))
    try:
        inverse = divided(w, unit)
    except ArithmeticError:
        raise ArithmeticError(_NO_SOLUTION) from None
    start = shifted(tuple(tuple(2.0 * gamma * v for v in row) for row in inverse), 1.0)
    left = divided(moved, g)
    first = times(left, transposed(inverse))
    second = times(transposed(inverse), times(q, divided(moved, unit)))
    p, steps = _double(
        start,
        even(tuple(tuple(2.0 * gamma * v for v in row) for row in first)),
        even(tuple(tuple(2.0 * gamma * v for v in row) for row in second)),
        60,
    )
    turned = transposed(b)

    @_equation("EQ-CTL-LQR-002")
    def policy(p: Matrix) -> tuple[Matrix, Matrix, Matrix, float]:
        """Return gain, closed loop, residual and the size of its terms.

        References:
            [EQ-CTL-LQR-002]. The residual is ``A'P + P A + Q - (B'P)'K``.

        """
        seen = careful_times(turned, p)
        gain = divided(r, seen)
        total = tuple(
            tuple(
                rounded_once(
                    [
                        *((a[k][i], p[k][j]) for k in range(n)),
                        *((p[i][k], a[k][j]) for k in range(n)),
                        *((-u[i], v[j]) for u, v in zip(seen, gain, strict=True)),
                    ],
                    q[i][j],
                )
                for j in range(n)
            )
            for i in range(n)
        )
        pushed = largest(times(transposed(seen), gain))
        size = max(largest(times(transposed(a), p)), largest(q), pushed)
        return gain, _closed(a, b, gain), total, size

    gain, closed, residual, size = policy(p)
    poles = eigen_nonsymmetric(closed)[0]
    if max(v.real for v in poles) >= 0.0:
        raise ArithmeticError(_NO_SOLUTION)
    # Newton's method squares the error in every step from a stabilizing start.
    for _ in range(20):
        # A'E + E A + M = 0 becomes E = T'E T + 2 c W'M W with W = (c - A)^(-1).
        rate = max(map(abs, poles))
        away = divided(
            shifted(tuple(tuple(-v for v in row) for row in closed), rate), unit
        )
        carried = times(shifted(closed, rate), away)
        source = times(transposed(away), times(residual, away))
        source = tuple(tuple(2.0 * rate * v for v in row) for row in source)
        better = even(plus(p, _summed(carried, source)))
        trial = policy(better)
        if largest(trial[2]) >= largest(residual):
            break
        p = better
        gain, closed, residual, size = trial
    return data.solution(p, gain, closed, largest(residual) / size, steps)
