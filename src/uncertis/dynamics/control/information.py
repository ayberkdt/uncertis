"""How much information a controller needs about the state.

A controller far away sees the plant through a link, a camera or a few bits per second.
How little information is enough? Two answers do not depend on the design of sensor and
code. Below a certain rate no controller keeps an unstable plant bounded, and this rate
is the sum of the logarithms of the unstable eigenvalues ([EQ-CTL-INFO-001]). For a
linear plant with noise and a quadratic cost there is a least information for every cost
that one is ready to accept ([EQ-CTL-INFO-002]).

The least information comes with its design: which combinations of the states to
measure and how exactly, the filter and the feedback. A lower bound shows how far the
result can be from the exact value ([EQ-CTL-INFO-003]).

Main entry points:
    ``least_data_rate``: the rate that stability needs.
    ``information_for_control``: the least information for a cost, with the design.

Assumptions:
    ``x+ = A x + B u + w`` with independent normal noise on all states. The cost is the
    mean of ``x'Q x + u'R u`` for ever.

Common pitfalls:
    - The information is a lower limit for the rate of a link. Real codes need a little
      more, because a value cannot be sent in parts of a bit.
    - The cost has a least value that no information lowers: the noise acts before
      anybody can react.

Guide: docs/foundations/information-for-control.md

References:
    [EQ-CTL-INFO-001], [EQ-CTL-INFO-002], [EQ-CTL-INFO-003],
    [REF-TATIKONDA-MITTER-2004], [REF-NAIR-EVANS-2004],
    [REF-TANAKA-MOHAJERIN-ESFAHANI-MITTER-2018], [REF-KOSTINA-HASSIBI-2019].

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from operator import mul
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real, positive_real
from uncertis.dynamics.control.riccati import (
    Matrix,
    Rows,
    even,
    plus,
    solve_discrete_riccati,
    times,
    transposed,
)
from uncertis.numerics.linalg import (
    as_matrix,
    cholesky,
    cholesky_of_covariance,
    cholesky_solve,
    inverse_spd,
    symmetric_eigen,
)
from uncertis.numerics.linalg.nonsymmetric import eigenvalues_nonsymmetric
from uncertis.numerics.matrix_equations._doubling import divided

__all__ = ["ControlInformation", "information_for_control", "least_data_rate"]

Unit = Literal["nats", "bits"]


@_equation("EQ-CTL-INFO-001")
def _factor(unit: str) -> float:
    """Return the number of units in one nat.

    References:
        [EQ-CTL-INFO-001].

    """
    if unit not in {"nats", "bits"}:
        raise ValueError("the unit must be 'nats' or 'bits'")
    return 1.0 if unit == "nats" else 1.0 / math.log(2.0)


@_equation("EQ-CTL-INFO-001")
@_source("REF-TATIKONDA-MITTER-2004", where=None, relation="background")
@_source("REF-NAIR-EVANS-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.least_data_rate", operation="dynamics.control.information_limit"
)
def least_data_rate(transition: Rows, *, unit: Unit = "bits") -> float:
    """Return the information per step without which no controller is stable.

    For a plant in continuous time that is sampled with the period ``h``, use
    ``A = exp(F h)`` and divide by ``h``.

    Args:
        transition: ``A`` of ``x+ = A x + B u + w``.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the matrix is not square or not finite.

    Equation:
        [EQ-CTL-INFO-001].

    References:
        [EQ-CTL-INFO-001], [REF-TATIKONDA-MITTER-2004], [REF-NAIR-EVANS-2004].

    """
    a = as_matrix(transition)
    if any(len(row) != len(a) for row in a):
        raise ValueError("the transition matrix must be square")
    sizes = [abs(value) for value in eigenvalues_nonsymmetric(a)]
    return math.fsum(math.log(v) for v in sizes if v > 1.0) * _factor(unit)


@dataclass(frozen=True, slots=True)
class ControlInformation:
    """The least information for a cost, and a design that needs no more.

    Attributes:
        information: Information per step that the design uses.
        lower: No controller with at most this cost uses less.
        cost: Mean cost of the design.
        least_cost: Mean cost if the state were known exactly.
        sensor: Rows of ``C`` in ``y = C x + v`` with independent noise of the variance
            one, the most exact reading first. A row that is nearly zero is not needed.
        filter_gain: ``G`` of the filter ``z = p + G (y - C p)`` with the prediction
            ``p = A z + B u``.
        feedback: ``K`` of ``u = -K z``.
        error_covariance: Covariance of the state given all readings.
        unit: Unit of the information.

    References:
        [EQ-CTL-INFO-002], [EQ-CTL-INFO-003].

    """

    information: float
    lower: float
    cost: float
    least_cost: float
    sensor: Matrix
    filter_gain: Matrix
    feedback: Matrix
    error_covariance: Matrix
    unit: str


@_equation("EQ-CTL-INFO-002")
def _log_determinant(matrix: Matrix) -> float:
    """Return the logarithm of the determinant of a positive definite matrix.

    Raises:
        ValueError: If the matrix is not positive definite.

    References:
        [EQ-CTL-INFO-002].

    """
    lower = cholesky(matrix)
    return 2.0 * math.fsum(math.log(row[i]) for i, row in enumerate(lower))


@_equation("EQ-CTL-INFO-002")
def _dot(a: Rows, b: Rows) -> float:
    """Return the trace of the product of two symmetric matrices.

    References:
        [EQ-CTL-INFO-002].

    """
    return math.fsum(math.fsum(map(mul, p, q)) for p, q in zip(a, b, strict=True))


class _Path:
    """The central path for the covariance of the error, with unit noise.

    The covariance ``P`` minimizes ``1/2 log det(A P A' + I) - 1/2 log det P`` while
    ``M = A P A' + I - P`` stays positive and the trace of ``T P`` below a limit. ``M``
    and the room below the limit are carried along with ``P``: as differences they would
    lose all digits where a state is not measured.

    References:
        [EQ-CTL-INFO-002], [EQ-CTL-INFO-003].

    """

    @_equation("EQ-CTL-INFO-002")
    def __init__(self, a: Matrix, weight: Matrix, limit: float) -> None:
        """Start at a small multiple of the identity.

        References:
            [EQ-CTL-INFO-002].

        """
        self.a, self.weight, self.limit = a, weight, limit
        self.size = len(a)
        self.turned = transposed(a)
        self.pairs = [(i, j) for i in range(self.size) for j in range(i + 1)]
        trace = math.fsum(weight[i][i] for i in range(self.size))
        start = min(0.5, 0.5 * limit / trace) if trace > 0.0 else 0.5
        self.p = _scaled_identity(self.size, start)
        self.removed = plus(self.ahead(self.p), self.p, -1.0)
        self.room = limit - _dot(weight, self.p)
        self.step = _scaled_identity(self.size, 0.0)

    @_equation("EQ-CTL-INFO-002")
    def ahead(self, p: Matrix) -> Matrix:
        """Return the covariance of the prediction, ``A P A' + I``.

        References:
            [EQ-CTL-INFO-002].

        """
        return plus(self._moved(p), _scaled_identity(self.size, 1.0))

    @_equation("EQ-CTL-INFO-002")
    def _moved(self, p: Rows) -> Matrix:
        """Return ``A P A'``.

        References:
            [EQ-CTL-INFO-002].

        """
        return even(times(times(self.a, p), self.turned))

    @_equation("EQ-CTL-INFO-002")
    def information(self, p: Matrix) -> float:
        """Return the information per step for an error covariance.

        References:
            [EQ-CTL-INFO-002].

        """
        return 0.5 * (_log_determinant(self.ahead(p)) - _log_determinant(p))

    @_equation("EQ-CTL-INFO-002")
    def slope(self, p: Matrix) -> Matrix:
        """Return the derivative of the information.

        References:
            [EQ-CTL-INFO-002].

        """
        inner = even(times(times(self.turned, inverse_spd(self.ahead(p))), self.a))
        return plus(_scaled(inner, 0.5), inverse_spd(p), -0.5)

    @_equation("EQ-CTL-INFO-002")
    def _direction(self, sharp: float) -> tuple[Matrix, float]:
        """Return the Newton step at a sharpness and the decrease that it promises.

        References:
            [EQ-CTL-INFO-002].

        """
        # The step is F D F' with P = F F'. In D the information has unit curvature,
        # however different the sizes of the entries of P are.
        half = cholesky(self.p)
        turn = transposed(half)

        @_equation("EQ-CTL-INFO-002")
        def seen(matrix: Rows) -> Matrix:
            """Return ``F' G F``.

            References:
                [EQ-CTL-INFO-002].

            """
            return times(times(turn, matrix), half)

        n = inverse_spd(self.removed)
        c = seen(times(n, self.a))
        x = _scaled_identity(self.size, 1.0)
        y = inverse_spd(self.ahead(self.p))
        u = even(seen(times(times(self.turned, y), self.a)))
        v = even(seen(times(times(self.turned, n), self.a)))
        n = even(seen(n))
        forms = (
            (0.5 * sharp, x),
            (-0.5 * sharp, u),
            (1.0, v),
            (1.0, n),
            (-1.0, c),
            (-1.0, transposed(c)),
        )
        weight, room = even(seen(self.weight)), self.room
        once = [1.0 if i == j else 2.0 for i, j in self.pairs]
        share = [
            w * weight[i][j] / room for w, (i, j) in zip(once, self.pairs, strict=True)
        ]
        right = tuple(
            -w
            * math.fsum(
                (
                    0.5 * sharp * (u[i][j] - x[i][j]),
                    -v[i][j],
                    n[i][j],
                    weight[i][j] / room,
                )
            )
            for w, (i, j) in zip(once, self.pairs, strict=True)
        )
        rows = []
        for (i, j), scale, own in zip(self.pairs, once, share, strict=True):
            row = []
            for (k, m), other, part in zip(self.pairs, once, share, strict=True):
                value = math.fsum(
                    w * (g[k][i] * g[m][j] + g[k][j] * g[m][i]) for w, g in forms
                )
                row.append(0.5 * scale * other * value + own * part)
            rows.append(tuple(row))
        step = cholesky_solve(cholesky(tuple(rows)), right)
        move = [[0.0] * self.size for _ in range(self.size)]
        for (i, j), d in zip(self.pairs, step, strict=True):
            move[i][j] = move[j][i] = d
        change = even(times(times(half, move), turn))
        return change, math.fsum(map(mul, step, right))

    @_equation("EQ-CTL-INFO-002")
    def _height(self, p: Matrix, removed: Matrix, room: float, sharp: float) -> float:
        """Return the function whose minimum is the point of the path.

        References:
            [EQ-CTL-INFO-002].

        """
        if room <= 0.0:
            return math.inf
        try:
            own = self.information(p)
            return sharp * own - _log_determinant(removed) - math.log(room)
        except ValueError:
            return math.inf

    @_equation("EQ-CTL-INFO-002")
    def center(self, sharp: float) -> None:
        """Go to the point of the path with Newton steps.

        References:
            [EQ-CTL-INFO-002].

        """
        before = math.inf
        for _ in range(80):
            self.step, gain = self._direction(sharp)
            if gain < 1e-16 or (gain < 1e-10 and gain >= 0.1 * before):
                return
            before = gain
            shift = plus(self._moved(self.step), self.step, -1.0)
            spent = _dot(self.weight, self.step)
            height = self._height(self.p, self.removed, self.room, sharp)
            length = 1.0
            while True:
                p = plus(self.p, self.step, length)
                removed = plus(self.removed, shift, length)
                room = self.room - length * spent
                now = self._height(p, removed, room, sharp)
                # Close to the minimum the decrease is smaller than rounding errors.
                if now <= height - 1e-4 * length * gain or (
                    gain < 1e-3 and now < math.inf
                ):
                    break
                length *= 0.5
                if length < 1e-12:
                    return
            self.p, self.removed, self.room = p, removed, room

    @_equation("EQ-CTL-INFO-003")
    def bound(self, sharp: float) -> float:
        """Return a lower bound of the information of every design.

        The information is convex in ``P``, so it lies above its tangent. The
        multipliers of the two limits make the rest of the tangent nonnegative. The
        tangent is taken at a slightly larger covariance if rounding would spoil the
        sign.

        References:
            [EQ-CTL-INFO-003].

        """
        # The multipliers of the path, corrected by the next Newton step.
        n = inverse_spd(self.removed)
        shift = plus(self._moved(self.step), self.step, -1.0)
        first = _scaled(plus(n, even(times(times(n, shift), n)), -1.0), 1.0 / sharp)
        spent = _dot(self.weight, self.step)
        price = (1.0 + spent / self.room) / (self.room * sharp)
        if price < 0.0 or min(symmetric_eigen(first)[0]) < 0.0:
            return -math.inf
        lift = even(times(times(self.turned, first), self.a))
        fixed = plus(plus(first, lift, -1.0), self.weight, price)
        base = plus(self.p, self.step)
        for grow in (0.0, *(10.0**k for k in range(-15, -3))):
            p = _scaled(base, 1.0 + grow)
            slope = self.slope(p)
            if min(symmetric_eigen(even(plus(slope, fixed)))[0]) >= 0.0:
                noise = math.fsum(first[i][i] for i in range(self.size))
                tangent = self.information(p) - _dot(slope, p)
                return tangent - noise - price * self.limit
        return -math.inf


@_equation("EQ-CTL-INFO-002")
@_equation("EQ-CTL-INFO-003")
def _to_the_end(path: _Path, last: float) -> float:
    """Follow a path to a sharpness, or as far as rounding allows; return a bound.

    Every place of the path gives a lower bound. The last places give the best ones if
    rounding errors do not spoil them, so the bounds are tried from the end.

    References:
        [EQ-CTL-INFO-002], [EQ-CTL-INFO-003].

    """
    sharp, reached = 1.0, 0.0
    kept = [(path.p, path.removed, path.room, path.step)]
    places = [1.0]
    while reached < last:
        try:
            path.center(sharp)
        except ValueError:
            break
        kept.append((path.p, path.removed, path.room, path.step))
        places.append(sharp)
        reached, sharp = sharp, min(8.0 * sharp, last)
    end, best = path.information(kept[-1][0]), -math.inf
    for place, sharp in zip(reversed(kept), reversed(places), strict=True):
        # No bound is nearer to the least information than this.
        if best >= end - path.size / sharp:
            break
        path.p, path.removed, path.room, path.step = place
        best = max(best, path.bound(sharp))
    path.p, path.removed, path.room, path.step = kept[-1]
    return best


@_equation("EQ-CTL-INFO-002")
def _scaled_identity(size: int, factor: float) -> Matrix:
    """Return a multiple of the identity.

    References:
        [EQ-CTL-INFO-002].

    """
    return tuple(tuple(factor * (i == j) for j in range(size)) for i in range(size))


@_equation("EQ-CTL-INFO-002")
def _scaled(matrix: Rows, factor: float) -> Matrix:
    """Return a multiple of a matrix.

    References:
        [EQ-CTL-INFO-002].

    """
    return tuple(tuple(factor * v for v in row) for row in matrix)


@_equation("EQ-CTL-INFO-002")
@_equation("EQ-CTL-INFO-003")
@_source("REF-TANAKA-MOHAJERIN-ESFAHANI-MITTER-2018", where=None, relation="background")
@_source("REF-KOSTINA-HASSIBI-2019", where=None, relation="background")
@_scientific_method(
    "uncertis.information_for_control", operation="dynamics.control.information_limit"
)
def information_for_control(
    transition: Rows,
    control: Rows,
    noise: Rows,
    state_cost: Rows,
    control_cost: Rows,
    cost: float,
    *,
    tolerance: float = 1e-9,
    unit: Unit = "bits",
) -> ControlInformation:
    """Return the least information for a mean cost, and a design that reaches it.

    Args:
        transition: ``A`` of ``x+ = A x + B u + w``.
        control: ``B``.
        noise: Covariance of ``w``, positive definite.
        state_cost: ``Q``, symmetric and nonnegative.
        control_cost: ``R``, symmetric and positive.
        cost: Largest mean of ``x'Q x + u'R u``.
        tolerance: Wanted distance of the information from its lower bound in nats.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ArithmeticError: If the plant cannot be stabilized.
        ValueError: If shapes do not fit, the noise does not act on all states, or not
            even the exact state reaches the cost.

    Equation:
        [EQ-CTL-INFO-002], [EQ-CTL-INFO-003].

    References:
        [EQ-CTL-INFO-002], [EQ-CTL-INFO-003],
        [REF-TANAKA-MOHAJERIN-ESFAHANI-MITTER-2018], [REF-KOSTINA-HASSIBI-2019].

    """
    factor = _factor(unit)
    positive_real(tolerance, "the tolerance")
    a, b, w = as_matrix(transition), as_matrix(control), as_matrix(noise)
    size = len(a)
    if len(w) != size or any(len(row) != size for row in w):
        raise ValueError("the noise needs one row and column for every state")
    try:
        lower = cholesky_of_covariance(w)
    except ValueError:
        raise ValueError("the noise must act on all states") from None
    regulator = solve_discrete_riccati(a, b, state_cost, control_cost)
    future, gain = regulator.cost, regulator.gain
    inner = plus(as_matrix(control_cost), times(times(transposed(b), future), b), 1.0)
    weight = even(times(times(transposed(gain), inner), gain))
    least = _dot(future, w)
    spare = finite_real(cost, "the cost") - least
    if spare <= 0.0:
        raise ValueError("not even the exact state reaches this cost")
    # In coordinates with unit noise the numbers are comparable.
    back = divided(lower, _scaled_identity(size, 1.0))
    moved = times(times(back, a), lower)
    price = even(times(times(transposed(lower), weight), lower))
    # Beyond this the cost hardly matters, and the covariance has too many digits.
    reach = 1e6 * math.fsum(price[i][i] for i in range(size))
    limited = 0.0 < reach < spare
    path = _Path(moved, price, reach if limited else spare)
    if size == 1:
        ends = [spare / price[0][0]] if price[0][0] > 0.0 else []
        if abs(moved[0][0]) < 1.0:
            ends.append(1.0 / (1.0 - moved[0][0] ** 2))
        path.p = ((min(ends),),)
        proved = path.information(path.p) * (1.0 - 1e-15)
    else:
        found = _to_the_end(path, (size + 1.0) / tolerance)
        # The bound belongs to the smaller cost if the limit was moved.
        proved = 0.0 if limited else found
    reached = max(path.information(path.p), 0.0)
    ahead = path.ahead(path.p)
    values, vectors = symmetric_eigen(
        even(plus(inverse_spd(path.p), inverse_spd(ahead), -1.0))
    )
    order = sorted(range(size), key=lambda i: -values[i])
    rows = tuple(
        tuple(math.sqrt(max(values[i], 0.0)) * vectors[j][i] for j in range(size))
        for i in order
    )
    sensor = times(rows, back)
    error = even(times(times(lower, path.p), transposed(lower)))
    return ControlInformation(
        reached * factor,
        max(proved, least_data_rate(a, unit="nats") * (1.0 - 1e-12), 0.0) * factor,
        least + _dot(weight, error),
        least,
        sensor,
        times(error, transposed(sensor)),
        gain,
        error,
        unit,
    )
