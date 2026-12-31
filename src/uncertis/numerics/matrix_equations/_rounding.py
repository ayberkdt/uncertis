"""What rounding errors change in the response of a stable system.

References:
    [EQ-MATEQ-LYAP-002], [REF-ANTOULAS-2005], [REF-HIGHAM-2002].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg._complex_rows import triangular_sylvester
from uncertis.numerics.matrix_equations.dense import (
    UNIT,
    StableForm,
    Work,
    _reversed,
)
from uncertis.numerics.spectral import _matrices as mx

Rows = Sequence[Sequence[Any]]
Vector = Sequence[float]

# A sum of ``n`` products is taken to have an error of this number times ``n 2^-53``
# times the sum of the absolute values. Three would do for complex numbers; the rest
# stands for steps that follow each other.
CHANGES = 8.0


class Motion:
    """How far the states of a stable system can move, and what rounding changes.

    The system is ``x' = F x + G u`` with ``y = C x`` and ``F = D Q T Q* D^(-1)``. For
    every state ``z_k`` of the triangular form there is a bound of its response at all
    frequencies. With these bounds the effect of a small change of every entry of ``F``
    is known. It is small for the large entries of fast states, because they hardly
    move.

    Attributes:
        form: The triangular form.
        unit: The relative error of a sum of products.
        states: Bounds of ``|z_k|`` for all inputs of unit size.
        outputs: Bounds of ``|y|`` if a unit input acts on ``z_k`` alone.
        deviations: The standard deviation of every ``z_k`` under white noise.
        weights: The same for the system with inputs and outputs exchanged.

    References:
        [EQ-MATEQ-LYAP-002], [REF-ANTOULAS-2005], [REF-HIGHAM-2002]. No other equation
        is evaluated.

    """

    @_equation("EQ-MATEQ-LYAP-002")
    @_source("REF-ANTOULAS-2005", where=None, relation="background")
    def __init__(self, form: StableForm, inputs: Rows, outputs: Rows) -> None:
        """Compute the bounds.

        Args:
            form: The triangular form of the system.
            inputs: The matrix ``B`` with ``G = M^(-1) B``.
            outputs: The matrix ``C``.

        References:
            [EQ-MATEQ-LYAP-002], [REF-ANTOULAS-2005]. No other equation is evaluated.

        """
        self.form, self.unit = form, CHANGES * form.size * UNIT
        t, q = form.triangular, form.unitary
        turned, into = _reversed(t), form.entered(inputs)
        self._ahead, self._back = _Triangle(t, turned), _Triangle(turned, t)
        self.states, reach, self._reach = self._ahead.driven(into)
        self.outputs, seen, self._seen = self._heard(outputs)
        self.deviations, self.weights = _roots(reach), _roots(seen)
        self._inputs = [*map(mx.length, into)]
        # What the triangular form does not reproduce of the matrix, and how far its
        # coordinates are from orthogonal ones.
        rest = mx.combined(mx.product(form.balanced, q), mx.product(q, t), -1.0)
        gap = mx.combined(mx.product(mx.adjoint(q), q), mx.unit(form.size), -1.0)
        self._sizes = tuple(
            [[abs(v) for v in row] for row in rows]
            for rows in (form.balanced, q, t, rest, gap)
        )

    @_equation("EQ-MATEQ-LYAP-002")
    def _heard(self, outputs: Rows) -> tuple[Vector, Work, Work]:
        """Return the bounds and the Gramians for the system seen from its outputs.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        found = self._back.driven(self.form.watched(outputs)[::-1])
        seen, twice = ([row[::-1] for row in rows[::-1]] for rows in found[1:])
        return found[0][::-1], seen, twice

    @property
    @_equation("EQ-MATEQ-LYAP-002")
    def lost(self) -> tuple[float, bool]:
        """Return a bound of what rounding changes in ``C (i w - F)^(-1) G``.

        The second result tells whether the errors are too small to make the system
        unstable. If not, the first one is only the part of first order.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        states, safe = self.shaken(self.states)
        found = _pairing(self.outputs, self.errors(states))
        return found + _pairing(self.outputs, self.turned(self._inputs)), safe

    @_equation("EQ-MATEQ-LYAP-002")
    def blurred(self, outputs: Rows) -> tuple[Vector, bool]:
        """Return bounds of what rounding changes in the deviations of some outputs.

        The outputs may have different units.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        units, states = self.form.units, self.outside(self.deviations)
        # The rounding errors of the sums over all states.
        lost = [
            self.unit * _pairing(map(abs, row), map(mul, units, states))
            for row in outputs
        ]
        watched = [*zip(*self.form.watched(outputs), strict=True)]
        sizes = [_pairing(map(abs, row), self.deviations) for row in watched]
        used = [
            [v / s for v in row] for row, s in zip(outputs, sizes, strict=True) if s
        ]
        if not used:
            return lost, True
        bounds, weights = self._heard(used)[:2]
        moved, safe = self.shaken(self.deviations)
        share = _pairing(bounds, self.errors(moved))
        share += _pairing(_roots(weights), self.turned(self._inputs))
        return [share * s + v for s, v in zip(sizes, lost, strict=True)], safe

    @_equation("EQ-MATEQ-LYAP-002")
    @_source("REF-HIGHAM-2002", where=None, relation="background")
    def errors(self, z: Vector) -> Vector:
        """Return bounds of ``|E z|`` for the rounding errors ``E`` and given ``|z|``.

        References:
            [EQ-MATEQ-LYAP-002], [REF-HIGHAM-2002]. No other equation is evaluated.

        """
        f, q, t, rest = self._sizes[:4]
        parts = _image(f, _image(q, z)), _image(q, _image(t, z))
        lost = [
            r + self.unit * (a + b)
            for r, a, b in zip(_image(rest, z), *parts, strict=True)
        ]
        return _image(zip(*q, strict=True), lost)

    @_equation("EQ-MATEQ-LYAP-002")
    def turned(self, z: Vector) -> Vector:
        """Return bounds of the errors of ``z = Q^(-1) x`` if it is taken for ``Q* x``.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        q, gap = self._sizes[1], self._sizes[4]
        rough = _image(zip(*q, strict=True), _image(q, z))
        pairs = zip(_image(gap, z), rough, strict=True)
        return [a + self.unit * b for a, b in pairs]

    @_equation("EQ-MATEQ-LYAP-002")
    def shaken(self, z: Vector) -> tuple[Vector, bool]:
        """Return bounds of ``|z|`` for the system with its rounding errors.

        The second result tells whether the errors are certainly too small to make the
        system unstable. If not, the given numbers are returned.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        return shaken(z, self.errors, self._ahead.pushed)

    @property
    @_equation("EQ-MATEQ-LYAP-002")
    def sizes(self) -> tuple[Vector, Vector]:
        """Return the bounds for the states ``x`` instead of ``z``.

        The first ones belong to inputs of unit size, the second ones to the outputs if
        a unit input acts on one of the states.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        units = self.form.units
        states = self._turned_back(self.states, self._reach, 1.0)
        outputs = self._turned_back(self.outputs, self._seen, 1.0)
        return (
            [*map(mul, states, units)],
            [v / u for v, u in zip(outputs, units, strict=True)],
        )

    @_equation("EQ-MATEQ-LYAP-002")
    def _turned_back(self, bounds: Vector, twice: Work, share: float) -> Vector:
        """Return bounds of ``|Q z|`` from those of ``|z|`` and from the matrix ``W``.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        q = self.form.unitary
        turned = zip(mx.product(q, twice), q, strict=True)
        limits = _limits([mx.inner(row, mirrored).real for row, mirrored in turned])
        return [
            min(a, share * b) for a, b in zip(self.outside(bounds), limits, strict=True)
        ]

    @_equation("EQ-MATEQ-LYAP-002")
    def outside(self, z: Vector) -> Vector:
        """Return bounds of ``|x|/D`` for the states ``x`` and given ``|z|``.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        return _image(self._sizes[1], z)

    @_equation("EQ-MATEQ-LYAP-002")
    def answer(self, pushes: Vector, careful: bool) -> Vector:
        """Return bounds of ``|x|`` for signals of these sizes on all states ``x``.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        units, q = self.form.units, self.form.unitary
        push = [v / u for v, u in zip(pushes, units, strict=True)]
        inside = _image(zip(*self._sizes[1], strict=True), push)
        found = self._ahead.pushed(inside, careful)
        if careful:
            rows = [[v * p for v in row] for row, p in zip(q, push, strict=True)]
            twice = self._ahead.gramians(mx.product(mx.adjoint(rows), rows))[1]
            found = self._turned_back(found, twice, math.sqrt(len(push)))
        else:
            found = self.outside(found)
        return [*map(mul, found, units)]


@_equation("EQ-MATEQ-LYAP-002")
def shaken(
    z: Vector,
    errors: Callable[[Vector], Vector],
    answer: Callable[[Vector, bool], Vector],
) -> tuple[Vector, bool]:
    """Return the bounds ``v = |z| + R E v`` of states that have errors.

    Args:
        z: Bounds of the states without errors.
        errors: Returns bounds of ``|E v|`` for given ``|v|``.
        answer: Returns bounds of ``|R u|`` for given ``|u|``, where ``R`` is the
            response of the states to each other. With the second argument it takes care
            of states that depend on each other strongly.

    Returns:
        The bounds, and whether the errors are certainly too small to make the system
        unstable. If not, ``z`` is returned.

    References:
        [EQ-MATEQ-LYAP-002]. ``R E v <= share v`` for ``v = R E |z|``.

    """
    share, first = math.inf, z
    for careful in (False, True):
        first = answer(errors(z), careful)
        second = answer(errors(first), careful)
        pairs = [(a, b) for a, b in zip(first, second, strict=True) if b != 0.0]
        share = max((b / a if a else math.inf for a, b in pairs), default=0.0)
        if share <= 2.0**-10 and max(first) < math.inf:
            break
    if not share < 1.0:
        return z, False
    return [a + b / (1.0 - share) for a, b in zip(z, first, strict=True)], True


class _Triangle:
    """The response of the states of ``z' = T z + v`` for a triangular matrix.

    References:
        [EQ-MATEQ-LYAP-002], [REF-ANTOULAS-2005]. No other equation is evaluated.

    """

    @_equation("EQ-MATEQ-LYAP-002")
    def __init__(self, t: Work, turned: Work) -> None:
        """Store ``T`` and ``-J T* J`` with the reversal ``J`` of the order.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        self._t, self._turned = t, [[-v for v in row] for row in turned]
        self._after = [[abs(v) for v in row[k + 1 :]] for k, row in enumerate(t)]
        self._rates = [-row[k].real for k, row in enumerate(t)]

    @_equation("EQ-MATEQ-LYAP-002")
    def gramians(self, square: Work) -> tuple[Work, Work]:
        """Return ``P`` and ``W`` with ``T P + P T* + H = 0``, ``T W + W T* + P = 0``.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        found = []
        for _ in range(2):
            goal = [[-v for v in row[::-1]] for row in square]
            rows = triangular_sylvester(self._t, self._turned, goal)
            square = [row[::-1] for row in rows]
            found.append(square)
        return found[0], found[1]

    @_equation("EQ-MATEQ-LYAP-002")
    @_source("REF-ANTOULAS-2005", where=None, relation="background")
    def driven(self, block: Work) -> tuple[Vector, Work, Work]:
        """Return bounds of ``|z_k|`` for inputs of unit size, and both Gramians.

        Args:
            block: The matrix of the inputs, one row per state.

        References:
            [EQ-MATEQ-LYAP-002], [REF-ANTOULAS-2005]. No other equation is evaluated.

        """
        reach, twice = self.gramians(mx.product(block, mx.adjoint(block)))
        limits = _limits(_diagonal(twice))
        return self._chain([*map(mx.length, block)], limits), reach, twice

    @_equation("EQ-MATEQ-LYAP-002")
    def pushed(self, sizes: Vector, careful: bool) -> Vector:
        """Return bounds of ``|z_k|`` for signals of these sizes on all states.

        The signals may have any phases. Without care only the triangular equations are
        used, which is enough if the states hardly depend on each other.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        n = len(sizes)
        if not careful:
            return self._chain(sizes, [math.inf] * n)
        square = mx.unit(n)
        for k, v in enumerate(sizes):
            square[k][k] = complex(v * v)
        limits = _limits(_diagonal(self.gramians(square)[1]))
        return self._chain(sizes, [math.sqrt(n) * v for v in limits])

    @_equation("EQ-MATEQ-LYAP-002")
    def _chain(self, sizes: Vector, limits: Vector) -> Vector:
        """Return ``(v_k + sum_(j > k) |t_kj| r_j)/|Re t_kk|``, but not above limits.

        References:
            [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        n = len(sizes)
        found = [0.0] * n
        for k in range(n - 1, -1, -1):
            push = sizes[k] + _pairing(self._after[k], found[k + 1 :])
            # After an overflow this is infinite or no number at all.
            value = push / self._rates[k] if push < math.inf else math.inf
            found[k] = min(value, limits[k])
        return found


@_equation("EQ-MATEQ-LYAP-002")
def _diagonal(square: Work) -> Vector:
    """Return the diagonal of a matrix without its imaginary rounding errors.

    References:
        [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

    """
    return [row[k].real for k, row in enumerate(square)]


@_equation("EQ-MATEQ-LYAP-002")
def _roots(square: Work) -> Vector:
    """Return the roots of the diagonal of a matrix without negative eigenvalues.

    References:
        [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

    """
    return [math.sqrt(max(v, 0.0)) for v in _diagonal(square)]


@_equation("EQ-MATEQ-LYAP-002")
@_source("REF-ANTOULAS-2005", where=None, relation="background")
def _limits(squares: Vector) -> Vector:
    """Return bounds of the responses of all states from the diagonal of ``W``.

    A response is at most twice the sum of its singular values of Hankel, and the
    squares of these have the sum ``W_kk``.

    References:
        [EQ-MATEQ-LYAP-002], [REF-ANTOULAS-2005]. No other equation is evaluated.

    """
    return [2.0 * math.sqrt(len(squares) * max(v, 0.0)) for v in squares]


@_equation("EQ-MATEQ-LYAP-002")
def _pairing(a: Iterable[float], b: Iterable[float]) -> float:
    """Return the sum of products.

    References:
        [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

    """
    return float(sum(map(mul, a, b)))


@_equation("EQ-MATEQ-LYAP-002")
def _image(rows: Iterable[Iterable[float]], v: Vector) -> list[float]:
    """Return the matrix times a vector.

    References:
        [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

    """
    return [sum(map(mul, row, v)) for row in rows]
