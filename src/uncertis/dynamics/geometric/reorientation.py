"""Turning a body without a torque, by moving its parts.

A cat that falls on its back lands on its feet, although nothing outside of it can turn
it. A satellite can do the same with its booms. The parts are moved around a closed path
in the space of the joints. At the end every part is where it was, the angular momentum
was zero all the time, and still the whole body has another attitude
([EQ-GEO-TURN-001]).

The angle does not depend on how fast the path is traversed. It is a round trip in the
sense of geometry: for small paths it is the enclosed area times a curvature
([EQ-GEO-TURN-002]). So the path for a wanted turn can be computed
([EQ-GEO-TURN-003]).

Main entry points:
    ``BodyPart``, ``JointedBody``: masses, inertias and joints.
    ``JointedBody.attitude_after``: the turn after a path of the joints.
    ``JointedBody.plan_turn``: a closed path of the joints for a wanted turn.

Assumptions:
    No forces and torques from outside, and no angular momentum at the start. Positions
    and attitudes of the parts are functions of the joints, written with operators and
    :class:`~uncertis.numerics.admath`.

Common pitfalls:
    - Attitudes are those of the base, the frame in which positions are given. The
      center of mass stays at rest, not the origin of the base.
    - With one joint every closed path goes back the way it came, and nothing turns.
    - A plan is the smallest ellipse nearby. Another one may be smaller still.

Guide: docs/foundations/round-trips.md

References:
    [EQ-GEO-TURN-001], [EQ-GEO-TURN-002], [EQ-GEO-TURN-003], [REF-MONTGOMERY-1990].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import add, mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.dynamics.geometric.lie_groups import (
    magnus_propagator,
    rotation_exponential,
    rotation_logarithm,
)
from uncertis.numerics import admath
from uncertis.numerics.autodiff.differentiated import Differentiated
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.linalg import cholesky_of_covariance, lu_solve
from uncertis.numerics.ode.taylor_series import TaylorFlow

__all__ = ["BodyPart", "JointedBody", "TurningPlan"]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
Path = Callable[[Any], Sequence[Any]]

_IDENTITY: Matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


@_equation("EQ-GEO-TURN-001")
def _cross(a: Sequence[Any], b: Sequence[Any]) -> list[Any]:
    """Return a vector product.

    References:
        [EQ-GEO-TURN-001].

    """
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


@_equation("EQ-GEO-TURN-001")
def _times(a: Sequence[Sequence[Any]], b: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """Return a product of two matrices with three columns and rows.

    References:
        [EQ-GEO-TURN-001].

    """
    return [
        [admath.fsum([a[i][k] * b[k][j] for k in range(3)]) for j in range(3)]
        for i in range(3)
    ]


@_equation("EQ-GEO-TURN-001")
def _solved(matrix: Sequence[Sequence[Any]], right: Sequence[Any]) -> list[Any]:
    """Return the solution of three equations by the rule of Cramer.

    References:
        [EQ-GEO-TURN-001].

    """
    rows = [_cross(matrix[(i + 1) % 3], matrix[(i + 2) % 3]) for i in range(3)]
    size = admath.fsum([a * b for a, b in zip(matrix[0], rows[0], strict=True)])
    return [
        admath.fsum([rows[i][k] * right[i] for i in range(3)]) / size for k in range(3)
    ]


@dataclass(frozen=True, slots=True)
class BodyPart:
    """One rigid part of a jointed body.

    Attributes:
        mass: Mass.
        inertia: Matrix of inertia about the center of the part, in its own axes.
        position: Center of the part as a function of the joints, or fixed numbers.
        attitude: Rotation from the axes of the part to those of the base as a function
            of the joints, or ``None`` if they are parallel.

    References:
        [EQ-GEO-TURN-001].

    """

    mass: float
    inertia: Sequence[Sequence[float]]
    position: Callable[[Sequence[Any]], Sequence[Any]] | Sequence[float]
    attitude: Callable[[Sequence[Any]], Sequence[Sequence[Any]]] | None = None


@dataclass(frozen=True, slots=True)
class TurningPlan:
    """A closed path of the joints that turns the whole body.

    Attributes:
        path: Joints as a function of the time.
        duration: Time for all loops.
        loops: Number of times the same loop is traversed.
        attitude: Attitude of the base at the end, relative to its start.
        reach: Largest distance of every joint from its start.

    References:
        [EQ-GEO-TURN-003].

    """

    path: Path = field(repr=False)
    duration: float
    loops: int
    attitude: Matrix
    reach: Vector


class JointedBody:
    """A body in free fall whose parts are moved by joints.

    Args:
        parts: The parts; the base itself is one of them.
        joints: Number of joints.

    Raises:
        ValueError: If a mass or an inertia is not positive.

    References:
        [EQ-GEO-TURN-001], [REF-MONTGOMERY-1990].

    """

    __slots__ = ("_bends", "_places", "_rates", "_slopes", "joints", "parts")

    @_equation("EQ-GEO-TURN-001")
    def __init__(self, parts: Sequence[BodyPart], joints: int) -> None:
        """Record the positions and attitudes.

        References:
            [EQ-GEO-TURN-001]. No equation is evaluated.

        """
        self.joints = integer_at_least(joints, "joints")
        checked = []
        for part in parts:
            rows = tuple(tuple(map(float, row)) for row in part.inertia)
            finite_entries(rows, "an inertia")
            try:
                cholesky_of_covariance(rows, tolerance=1e-12)
            except ValueError:
                raise ValueError("an inertia must be positive definite") from None
            mass = positive_real(part.mass, "a mass")
            checked.append(BodyPart(mass, rows, part.position, part.attitude))
        if not checked:
            raise ValueError("a body needs at least one part")
        self.parts = tuple(checked)

        @_equation("EQ-GEO-TURN-001")
        def places(q: Sequence[Any]) -> list[Any]:
            """Return positions and attitudes of all parts in one list.

            References:
                [EQ-GEO-TURN-001]. No equation is evaluated.

            """
            found: list[Any] = []
            for part in self.parts:
                at, turn = part.position, part.attitude
                found += Differentiated(at)(q) if callable(at) else at
                rows = _IDENTITY if turn is None else Differentiated(turn)(q)
                found += [v for row in rows for v in row]
            return found

        self._places = trace_program(places, self.joints)
        if len(self._places.outputs) != 12 * len(self.parts):
            raise ValueError("a part needs three coordinates and three axes")
        self._slopes = self._places.jacobian(range(self.joints))
        units = [
            [float(i == j) for j in range(self.joints)] for i in range(self.joints)
        ]

        @_equation("EQ-GEO-TURN-001")
        def rates(q: Sequence[Any]) -> list[Any]:
            """Return the rates of the base for unit rates of all joints in one list.

            References:
                [EQ-GEO-TURN-001].

            """
            inertia, momenta = self._parts_at(q, units)
            return [-v for h in momenta for v in _solved(inertia, h)]

        self._rates = trace_program(rates, self.joints)
        self._bends = self._rates.jacobian(range(self.joints))

    @_equation("EQ-GEO-TURN-001")
    @_source("REF-MONTGOMERY-1990", where=None, relation="background")
    def _parts_at(
        self, q: Sequence[Any], rates: Sequence[Sequence[Any]]
    ) -> tuple[list[list[Any]], list[list[Any]]]:
        """Return the inertia of the whole body and momenta for some joint rates.

        References:
            [EQ-GEO-TURN-001], [REF-MONTGOMERY-1990].

        """
        flat, more = self._places.evaluate(list(q)), self._slopes.evaluate(list(q))
        width, whole = self.joints, math.fsum(part.mass for part in self.parts)
        shares = [part.mass / whole for part in self.parts]
        moved = [
            [
                admath.fsum([more[p * width + j] * rate[j] for j in range(width)])
                for p in range(len(flat))
            ]
            for rate in rates
        ]

        @_equation("EQ-GEO-TURN-001")
        def centered(values: Sequence[Any]) -> list[list[Any]]:
            """Return positions or their rates relative to the center of mass.

            References:
                [EQ-GEO-TURN-001].

            """
            rows = [values[12 * i : 12 * i + 3] for i in range(len(shares))]
            center = [
                admath.fsum([s * row[k] for s, row in zip(shares, rows, strict=True)])
                for k in range(3)
            ]
            return [[row[k] - center[k] for k in range(3)] for row in rows]

        spots, speeds = centered(flat), [centered(m) for m in moved]
        inertia: list[list[list[Any]]] = [[[] for _ in range(3)] for _ in range(3)]
        momenta: list[list[list[Any]]] = [[[] for _ in range(3)] for _ in rates]
        for i, part in enumerate(self.parts):
            r = [flat[12 * i + 3 + 3 * k : 12 * i + 6 + 3 * k] for k in range(3)]
            turned = [[r[b][a] for b in range(3)] for a in range(3)]
            own = _times(_times(r, part.inertia), turned)
            s = spots[i]
            square = admath.fsum([v * v for v in s])
            for a in range(3):
                for b in range(3):
                    inertia[a][b] += [own[a][b], -part.mass * s[a] * s[b]]
                inertia[a][a].append(part.mass * square)
            for k, rate in enumerate(moved):
                d = [rate[12 * i + 3 + 3 * m : 12 * i + 6 + 3 * m] for m in range(3)]
                # The rate of the attitude is R' R^T, a skew matrix in base axes.
                spin = _times(d, turned)
                omega = [
                    0.5 * (spin[2][1] - spin[1][2]),
                    0.5 * (spin[0][2] - spin[2][0]),
                    0.5 * (spin[1][0] - spin[0][1]),
                ]
                path = _cross(s, speeds[k][i])
                for a in range(3):
                    momenta[k][a] += [own[a][b] * omega[b] for b in range(3)]
                    momenta[k][a].append(part.mass * path[a])
        return (
            [[admath.fsum(v) for v in row] for row in inertia],
            [[admath.fsum(v) for v in row] for row in momenta],
        )

    @_equation("EQ-GEO-TURN-001")
    def base_rates(self, joints: Sequence[float]) -> Matrix:
        """Return the turning rate of the base for unit rates of every joint.

        Column ``j`` is the rate of the base in its own axes while the joint ``j`` moves
        with the rate one and the angular momentum is zero.

        References:
            [EQ-GEO-TURN-001].

        """
        flat = [float(v) for v in self._rates.evaluate(list(self._checked(joints)))]
        columns = [flat[3 * j : 3 * j + 3] for j in range(self.joints)]
        return tuple(zip(*columns, strict=True))

    @_equation("EQ-GEO-TURN-001")
    def _checked(self, joints: Sequence[float]) -> Vector:
        """Return the joints as finite numbers.

        References:
            [EQ-GEO-TURN-001]. No equation is evaluated.

        """
        q = tuple(map(float, joints))
        finite_entries(q, "the joints")
        if len(q) != self.joints:
            raise ValueError("one number is needed for every joint")
        return q

    @_equation("EQ-GEO-TURN-002")
    @_source("REF-MONTGOMERY-1990", where=None, relation="background")
    def turn_per_area(self, joints: Sequence[float]) -> dict[tuple[int, int], Vector]:
        """Return the turn of the base per area of a small loop of two joints.

        For the loop from the joint ``i`` to the joint ``j`` and back the base turns by
        the area of the loop times the vector for ``(i, j)``.

        References:
            [EQ-GEO-TURN-002], [REF-MONTGOMERY-1990].

        """
        q, count = list(self._checked(joints)), self.joints
        flat = [float(v) for v in self._rates.evaluate(q)]
        slopes = [float(v) for v in self._bends.evaluate(q)]
        found = {}
        for i, j in itertools.combinations(range(count), 2):
            product = _cross(flat[3 * i : 3 * i + 3], flat[3 * j : 3 * j + 3])
            found[i, j] = tuple(
                math.fsum(
                    (
                        slopes[(3 * j + k) * count + i],
                        -slopes[(3 * i + k) * count + j],
                        product[k],
                    )
                )
                for k in range(3)
            )
        return found

    @_equation("EQ-GEO-TURN-001")
    @_source("REF-MONTGOMERY-1990", where=None, relation="background")
    def attitude_after(
        self, path: Path, duration: float, *, start: float = 0.0
    ) -> Matrix:
        """Return the attitude of the base after a path of the joints.

        The matrix turns vectors in base axes at the end into the axes that the base had
        at the start.

        Args:
            path: Joints as a function of the time, written with operators and
                ``admath``. The speed has no influence on the result.
            duration: Time of the motion.
            start: Time at the start.

        Raises:
            ValueError: If the path has another number of joints.

        Equation:
            [EQ-GEO-TURN-001].

        References:
            [EQ-GEO-TURN-001], [REF-MONTGOMERY-1990].

        """
        motion = trace_program(lambda t: list(path(t[0])), 1)
        if len(motion.outputs) != self.joints:
            raise ValueError("the path needs one value for every joint")
        speeds = motion.jacobian([0])

        @_equation("EQ-GEO-TURN-001")
        def rhs(t: Any, w: Sequence[Any]) -> list[Any]:
            """Return the rate of a vector that stays fixed outside, in base axes.

            References:
                [EQ-GEO-TURN-001].

            """
            inertia, (momentum,) = self._parts_at(
                motion.evaluate([t]), [speeds.evaluate([t])]
            )
            return _cross(w, [-v for v in _solved(inertia, momentum)])

        found = TaylorFlow(rhs, 3).integrate(
            [0.0] * 3, float(duration), start=start, tangents=_IDENTITY, dense=False
        )
        rows = found.derivative or ()
        return tuple(tuple(rows[i][j] for i in range(3)) for j in range(3))

    @_equation("EQ-GEO-TURN-003")
    @_source("REF-MONTGOMERY-1990", where=None, relation="background")
    def plan_turn(
        self,
        joints: Sequence[float],
        turn: Sequence[float],
        *,
        loops: int = 1,
        tolerance: float = 1e-10,
    ) -> TurningPlan:
        """Return a closed path of the joints that turns the base by a wanted vector.

        The path is an ellipse in the space of the joints that is traversed several
        times. The first guess has the area that follows from the curvature. Then the
        ellipse is changed until it has the wanted turn and no smaller one nearby has.

        Args:
            joints: Joints at the start and the end.
            turn: Wanted rotation as axis times angle, in base axes.
            loops: Number of loops. More loops need smaller motions of the joints.
            tolerance: Allowed error of the attitude.

        Raises:
            ArithmeticError: If no loop of this kind is found. More loops or more joints
                may help: an ellipse of two joints turns mainly about one axis.
            ValueError: If the body has only one joint.

        Equation:
            [EQ-GEO-TURN-003].

        References:
            [EQ-GEO-TURN-003], [REF-MONTGOMERY-1990].

        """
        q = self._checked(joints)
        count = integer_at_least(loops, "loops")
        allowed = positive_real(tolerance, "the tolerance") / count
        goal = [float(v) / count for v in turn]
        finite_entries(goal, "the turn")
        if len(goal) != 3:
            raise ValueError("a turn has three components")
        if not any(goal):
            return self._planned(q, [0.0] * (2 * self.joints), count)
        if self.joints < 2:
            raise ValueError("with one joint every loop goes back the way it came")
        plans: list[list[float]] = []
        for group in self._starts(q, goal):
            for start in group:
                found = self._approached(q, start, goal)
                if found:
                    found = self._refined(q, found, goal, allowed)
                if found:
                    plans.append(found)
            if plans:
                best = min(plans, key=lambda plan: math.hypot(*plan))
                return self._planned(q, best, count)
        raise ArithmeticError("no loop with this turn was found")

    @_equation("EQ-GEO-TURN-003")
    def _starts(self, joints: Vector, goal: Sequence[float]) -> list[list[list[float]]]:
        """Return two groups of ellipses to start from, each as one list of numbers.

        The first group follows from the curvature at the start of the loop. Where it
        does not help, larger loops in the planes of two joints may.

        References:
            [EQ-GEO-TURN-003].

        """
        fields, n = self.turn_per_area(joints), self.joints
        one, two = _ellipse(self._least_areas(fields, goal), list(fields), n)
        first = []
        for _ in range(4 if any(one) else 0):
            first.append([*one, *two])
            one, two = two, tuple(-v for v in one)
        second = []
        for i, j in itertools.permutations(range(n), 2):
            start = [0.0] * (2 * n)
            start[i] = start[n + j] = 0.5
            second.append(start)
        return [first, second[:12]]

    @_equation("EQ-GEO-TURN-003")
    def _approached(
        self, joints: Vector, start: Sequence[float], goal: Sequence[float]
    ) -> list[float]:
        """Return an ellipse that nearly has a turn, or nothing.

        The turn is approached in parts. For small loops it grows with the area, that is
        with the square of the size.

        References:
            [EQ-GEO-TURN-003].

        """
        share, stride, found = 0.0, 1.0, list(start)
        while share < 1.0:
            part = min(share + stride, 1.0)
            grown = math.sqrt(part / share) if share > 0.0 else math.sqrt(part)
            wanted = rotation_exponential([part * v for v in goal])
            trial = [grown * v for v in found]
            for _ in range(6):
                off, slope = self._missed(joints, trial, wanted)
                if math.hypot(*off) <= 0.02 * part * math.hypot(*goal):
                    share, stride, found = part, 2.0 * stride, trial
                    break
                step, room = _least_change(slope, off), 0.5 * math.hypot(*trial)
                if not any(step):
                    return []
                size = min(1.0, room / math.hypot(*step))
                trial = [a + size * b for a, b in zip(trial, step, strict=True)]
            else:
                stride *= 0.5
                if stride < 0.03:
                    return []
        return found

    @_equation("EQ-GEO-TURN-003")
    def _refined(
        self,
        joints: Vector,
        start: Sequence[float],
        goal: Sequence[float],
        tolerance: float,
    ) -> list[float]:
        """Return the smallest ellipse near a start that has a turn exactly.

        Nothing is returned if the tolerance is not reached.

        References:
            [EQ-GEO-TURN-003].

        """
        wanted, n, share = rotation_exponential(goal), self.joints, 0.5
        near = 0.05 * math.hypot(*goal)
        found = list(start)
        off, slope = self._missed(joints, found, wanted)
        size = _restored(found, slope, off)
        for _ in range(60):
            # The part of the ellipse that does not contribute to the turn.
            turning = [math.fsum(map(mul, row, found)) for row in slope]
            needed = _least_change(slope, turning)
            waste = [a - b for a, b in zip(found, needed, strict=True)]
            if math.hypot(*waste) <= 1e-3 * math.hypot(*found) or share < 1e-3:
                break
            back = _least_change(slope, off)
            trial = [
                a - share * b + c for a, b, c in zip(found, waste, back, strict=True)
            ]
            fresh, bend = self._missed(joints, trial, wanted)
            now = _restored(trial, bend, fresh)
            if now < size and math.hypot(*fresh) <= near:
                found, off, slope, size = trial, fresh, bend, now
                share = min(1.5 * share, 1.0)
            else:
                share /= 3.0
        # The last corrections use the accurate solution of the motion.
        before = math.inf
        while True:
            attitude = self.attitude_after(
                _loop(joints, found[:n], found[n:]), math.tau
            )
            off = _between(attitude, wanted)
            error = math.hypot(*off)
            if error <= tolerance:
                return found
            if not error < 0.5 * before:
                return []
            before = error
            found = list(map(add, found, _least_change(slope, off)))

    @_equation("EQ-GEO-TURN-002")
    @_equation("EQ-GEO-TURN-003")
    def _missed(
        self, joints: Vector, ellipse: Sequence[float], wanted: Matrix
    ) -> tuple[list[float], list[list[float]]]:
        """Return the turn that is left after one loop, and how the turn changes.

        The derivative with respect to the loop is the integral of the curvature over
        the area between two neighbouring loops.

        References:
            [EQ-GEO-TURN-002], [EQ-GEO-TURN-003].

        """
        n, steps = self.joints, 24
        one, two, h = ellipse[:n], ellipse[n:], math.tau / steps

        @_equation("EQ-GEO-TURN-003")
        def moving(t: float) -> tuple[list[float], list[float]]:
            """Return the joints and their rates.

            References:
                [EQ-GEO-TURN-003].

            """
            s, c = math.sin(t), math.cos(t)
            return (
                [
                    q + a * s + b * (1.0 - c)
                    for q, a, b in zip(joints, one, two, strict=True)
                ],
                [a * c + b * s for a, b in zip(one, two, strict=True)],
            )

        @_equation("EQ-GEO-TURN-001")
        def spin(t: float) -> Matrix:
            """Return the matrix that carries fixed vectors in base axes.

            References:
                [EQ-GEO-TURN-001].

            """
            q, speed = moving(t)
            flat = self._rates.evaluate(q)
            x, y, z = (
                math.fsum(flat[3 * j + k] * speed[j] for j in range(n))
                for k in range(3)
            )
            return ((0.0, z, -y), (-z, 0.0, x), (y, -x, 0.0))

        turned: Sequence[Sequence[float]] = _IDENTITY
        rows = [[0.0] * (2 * n) for _ in range(3)]
        for step in range(steps + 1):
            t = step * h
            weight = h / 3.0 * (1.0 if step in {0, steps} else 2.0 + 2.0 * (step % 2))
            q, speed = moving(t)
            across = [[0.0] * 3 for _ in range(n)]
            for (i, j), bend in self.turn_per_area(q).items():
                for k in range(3):
                    across[i][k] += bend[k] * speed[j]
                    across[j][k] -= bend[k] * speed[i]
            for j, vector in enumerate(across):
                # The rows of this matrix are the base axes at the time ``t``.
                outside = [
                    math.fsum(turned[i][k] * vector[i] for i in range(3))
                    for k in range(3)
                ]
                for k in range(3):
                    rows[k][j] += weight * math.sin(t) * outside[k]
                    rows[k][n + j] += weight * (1.0 - math.cos(t)) * outside[k]
            if step < steps:
                turned = _times(magnus_propagator(spin, t, t + h, steps=1), turned)
        attitude = tuple(zip(*turned, strict=True))
        return _between(attitude, wanted), rows

    @_equation("EQ-GEO-TURN-003")
    def _planned(
        self, joints: Vector, ellipse: Sequence[float], loops: int
    ) -> TurningPlan:
        """Return the plan for some loops along an ellipse.

        References:
            [EQ-GEO-TURN-003].

        """
        one, two = tuple(ellipse[: self.joints]), tuple(ellipse[self.joints :])
        path, duration = _loop(joints, one, two), math.tau * loops
        reach = tuple(
            max(
                abs(a * math.sin(t) + b * (1.0 - math.cos(t)))
                for t in (0.01 * math.pi * k for k in range(200))
            )
            for a, b in zip(one, two, strict=True)
        )
        total = self.attitude_after(path, duration)
        return TurningPlan(path, duration, loops, total, reach)

    @_equation("EQ-GEO-TURN-003")
    def _least_areas(
        self, fields: dict[tuple[int, int], Vector], goal: Sequence[float]
    ) -> list[float]:
        """Return the smallest areas of loops whose turns add up to a vector.

        References:
            [EQ-GEO-TURN-003].

        """
        rows = list(fields.values())
        square = [
            [math.fsum(f[i] * f[j] for f in rows) for j in range(3)] for i in range(3)
        ]
        # Directions in which nothing turns get no weight.
        shift = 1e-12 * max(square[i][i] for i in range(3)) + 1e-300
        weights = lu_solve(
            tuple(
                tuple(v + shift * (i == j) for j, v in enumerate(row))
                for i, row in enumerate(square)
            ),
            tuple(goal),
        )
        return [math.fsum(map(mul, f, weights)) for f in rows]


@_equation("EQ-GEO-TURN-003")
def _between(attitude: Matrix, wanted: Matrix) -> list[float]:
    """Return the turn that leads from one attitude to another, in outer axes.

    References:
        [EQ-GEO-TURN-003].

    """
    back = tuple(zip(*attitude, strict=True))
    return list(rotation_logarithm(_times(wanted, back)))


@_equation("EQ-GEO-TURN-003")
def _least_change(
    slope: Sequence[Sequence[float]], wanted: Sequence[float]
) -> list[float]:
    """Return the smallest change with a wanted effect of the first order.

    References:
        [EQ-GEO-TURN-003].

    """
    square = [[math.fsum(map(mul, p, q)) for q in slope] for p in slope]
    # Directions in which nothing turns get no weight.
    shift = 1e-10 * max(square[i][i] for i in range(3)) + 1e-300
    weights = lu_solve(
        tuple(
            tuple(v + shift * (i == j) for j, v in enumerate(row))
            for i, row in enumerate(square)
        ),
        tuple(wanted),
    )
    return [math.fsum(map(mul, column, weights)) for column in zip(*slope, strict=True)]


@_equation("EQ-GEO-TURN-003")
def _restored(
    ellipse: Sequence[float], slope: Sequence[Sequence[float]], off: Sequence[float]
) -> float:
    """Return the size of an ellipse after its turn is corrected to first order.

    References:
        [EQ-GEO-TURN-003].

    """
    return math.hypot(*map(add, ellipse, _least_change(slope, off)))


@_equation("EQ-GEO-TURN-003")
def _loop(start: Vector, one: Sequence[float], two: Sequence[float]) -> Path:
    """Return the ellipse ``q + a sin t + b (1 - cos t)``.

    References:
        [EQ-GEO-TURN-003].

    """
    return lambda t: [
        q + a * admath.sin(t) + b * (1.0 - admath.cos(t))
        for q, a, b in zip(start, one, two, strict=True)
    ]


@_equation("EQ-GEO-TURN-003")
def _ellipse(
    areas: Sequence[float], pairs: Sequence[tuple[int, int]], joints: int
) -> tuple[Vector, Vector]:
    """Return two orthogonal vectors whose ellipse has given areas in all planes.

    For more than three joints the areas need not belong to one ellipse; the nearest
    one is taken.

    References:
        [EQ-GEO-TURN-003].

    """
    table = [[0.0] * joints for _ in range(joints)]
    for (i, j), area in zip(pairs, areas, strict=True):
        table[i][j], table[j][i] = area / math.pi, -area / math.pi
    # A skew matrix a b' - b a' maps its plane to itself. Its largest column lies in it.
    column = max(range(joints), key=lambda j: math.hypot(*(row[j] for row in table)))
    first = [row[column] for row in table]
    size = math.hypot(*first)
    if size == 0.0:
        return (0.0,) * joints, (0.0,) * joints
    for _ in range(50):
        first = [v / size for v in first]
        second = [math.fsum(map(mul, row, first)) for row in table]
        strength = math.hypot(*second)
        first = [-math.fsum(map(mul, row, second)) for row in table]
        size = math.hypot(*first)
    first = [v / size for v in first]
    second = [math.fsum(map(mul, row, first)) for row in table]
    strength = math.hypot(*second)
    root = math.sqrt(strength)
    # table = a b' - b a' gives table a = -b |a|^2 for orthogonal a and b.
    return (
        tuple(root * v for v in first),
        tuple(-v / root for v in second),
    )
