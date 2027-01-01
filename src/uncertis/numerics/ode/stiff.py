"""Stiff differential equations, equations with constraints, events and derivatives.

A chemical reaction, a circuit or a thermal model has processes whose speeds differ by
many orders of magnitude. An explicit method follows the fastest one with tiny steps
long after it has died out. An implicit method of the family of Radau damps it at once
and takes steps that fit to the slow part ([EQ-ODE-RADAU-001]).

The same method solves ``M y' = f(t, y)`` with a singular matrix ``M``. Then some of the
equations are constraints without a derivative, like the balance at a node of a circuit
([EQ-ODE-DAE-001]).

Main entry points:
    ``integrate_stiff``: the solution with steps of its own choice, events and, for
        given parameters, the derivatives by them.
    ``consistent_start``: initial values that satisfy the constraints.
    ``StiffEvent``: something to look for, to stop at, or where the state jumps.

Assumptions:
    The right-hand side is smooth between events. The matrix ``M`` is constant.
    Constraints have the index one: they determine the unknowns without a derivative.

Common pitfalls:
    - The tolerance bounds the estimated error of every step. The error at the end is an
      estimate too, usually of the same size, and can be larger for unstable problems.
    - ``at`` between the ends of the steps is less accurate than the ends themselves.
      Give the times that matter as ``stops``.
    - Set ``absolute`` to the size below which an unknown does not matter. A tolerance
      of 1e-10 for concentrations of 1e-12 says nothing about them.
    - An event that appears and disappears within an eighth of a step is not seen.
      ``longest_step`` limits the steps.

Guide: docs/foundations/stiff-equations.md

References:
    [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-002], [EQ-ODE-RADAU-003], [EQ-ODE-RADAU-004],
    [EQ-ODE-DAE-001], [EQ-ODE-DAE-002], [REF-HAIRER-WANNER-1996],
    [REF-HAIRER-WANNER-1999].

"""

from __future__ import annotations

import bisect
import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    finite_real,
    integer_at_least,
    positive_real,
)
from uncertis.core.kernels import kernel_answers
from uncertis.numerics.autodiff.differentiated import Differentiated
from uncertis.numerics.autodiff.forward import jacobian as _dense_jacobian
from uncertis.numerics.autodiff.recording import RecordedFunction
from uncertis.numerics.ode._elimination import PivotedFactor
from uncertis.numerics.ode._implicit_system import ImplicitSystem, OutsideError, Rows
from uncertis.numerics.ode._radau import (
    NODES,
    Newton,
    Piece,
    rows_ahead,
    stage_derivatives,
)
from uncertis.numerics.ode._stiff_loop import StiffLoop, Told

__all__ = [
    "FoundEvent",
    "StiffEvent",
    "StiffSolution",
    "consistent_start",
    "integrate_stiff",
]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
_SAMPLES = 8


@dataclass(frozen=True, slots=True)
class StiffEvent:
    """A zero of a function along the solution.

    Attributes:
        function: Function of time and state, and of the parameters if there are some.
        direction: One for a rising zero, minus one for a falling one, zero for both.
        stop: Whether the integration ends there.
        change: Function with the same arguments that returns the state after a jump.

    References:
        [EQ-ODE-RADAU-003].

    """

    function: Callable[..., Any]
    direction: int = 0
    stop: bool = False
    change: Callable[..., Sequence[Any]] | None = None


@dataclass(frozen=True, slots=True)
class FoundEvent:
    """An event that happened.

    Attributes:
        number: Position of the event in the list that was given.
        time: Time of the event.
        state: State before a jump.
        after: State after it, the same without a jump.
        time_derivatives: Derivatives of the time by the parameters.

    References:
        [EQ-ODE-RADAU-003], [EQ-ODE-RADAU-004].

    """

    number: int
    time: float
    state: Vector
    after: Vector
    time_derivatives: Vector = ()


@dataclass(frozen=True, slots=True)
class StiffSolution:
    """The solution of a stiff equation.

    Attributes:
        times: Ends of the steps, the start first. At a jump a time appears twice.
        states: States at these times.
        derivatives: Derivatives of the states by the parameters at these times, a row
            for every unknown. Empty without parameters.
        events: The events in the order of their times.
        stopped: Whether an event ended the integration.
        rejected: Number of steps that were tried again with a smaller length.
        evaluations: Evaluations of the right-hand side, without those for its
            derivatives.
        jacobians: Evaluations of the derivative by the state.
        factorizations: Number of times the two matrices were factored.
        exact_jacobian: Whether the derivatives of the right-hand side were exact. With
            difference quotients the solution is the same, but there may be more
            iterations.

    References:
        [EQ-ODE-RADAU-001].

    """

    times: Vector
    states: Matrix
    derivatives: tuple[Matrix, ...]
    events: tuple[FoundEvent, ...]
    stopped: bool
    rejected: int
    evaluations: int
    jacobians: int
    factorizations: int
    exact_jacobian: bool
    _pieces: tuple[Piece, ...] = field(repr=False)

    @property
    @_equation("EQ-ODE-RADAU-001")
    def final(self) -> Vector:
        """Return the last state.

        References:
            [EQ-ODE-RADAU-001].

        """
        return self.states[-1]

    @_equation("EQ-ODE-RADAU-001")
    def _located(self, time: float) -> tuple[Piece, float]:
        """Return the step that contains a time, and the part of it.

        Raises:
            ValueError: If the time is outside of the solution.

        References:
            [EQ-ODE-RADAU-001]. No equation is evaluated.

        """
        first, last = self.times[0], self.times[-1]
        sign = 1.0 if last >= first else -1.0
        if not sign * first <= sign * time <= sign * last:
            raise ValueError(f"the solution runs from {first} to {last}")
        starts = [sign * p.time for p in self._pieces]
        piece = self._pieces[max(bisect.bisect_right(starts, sign * time) - 1, 0)]
        return piece, (time - piece.time) / piece.step

    @_equation("EQ-ODE-RADAU-001")
    def at(self, time: float) -> Vector:
        """Return the state at any time, from the polynomial of the step.

        Raises:
            ValueError: If the time is outside of the solution.

        References:
            [EQ-ODE-RADAU-001].

        """
        piece, x = self._located(finite_real(time, "the time"))
        return piece.at(x)

    @_equation("EQ-ODE-RADAU-004")
    def derivatives_at(self, time: float) -> Matrix:
        """Return the derivatives by the parameters at any time.

        Raises:
            ValueError: If the time is outside, or no parameters were given.

        References:
            [EQ-ODE-RADAU-004].

        """
        piece, x = self._located(finite_real(time, "the time"))
        if piece.tangents is None:
            raise ValueError("no parameters were given")
        a, b, c = piece.shares(x)
        return tuple(
            tuple(
                s + a * p + b * q + c * r
                for s, p, q, r in zip(row, *stages, strict=True)
            )
            for row, *stages in zip(piece.tangents, *piece.tangent_stages, strict=True)
        )


@_equation("EQ-ODE-RADAU-002")
def _thresholds(absolute: float | Sequence[float], size: int) -> Vector:
    """Return the absolute tolerance of every unknown.

    Raises:
        ValueError: If a tolerance is not positive or the number is wrong.

    References:
        [EQ-ODE-RADAU-002]. No equation is evaluated.

    """
    if isinstance(absolute, (int, float)):
        return (positive_real(absolute, "absolute"),) * size
    found = tuple(positive_real(v, "absolute") for v in absolute)
    if len(found) != size:
        raise ValueError("absolute needs one tolerance for every unknown")
    return found


@_equation("EQ-ODE-DAE-002")
@_source("REF-HAIRER-WANNER-1996", where="Section VI.1", relation="background")
@_scientific_method(
    "uncertis.consistent_start", operation="numerics.ode.consistent_start"
)
def consistent_start(
    rhs: Callable[..., Sequence[Any]],
    guess: Sequence[float],
    mass: Sequence[Any],
    *,
    time: float = 0.0,
    parameters: Sequence[float] | None = None,
) -> Vector:
    """Return initial values that satisfy the constraints.

    Only the unknowns without a derivative are changed, by the method of Newton. A step
    is shortened until the next one would be smaller. The accuracy is relative for every
    unknown, so its unit does not matter.

    Args:
        rhs: The right-hand side.
        guess: Initial values. Those with a derivative are kept.
        mass: The matrix in front of the derivative, or its diagonal.
        time: The initial time.
        parameters: Parameters of the right-hand side.

    Raises:
        ArithmeticError: If the iteration does not converge.
        ValueError: If the constraints have a higher index.

    Equation:
        [EQ-ODE-DAE-002].

    References:
        [EQ-ODE-DAE-002], [REF-HAIRER-WANNER-1996].

    """
    state = [float(v) for v in guess]
    finite_entries(state, "guess")
    finite_real(time, "time")
    system = ImplicitSystem(rhs, len(state), mass, parameters, None, [0.0] * len(state))
    if not system.left:
        return tuple(state)
    # From far away an exponential function lets the method come nearer by small steps.
    for _ in range(1000):
        try:
            rows, value = system.derivative(time, state), system.value(time, state)
        except OutsideError as error:
            raise ArithmeticError(
                "the right-hand side or its derivative has no value at the guess or on "
                f"the way to a solution: {error}"
            ) from error
        if system.satisfied(rows, state, value):
            return tuple(state)
        factor = system.constraint_factor(rows, time)
        change = system.correction(factor, value)
        # Every unknown is measured by itself, so units do not matter.
        scales = [
            max(abs(y), abs(c)) or 1.0 for y, c in zip(state, change, strict=True)
        ]
        size = _largest(change, scales)
        share = 1.0
        while True:
            moved = [y + share * c for y, c in zip(state, change, strict=True)]
            try:
                rest = system.correction(factor, system.value(time, moved))
                left = _largest(rest, scales)
            except OutsideError:
                left = math.inf
            if left <= (1.0 - 0.5 * share) * size:
                break
            if share == 1.0 and size <= 1e-6:
                # So close to the solution only rounding errors stop the method.
                return tuple(moved if left < size else state)
            share *= 0.5
            if share < 1e-30:
                raise ArithmeticError(
                    "no values were found that satisfy the constraints"
                )
        state = moved
        if left <= 1e-16:
            return tuple(state)
    raise ArithmeticError("no values were found that satisfy the constraints")


@_equation("EQ-ODE-DAE-002")
def _largest(change: Sequence[float], scales: Sequence[float]) -> float:
    """Return the largest change in units of the unknowns.

    References:
        [EQ-ODE-DAE-002].

    """
    return max(abs(c) / s for c, s in zip(change, scales, strict=True))


@dataclass(slots=True)
class _Place:
    """Where a running integration is.

    References:
        [EQ-ODE-RADAU-002]. No equation is evaluated.

    """

    time: float
    state: Vector
    value: list[float]
    rows: Rows
    tangents: Matrix | None
    parts: tuple[Rows, list[list[float]]] | None
    length: float
    current: bool = True
    refused: bool = False
    near: Piece | None = None
    before: tuple[float, float] | None = None


class _Walker:
    """The state of a running integration.

    References:
        [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-002].

    """

    @_equation("EQ-ODE-RADAU-002")
    def __init__(
        self,
        system: ImplicitSystem,
        thresholds: Vector,
        relative: float,
        events: Sequence[StiffEvent],
        tangent_scales: Vector,
    ) -> None:
        """Store the settings.

        References:
            [EQ-ODE-RADAU-002].

        """
        self.system, self.events = system, events
        #: The functions of the events and of their jumps for numbers with derivatives
        self.known_events = [
            [Differentiated(f) for f in (event.function, event.change) if f is not None]
            for event in events
        ]
        # The estimate has the order three and the method the order five. So the
        # estimate may be larger than the error that is wanted.
        self.relative = 0.01 * relative ** (2.0 / 3.0)
        ratio = self.relative / relative
        self.thresholds = tuple(ratio * v for v in thresholds)
        self.tangent_scales = tangent_scales
        limit = max(2.2e-15 / self.relative, min(0.03, math.sqrt(self.relative)))
        self.newton = Newton(system, limit)
        self.pieces: list[Piece] = []
        self.found: list[FoundEvent] = []
        self.rejected = 0
        self.fresh: Sequence[int] = ()
        self._recorded = isinstance(system.rhs, RecordedFunction)
        self._loop: StiffLoop | None = None

    @_equation("EQ-ODE-RADAU-002")
    def widths(self, *states: Sequence[float]) -> list[float]:
        """Return the allowed error of every unknown.

        References:
            [EQ-ODE-RADAU-002].

        """
        return [
            a + self.relative * max(map(abs, values))
            for a, *values in zip(self.thresholds, *states, strict=True)
        ]

    @_equation("EQ-ODE-RADAU-003")
    def signal(self, number: int, time: float, state: Sequence[float]) -> float:
        """Return the value of the function of an event.

        Raises:
            ValueError: If it is not finite.

        References:
            [EQ-ODE-RADAU-003]. No equation is evaluated.

        """
        given = self.system.parameters
        function = self.events[number].function
        raw = function(time, state) if given is None else function(time, state, given)
        return finite_real(float(raw), f"the function of event {number}")

    # -- derivatives by the parameters and in time -------------------------------

    @_equation("EQ-ODE-DAE-002")
    def slope(self, time: float, state: Vector, value: Sequence[float]) -> list[float]:
        """Return the derivative of the state by the time.

        With constraints it follows from their derivative by the time.

        References:
            [EQ-ODE-DAE-002].

        """
        system = self.system
        if system.plain:
            return list(value)
        if not system.left:
            return list(PivotedFactor(system.mass).solve(value))
        table = _dense_jacobian(
            lambda v: system.called(v[0], v[1:], system.parameters), (time, *state)
        )
        rows: list[dict[int, float]] = [dict(row) for row in system.mass]
        right = list(value)
        # Constraints replace combinations of rows that the mass makes zero.
        for u in system.left:
            place = max(range(system.size), key=lambda i, u=u: abs(u[i]))  # type: ignore[misc]
            line = [
                math.fsum(w * row[k] for w, row in zip(u, table, strict=True))
                for k in range(system.size + 1)
            ]
            rows[place] = {j: v for j, v in enumerate(line[1:]) if v != 0.0}
            right[place] = -line[0]
        return list(PivotedFactor(rows).solve(right))

    @_equation("EQ-ODE-DAE-002")
    def consistent_tangents(
        self, time: float, state: Vector, tangents: Sequence[Sequence[float]]
    ) -> tuple[Matrix, tuple[Rows, list[list[float]]]]:
        """Return derivatives by the parameters that agree with the constraints.

        References:
            [EQ-ODE-DAE-002].

        """
        system = self.system
        parts = system.both_derivatives(time, state)
        if not system.left:
            return tuple(map(tuple, tangents)), parts
        rows, own = parts
        factor = system.constraint_factor(rows, time)
        columns = []
        for q, column in enumerate(zip(*tangents, strict=True)):
            load = [
                math.fsum(v * column[j] for j, v in row.items()) + extra[q]
                for row, extra in zip(rows, own, strict=True)
            ]
            change = system.correction(factor, load)
            columns.append([a + b for a, b in zip(column, change, strict=True)])
        return tuple(zip(*columns, strict=True)), parts

    # -- one step ----------------------------------------------------------------

    @_equation("EQ-ODE-RADAU-001")
    def advanced(
        self, time: float, state: Vector, step: float, near: Piece | None, rows: Rows
    ) -> tuple[Vector, ...] | None:
        """Return the stages of a step of a given length with fresh matrices.

        References:
            [EQ-ODE-RADAU-001].

        """
        if not self.newton.prepare(rows, step):
            return None
        guess: list[Sequence[float]] = [[0.0] * len(state)] * 3
        if near is not None:
            ends = [near.at(step * c / near.step) for c in NODES]
            guess = [[a - y for a, y in zip(e, state, strict=True)] for e in ends]
        return self.newton.stages(time, state, guess, self.widths(state))

    @_equation("EQ-ODE-RADAU-003")
    def crossings(self, piece: Piece, fresh: Sequence[int]) -> list[tuple[float, int]]:
        """Return the events within a step by the polynomial of the step.

        Args:
            piece: The step.
            fresh: Events that have just happened at its begin.

        References:
            [EQ-ODE-RADAU-003].

        """
        parts = [k / _SAMPLES for k in range(_SAMPLES + 1)]
        states = [piece.at(x) for x in parts]
        hits = []
        for number, event in enumerate(self.events):
            values = [
                self.signal(number, piece.time + x * piece.step, y)
                for x, y in zip(parts, states, strict=True)
            ]
            old, last = values[0], 0
            if number in fresh:
                old = 0.0
            for k in range(1, _SAMPLES + 1):
                new = values[k]
                if old == 0.0:
                    old, last = new, k
                    continue
                if new == 0.0 or (new > 0.0) != (old > 0.0):
                    rising = old < 0.0
                    if event.direction == 0 or (event.direction > 0) == rising:
                        part = self._zero(number, piece, parts[last], parts[k])
                        hits.append((part, number))
                old, last = new, k
        return sorted(hits)

    @_equation("EQ-ODE-RADAU-003")
    def _zero(self, number: int, piece: Piece, low: float, high: float) -> float:
        """Return a zero of the function of an event on the polynomial of a step.

        References:
            [EQ-ODE-RADAU-003]. The interval is halved.

        """
        start = self.signal(number, piece.time + low * piece.step, piece.at(low))
        for _ in range(60):
            middle = 0.5 * (low + high)
            if middle in (low, high):
                break
            value = self.signal(
                number, piece.time + middle * piece.step, piece.at(middle)
            )
            if value != 0.0 and (value > 0.0) == (start > 0.0):
                low = middle
            else:
                high = middle
        return high

    @_equation("EQ-ODE-RADAU-003")
    def refined(
        self, number: int, piece: Piece, part: float, rows: Rows
    ) -> tuple[float, tuple[Vector, ...]]:
        """Return the length of a step that ends at an event, and its stages.

        The polynomial inside of a step is less accurate than its end. So the step is
        repeated with other lengths until the event lies at its end.

        Raises:
            ArithmeticError: If the length is not found.

        References:
            [EQ-ODE-RADAU-003].

        """
        nearby = max(part - 1e-3, 0.0), min(part + 1e-3, 1.0)
        values = [
            self.signal(number, piece.time + x * piece.step, piece.at(x))
            for x in nearby
        ]
        bend = (values[1] - values[0]) / (nearby[1] - nearby[0])
        here, before = part, None
        for _ in range(20):
            step = here * piece.step
            stages = self.advanced(piece.time, piece.state, step, piece, rows)
            if stages is None:
                break
            state = [y + z for y, z in zip(piece.state, stages[2], strict=True)]
            value = self.signal(number, piece.time + step, state)
            if before is not None and here != before[0] and value != before[1]:
                bend = (value - before[1]) / (here - before[0])
            move = value / bend if bend != 0.0 else 0.0
            if abs(move) <= 1e-14 + 4e-16 * abs(piece.time / piece.step):
                return step, stages
            before = here, value
            here -= max(-0.1, min(0.1, move))
            if here <= 0.0:
                here = 0.5 * before[0]
        raise ArithmeticError(
            f"the time of event {number} near {piece.time + part * piece.step:.9g} "
            "could not be determined"
        )

    # -- jumps -------------------------------------------------------------------

    @_equation("EQ-ODE-RADAU-004")
    def event_tangent(
        self, number: int, time: float, state: Vector, tangents: Matrix
    ) -> tuple[Vector, list[float]]:
        """Return the derivatives of the time of an event, and the slope of the state.

        Raises:
            ArithmeticError: If the solution only touches the event.

        References:
            [EQ-ODE-RADAU-004].

        """
        system, size = self.system, len(state)
        parameters = system.parameters or ()
        function = self.known_events[number][0]
        (row,) = _dense_jacobian(
            lambda v: [function(v[0], v[1 : size + 1], v[size + 1 :])],
            (time, *state, *parameters),
        )
        slope = self.slope(time, state, system.value(time, state))
        speed = row[0] + math.fsum(
            a * b for a, b in zip(row[1 : size + 1], slope, strict=True)
        )
        if speed == 0.0:
            raise ArithmeticError(f"the solution only touches event {number}")
        shifts = tuple(
            -(
                math.fsum(a * r[q] for a, r in zip(row[1:], tangents, strict=False))
                + row[size + 1 + q]
            )
            / speed
            for q in range(len(parameters))
        )
        return shifts, slope

    @_equation("EQ-ODE-RADAU-003")
    @_equation("EQ-ODE-RADAU-004")
    def jumped(
        self,
        number: int,
        time: float,
        state: Vector,
        tangents: Matrix | None,
        shifts: Vector,
        slope: Sequence[float],
    ) -> tuple[Vector, Matrix | None]:
        """Return the state and its derivatives after a jump.

        Raises:
            ValueError: If the new state has the wrong length or is not finite.

        References:
            [EQ-ODE-RADAU-003], [EQ-ODE-RADAU-004].

        """
        system, size = self.system, len(state)
        change = self.events[number].change
        if change is None:
            return state, tangents
        given = system.parameters
        raw = change(time, state) if given is None else change(time, state, given)
        after = tuple(float(v) for v in raw)
        finite_entries(after, "the state after a jump")
        if len(after) != size:
            raise ValueError(f"the state after a jump needs {size} values")
        after = self.settled(time, after, search=True)
        if tangents is None or given is None:
            return after, None
        known = self.known_events[number][1]
        rows = _dense_jacobian(
            lambda v: known(v[0], v[1 : size + 1], v[size + 1 :]),
            (time, *state, *given),
        )
        beyond = self.slope(time, after, system.value(time, after))
        found = []
        for row, end in zip(rows, beyond, strict=True):
            line = []
            for q, shift in enumerate(shifts):
                moved = math.fsum(
                    a * (r[q] + s * shift)
                    for a, r, s in zip(row[1:], tangents, slope, strict=False)
                )
                line.append(moved + (row[0] - end) * shift + row[size + 1 + q])
            found.append(line)
        return after, self.consistent_tangents(time, after, found)[0]

    @_equation("EQ-ODE-DAE-002")
    def settled(self, time: float, state: Vector, *, search: bool) -> Vector:
        """Return a state that satisfies the constraints.

        Raises:
            ValueError: If the state violates them and nothing else is to be searched.

        References:
            [EQ-ODE-DAE-002].

        """
        system = self.system
        for _ in range(50):
            try:
                rows = system.derivative(time, state)
                value = system.value(time, state)
            except OutsideError as error:
                raise ValueError(
                    f"the right-hand side has no value at the time {time:.9g}: {error}"
                ) from error
            if not system.left:
                return state
            factor = system.constraint_factor(rows, time)
            change = system.correction(factor, value)
            size = _size(change, self.widths(state))
            if not search and size > 1.0:
                raise ValueError(
                    "the initial values violate the constraints; consistent_start "
                    "returns values that satisfy them"
                )
            state = tuple(y + c for y, c in zip(state, change, strict=True))
            if size <= 1e-3:
                return state
        raise ArithmeticError("no values were found that satisfy the constraints")

    # -- running -----------------------------------------------------------------

    @_equation("EQ-ODE-RADAU-002")
    def begun(
        self,
        time: float,
        state: Vector,
        tangents: Matrix | None,
        span: float,
        first_step: float | None,
    ) -> _Place:
        """Return the place at which an integration begins.

        References:
            [EQ-ODE-RADAU-002]. The first step changes the state by about a percent, or
            by a percent of the allowed error if the state is zero. It is not longer
            than a percent of the whole time.

        """
        system = self.system
        value = system.value(time, state)
        rows = system.derivative(time, state)
        parts = None
        if tangents is not None:
            tangents, parts = self.consistent_tangents(time, state, tangents)
        if first_step is None:
            widths = self.widths(state)
            speed = _size(self.slope(time, state, value), widths)
            level = max(_size(state, widths), 1.0)
            # Without a slope nothing is known, so the step is short.
            length = 0.01 * min(level / speed, span) if speed else 1e-6 * span
        else:
            length = positive_real(first_step, "first_step")
        self.newton.forget()
        return _Place(time, state, value, rows, tangents, parts, length)

    @_equation("EQ-ODE-RADAU-001")
    @_equation("EQ-ODE-RADAU-002")
    @_source("REF-HAIRER-WANNER-1996", where="Section IV.8", relation="background")
    def tried(
        self, here: _Place, target: float, sign: float, longest: float
    ) -> Piece | None:
        """Try one step; return it and move on, or return none and shorten the next.

        Raises:
            ArithmeticError: If the step has become too small.

        References:
            [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-002], [REF-HAIRER-WANNER-1996].

        """
        system, newton = self.system, self.newton
        left = abs(target - here.time)
        wanted = min(here.length, longest)
        length = wanted
        if length >= left:
            length = left
        elif length > 0.5 * left:
            length = 0.5 * left
        if length <= max(4e-16 * abs(here.time), 1e-28 * left):
            raise ArithmeticError(
                f"the steps became too small at the time {here.time:.12g}: the "
                "solution may end there, the function may not be smooth, or the "
                "tolerance is below its rounding errors"
            )
        step = sign * length
        if newton.real is None or newton.length != step:
            newton.prepare(here.rows, step)
        near = here.near
        if near is None:
            guess: Matrix = ((0.0,) * system.size,) * 3
        else:
            places = tuple([near.shares(1.0 + step * c / near.step) for c in NODES])
            guess = rows_ahead(near.state, near.stages, places, here.state)
        stages = newton.stages(here.time, here.state, guess, self.widths(here.state))
        if stages is None:
            newton.forget()
            if here.current:
                here.length, here.refused = 0.5 * length, True
                self.rejected += 1
            else:
                here.rows = system.derivative(here.time, here.state)
                here.current = True
            return None
        rounds, rate = newton.rounds, newton.rate
        after = tuple(y + z for y, z in zip(here.state, stages[2], strict=True))
        widths = self.widths(here.state, after)
        error = newton.error(here.value, stages)
        size = _size(error, widths)
        if size >= 1.0 and (here.refused or here.near is None):
            # A second look removes the part of the error that is damped anyway.
            try:
                moved = [y + e for y, e in zip(here.state, error, strict=True)]
                error = newton.error(system.value(here.time, moved), stages)
                size = _size(error, widths)
            except OutsideError:
                pass
        piece = Piece(here.time, step, here.state, stages, here.tangents)
        parts = here.parts
        if size < 1.0 and here.tangents is not None:
            piece, parts, other = self.with_tangents(piece, here.parts)
            size = max(size, other)
        share = 0.9 * 15.0 / (14.0 + rounds) * max(size, 1e-10) ** -0.25
        if size >= 1.0:
            here.length = length * max(0.2, min(share, 0.9))
            here.refused = True
            newton.forget()
            self.rejected += 1
            return None
        if here.before is not None:
            old_length, old_size = here.before
            trend = length / old_length * (old_size / max(size, 1e-10)) ** 0.25
            share *= min(1.0, trend)
        share = max(0.2, min(10.0, share))
        if here.refused:
            share = min(share, 1.0)
        time = target if length == left else here.time + step
        value = system.value(time, after)
        renewed = rounds > 2 and rate > 1e-3
        if renewed:
            here.rows = system.derivative(time, after)
            if system.left:
                system.constraint_factor(here.rows, time)
        elif 0.95 <= share < 1.2:
            share = 1.0
        next_length = length * share
        if renewed or next_length != length:
            newton.forget()
        if length < wanted:
            next_length = max(next_length, wanted)
        here.before = length, max(size, 1e-2)
        here.time, here.state, here.value = time, after, value
        here.tangents = piece.tangents_at_end() if piece.tangents is not None else None
        here.parts, here.near = parts, piece
        here.length, here.current, here.refused = next_length, renewed, False
        return piece

    @_equation("EQ-ODE-RADAU-001")
    def several(
        self, here: _Place, way: tuple[float, float, float], tries: int
    ) -> tuple[list[Piece], int]:
        """Try as many steps as compiled code can make, or one in Python.

        Args:
            here: The place, which moves on.
            way: The time to reach, the sign of the steps and their largest length.
            tries: The largest number of tries.

        Returns:
            The steps, and the number of tries.

        References:
            [EQ-ODE-RADAU-001].

        """
        if self._recorded and here.tangents is None and kernel_answers("stiff"):
            found = self._compiled(here, way, tries)
            if found is not None:
                return self._moved(here, found)
            self.newton.recall(here.rows)
        piece = self.tried(here, *way)
        return [] if piece is None else [piece], 1

    @_equation("EQ-ODE-RADAU-001")
    def _compiled(
        self, here: _Place, way: tuple[float, float, float], tries: int
    ) -> Told | None:
        """Return the steps of compiled code, or ``None`` if Python has to make one.

        References:
            [EQ-ODE-RADAU-001].

        """
        entries, loop = self.system.recorded, self._loop
        if entries is None:
            return None
        if loop is None or loop.entries_of is not entries:
            known = self.thresholds, self.relative, self.newton.tolerance
            loop = self._loop = StiffLoop(self.system, entries, *known)
        records = loop.records()
        if records is None:
            return None
        # Events are looked for after every step.
        most = 1 if self.events else tries
        begin, python = self._begin(here), partial(self._in_python, here, way)
        return loop.run(records, begin, way, tries, most, python)

    @_equation("EQ-ODE-RADAU-001")
    def _begin(self, here: _Place) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """Return the numbers from which a compiled loop starts.

        References:
            [EQ-ODE-RADAU-001]. No equation is evaluated.

        """
        newton, near = self.newton, here.near
        if self._loop is None:
            raise RuntimeError("there is no compiled loop")
        place = (
            *(here.time, here.state, here.value, self._loop.entries(here.rows)),
            *(here.length, here.current, here.refused),
            None if near is None else (near.step, near.state, near.stages),
            here.before,
        )
        factored = newton.known or newton.real is not None
        sizes = newton.length, newton.trust, newton.rate, newton.rounds
        return place, (*sizes, factored)

    @_equation("EQ-ODE-RADAU-001")
    def _moved(self, here: _Place, found: Told) -> tuple[list[Piece], int]:
        """Go to the place at which a compiled loop has ended.

        References:
            [EQ-ODE-RADAU-001]. No equation is evaluated.

        """
        system, newton = self.system, self.newton
        steps, place, iteration, counts = found
        tries, refused, evaluations, derivatives, factorizations, look = counts
        here.time, here.state, here.value, entries, *rest = place
        here.length, here.current, here.refused, here.before = rest
        if derivatives and self._loop is not None:
            here.rows = self._loop.rows(entries)
        pieces = [Piece(*step) for step in steps]
        if pieces:
            here.near = pieces[-1]
        newton.forget()
        newton.length, newton.trust, newton.rate, newton.rounds = iteration[:4]
        newton.known = iteration[4]
        self.rejected += refused
        system.evaluations += evaluations
        system.jacobians += derivatives
        newton.factorizations += factorizations
        if look:
            system.constraint_factor(here.rows, here.time)
        return pieces, tries

    @_equation("EQ-ODE-RADAU-001")
    def _in_python(
        self, here: _Place, way: tuple[float, float, float], tries: int
    ) -> Told:
        """Return what a compiled loop has to return after some tries.

        References:
            [EQ-ODE-RADAU-001].

        """
        walker, place = copy.copy(self), copy.copy(here)
        walker.system = system = copy.copy(self.system)
        walker.newton = newton = copy.copy(self.newton)
        newton.system = system
        # The look at the constraints that ends a loop comes after the comparison.
        limited, system.left = bool(system.left), []
        newton.recall(here.rows)
        steps, look = [], 0
        for _ in range(tries):
            derivatives = system.jacobians
            piece = walker.tried(place, *way)
            if piece is not None:
                steps.append((piece.time, piece.step, piece.state, piece.stages))
                look = int(limited and system.jacobians > derivatives)
        (time, state, value, entries, *rest), iteration = walker._begin(place)
        counts = (
            *(tries, walker.rejected - self.rejected),
            system.evaluations - self.system.evaluations,
            system.jacobians - self.system.jacobians,
            newton.factorizations - self.newton.factorizations,
            look,
        )
        length, current, refused, _, before = rest
        end = time, state, value, entries, length, current, refused, before
        return steps, end, iteration, counts

    @_equation("EQ-ODE-RADAU-004")
    def with_tangents(
        self, piece: Piece, begin: tuple[Rows, list[list[float]]] | None
    ) -> tuple[Piece, tuple[Rows, list[list[float]]], float]:
        """Return a step with the derivatives by the parameters, and their error.

        References:
            [EQ-ODE-RADAU-004].

        """
        system, tangents = self.system, piece.tangents
        if tangents is None or begin is None:
            raise RuntimeError("the derivatives at the begin are missing")
        parts = [
            system.both_derivatives(
                piece.time + c * piece.step,
                [y + z for y, z in zip(piece.state, stage, strict=True)],
            )
            for c, stage in zip(NODES, piece.stages, strict=True)
        ]
        stages = stage_derivatives(system, piece.step, tangents, parts)
        full = Piece(
            piece.time, piece.step, piece.state, piece.stages, tangents, stages
        )
        ends = full.tangents_at_end()
        rows, own = begin
        worst = 0.0
        for q, scale in enumerate(self.tangent_scales):
            slope = [
                math.fsum(v * tangents[j][q] for j, v in row.items()) + extra[q]
                for row, extra in zip(rows, own, strict=True)
            ]
            error = self.newton.error(slope, [[r[q] for r in s] for s in stages])
            widths = [
                a / scale + self.relative * max(abs(one[q]), abs(two[q]))
                for a, one, two in zip(self.thresholds, tangents, ends, strict=True)
            ]
            worst = max(worst, _size(error, widths))
        return full, parts[2], worst

    @_equation("EQ-ODE-RADAU-003")
    def met(
        self, piece: Piece, here: _Place
    ) -> tuple[Piece, tuple[Vector, Matrix | None] | None, bool]:
        """Note the events of a step; return the step up to a jump or a stop.

        References:
            [EQ-ODE-RADAU-003].

        """
        fresh, self.fresh = self.fresh, ()
        if not self.events:
            return piece, None, False
        for part, number in self.crossings(piece, fresh):
            event = self.events[number]
            step, stages = self.refined(number, piece, part, here.rows)
            self.newton.forget()
            short = Piece(piece.time, step, piece.state, stages, piece.tangents)
            time = piece.time + step
            state = short.at(1.0)
            ends: Matrix | None = None
            shifts: Vector = ()
            slope: list[float] = []
            if short.tangents is not None:
                inner = [
                    self.system.both_derivatives(
                        piece.time + c * step,
                        [y + z for y, z in zip(piece.state, stage, strict=True)],
                    )
                    for c, stage in zip(NODES, stages, strict=True)
                ]
                rows = stage_derivatives(self.system, step, short.tangents, inner)
                short = Piece(
                    piece.time, step, piece.state, stages, piece.tangents, rows
                )
                ends = short.tangents_at_end()
                shifts, slope = self.event_tangent(number, time, state, ends)
            after, new = self.jumped(number, time, state, ends, shifts, slope)
            self.found.append(FoundEvent(number, time, state, after, shifts))
            if event.stop:
                return short, None, True
            if event.change is not None:
                self.fresh = (number,)
                return short, (after, new), False
        return piece, None, False


@_equation("EQ-ODE-RADAU-002")
def _size(values: Sequence[float], widths: Sequence[float]) -> float:
    """Return the root of the mean square of errors in units of the allowed ones.

    References:
        [EQ-ODE-RADAU-002].

    """
    total = math.fsum([(v / w) ** 2 for v, w in zip(values, widths, strict=True)])
    return math.sqrt(total / len(widths))


@_equation("EQ-ODE-RADAU-001")
@_equation("EQ-ODE-RADAU-002")
@_equation("EQ-ODE-RADAU-003")
@_equation("EQ-ODE-RADAU-004")
@_equation("EQ-ODE-DAE-001")
@_source("REF-HAIRER-WANNER-1996", where="Section IV.8", relation="background")
@_source("REF-HAIRER-WANNER-1999", where=None, relation="background")
@_scientific_method(
    "uncertis.integrate_stiff", operation="numerics.ode.stiff_integration"
)
def integrate_stiff(
    rhs: Callable[..., Sequence[Any]],
    initial: Sequence[float],
    span: tuple[float, float],
    *,
    mass: Sequence[Any] | None = None,
    parameters: Sequence[float] | None = None,
    initial_derivatives: Sequence[Sequence[float]] | None = None,
    events: Sequence[StiffEvent] = (),
    stops: Sequence[float] = (),
    relative: float = 1e-8,
    absolute: float | Sequence[float] = 1e-10,
    jacobian: Callable[..., Sequence[Sequence[float]]] | None = None,
    first_step: float | None = None,
    longest_step: float = math.inf,
    max_steps: int = 100_000,
) -> StiffSolution:
    """Integrate ``M y' = f(t, y)`` with a method for stiff equations.

    Args:
        rhs: Function ``f`` of time and state, and of the parameters if there are some.
            Written with :class:`~uncertis.numerics.admath` its derivatives by the
            state are exact. Derivatives by the parameters are exact in any case.
        initial: The state at the begin.
        span: Begin and end. The end may be earlier.
        mass: The constant matrix ``M``, or its diagonal. It may be singular.
        parameters: Parameters by which the solution is differentiated.
        initial_derivatives: Derivatives of the initial state by the parameters, a row
            for every unknown. Zero if missing.
        events: What to look for.
        stops: Times at which a step ends, for accurate values there.
        relative: Allowed error of a step, relative to the state.
        absolute: Allowed absolute error of a step, for all unknowns or for each.
        jacobian: Derivative of ``f`` by the state, with the arguments of ``f``.
        first_step: Length of the first step.
        longest_step: Largest length of a step.
        max_steps: Limit of the number of tried steps.

    Raises:
        ArithmeticError: If the steps become too small or too many.
        ValueError: If numbers are wrong, the initial values violate a constraint, or a
            constraint has a higher index.

    Equation:
        [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-002], [EQ-ODE-DAE-001].

    References:
        [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-002], [EQ-ODE-RADAU-003],
        [EQ-ODE-RADAU-004], [EQ-ODE-DAE-001], [REF-HAIRER-WANNER-1996],
        [REF-HAIRER-WANNER-1999].

    """
    state = tuple(float(v) for v in initial)
    finite_entries(state, "initial")
    if not state:
        raise ValueError("at least one unknown is needed")
    size = len(state)
    start, end = (finite_real(v, "span") for v in span)
    if start == end:
        raise ValueError("begin and end must be different")
    accuracy = positive_real(relative, "relative")
    if not 1e-14 <= accuracy < 1.0:
        raise ValueError("relative must be between 1e-14 and one")
    thresholds = _thresholds(absolute, size)
    if not longest_step > 0.0:
        raise ValueError("longest_step must be positive")
    limit = integer_at_least(max_steps, "max_steps")
    sign = 1.0 if end > start else -1.0
    targets = sorted({finite_real(t, "stops") for t in stops}, key=lambda t: sign * t)
    if any(not sign * start < sign * t < sign * end for t in targets):
        raise ValueError("stops must lie between begin and end")
    targets.append(end)
    system = ImplicitSystem(rhs, size, mass, parameters, jacobian, thresholds)
    scales = tuple(abs(p) if p != 0.0 else 1.0 for p in system.parameters or ())
    walker = _Walker(system, thresholds, accuracy, events, scales)
    tangents: Matrix | None = None
    if system.parameters is not None:
        table = (
            [[0.0] * len(scales) for _ in state]
            if initial_derivatives is None
            else [[float(v) for v in row] for row in initial_derivatives]
        )
        finite_entries(table, "initial_derivatives")
        if len(table) != size or any(len(row) != len(scales) for row in table):
            raise ValueError("initial_derivatives needs a row for every unknown")
        tangents = tuple(map(tuple, table))
    state = walker.settled(start, state, search=False)
    here = walker.begun(start, state, tangents, abs(end - start), first_step)
    times, states = [start], [here.state]
    slopes = [] if here.tangents is None else [here.tangents]
    stopped, tries = False, 0
    for target in targets:
        while here.time != target and not stopped:
            if tries == limit:
                raise ArithmeticError(
                    f"the end was not reached in {limit} steps; the time is "
                    f"{here.time:.9g}"
                )
            way = target, sign, longest_step
            pieces, count = walker.several(here, way, limit - tries)
            tries += count
            if not pieces:
                continue
            if len(pieces) > 1:
                walker.pieces += pieces[:-1]
                times += [piece.time for piece in pieces[1:]]
                states += [piece.state for piece in pieces[1:]]
            piece, jump, stopped = walker.met(pieces[-1], here)
            walker.pieces.append(piece)
            last = piece.time + piece.step if jump or stopped else here.time
            times.append(last)
            states.append(piece.at(1.0) if jump or stopped else here.state)
            if piece.tangents is not None:
                slopes.append(piece.tangents_at_end())
            if jump and not stopped:
                after, new = jump
                here = walker.begun(last, after, new, abs(end - start), None)
                times.append(last)
                states.append(here.state)
                if here.tangents is not None:
                    slopes.append(here.tangents)
        if stopped:
            break
    return StiffSolution(
        tuple(times),
        tuple(states),
        tuple(slopes),
        tuple(walker.found),
        stopped,
        walker.rejected,
        system.evaluations,
        system.jacobians,
        walker.newton.factorizations,
        system.exact,
        tuple(walker.pieces),
    )
