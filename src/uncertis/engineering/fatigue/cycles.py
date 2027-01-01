"""Cycles in an irregular load.

A material remembers closed loops of its load, and forgets what happened inside of a
larger one after it is closed. So an irregular load is taken apart into cycles from the
inside: a small up and down between two larger moves is one cycle, it is taken out, and
the larger moves join again ([EQ-FATIGUE-CYCLE-001]).

Main entry points:
    ``count_cycles``: the cycles of a signal and what is left.
    ``turning_points``: the positions of its highs and lows.

Assumptions:
    The order of the cycles does not matter for the damage. Only the highs and lows of
    the signal count, not its speed.

Common pitfalls:
    - What is left at the end is not nothing: it contains the largest range of the
      signal. Say with ``rest`` what happens to it.
    - A signal with few samples per wave misses its highs.
    - Noise makes many tiny cycles. ``gate`` removes them before the counting.

Guide: docs/foundations/fatigue-and-cracks.md

References:
    [EQ-FATIGUE-CYCLE-001], [REF-DOWNING-SOCIE-1982].

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, non_negative_real

__all__ = ["CycleCount", "LoadCycle", "count_cycles", "turning_points"]


@dataclass(frozen=True, slots=True)
class LoadCycle:
    """A load that goes from a low to a high and back.

    Attributes:
        low: The lowest load.
        high: The highest load.
        count: How often it happens; one half for a move without a way back.

    References:
        [EQ-FATIGUE-CYCLE-001].

    """

    low: float
    high: float
    count: float = 1.0

    @_equation("EQ-FATIGUE-CYCLE-001")
    def __post_init__(self) -> None:
        """Check the order and the count.

        References:
            [EQ-FATIGUE-CYCLE-001]. No equation is evaluated.

        """
        finite_entries((self.low, self.high), "the loads of a cycle")
        non_negative_real(self.count, "count")
        if not self.low <= self.high:
            raise ValueError("the low of a cycle lies above its high")

    @property
    @_equation("EQ-FATIGUE-CYCLE-001")
    def range(self) -> float:
        """Return the difference of high and low.

        References:
            [EQ-FATIGUE-CYCLE-001].

        """
        return self.high - self.low

    @property
    @_equation("EQ-FATIGUE-CYCLE-001")
    def mean(self) -> float:
        """Return the middle between high and low.

        References:
            [EQ-FATIGUE-CYCLE-001].

        """
        return 0.5 * (self.high + self.low)

    @property
    @_equation("EQ-FATIGUE-CYCLE-001")
    def ratio(self) -> float:
        """Return the low over the high.

        Raises:
            ZeroDivisionError: If the high is zero.

        References:
            [EQ-FATIGUE-CYCLE-001].

        """
        return self.low / self.high


@dataclass(frozen=True, slots=True)
class CycleCount:
    """The cycles of a signal.

    Attributes:
        cycles: The cycles in the order in which they close, with what was made of the
            rest at the end.
        rest: The highs and lows that no closed cycle contains.

    References:
        [EQ-FATIGUE-CYCLE-001].

    """

    cycles: tuple[LoadCycle, ...]
    rest: tuple[float, ...]


@_equation("EQ-FATIGUE-CYCLE-001")
@_scientific_method(
    "uncertis.turning_points", operation="engineering.fatigue.cycle_counting"
)
def turning_points(signal: Sequence[float], *, gate: float = 0.0) -> tuple[int, ...]:
    """Return the positions at which a signal turns, with its begin and end.

    Args:
        signal: The loads in their order.
        gate: Moves that are not larger than this are ignored.

    References:
        [EQ-FATIGUE-CYCLE-001]. No equation is evaluated.

    """
    values = [float(v) for v in signal]
    finite_entries(values, "signal")
    limit = non_negative_real(gate, "gate")
    if not values:
        return ()
    found = [0]
    # Position of the extreme since the last turn, and the direction of the move.
    extreme, rising = 0, 0
    for i, value in enumerate(values):
        move = value - values[extreme]
        if rising == 0:
            if abs(value - values[0]) > limit:
                rising, extreme = (1 if value > values[0] else -1), i
        elif move * rising > 0.0:
            extreme = i
        elif abs(move) > limit:
            found.append(extreme)
            rising, extreme = -rising, i
    if rising:
        found.append(extreme)
    return tuple(found)


@_equation("EQ-FATIGUE-CYCLE-001")
def _closed(turns: Sequence[float]) -> tuple[list[LoadCycle], list[float]]:
    """Take out all moves that lie within both of their neighbours.

    References:
        [EQ-FATIGUE-CYCLE-001].

    """
    cycles: list[LoadCycle] = []
    rest: list[float] = []
    for value in turns:
        rest.append(value)
        while len(rest) >= 4:
            a, b, c, d = rest[-4:]
            inner = abs(c - b)
            if inner > abs(b - a) or inner > abs(d - c):
                break
            cycles.append(LoadCycle(min(b, c), max(b, c)))
            del rest[-3:-1]
    return cycles, rest


@_equation("EQ-FATIGUE-CYCLE-001")
@_source("REF-DOWNING-SOCIE-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.count_cycles", operation="engineering.fatigue.cycle_counting"
)
def count_cycles(
    signal: Sequence[float], *, rest: str = "halves", gate: float = 0.0
) -> CycleCount:
    """Return the cycles of a signal.

    Args:
        signal: The loads in their order.
        rest: What happens to the moves that do not close: ``"halves"`` counts each as
            half a cycle, ``"repeat"`` closes them by repeating the whole signal, and
            ``"open"`` only returns them.
        gate: Moves that are not larger than this are ignored.

    Raises:
        ValueError: If ``rest`` is unknown or a load is not finite.

    Equation:
        [EQ-FATIGUE-CYCLE-001].

    References:
        [EQ-FATIGUE-CYCLE-001], [REF-DOWNING-SOCIE-1982].

    """
    if rest not in ("halves", "repeat", "open"):
        raise ValueError("rest must be 'halves', 'repeat' or 'open'")
    values = [float(v) for v in signal]
    turns = [values[i] for i in turning_points(values, gate=gate)]
    cycles, left = _closed(turns)
    if rest == "halves":
        for a, b in zip(left, left[1:], strict=False):
            cycles.append(LoadCycle(min(a, b), max(a, b), 0.5))
    elif rest == "repeat" and len(left) > 1:
        # The rest twice in a row closes everything but itself.
        twice = [*left, *left]
        again = [twice[i] for i in turning_points(twice)]
        cycles += _closed(again)[0]
    return CycleCount(tuple(cycles), tuple(left))
