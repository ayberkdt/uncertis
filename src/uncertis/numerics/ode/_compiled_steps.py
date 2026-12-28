"""Loops over fixed steps without Python, for recorded functions.

If the right-hand side of a system, and the event function if there is one, are
recorded (:func:`uncertis.numerics.autodiff.recording.recorded`), the steps can run in
compiled code as a whole. The loops stop in front of a step that Python has to look at:
a new path of a function, a state that is not finite, a possible dip of the event
function. Python takes that step and hands over again. The bits are those of the loops
in Python.

Decision record: docs/adr/ADR-0715-recorded-functions.md

"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeVar, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled_module, confirm, kernel_answers
from uncertis.numerics.autodiff.recording import RecordedFunction

__all__ = ["quickest", "recorded_with", "run_steps", "run_steps_to_event"]

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")
Steps = tuple[list[float], list[tuple[float, ...]]]
#: The methods in the order in which the compiled module numbers them
_METHODS = ("euler", "heun", "rk4")


@_source("REF-UNCERTIS-API", where=None, relation="background")
def quickest(function: F) -> F:
    """Return the function itself instead of a record that Python would have to repeat.

    A record in Python takes longer than a short function, and the bits are the same.

    Args:
        function: The function ``f(t, y)``, recorded or not.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    if isinstance(function, RecordedFunction) and not kernel_answers("record"):
        return cast(F, function.function)
    return function


@_source("REF-UNCERTIS-API", where=None, relation="background")
def recorded_with(function: object, size: int) -> RecordedFunction | None:
    """Return a function of the time and a state if it is recorded, else ``None``.

    Args:
        function: The function ``f(t, y)``.
        size: Length of the state.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    if isinstance(function, RecordedFunction) and function.shape == (None, size):
        return function
    return None


@_equation("EQ-NUM-ODE-001")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def run_steps(
    rates: RecordedFunction,
    method: str,
    steps: tuple[int, int],
    grid: tuple[float, float],
    point: tuple[float, tuple[float, ...]],
    reference: Callable[[int], Steps],
) -> Steps | None:
    """Run the steps after ``done`` in compiled code.

    Args:
        rates: The right-hand side.
        method: ``"euler"``, ``"heun"`` or ``"rk4"``.
        steps: Number of steps that are done, and number of the last step.
        grid: Start and length of a step.
        point: Time and state after the steps that are done.
        reference: Runs the steps up to a number in Python, for the checked mode.

    Returns:
        Times and states after the next steps, perhaps for none; ``None`` if there are
        no compiled kernels.

    References:
        [EQ-NUM-ODE-001], [REF-HAIRER-NORSETT-WANNER-1993, Section II.1].

    """
    module = compiled_module("steps")
    records = rates.compiled
    if module is None:
        return None
    if records is None:
        return [], []  # The first step of Python makes the records.
    code = _METHODS.index(method)
    start, h = grid
    done, last = steps
    found: Steps | None = module.fixed_steps(
        records, code, start, done, *point, h, last
    )
    if found is not None and found[0]:
        count = len(found[0])
        confirm("steps", found, reference, done + count)
        rates.used((1, 2, 4)[code] * count, found[0][-1], found[1][-1])
    return found


@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-002")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def run_steps_to_event(
    functions: tuple[RecordedFunction, RecordedFunction],
    method: str,
    steps: tuple[int, int],
    grid: tuple[float, float],
    before: tuple[float, Sequence[float], Sequence[float], float],
    places: Sequence[Sequence[float]],
    far: float,
    path: bool,
    reference: Callable[[int], Any],
) -> tuple[Any, ...] | None:
    """Run the steps after ``done`` in compiled code, until the event.

    Args:
        functions: The right-hand side and the event function.
        method: ``"euler"``, ``"heun"`` or ``"rk4"``.
        steps: Number of steps that are done, and number of the last step.
        grid: Start and length of a step.
        before: Time, state, slope and value of the event function after the steps that
            are done.
        places: Weights of the samples of the event function.
        far: See :func:`~uncertis.numerics.ode._event_loop.written_loop`.
        path: Whether the points of the path are needed.
        reference: Runs the steps up to a number in Python, for the checked mode.

    Returns:
        The number of steps, the point before the last one, the point after it if there
        was an event, and the points of the path; ``None`` if there are no compiled
        kernels.

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-002], [REF-HAIRER-NORSETT-WANNER-1993,
        Section II.1].

    """
    module = compiled_module("steps")
    if module is None:
        return None
    rates, event = functions
    records = rates.compiled, event.compiled
    if None in records:
        return steps[0], before, None, [] if path else None
    code = _METHODS.index(method)
    start, h = grid
    done, last = steps
    found = cast(
        tuple[Any, ...] | None,
        module.steps_to_event(
            *(*records, code, start, done, *before, h, last, tuple(places), far, path)
        ),
    )
    if found is not None and found[0] > done:
        count = found[0] - done
        confirm("steps", found, reference, found[0])
        t, state, _, _ = found[1]
        rates.used((1, 2, 4)[code] * count, t, state)
        event.used((1 + len(places)) * count, t, state)
    return found
