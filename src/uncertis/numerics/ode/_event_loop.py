"""The loop of the integrator with event detection, written for one kind of problem.

``integrate_to_event`` takes thousands of steps. In every step it calls the functions of
the user, forms a few linear combinations of vectors with three or four components and
looks at five numbers. In Python the calls of small functions, the loops over the
components and the lists between them take most of that time. So the loop is written as
one function without them: for one method, one length of the state and one number of
samples inside of a step. It performs the operations of [EQ-NUM-ODE-001] and
[EQ-NUM-ODE-002] in the order of these formulas.

What the functions of the user return is copied at once. A function may therefore return
the same list every time, and it may change the state that it gets.

Decision record: docs/adr/ADR-0708-loops-of-integrators-written-out.md

"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

__all__ = ["written_loop"]

#: Longest state whose components get names of their own; longer ones stay lists.
_LONGEST: Final = 16
#: Largest number of samples in a step that are written one after the other.
_MOST_SAMPLES: Final = 8

#: The inner slopes of a method: time, state and the name of the slope there.
_STAGES: Final = {
    "euler": (),
    "heun": (("t + h", "y + h * k", "q"),),
    "rk4": (
        ("t + half", "y + half * k", "q"),
        ("t + half", "y + half * q", "r"),
        ("t + h", "y + h * r", "s"),
    ),
}
_UPDATES: Final = {
    "euler": "y + h * k",
    "heun": "y + half * (k + q)",
    "rk4": "y + sixth * (k + 2.0 * q + 2.0 * r + s)",
}
_VECTOR: Final = re.compile(r"\b[yknlqrs]\b")


class _Vectors:
    """How vectors are written: with a name for every component, or as lists.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is evaluated.

    """

    __slots__ = ("size",)

    @_source(
        "REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background"
    )
    def __init__(self, size: int, longest: int) -> None:
        """Keep the length of the state, or zero if lists are used.

        References:
            [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
            evaluated.

        """
        self.size = size if size <= longest else 0

    @_source(
        "REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background"
    )
    def names(self, vector: str) -> str:
        """Return the names of the components, or the name of the list.

        References:
            [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
            evaluated.

        """
        if self.size == 1:
            return f"{vector}_0,"
        if self.size:
            return ", ".join(f"{vector}_{i}" for i in range(self.size))
        return f"{vector}_all"

    @_source(
        "REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background"
    )
    def copy(self, vector: str, value: str) -> str:
        """Return the line that takes the components out of a sequence.

        References:
            [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
            evaluated.

        """
        return f"{self.names(vector)} = {value if self.size else f'[*{value}]'}"

    @_source(
        "REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background"
    )
    def formula(self, text: str) -> str:
        """Return a list with the formula for every component.

        References:
            [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
            evaluated.

        """
        if self.size:
            terms = [_VECTOR.sub(rf"\g<0>_{i}", text) for i in range(self.size)]
            return f"[{', '.join(terms)}]"
        used = sorted(set(_VECTOR.findall(text)))
        lists = ", ".join(f"{name}_all" for name in used)
        return f"[{text} for {', '.join(used)} in zip({lists}, strict=True)]"


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _refuse_length(slope: Sequence[float], size: int) -> None:
    """Refuse a slope that does not have the length of the state.

    Raises:
        ValueError: Always.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is evaluated.

    """
    raise ValueError(f"f(t, y) has length {len(slope)}, expected {size}")


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _check_finite(state: Sequence[float], count: int) -> None:
    """Refuse a state with an infinite or missing component.

    The loop comes here if the sum of the components is not finite. The sum of
    large components can overflow, so this is not an error yet.

    Raises:
        ValueError: If a component is not finite.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is evaluated.

    """
    if not all(map(math.isfinite, state)):
        raise ValueError(f"state is not finite after step {count}: {state}")


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.6", relation="background")
def _refuse_event(time: float) -> None:
    """Refuse a value of the event function that is infinite or missing.

    Raises:
        ValueError: Always.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.6]. No equation is evaluated.

    """
    raise ValueError(f"event function is not finite at t={time!r}")


@_equation("EQ-NUM-ODE-002")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.6", relation="background")
def _samples(vectors: _Vectors, samples: int) -> list[str]:
    """Return the lines that look for a dip of the event function inside of a step.

    ``low`` and ``high`` become the ends of all values, ``seen`` stands for the list.

    References:
        [EQ-NUM-ODE-002], [REF-HAIRER-NORSETT-WANNER-1993, Section II.6].

    """
    cubic = "a{0} * y + b{0} * k + c{0} * n + d{0} * l"
    if samples > _MOST_SAMPLES:
        return [
            "seen = [g]",
            "for shift, a, b, c, d in places:",
            f"    value = float(event(t + shift, {vectors.formula(cubic.format(''))}))",
            "    if not isfinite(value):",
            "        refuse_event(t + shift)",
            "    seen.append(value)",
            "seen.append(g_new)",
            "low, high = min(seen), max(seen)",
        ]
    lines = []
    for j in range(samples):
        state = vectors.formula(cubic.format(j))
        lines += [
            f"v{j} = float(event(t + shift{j}, {state}))",
            f"if not isfinite(v{j}):",
            f"    refuse_event(t + shift{j})",
        ]
    values = ["g", *(f"v{j}" for j in range(samples)), "g_new"]
    return [
        *lines,
        # Usually the event function falls, and its ends are known without a search.
        f"if {' <= '.join(reversed(values))}:",
        "    low, high = g_new, g",
        "else:",
        f"    low, high = min({', '.join(values)}), max({', '.join(values)})",
    ]


@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-002")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def loop_text(method: str, size: int, samples: int, *, longest: int = _LONGEST) -> str:
    """Return the text of the loop for one kind of problem.

    Args:
        method: ``"euler"``, ``"heun"`` or ``"rk4"``.
        size: Length of the state.
        samples: Number of samples of the event function inside of a step.
        longest: Longest state whose components get names of their own.

    Returns:
        The text of a function ``run``; see :func:`written_loop`.

    Equation:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-002].

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1].

    """
    vectors = _Vectors(size, longest)

    def slope(name: str, time: str, state: str) -> list[str]:
        """Return the lines that ask the user for a slope and copy it.

        References:
            [EQ-NUM-ODE-001].

        """
        return [
            f"got = rhs({time}, {state})",
            f"if len(got) != {size}:",
            f"    refuse_length(got, {size})",
            vectors.copy(name, "got"),
        ]

    head = ["half, sixth = 0.5 * h, h / 6.0"]
    if 0 < samples <= _MOST_SAMPLES:
        places = ", ".join(
            f"(shift{j}, a{j}, b{j}, c{j}, d{j})" for j in range(samples)
        )
        head.append(f"{places}, = places")
    head += [vectors.copy("y", "state"), vectors.copy("k", "slope")]
    body = [
        "t_new = start + count * h",
        "if t_new == t:",
        "    check_advance(t, t_new, h, count)",
    ]
    for time, state, name in _STAGES[method]:
        body += slope(name, time, vectors.formula(state))
    total = " + ".join(f"n_{i}" for i in range(vectors.size))
    finite = f"isfinite({total})" if total else "all(map(isfinite, new))"
    body += [
        f"new = {vectors.formula(_UPDATES[method])}",
        vectors.copy("n", "new"),
        f"if not {finite}:",
        "    check_finite(new, count)",
        "g_new = float(event(t_new, new))",
        "if not isfinite(g_new):",
        "    refuse_event(t_new)",
        "if path is not None:",
        "    path.append((t_new, tuple(new)))",
        "if g_new <= 0.0:",
        f"    state, slope = [{_open(vectors, 'y')}], [{_open(vectors, 'k')}]",
        "    return count, (t, state, slope, g), (t_new, new, g_new)",
        *slope("l", "t_new", "new"),
        vectors.copy("n", "new"),  # the functions of the user may have changed it
    ]
    if samples:
        everything = (
            "seen"
            if samples > _MOST_SAMPLES
            else f"[g, {''.join(f'v{j}, ' for j in range(samples))}g_new]"
        )
        body += [
            *_samples(vectors, samples),
            "if not low > far * (high - low):",
            f"    judge(t, h, {everything})",
        ]
    body += [
        "t, g = t_new, g_new",
        f"{vectors.names('y')} = {vectors.names('n')}",
        f"{vectors.names('k')} = {vectors.names('l')}",
    ]
    return "\n".join(
        [
            "def run(rhs, event, start, done, t, state, slope, g, h, last, "
            "places, path):",
            *(f"    {line}" for line in head),
            "    for count in range(done + 1, last + 1):",
            *(f"        {line}" for line in body),
            f"    state, slope = [{_open(vectors, 'y')}], [{_open(vectors, 'k')}]",
            "    return last, (t, state, slope, g), None",
        ]
    )


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _open(vectors: _Vectors, name: str) -> str:
    """Return the inside of a list display with the components of a vector.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is evaluated.

    """
    return vectors.names(name) if vectors.size else f"*{vectors.names(name)}"


@lru_cache(maxsize=128)
@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-002")
@_equation("EQ-NUM-ODE-011")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def written_loop(
    method: str,
    size: int,
    samples: int,
    far: float,
    check_advance: Callable[[float, float, float, int], None],
    judge: Callable[[float, float, Sequence[float]], None],
    *,
    longest: int = _LONGEST,
) -> Callable[..., Any]:
    """Return the loop over the steps for one method, length and number of samples.

    The function that is returned takes the right-hand side, the event function, the
    start, the number of steps that are done, the time, the state, its slope and the
    value of the event function after them, the step, the number of the last step, the
    weights of the samples, and a list for the path or ``None``. It returns the number
    of steps, the time, state, slope and value before the last one, and the time, state
    and value after it if there was an event. Without an event it returns those after
    the last step, and ``None``. Errors are raised as
    :func:`~uncertis.numerics.integrate_to_event` describes them.

    Args:
        method: ``"euler"``, ``"heun"`` or ``"rk4"``.
        size: Length of the state.
        samples: Number of samples of the event function inside of a step.
        far: No dip is possible if the lowest value is above this share of the
            spread of the values.
        check_advance: Raises an error if a step does not advance the time.
        judge: Looks at the values of a step on which a dip is possible.
        longest: Longest state whose components get names of their own.

    Returns:
        The loop. It is made once for the same arguments.

    Equation:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-002], [EQ-NUM-ODE-011].

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1].

    """
    space: dict[str, Any] = {
        "isfinite": math.isfinite,
        "far": far,
        "judge": judge,
        "check_advance": check_advance,
        "check_finite": _check_finite,
        "refuse_length": _refuse_length,
        "refuse_event": _refuse_event,
    }
    text = loop_text(method, size, samples, longest=longest)
    exec(text, space)  # noqa: S102 - written from constants of this module
    run: Callable[..., Any] = space["run"]
    return run
