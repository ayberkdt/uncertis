"""Enclosures of recorded functions as straight code for many boxes.

Searches over boxes evaluate one formula many thousand times. With
:class:`~uncertis.numerics.verified.Interval` every operation creates an object and
looks up a method, which takes longer than the arithmetic. Here the recorded operations
become one Python function that works on pairs of floats. It performs the same
operations with the same rounding, and its results are equal to those of the class.

Main entry points:
    ``compiled_enclosure``: the function for a recorded program or a formula.
    ``CompiledEnclosure``: the result; call it with a box.

Assumptions:
    The formula consists of operators and ``admath``. Functions other than the four
    operations, squares and signs run through the class.

Common pitfalls:
    - Translating a formula takes about as long as twenty evaluations. The first few
      calls therefore run through the class.

References:
    [EQ-VER-COMP-001], [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled_module
from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.verified.interval import (
    _RULES,
    Interval,
    _add_down,
    _add_up,
    _integer_power,
    _make,
    _product_bounds,
    enclose_constant,
)

__all__ = ["CompiledEnclosure", "compiled_enclosure"]

Pair = tuple[float, float]
Loop = Callable[[Sequence[Pair]], list[Pair] | None]
#: Calls that run through the class before the program is translated.
_PATIENCE = 8
#: The same for the compiled loop, whose steps are made faster.
_PATIENCE_LOOP = 2


class CompiledEnclosure:
    """A recorded function that maps boxes to enclosures of its values.

    Attributes:
        dimension: Number of variables.
        outputs: Number of values.

    References:
        [EQ-VER-COMP-001].

    """

    __slots__ = ("_calls", "_loop", "_program", "_run", "dimension", "outputs")

    @_equation("EQ-VER-COMP-001")
    def __init__(self, program: Program) -> None:
        """Keep the program; it is translated when it is used often.

        References:
            [EQ-VER-COMP-001]. No equation is evaluated.

        """
        self.dimension = program.dimension
        self.outputs = len(program.outputs)
        self._program = program
        self._calls = 0
        self._loop: Loop | None = None
        self._run: Callable[[Sequence[Pair]], list[Pair]] | None = None

    @_equation("EQ-VER-COMP-001")
    def __reduce__(self) -> tuple[type[CompiledEnclosure], tuple[Program]]:
        """Leave the translations out of a pickle or a copy.

        References:
            [EQ-VER-COMP-001]. No equation is evaluated.

        """
        return CompiledEnclosure, (self._program,)

    @_equation("EQ-VER-COMP-001")
    def __call__(self, box: Sequence[Interval]) -> tuple[Interval, ...]:
        """Return enclosures of all values on a box.

        Raises:
            ValueError: If the number of intervals is wrong, or an argument leaves the
                domain of a function.
            ZeroDivisionError: If a divisor contains zero.

        References:
            [EQ-VER-COMP-001]. The translated operations.

        """
        if len(box) != self.dimension:
            raise ValueError(f"the box needs {self.dimension} intervals")
        found = self._translation([(v.lo, v.hi) for v in box])
        if found is not None:
            return tuple([_make(a, b) for a, b in found])
        values = self._program.evaluate(box, constant=enclose_constant)
        return tuple([enclose_constant(v) for v in values])

    @_equation("EQ-VER-COMP-001")
    def bounds(self, box: Sequence[Pair]) -> list[Pair]:
        """Return the bounds of all values as pairs of floats.

        The pairs of the box are taken as they are; nothing is checked.

        References:
            [EQ-VER-COMP-001]. The translated operations.

        """
        found = self._translation(box)
        return _by_class(self._program, box) if found is None else found

    @_equation("EQ-VER-COMP-001")
    def _translation(self, box: Sequence[Pair]) -> list[Pair] | None:
        """Return the bounds by a translated program, or ``None`` if there is none.

        References:
            [EQ-VER-COMP-001]. The translated operations.

        """
        if self._loop is not None:
            found = self._loop(box)
            if found is not None:
                return found
        if self._run is None:
            self._calls += 1
            if self._calls == _PATIENCE_LOOP + 1:
                self._loop = _in_a_loop(self._program)
                if self._loop is not None:
                    return self._loop(box)
            if self._calls <= _PATIENCE:
                return None
            self._run = _translated(self._program)
        return self._run(box)


@_equation("EQ-VER-COMP-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.compiled_enclosure", operation="numerics.verified.compiled_enclosure"
)
def compiled_enclosure(
    function: Program | Callable[[Sequence[Any]], Any], dimension: int | None = None
) -> CompiledEnclosure:
    """Return a fast function for enclosures of a formula on boxes.

    Args:
        function: A recorded program, or a formula of a sequence of numbers.
        dimension: Number of variables of a formula.

    Raises:
        ValueError: If the number of variables of a formula is missing.

    References:
        [EQ-VER-COMP-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    if isinstance(function, Program):
        return CompiledEnclosure(function)
    if dimension is None:
        raise ValueError("a formula needs the number of its variables")
    return CompiledEnclosure(trace_program(function, dimension))


_SUM = """
    s = {a} + {b}
    z = s - {a}
    e = ({a} - (s - z)) + ({b} - z)
    l{n} = s if 0.0 <= e < INF else below(s, -INF) if -INF < e else down({a}, {b})
    s = {c} + {d}
    z = s - {c}
    e = ({c} - (s - z)) + ({d} - z)
    h{n} = s if -INF < e <= 0.0 else below(s, INF) if e < INF else up({c}, {d})
"""
_PRODUCT = """
    if l{a} >= 0.0:
        if l{b} >= 0.0:
            p, q = l{a} * l{b}, h{a} * h{b}
        elif h{b} <= 0.0:
            p, q = h{a} * l{b}, l{a} * h{b}
        else:
            p, q = h{a} * l{b}, h{a} * h{b}
    elif h{a} <= 0.0:
        if l{b} >= 0.0:
            p, q = l{a} * h{b}, h{a} * l{b}
        elif h{b} <= 0.0:
            p, q = h{a} * h{b}, l{a} * l{b}
        else:
            p, q = l{a} * h{b}, l{a} * l{b}
    elif l{b} >= 0.0:
        p, q = l{a} * h{b}, h{a} * h{b}
    elif h{b} <= 0.0:
        p, q = h{a} * l{b}, l{a} * l{b}
    else:
        p, z = l{a} * h{b}, h{a} * l{b}
        p = z if z < p else p
        q, z = l{a} * l{b}, h{a} * h{b}
        q = z if z > q else q
"""
_CHECKED = """
    if p == 0.0 or q == 0.0 or p != p or q != q:
        l{n}, h{n} = products(l{a}, h{a}, l{b}, h{b})
    else:
        l{n}, h{n} = below(p, -INF), below(q, INF)
"""
_SQUARE = """
    if l{a} > 0.0:
        p, q = l{a}, h{a}
    elif h{a} < 0.0:
        p, q = -h{a}, -l{a}
    else:
        p, q = 0.0, -l{a} if -l{a} > h{a} else h{a}
    l{n} = below(p * p, 0.0) if p else 0.0
    h{n} = below(q * q, INF) if q else 0.0
"""
_GENERAL = """
    p = {call}
    l{n}, h{n} = p.lo, p.hi
"""


@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _rule(name: str, data: Any) -> Callable[..., Any]:
    """Return the function of the class behind a recorded operation.

    Args:
        name: Name of the operation; it takes one interval, ``div`` and ``atan2`` two.
        data: Exponent of a power.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. The function encloses the values.

    """
    if name == "pow":
        if isinstance(data, int):
            return lambda x: _integer_power(x, data)
        return lambda x: x**data
    return _OTHERS.get(name) or _RULES.get(name) or getattr(admath, name)


@_equation("EQ-VER-COMP-001")
def _in_a_loop(program: Program) -> Loop | None:
    """Return the compiled loop over the operations, or ``None`` without kernels.

    The loop returns ``None`` if an operation fails; the class then reports the reason.

    References:
        [EQ-VER-COMP-001]. The same operations.

    """
    module = compiled_module("boxes")
    if module is None:
        return None
    tape, places = program._compiled()
    codes = module.BOX_OPERATIONS
    constants = [(0.0, 0.0)] * len(tape)
    steps: list[tuple[int, int, int, int, int]] = []
    called: list[Callable[..., Any]] = []
    inputs = [-1] * program.dimension
    for n, (name, a, b) in enumerate(tape):
        if name == "input":
            inputs[a] = n
        elif name == "constant":
            value = enclose_constant(b)
            constants[n] = value.lo, value.hi
        elif name in ("add", "sub", "mul", "div"):
            steps.append((codes[name], n, a, b, 0))
        elif name in ("neg", "sqr", "abs"):
            steps.append((codes[name], n, a, 0, 0))
        else:
            # A second operand that is the result itself stands for none.
            second = b if name == "atan2" else n
            steps.append((codes["called"], n, a, second, len(called)))
            called.append(_rule(name, b))
    run: Loop = module.Boxes(
        constants=tuple(constants),
        steps=tuple(steps),
        inputs=tuple(inputs),
        outputs=tuple(places),
        called=tuple(called),
        reference=partial(_by_class, program),
    )
    return run


@_equation("EQ-VER-COMP-001")
def _by_class(program: Program, box: Sequence[Pair]) -> list[Pair]:
    """Return the enclosures of a program on a box, computed with the class.

    References:
        [EQ-VER-COMP-001]. The recorded operations.

    """
    values = program.evaluate(
        [_make(a, b) for a, b in box], constant=enclose_constant
    )
    return [(v.lo, v.hi) for v in map(enclose_constant, values)]


@_equation("EQ-VER-COMP-001")
def _translated(program: Program) -> Callable[[Sequence[Pair]], list[Pair]]:
    """Return a function of pairs that performs the operations of a program.

    The text consists of the numbers and the names of operations only. Constants and
    functions are passed as objects.

    References:
        [EQ-VER-COMP-001]. One block for every operation.

    """
    tape, places = program._compiled()
    known: dict[str, Any] = {
        "INF": math.inf,
        "below": math.nextafter,
        "down": _add_down,
        "up": _add_up,
        "products": _product_bounds,
        "make": _make,
    }
    lines = ["def run(box):"]
    signs: dict[int, float] = {}
    for n, (name, a, b) in enumerate(tape):
        block: str
        if name == "input":
            block = f"    l{n}, h{n} = box[{a}]"
        elif name == "constant":
            value = enclose_constant(b)
            known[f"l{n}"], known[f"h{n}"] = value.lo, value.hi
            if value.lo == value.hi and value.lo != 0.0:
                signs[n] = value.lo
            continue
        elif name == "add":
            block = _SUM.format(n=n, a=f"l{a}", b=f"l{b}", c=f"h{a}", d=f"h{b}")
        elif name == "sub":
            block = _SUM.format(n=n, a=f"l{a}", b=f"(-h{b})", c=f"h{a}", d=f"(-l{b})")
        elif name == "neg":
            block = f"    l{n}, h{n} = -h{a}, -l{a}"
        elif name == "mul":
            first, second = (b, a) if a in signs else (a, b)
            if second in signs:
                ends = ("l", "h") if signs[second] > 0.0 else ("h", "l")
                start = (
                    f"    p, q = {ends[0]}{first} * l{second}, "
                    f"{ends[1]}{first} * l{second}"
                )
            else:
                start = _PRODUCT.format(a=a, b=b)
            block = start + _CHECKED.format(n=n, a=a, b=b)
        elif name == "sqr":
            block = _SQUARE.format(n=n, a=a)
        else:
            second_one = f", make(l{b}, h{b})" if name in ("div", "atan2") else ""
            block = _GENERAL.format(call=f"f{n}(make(l{a}, h{a}){second_one})", n=n)
            known[f"f{n}"] = _rule(name, b)
        lines.append(block.strip("\n"))
    lines.append("    return [" + ", ".join(f"(l{k}, h{k})" for k in places) + "]\n")
    exec("\n".join(lines), known)  # noqa: S102 - names and numbers; see the docstring
    run: Callable[[Sequence[Pair]], list[Pair]] = known["run"]
    return run


_OTHERS: dict[str, Callable[..., Any]] = {
    "div": lambda x, y: x / y,
    "abs": abs,
    "sign": lambda x: x.sign(),
    "atan2": admath.atan2,
}
