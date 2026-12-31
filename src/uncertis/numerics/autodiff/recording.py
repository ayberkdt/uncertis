"""Functions of the user, recorded once and repeated without Python.

A right-hand side, a residual or a log density is a Python function. Each of its
operations takes 20 to 100 ns, because it makes a new object, and its gradient takes ten
times as long. The compiled kernels of the library cannot help there. This module runs
such a function once with numbers that write down what happens to them. The record is a
list of operations. It is repeated by compiled code, or by one Python function without
the kernels.

**What the result is.** The record performs the operations of the function in the same
order, so it returns the same bits. The gradient has the bits of the reverse mode
(:mod:`uncertis.numerics.autodiff.reverse`), whose operations are written down as well.

**Branches.** A comparison of a number is written down with its outcome. If it comes out
in another way at another point, the record does not hold there. The function is run
again, and the new path is kept beside the old one.

**What a record cannot know.** Whether the function reads something else than its
arguments: the time, a random number, a list that has changed. So the function is called
on floats as well before a record is kept, and again at the 1st, 2nd, 4th, 8th, ... use
of the records. If the first call has other bits, there is no record; the function is
called as it is, with a warning. If a later call has other bits, some results may have
been wrong before, and :class:`RecordingError` is raised.

Main entry points:
    ``recorded``: record a function.
    ``RecordedFunction``: the result; values, gradients and counts of its use.

Assumptions:
    The function depends on its arguments only. It is written in Python, with the
    arithmetic operators, comparisons, ``abs``, ``max``, ``min``, ``sum`` and the
    functions of ``math`` or :class:`~uncertis.numerics.admath`. What is run on numbers
    that are followed is a copy of the function, see
    :func:`~uncertis.numerics.with_admath`. If the function makes an integer or a text
    of a number, uses it as an index or hands it to a package that takes only floats, it
    cannot be recorded. It is called as it is then, with a warning.

Common pitfalls:
    - A loop over data with a comparison for every datum has a path of its own at almost
      every point. Write the part with the comparison as a function of its own and
      record that. A recorded function may call other recorded functions.
    - From Python 3.12 on, the built-in ``sum`` adds floats with a correction. A record
      does the same, but not for a ``sum`` in the code of another package, which is not
      copied. Such a function has no record; ``math.fsum`` has one everywhere.
    - Counters inside of the function stand still while a record is used.

A :class:`~uncertis.numerics.autodiff.graph.Program` is something else: an expression
that can be differentiated, expanded in a series and evaluated on intervals. It must not
branch, and it simplifies, so its last digits may differ from those of the function.

References:
    [EQ-AD-REPLAY-001], [REF-GRIEWANK-WALTHER-2008].

"""

from __future__ import annotations

import math
import operator
import struct
import sys
import warnings
from array import array
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from numbers import Real
from opcode import opmap
from pathlib import Path
from threading import Lock
from types import FrameType
from typing import Any, Final, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.core._counting import AT_THE_SAME_TIME
from uncertis.core._followed import Followed, UnfaithfulFunctionError
from uncertis.core._plain import plain
from uncertis.core.kernels import compiled_function, compiled_module, confirm
from uncertis.numerics.autodiff import forward, reverse
from uncertis.numerics.autodiff._kink_policy import strict_kinks_active
from uncertis.numerics.autodiff.forward import (
    AutodiffUnsupportedError,
    _TapeOperand,
    admath,
)
from uncertis.numerics.autodiff.reverse import (
    ReverseVariable,
    _input_adjoints,
    _output,
    _Tape,
)
from uncertis.numerics.autodiff.substitution import with_admath

__all__ = [
    "RecordedFunction",
    "RecordingError",
    "RecordingReport",
    "recorded",
]

#: Name, place of the result or -1, places of the operands, and what else is needed.
Entry = tuple[str, int, tuple[int, ...], Any]
Results = tuple[float, ...]
#: Places of the results, whether it was a single number, and how many the function has
Run = tuple[tuple[int, ...], bool, int]

_LIBRARY: Final = str(Path(__file__).parents[2])
#: The code of these files uses numbers on behalf of a function.
_OWN_FILES: Final = frozenset({__file__, forward.__file__, reverse.__file__})
#: Most paths that are kept for one function.
MOST_PATHS: Final = 64
#: Longer records are not translated into Python: its compiler needs about two kilobytes
#: of memory for every operation.
MOST_OPERATIONS: Final = 50_000
#: Gradients by the reverse mode before the function is recorded. Writing down takes as
#: long as ten of them, but who asks for a record needs thousands, or a single one.
PATIENCE: Final = 1
#: Points without a record after which nothing more is tried.
MOST_REFUSALS: Final = 8
#: Why there is no record if the function on floats has other results.
_OTHER_BITS: Final = (
    "it returned other numbers when it was called again with floats. It is random, or "
    "it asks for the type of a number"
)
#: From this version on, the built-in ``sum`` adds floats with a correction.
_SUM_CORRECTS: Final = sys.version_info >= (3, 12)
_CALLS: Final = frozenset([k for name, k in opmap.items() if name.startswith("CALL")])
#: Longest text that is written into the line of its only user.
_LONGEST: Final = 200

_SIGNS: Final = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "mod": "%",
    "floordiv": "//",
}
_COMPARED: Final = {"less": "<", "at_most": "<=", "equal": "=="}
#: Operations that cannot fail. One of them whose result is not used is left out.
_SAFE: Final = frozenset({"input", "constant", "add", "sub", "mul", "neg", "abs"})
_FUNCTIONS: Final = (
    "sqrt",
    "exp",
    "expm1",
    "log",
    "log1p",
    "log2",
    "log10",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "erf",
    "erfc",
    "lgamma",
    "digamma",
    "trigamma",
)

#: Operations that the compiled module performs with a list of operands
_WITH_A_LIST: Final = frozenset({"unit", "call", "hypot", "sum"})
_CONSTANTS: Final = (float, int, Fraction)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _real_power(base: float, exponent: float) -> float:
    """Return ``base ** exponent`` and refuse a complex result.

    Raises:
        ValueError: For a negative base and an exponent that is no whole number.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    result = base**exponent
    if isinstance(result, complex):
        raise ValueError("a power with a complex value")
    return float(result)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _sum(start: float, *numbers: float) -> float:
    """Return the built-in ``sum`` of numbers, beginning with the first one.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    return sum(numbers, start)


#: The operations of ``admath`` on plain floats.
_MEANING: Final[dict[str, Callable[..., Any]]] = {
    **{name: getattr(admath, name) for name in _FUNCTIONS},
    **{name: getattr(math, name) for name in _FUNCTIONS if hasattr(math, name)},
    "polygamma": admath.polygamma,
    "atan2": math.atan2,
    "hypot": math.hypot,
    "pow": _real_power,
    "math.pow": math.pow,
    "fsum": math.fsum,
    "sum": _sum,
}
_TESTS: Final[dict[str, Callable[[float], bool]]] = {
    "isfinite": math.isfinite,
    "isnan": math.isnan,
    "isinf": math.isinf,
}


class RecordingError(UnfaithfulFunctionError):
    """A recorded function returned other numbers for the same arguments.

    It depends on something else than its arguments, and its record must not be used.

    References:
        [EQ-AD-REPLAY-001].

    """


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _caller() -> str:
    """Return the place in the code that uses a followed number.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    frame = sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename in _OWN_FILES:
        frame = frame.f_back
    return f"{Path(frame.f_code.co_filename).name}, line {frame.f_lineno}"


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _frames_of_the_library() -> int:
    """Return how many calls lie between a warning and the code of the user.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    frame, level = sys._getframe(1), 1
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_LIBRARY):
        frame, level = frame.f_back, level + 1
    return level


class _Log:
    """What happened to the numbers of one run, in the order in which it happened.

    Attributes:
        entries: The operations and the comparisons.
        numbers: The value at every place in this run.
        reason: Why the record cannot be used; empty if it can.

    References:
        [EQ-AD-REPLAY-001].

    """

    __slots__ = ("_constants", "entries", "numbers", "reason")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __init__(self) -> None:
        """Start with nothing.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        self.entries: list[Entry] = []
        self.numbers: list[float] = []
        self.reason = ""
        self._constants: dict[bytes, int] = {}

    @_equation("EQ-AD-REPLAY-001")
    def put(
        self, name: str, operands: tuple[int, ...], value: float, data: Any = None
    ) -> FollowedNumber:
        """Write down an operation and return its result.

        References:
            [EQ-AD-REPLAY-001]. No equation is evaluated.

        """
        place = len(self.numbers)
        self.entries.append((name, place, operands, data))
        self.numbers.append(value)
        return FollowedNumber(self, place, value)

    @_equation("EQ-AD-REPLAY-001")
    def condition(self, name: str, operands: tuple[int, ...], outcome: bool) -> bool:
        """Write down a comparison with its outcome and return the outcome.

        References:
            [EQ-AD-REPLAY-001]. No equation is evaluated.

        """
        self.entries.append((name, -1, operands, outcome))
        return outcome

    @_equation("EQ-AD-REPLAY-001")
    def constant(self, value: float) -> int:
        """Return the place of a constant; equal bits share a place.

        References:
            [EQ-AD-REPLAY-001]. No equation is evaluated.

        """
        key = struct.pack("d", value)
        place = self._constants.get(key)
        if place is None:
            place = len(self.numbers)
            self._constants[key] = place
            self.entries.append(("constant", place, (), value))
            self.numbers.append(value)
        return place

    @_equation("EQ-AD-REPLAY-001")
    def step(
        self, paths: _Paths, operands: tuple[int, ...], results: Sequence[float]
    ) -> list[FollowedNumber]:
        """Write down the use of another recorded function and return its results.

        References:
            [EQ-AD-REPLAY-001]. No equation is evaluated.

        """
        first = len(self.numbers)
        self.entries.append(("unit", first, operands, paths))
        self.numbers.extend(results)
        return [
            FollowedNumber(self, first + k, value) for k, value in enumerate(results)
        ]

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def spoil(self, reason: str) -> None:
        """Remember that this record cannot be used, and why.

        The function may catch the error that follows and take another way, so an error
        alone is not enough.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        self.reason = self.reason or reason

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def refuse(self, what: str) -> AutodiffUnsupportedError:
        """Return the error for something that cannot be written down.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        self.spoil(f"{what} cannot be recorded ({_caller()})")
        return AutodiffUnsupportedError(
            f"{what} cannot be recorded; use the arithmetic operators and "
            "uncertis.numerics.admath"
        )

    @_equation("EQ-AD-REPLAY-001")
    def operand(
        self, value: object, *, exact: bool = False
    ) -> tuple[int, float] | None:
        """Return the place and the value of an operand, or ``None`` for another type.

        Args:
            value: A followed number, a float, an integer or a fraction.
            exact: Refuse numbers that change when they become a float. Python compares
                integers and fractions with floats exactly.

        Raises:
            AutodiffUnsupportedError: If the number belongs to another run, or changes.

        References:
            [EQ-AD-REPLAY-001]. No equation is evaluated.

        """
        if isinstance(value, FollowedNumber):
            if value.log is not self:
                raise self.refuse("a number of another run")
            return value.place, value.number
        if not isinstance(value, _CONSTANTS):
            return None
        plain = float(value)
        if exact and not isinstance(value, float) and plain != value:
            raise self.refuse("a comparison with an integer above 2**53 or a fraction")
        return self.constant(plain), plain


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _is_in_sum(frame: FrameType) -> bool:
    """Return whether the built-in ``sum`` performs an addition for some code.

    With numbers that are no floats, it adds without its correction. The code that asked
    for the sum then stands at a call and not at an operator. A copy of a function knows
    another function by this name.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    code = frame.f_code
    if "sum" not in code.co_names or code.co_code[frame.f_lasti] not in _CALLS:
        return False
    return frame.f_builtins.get("sum") is sum


@_equation("EQ-AD-REPLAY-001")
def _two_operands(
    name: str, function: Callable[[Any, Any], Any], reflected: bool
) -> Callable[[FollowedNumber, object], Any]:
    """Return the method of an operator with two operands.

    References:
        [EQ-AD-REPLAY-001]. No equation is evaluated.

    """
    is_sum = name == "add" and _SUM_CORRECTS

    @_equation("EQ-AD-REPLAY-001")
    def method(self: FollowedNumber, other: object) -> Any:
        """Perform the operation on the values and write it down.

        References:
            [EQ-AD-REPLAY-001]. The operation is performed once.

        """
        log = self.log
        if is_sum and _is_in_sum(sys._getframe(1)):
            raise log.refuse("sum() in a function that is not copied")
        found = log.operand(other)
        if found is None:
            return NotImplemented
        place, value = found
        try:
            if reflected:
                result = function(value, self.number)
                places = (place, self.place)
            else:
                result = function(self.number, value)
                places = (self.place, place)
        except (ArithmeticError, ValueError) as error:
            log.spoil(f"{name} failed: {error}")
            raise
        if result.__class__ is complex:
            raise log.refuse("a power with a complex value")
        return log.put(name, places, result)

    return method


@_equation("EQ-AD-REPLAY-001")
def _comparison(
    name: str, function: Callable[[Any, Any], bool], *, swapped: bool, negated: bool
) -> Callable[[FollowedNumber, object], Any]:
    """Return the method of a comparison.

    ``a > b`` is written down as ``b < a``, which has the same outcome for all numbers,
    also for missing ones. ``a != b`` is the negation of ``a == b``.

    References:
        [EQ-AD-REPLAY-001]. No equation is evaluated.

    """

    @_equation("EQ-AD-REPLAY-001")
    def method(self: FollowedNumber, other: object) -> Any:
        """Compare the values and write the outcome down.

        References:
            [EQ-AD-REPLAY-001]. No equation is evaluated.

        """
        found = self.log.operand(other, exact=True)
        if found is None:
            return NotImplemented
        place, value = found
        pair, places = (self.number, value), (self.place, place)
        if swapped:
            pair, places = pair[::-1], places[::-1]
        outcome = self.log.condition(name, places, function(*pair))
        return outcome is not negated

    return method


class FollowedNumber(_TapeOperand, Followed):
    """A number that writes down what happens to it.

    Attributes:
        log: Where it is written.
        place: Position of this number in the log.
        number: Its value in this run.

    References:
        [EQ-AD-REPLAY-001], [REF-GRIEWANK-WALTHER-2008].

    """

    __slots__ = ("log", "number", "place")

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __init__(self, log: _Log, place: int, number: float) -> None:
        """Store the number and its place.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        self.log = log
        self.place = place
        self.number = number

    @property
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def value(self) -> Any:  # type: ignore[override]
        """Return the number itself: there is nothing inside of it.

        The reverse mode looks for the innermost value of its variables and compares it.
        With this answer the comparison is written down as well.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        return self

    __add__ = _two_operands("add", operator.add, False)
    __radd__ = _two_operands("add", operator.add, True)
    __sub__ = _two_operands("sub", operator.sub, False)
    __rsub__ = _two_operands("sub", operator.sub, True)
    __mul__ = _two_operands("mul", operator.mul, False)
    __rmul__ = _two_operands("mul", operator.mul, True)
    __truediv__ = _two_operands("div", operator.truediv, False)
    __rtruediv__ = _two_operands("div", operator.truediv, True)
    __mod__ = _two_operands("mod", operator.mod, False)
    __rmod__ = _two_operands("mod", operator.mod, True)
    __floordiv__ = _two_operands("floordiv", operator.floordiv, False)
    __rfloordiv__ = _two_operands("floordiv", operator.floordiv, True)
    __pow__ = _two_operands("pow", operator.pow, False)
    __rpow__ = _two_operands("pow", operator.pow, True)
    __lt__ = _comparison("less", operator.lt, swapped=False, negated=False)
    __gt__ = _comparison("less", operator.lt, swapped=True, negated=False)
    __le__ = _comparison("at_most", operator.le, swapped=False, negated=False)
    __ge__ = _comparison("at_most", operator.le, swapped=True, negated=False)
    __eq__ = _comparison("equal", operator.eq, swapped=False, negated=False)
    __ne__ = _comparison("equal", operator.eq, swapped=False, negated=True)

    @_equation("EQ-AD-REPLAY-001")
    def __neg__(self) -> FollowedNumber:
        """Write down ``-self``.

        References:
            [EQ-AD-REPLAY-001]. The operation is performed once.

        """
        return self.log.put("neg", (self.place,), -self.number)

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __pos__(self) -> FollowedNumber:
        """Return the number itself.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        return self

    @_equation("EQ-AD-REPLAY-001")
    def __abs__(self) -> FollowedNumber:
        """Write down ``abs(self)``.

        References:
            [EQ-AD-REPLAY-001]. The operation is performed once.

        """
        return self.log.put("abs", (self.place,), abs(self.number))

    @_equation("EQ-AD-REPLAY-001")
    def __bool__(self) -> bool:
        """Return whether the number is not zero, and write it down.

        References:
            [EQ-AD-REPLAY-001]. No equation is evaluated.

        """
        zero = self.log.constant(0.0)
        same = self.number == 0.0
        return not self.log.condition("equal", (self.place, zero), same)

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _refused(self, *_: object) -> Any:
        """Refuse a conversion after which the number would no longer be followed.

        Raises:
            AutodiffUnsupportedError: Always.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        raise self.log.refuse("float(), int() or a function of math of a number")

    __float__ = __int__ = __index__ = __complex__ = __hash__ = _refused
    __round__ = __trunc__ = __floor__ = __ceil__ = _refused
    __divmod__ = __rdivmod__ = _refused

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __repr__(self) -> str:
        """Return the value as text; a record cannot repeat this.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        self.log.spoil("a number as text cannot be recorded")
        return repr(self.number)

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __format__(self, specification: str) -> str:
        """Return the value as text; a record cannot repeat this.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        self.log.spoil("a number as text cannot be recorded")
        return format(self.number, specification)

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def is_finite(self) -> bool:
        """Return whether the number is finite, and write it down.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        finite = math.isfinite(self.number)
        return self.log.condition("isfinite", (self.place,), finite)

    @_equation("EQ-AD-REPLAY-001")
    def passed_to(
        self, function: Callable[..., float], numbers: tuple[Any, ...]
    ) -> Any:
        """Call a function with floats and write down the call.

        Raises:
            AutodiffUnsupportedError: If an argument is no number.

        References:
            [EQ-AD-REPLAY-001]. The function is called once.

        """
        log = self.log
        found = [log.operand(number) for number in numbers]
        if None in found:
            raise log.refuse("a call with something else than numbers")
        pairs = cast(list[tuple[int, float]], found)
        try:
            result = float(function(*[value for _, value in pairs]))
        except (ArithmeticError, ValueError) as error:
            log.spoil(f"{function} failed: {error}")
            raise
        return log.put("call", tuple([place for place, _ in pairs]), result, function)

    @_equation("EQ-AD-REPLAY-001")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> Any:
        """Write down ``admath.<name>(*arguments)``.

        Raises:
            AutodiffUnsupportedError: For a function that has no entry here.
            TypeError: For an argument that is no number.

        References:
            [EQ-AD-REPLAY-001]. The operation is performed once.

        """
        log = self.log
        order = None
        if name == "polygamma":
            order, arguments = arguments[0], arguments[1:]
        found = [log.operand(argument) for argument in arguments]
        if None in found:
            raise log.refuse(f"admath.{name} with {type(arguments[-1]).__name__}")
        places = tuple([pair[0] for pair in found if pair is not None])
        values = [pair[1] for pair in found if pair is not None]
        if name in _TESTS:
            return log.condition(name, places, _TESTS[name](values[0]))
        function = _MEANING.get(name)
        if function is None:
            raise log.refuse(f"admath.{name}")
        try:
            if name == "polygamma":
                result = function(order, *values)
            elif name == "fsum":
                result = function(values)
            else:
                result = function(*values)
        except (ArithmeticError, ValueError) as error:
            log.spoil(f"{name} failed: {error}")
            raise
        return log.put(name, places, result, order)


Real.register(FollowedNumber)


# -- Records --------------------------------------------------------------------------


@_equation("EQ-AD-REPLAY-001")
def _needed(entries: Sequence[Entry], outputs: Sequence[int]) -> list[Entry]:
    """Return the entries that the results depend on.

    Comparisons stay, and so do operations that can fail: a point at which one of them
    fails is a point at which the function raises an error.

    References:
        [EQ-AD-REPLAY-001]. No equation is evaluated.

    """
    used = set(outputs)
    kept: list[Entry] = []
    for entry in reversed(entries):
        name, place, operands, data = entry
        width = data.width if name == "unit" else 1
        if name in _SAFE and not used.intersection(range(place, place + width)):
            continue
        kept.append(entry)
        used.update(operands)
    return kept[::-1]


@_equation("EQ-AD-REPLAY-001")
def _shared(
    entries: Sequence[Entry], outputs: tuple[int, ...]
) -> tuple[list[Entry], tuple[int, ...]]:
    """Leave out operations and comparisons that were performed before.

    The same operation on the same operands has the same result, bit by bit. A
    right-hand side often computes a square or a distance twice, and the reverse mode
    uses the value of an exponential again and again.

    References:
        [EQ-AD-REPLAY-001]. No equation is evaluated.

    """
    first: dict[tuple[Any, ...], int] = {}
    moved: dict[int, int] = {}
    kept: list[Entry] = []
    for name, place, given, data in entries:
        if name in ("input", "constant"):
            kept.append((name, place, given, data))
            continue
        operands = tuple([moved.get(k, k) for k in given])
        alike = tuple(sorted(operands)) if name in ("add", "mul") else operands
        found = first.get((name, alike, data))
        if found is None:
            first[name, alike, data] = place
            kept.append((name, place, operands, data))
        elif place >= 0:
            width = data.width if name == "unit" else 1
            moved.update({place + k: found + k for k in range(width)})
    return kept, tuple([moved.get(k, k) for k in outputs])


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _written(value: float) -> str:
    """Return a constant as text that Python reads as the same float.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if math.isfinite(value):
        return f"({value!r})" if math.copysign(1.0, value) < 0.0 else repr(value)
    return "missing" if value != value else "infinite" if value > 0.0 else "(-infinite)"


@_equation("EQ-AD-REPLAY-001")
def _python(
    entries: Sequence[Entry], outputs: Sequence[int], size: int
) -> Callable[[Sequence[float]], Results | None]:
    """Return one Python function that performs the operations of a record.

    It returns ``None`` as soon as a comparison has another outcome. An operation whose
    result is used once, by the next one, is written into the line of its user.

    References:
        [EQ-AD-REPLAY-001], [EQ-AD-GRAPH-002].

    """
    uses: dict[int, int] = {}
    for _, _, operands, _ in entries:
        for place in operands:
            uses[place] = uses.get(place, 0) + 1
    for place in outputs:
        uses[place] = uses.get(place, 0) + 2
    space: dict[str, Any] = {"missing": math.nan, "infinite": math.inf}
    text = {k: f"p{k}" for k in range(size)}
    lines = ["def run(point):"]
    if size:
        lines.append(f" {', '.join(f'p{k}' for k in range(size))}, = point")
    for n, (name, place, operands, data) in enumerate(entries):
        if name == "input":
            text[place] = f"p{data}"
            continue
        if name == "constant":
            text[place] = _written(data)
            continue
        parts = [text[k] for k in operands]
        if place < 0:
            if name in _COMPARED:
                asked = f"{parts[0]} {_COMPARED[name]} {parts[1]}"
            else:
                space[name] = _TESTS[name]
                asked = f"{name}({parts[0]})"
            lines.append(f" if {'not ' if data else ''}({asked}): return None")
            continue
        if name in _SIGNS:
            line = f"({parts[0]} {_SIGNS[name]} {parts[1]})"
        elif name == "neg":
            line = f"(-{parts[0]})"
        elif name == "accumulate":
            line = (
                f"({parts[0]} + {parts[1]} * {parts[2]} if {parts[1]} else {parts[0]})"
            )
        elif name == "fsum":
            space["fsum"] = math.fsum
            line = f"fsum(({', '.join(parts)},))"
        elif name == "unit":
            space[f"u{n}"] = data.run
            names = ", ".join(f"v{place + j}" for j in range(data.width))
            lines.append(f" found = u{n}(({', '.join(parts)},))")
            # Another path of this function belongs to an infinite value without
            # derivatives.
            lines.append(f" if len(found) != {data.width}: return None")
            lines.append(f" {names}, = found")
            text.update({place + j: f"v{place + j}" for j in range(data.width)})
            continue
        elif name == "polygamma":
            space["polygamma"] = _MEANING[name]
            line = f"polygamma({data}, {parts[0]})"
        elif name == "call":
            space[f"f{n}"] = data
            line = f"f{n}({', '.join(parts)})"
        else:
            label = name.replace(".", "_")
            space[label] = abs if name == "abs" else _MEANING[name]
            line = f"{label}({', '.join(parts)})"
        following = entries[n + 1] if n + 1 < len(entries) else None
        if (
            uses.get(place, 0) == 1
            and following is not None
            and place in following[2]
            and following[0] != "accumulate"
            and len(line) <= _LONGEST
        ):
            text[place] = line
        else:
            lines.append(f" v{place} = {line}")
            text[place] = f"v{place}"
    lines.append(f" return ({', '.join(text[k] for k in outputs)},)")
    exec("\n".join(lines), space)
    run: Callable[[Sequence[float]], Results | None] = space["run"]
    return run


class _Record:
    """One path of a function, ready to be repeated.

    Attributes:
        entries: The operations that are needed.
        inside: The records of other functions among them.
        outputs: Places of the results.
        size: Number of inputs.
        scalar: Whether the function returned one number and not a sequence.

    References:
        [EQ-AD-REPLAY-001].

    """

    __slots__ = ("_translated", "entries", "inside", "outputs", "scalar", "size")

    @_equation("EQ-AD-REPLAY-001")
    def __init__(
        self, log: _Log, outputs: tuple[int, ...], size: int, scalar: bool
    ) -> None:
        """Keep what is needed of a run.

        References:
            [EQ-AD-REPLAY-001]. No equation is evaluated.

        """
        entries, self.outputs = _shared(log.entries, outputs)
        self.entries = tuple(_needed(entries, self.outputs))
        self.inside: tuple[_Paths, ...] = tuple(
            [data for name, _, _, data in self.entries if name == "unit"]
        )
        self.size = size
        self.scalar = scalar
        self._translated: Callable[[Sequence[float]], Results | None] | None = None

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def same_as(self, other: _Record) -> bool:
        """Return whether two records perform the same operations.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if (self.outputs, self.scalar) != (other.outputs, other.scalar):
            return False
        if len(self.entries) != len(other.entries):
            return False
        for own, another in zip(self.entries, other.entries, strict=True):
            if own != another and repr(own) != repr(another):
                return False
        # The signs of zeros count as well.
        return repr(self.entries) == repr(other.entries)

    @_equation("EQ-AD-REPLAY-001")
    def __call__(self, point: Results) -> Results | None:
        """Return the results, or ``None`` if the point takes another path.

        The Python function that does this is made at the first use.

        Raises:
            ArithmeticError: If an operation fails; the function fails as well.
            ValueError: The same, for a function outside of its domain.

        References:
            [EQ-AD-REPLAY-001].

        """
        if self._translated is None:
            if len(self.entries) > MOST_OPERATIONS:
                return None
            self._translated = _python(self.entries, self.outputs, self.size)
        return self._translated(point)


@_equation("EQ-AD-REPLAY-001")
def _compiled_record(module: Any, record: _Record) -> Any:
    """Return a record as an object of the compiled module.

    The numbers of a run stand in one array: the inputs, the constants, then the results
    of the operations. A result that is no longer needed leaves its position to a later
    one, so the array of a long record stays small.

    References:
        [EQ-AD-REPLAY-001]. No equation is evaluated.

    """
    entries = record.entries
    last = {k: n for n, entry in enumerate(entries) for k in entry[2]}
    last.update(dict.fromkeys(record.outputs, len(entries)))
    slots = {place: data for name, place, _, data in entries if name == "input"}
    constants = [
        (place, data) for name, place, _, data in entries if name == "constant"
    ]
    slots |= {place: record.size + k for k, (place, _) in enumerate(constants)}
    room = record.size + len(constants)
    fixed = room
    free: list[int] = []
    codes = module.REPLAYED
    called: list[Any] = []
    listed: list[int] = []
    numbers: list[int] = []
    for n, (name, place, operands, data) in enumerate(entries):
        if name in ("input", "constant"):
            continue
        where = [slots[k] for k in operands]
        first = where[0] if where else 0
        second = where[1] if len(where) > 1 else 0
        third = 0
        code = name
        index = compiled_function(name) if name in _FUNCTIONS else None
        if place < 0:
            code = name if data else f"not {name}"
        elif name == "accumulate":
            third = where[2]
        elif index is not None:
            code, third = "function", index
        elif name == "math.pow" and compiled_module("pow") is not None:
            code = "pow"
        elif (
            name == "fsum"
            or (name == "sum" and compiled_module("series") is not None)
            or (
                name == "hypot"
                and len(where) <= 8
                and compiled_module("norm") is not None
            )
        ):
            third = len(listed)
            listed += [len(where), *where]
            first = second = 0
        elif name in _WITH_A_LIST or name not in codes or compiled_module(name) is None:
            third = len(listed)
            listed += [len(where), len(called), *where]
            first = second = 0
            if name == "unit":
                code = "step"
                called.append(data.quick)
            elif name == "call":
                called.append(data)
            else:
                code = "call"
                function = _MEANING[name]
                called.append(partial(function, data) if data is not None else function)
        for k in set(operands):
            if last[k] == n and slots[k] >= fixed:
                free.append(slots[k])
        out = 0
        if name == "unit":
            out = room
            slots |= {place + k: room + k for k in range(data.width)}
            room += data.width
        elif place >= 0:
            out = free.pop() if free else room
            room = max(room, out + 1)
            slots[place] = out
            if last.get(place, -1) <= n:
                free.append(out)
        numbers += [codes[code], out, first, second, third]
    return module.Record(
        inputs=record.size,
        constants=tuple([value for _, value in constants]),
        places=max(room, 1),
        operations=array("i", numbers),
        operands=array("i", listed),
        outputs=array("i", [slots[k] for k in record.outputs]),
        called=tuple(called),
    )


# -- Following a function --------------------------------------------------------------


class _FollowedTape(_Tape):
    """A tape of the reverse mode whose backward sweep is written down as well.

    References:
        [EQ-AD-REVERSE-001], [EQ-AD-REPLAY-001].

    """

    __slots__ = ("log",)

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __init__(self, log: _Log) -> None:
        """Start an empty tape.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        super().__init__()
        self.log = log

    @_equation("EQ-AD-REVERSE-001")
    @_equation("EQ-AD-REPLAY-001")
    def sweep(self, seeds: dict[int, Any]) -> list[Any]:
        """Run the backward sweep and write it down.

        The reverse mode skips a node whose adjoint is zero. Whether it is zero may
        depend on the point, so the operation ``accumulate`` looks at it every time.

        References:
            [EQ-AD-REVERSE-001], [EQ-AD-REPLAY-001].

        """
        log = self.log
        adjoints: list[Any] = [0.0] * (max(seeds) + 1)
        for index, seed in seeds.items():
            adjoints[index] = adjoints[index] + seed
        for i in range(len(adjoints) - 1, -1, -1):
            adjoint = adjoints[i]
            if adjoint.__class__ is float and adjoint == 0.0:
                continue
            parents, partials = self.nodes[i]
            for parent, factor in zip(parents, partials, strict=True):
                terms = (adjoints[parent], adjoint, factor)
                pairs = [log.operand(term) for term in terms]
                (p, before), (q, slope), (r, change) = cast(
                    list[tuple[int, float]], pairs
                )
                value = before if slope == 0.0 else before + slope * change
                adjoints[parent] = log.put("accumulate", (p, q, r), value)
        return adjoints


@_equation("EQ-AD-REPLAY-001")
def _follow_values(
    function: Callable[[tuple[Any, ...]], Any], point: Results, log: _Log
) -> Run:
    """Run a function on followed numbers.

    Returns:
        The places of the results, whether it was a single number, and their number.

    Raises:
        TypeError: If a result is no number.

    References:
        [EQ-AD-REPLAY-001].

    """
    inputs = tuple([log.put("input", (), v, k) for k, v in enumerate(point)])
    result = function(inputs)
    scalar = not isinstance(result, Sequence)
    places = []
    for value in (result,) if scalar else result:
        found = log.operand(value)
        if found is None:
            raise TypeError(
                "a recorded function must return real numbers, got "
                f"{type(value).__name__}"
            )
        places.append(found[0])
    return tuple(places), scalar, len(places)


@_equation("EQ-AD-REPLAY-001")
@_equation("EQ-AD-REVERSE-001")
def _follow_derivatives(
    function: Callable[[tuple[Any, ...]], Any], point: Results, log: _Log
) -> Run:
    """Run the reverse mode on followed numbers.

    Returns:
        The places of the values and then of their derivatives, one row for each value;
        whether the function returned a single number; and the number of values. If a
        value is infinite or missing, there are no derivatives.

    References:
        [EQ-AD-REPLAY-001], [EQ-AD-REVERSE-001].

    """
    tape = _FollowedTape(log)
    numbers: list[Any] = [log.put("input", (), v, k) for k, v in enumerate(point)]
    result = function(tuple([tape.push(number, (), ()) for number in numbers]))
    scalar = not isinstance(result, Sequence)
    places, nodes = [], []
    for output in (result,) if scalar else result:
        value: Any
        value, index = _output(output, tape)
        place = cast(tuple[int, float], log.operand(value))[0]
        if isinstance(value, FollowedNumber):
            log.condition("isfinite", (place,), math.isfinite(log.numbers[place]))
        places.append(place)
        nodes.append(index)
    if not all(math.isfinite(log.numbers[place]) for place in places):
        return tuple(places), scalar, len(nodes)
    for index in nodes:
        adjoints = [] if index is None else tape.sweep({index: 1.0})
        for k in range(len(point)):
            entry = adjoints[k] if k < len(adjoints) else 0.0
            places.append(cast(tuple[int, float], log.operand(entry))[0])
    return tuple(places), scalar, len(nodes)


@_equation("EQ-AD-REPLAY-001")
def _plain_values(
    function: Callable[[tuple[Any, ...]], Any], point: Results
) -> tuple[Results, bool, int]:
    """Return the values without a record, whether it was one number, and how many.

    References:
        [EQ-AD-REPLAY-001]. No equation is evaluated.

    """
    result = function(point)
    result = plain(result)
    if isinstance(result, Sequence):
        return tuple([float(v) for v in result]), False, len(result)
    return (float(result),), True, 1


@_equation("EQ-AD-REVERSE-001")
def _plain_derivatives(
    function: Callable[[tuple[Any, ...]], Any], point: Results
) -> tuple[Results, bool, int]:
    """Return values and derivatives by the reverse mode, without a record.

    Also whether the function returned one number, and how many values there are.

    References:
        [EQ-AD-REVERSE-001].

    """
    tape = _Tape()
    result = function(tuple([tape.push(v, (), ()) for v in point]))
    scalar = not isinstance(result, Sequence)
    pairs = [_output(output, tape) for output in ((result,) if scalar else result)]
    values = [cast(float, value) for value, _ in pairs]
    if all(map(math.isfinite, values)):
        for value, index in pairs:
            values += _input_adjoints(tape, index, len(point), value)
    return tuple(values), scalar, len(pairs)


@_equation("EQ-AD-REPLAY-001")
def _bits(results: Results) -> bytes:
    """Return the bits of numbers; all missing numbers count as the same.

    References:
        [EQ-AD-REPLAY-001]. No equation is evaluated.

    """
    return struct.pack(
        f"{len(results)}d", *[v if v == v else math.nan for v in results]
    )


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _name_of(function: Callable[..., Any]) -> str:
    """Return the name of a function of the user for a message.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    if isinstance(function, partial) and _is_own(function.func) and function.args:
        function = function.args[0]
    return str(getattr(function, "__qualname__", repr(function)))


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _is_own(function: Callable[..., Any]) -> bool:
    """Return whether a function belongs to this library.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    return str(getattr(function, "__module__", "")).startswith("uncertis.")


class _Paths:
    """The recorded paths of a function for one purpose: its values or its derivatives.

    Attributes:
        records: The paths, the newest in front.
        quick: The same paths as an object of the compiled module, or ``None``.
        called: How often the function itself was called.
        copied: Whether the function has to be copied to take other numbers than floats;
            ``None`` if this is not known.
        refusals: Why points were not recorded, and how often.
        width: Number of results; zero as long as it is not known.
        scalar: Whether the function returns one number and not a sequence.
        warn: Whether to tell the user why a point was not recorded.

    References:
        [EQ-AD-REPLAY-001].

    """

    __slots__ = (
        "_changes",
        "_closed",
        "_count",
        "_crowded",
        "_derivatives",
        "_function",
        "_next_check",
        "_patience",
        "_shape",
        "_shorter",
        "_uses",
        "called",
        "copied",
        "quick",
        "records",
        "refusals",
        "scalar",
        "warn",
        "width",
    )

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __init__(
        self,
        function: Callable[[tuple[Any, ...]], Any],
        shape: tuple[int, ...],
        *,
        derivatives: bool,
        patience: int = 0,
    ) -> None:
        """Start without a record.

        Args:
            function: The function of all numbers in one tuple.
            shape: The length of every argument of the user's function, -1 for a number.
            derivatives: Whether its derivatives are recorded and not its values.
            patience: Number of points before the first record.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        self._function = function
        self.copied: bool | None = None
        self._shape = shape
        self._derivatives = derivatives
        self._patience = patience
        self._next_check = 1
        self._uses = 0
        self._crowded = 0
        self._closed = False
        #: Number of values of the function, and whether some records have no
        #: derivatives because a value is infinite
        self._count = 1
        self._shorter = False
        #: Held while the records or the counts change. The list itself is replaced and
        #: never changed, so that another thread can go through it meanwhile.
        self._changes = Lock()
        self.records: list[_Record] = []
        self.quick: Any = None
        self.called = 0
        self.refusals: dict[str, int] = {}
        self.width = 0
        self.scalar = True
        self.warn = True

    @property
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def answered(self) -> int:
        """Return how often a record gave the results.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        return self._uses + (0 if self.quick is None else int(self.quick.uses))

    @_equation("EQ-AD-REPLAY-001")
    def run(self, point: Results) -> Results:
        """Return the results at a point of floats.

        Raises:
            RecordingError: If the function returns other bits than its record.

        References:
            [EQ-AD-REPLAY-001].

        """
        found = None if self.quick is None else self.quick.run(point)
        # There is no compiled module, or it is switched off, or it leaves an operation
        # of a record to Python.
        if found is None or found is True:
            results = self._translated(point)
            if AT_THE_SAME_TIME:
                with self._changes:
                    self._uses += results is not None
            else:
                self._uses += results is not None
        else:
            results = None if found is False else self._listed(found)
        if results is None:
            return self._missed(point)
        if self.answered >= self._next_check:
            self._next_check = 2 * self.answered
            if self.quick is not None:
                self.quick.check_at = max(1, self._next_check - self._uses)
            self._check(point, results)
        return results

    @_equation("EQ-AD-REPLAY-001")
    def used(self, count: int, point: Results | None) -> None:
        """Count the uses of a record by a loop in compiled code.

        If a comparison with the function is due, it takes place at the point. Without a
        point it waits for the next use.

        Raises:
            RecordingError: If the function returns other bits than its record.

        References:
            [EQ-AD-REPLAY-001].

        """
        if self.quick is not None:
            # The compiled module counts its own uses, also while this one is added.
            with self._changes:
                self._uses += count
                self.quick.check_at = max(1, self._next_check - self._uses)
            if point is not None and self.answered >= self._next_check:
                self.run(point)

    @_equation("EQ-AD-REPLAY-001")
    def compare_next(self) -> None:
        """Compare the next result of a record with the function.

        References:
            [EQ-AD-REPLAY-001].

        """
        with self._changes:
            self._next_check = 0
            if self.quick is not None:
                self.quick.check_at = 1

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _listed(self, found: Any) -> Results:
        """Return results of the compiled module as a tuple.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        results = cast(Results, found if type(found) is tuple else (found,))
        if self._shorter and not all(map(math.isfinite, results[: self._count])):
            return results[: self._count]
        return results

    @_equation("EQ-AD-REPLAY-001")
    def _translated(self, point: Results) -> Results | None:
        """Return the results by the records in Python, or ``None`` if none holds.

        References:
            [EQ-AD-REPLAY-001].

        """
        for k, record in enumerate(self.records):
            try:
                results = record(point)
            except (ArithmeticError, ValueError):
                return None  # The function fails there too, or it catches the error.
            if results is not None:
                if k:
                    with self._changes:
                        others = [r for r in self.records if r is not record]
                        self.records = [record, *others]
                return results
        return None

    @_equation("EQ-AD-REPLAY-001")
    def _reference(self, point: Results) -> Any:
        """Return what the compiled module has to return, for the mode ``"check"``.

        References:
            [EQ-AD-REPLAY-001].

        """
        results = self._translated(point)
        if results is None:
            return None
        if self.scalar and not self._derivatives:
            return results[0]
        return (*results, *(math.nan,) * (self.width - len(results)))

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _calls(self) -> None:
        """Count a call of the function.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        with self._changes:
            self.called += 1

    @_equation("EQ-AD-REPLAY-001")
    def _missed(self, point: Results) -> Results:
        """Return the results at a point for which there is no record.

        References:
            [EQ-AD-REPLAY-001].

        """
        self._calls()
        if self._closed or (not self.records and self.called <= self._patience):
            return self._plain(point)
        if len(self.records) >= MOST_PATHS:
            self._pass_by()
            return self._plain(point)
        return self._followed(point)

    @_equation("EQ-AD-REPLAY-001")
    def _plain(self, point: Results) -> Results:
        """Return the results without a record.

        References:
            [EQ-AD-REPLAY-001].

        """
        if self._derivatives:
            found = _plain_derivatives(self.for_all_numbers(), point)
        else:
            found = _plain_values(self._function, point)
        results, scalar, count = found
        self._shaped(count, scalar, len(point))
        return results

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def for_all_numbers(self) -> Callable[[tuple[Any, ...]], Any]:
        """Return the function, or a new copy of it if it uses ``math``.

        A copy knows the global names as they are now, so it is made for every use.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if self.copied is False:
            return self._function
        found = with_admath(self._function)
        self.copied = found is not self._function
        return found

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _shaped(self, count: int, scalar: bool, size: int) -> None:
        """Remember how many results the function has. It is the same number everywhere.

        Args:
            count: Number of its results.
            scalar: Whether it returned one number and not a sequence.
            size: Number of inputs.

        Raises:
            RecordingError: If it returned another number of results before.
            ValueError: If it returned an empty sequence.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if count < 1:
            raise ValueError(f"{_name_of(self._function)} returns no number")
        width = count * (size + 1) if self._derivatives else count
        if not self.width:
            self.scalar = scalar  # Another thread looks at the width first.
            self._count = count
            self.width = width
        elif (self.width, self.scalar) != (width, scalar):
            raise RecordingError(
                f"{_name_of(self._function)} returns another number of results at this "
                "point than at the others and cannot be recorded"
            )

    @_equation("EQ-AD-REPLAY-001")
    def _follow(self, point: Results, log: _Log) -> Run:
        """Run the function on followed numbers.

        References:
            [EQ-AD-REPLAY-001].

        """
        follow = _follow_derivatives if self._derivatives else _follow_values
        return follow(self.for_all_numbers(), point, log)

    @_equation("EQ-AD-REPLAY-001")
    def _followed(self, point: Results) -> Results:
        """Call the function on followed numbers and on floats.

        The record is kept if both have the same results. They differ if the function is
        random, or if it asks for the type of its arguments.

        References:
            [EQ-AD-REPLAY-001].

        """
        log = _Log()
        run: Run = ((), True, 0)
        try:
            run = self._follow(point, log)
        except Exception as error:
            # Either the function fails at this point, then it fails again below, or it
            # cannot be recorded.
            log.spoil(f"{type(error).__name__}: {error}")
        self._calls()
        results = self._plain(point)
        places, scalar, _ = run
        if not log.reason:
            if _bits(results) != _bits(tuple([log.numbers[k] for k in places])):
                log.spoil(_OTHER_BITS)
            else:
                self._keep(_Record(log, places, len(point), scalar))
        if log.reason:
            self._refused(log.reason)
        return results

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _refused(self, reason: str) -> None:
        """Count a point that was not recorded and warn once for every reason.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if self.warn and reason not in self.refusals:
            warnings.warn(
                f"{_name_of(self._function)} is called without a record: {reason}",
                RuntimeWarning,
                stacklevel=_frames_of_the_library(),
            )
        with self._changes:
            self.refusals[reason] = self.refusals.get(reason, 0) + 1
            if not self.records and sum(self.refusals.values()) >= MOST_REFUSALS:
                self._closed = True

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _keep(self, record: _Record) -> None:
        """Keep a new path.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        with self._changes:  # Two threads may come with the same path.
            if len(self.records) < MOST_PATHS and not any(
                record.same_as(other) for other in self.records
            ):
                self._shorter |= len(record.outputs) < self.width
                self._add_compiled(record)
                self.records = [record, *self.records]

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _pass_by(self) -> None:
        """Count a point on a path for which there is no more room.

        Another record would cost much more than the call of the function. If most
        points take other paths, nobody looks for them in the records any more.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        with self._changes:
            self._crowded += 1
        if self._crowded > MOST_PATHS and self._crowded > self.answered:
            self._closed = True
            self._refused(
                f"more than {MOST_PATHS} paths, and most points take a new one; record "
                "the part with the comparison as a function of its own"
            )

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _add_compiled(self, record: _Record) -> None:
        """Hand a record to the compiled module, if there is one.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        module = compiled_module("record")
        if module is None:
            return
        quick = self.quick
        if quick is None:
            quick = module.Paths(
                shape=self._shape,
                outputs=self.width,
                scalar=self.scalar and not self._derivatives,
                reference=self._reference,
            )
        quick.add(_compiled_record(module, record))
        self.quick = quick

    @_equation("EQ-AD-REPLAY-001")
    def _check(self, point: Results, found: Results) -> None:
        """Compare the results of a record with a new run of the function on floats.

        For derivatives this is a run of the reverse mode without a record. Recorded
        functions that are used inside of it are compared as well.

        Raises:
            RecordingError: If the bits differ.

        References:
            [EQ-AD-REPLAY-001].

        """
        self._calls()
        for record in self.records:
            for paths in record.inside:
                paths.compare_next()
        try:
            same = _bits(self._plain(point)) == _bits(found)
        except RecordingError:
            raise
        except Exception:
            same = False
        if not same:
            raise RecordingError(
                f"{_name_of(self._function)} returned other numbers for the same "
                "arguments. It depends on something else than its arguments, such as a "
                "random number or a list that has changed, and cannot be recorded"
            )


# -- For the user ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RecordingReport:
    """How a recorded function was used.

    Attributes:
        paths: Number of recorded paths.
        operations: Operations of the longest path.
        answered: How often a record gave the results.
        called: How often the function itself was called, also to check a record.
        refusals: Why points were not recorded, and how often.

    References:
        [EQ-AD-REPLAY-001].

    """

    paths: int
    operations: int
    answered: int
    called: int
    refusals: dict[str, int]


Shape = tuple[int | None, ...]


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _spread(function: Callable[..., Any], shape: Shape, point: tuple[Any, ...]) -> Any:
    """Call a function of several arguments with one flat tuple of numbers.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    arguments: list[Any] = []
    first = 0
    for length in shape:
        if length is None:
            arguments.append(point[first])
            first += 1
        else:
            arguments.append(point[first : first + length])
            first += length
    return function(*arguments)


class RecordedFunction:
    """A function that is run once and then repeated from its record.

    It may be used where the function is used. With floats it returns floats: one for a
    function that returns a single number, else a tuple. Inside of another recorded
    function, and in the reverse mode, it is one step with derivatives of its own. All
    other operands, for example dual numbers, go to the function itself, or to its copy
    by :func:`~uncertis.numerics.with_admath` if it uses ``math``.

    Attributes:
        function: The function.
        shape: For every argument the length of the vector, or ``None`` for a number.
        dimension: Count of all numbers in the arguments.
        kept: What other parts of the package found out about the function, for example
            the entries of its derivative. They find it here at the next use.

    References:
        [EQ-AD-REPLAY-001], [REF-GRIEWANK-WALTHER-2008].

    """

    __slots__ = (
        "_derivatives",
        "_floats_only",
        "_one_vector",
        "_strict",
        "_values",
        "_wait",
        "dimension",
        "function",
        "kept",
        "shape",
    )

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __init__(
        self,
        function: Callable[..., Any],
        shape: int | Sequence[int | None],
        *,
        patience: int = 0,
        warn: bool = True,
    ) -> None:
        """Wrap a function; nothing is called yet.

        Args:
            function: The function.
            shape: Length of its argument, or one entry for every argument: the length
                of a vector or ``None`` for a number.
            patience: Number of derivatives by the reverse mode before the function is
                recorded for its derivatives. Values are recorded at the first call.
            warn: Whether to warn, once for every reason, when the function is called
                without a record.

        Raises:
            TypeError: If ``function`` cannot be called.
            ValueError: If a length is not positive or ``patience`` is negative.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if not callable(function):
            raise TypeError("function must be callable")
        given = (shape,) if isinstance(shape, int) else tuple(shape)
        self.function = function
        self.shape: Shape = tuple(
            [n if n is None else integer_at_least(n, "shape") for n in given]
        )
        if not self.shape:
            raise ValueError("shape must have an entry for every argument")
        self.dimension = sum(1 if n is None else n for n in self.shape)
        self._one_vector = len(self.shape) == 1 and self.shape[0] is not None
        flat: Callable[[tuple[Any, ...]], Any] = (
            function if self._one_vector else partial(_spread, function, self.shape)
        )
        self._wait = wait = integer_at_least(patience, "patience", 0)
        lengths = tuple([-1 if n is None else n for n in self.shape])
        self._values = _Paths(flat, lengths, derivatives=False)
        self._derivatives = _Paths(flat, lengths, derivatives=True, patience=wait)
        # Under the strict policy for kinks the reverse mode takes other ways.
        self._strict = _Paths(flat, lengths, derivatives=True, patience=wait)
        for paths in (self._values, self._derivatives, self._strict):
            paths.warn = warn
        self.kept: dict[Hashable, Any] = {}
        #: Whether the function is known to need a copy for other numbers than floats
        self._floats_only = False

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __reduce__(self) -> tuple[Any, ...]:
        """Leave the records out of a pickle or a copy.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        make = partial(RecordedFunction, patience=self._wait, warn=self._values.warn)
        return make, (self.function, self.shape)

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _flat(self, arguments: Sequence[Any]) -> tuple[Any, ...]:
        """Return the numbers of all arguments in one tuple.

        Raises:
            TypeError: If the number of arguments is wrong.
            ValueError: If the length of a vector is wrong.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if self._one_vector and len(arguments) == 1:
            point = arguments[0]
            if type(point) is tuple and len(point) == self.dimension:
                return point
        if len(arguments) != len(self.shape):
            raise TypeError(
                f"the recorded function takes {len(self.shape)} arguments, got "
                f"{len(arguments)}"
            )
        numbers: list[Any] = []
        for length, argument in zip(self.shape, arguments, strict=True):
            if length is None:
                numbers.append(argument)
                continue
            vector = tuple(argument)  # Another thread may change a list from now on.
            if len(vector) != length:
                raise ValueError(
                    f"the recorded function takes a vector of length {length}, got "
                    f"{len(vector)}"
                )
            numbers.extend(vector)
        return tuple(numbers)

    @_equation("EQ-AD-REPLAY-001")
    def __call__(self, *arguments: Any) -> Any:
        """Return the value of the function.

        Args:
            arguments: The arguments of the function.

        Raises:
            RecordingError: If the function does not depend on its arguments alone.
            ValueError: If the length of a vector is wrong.

        References:
            [EQ-AD-REPLAY-001].

        """
        quick = self._values.quick
        if quick is not None:
            found = quick(*arguments)
            if found is not None and found.__class__ is not bool:
                return found
        operands = self._flat(arguments)
        kinds = set(map(type, operands))
        if kinds == {float}:
            results: Sequence[Any] = self._values.run(operands)
        elif FollowedNumber in kinds and kinds <= _FOLLOWED_OR_PLAIN:
            results = cast(Results, self._step(self._values, operands))
        elif ReverseVariable in kinds and kinds <= _VARIABLE_OR_PLAIN:
            nodes = self._in_reverse(operands)
            return self._called(arguments) if nodes is None else nodes
        elif all(isinstance(v, float | int) for v in operands):
            results = self._values.run(tuple(map(float, operands)))
        else:
            return self._called(arguments)
        return results[0] if self._values.scalar else tuple(results)

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _called(self, arguments: Sequence[Any]) -> Any:
        """Call the function itself, for numbers that have no record.

        The functions of ``math`` refuse them. Then a copy is called that uses
        :class:`~uncertis.numerics.admath`.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if not self._floats_only:
            try:
                return self.function(*arguments)
            except TypeError:
                self._values.for_all_numbers()
                if not self._values.copied:
                    raise
        found = self._values.for_all_numbers()(self._flat(arguments))
        self._floats_only = True
        return found

    @_equation("EQ-AD-REPLAY-001")
    def _step(
        self, paths: _Paths, operands: Sequence[Any]
    ) -> list[FollowedNumber] | None:
        """Return the results inside of another recording, as one step of it.

        Returns:
            ``None`` if derivatives are missing because a value is infinite. The other
            record then gets the operations of the function itself.

        References:
            [EQ-AD-REPLAY-001].

        """
        log = next(v.log for v in operands if v.__class__ is FollowedNumber)
        pairs = [cast(tuple[int, float], log.operand(v)) for v in operands]
        results = paths.run(tuple([number for _, number in pairs]))
        if len(results) != paths.width:
            return None
        return log.step(paths, tuple([place for place, _ in pairs]), results)

    @_equation("EQ-AD-REPLAY-001")
    @_equation("EQ-AD-REVERSE-001")
    def _in_reverse(self, operands: Sequence[Any]) -> Any | None:
        """Return the value as one node of the tape of the reverse mode for each number.

        Returns:
            ``None`` if the function itself has to be differentiated: a value is
            infinite, or the variables carry second derivatives.

        References:
            [EQ-AD-REPLAY-001], [EQ-AD-REVERSE-001].

        """
        variables = [
            (k, v) for k, v in enumerate(operands) if v.__class__ is ReverseVariable
        ]
        plain = [v.value if v.__class__ is ReverseVariable else v for v in operands]
        paths = self._strict if strict_kinks_active() else self._derivatives
        found: Sequence[Any]
        if any(v.__class__ is FollowedNumber for v in plain):
            steps = self._step(paths, plain)
            if steps is None:
                return None
            found = steps
        elif all(isinstance(v, float | int) for v in plain):
            found = paths.run(tuple(map(float, plain)))
        else:
            return None
        n = self.dimension
        count = len(found) // (n + 1)
        if count == 0 or len(found) != count * (n + 1):
            return None
        tape = variables[0][1].tape
        parents = tuple([v.index for _, v in variables])
        nodes = [
            tape.push(
                cast(Any, found[i]),
                parents,
                tuple([cast(Any, found[count + i * n + k]) for k, _ in variables]),
            )
            for i in range(count)
        ]
        return nodes[0] if paths.scalar else tuple(nodes)

    @_equation("EQ-AD-REPLAY-001")
    @_equation("EQ-AD-REVERSE-001")
    def value_and_gradient(
        self, point: Sequence[float]
    ) -> tuple[float, tuple[float, ...] | None]:
        """Return the value and the gradient of a function with one result.

        Args:
            point: The argument, for a function of one vector.

        Returns:
            The bits of :func:`~uncertis.numerics.reverse_value_and_gradient`; ``None``
            instead of the gradient if the value is infinite or missing.

        Raises:
            RecordingError: If the function does not depend on its argument alone.
            TypeError: If the function has several arguments.
            ValueError: If the length is wrong or the function has several results.

        Equation:
            [EQ-AD-REPLAY-001], [EQ-AD-REVERSE-001].

        References:
            [EQ-AD-REPLAY-001], [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008].

        """
        if not self._one_vector:
            raise TypeError("value_and_gradient needs a function of one vector")
        plain = tuple(map(float, self._flat((point,))))
        paths = self._strict if strict_kinks_active() else self._derivatives
        value, *slopes = paths.run(plain)
        if not slopes:
            return value, None
        if len(slopes) != self.dimension:
            raise ValueError("value_and_gradient needs a function with one result")
        return value, tuple(slopes)

    @_equation("EQ-AD-REPLAY-001")
    def along(self, first: Sequence[float], last: Sequence[float]) -> list[float]:
        """Return the values at the points ``(*first, x)`` for every ``x`` in ``last``.

        This is for a function of one vector with one result, for example the log
        density of a law as a function of its parameters and the point. The bits are
        those of single calls.

        Args:
            first: The numbers that all points begin with.
            last: The last number of every point.

        Raises:
            RecordingError: If the function does not depend on its argument alone.
            TypeError: If the function has several arguments.
            ValueError: If the length is wrong.

        References:
            [EQ-AD-REPLAY-001].

        """
        if not self._one_vector:
            raise TypeError("along needs a function of one vector")
        found: list[float] = []
        while len(found) < len(last):
            quick, rest = self._values.quick, last[len(found) :] if found else last
            more = None if quick is None else quick.along(first, rest)
            if more:
                confirm("record", more, self._one_by_one, first, rest[: len(more)])
                self.used(len(more), (*first, rest[len(more) - 1]))
                found += more
            if len(found) < len(last):
                found.append(self((*first, last[len(found)])))
        return found

    @_equation("EQ-AD-REPLAY-001")
    @_equation("EQ-BATCH-001")
    def many(self, points: Iterable[Sequence[float]]) -> list[Any]:
        """Return the values at many points, for a function of one vector.

        The compiled module runs a record at 64 points at the same time. The bits are
        those of single calls, and so are the errors.

        Args:
            points: The points.

        Returns:
            One value or one tuple of values for each point.

        Raises:
            RecordingError: If the function does not depend on its argument alone.
            TypeError: If the function has several arguments.
            ValueError: If the length of a point is wrong.

        Equation:
            [EQ-AD-REPLAY-001].

        References:
            [EQ-AD-REPLAY-001], [EQ-BATCH-001].

        """
        if not self._one_vector:
            raise TypeError("many needs a function of one vector")
        asked = tuple(points)  # The function may change a list.
        found: list[Any] = []
        while len(found) < len(asked):
            found += self._ahead(asked, len(found), len(asked))
            if len(found) < len(asked):
                found.append(self(asked[len(found)]))
        return found

    @_equation("EQ-AD-REPLAY-001")
    @_equation("EQ-BATCH-001")
    def outcomes(self, points: Iterable[Sequence[float]]) -> list[Any]:
        """Return the values at many points, and the errors where there are none.

        This is :meth:`many` for a function that may fail at some of the points. A
        :class:`RecordingError` is raised at once, because it says something about all
        values.

        Args:
            points: The points.

        Returns:
            A value, a tuple of values or an exception for each point.

        Raises:
            RecordingError: If the function does not depend on its argument alone.
            TypeError: If the function has several arguments.

        Equation:
            [EQ-AD-REPLAY-001].

        References:
            [EQ-AD-REPLAY-001], [EQ-BATCH-001].

        """
        if not self._one_vector:
            raise TypeError("outcomes needs a function of one vector")
        asked = tuple(points)  # The function may change a list.
        found: list[Any] = []
        while len(found) < len(asked):
            found += self._ahead(asked, len(found), len(asked))
            if len(found) < len(asked):
                try:
                    found.append(self(asked[len(found)]))
                except RecordingError:
                    raise
                except Exception as error:
                    found.append(error)
        return found

    @_equation("EQ-AD-REPLAY-002")
    @_equation("EQ-OPT-FD-001")
    @_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
    def _central_differences(
        self, point: Sequence[float], steps: Sequence[float]
    ) -> Any | None:
        """Return all central differences at a point, or ``None``.

        They are ``(f(x + h e_i) - f(x - h e_i)) / (2 h)`` with the bits of single
        calls, and count as ``2 n`` uses of the function. A record repeats for every
        coordinate only what depends on it.

        Args:
            point: The point ``x``, a tuple of floats.
            steps: The steps ``h``, none of them zero.

        Returns:
            One row of quotients for each result, or the only row for a function that
            returns a number. ``None`` if the values have to be looked at one by one:
            without kernels, if a comparison with the function is due, if no record
            holds at all places, or if a result is infinite or missing.

        Equation:
            [EQ-AD-REPLAY-002], [EQ-OPT-FD-001].

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

        """
        quick, uses = self._values.quick, 2 * len(point)
        if quick is None or not self._one_vector or not uses:
            return None
        if quick.uses + uses >= quick.check_at:
            return None
        found = quick.central(point, steps)
        if found is not None:
            confirm("record", found, self._quotients, point, steps)
            last = *map(float, point[:-1]), point[-1] - steps[-1]
            self._values.used(uses, last)
        return found

    @_equation("EQ-OPT-FD-001")
    @_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
    def _quotients(self, point: Sequence[float], steps: Sequence[float]) -> Any:
        """Return what :meth:`_central_differences` returns, for the mode ``"check"``.

        References:
            [EQ-OPT-FD-001], [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

        """
        columns = []
        for index, h in enumerate(steps):
            sides = []
            for place in (point[index] + h, point[index] - h):
                moved = (*point[:index], place, *point[index + 1 :])
                found = self._references([moved])[0]
                sides.append(found if isinstance(found, tuple) else (found,))
            both = 2.0 * h
            columns.append([(u - v) / both for u, v in zip(*sides, strict=True)])
        rows = tuple(zip(*columns, strict=True))
        return rows[0] if self._values.scalar else rows

    @_equation("EQ-AD-REPLAY-001")
    def _ahead(self, points: Sequence[Any], start: int, stop: int) -> list[Any]:
        """Return values at the points from ``start`` on, as far as records hold.

        It ends at the next use of a record that is compared with the function.

        References:
            [EQ-AD-REPLAY-001].

        """
        quick = self._values.quick
        if quick is None:
            return []
        stop = min(stop, start + max(quick.check_at - quick.uses, 1))
        found: list[Any] = quick.many(points, (), start, stop)
        if found:
            stop = start + len(found)
            confirm("record", found, self._references, points[start:stop])
            self._values.used(len(found), tuple(map(float, points[stop - 1])))
        return found

    @_equation("EQ-AD-REPLAY-001")
    def _references(self, points: Sequence[Sequence[float]]) -> list[Any]:
        """Return what :meth:`_ahead` has to return, for the mode ``"check"``.

        References:
            [EQ-AD-REPLAY-001].

        """
        flat = [tuple(map(float, point)) for point in points]
        return [self._values._reference(point) for point in flat]

    @_equation("EQ-AD-REPLAY-001")
    def _one_by_one(
        self, first: Sequence[float], last: Sequence[float]
    ) -> tuple[float, ...]:
        """Return what :meth:`along` has to return, for the mode ``"check"``.

        References:
            [EQ-AD-REPLAY-001].

        """
        points = [tuple(map(float, (*first, x))) for x in last]
        return tuple([self._values._reference(point) for point in points])

    @property
    @_source("REF-UNCERTIS-API", where=None, relation="background")
    def compiled(self) -> Any | None:
        """The records of the values for loops in compiled code.

        ``None`` before the first call, or if the compiled kernels are absent or off.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        return None if compiled_module("record") is None else self._values.quick

    @property
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def compiled_slopes(self) -> Any | None:
        """The records of the values together with their derivatives, like ``compiled``.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        if compiled_module("record") is None:
            return None
        return (self._strict if strict_kinks_active() else self._derivatives).quick

    @_equation("EQ-AD-REPLAY-001")
    def used(self, count: int, *arguments: Any) -> None:
        """Count the uses of the records by a loop in compiled code.

        Args:
            count: How often the loop used them.
            arguments: Arguments of one of the uses. The function is called with them if
                a comparison with the records is due. Without them the comparison waits
                for the next use.

        Raises:
            RecordingError: If the function returns other bits.

        References:
            [EQ-AD-REPLAY-001].

        """
        point = tuple(map(float, self._flat(arguments))) if arguments else None
        self._values.used(count, point)

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def report(self, *, derivatives: bool = False) -> RecordingReport:
        """Return how often records were used, and why some points have none.

        Args:
            derivatives: Whether to report the gradients and not the values.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        paths = self._derivatives if derivatives else self._values
        lengths = [
            sum(name not in ("input", "constant") for name, *_ in record.entries)
            for record in paths.records
        ]
        return RecordingReport(
            paths=len(lengths),
            operations=max(lengths, default=0),
            answered=paths.answered,
            called=paths.called,
            refusals=dict(paths.refusals),
        )


_FOLLOWED_OR_PLAIN: Final = frozenset({FollowedNumber, float, int})
_VARIABLE_OR_PLAIN: Final = frozenset({ReverseVariable, FollowedNumber, float, int})


@_equation("EQ-AD-REPLAY-001")
@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def recorded(
    function: Callable[..., Any], shape: int | Sequence[int | None]
) -> RecordedFunction:
    """Return a function that is run once and then repeated from its record.

    Args:
        function: Function that returns a number or a sequence of numbers and is written
            with the arithmetic operators, comparisons and the functions of ``math`` or
            :class:`~uncertis.numerics.admath`.
        shape: Length of its argument, for a function of one vector. For several
            arguments a sequence with one entry for each: the length of a vector, or
            ``None`` for a number. The rates ``f(t, y)`` of four states have the shape
            ``(None, 4)``.

    Returns:
        A function with the same results. It records at its first call, and again when a
        comparison comes out in another way.

    Raises:
        TypeError: If ``function`` cannot be called.
        ValueError: If a length is not positive.

    References:
        [EQ-AD-REPLAY-001], [REF-GRIEWANK-WALTHER-2008].

    """
    return RecordedFunction(function, shape)
