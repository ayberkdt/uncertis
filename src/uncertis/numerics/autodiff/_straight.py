"""Recorded programs as one Python function for plain numbers.

:meth:`~uncertis.numerics.autodiff.graph.Program.evaluate` goes through the list of
recorded operations and decides for each one what to do. For plain numbers the
decision takes longer than the operation. Here the list becomes the text of one
function with one line per operation, such as ``v7 = (v3 * v5) + v6``. It performs the
same operations in the same order, so the result has the same bits and the same
operation raises the same error.

Translating takes about as long as 30 evaluations by the list. A program is therefore
translated when it has been evaluated 30 times. The total time is then at most twice
that of the better of the two ways, whatever number of evaluations follows.

With the compiled kernels of :mod:`uncertis.core.kernels` the list is given to a loop in
compiled code instead, after eight evaluations.

Main entry points:
    ``StraightRun``: counts the evaluations of one program and holds its function.
    ``straight_code``: the translation into Python.
    ``compiled_program``: the translation for the compiled loop.

Assumptions:
    All inputs are of the type ``float`` itself. Everything else, integers included,
    runs through the list.

Common pitfalls:
    - The function is not kept when a program is pickled. A copy in another process
      counts again.

References:
    [EQ-AD-GRAPH-002], [REF-KARLIN-ETAL-1988].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import partial
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled_function, compiled_module
from uncertis.numerics.autodiff.forward import admath

__all__ = ["StraightRun", "compiled_program", "straight_code"]

_FLOAT: Final = frozenset({float})
Operation = tuple[str, int, Any]
Step = tuple[int, int, int, int, int, int, int, float]
Run = Callable[[Sequence[float]], tuple[Any, ...]]

#: Evaluations by the list before a program is translated.
PATIENCE: Final = 30
#: The same for the compiled loop, whose steps are made faster.
PATIENCE_COMPILED: Final = 8
#: Longer programs are not translated: the compiler of Python needs about two
#: kilobytes of memory for every operation.
MOST_OPERATIONS: Final = 50_000
#: Longest text that is written into the line of its only user.
_LONGEST: Final = 200
_SIGNS: Final = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
#: Functions of ``admath`` that are the functions of ``math`` for plain numbers.
_PLAIN: Final = frozenset(
    {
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
        "atan2",
    }
)


class StraightRun:
    """The functions of one program, made when the program is used often.

    Attributes:
        calls: Evaluations by the list so far.
        compiled: The compiled loop, or ``None``. It returns ``None`` for a point that
            it cannot handle.
        run: The Python function, or ``None`` as long as there is none.

    References:
        [EQ-AD-GRAPH-002].

    """

    __slots__ = ("calls", "compiled", "run")

    @_equation("EQ-AD-GRAPH-002")
    def __init__(self) -> None:
        """Start counting.

        References:
            [EQ-AD-GRAPH-002]. No equation is evaluated.

        """
        self.calls = 0
        self.compiled: Callable[[Sequence[Any]], tuple[Any, ...] | None] | None = None
        self.run: Run | None = None

    @_equation("EQ-AD-GRAPH-002")
    def __reduce__(self) -> tuple[type[StraightRun], tuple[()]]:
        """Leave the functions out of a pickle or a copy.

        References:
            [EQ-AD-GRAPH-002]. No equation is evaluated.

        """
        return StraightRun, ()

    @_equation("EQ-AD-GRAPH-002")
    def evaluate(
        self,
        tape: Sequence[Operation],
        places: Sequence[int],
        number: Callable[[Any], Any],
        point: Sequence[Any],
    ) -> tuple[Any, ...] | None:
        """Return the results at a point of floats, or ``None`` if the list is needed.

        Args:
            tape: The operations: name and two operands.
            places: Positions of the results.
            number: Conversion of the constants to plain numbers.
            point: The inputs.

        References:
            [EQ-AD-GRAPH-002].

        """
        if self.compiled is not None:
            found = self.compiled(point)
            if found is not None:
                return found
        if not _FLOAT.issuperset(map(type, point)):
            return None
        if self.run is None:
            self.calls += 1
            if self.calls == PATIENCE_COMPILED + 1:
                self.compiled = compiled_program(tape, places, number, len(point))
                if self.compiled is not None:
                    return self.compiled(point)
            if self.calls == PATIENCE + 1 and len(tape) <= MOST_OPERATIONS:
                self.run = straight_code(tape, places, number)
        return None if self.run is None else self.run(point)


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _literal(value: Any) -> str | None:
    """Return a constant as the text of a float with the same effect.

    An integer or a fraction beside a float is converted to a float by every
    operation. The text saves that conversion. ``None`` means that the constant has
    to be passed as an object.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if type(value) not in (float, int, Fraction):
        return None
    try:
        rounded = float(value)
    except OverflowError:
        return None
    if not math.isfinite(rounded):
        return None
    return repr(rounded) if math.copysign(1.0, rounded) > 0.0 else f"({rounded!r})"


@_equation("EQ-AD-GRAPH-002")
@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def straight_code(
    tape: Sequence[Operation],
    places: Sequence[int],
    number: Callable[[Any], Any],
) -> Run:
    """Return a function of plain numbers that performs recorded operations.

    The text consists of the names of variables and operations and of float literals.
    Other constants, exponents and functions are passed as objects. An operation whose
    result is used once, by the operation right after it, is written into that line.
    The order of the operations stays the same.

    Args:
        tape: The operations: name and two operands.
        places: Positions of the results.
        number: Conversion of the constants to plain numbers.

    Equation:
        [EQ-AD-GRAPH-002].

    References:
        [EQ-AD-GRAPH-002], [REF-GRIEWANK-WALTHER-2008].

    """
    uses = [0] * len(tape)
    for name, a, b in tape:
        if name not in ("input", "constant"):
            uses[a] += 1 + (name == "sqr")
            if name in _SIGNS or name == "atan2":
                uses[b] += 1
    for place in places:
        uses[place] += 2
    # Objects that the text refers to by name, the text of every operand, and what is
    # known about its type: a float, another real number, or anything ("?").
    known: dict[str, Any] = {}
    constants: dict[int, Any] = {}
    text: list[str] = []
    kind: list[str] = []
    lines: list[str] = []

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def operand(k: int, other: int | None = None) -> str:
        """Return the text of an operand; a constant beside a float is a literal.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if k in constants:
            if other is not None and kind[other] == "float":
                literal = _literal(constants[k])
                if literal is not None:
                    return literal
            known[text[k]] = constants[k]
        return text[k]

    for n, (name, a, b) in enumerate(tape):
        text.append(f"v{n}")
        if name == "constant":
            text[n] = f"c{n}"
            constants[n] = number(b)
            kind.append(_kind(constants[n]))
            continue
        if name == "input":
            lines.append(f" v{n}=p[{a}]")
            kind.append("float")
            continue
        if name in _SIGNS:
            value = f"{operand(a, b)}{_SIGNS[name]}{operand(b, a)}"
            pair = {kind[a], kind[b]}
            kind.append("?" if "?" in pair else "float" if "float" in pair else "real")
        elif name == "neg":
            value = f"-{operand(a)}"
            kind.append(kind[a])
        elif name == "sqr":
            value = f"{operand(a)}*{operand(a)}"
            kind.append(kind[a])
        elif name == "pow":
            known[f"e{n}"] = b
            value = f"{operand(a)}**e{n}"
            # A real power of a negative number is complex.
            kind.append(kind[a] if type(b) is int else "?")
        elif name == "sign":
            value = f"({operand(a)}>0)-({operand(a)}<0)"
            kind.append("real")
        elif name == "polygamma":
            known["polygamma"], known[f"e{n}"] = admath.polygamma, b
            value = f"polygamma(e{n},{operand(a)})"
            kind.append("?")
        else:
            known["size" if name == "abs" else name] = _function(name)
            second = f",{operand(b)}" if name == "atan2" else ""
            value = f"{'size' if name == 'abs' else name}({operand(a)}{second})"
            kind.append(
                kind[a] if name == "abs" else "float" if name in _PLAIN else "?"
            )
        if uses[n] == 1 and len(value) < _LONGEST and _is_next(tape, n):
            text[n] = f"({value})"
        else:
            lines.append(f" v{n}={value}")
    result = "".join(f"{operand(k)}," for k in places)
    # The objects are loaded as local variables, which is the fastest way.
    head = ",".join(["p", *(f"{name}={name}" for name in known)])
    source = "\n".join([f"def run({head}):", *lines, f" return ({result})", ""])
    space = {"__builtins__": {}, **known}
    exec(source, space)  # noqa: S102 - names and numbers; see the docstring
    run: Run = space["run"]
    return run


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _kind(value: Any) -> str:
    """Return what is known about the type of a constant.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if type(value) is float:
        return "float"
    return "real" if type(value) in (int, Fraction) else "?"


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _function(name: str) -> Callable[..., Any]:
    """Return the function of a plain number behind a recorded name.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if name == "abs":
        return abs
    chosen: Callable[..., Any] = getattr(math if name in _PLAIN else admath, name)
    return chosen


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _is_next(tape: Sequence[Operation], n: int) -> bool:
    """Return whether the next operation has the result ``n`` as an operand.

    A square and a sign write their operand twice, so they do not count.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if n + 1 == len(tape):
        return False
    name, a, b = tape[n + 1]
    if name in ("input", "constant", "sqr", "sign"):
        return False
    return n == a or (n == b and (name in _SIGNS or name == "atan2"))


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def square_of(value: Any) -> Any:
    """Return the square of an operand; an operand type may define its own.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    own = getattr(value, "square", None)
    return value * value if own is None else own()


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def sign_of(value: Any) -> Any:
    """Return the sign of an operand; an operand type may define its own.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    own = getattr(value, "sign", None)
    if own is not None:
        return own()
    return (value > 0) - (value < 0)


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def perform(name: str, a: Any, b: Any) -> Any:
    """Return the result of one recorded operation in the arithmetic of its operands.

    Args:
        name: Name of the operation.
        a: First operand.
        b: Second operand, exponent or order, depending on the operation.

    References:
        [REF-GRIEWANK-WALTHER-2008]. The recorded operation is performed.

    """
    match name:
        case "mul":
            return a * b
        case "add":
            return a + b
        case "sub":
            return a - b
        case "div":
            return a / b
        case "neg":
            return -a
        case "sqr":
            return square_of(a)
        case "pow":
            return a**b
        case "polygamma":
            return admath.polygamma(b, a)
        case "abs":
            return abs(a)
        case "sign":
            return sign_of(a)
        case "atan2":
            return admath.atan2(a, b)
    return getattr(admath, name)(a)


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def by_list(
    tape: Sequence[Operation],
    places: Sequence[int],
    number: Callable[[Any], Any],
    point: Sequence[Any],
) -> tuple[Any, ...]:
    """Return the results of recorded operations, performed one after the other.

    References:
        [REF-GRIEWANK-WALTHER-2008]. The recorded operations are performed.

    """
    values: list[Any] = []
    put = values.append
    for name, a, b in tape:
        if name == "mul":
            put(values[a] * values[b])
        elif name == "add":
            put(values[a] + values[b])
        elif name == "sub":
            put(values[a] - values[b])
        elif name == "div":
            put(values[a] / values[b])
        elif name == "input":
            put(point[a])
        elif name == "constant":
            put(number(b))
        elif name == "neg":
            put(-values[a])
        elif name == "sqr":
            put(square_of(values[a]))
        elif name == "pow":
            put(values[a] ** b)
        elif name == "polygamma":
            put(admath.polygamma(b, values[a]))
        elif name == "abs":
            put(abs(values[a]))
        elif name == "sign":
            put(sign_of(values[a]))
        elif name == "atan2":
            put(admath.atan2(values[a], values[b]))
        else:
            put(getattr(admath, name)(values[a]))
    return tuple([values[i] for i in places])


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def step_of(
    name: str, out: int, a: int, b: int, data: Any, called: list[Any], codes: Any
) -> Step | None:
    """Return one operation on floats for the compiled loops, or ``None``.

    Args:
        name: Name of the operation.
        out: Place of the result.
        a: Place of the first operand.
        b: Place of the second operand, or zero.
        data: Exponent of a power or order of a polygamma function.
        called: Python functions that the loop calls; new ones are added.
        codes: Numbers of the operations in the compiled module.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if name == "pow":
        if type(data) not in (int, float) or abs(data) > 2.0**53:
            return None
        if compiled_module("pow") is None:
            return None
        return codes["pow"], out, a, 0, 0, 0, 0, float(data)
    if name == "atan2" and compiled_module(name) is None:
        return None
    known = codes.get(name)
    if known is not None and name not in ("log", "exp", "sqrt"):
        return known, out, a, b, 0, 0, 0, 0.0
    index = compiled_function(name)
    if index is not None:
        return codes["function"], out, a, 0, index, 0, 0, 0.0
    if name == "polygamma":
        called.append(partial(admath.polygamma, data))
    else:
        called.append(_function(name))
    return codes["called"], out, a, 0, len(called) - 1, 0, 0, 0.0


@_equation("EQ-AD-GRAPH-002")
def compiled_program(
    tape: Sequence[Operation],
    places: Sequence[int],
    number: Callable[[Any], Any],
    dimension: int,
) -> Callable[[Sequence[Any]], tuple[Any, ...] | None] | None:
    """Return the compiled loop over recorded operations, if there is one.

    Operations on constants alone are performed here, once. A sign is an integer; a
    program that uses one otherwise than as a factor or a summand stays in Python.

    Args:
        tape: The operations: name and two operands.
        places: Positions of the results.
        number: Conversion of the constants to plain numbers.
        dimension: Number of inputs, used or not.

    Returns:
        A function of a tuple or list of floats, or ``None`` without compiled kernels or
        for a program that has to stay in Python. The function returns ``None`` if an
        operation needs Python, for example a division by zero.

    References:
        [EQ-AD-GRAPH-002], [EQ-LINALG-EXACT-001].

    """
    module = compiled_module("program")
    if module is None:
        return None
    codes = module.OPERATIONS
    constants: dict[int, Any] = {}
    signs: set[int] = set()
    numbers = [0.0] * len(tape)
    steps: list[Step] = []
    called: list[Any] = []
    inputs = [-1] * dimension
    for n, (name, a, b) in enumerate(tape):
        if name == "input":
            inputs[a] = n
            continue
        two = name in _SIGNS or name == "atan2"
        if name == "constant" or (a in constants and (not two or b in constants)):
            try:
                constants[n] = (
                    number(b)
                    if name == "constant"
                    else perform(name, constants[a], constants[b] if two else b)
                )
                numbers[n] = float(constants[n])
            except (ArithmeticError, TypeError, ValueError):
                return None
            if _kind(constants[n]) == "?":
                return None
            continue
        # A sign is an integer. It may only meet a float in one of the four operations.
        partners = {a, b} if two else {a}
        floats = partners - signs - set(constants)
        if partners & signs and not (name in _SIGNS and floats):
            return None
        if name == "sign":
            signs.add(n)
        step = step_of(name, n, a, b if two else 0, b, called, codes)
        if step is None:
            return None
        steps.append(step)
    if signs & set(places):
        return None
    run: Callable[[Sequence[Any]], tuple[Any, ...] | None] = module.Program(
        numbers=numbers,
        steps=steps,
        inputs=inputs,
        outputs=[-1 if k in constants else k for k in places],
        constants=tuple([constants.get(k) for k in places]),
        called=tuple(called),
        reference=partial(by_list, tape, places, number),
    )
    return run
