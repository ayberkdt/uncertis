"""Taylor coefficients of a recorded program along a curve.

When the inputs of a program are power series in one variable ``t``, so are its
outputs. The coefficients of every operation follow from those of its
arguments by one recurrence ([EQ-AD-TAYLOR-001]); order ``k`` of a product
costs ``k + 1`` multiplications. :class:`TaylorRecurrence` holds one list of
coefficients per operation of a :class:`~uncertis.numerics.autodiff.graph.Program`
and extends all of them by one order at a time. That is the form in which an
ordinary differential equation needs them: the coefficient ``k`` of
``y' = f(t, y)`` gives the coefficient ``k + 1`` of ``y``.

The coefficients may be of any type with the arithmetic operators and an
``admath`` rule. Floats give the Taylor method of numerical integration,
intervals its enclosure, truncated series in the initial state the expansion of
the flow.

Main entry points:
    ``TaylorRecurrence``: ``start`` and ``advance``.
    ``SolutionSeries``: the coefficients of the solution of a differential
        equation.
    ``univariate_coefficients``: the Taylor coefficients of a function of one
        variable at a point.

Assumptions:
    Every operation is analytic at the expansion point. The square root and a
    real power need an argument that is not zero there, ``abs`` one whose sign
    is known.

Common pitfalls:
    - The coefficients are ``f^(k)(t0) / k!``, not derivatives.

References:
    [EQ-AD-TAYLOR-001], [REF-GRIEWANK-WALTHER-2008], [REF-JORBA-ZOU-2005].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from operator import mul
from typing import Any, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled_module
from uncertis.numerics.autodiff._straight import Step as LoopStep
from uncertis.numerics.autodiff._straight import sign_of, square_of, step_of
from uncertis.numerics.autodiff.forward import admath
from uncertis.numerics.autodiff.graph import (
    UNARY_FUNCTIONS,
    ExpressionGraph,
    Program,
    _midpoint,
)

__all__ = [
    "SolutionSeries",
    "SpareRecurrences",
    "TaylorRecurrence",
    "univariate_coefficients",
]

Series = list[Any]
Step = Callable[[int], None]
#: Functions with a recurrence of their own; the others use the product of the
#: series of their slope and of the derivative of their argument.
_DIRECT = ("sqrt", "exp", "log")


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _expand_powers(graph: ExpressionGraph, a: int, n: int) -> int:
    """Return ``a**n`` for ``n >= 2`` as products of squares.

    The recurrence of a power divides by the argument; products do not.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if n == 1:
        return a
    half = _expand_powers(graph, a, n // 2)
    square = graph._node("sqr", (half,))
    return square if n % 2 == 0 else graph.mul(square, a)


@dataclass(frozen=True, slots=True)
class _Plan:
    """What the recurrences of a program consist of.

    Attributes:
        program: The recorded program.
        order: The operations in the order of their evaluation.
        static: Operations that do not depend on ``t``.
        replaced: Powers that are formed by products, and the last product of each.
        slopes: Operations that give the slopes of a function.
        changes: Operations whose coefficients ``k u_k`` are needed.

    References:
        [EQ-AD-TAYLOR-001].

    """

    program: Program
    order: list[int]
    static: set[int]
    replaced: dict[int, int]
    slopes: dict[int, tuple[int, ...]]
    changes: list[int]


class TaylorRecurrence:
    """The series of all operations of a program, extended order by order.

    Args:
        program: The recorded program.
        fixed: Positions of the inputs that do not depend on ``t``
            (parameters); operations on them alone are evaluated once.
        constant: Conversion of the constants of the program, as in
            :meth:`Program.evaluate`.

    Attributes:
        inputs: One list of coefficients per input; the caller appends to the
            lists of the inputs that depend on ``t`` before :meth:`advance`.
        outputs: One list of coefficients per output of the program.

    References:
        [EQ-AD-TAYLOR-001], [REF-GRIEWANK-WALTHER-2008].

    """

    __slots__ = (
        "_moving",
        "_plan",
        "_series",
        "_start",
        "_static",
        "_steps",
        "inputs",
        "outputs",
    )

    @_equation("EQ-AD-TAYLOR-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __init__(
        self,
        program: Program,
        *,
        fixed: Sequence[int] = (),
        constant: Callable[[Any], Any] = _midpoint,
    ) -> None:
        """Order the operations and build the recurrence of each.

        References:
            [EQ-AD-TAYLOR-001], [REF-GRIEWANK-WALTHER-2008].

        """
        graph = program.graph
        # Slopes and split powers are added until every rule has its operands.
        replaced: dict[int, int] = {}
        slopes: dict[int, tuple[int, ...]] = {}
        pending = list(program.outputs)
        while pending:
            for node in graph.live(pending):
                name = graph.names[node]
                if node in slopes or node in replaced:
                    continue
                if name == "pow" and isinstance(graph.data[node], int):
                    if graph.data[node] > 1:
                        base = graph.arguments[node][0]
                        replaced[node] = _expand_powers(graph, base, graph.data[node])
                elif name == "atan2":
                    slopes[node] = graph._partials(node)
                elif name in UNARY_FUNCTIONS and name not in _DIRECT:
                    argument = graph.arguments[node][0]
                    slopes[node] = (graph._slope(name, argument, node),)
            found = set(graph.live(pending))
            extra = [s for n in found if n in slopes for s in slopes[n]]
            extra += [replaced[n] for n in found if n in replaced]
            missing = [n for n in extra if n not in found]
            pending = [*pending, *missing] if missing else []
            if not missing:
                live = sorted(found)
        self._series: dict[int, Series] = {node: [] for node in live}
        still = set(fixed)
        static = set()
        for node in live:
            name = graph.names[node]
            if name == "constant" or (name == "input" and graph.data[node] in still):
                static.add(node)
            elif name != "input" and all(a in static for a in graph.arguments[node]):
                static.add(node)
        self.inputs: list[Series] = [[] for _ in range(program.dimension)]
        for node in live:
            if graph.names[node] == "input":
                self._series[node] = self.inputs[graph.data[node]]
        self.outputs: list[Series] = [self._series[v] for v in program.outputs]
        self._static = static
        self._start: list[tuple[Series, Callable[[], Any]]] = []
        self._steps: list[Step] = []
        # The series of k u_k, for the arguments of functions and for the
        # functions whose recurrence contains their own derivative.
        needs = {a for n in slopes for a in graph.arguments[n]}
        for node in live:
            name = graph.names[node]
            if name in ("exp", "pow") and node not in replaced:
                needs.add(graph.arguments[node][0])
            if name in ("log", "pow") and node not in replaced:
                needs.add(node)
        derivatives: dict[int, Series] = {n: [] for n in needs if n not in static}
        order = self._ordered(graph, live, replaced)
        self._plan = _Plan(program, order, static, replaced, slopes, list(derivatives))
        for node in order:
            series = self._series[node]
            if graph.names[node] != "input":
                self._start.append(
                    (series, self._first(graph, node, replaced, constant))
                )
                if node not in static:
                    self._steps.append(
                        self._rule(graph, node, replaced, slopes, derivatives)
                    )
            if node in derivatives:
                self._steps.append(self._change(derivatives[node], series))
        self._moving = [*derivatives.values(), *self._series.values()]

    @staticmethod
    @_equation("EQ-AD-TAYLOR-001")
    def _change(derivative: Series, series: Series) -> Step:
        """Return the step that appends ``k u_k`` to a derivative.

        References:
            [EQ-AD-TAYLOR-001]. One coefficient is evaluated.

        """
        return lambda k: derivative.append(k * series[k])

    @staticmethod
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _ordered(
        graph: ExpressionGraph, live: list[int], replaced: dict[int, int]
    ) -> list[int]:
        """Return the nodes so that a split power follows its products.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

        """
        if not replaced:
            return live
        done: set[int] = set()
        order: list[int] = []
        for root in live:
            waiting = [root]
            while waiting:
                node = waiting[-1]
                if node in done:
                    waiting.pop()
                    continue
                before = [replaced[node]] if node in replaced else graph.arguments[node]
                open_ = [a for a in before if a not in done]
                if open_:
                    waiting.extend(open_)
                    continue
                done.add(node)
                order.append(node)
                waiting.pop()
        return order

    @_equation("EQ-AD-TAYLOR-001")
    def _first(
        self,
        graph: ExpressionGraph,
        node: int,
        replaced: dict[int, int],
        constant: Callable[[Any], Any],
    ) -> Callable[[], Any]:
        """Return the evaluation of the coefficient of order zero.

        References:
            [EQ-AD-TAYLOR-001]. The operation itself is performed.

        """
        name, series = graph.names[node], self._series
        if name == "constant":
            value = constant(graph.data[node])
            return lambda: value
        if node in replaced:
            source = series[replaced[node]]
            return lambda: source[0]
        u = series[graph.arguments[node][0]]
        if len(graph.arguments[node]) == 2:
            v = series[graph.arguments[node][1]]
            rules: dict[str, Callable[[], Any]] = {
                "add": lambda: u[0] + v[0],
                "sub": lambda: u[0] - v[0],
                "mul": lambda: u[0] * v[0],
                "div": lambda: u[0] / v[0],
                "atan2": lambda: admath.atan2(u[0], v[0]),
            }
            return rules[name]
        if name == "pow":
            exponent = graph.data[node]
            return lambda: u[0] ** exponent
        if name == "polygamma":
            order = graph.data[node]
            return lambda: admath.polygamma(order, u[0])
        rules = {
            "neg": lambda: -u[0],
            "sqr": lambda: square_of(u[0]),
            "abs": lambda: abs(u[0]),
            "sign": lambda: sign_of(u[0]),
        }
        if name in rules:
            return rules[name]
        function = getattr(admath, name)
        return lambda: function(u[0])

    @_equation("EQ-AD-TAYLOR-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _rule(
        self,
        graph: ExpressionGraph,
        node: int,
        replaced: dict[int, int],
        slopes: dict[int, tuple[int, ...]],
        derivatives: dict[int, Series],
    ) -> Step:
        """Return the recurrence that appends the coefficient of order ``k >= 1``.

        Equation:
            [EQ-AD-TAYLOR-001].

        References:
            [EQ-AD-TAYLOR-001], [REF-GRIEWANK-WALTHER-2008].

        """
        name, series, static = graph.names[node], self._series, self._static
        w = series[node]
        if node in replaced:
            source = series[replaced[node]]
            return lambda k: w.append(source[k])
        a = graph.arguments[node][0]
        u = series[a]
        if len(graph.arguments[node]) == 2 and name != "atan2":
            b = graph.arguments[node][1]
            v = series[b]
            if name == "add":
                if a in static:
                    return lambda k: w.append(v[k])
                if b in static:
                    return lambda k: w.append(u[k])
                return lambda k: w.append(u[k] + v[k])
            if name == "sub":
                if a in static:
                    return lambda k: w.append(-v[k])
                if b in static:
                    return lambda k: w.append(u[k])
                return lambda k: w.append(u[k] - v[k])
            if name == "mul":
                if a in static:
                    return lambda k: w.append(u[0] * v[k])
                if b in static:
                    return lambda k: w.append(u[k] * v[0])
                return lambda k: w.append(sum(map(mul, u, v[k::-1])))
            if b in static:
                return lambda k: w.append(u[k] / v[0])
            if a in static:
                return lambda k: w.append(
                    -(sum(map(mul, v[1:], w[k - 1 :: -1])) / v[0])
                )
            return lambda k: w.append(
                (u[k] - sum(map(mul, v[1:], w[k - 1 :: -1]))) / v[0]
            )
        if name == "atan2":
            changes = [
                (derivatives[c], series[s])
                for c, s in zip(graph.arguments[node], slopes[node], strict=True)
                if c in derivatives
            ]
            return lambda k: w.append(
                sum(sum(map(mul, d, _padded(s, k)[::-1])) for d, s in changes) / k
            )
        if name == "neg":
            return lambda k: w.append(-u[k])
        if name == "sqr":
            return lambda k: w.append(
                2 * sum(map(mul, u[: (k + 1) // 2], u[k : k // 2 : -1]))
                + (0 if k % 2 else square_of(u[k // 2]))
                if k > 1
                else 2 * (u[0] * u[1])
            )
        if name == "abs":
            return lambda k: w.append(_known_sign(u[0]) * u[k])
        if name == "sign":
            return lambda k: w.append(0 * u[k])
        if name == "sqrt":
            return lambda k: w.append(
                (u[k] - sum(map(mul, w[1:], w[k - 1 : 0 : -1]))) / (2 * w[0])
            )
        if name == "log":
            own = derivatives[node]
            return lambda k: w.append(
                (u[k] - sum(map(mul, own, u[k - 1 : 0 : -1])) / k) / u[0]
            )
        if name in ("lgamma", "polygamma"):
            return _composed(w, u, -1 if name == "lgamma" else graph.data[node])
        change = derivatives[a]
        if name == "exp":
            return lambda k: w.append(sum(map(mul, change, w[::-1])) / k)
        if name == "pow":
            r, own = graph.data[node], derivatives[node]
            return lambda k: w.append(
                (
                    r * sum(map(mul, change, w[::-1]))
                    - sum(map(mul, own, u[k - 1 : 0 : -1]))
                )
                / (k * u[0])
            )
        slope = series[slopes[node][0]]
        if slopes[node][0] in static:
            return lambda k: w.append(slope[0] * u[k])
        return lambda k: w.append(sum(map(mul, change, slope[k - 1 :: -1])) / k)

    @_equation("EQ-AD-TAYLOR-001")
    def start(self, values: Sequence[Any]) -> None:
        """Set the inputs at ``t = t0`` and evaluate the program there.

        Args:
            values: One operand per input.

        References:
            [EQ-AD-TAYLOR-001]. The coefficients of order zero are evaluated.

        """
        for series in self._moving:
            series.clear()
        for series, value in zip(self.inputs, values, strict=True):
            series.clear()
            series.append(value)
        for series, evaluate in self._start:
            series.append(evaluate())

    @_equation("EQ-AD-TAYLOR-001")
    def advance(self, k: int) -> None:
        """Append the coefficients of order ``k`` of all operations.

        Args:
            k: The next order; the inputs that depend on ``t`` already hold
                their coefficient of this order.

        References:
            [EQ-AD-TAYLOR-001]. One step of every recurrence is performed.

        """
        for step in self._steps:
            step(k)


@_equation("EQ-AD-TAYLOR-001")
@_equation("EQ-NUM-POLYGAMMA-001")
def _composed(series: Series, inner: Series, order: int) -> Step:
    """Return the rule of ``log Gamma`` (order -1) and of its derivatives.

    Their slopes never close, so the powers of the change of the argument are carried
    along: the coefficient ``k`` is the sum over ``j`` of the derivative ``j`` over
    ``j!`` times the coefficient ``k`` of the power ``j``.

    References:
        [EQ-AD-TAYLOR-001], [EQ-NUM-POLYGAMMA-001].

    """
    slopes: Series = []
    powers: list[Series] = []

    @_equation("EQ-AD-TAYLOR-001")
    def advance(k: int) -> None:
        """Append the coefficient ``k``.

        References:
            [EQ-AD-TAYLOR-001].

        """
        if k == 1:
            slopes.clear()
            powers.clear()
        slopes.append(admath.polygamma(order + k, inner[0]) / math.factorial(k))
        # powers[j] holds the coefficients 0, 1, ... of the power j + 1.
        for j, power in enumerate(powers):
            if j == 0:
                power.append(inner[k])
            else:
                below = powers[j - 1]
                power.append(sum(inner[i] * below[k - i] for i in range(1, k)))
        fresh: Series = [0.0] * k
        fresh.append(inner[1] if k == 1 else inner[1] * powers[k - 2][k - 1])
        powers.append(fresh)
        series.append(
            sum(s * power[k] for s, power in zip(slopes, powers, strict=True))
        )

    return advance


class SpareRecurrences:
    """The recurrences of one program, for any number of threads.

    A :class:`TaylorRecurrence` keeps the coefficients of the run in progress, so two
    threads must not use the same one. Here every thread borrows one that is idle; a new
    one is made if there is none.

    Args:
        make: Builds the recurrences.

    References:
        [REF-UNCERTIS-API].

    """

    __slots__ = ("_idle", "_make")

    @_source("REF-UNCERTIS-API", where=None, relation="background")
    def __init__(self, make: Callable[[], TaylorRecurrence]) -> None:
        """Start with one.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        self._make = make
        self._idle = [make()]

    @contextmanager
    @_source("REF-UNCERTIS-API", where=None, relation="background")
    def borrowed(self) -> Iterator[TaylorRecurrence]:
        """Lend recurrences that nobody else uses until the end of the block.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        try:
            one = self._idle.pop()
        except IndexError:
            one = self._make()
        try:
            yield one
        finally:
            self._idle.append(one)


class SolutionSeries:
    """Taylor coefficients in time of the solutions of ``y' = f(t, y)``.

    The coefficient ``k`` of the right-hand side divided by ``k + 1`` is the
    coefficient ``k + 1`` of the state, so one pass over the program per order
    is enough.

    Args:
        program: The recorded right-hand side with one output per state.
        states: Positions of the states among the inputs, in the order of the
            outputs.
        time: Position of the time among the inputs, if there is one. All
            other inputs are parameters.
        constant: Conversion of the constants of the program, as in
            :meth:`Program.evaluate`.

    References:
        [EQ-AD-TAYLOR-001], [REF-JORBA-ZOU-2005].

    """

    __slots__ = ("_compiled", "_constant", "_plan", "_spare", "_states", "_time")

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def __init__(
        self,
        program: Program,
        *,
        states: Sequence[int],
        time: int | None = None,
        constant: Callable[[Any], Any] = _midpoint,
    ) -> None:
        """Build the recurrences of the right-hand side.

        Raises:
            ValueError: If the numbers of states and outputs differ.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        if len(states) != len(program.outputs):
            raise ValueError("the right-hand side needs one value per state")
        moving = {*states, *(() if time is None else (time,))}
        fixed = [i for i in range(program.dimension) if i not in moving]
        self._spare = SpareRecurrences(
            partial(TaylorRecurrence, program, fixed=fixed, constant=constant)
        )
        with self._spare.borrowed() as recurrence:
            self._plan = recurrence._plan
        self._states = tuple(states)
        self._time = time
        self._constant = constant
        self._compiled: Any = None

    @_equation("EQ-AD-TAYLOR-001")
    @_source("REF-JORBA-ZOU-2005", where="Section 2", relation="background")
    def expand(self, values: Sequence[Any], order: int) -> list[Series]:
        """Return the coefficients ``0 .. order`` of every state.

        Args:
            values: One operand per input of the program at the start: time,
                states and parameters.
            order: Highest order.

        Returns:
            One list per state.

        Equation:
            [EQ-AD-TAYLOR-001].

        References:
            [EQ-AD-TAYLOR-001], [REF-JORBA-ZOU-2005, Section 2].

        """
        quick = self.compiled
        if quick is not None:
            found: list[Series] | None = quick.expand(values, order)
            if found is not None:
                return found
        return self._in_python(values, order)

    @property
    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def compiled(self) -> Any | None:
        """The recurrences as an object of the compiled module, or ``None``.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        if compiled_module("series") is None:  # The kernels may be on later.
            return None
        if self._compiled is None:
            self._compiled = _compiled_series(self) or False
        return self._compiled or None

    @_equation("EQ-AD-TAYLOR-001")
    def _in_python(self, values: Sequence[Any], order: int) -> list[Series]:
        """Return the coefficients of every state from the recurrences in Python.

        References:
            [EQ-AD-TAYLOR-001].

        """
        with self._spare.borrowed() as recurrence:
            recurrence.start(values)
            states = [recurrence.inputs[i] for i in self._states]
            clock = None if self._time is None else recurrence.inputs[self._time]
            # The time as a series: t, 1, 0, 0, ... in the arithmetic of the values.
            plain = clock is not None and type(values[cast(int, self._time)]) is float
            one, nothing = (1.0, 0.0) if plain else (1, 0)
            pairs = list(zip(states, recurrence.outputs, strict=True))
            for k in range(order):
                if k:
                    recurrence.advance(k)
                nil = 0 * values[self._states[0]]
                for state, slope in pairs:
                    # An operation on constants alone has no coefficient above zero.
                    state.append(slope[k] / (k + 1) if k < len(slope) else nil)
                if clock is not None:
                    clock.append(one if k == 0 else nothing)
            return [list(state) for state in states]


@_equation("EQ-AD-TAYLOR-001")
def _compiled_series(solution: SolutionSeries) -> Any | None:
    """Return the compiled loop over the recurrences of a solution, if there is one.

    The recurrences stay in Python for functions whose slopes never close.

    References:
        [EQ-AD-TAYLOR-001], [EQ-LINALG-EXACT-001].

    """
    module, plan = compiled_module("series"), solution._plan
    if module is None or solution._constant is not _midpoint:
        return None
    graph, codes = plan.program.graph, module.OPERATIONS
    place = {node: k for k, node in enumerate(plan.order)}
    change = {node: len(place) + k for k, node in enumerate(plan.changes)}
    numbers = [0.0] * (len(place) + len(change))
    inputs = [-1] * plan.program.dimension
    starts: list[LoopStep] = []
    steps: list[LoopStep] = []
    called: list[Any] = []
    for node in plan.order:
        name, k = graph.names[node], place[node]
        own = graph.arguments[node]
        a = place[own[0]] if own else 0
        b = place[own[1]] if len(own) > 1 else 0
        fixed = sum(1 << j for j, c in enumerate(own[:2]) if c in plan.static)
        step: LoopStep | None = None
        if name == "input":
            inputs[graph.data[node]] = k
        elif name == "constant":
            value = solution._constant(graph.data[node])
            if type(value) not in (int, float) or abs(value) > 2.0**53:
                return None
            numbers[k] = float(value)
        elif node in plan.replaced:
            step = (codes["copy"], k, place[plan.replaced[node]], 0, 0, 0, 0, 0.0)
            starts.append(step)
        else:
            first = step_of(name, k, a, b, graph.data[node], called, codes)
            if first is None:
                return None
            starts.append(first)
            changes = [change.get(c, 0) for c in own]
            if name in ("add", "sub", "mul", "div", "neg", "sqr", "abs", "sign"):
                step = (codes[name], k, a, b, 0, 0, fixed, 0.0)
            elif name == "atan2":
                first_slope, second_slope = (place[s] for s in plan.slopes[node])
                missing = sum(1 << j for j, c in enumerate(own) if c not in change)
                step = (
                    codes[name],
                    k,
                    changes[0],
                    changes[1],
                    first_slope,
                    second_slope,
                    missing,
                    0.0,
                )
            elif name == "sqrt":
                step = (codes[name], k, a, 0, 0, 0, 0, 0.0)
            elif name == "log":
                step = (codes[name], k, a, 0, change.get(node, 0), 0, 0, 0.0)
            elif name == "exp":
                step = (codes[name], k, a, 0, changes[0], 0, 0, 0.0)
            elif name == "pow":
                power, itself = float(graph.data[node]), change.get(node, 0)
                step = (codes[name], k, a, 0, changes[0], itself, 0, power)
            elif node in plan.slopes:
                slope = plan.slopes[node][0]
                still, b = 2 if slope in plan.static else 0, place[slope]
                step = (codes["composed"], k, a, b, changes[0], 0, still, 0.0)
        if step is not None and node not in plan.static:
            steps.append(step)
        elif name not in ("input", "constant") and node not in plan.static:
            return None
        if node in change:
            steps.append((codes["change"], change[node], k, 0, 0, 0, 0, 0.0))
    # A state that the right-hand side does not contain still has a series.
    for position in solution._states:
        if inputs[position] < 0:
            inputs[position] = len(numbers)
            numbers.append(0.0)
    moving = [place[n] for n in plan.order if n not in plan.static]
    return module.Series(
        numbers=numbers,
        starts=starts,
        steps=steps,
        inputs=inputs,
        states=[inputs[position] for position in solution._states],
        slopes=[place[node] for node in plan.program.outputs],
        clock=-1 if solution._time is None else inputs[solution._time],
        moving=[*moving, *change.values()],
        called=tuple(called),
        reference=solution._in_python,
    )


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _padded(series: Series, k: int) -> Series:
    """Return the first ``k`` coefficients, with zeros after a constant.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    return series[:k] if len(series) >= k else [*series, *([0] * (k - len(series)))]


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _known_sign(value: Any) -> int:
    """Return the sign of an operand that is certainly not zero.

    Raises:
        ValueError: If the operand is or may be zero, where ``abs`` has no
            Taylor series.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No mathematical equation is evaluated.

    """
    if value > 0:
        return 1
    if value < 0:
        return -1
    raise ValueError("abs has no Taylor series at zero")


@_equation("EQ-AD-TAYLOR-001")
def univariate_coefficients(
    program: Program,
    point: Any,
    order: int,
    *,
    constant: Callable[[Any], Any] = _midpoint,
) -> list[Series]:
    """Return the Taylor coefficients of a program of one variable.

    Args:
        program: A program with one input.
        point: The expansion point, in the arithmetic of the coefficients. With
            an interval, coefficient ``k`` contains ``f^(k)(x)/k!`` for all
            ``x`` in it.
        order: Highest order.
        constant: Conversion of the constants of the program.

    Returns:
        One list of ``order + 1`` coefficients per output. A constant output
        has a shorter list.

    Raises:
        ValueError: If the program has more than one input.

    Equation:
        [EQ-AD-TAYLOR-001].

    References:
        [EQ-AD-TAYLOR-001]. The recurrences are run along ``x + t``.

    """
    if program.dimension != 1:
        raise ValueError("a program of one variable is needed")
    recurrence = TaylorRecurrence(program, constant=constant)
    recurrence.start([point])
    for k in range(1, order + 1):
        recurrence.inputs[0].append(point * 0 + (1 if k == 1 else 0))
        recurrence.advance(k)
    return recurrence.outputs
