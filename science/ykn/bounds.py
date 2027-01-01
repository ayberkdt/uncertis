"""Read the numeric bounds of a condition from the check that it quotes.

An executable condition quotes the line of the code that checks it
(``x_condition_basis``). When that line compares a number with a fixed value, the
condition can say so in numbers (``constraints``), and YKN can compare the inputs
of two methods. This program reads the bounds from the code:

- a test that raises is read from its syntax tree: ``if n < 2: raise ...`` gives
  ``n >= 2``;
- a checking function such as ``_positive(x, "x")`` is called with numbers on both
  sides of every boundary, which is found by bisection;
- a call that hands an input on unchanged, such as ``_solve(a, tolerance=tolerance)``,
  has the bounds that the called function puts on it in every call.

    python science/ykn/bounds.py             # stated bounds against the code
    python science/ykn/bounds.py --words     # also the bounds left in words

A name other than that of a parameter counts as the parameter only when it holds the
parameter or what a checking function returned unchanged. Every other line is left
out with a reason; nothing is guessed.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import inspect
import json
import math
import re
import sys
import unicodedata
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from fractions import Fraction
from functools import cache
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

#: A comparison with the sides exchanged, and a comparison that does not hold.
_MIRRORED = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "=="}
_HOLDS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "=="}
_FAILS = {ast.Lt: ">=", ast.LtE: ">", ast.Gt: "<=", ast.GtE: "<", ast.NotEq: "=="}

#: Numbers with which a check is called; fractions first show if it takes them.
_REAL = (
    *(-1e300, -1e6, -100.0, -2.5, -2.0, -1.5, -1.0, -0.5, -1e-9, -1e-300, 0.0, 1e-300),
    *(1e-12, 1e-9, 1e-6, 1e-3, 0.01, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.99, 1.0),
    *(1.5, 2.0, 2.5, 3.0, 3.5, 10.5, 100.5, 1e6 + 0.5, 1e12, 1e300),
)
_WHOLE = (*range(-6, 130), 255, 256, 999, 1000, 1001, 4096, 10**4, 65536, 10**5, 10**6)
#: Larger numbers, for a function that returns its argument and so builds nothing of
#: that size.
_LARGE = (10**7, 10**8, 10**9)
#: Arguments with which a function is called to see whether it returns them unchanged.
_SAMPLES = (
    3,
    30,
    0.5,
    0.05,
    2.5,
    1,
    0,
    -1.5,
    (0.5, 1.5, 2.5),
    (1, 2, 3),
    (0.5, 0.2, 0.5),
)
#: A bound with larger integers than this is left to the sentence of the condition.
_LARGEST = 10**9


class NoBound(ValueError):
    """The quoted line states no bound that can be read."""


@dataclass(frozen=True)
class Bound:
    """A comparison of a weighted sum of inputs with a number.

    ``terms`` holds pairs of an input and its weight; the first weight is 1. The
    input ``len(x)`` is the number of entries of the parameter ``x``. ``whole`` says
    whether the check accepts whole numbers only, and is ``None`` when it does not
    show that.
    """

    terms: tuple[tuple[str, Fraction], ...]
    op: str
    value: Fraction
    whole: bool | None = None

    @classmethod
    def of(
        cls, terms: Mapping[str, Any], op: str, value: Any, whole: bool | None = None
    ) -> Bound:
        """Write a comparison in one form, whatever its sign and scale."""
        names = sorted(name for name, weight in terms.items() if weight)
        if not names:
            raise NoBound("no input in the comparison")
        scale = Fraction(terms[names[0]])
        pairs = tuple((name, Fraction(terms[name]) / scale) for name in names)
        return cls(
            pairs, op if scale > 0 else _MIRRORED[op], Fraction(value) / scale, whole
        )

    @property
    def names(self) -> frozenset[str]:
        """Inputs in the comparison."""
        return frozenset(name for name, _ in self.terms)

    def rounded(self) -> Bound:
        """For one whole number, the same bound with ``>=`` or ``<=``."""
        if len(self.terms) > 1 or self.op == "==":
            return Bound(self.terms, self.op, self.value)
        low, top = math.floor(self.value), math.ceil(self.value)
        edges = {">": (">=", low + 1), ">=": (">=", top)}
        edges |= {"<": ("<=", top - 1), "<=": ("<=", low)}
        op, value = edges[self.op]
        return Bound(self.terms, op, Fraction(value))

    def constraint(self) -> dict[str, Any]:
        """Return the comparison as YKN writes it, with integers only."""
        scale = math.lcm(
            self.value.denominator, *(weight.denominator for _, weight in self.terms)
        )
        terms = {name: int(weight * scale) for name, weight in self.terms}
        value = int(self.value * scale)
        if max(abs(value), *map(abs, terms.values())) > _LARGEST:
            raise NoBound("the bound needs large integers")
        return {"terms": terms, "op": self.op, "value": value}

    def __str__(self) -> str:
        """Write the comparison on one line."""
        left = " + ".join(
            name if weight == 1 else f"{weight}*{name}" for name, weight in self.terms
        )
        return f"{left} {self.op} {self.value}"


def _squash(text: str) -> str:
    """Write a quote without layout: characters without space."""
    return "".join(text.split())


def _letters(text: str) -> str:
    """Letters and digits only, as ``tests/test_ykn_contracts.py`` compares quotes."""
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKD", text).lower())


def resolve(symbol: str) -> Any:
    """Import ``package.module.name`` or ``package.module.Class.name``."""
    parts = symbol.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            target: Any = import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for part in parts[cut:]:
            owner, target = target, getattr(target, part)
            if isinstance(owner, type):
                target = inspect.getattr_static(owner, part)
        target = getattr(target, "fget", None) or getattr(target, "__func__", target)
        return inspect.unwrap(getattr(target, "func", target))
    raise ImportError(symbol)


class Source:
    """Functions of one module, with the text of their statements."""

    def __init__(self, module: ModuleType) -> None:
        """Parse the module."""
        text = inspect.getsource(module)
        self.module = module
        self.rows = [row.encode() for row in text.splitlines(keepends=True)]
        self.functions: dict[str, list[ast.FunctionDef]] = defaultdict(list)
        self.private: dict[str, str] = {}
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.FunctionDef):
                self.functions[node.name].append(node)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                package, _, last = node.module.rpartition(".")
                near = module.__name__.startswith(f"{package}.")
                if near and last.startswith("_") and package:
                    for name in node.names:
                        self.private[name.asname or name.name] = node.module
        self._statements: dict[int, list[tuple[ast.stmt, str]]] = {}

    def text(self, node: ast.AST) -> str:
        """Return the source of a node."""
        first, last = node.lineno - 1, node.end_lineno - 1  # type: ignore[attr-defined]
        start, stop = node.col_offset, node.end_col_offset  # type: ignore[attr-defined]
        if first == last:
            return self.rows[first][start:stop].decode()
        between = b"".join(self.rows[first + 1 : last])
        return (self.rows[first][start:] + between + self.rows[last][:stop]).decode()

    def statements(self, function: ast.FunctionDef) -> list[tuple[ast.stmt, str]]:
        """Return the statements of a function in order, with their text.

        Of a compound statement the text ends with the first statement of its body,
        because a quote of a test often goes on to its ``raise``.
        """
        key = id(function)
        if key not in self._statements:
            found = [
                node
                for node in ast.walk(function)
                if isinstance(node, ast.stmt)
                and not isinstance(node, (ast.FunctionDef, ast.ClassDef))
            ]
            found.sort(key=lambda node: (node.lineno, node.col_offset))
            self._statements[key] = [(node, self._head(node)) for node in found]
        return self._statements[key]

    def _head(self, node: ast.stmt) -> str:
        """Return the text of a statement without the rest of its body."""
        body = getattr(node, "body", None)
        if not body:
            return self.text(node)
        whole, last = self.text(node), self.text(body[0])
        at = whole.find(
            last, len(self.text(node.test)) if isinstance(node, ast.If) else 0
        )
        return whole[: at + len(last)] if at >= 0 else whole


@cache
def _source(module: str) -> Source:
    """Return the parsed source of a module, read once."""
    return Source(import_module(module))


#: A function of the library and the module that holds it.
Place = tuple[Source, ast.FunctionDef]


@cache
def _places(target: Any) -> tuple[Place, ...]:
    """Return a method and the functions near it that it calls, itself first."""
    source = _source(target.__module__)
    line = target.__code__.co_firstlineno
    own = [
        node
        for node in source.functions[target.__name__]
        if min([node.lineno, *(d.lineno for d in node.decorator_list)])
        <= line
        <= (node.end_lineno or node.lineno)
    ]
    if not own:
        raise NoBound("the function was not found in its module")
    found: list[Place] = [(source, own[0])]
    for here, function in found:
        for node in ast.walk(function):
            if isinstance(node, ast.Name):
                home = here
                if node.id in here.private and node.id not in here.functions:
                    home = _source(here.private[node.id])
                for other in home.functions.get(node.id, ()):
                    if not any(other is known for _, known in found):
                        found.append((home, other))
    return tuple(found)


def _quoted(places: Iterable[Place], quote: str) -> tuple[Place, ast.stmt]:
    """Find the statement that holds a quote; for a ``raise`` the test above it."""
    near = list(places)
    for form in (_squash, _letters):
        wanted = form(quote)
        for source, function in near:
            hits = [
                (len(text), number)
                for number, (_, text) in enumerate(source.statements(function))
                if wanted in form(text)
            ]
            if not hits:
                continue
            statement = source.statements(function)[min(hits)[1]][0]
            if isinstance(statement, ast.Raise):
                for outer, _ in source.statements(function):
                    if isinstance(outer, ast.If) and statement in outer.body:
                        return (source, function), outer
            return (source, function), statement
    raise NoBound("the quote was not found")


class Check:
    """One quoted statement of a function, with what its names stand for."""

    def __init__(self, place: Place, statement: ast.stmt) -> None:
        """Follow the parameters through the statements before the quoted one."""
        self.source, self.function = place
        self.statement = statement
        self.globals = dict(vars(self.source.module))
        arguments = self.function.args
        parameters = (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        #: Parameters that only hold a text, such as the name for a message.
        self.texts = {
            argument.arg: "x"
            for argument in parameters
            if argument.annotation and ast.unparse(argument.annotation) == "str"
        }
        self.parameters = [argument.arg for argument in parameters]
        self.names = {name: name for name in self.parameters}
        #: The last call that checked a parameter, with the name of its argument.
        self.checked: dict[str, tuple[ast.expr, str]] = {}
        self._follow(self.function.body)
        self.names = {name: held for name, held in self.names.items() if held}

    def evaluate(self, node: ast.expr, values: Mapping[str, Any]) -> Any:
        """Compute an expression of the module with values for its local names."""
        code = compile(ast.Expression(node), "<check>", "eval")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return eval(code, self.globals, {**self.texts, **values})

    def _follow(self, block: Iterable[ast.stmt]) -> bool:
        """Follow a block up to the quoted statement, and say whether it was there.

        ``names`` then tells which names hold a parameter. A name set to a constant
        is a default and has the entry "".
        """
        for node in block:
            if node is self.statement:
                return True
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    self._assign(target, node.value)
            elif isinstance(node, ast.If):
                before = dict(self.names)
                if self._follow(node.body):
                    return True
                after, self.names = self.names, before
                if self._follow(node.orelse):
                    return True
                ends = [
                    bool(part) and isinstance(part[-1], (ast.Raise, ast.Return))
                    for part in (node.body, node.orelse)
                ]
                if ends[1]:
                    self.names = after
                elif not ends[0]:
                    self._join(after)
            else:
                self._forget(node)
                for part in ("body", "orelse", "finalbody"):
                    if self._follow(getattr(node, part, [])):
                        return True
                self._forget(node)
        return False

    def _join(self, other: Mapping[str, str]) -> None:
        """Keep the names that hold the same parameter after both branches."""
        for name in {*self.names, *other}:
            held = {self.names.get(name), other.get(name)} - {""}
            if len(held) > 1 or None in held:
                self.names.pop(name, None)
            else:
                self.names[name] = held.pop() if held else ""

    def _forget(self, node: ast.stmt) -> None:
        """Drop the names that a loop or another compound statement sets."""
        for part in ast.walk(node):
            if isinstance(part, ast.Name) and isinstance(
                part.ctx, (ast.Store, ast.Del)
            ):
                self.names.pop(part.id, None)

    def _assign(self, target: ast.expr, value: ast.expr | None) -> None:
        """Note what a target receives, entry by entry for tuples of equal length."""
        if isinstance(target, ast.Name):
            held = "" if isinstance(value, ast.Constant) else self._parameter(value)
            if held is None:
                self.names.pop(target.id, None)
            else:
                self.names[target.id] = held
        elif isinstance(target, (ast.Tuple, ast.List)):
            entries: list[ast.expr | None] = [None] * len(target.elts)
            if isinstance(value, ast.Tuple) and len(value.elts) == len(target.elts):
                entries = list(value.elts)
            for part, entry in zip(target.elts, entries, strict=True):
                self._assign(part, entry)

    def _parameter(self, value: ast.expr | None) -> str | None:
        """Return the parameter that an expression leaves unchanged."""
        if isinstance(value, ast.IfExp):  # x = default if given is None else given
            for side in (value.orelse, value.body):
                if isinstance(side, (ast.Name, ast.Call)):
                    return self._parameter(side)
        if isinstance(value, ast.Name):
            return self.names.get(value.id)
        if isinstance(value, ast.Call) and not isinstance(value.func, ast.Attribute):
            inside = self._locals(value)
            if len(inside) == 1:
                (name,) = inside
                if self.names.get(name) and self._unchanged(value, name):
                    self.checked[self.names[name]] = value, name
                    return self.names[name]
        return None

    def _locals(self, node: ast.AST) -> set[str]:
        """Names in an expression that the module does not define."""
        return {
            part.id
            for part in ast.walk(node)
            if isinstance(part, ast.Name)
            and part.id not in self.texts
            and (
                part.id in self.names
                or not (part.id in self.globals or hasattr(builtins, part.id))
            )
        }

    def _unchanged(self, call: ast.expr, name: str) -> bool:
        """Whether a call returns its argument for every sample that it accepts."""
        seen = False
        converts = isinstance(call, ast.Call) and ast.unparse(call.func) == "int"
        for sample in _SAMPLES:
            if converts and not isinstance(sample, int):
                continue
            try:
                value = self.evaluate(call, {name: sample})
                if isinstance(sample, tuple):
                    same = not isinstance(value, str) and tuple(value) == sample
                else:
                    same = not isinstance(value, (bool, str)) and value == sample
            except Exception:
                continue
            if not same:
                return False
            seen = True
        return seen

    def _harmless(self, call: ast.expr, name: str) -> bool:
        """Whether a call only checks: it returns nothing or its argument."""
        if self._unchanged(call, name):
            return True
        answers = []
        for sample in (3, 0.5):
            try:
                answers.append(self.evaluate(call, {name: sample}))
            except Exception:
                continue
        return bool(answers) and all(answer is None for answer in answers)

    def bounds(self, quote: str, *, computing: bool = False) -> list[Bound]:
        """Return the bounds that the statement puts on the parameters.

        With ``computing`` a quoted function that does more than to check its input
        is called too.
        """
        if isinstance(self.statement, ast.If):
            if not any(isinstance(node, ast.Raise) for node in self.statement.body):
                raise NoBound("the test does not raise")
            found: list[Bound] = []
            self._read(self.statement.test, False, found)
            if not found:
                raise NoBound("the test compares no input with a number")
            return found
        wanted = _letters(quote)
        found: list[Bound] = []
        reason = NoBound(
            f"no check of one input in the {type(self.statement).__name__}"
        )
        for call, name in self._calls(quote):
            # A function that computes with its input can need long for a large
            # number, so it is called only when its source shows too little.
            if computing or self._harmless(call, name):
                try:
                    found += self._probe(call, name)
                except NoBound as error:
                    reason = error
        for call in _every_time(self.statement):
            text = _letters(self.source.text(call))
            if wanted in text or text in wanted:
                for _, bounds in self.handed(call).values():
                    found += bounds
        if not found:
            raise reason
        return list({str(bound): bound for bound in reversed(found)}.values())[::-1]

    def handed(
        self, call: ast.Call, depth: int = 3
    ) -> dict[str, tuple[ast.expr, list[Bound]]]:
        """Return the bounds of a called function on the inputs it gets unchanged.

        The keys are the names of its parameters that get them, and each entry holds
        the argument of the call and the bounds on the input.
        """
        if not depth or any(isinstance(part, ast.Starred) for part in call.args):
            return {}
        try:
            target = inspect.unwrap(self.evaluate(call.func, {}))
        except Exception:  # a local name, or super() outside of its method
            return {}
        package = self.source.module.__name__.partition(".")[0]
        if not (inspect.isfunction(target) or isinstance(target, type)):
            return {}
        if target.__module__.split(".")[0] != package:
            return {}
        words = {word.arg: word.value for word in call.keywords if word.arg}
        try:
            signature = inspect.signature(target)
            given = signature.bind_partial(*call.args, **words).arguments
        except (TypeError, ValueError):
            return {}
        names, fixed = {}, {}
        for name, parameter in signature.parameters.items():
            value = given.get(name, parameter.default)
            if isinstance(value, ast.expr):
                if mine := self._parameter(value):
                    names |= {name: mine, f"len({name})": f"len({mine})"}
                    continue
                try:
                    fixed[name] = self._constant(value)
                except NoBound:
                    continue
            elif type(value) in (int, float) and math.isfinite(value):
                fixed[name] = Fraction(str(value))
        found: dict[str, tuple[ast.expr, list[Bound]]] = {}
        for bound in _on_every_call(target, depth - 1) if names else ():
            if not bound.names <= {*names, *fixed} or bound.names <= {*fixed}:
                continue
            rest = sum(w * fixed[name] for name, w in bound.terms if name in fixed)
            weights = {names[name]: w for name, w in bound.terms if name in names}
            mine = Bound.of(weights, bound.op, bound.value - rest, bound.whole)
            for name in bound.names & {*names}:
                known = found.setdefault(name, (given[_plain(name)], []))[1]
                if str(mine) not in map(str, known):
                    known.append(mine)
        return found

    def _read(self, test: ast.expr, holds: bool, found: list[Bound]) -> None:
        """Collect the comparisons that are true when ``test`` is ``holds``."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            self._read(test.operand, not holds, found)
        elif isinstance(test, ast.BoolOp):
            # "x is not None and x <= 0" refuses a given x.
            parts = [part for part in test.values if not _is_given(part)]
            if isinstance(test.op, ast.And) == holds or len(parts) == 1:
                for part in parts:
                    self._read(part, holds, found)
        elif isinstance(test, ast.Compare) and (holds or len(test.ops) == 1):
            signs = _HOLDS if holds else _FAILS
            sides = [test.left, *test.comparators]
            for left, op, right in zip(sides, test.ops, sides[1:], strict=False):
                if isinstance(op, ast.Eq) and not holds:
                    self._excluded(left, right, found)
                inner = _absolute(left)
                if inner is not None and signs.get(type(op)) in ("<", "<="):
                    low = ast.UnaryOp(ast.USub(), right)
                    chain = ast.Compare(
                        low, [_LESS[signs[type(op)]]] * 2, [inner, right]
                    )
                    self._read(ast.fix_missing_locations(chain), True, found)
                    continue
                if type(op) not in signs:
                    continue
                try:
                    (terms, low), (others, high) = self._sum(left), self._sum(right)
                    weights = dict(terms)
                    for name, weight in others.items():
                        weights[name] = weights.get(name, Fraction(0)) - weight
                    found.append(Bound.of(weights, signs[type(op)], high - low))
                except NoBound:
                    continue

    def _excluded(self, left: ast.expr, right: ast.expr, found: list[Bound]) -> None:
        """Read ``if n == 0: raise`` after a check that had refused lower numbers."""
        try:
            (terms, constant), value = self._sum(left), self._constant(right)
            (name,) = terms
            call, argument = self.checked[name]
            for bound in self._probe(call, argument):
                if bound.op in (">=", "<=") and bound.value == value - constant:
                    found.append(
                        Bound(bound.terms, bound.op[0], bound.value, bound.whole)
                    )
        except (NoBound, KeyError, ValueError):
            return

    def _sum(self, node: ast.expr) -> tuple[dict[str, Fraction], Fraction]:
        """Read an expression as a weighted sum of parameters and a constant."""
        if isinstance(node, ast.Name) and node.id in self.names:
            return {self.names[node.id]: Fraction(1)}, Fraction(0)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            inner = node.args[0] if len(node.args) == 1 else None
            if node.func.id in ("float", "int") and inner is not None:
                return self._sum(inner)
            if node.func.id == "len" and isinstance(inner, ast.Name):
                if inner.id in self.names:
                    return {f"len({self.names[inner.id]})": Fraction(1)}, Fraction(0)
            held = self._parameter(node)
            if held:
                return {held: Fraction(1)}, Fraction(0)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            terms, constant = self._sum(node.operand)
            return {name: -weight for name, weight in terms.items()}, -constant
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            (terms, one), (others, two) = self._sum(node.left), self._sum(node.right)
            sign = 1 if isinstance(node.op, ast.Add) else -1
            total = dict(terms)
            for name, weight in others.items():
                total[name] = total.get(name, Fraction(0)) + sign * weight
            return total, one + sign * two
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            (terms, one), (others, two) = self._sum(node.left), self._sum(node.right)
            if isinstance(node.op, ast.Div):
                if others or not two:
                    raise NoBound("a quotient of inputs")
                others, two = {}, 1 / two
            if terms and others:
                raise NoBound("a product of inputs")
            scaled = {name: weight * two for name, weight in terms.items()}
            scaled |= {name: weight * one for name, weight in others.items()}
            return scaled, one * two
        return {}, self._constant(node)

    def _constant(self, node: ast.expr) -> Fraction:
        """Return the number that an expression without inputs stands for."""
        if self._locals(node) or any(isinstance(n, ast.Call) for n in ast.walk(node)):
            raise NoBound("a side of the comparison is not fixed")
        try:
            value = self.evaluate(node, {})
        except Exception as error:
            raise NoBound("a side of the comparison is not fixed") from error
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise NoBound("a side of the comparison is not a number")
        if not math.isfinite(value):
            raise NoBound("a side of the comparison is not finite")
        return Fraction(str(value)) if isinstance(value, float) else Fraction(value)

    def _calls(self, quote: str) -> list[tuple[ast.expr, str]]:
        """Return the quoted calls of a checking function with one parameter."""
        wanted = _letters(quote)
        found = []
        for node in ast.walk(self.statement):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            inside = self._locals(node)
            name = node.func.id
            if (
                len(inside) != 1
                or name not in self.globals
                or not inside <= {*self.names}
            ):
                continue
            if any(
                isinstance(n, (ast.Lambda, ast.comprehension)) for n in ast.walk(node)
            ):
                continue
            text, head = _letters(self.source.text(node)), _letters(name)
            starts = [m.start() for m in re.finditer(re.escape(head), wanted)]
            tails = [wanted[start:] for start in starts]
            part = head not in wanted and wanted in text
            if part or any(x.startswith(text) or text.startswith(x) for x in tails):
                found.append((node, inside.pop()))
        # Of two calls, one inside the other, the inner one is the check.
        return [
            (node, name)
            for node, name in found
            if not any(
                other is not node and any(part is other for part in ast.walk(node))
                for other, _ in found
            )
        ]

    def _probe(self, call: ast.expr, name: str) -> list[Bound]:
        """Return the ends of the interval of numbers that a check accepts."""

        def accepts(value: float) -> bool:
            try:
                answer = self.evaluate(call, {name: value})
            except (ValueError, TypeError, ArithmeticError):
                return False
            except Exception as error:
                raise NoBound(f"the check fails with {type(error).__name__}") from error
            if isinstance(answer, bool):
                raise NoBound("the check answers instead of raising")
            return True

        fits = [accepts(value) for value in _REAL]
        whole = not any(
            fit for value, fit in zip(_REAL, fits, strict=True) if value % 1 != 0
        )
        values: tuple[float, ...] = _REAL
        if whole:
            values = _WHOLE + (_LARGE if self._unchanged(call, name) else ())
            fits = [accepts(value) for value in values]
        if not any(fits) or all(fits):
            raise NoBound("the check accepts all numbers or none")
        first, last = fits.index(True), len(fits) - 1 - fits[::-1].index(True)
        if not all(fits[first : last + 1]):
            raise NoBound("the accepted numbers are not an interval")
        ends = []
        if first > 0:
            ends.append((values[first - 1], values[first], ">"))
        if last < len(values) - 1:
            ends.append((values[last + 1], values[last], "<"))
        target = {self.names[name]: 1}
        return [
            Bound.of(target, op, edge, whole)
            for refused, accepted, side in ends
            for op, edge in [_edge(accepts, refused, accepted, side, whole)]
        ]


#: A comparison of the syntax tree for its sign.
_LESS: dict[str, ast.cmpop] = {"<": ast.Lt(), "<=": ast.LtE()}


def _is_given(test: ast.expr) -> bool:
    """Whether a test only asks if an optional input was given."""
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.ops[0], ast.IsNot)
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    )


def _absolute(node: ast.expr) -> ast.expr | None:
    """Return ``x`` of ``abs(x)``."""
    if isinstance(node, ast.Call) and ast.unparse(node.func) in ("abs", "math.fabs"):
        return node.args[0]
    return None


def _edge(
    accepts: Callable[[float], bool],
    refused: float,
    accepted: float,
    side: str,
    whole: bool,
) -> tuple[str, Fraction]:
    """Find the boundary between a refused and an accepted number by bisection."""
    bad, good = refused, accepted
    while True:
        middle = (bad + good) // 2 if whole else bad + (good - bad) / 2
        if middle in (bad, good) or (whole and abs(good - bad) == 1):
            break
        if accepts(middle):
            good = middle
        else:
            bad = middle
    if whole:
        return f"{side}=", Fraction(good)
    # A formula in the check can round, so the boundary in the code is taken to be the
    # short decimal number, or zero, within a few units in the last place.
    near = 4.0 * math.ulp(good)
    short = [x for x in (0.0, float(f"{good:.12g}")) if abs(x - good) <= near]
    edge = short[0] if short else float(good)
    return (f"{side}=" if accepts(edge) else side), Fraction(repr(edge))


def _handed_on(places: tuple[Place, ...], function: ast.FunctionDef, name: str) -> bool:
    """Whether a helper gets the input ``name`` of the method under the same name."""
    if function is places[0][1]:
        return True
    parameters = [a.arg for a in (*function.args.posonlyargs, *function.args.args)]
    calls = 0
    for _, caller in places:
        for node in ast.walk(caller):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            if node.func.id != function.name:
                continue
            given = {word.arg: word.value for word in node.keywords}
            given |= dict(zip(parameters, node.args, strict=False))
            value = given.get(name)
            if not isinstance(value, ast.Name) or value.id != name:
                return False
            calls += 1
    return calls > 0


def bounds_of(symbol: str, quote: str, *, computing: bool = False) -> list[Bound]:
    """Return the bounds that the quoted line of a method puts on its inputs.

    With ``computing`` a quoted function that does more than to check is called too.
    """
    places = _places(resolve(symbol))
    place, statement = _quoted(places, quote)
    found = Check(place, statement).bounds(quote, computing=computing)
    for name in {_plain(part) for bound in found for part in bound.names}:
        if not _handed_on(places, place[1], name):
            raise NoBound(f"{name} may be another value in the helper")
    return found


def _always(block: Iterable[ast.stmt]) -> Iterable[ast.stmt]:
    """Yield the statements that run on every call, or whenever an input is given."""
    for node in block:
        if isinstance(node, ast.If) and _is_given(node.test) and not node.orelse:
            yield from _always(node.body)
        else:
            yield node


def _every_time(node: ast.AST) -> Iterable[ast.Call]:
    """Yield the calls of a simple statement that run whenever the statement runs."""
    if isinstance(node, ast.stmt) and not isinstance(
        node, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)
    ):
        return
    if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp)):
        return
    if isinstance(node, ast.GeneratorExp):
        return
    if isinstance(node, ast.Call):
        yield node
    parts: Iterable[ast.AST] = ast.iter_child_nodes(node)
    if isinstance(node, ast.IfExp):
        parts = [node.test]
    elif isinstance(node, ast.BoolOp):
        parts = node.values[:1]
    for part in parts:
        yield from _every_time(part)


def _before_a_return(function: ast.FunctionDef) -> Iterable[ast.stmt]:
    """Yield the statements that run on every call, up to a first way out."""
    for node in _always(function.body):
        yield node
        if any(isinstance(part, (ast.Return, ast.Yield)) for part in ast.walk(node)):
            return


class _Fields(ast.NodeTransformer):
    """Write ``__post_init__`` of a data class as a function of its fields."""

    def __init__(self, fields: Iterable[str]) -> None:
        """Keep the names of the fields."""
        self.fields = {*fields}

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:  # noqa: N802
        """Write ``self.x`` as ``x``."""
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            if node.attr in self.fields:
                return ast.copy_location(ast.Name(node.attr, node.ctx), node)
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.AST:  # noqa: N802
        """Write ``object.__setattr__(self, "x", value)`` as ``x = value``."""
        self.generic_visit(node)
        call = node.value
        if (
            isinstance(call, ast.Call)
            and ast.unparse(call.func) == "object.__setattr__"
            and len(call.args) == 3
            and isinstance(call.args[1], ast.Constant)
        ):
            name = ast.copy_location(
                ast.Name(str(call.args[1].value), ast.Store()), call.args[1]
            )
            return ast.copy_location(ast.Assign([name], call.args[2]), node)
        return node


def _place_of(target: Any) -> Place:
    """Return the source of a function, or of what a class does with its arguments."""
    if not isinstance(target, type):
        return _places(target)[0]
    if not is_dataclass(target):
        return _places(inspect.unwrap(target.__init__))[0]
    source, function = _places(inspect.unwrap(target.__post_init__))[0]
    names = [field.name for field in fields(target) if field.init]
    copy = _Fields(names).visit(deepcopy(function))
    copy.args = ast.arguments(
        [], [ast.arg(name) for name in names], None, [], [], None, []
    )
    return source, ast.fix_missing_locations(copy)


@cache
def _on_every_call(target: Any, depth: int) -> tuple[Bound, ...]:
    """Return the bounds that every call of a function checks, in it or below it."""
    try:
        place = _place_of(target)
    except (AttributeError, NoBound, OSError, TypeError):
        return ()
    source, function = place
    ways = {id(node) for node in _before_a_return(function)}
    found = [
        bound
        for node, _, bounds in _lines(place)
        if id(node) in ways
        for bound in bounds
    ]
    for node in _before_a_return(function):
        check = Check(place, node)
        for call in _every_time(node):
            for _, bounds in check.handed(call, depth).values():
                found += bounds
    return tuple(dict.fromkeys(found))


def handed_on(symbol: str) -> list[tuple[str, list[Bound]]]:
    """Return the calls of a method that bound an input on every call.

    Each entry holds the source of a call, or of a part of a long one that ends with
    the input, and the bounds of the called function on this input.
    """
    place = _places(resolve(symbol))[0]
    found = []
    for node in _before_a_return(place[1]):
        check = Check(place, node)
        for call in _every_time(node):
            for argument, bounds in check.handed(call).values():
                found.append((_part(place[0], call, argument), bounds))
    return found


def _part(
    source: Source, call: ast.Call, argument: ast.expr, longest: int = 120
) -> str:
    """Write a call on one line, or the arguments of a long one that lead to one."""
    text = " ".join(source.text(call).split())
    if len(text) <= longest:
        return text
    given: list[ast.expr | ast.keyword] = [*call.args, *call.keywords]
    given.sort(key=lambda node: (node.lineno, node.col_offset))
    last = next(
        number
        for number, node in enumerate(given)
        if node is argument or isinstance(node, ast.keyword) and node.value is argument
    )

    def between(first: Any, end: Any) -> str:
        """Return the source from one argument to another on one line."""
        span = ast.Pass(
            lineno=first.lineno,
            col_offset=first.col_offset,
            end_lineno=end.end_lineno,
            end_col_offset=end.end_col_offset,
        )
        return " ".join(source.text(span).split())

    parts = [between(node, given[last]) for node in (call, *given[:last])]
    parts += [between(given[last], node) for node in reversed(given[last:])]
    return next((part for part in parts if len(part) <= longest), text)


def _plain(name: str) -> str:
    """Return ``x`` of ``len(x)``, and any other name as it is."""
    return name[4:-1] if name.startswith("len(") else name


def checked_in(symbol: str) -> list[tuple[str, list[Bound]]]:
    """Return the lines of a method that bound an input on every call.

    Only tests that raise and calls that return their argument are read. Each entry
    holds the source of the line and its bounds.
    """
    rows = _lines(_places(resolve(symbol))[0])
    return [(line, bounds) for _, line, bounds in rows]


def _lines(place: Place) -> list[tuple[ast.stmt, str, list[Bound]]]:
    """Return the statements of a function that bound an input, with the line."""
    source, function = place
    found = []
    for node in _always(function.body):
        check = Check(place, node)
        quote = source.text(node)
        try:
            if isinstance(node, ast.If):
                line = f"if {source.text(node.test)}:"
                found.append((node, line, check.bounds(quote)))
                continue
            if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)):
                continue
            for call, name in check._calls(quote):
                if check._harmless(call, name):
                    found.append((node, source.text(call), check._probe(call, name)))
        except NoBound:
            continue
    return found


def stated(condition: Mapping[str, Any]) -> list[Bound]:
    """Return the bounds that a condition states, for whole numbers with ``>=``."""
    found = []
    variables = condition.get("variables", {})
    for item in condition.get("constraints", ()):
        bound = Bound.of(item["terms"], item["op"], item["value"])
        kinds = {variables.get(name, {}).get("domain") for name in bound.names}
        found.append(bound.rounded() if kinds == {"integer"} else bound)
    return found


def _named_as_stated(
    bound: Bound, inputs: Iterable[Mapping[str, Any]], whole: Iterable[str]
) -> Bound | None:
    """Write a bound of the code as a condition would.

    The number of entries of an input has the name of its first axis there, and a
    bound of whole numbers is written with ``>=`` or ``<=``. That two inputs have the
    same number of entries is in their shapes and needs no bound.
    """
    axes = {
        f"len({port['name']})": port["shape"][0] for port in inputs if port["shape"]
    }
    terms = {str(axes.get(name, name)): weight for name, weight in bound.terms}
    if len(terms) < len(bound.terms):
        return None
    plain = Bound.of(terms, bound.op, bound.value)
    return plain.rounded() if plain.names <= {*whole, *axes.values()} else plain


def compare(
    contracts: Mapping[str, Any], *, words: bool = False
) -> dict[str, list[str]]:
    """Compare the bounds that the conditions state with those of the code.

    With ``words`` the conditions that state no bound are read as well, and those
    whose line has one are listed.
    """
    found: dict[str, list[str]] = {
        "stated as the code checks it": [],
        "stated, and the quoted line does not check it": [],
        "stated, and the quoted line cannot be read": [],
        "checked, and left in words": [],
    }
    for method, entry in contracts.items():
        quotes = entry["spec"].get("x_condition_basis") or {}
        for condition in entry["spec"]["conditions"]:
            quote = quotes.get(condition["id"])
            if condition["kind"] != "executable" or not quote:
                continue
            claims = stated(condition)
            if not claims and not words:
                continue
            label = f"{method} {condition['id']}"
            variables = condition.get("variables", {})
            whole = {n for n, v in variables.items() if v.get("domain") == "integer"}
            inputs = entry["spec"]["inputs"]
            code: set[Bound | None] = set()
            failed: NoBound | None = None
            for computing in (False, True):
                try:
                    read = bounds_of(entry["public_symbol"], quote, computing=computing)
                except NoBound as error:
                    failed = error
                    continue
                code |= {_named_as_stated(bound, inputs, whole) for bound in read}
                if code.issuperset(claims):
                    break
            code.discard(None)
            if not code and failed:
                if claims:
                    found["stated, and the quoted line cannot be read"].append(
                        f"{label}: {failed}"
                    )
                continue
            if not claims:
                if code:
                    found["checked, and left in words"].append(
                        f"{label}: {', '.join(map(str, code))}"
                    )
                continue
            wrong = [str(claim) for claim in claims if claim not in code]
            key = (
                "stated, and the quoted line does not check it"
                if wrong
                else "stated as the code checks it"
            )
            found[key].append(f"{label}: {', '.join(wrong or map(str, claims))}")
    return found


def main(argv: list[str] | None = None) -> int:
    """Print the comparison."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--words", action="store_true", help="also list the bounds left in words"
    )
    options = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    contracts = json.loads((HERE / "contracts.json").read_text(encoding="utf-8"))
    found = compare(contracts, words=options.words)
    for name, entries in found.items():
        print(f"{len(entries):6}  {name}")
        listed = name == "stated, and the quoted line does not check it"
        if listed or (options.words and name.startswith("checked")):
            for entry in entries:
                print("       ", entry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
