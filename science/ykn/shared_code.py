"""Find the code that the reference of an independent test shares with the method.

An independent test compares a method with a reference. When both run the same
function, an error in it is on both sides and the test passes. YKN asks every such
claim to name what is shared (``oracle.shared_dependencies``). This program finds it
by running the cited tests:

    python -m science.ykn.shared_code                         # compare the register
    python -m science.ykn.shared_code --method uncertis.dft   # some contracts
    python -m science.ykn.shared_code --write --workers 2     # and correct it

While a test runs, the interpreter reports every function of the library that starts
(``sys.monitoring``, Python 3.12 or later), with the call in the test from which it
started. The text of the test then says which of these calls the quoted assertion
rests on. A call in which the method runs is the tested side, and its arguments are
inputs. Every other call belongs to the reference. A function that runs in the
method and in a call of the reference is shared; of a chain of such functions the
first one is named.

Left out are functions that only check, convert or hand out a value, random streams,
arithmetic and the elementary functions of ``math``. The error functions and the
gamma functions of ``math`` and the methods of ``statistics.NormalDist`` are named.
An input of the method that the reference uses too counts as a part of the reference,
so a claim can name too much. The program sees code only: two sides can also share a
source or a table.

Two lists are for a reader. An assertion that rests on no call of the method in the
test looks at a changed state, a counter or a file. One that calls the method more than
once and nothing else of the library can compare the method with itself.

The kernels are switched off, because a compiled function starts no other.
"""

from __future__ import annotations

import argparse
import ast
import dis
import functools
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Generator, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import pytest

from science.ykn.cited_tests import HERE, ROOT, case_of, codes_of, file_of

#: The name under which pytest loads this module, also when it runs as a script.
_MODULE = "science.ykn.shared_code"
#: Variable of the environment that names the plan of one process of pytest.
_PLAN = "UNCERTIS_SHARED_CODE"
#: Number of the tool for ``sys.monitoring``; 3 and 4 are free for programs.
_TOOL = 4

#: Functions of the standard library whose errors matter when both sides use them.
_NAMED = {
    **{getattr(math, name): f"math.{name}" for name in ("erf", "erfc", "gamma")},
    math.lgamma: "math.lgamma",
    **{
        getattr(statistics.NormalDist, name): f"statistics.NormalDist.{name}"
        for name in ("cdf", "inv_cdf", "pdf")
    },
}
#: Modules that check, convert or name something and compute no result.
_HELPERS = ("core/_checks", "core/validation", "core/_plain", "core/kernels")
_HELPERS += ("uncertis/_scimeta",)
_STREAMS = "core/random_streams"
_CHECK = re.compile(r"_?(check|require|validate|ensure|refuse)(_\w+)?")
#: Arguments for which a function that only checks or converts returns them unchanged.
_SAMPLES = (
    *(2.5, 3, 0.5, -1.5, 1000.5, (1.5, 0.5)),
    *(((1.0, 2.0), (3.0, 5.0)), ((2.0, 0.5), (0.5, 1.0))),
    ((2.0, 0.5), (0.5 + 1e-15, 1.0)),
)

#: Where a call stands in a file: first and last line and column.
Span = tuple[int, int, int, int]
Function = ast.FunctionDef | ast.AsyncFunctionDef
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass
class Call:
    """What ran after a call from a test.

    ``during`` holds the methods that were under way, ``outer`` those that were
    already under way when the test made the call, as in a function that the test
    hands to the method.
    """

    during: frozenset[str]
    outer: frozenset[str]
    ran: set[int] = field(default_factory=set)
    edges: set[tuple[int, int]] = field(default_factory=set)

    def tests(self, symbol: str) -> bool:
        """Whether the method ran because of this call."""
        return symbol in self.during and symbol not in self.outer


class Tracer:
    """Notes which functions of the library run, and from which call of a test."""

    def __init__(self, root: Path) -> None:
        """Ask the interpreter to report starts and ends of functions."""
        self.library = f"{root / 'src' / 'uncertis'}{os.sep}"
        self.tests = f"{root / 'tests'}{os.sep}"
        #: Codes by their identity: 1 for the library, 2 for tests, 0 for others.
        self.kind: dict[int, int] = {}
        self.code: dict[int, CodeType] = {}
        #: Names of ``_NAMED`` that a code of the library calls.
        self.special: dict[int, set[str]] = defaultdict(set)
        self.positions: dict[tuple[int, int], tuple[str, Span | None]] = {}
        #: What ran once for several tests: when a file was read, as for a table, and
        #: in the setup of a class or a module. The key is the place and the function.
        self.kept: dict[tuple[Any, int], Call] = {}
        self.named_before: dict[tuple[str, Span], str] = {}
        self.clear({})
        monitoring = sys.monitoring
        self.monitoring, events = monitoring, monitoring.events
        monitoring.use_tool_id(_TOOL, _MODULE)
        for event in (events.PY_START, events.PY_RESUME):
            monitoring.register_callback(_TOOL, event, self._start)
        for event in (events.PY_RETURN, events.PY_YIELD):
            monitoring.register_callback(_TOOL, event, self._end)
        monitoring.register_callback(_TOOL, events.PY_UNWIND, self._unwind)
        monitoring.register_callback(_TOOL, events.CALL, self._call)
        self.events = (
            events.PY_START
            | events.PY_RESUME
            | events.PY_RETURN
            | events.PY_YIELD
            | events.PY_UNWIND
            | events.CALL
        )

    def clear(self, methods: Mapping[str, Iterable[CodeType]]) -> None:
        """Forget the last test and watch for the methods of the next one."""
        self.calls: dict[tuple[Any, ...], Call] = {}
        self.named = dict(self.named_before)
        self.stack: list[tuple[FrameType, Call, Any, int]] = []
        self.methods: dict[int, frozenset[str]] = defaultdict(frozenset)
        for symbol, codes in methods.items():
            for code in codes:
                self.code[id(code)] = code
                self.methods[id(code)] |= {symbol}
        self._bring(self.kept)

    def _bring(self, kept: Mapping[tuple[Any, int], Call]) -> None:
        """Add what ran before the test to the calls of the test."""
        for (place, first), call in kept.items():
            during = frozenset[str]().union(
                *(self.methods.get(code, ()) for code in call.ran)
            )
            key = place, first, during, frozenset[str]()
            one = self.calls.setdefault(key, Call(during, frozenset()))
            one.ran |= call.ran
            one.edges |= call.edges

    @contextmanager
    def once(self) -> Generator[None]:
        """Keep for all later tests what runs inside, and add it to the running one."""
        outside = self.calls, self.named, self.stack
        self.calls, self.named, self.stack = {}, {}, []
        try:
            yield
        finally:
            made: dict[tuple[Any, int], Call] = {}
            for (place, first, *_), call in self.calls.items():
                if place is not None:
                    for kept in (made, self.kept):
                        one = kept.setdefault(
                            (place, first), Call(frozenset(), frozenset())
                        )
                        one.ran |= call.ran
                        one.edges |= call.edges
            self.named_before.update(self.named)
            self.calls, named, self.stack = outside
            self.named = {**named, **self.named_before}
            self._bring(made)

    def _classify(self, code: CodeType) -> int:
        """Return the kind of a code and keep the code alive."""
        name = code.co_filename
        kind = 1 if name.startswith(self.library) else 2 * name.startswith(self.tests)
        self.kind[id(code)], self.code[id(code)] = kind, code
        return kind

    def _position(self, frame: FrameType) -> tuple[str, Span | None]:
        """Return the file and the span of the call that a frame is making."""
        code, offset = frame.f_code, frame.f_lasti
        key = id(code), offset
        if key not in self.positions:
            self.code[id(code)] = code
            self.positions[key] = code.co_filename, _span_at(code, offset)
        return self.positions[key]

    def _start(self, code: CodeType, _offset: int) -> object:
        """Note the start of a function under the call of the test that led to it."""
        this = id(code)
        kind = self.kind.get(this)
        if (self._classify(code) if kind is None else kind) != 1:
            return self.monitoring.DISABLE
        frame = sys._getframe(1)
        caller, parent, site = frame.f_back, None, None
        while caller is not None:
            near = id(caller.f_code)
            kind = self.kind.get(near)
            kind = self._classify(caller.f_code) if kind is None else kind
            if kind == 1:
                parent = near
                break
            if kind == 2:
                site = self._position(caller)
                break
            caller = caller.f_back
        tested = self.methods.get(this)
        if site is not None or tested or not self.stack:
            last = self.stack[-1] if self.stack else None
            during = last[1].during if last else frozenset[str]()
            outer = during if site is not None or last is None else last[1].outer
            during = during | tested if tested else during
            place = site if site is not None or last is None else last[2]
            first = last[3] if last and parent is not None else this
            key = place, first, during, outer
            call = self.calls.setdefault(key, Call(during, outer))
            self.stack.append((frame, call, place, first))
        call = self.stack[-1][1]
        call.ran.add(this)
        if parent is not None:
            call.edges.add((parent, this))
        return None

    def _end(self, code: CodeType, _offset: int, _value: object) -> object:
        """Leave the call when the function that it started returns."""
        kind = self.kind.get(id(code))
        if (self._classify(code) if kind is None else kind) != 1:
            return self.monitoring.DISABLE
        if self.stack and self.stack[-1][0] is sys._getframe(1):
            self.stack.pop()
        return None

    def _unwind(self, _code: CodeType, _offset: int, _error: object) -> None:
        """Leave the call when an exception ends the function that it started."""
        if self.stack and self.stack[-1][0] is sys._getframe(1):
            self.stack.pop()

    def _call(self, code: CodeType, offset: int, target: object, _: object) -> object:
        """Note the calls of the functions in ``_NAMED``, once for each place."""
        try:
            name = _NAMED.get(getattr(target, "__func__", target))  # type: ignore[call-overload]
        except TypeError:
            name = None
        kind = self.kind.get(id(code))
        kind = self._classify(code) if kind is None else kind
        if name and kind == 1:
            self.special[id(code)].add(name)
        elif name and kind == 2:
            span = _span_at(code, offset)
            if span:
                self.named[code.co_filename, span] = name
            return None  # the next test needs it again
        return self.monitoring.DISABLE

    def name(self, code: int) -> str:
        """Return the dotted name of a function of the library."""
        found = self.code[code]
        path = found.co_filename[len(self.library) :].removesuffix(".py")
        module = path.replace(os.sep, ".").removesuffix(".__init__")
        return f"uncertis.{module}.{found.co_qualname}"

    def role(self, code: int) -> str:
        """Say whether a function is ``named``, ``passed`` over or ``left`` out."""
        found = self.code[code]
        path, name = found.co_filename.replace(os.sep, "/"), found.co_name
        if _STREAMS in path or any(part in path for part in _HELPERS):
            return "left"
        if _CHECK.fullmatch(name) or _hands_out(found):
            return "left"
        if "<locals>" in found.co_qualname or re.fullmatch(r"__\w+__", name):
            return "passed"
        return "left" if _converts(self.name(code)) else "named"


def _span_at(code: CodeType, offset: int) -> Span | None:
    """Return the span of the source of one instruction."""
    table = list(code.co_positions())
    line, last, column, end = table[offset // 2] if offset >= 0 else (None,) * 4
    if line is None or last is None or column is None or end is None:
        return None
    return line, column, last, end


@functools.cache
def _hands_out(code: CodeType) -> bool:
    """Whether a function only returns a stored value or a length."""
    steps = list(dis.get_instructions(code))
    computes = {
        "BINARY_OP",
        "COMPARE_OP",
        "FOR_ITER",
        "UNARY_NEGATIVE",
        "RAISE_VARARGS",
    }
    if any(step.opname in computes for step in steps):
        return False
    called = {step.argval for step in steps if step.opname.startswith("LOAD_GLOBAL")}
    return called <= {"len", "tuple", "list", "float", "int", "bool"} and not any(
        step.opname.startswith("CALL") and not called for step in steps
    )


@functools.cache
def _converts(name: str) -> bool:
    """Whether a function of a module returns the values that it accepts unchanged."""
    module, _, last = name.rpartition(".")
    target = getattr(sys.modules.get(module), last, None)
    if target is None or isinstance(target, type):
        return False
    accepted = 0
    for sample in _SAMPLES:
        for call in (
            functools.partial(target, sample),
            functools.partial(target, sample, "x"),
            functools.partial(target, sample, name="x"),
            functools.partial(target, "x", sample),
        ):
            try:
                value = call()
            except Exception:
                continue
            if type(value) not in (int, float, tuple, list):
                return False
            if _tuples(value) != _tuples(sample):
                return False
            accepted += 1
    return accepted > 0


def _tuples(value: object) -> object:
    """Write lists as tuples."""
    if isinstance(value, (list, tuple)):
        return tuple(_tuples(item) for item in value)
    return value


# --- the text of a test -------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """A value in one row of a table over which a loop runs."""

    value: ast.expr
    table: ast.expr
    number: int


#: What a name can stand for: an expression, a row of a table or a local function.
Value = ast.expr | Row | Function
Names = dict[str, list[Value]]


def _rows(values: ast.expr) -> list[ast.expr] | None:
    """Return the rows of a table that is written out in the test."""
    if isinstance(values, (ast.Tuple, ast.List, ast.Set)) and values.elts:
        if not any(isinstance(item, ast.Starred) for item in values.elts):
            return values.elts
    if (
        isinstance(values, ast.Call)
        and isinstance(values.func, ast.Attribute)
        and values.func.attr == "items"
        and isinstance(values.func.value, ast.Dict)
    ):
        table = values.func.value
        keys = [key for key in table.keys if key is not None]
        if len(keys) == len(table.values):
            return [
                ast.Tuple([key, value], ast.Load())
                for key, value in zip(keys, table.values, strict=True)
            ]
    return None


def _built_in(node: ast.expr, name: str) -> list[ast.expr] | None:
    """Return the arguments of a call of ``zip`` or ``enumerate``."""
    if isinstance(node, ast.Call) and ast.unparse(node.func) == name:
        return node.args
    return None


def _unpack(target: ast.expr, value: ast.expr) -> list[tuple[ast.expr, ast.expr]]:
    """Pair the parts of a target with the parts of a tuple."""
    both = (target, value)
    if all(isinstance(side, (ast.Tuple, ast.List)) for side in both):
        parts = [side.elts for side in both]  # type: ignore[attr-defined]
        plain = not any(isinstance(x, ast.Starred) for side in parts for x in side)
        if plain and len(parts[0]) == len(parts[1]):
            pairs = zip(*parts, strict=True)
            return [pair for one, other in pairs for pair in _unpack(one, other)]
    return [(target, value)]


def _loop(
    target: ast.expr, values: ast.expr, table: ast.expr | None = None
) -> list[tuple[ast.expr, ast.expr | Row]]:
    """Pair the targets of a loop with the columns of its table."""
    table = table or values
    rows = _rows(values)
    if rows is not None:
        return [
            (name, Row(value, table, number))
            for number, row in enumerate(rows)
            for name, value in _unpack(target, row)
        ]
    if isinstance(target, (ast.Tuple, ast.List)):
        columns = _built_in(values, "zip")
        if columns and len(columns) == len(target.elts):
            pairs = zip(target.elts, columns, strict=True)
            return [item for one, other in pairs for item in _loop(one, other, table)]
        counted = _built_in(values, "enumerate")
        if counted and len(target.elts) == 2:
            return _loop(target.elts[1], counted[0], table)
    return [(target, values)]


def _table_rows(table: ast.expr) -> list[list[ast.expr]]:
    """Return the expressions in each row of the table of a loop."""
    counted = _built_in(table, "enumerate")
    table = counted[0] if counted else table
    rows = _rows(table)
    if rows is not None:
        return [[row] for row in rows]
    columns = [_rows(column) for column in _built_in(table, "zip") or ()]
    written = [column for column in columns if column is not None]
    return [list(row) for row in zip(*written, strict=False)]


def _bound(target: ast.expr) -> list[tuple[str, list[ast.expr]]]:
    """Return the names that a target sets, with the indices on which they depend.

    An attribute of ``self`` is written with a dot in front.
    """
    if isinstance(target, ast.Name):
        return [(target.id, [])]
    if isinstance(target, ast.Attribute):
        if isinstance(target.value, ast.Name) and target.value.id in ("self", "cls"):
            return [(f".{target.attr}", [])]
        return _bound(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        return [item for part in target.elts for item in _bound(part)]
    if isinstance(target, ast.Starred):
        return _bound(target.value)
    if isinstance(target, ast.Subscript):
        return [(name, [*on, target.slice]) for name, on in _bound(target.value)]
    return []


#: Methods that put their arguments into the object.
_FILL = {"add", "append", "appendleft", "extend", "insert", "setdefault", "update"}


class Definitions:
    """What the names of a function or a module stand for."""

    def __init__(self, scope: ast.AST) -> None:
        """Collect the assignments of the scope, without those of inner classes."""
        self.names: Names = defaultdict(list)
        #: Tests that decide whether a name gets a value.
        self.conditions: dict[str, list[ast.expr]] = defaultdict(list)
        self.tables = self._tables(scope)
        self._visit(scope, [])

    @staticmethod
    def _tables(scope: ast.AST) -> dict[str, ast.expr]:
        """Return the tables written out under a name that is set once."""
        found: dict[str, list[ast.expr]] = defaultdict(list)
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, value = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                target, value = node.target, node.value
            else:
                continue
            if isinstance(target, ast.Name):
                found[target.id].append(value)
        return {
            name: values[0]
            for name, values in found.items()
            if len(values) == 1 and _rows(values[0]) is not None
        }

    def _visit(self, node: ast.AST, tests: list[ast.expr]) -> None:
        """Collect the assignments below a node that the given tests lead to."""
        for child in ast.iter_child_nodes(node):
            if isinstance(child, _FUNCTIONS):
                self.names[child.name].append(child)
                self._visit(child, tests)
                continue
            self._assign(child, tests)
            inner = tests
            if isinstance(child, (ast.If, ast.While, ast.IfExp)):
                inner = [*tests, child.test]
            self._visit(child, inner)

    def _assign(self, node: ast.AST, tests: list[ast.expr]) -> None:
        """Note the names that one statement or expression sets."""
        pairs: Sequence[tuple[ast.expr, ast.expr | Row]] = ()
        if isinstance(node, ast.Assign):
            pairs = [pair for one in node.targets for pair in _unpack(one, node.value)]
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            pairs = [(node.target, node.value)] if node.value is not None else ()
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            table = node.iter
            if isinstance(table, ast.Name):
                table = self.tables.get(table.id, table)
            pairs = _loop(node.target, table)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            pairs = [(node.optional_vars, node.context_expr)]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _FILL:
                pairs = [(node.func.value, argument) for argument in node.args]
        for target, value in pairs:
            for name, indices in _bound(target):
                self.names[name] += [value, *indices]
                self.conditions[name] += tests


class Text:
    """One file of tests: its functions, classes, imports and expressions."""

    def __init__(self, path: Path, folder: Path) -> None:
        """Parse the file."""
        self.path, self.folder = path, folder
        self.source = path.read_text(encoding="utf-8")
        self.tree = ast.parse(self.source)
        self.functions = {
            n.name: n for n in self.tree.body if isinstance(n, _FUNCTIONS)
        }
        self.classes = {
            n.name: n for n in self.tree.body if isinstance(n, ast.ClassDef)
        }
        top = [
            node
            for node in self.tree.body
            if not isinstance(node, (*_FUNCTIONS, ast.ClassDef))
        ]
        self.module = Definitions(ast.Module(top, []))
        #: Names from other files of the folder: the file and the name in it.
        self.imports: dict[str, tuple[Path, str | None]] = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for item in node.names:
                    self._import(item.asname or item.name, item.name, None)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for item in node.names:
                    name = item.asname or item.name
                    self._import(name, node.module, item.name)
                    self._import(name, f"{node.module}.{item.name}", None)
        #: Expressions by their end.
        self.ends: dict[tuple[int, int], list[ast.expr]] = defaultdict(list)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.expr):
                self.ends[node.end_lineno or 0, node.end_col_offset or 0].append(node)

    def _import(self, name: str, module: str, member: str | None) -> None:
        """Note a name that stands for another file of the folder or its content."""
        path = self.folder / (module.removeprefix("tests.").replace(".", "/") + ".py")
        if path.is_file():
            self.imports[name] = path, member

    def methods(self, owner: str | None) -> dict[str, Function]:
        """Return the functions of a class and of its parents in the file."""
        found: dict[str, Function] = {}
        waiting = [owner] if owner else []
        for name in waiting:
            if name in self.classes:
                node = self.classes[name]
                for item in node.body:
                    if isinstance(item, _FUNCTIONS):
                        found.setdefault(item.name, item)
                waiting += [b.id for b in node.bases if isinstance(b, ast.Name)]
        return found

    def at(self, span: Span) -> ast.expr | None:
        """Return the smallest expression that makes the call at a place."""
        line, column, last, end = span
        # Of a call that goes over several lines, Python gives the line of its name.
        fits = [
            node
            for node in self.ends.get((last, end), ())
            if (node.lineno, node.col_offset) <= (line, column)
        ]
        if fits:
            return max(fits, key=lambda node: (node.lineno, node.col_offset))
        around = [
            node
            for nodes in self.ends.values()
            for node in nodes
            if (node.lineno, node.col_offset) <= (line, column)
            and (node.end_lineno or 0, node.end_col_offset or 0) >= (last, end)
        ]
        return min(
            around,
            key=lambda n: len(ast.get_source_segment(self.source, n) or ""),
            default=None,
        )


@functools.cache
def _text(path: Path, folder: Path) -> Text:
    """Return a file of tests, parsed once."""
    return Text(path, folder)


@functools.cache
def _definitions(scope: ast.AST) -> Definitions:
    """Return the definitions of a function, collected once."""
    return Definitions(scope)


@dataclass(frozen=True)
class Scope:
    """Where the names of an expression are looked up, the nearest scope first."""

    text: Text
    owner: str | None
    chain: tuple[Definitions, ...] = ()

    def inner(self, *more: Definitions) -> Scope:
        """Return the scope of a function inside this one."""
        return Scope(self.text, self.owner, (*more, *self.chain))


class Reference:
    """The calls of the library on which an assertion rests beside the method."""

    def __init__(self, tracer: Tracer, symbol: str) -> None:
        """Start with no call."""
        self.tracer, self.symbol = tracer, symbol
        self.calls: list[tuple[int, Call]] = []
        self.special: set[str] = set()
        #: Number of places at which the method is called.
        self.tested = 0
        self._seen: set[int] = set()
        self._sites: dict[Path, dict[int, list[tuple[int, Call]]]] = {}
        self._names: dict[Path, dict[int, str]] = {}
        self._tested_rows: dict[int, set[int]] = {}

    def sites(self, text: Text) -> dict[int, list[tuple[int, Call]]]:
        """Map the expressions of a file to the calls that they made."""
        if text.path not in self._sites:
            found: dict[int, list[tuple[int, Call]]] = defaultdict(list)
            for (place, first, *_), call in self.tracer.calls.items():
                if place and place[1] and Path(place[0]) == text.path:
                    node = text.at(place[1])
                    if node is not None:
                        found[id(node)].append((first, call))
            self._sites[text.path] = found
            self._names[text.path] = {
                id(node): name
                for (file, span), name in self.tracer.named.items()
                if Path(file) == text.path and (node := text.at(span)) is not None
            }
        return self._sites[text.path]

    def runs_method(self, node: ast.AST, text: Text) -> bool:
        """Whether an expression makes a call in which the method runs."""
        sites = self.sites(text)
        return any(
            call.tests(self.symbol)
            for part in ast.walk(node)
            for _, call in sites.get(id(part), ())
        )

    def visit(self, node: ast.AST | None, scope: Scope) -> None:
        """Follow an expression or a local function to the calls it rests on."""
        if node is None or id(node) in self._seen:
            return
        self._seen.add(id(node))
        if isinstance(node, (*_FUNCTIONS, ast.Lambda)):
            arguments = node.args
            inner = Definitions(ast.Module([], []))
            inner.names = defaultdict(
                list,
                {
                    item.arg: []
                    for item in (
                        *arguments.posonlyargs,
                        *arguments.args,
                        *arguments.kwonlyargs,
                    )
                },
            )
            within = (
                (inner,)
                if isinstance(node, ast.Lambda)
                else (_definitions(node), inner)
            )
            body = node.body if isinstance(node.body, list) else [node.body]
            for part in body:
                self.visit(part, scope.inner(*within))
            return
        found = self.sites(scope.text).get(id(node), [])
        if any(call.tests(self.symbol) for _, call in found):
            self.tested += 1
            return
        self.calls += [item for item in found if self.symbol not in item[1].during]
        name = self._names[scope.text.path].get(id(node))
        if name:
            self.special.add(name)
        if isinstance(node, ast.Name):
            self._name(node.id, scope)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            self._attribute(node, node.value.id, scope)
        else:
            for child in ast.iter_child_nodes(node):
                self.visit(child, scope)

    def _name(self, name: str, scope: Scope) -> None:
        """Follow a name to its values."""
        for definitions in scope.chain:
            if name in definitions.names:
                self._values(definitions, name, scope)
                return
        self._global(scope.text, name)

    def _global(self, text: Text, name: str) -> None:
        """Follow a name of a file of tests."""
        if name in text.functions:
            self.visit(text.functions[name], Scope(text, None))
        elif name in text.classes:
            self.visit(text.classes[name], Scope(text, name))
        elif name in text.imports:
            path, member = text.imports[name]
            if member is not None:
                self._global(_text(path, text.folder), member)
        elif name in text.module.names:
            self._values(text.module, name, Scope(text, None))

    def _attribute(self, node: ast.Attribute, base: str, scope: Scope) -> None:
        """Follow ``self.name``, ``module.name`` or ``Class.name`` of a test."""
        text = scope.text
        if base in ("self", "cls"):
            methods = text.methods(scope.owner)
            if node.attr in methods:
                self.visit(methods[node.attr], Scope(text, scope.owner))
                return
            for holder in (*methods.values(), *map(text.classes.get, [scope.owner])):
                if holder is None:
                    continue
                definitions = _definitions(holder)
                key = node.attr if isinstance(holder, ast.ClassDef) else f".{node.attr}"
                if key in definitions.names:
                    self._values(
                        definitions, key, Scope(text, scope.owner, (definitions,))
                    )
            return
        if base in text.imports and text.imports[base][1] is None:
            self._global(_text(text.imports[base][0], text.folder), node.attr)
        elif base in text.classes:
            methods = text.methods(base)
            if node.attr in methods:
                self.visit(methods[node.attr], Scope(text, base))
        else:
            self._name(base, scope)

    def _values(self, definitions: Definitions, name: str, scope: Scope) -> None:
        """Follow the values of a name; of a table the rows that test the method."""
        values: list[ast.expr | Function] = []
        for value in definitions.names[name]:
            if isinstance(value, Row):
                rows = self._rows_with_method(value.table, scope.text)
                if rows and value.number not in rows:
                    continue
                value = value.value
            values.append(value)
        # The other values of a name that holds the result of the method belong to
        # other cases of the same loop.
        mine = [value for value in values if self.runs_method(value, scope.text)]
        for value in mine or values:
            self.visit(value, scope)
        for test in definitions.conditions.get(name, ()):
            self.visit(test, scope)

    def _rows_with_method(self, table: ast.expr, text: Text) -> set[int]:
        """Return the numbers of the rows of a table that call the method."""
        if id(table) not in self._tested_rows:
            self._tested_rows[id(table)] = {
                number
                for number, row in enumerate(_table_rows(table))
                if any(self.runs_method(item, text) for item in row)
            }
        return self._tested_rows[id(table)]

    def shared(self) -> tuple[list[str], list[str]]:
        """Return what both sides run, and what the reference alone calls."""
        tracer = self.tracer
        inside: set[int] = set()
        for call in tracer.calls.values():
            if call.tests(self.symbol):
                inside |= call.ran
        both: set[int] = set()
        alone: set[int] = set()
        special = set(self.special)
        for first, call in self.calls:
            below: dict[int, set[int]] = defaultdict(set)
            for parent, child in call.edges:
                below[parent].add(child)
            waiting, seen = [(first, True)], set()
            while waiting:
                code, top = waiting.pop()
                role = tracer.role(code) if code not in seen else "left"
                seen.add(code)
                if role == "left":
                    continue
                special |= tracer.special.get(code, set())
                if role == "named" and code in inside:
                    both.add(code)
                    continue
                if role == "named" and top:
                    alone.add(code)
                top = top and role == "passed"
                waiting += [(child, top) for child in below.get(code, ())]
        mine = {name for code in inside for name in tracer.special.get(code, ())}
        names = [tracer.name(code) for code in both]
        return (
            sorted({*names, *(special & mine)}),
            sorted(tracer.name(code) for code in alone - both),
        )


def _squash(text: str) -> str:
    """Write a quote without layout."""
    return "".join(text.split())


def _assertions(
    text: Text, owner: str | None, test: Function, quote: str
) -> list[tuple[Function, ast.stmt]]:
    """Find the quoted assertion in a test or in a helper of the test."""
    others = [*text.methods(owner).values(), *text.functions.values()]
    for function in (test, *(node for node in others if node is not test)):
        fits = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.stmt)
            and not isinstance(node, (*_FUNCTIONS, ast.ClassDef))
            and quote
            and quote in _squash(ast.get_source_segment(text.source, node) or "")
        ]
        smallest = [
            node
            for node in fits
            if not any(other is not node and other in ast.walk(node) for other in fits)
        ]
        if smallest:
            return [(function, node) for node in smallest]
    return [
        (test, node)
        for node in ast.walk(test)
        if isinstance(node, ast.Assert)
        or (isinstance(node, ast.Expr) and "assert" in ast.unparse(node).split("(")[0])
    ]


def examine(
    tracer: Tracer, text: Text, owner: str | None, name: str, symbol: str, quote: str
) -> dict[str, Any]:
    """Return what the quoted assertion of a test shares with the method."""
    functions = text.methods(owner) if owner else text.functions
    test = functions[name]
    reference = Reference(tracer, symbol)
    for function, statement in _assertions(text, owner, test, _squash(quote)):
        scope = Scope(text, owner, (_definitions(function),))
        for part in ast.iter_child_nodes(statement):
            reference.visit(part, scope)
        if function is not test:  # a helper gets its values from the test
            for node in ast.walk(test):
                if isinstance(node, ast.Call):
                    called = ast.unparse(node.func).rpartition(".")[2]
                    if called == function.name:
                        outer = Scope(text, owner, (_definitions(test),))
                        for value in (*node.args, *(k.value for k in node.keywords)):
                            reference.visit(value, outer)
    both, alone = reference.shared()
    runs = any(call.tests(symbol) for call in tracer.calls.values())
    return {
        "shared": both,
        "library": alone,
        "runs": runs,
        "tested": reference.tested,
    }


class Examiner:
    """Plugin that runs the cited tests under the tracer and examines each of them."""

    def __init__(self, plan: Mapping[str, Any]) -> None:
        """Read which claims cite which test."""
        self.root, self.out = Path(plan["root"]), Path(plan["out"])
        self.claims: dict[str, list[list[str]]] = plan["claims"]
        self.tracer = Tracer(self.root)
        self.codes = functools.cache(_with_inner)

    def pytest_collection_modifyitems(self, config: Any, items: list[Any]) -> None:
        """Leave out the tests that no claim cites."""
        others = [item for item in items if case_of(item.nodeid) not in self.claims]
        config.hook.pytest_deselected(items=others)
        items[:] = [item for item in items if case_of(item.nodeid) in self.claims]

    @pytest.hookimpl(wrapper=True)
    def pytest_make_collect_report(self, collector: Any) -> Generator[None, Any, Any]:
        """Trace what a file of tests computes when Python reads it."""
        if not isinstance(collector, pytest.Module):
            return (yield)
        self.tracer.monitoring.set_events(_TOOL, self.tracer.events)
        try:
            with self.tracer.once():
                return (yield)
        finally:
            self.tracer.monitoring.set_events(_TOOL, 0)

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef: Any) -> Generator[None, Any, Any]:
        """Keep what the setup of a class or a module computes for all of its tests."""
        if fixturedef.scope == "function":
            return (yield)
        with self.tracer.once():
            return (yield)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item: Any) -> Generator[None, Any, Any]:
        """Trace one test and write a row for each of its claims."""
        claims = self.claims[case_of(item.nodeid)]
        tracer, monitoring = self.tracer, self.tracer.monitoring
        tracer.clear({symbol: self.codes(symbol) for _, symbol, _ in claims})
        monitoring.set_events(_TOOL, tracer.events)
        try:
            return (yield)
        finally:
            monitoring.set_events(_TOOL, 0)
            text = _text(Path(str(item.path)), self.root / "tests")
            owner = item.cls.__name__ if item.cls else None
            with self.out.open("a", encoding="utf-8") as handle:
                for claim, symbol, quote in claims:
                    name = item.function.__name__
                    row = examine(tracer, text, owner, name, symbol, quote)
                    handle.write(json.dumps({"claim": claim, **row}) + "\n")


def _with_inner(symbol: str) -> frozenset[CodeType]:
    """Return the codes of a method with those of the functions inside it."""
    waiting, found = list(codes_of(symbol)), set()
    while waiting:
        code = waiting.pop()
        found.add(code)
        waiting += [item for item in code.co_consts if isinstance(item, CodeType)]
    return frozenset(found)


def pytest_configure(config: Any) -> None:
    """Register the plugin in the processes that this program starts."""
    if _PLAN in os.environ:
        plan = json.loads(Path(os.environ[_PLAN]).read_text(encoding="utf-8"))
        config.pluginmanager.register(Examiner(plan))


def run(
    claims: Iterable[tuple[str, str, str, str]],
    *,
    root: Path = ROOT,
    workers: int = 1,
    limit: float = 1800.0,
) -> dict[str, dict[str, Any]]:
    """Examine claims, each given as its ID, test, symbol and quoted assertion.

    Return for every claim whose test was found the functions that both sides run
    (``shared``), those that the reference alone calls (``library``), whether the
    method ran (``runs``) and on how many calls of it the assertion rests
    (``tested``).
    A file of tests is stopped after ``limit`` seconds; the claims on its remaining
    tests are missing in the result.
    """
    files: dict[str, dict[str, list[list[str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for claim, case, symbol, quote in claims:
        path = file_of(case, root)
        if path is not None:
            files[path][case].append([claim, symbol, quote])
    places = (root / "src", root, ROOT / "src", ROOT)

    def one(path: str) -> list[dict[str, Any]]:
        """Examine the claims that cite the tests of one file."""
        with tempfile.TemporaryDirectory() as folder:
            plan, out = Path(folder) / "plan.json", Path(folder) / "rows.jsonl"
            content = {"root": str(root), "out": str(out), "claims": files[path]}
            plan.write_text(json.dumps(content), encoding="utf-8")
            out.touch()
            environment = dict(os.environ, UNCERTIS_KERNELS="off")
            environment[_PLAN] = str(plan)
            environment["PYTHONPATH"] = os.pathsep.join(map(str, places))
            command = [sys.executable, "-m", "pytest", "-q", "--assert=plain"]
            command += ["-p", _MODULE, "-p", "no:cacheprovider", path]
            try:
                done = subprocess.run(
                    command,
                    cwd=root,
                    env=environment,
                    capture_output=True,
                    timeout=limit,
                )
            except subprocess.TimeoutExpired:
                print(f"{path}: stopped after {limit:g} s", file=sys.stderr)
            else:
                # Passed, failed and nothing collected; the others end a run early.
                if done.returncode not in (0, 1, 5):
                    last = done.stdout.decode(errors="replace")[-2000:]
                    raise RuntimeError(f"{path}: pytest ended early\n{last}")
            lines = out.read_text(encoding="utf-8").splitlines()
        # A process that was stopped can leave half a line.
        return [json.loads(line) for line in lines if line.endswith("}")]

    order = sorted(files, key=lambda path: -len(files[path]))
    found: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(workers) as pool:
        for rows in pool.map(one, order):
            for row in rows:  # one row for each parameter of a test
                record = found.setdefault(row.pop("claim"), row)
                for name in ("shared", "library"):
                    record[name] = sorted({*record[name], *row[name]})
                for name in ("runs", "tested"):
                    record[name] = max(record[name], row[name])
    return found


def independent(
    contracts: Mapping[str, Any],
    cases: Iterable[Mapping[str, Any]],
    methods: Iterable[str] = (),
) -> list[tuple[str, str, str, str]]:
    """Return the independent claims of some contracts in the form of :func:`run`."""
    chosen = set(methods) or set(contracts)
    return [
        (record["claim_id"], case, contracts[method]["public_symbol"], quote)
        for record in cases
        if record["kind"] == "independent_numerical_test"
        for method in [record["claim_id"].partition("#")[0]]
        if method in chosen
        for quote in [record.get("basis") or ""]
        for case in record["cases"]
    ]


def main(argv: list[str] | None = None) -> int:
    """Compare the register with what the tests run, and correct it if asked."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--method", nargs="+", default=[], metavar="METHOD_ID")
    parser.add_argument("--workers", type=int, default=1, help="processes at a time")
    parser.add_argument(
        "--limit", type=float, default=1800.0, help="seconds for one file of tests"
    )
    parser.add_argument("--write", action="store_true", help="correct cases.json")
    parser.add_argument(
        "--json", type=Path, metavar="FILE", help="write what was found"
    )
    options = parser.parse_args(argv)
    if sys.version_info < (3, 12):
        parser.error("this program needs Python 3.12 or later")
    contracts = json.loads((HERE / "contracts.json").read_text(encoding="utf-8"))
    path = HERE / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    claims = independent(contracts, cases, options.method)
    found = run(claims, workers=options.workers, limit=options.limit)
    if options.json:
        options.json.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    different = 0
    for record in cases:
        row = found.get(record["claim_id"])
        if row is None or not row["runs"] or not row["tested"]:
            continue
        before = record["oracle"].get("shared_dependencies")
        if before != row["shared"]:
            different += 1
            print(f"{record['claim_id']}: {before} -> {row['shared']}")
            record["oracle"]["shared_dependencies"] = row["shared"]
    silent = [
        name for name, row in found.items() if not (row["runs"] and row["tested"])
    ]
    print(f"{len(found)} claims examined, {different} with another statement")
    itself = [
        name
        for name, row in found.items()
        if row["tested"] > 1 and not row["shared"] and not row["library"]
    ]
    for names, what in (
        (silent, "rests on no call of the method in the test"),
        (itself, "calls the method more than once and nothing else of the library"),
    ):
        print(f"{len(names)} whose assertion {what}:")
        for name in names:
            print("   ", name)
    if options.write:
        text = json.dumps(cases, indent=2, ensure_ascii=False) + "\n"
        path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
