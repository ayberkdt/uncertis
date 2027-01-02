"""Call public functions again with arrays of NumPy (ADR-0759).

Usage (from the repository root; needs NumPy and pytest)::

    python tools/array_screen.py tests/test_matrix_exponential.py tests/test_krylov.py
    python tools/array_screen.py --calls calls.json tests/test_matrix_exponential.py

Measurements live in arrays, and the functions of a user return arrays. The tests of the
library use tuples and lists of floats nearly everywhere. The screen runs test files.
After a call of a public function it calls the function again: with one argument at a
time as an array, with all of them as arrays, with an argument as a list of arrays, and
with functions of the caller that return arrays. It reports

- refusals, with the line of the library that refused, and
- results that differ from those for tuples and lists in any bit.

A function is only judged if a second call with the same arguments gives the same result
again. ``--calls`` stores the arguments of short calls that consist of numbers and
texts. ``tests/test_arrays_everywhere.py`` repeats such calls.
"""

from __future__ import annotations

import argparse
import atexit
import copy
import functools
import importlib
import inspect
import json
import os
import pkgutil
import random
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
import warnings
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
#: Name of the variable that tells the plugin where to write
VARIABLE = "UNCERTIS_ARRAY_SCREEN"
#: So many calls of a function are repeated in one test file.
REPEATED = 2
#: Calls that take longer (seconds) are not repeated.
PATIENCE = 1.5
#: Longest text of a stored call, and its longest duration in seconds
SHORT, QUICK = 3000, 0.05
#: Files whose functions check numbers for others; the caller is more interesting.
CHECKS = ("core/validation.py", "core/_checks.py", "numerics/linalg/dense.py")
REFUSED = (TypeError, ValueError, AttributeError, IndexError)


# -- Arrays ----------------------------------------------------------------------------


def as_array(value: Any) -> Any:
    """Return a vector or a matrix of floats as an array, everything else as it is."""
    if type(value) not in (list, tuple) or not value:
        return value
    if all(type(v) is float for v in value):
        return np.array(value)
    rows = all(type(row) in (list, tuple) for row in value)
    if not rows or len({len(row) for row in value}) != 1 or not value[0]:
        return value
    flat = all(type(v) is float for row in value for v in row)
    return np.array(value) if flat else value


def with_rows_as_arrays(value: Any) -> Any:
    """Return a tuple or list of vectors of floats as a list of arrays."""
    if type(value) not in (list, tuple):
        return value
    rows = [as_array(row) for row in value]
    changed = [a is not b for a, b in zip(rows, value, strict=True)]
    return rows if changed and all(changed) else value


class Answers:
    """A function of the caller that returns arrays instead of tuples and lists.

    Args:
        function: The function.

    """

    def __init__(self, function: Callable[..., Any]) -> None:
        """Store the function."""
        self.function = function
        self.changed = 0

    def __call__(self, *arguments: Any, **more: Any) -> Any:
        """Return the result of the function with arrays."""
        result = self.function(*arguments, **more)
        found = as_array(result)
        if found is result and type(result) is tuple:
            parts = tuple(map(as_array, result))
            if any(a is not b for a, b in zip(parts, result, strict=True)):
                found = parts
        self.changed += found is not result
        return found


def is_of_the_caller(value: Any) -> bool:
    """Return whether a value is a function that a test has written."""
    return isinstance(value, types.FunctionType) and not value.__module__.startswith(
        "uncertis"
    )


# -- Comparison ------------------------------------------------------------------------

NUMBERS = (int, float, complex, np.number)
FUNCTIONS = (types.FunctionType, types.MethodType, functools.partial, type)


def fields_of(value: Any) -> list[str]:
    """Return the names of the attributes of an object of the library."""
    if not type(value).__module__.startswith("uncertis"):
        return []
    names = list(getattr(value, "__dict__", {}))
    for kind in type(value).__mro__:
        slots = kind.__dict__.get("__slots__", ())
        names += [slots] if isinstance(slots, str) else list(slots)
    return [n for n in names if not n.startswith("__") and hasattr(value, n)]


def difference(one: Any, two: Any, place: str = "", depth: int = 0) -> str | None:
    """Return where two results differ, or ``None``."""
    if depth > 8 or one is two or isinstance(one, FUNCTIONS):
        return None
    if isinstance(one, NUMBERS) and isinstance(two, NUMBERS):
        same = one == two or (one != one and two != two)
        return None if same else f"{place}: {one!r} and {two!r}"
    rows = (list, tuple, np.ndarray)
    if isinstance(one, rows) and isinstance(two, rows):
        if len(one) != len(two):
            return f"{place}: {len(one)} and {len(two)} entries"
        pairs = [
            (v, w, f"{place}[{k}]")
            for k, (v, w) in enumerate(zip(one, two, strict=True))
        ]
    elif isinstance(one, dict) and isinstance(two, dict):
        if list(map(str, one)) != list(map(str, two)):
            return f"{place}: other keys"
        pairs = [
            (v, w, f"{place}[{k!r}]")
            for (k, v), w in zip(one.items(), two.values(), strict=True)
        ]
    elif type(one) is not type(two):
        return f"{place}: {type(one).__name__} and {type(two).__name__}"
    elif names := fields_of(one):
        pairs = [
            (getattr(one, n), getattr(two, n, None), f"{place}.{n}") for n in names
        ]
    else:
        same = type(one).__eq__ is object.__eq__ or bool(one == two)
        return None if same else f"{place}: {str(one)[:40]} and {str(two)[:40]}"
    found = (difference(v, w, where, depth + 1) for v, w, where in pairs)
    return next((text for text in found if text), None)


def line_of(error: BaseException) -> str:
    """Return the last line of the library that is not a common check."""
    found = "?"
    for frame in traceback.extract_tb(error.__traceback__):
        _, inside, path = frame.filename.rpartition("/uncertis/")
        if inside and (path not in CHECKS or found == "?"):
            found = f"{path}:{frame.lineno} {frame.name}"
    return found


# -- The plugin ------------------------------------------------------------------------


class Screen:
    """What was found while a test file ran."""

    def __init__(self) -> None:
        """Start with nothing."""
        self.tried: Counter[str] = Counter()
        self.found: dict[str, dict[str, str]] = {}
        self.calls: dict[str, list[Any]] = {}
        self.busy = threading.local()

    def note(self, name: str, argument: str, text: str) -> None:
        """Keep one finding."""
        self.found.setdefault(name, {})[argument] = text

    def store(self, name: str, arguments: Any, more: Any, seconds: float) -> None:
        """Keep the arguments of a short call that holds only numbers and texts."""
        if name in self.calls or seconds > QUICK:
            return
        try:
            text = json.dumps([arguments, more])
        except (TypeError, ValueError):
            return
        if len(text) <= SHORT and as_tuples(json.loads(text)[0]) == as_tuples(
            arguments
        ):
            self.calls[name] = json.loads(text)

    def repeat(
        self, name: str, function: Any, arguments: Any, more: Any, result: Any
    ) -> bool:
        """Call a function again with arrays and return whether its result is steady."""
        given = {**dict(enumerate(arguments)), **more}
        arrays = [k for k, v in given.items() if as_array(v) is not v]
        rows = any(with_rows_as_arrays(v) is not v for v in given.values())
        asked = [k for k, v in given.items() if is_of_the_caller(v)]
        random_numbers = any(isinstance(v, random.Random) for v in given.values())
        if random_numbers or not (arrays or rows or asked):
            return False
        self.tried[name] += 1
        try:
            again = function(*copy.copy(arguments), **more)
        except Exception:
            return False  # The arguments were used up, as those of an iterator are.
        steady = difference(result, again) is None
        jobs: list[tuple[str, dict[Any, Any]]] = [
            (str(k), {k: as_array(given[k])}) for k in arrays
        ]
        if len(arrays) > 1:
            jobs.append(("all", {k: as_array(given[k]) for k in arrays}))
        jobs += [
            (f"rows of {k}", {k: with_rows_as_arrays(v)})
            for k, v in given.items()
            if with_rows_as_arrays(v) is not v
        ]
        jobs += [(f"result of {k}", {k: Answers(given[k])}) for k in asked]
        for label, changes in jobs:
            now = {**given, **changes}
            places = [now[k] for k in range(len(arguments))]
            names = {k: now[k] for k in more}
            answers = [v for v in changes.values() if isinstance(v, Answers)]
            try:
                other = function(*places, **names)
            except REFUSED as error:
                if not answers or answers[0].changed:
                    text = f"{type(error).__name__}: {str(error)[:120]}"
                    self.note(name, label, f"{text} | {line_of(error)}")
                continue
            except Exception:
                continue
            apart = difference(result, other) if steady else None
            if apart:
                self.note(name, label, f"another result | {apart}")
        return steady

    def after(
        self, name: str, function: Any, arguments: Any, more: Any, call: Any
    ) -> Any:
        """Make a call and repeat it with arrays."""
        if self.tried[name] >= REPEATED or getattr(self.busy, "now", False):
            return call()
        kept = copy.copy(arguments)
        started = time.perf_counter()
        result = call()
        seconds = time.perf_counter() - started
        if seconds > PATIENCE:
            return result
        self.busy.now = True
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                value = arguments[0] if inspect.isclass(function) else result
                kept = kept[1:] if inspect.isclass(function) else kept
                if self.repeat(name, function, kept, more, value):
                    self.store(name, kept, more, seconds)
        finally:
            self.busy.now = False
        return result


def as_tuples(value: Any) -> Any:
    """Return nested lists as nested tuples."""
    return tuple(map(as_tuples, value)) if isinstance(value, (list, tuple)) else value


def watched(screen: Screen, name: str, function: Any) -> Any:
    """Return a function whose calls are repeated."""

    @functools.wraps(function)
    def call(*arguments: Any, **more: Any) -> Any:
        return screen.after(
            name, function, arguments, more, lambda: function(*arguments, **more)
        )

    call.__dict__["is_watched"] = True
    return call


def watch_class(screen: Screen, name: str, kind: Any) -> None:
    """Repeat the construction of the objects of a class."""
    start = kind.__init__

    @functools.wraps(start)
    def init(self: Any, *arguments: Any, **more: Any) -> None:
        if type(self) is not kind:
            start(self, *arguments, **more)
            return
        screen.after(
            *(name, kind, (self, *arguments), more),
            lambda: start(self, *arguments, **more),
        )

    init.__dict__["is_watched"] = True
    kind.__init__ = init


def pytest_configure(config: Any) -> None:
    """Watch the public functions and classes of all packages."""
    import uncertis

    screen = Screen()
    for module in pkgutil.walk_packages(uncertis.__path__, "uncertis."):
        if not module.ispkg:
            continue
        package = importlib.import_module(module.name)
        for public in getattr(package, "__all__", ()):
            value = getattr(package, public, None)
            source = str(getattr(value, "__module__", ""))
            name = f"{source}.{getattr(value, '__qualname__', public)}"
            if not source.startswith("uncertis"):
                continue
            if inspect.isfunction(value):
                if not hasattr(value, "is_watched"):
                    setattr(package, public, watched(screen, name, value))
            elif inspect.isclass(value) and "__init__" in value.__dict__:
                fresh = not hasattr(value.__init__, "is_watched")
                if fresh and not issubclass(value, BaseException):
                    watch_class(screen, name, value)

    def write() -> None:
        data = {"tried": screen.tried, "found": screen.found, "calls": screen.calls}
        Path(os.environ[VARIABLE]).write_text(json.dumps(data), encoding="utf-8")

    atexit.register(write)


# -- The program -----------------------------------------------------------------------


def screened(path: str) -> dict[str, Any]:
    """Run one test file and return what was found."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "found.json"
        paths = [str(ROOT / part) for part in ("tools", "src", "tests")]
        surroundings = {
            **os.environ,
            VARIABLE: str(out),
            "PYTHONPATH": os.pathsep.join([*paths, os.environ.get("PYTHONPATH", "")]),
        }
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        command += ["-p", "array_screen", path]
        subprocess.run(command, cwd=ROOT, env=surroundings, capture_output=True)
        return json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}


def main() -> None:
    """Run the files and print the findings."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("files", nargs="+", help="test files")
    parser.add_argument("--calls", type=Path, help="store short calls in this file")
    options = parser.parse_args()
    for path in options.files:
        if not (ROOT / path).is_file():
            parser.error(f"there is no file {path}")
    tried: set[str] = set()
    found: dict[str, dict[str, str]] = {}
    calls: dict[str, Any] = {}
    for path in options.files:
        data = screened(path)
        tried |= set(data.get("tried", ()))
        calls = {**data.get("calls", {}), **calls}
        for name, texts in data.get("found", {}).items():
            found.setdefault(name, {}).update(texts)
    for name, texts in sorted(found.items()):
        for argument, text in texts.items():
            print(f"{name}[{argument}]: {text}")
    print(f"{len(tried)} functions were called with arrays, {len(found)} are listed")
    if options.calls:
        text = json.dumps(dict(sorted(calls.items())), indent=1)
        options.calls.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
