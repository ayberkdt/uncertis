"""The program that finds the code that a method shares with its reference."""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Mapping
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from science.ykn import shared_code

_LIBRARY = '''
"""A small library in the place of the real one."""
import math
from functools import cached_property


def _check_size(value):
    if value < 0:
        raise ValueError("negative")
    return value


def square(value):
    return _check_size(value) * value


def rounded(value):
    return float(value)


def inner(value):
    return square(value) + 1.0


def method(value):
    return 2.0 * inner(rounded(value))


def other(value):
    return square(rounded(value)) + 5.0


def double(value):
    return 2.0 * value


def tail(value):
    return math.erfc(value)


def integral(function):
    return function(0.0) + function(1.0)


class Law:
    def __init__(self, scale):
        self.scale = scale

    @cached_property
    def width(self):
        return square(self.scale)

    def spread(self):
        return self.width + 1.0

    def grow(self):
        self.scale += 1.0
'''

_TESTS = """
import math
import unittest
from uncertis.small import Law, double, integral, method, other, square, tail

_TABLE = [(2.0, 10.0), (3.0, 2.0 * (other(3.0) - 4.0))]


def by_hand(value):
    return 2.0 * (value * value + 1.0)


def with_the_library(value):
    return 2.0 * (square(value) + 1.0)


def compare(found, want):
    assert abs(found - want) < 1e-12


def test_number():
    assert method(2.0) == 10.0


def test_other_function():
    want = 2.0 * (other(2.0) - 4.0)
    assert method(2.0) == want


def test_helpers():
    assert method(2.0) == by_hand(2.0)
    assert method(3.0) == with_the_library(3.0)


def test_argument():
    assert method(square(2.0)) == 34.0


def test_library_without_common_code():
    assert method(2.0) == double(5.0)


def test_error_function():
    assert tail(0.5) == 1.0 - math.erf(0.5)
    assert tail(0.25) == math.erfc(0.25)


def test_rows():
    for value, want in _TABLE:
        assert method(value) == want


def test_handed_over():
    assert integral(lambda value: square(value)) == 1.0


def test_object():
    law = Law(3.0)
    assert law.spread() == square(3.0) + 1.0


def test_compared_by_a_helper():
    compare(method(2.0), 2.0 * (other(2.0) - 4.0))


def test_state_after_the_call():
    law = Law(2.0)
    law.grow()
    assert law.scale == 3.0


class TestState:
    def setup_method(self):
        self.want = with_the_library(2.0)

    def test_want_of_setup(self):
        assert method(2.0) == self.want


class TestOnce(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.want = other(2.0) - 4.0
        cls.found = method(2.0)

    def test_first(self):
        self.assertEqual(method(2.0), 2.0 * self.want)

    def test_second(self):
        self.assertEqual(self.found, 10.0)
        self.assertEqual(method(2.0), 2.0 * self.want)
"""

needs_monitoring = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="needs sys.monitoring"
)


@pytest.fixture(scope="module")
def small(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a library and its tests into a folder of their own."""
    root = tmp_path_factory.mktemp("small")
    (root / "src" / "uncertis").mkdir(parents=True)
    (root / "src" / "uncertis" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "uncertis" / "small.py").write_text(_LIBRARY, encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "test_small.py").write_text(_TESTS, encoding="utf-8")
    return root


def _claims(
    wanted: Mapping[str, tuple[str, str, str]],
) -> list[tuple[str, str, str, str]]:
    """Write claims as the program takes them."""
    return [
        (claim, f"tests.test_small{test}", f"uncertis.small.{symbol}", quote)
        for claim, (test, symbol, quote) in wanted.items()
    ]


@needs_monitoring
def test_what_both_sides_run(small: Path) -> None:
    """Shared code is found through names, helpers, tables, state and objects."""
    wanted = {
        "number": ("::test_number", "method", "method(2.0) == 10.0"),
        "other": ("::test_other_function", "method", "method(2.0) == want"),
        "by hand": ("::test_helpers", "method", "== by_hand(2.0)"),
        "helper": ("::test_helpers", "method", "== with_the_library(3.0)"),
        "argument": ("::test_argument", "method", "method(square(2.0)) == 34.0"),
        "apart": ("::test_library_without_common_code", "method", "== double(5.0)"),
        "other tail": ("::test_error_function", "tail", "1.0 - math.erf(0.5)"),
        "same tail": ("::test_error_function", "tail", "== math.erfc(0.25)"),
        "rows": ("::test_rows", "method", "method(value) == want"),
        "handed over": ("::test_handed_over", "integral", "== 1.0"),
        "object": ("::test_object", "Law.spread", "law.spread() =="),
        "compared": ("::test_compared_by_a_helper", "method", "compare(method(2.0)"),
        "state": (".TestState::test_want_of_setup", "method", "== self.want"),
        "class, first": (".TestOnce::test_first", "method", "2.0 * self.want"),
        "class, second": (".TestOnce::test_second", "method", "2.0 * self.want"),
        "class, found": (".TestOnce::test_second", "method", "self.found, 10.0"),
        "changed": ("::test_state_after_the_call", "Law.grow", "law.scale == 3.0"),
    }
    found = shared_code.run(_claims(wanted), root=small)
    square = ["uncertis.small.square"]
    assert {claim: row["shared"] for claim, row in found.items()} == {
        "number": [],
        "other": square,
        "by hand": [],
        "helper": square,
        "argument": [],
        "apart": [],
        "other tail": [],
        "same tail": ["math.erfc"],
        "rows": square,
        "handed over": [],
        "object": square,
        "compared": square,
        "state": square,
        "class, first": square,
        "class, second": square,
        "class, found": [],
        "changed": [],
    }
    assert found["apart"]["library"] == ["uncertis.small.double"]
    assert found["other"]["library"] == ["uncertis.small.other"]
    assert all(row["runs"] for row in found.values())
    assert [claim for claim, row in found.items() if not row["tested"]] == ["changed"]


@needs_monitoring
def test_a_slow_file_and_a_broken_file_are_named(
    small: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A file that takes too long is reported; one that cannot be read is an error."""
    claims = _claims({"number": ("::test_number", "method", "method(2.0) == 10.0")})
    assert shared_code.run(claims, root=small, limit=0.01) == {}
    assert "test_small.py: stopped after 0.01 s" in capfd.readouterr().err
    (small / "tests" / "test_broken.py").write_text("import no_such_module\n")
    broken = [("x", "tests.test_broken::test_x", "uncertis.small.method", "x")]
    with pytest.raises(RuntimeError, match=r"test_broken\.py: pytest ended early"):
        shared_code.run(broken, root=small)


@cache
def _functions(module: str) -> frozenset[str] | None:
    """Return the dotted names of all functions and classes in a file of ``src``."""
    place = shared_code.ROOT / "src" / Path(*module.split("."))
    files = [place.with_suffix(".py"), place / "__init__.py"]
    path = next((file for file in files if file.is_file()), None)
    if path is None:
        return None
    found: set[str] = set()
    waiting: list[tuple[str, ast.AST]] = [
        ("", ast.parse(path.read_text(encoding="utf-8")))
    ]
    while waiting:
        before, node = waiting.pop()
        for child in ast.iter_child_nodes(node):
            name = getattr(child, "name", None)
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found.add(f"{before}{name}")
                waiting.append((f"{before}{name}.", child))
            else:
                waiting.append((before, child))
    return frozenset(found)


def _exists(name: str) -> bool:
    """Whether a dotted name is a function of the library or of Python."""
    parts = name.split(".")
    if parts[0] != "uncertis":
        value: Any = import_module(parts[0])
        for part in parts[1:]:
            value = getattr(value, part, None)
        return value is not None
    return any(
        ".".join(parts[end:]) in (_functions(".".join(parts[:end])) or ())
        for end in range(len(parts) - 1, 0, -1)
    )


def test_the_register_names_functions_that_exist() -> None:
    """Every independent claim says what it shares, by the full names of functions.

    The claims on station keeping are the ones that do not say it yet.
    """
    records = json.loads((shared_code.HERE / "cases.json").read_text("utf-8"))
    claims = [r for r in records if r["kind"] == "independent_numerical_test"]
    unsaid = [r for r in claims if "shared_dependencies" not in r["oracle"]]
    assert len(claims) > 5_000 and len(unsaid) <= 58
    names = {
        name for r in claims for name in r["oracle"].get("shared_dependencies", ())
    }
    assert len(names) > 500
    assert sorted(name for name in names if not _exists(name)) == []


def test_functions_that_hand_out_what_they_accept() -> None:
    """A check is left out, and a function that changes a value is not."""
    found = {
        name: shared_code._converts(name)
        for name in (
            "uncertis.core._checks.positive_real",
            "uncertis.engineering.aerospace._shared.real",
            "uncertis.numerics.linalg.dense.symmetrize",
            "uncertis.numerics.linalg.dense.transpose",
            "uncertis.numerics.verified.interval._make",
        )
        if import_module(name.rpartition(".")[0])
    }
    assert list(found.values()) == [True, True, False, False, False]


@needs_monitoring
def test_the_program_compares_the_register(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The register says of these claims what the program finds."""
    file = tmp_path / "found.json"
    methods = ["uncertis.brier_score", "uncertis.group_law", "uncertis.lin_ucb.update"]
    assert shared_code.main(["--method", *methods, "--json", str(file)]) == 0
    printed = capsys.readouterr().out
    assert "0 with another statement" in printed
    assert "2 whose assertion rests on no call of the method" in printed
    found = json.loads(file.read_text(encoding="utf-8"))
    assert found["uncertis.brier_score#mean_of_squares"]["shared"] == []
