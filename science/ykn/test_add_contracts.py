"""Tests of the program that adds contracts to the registers."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import add_contracts as ac  # noqa: E402

MODULE = '''"""A module."""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real


@_equation("EQ-X-001")
def first(x):
    """Return ``x``."""
    return require_finite_real(x, name="x")


class Owner:
    """An owner."""

    @property
    @_source("REF-X", where=None)
    def second_with_a_rather_long_name(self):
        """Return one."""
        return math.cos(0.0)
'''


def _entry(**changes: Any) -> dict[str, Any]:
    entry = {
        "method_id": "uncertis.first",
        "operation": "numerics.scalar.identity",
        "public_symbol": "uncertis.pkg.first",
        "qualname": "first",
        "spec": {
            "summary": "Returns the number.",
            "conditions": [{"id": "A.smooth_function", "kind": "analytic"}],
            "required_claims": [{"claim_id": "uncertis.first#same_number"}],
        },
        "cases": [{"claim_id": "uncertis.first#same_number"}],
    }
    entry.update(changes)
    return entry


def _problems(*entries: dict[str, Any], text: str = MODULE) -> list[str]:
    contracts = {"uncertis.old": {"public_symbol": "uncertis.pkg.old"}}
    assumptions = {"smooth_function": {"kind": "analytic"}}
    sources = {entry["public_symbol"]: text for entry in entries}
    return ac.problems(entries, contracts, assumptions, sources)


def test_declarations_are_added_in_the_layout_of_the_repository() -> None:
    """The decorator stands above the definition, and the import in its order."""
    text = ac.declare(
        MODULE,
        {
            "first": ("uncertis.first", "numerics.scalar.identity"),
            "Owner.second_with_a_rather_long_name": (
                "uncertis.owner.second_with_a_rather_long_name",
                "numerics.scalar.an_operation_with_a_long_name",
            ),
        },
    )
    first = ac.find_definition(text, "first")
    second = ac.find_definition(text, "Owner.second_with_a_rather_long_name")
    assert first is not None and ac.declared_method(first) == "uncertis.first"
    assert second is not None
    assert ac.declared_method(second) == "uncertis.owner.second_with_a_rather_long_name"
    assert max(map(len, text.splitlines())) <= 88
    imports = [n for n in ast.parse(text).body if isinstance(n, ast.ImportFrom)]
    names = [(n.module, n.names[0].name) for n in imports]
    assert names[1:4] == [
        ("uncertis._scimeta", "equation"),
        ("uncertis._scimeta", "scientific_method"),
        ("uncertis._scimeta", "source"),
    ]
    # What was there stays as it was.
    kept = [line for line in text.splitlines() if line in MODULE.splitlines()]
    assert kept == [line for line in MODULE.splitlines()]
    # A declaration that exists is not repeated.
    assert ac.declare(text, {"first": ("uncertis.first", "a.b")}) == text


def test_entries_are_checked_before_anything_is_written() -> None:
    """Each fault is named."""
    assert _problems(_entry()) == []
    wrong = {
        "the method ID is taken": _entry(method_id="uncertis.old"),
        "has a contract": _entry(public_symbol="uncertis.pkg.old"),
        "not found": _entry(qualname="third"),
        "claims and records differ": _entry(cases=[]),
    }
    for message, entry in wrong.items():
        assert any(message in found for found in _problems(entry)), message
    spec = _entry()["spec"]
    for message, change in {
        "longer than 200": {"summary": "x" * 201},
        "no assumption": {"conditions": [{"id": "A.smooth_function", "kind": "x"}]},
        "another prefix": {"required_claims": [{"claim_id": "uncertis.two#a"}]},
    }.items():
        found = _problems(_entry(spec={**spec, **change}))
        assert any(message in item for item in found), message
    assert len(_problems(_entry(), _entry())) == 2
    declared = ac.declare(MODULE, {"first": ("uncertis.other", "a.b")})
    assert any(
        "another method" in found for found in _problems(_entry(), text=declared)
    )


@pytest.mark.parametrize("width", [60, 84, 120])
def test_declarations_fit_the_line(width: int) -> None:
    """Short declarations take one line, long ones three or four."""
    method = "uncertis." + "a" * (width // 2)
    text = ac.declaration(method, "b" * (width // 2), "    ")
    assert ast.parse("def f(): pass".join(["class C:\n" + text + "\n    ", "\n"]))
    assert max(map(len, text.splitlines())) <= 88
