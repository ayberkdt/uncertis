"""The program that reads numeric bounds from the checks that conditions quote."""

from __future__ import annotations

import importlib
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from science.ykn import bounds

_MODULE = '''
"""Functions with checks of several forms."""

import math
from dataclasses import dataclass

_LIMIT = 50


def _positive(value, name):
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _count(value, name, least=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"{name} must be at least {least}")
    return value


def _rule(order):
    if not 1 <= order <= _LIMIT:
        raise ValueError("order")


def _other(size):
    if size < 4:
        raise ValueError("size")


def method(x, n, p, data, scale=None, kind="a", order=3, low=0.0, high=1.0):
    width = _positive(x, "x")
    size = _count(n, "n", 2)
    if not 0.0 < p < 0.5:
        raise ValueError("p")
    if scale is not None and not scale >= 1e-3:
        raise ValueError("scale")
    if len(data) < 3 or kind not in ("a", "b"):
        raise ValueError("data")
    if kind == "a":
        factor = 2.0
    else:
        factor = _positive(scale, "scale")
    if factor > 1e3:
        raise ValueError("factor")
    square = width * width
    if square > 9.0:
        raise ValueError("square")
    draws = _count(order, "order", 0)
    if draws == 0:
        raise ValueError("order must be positive")
    if abs(low) >= 1.0:
        raise ValueError("low")
    if 2 * high - low <= 1:
        raise ValueError("high")
    for value in data:
        if value < 0.0:
            raise ValueError("negative data")
    _rule(order)
    _other(size + 1)
    return size


def solve(rate, depth, least, name: str, top=50, share=None):
    _positive(rate, name)
    if depth < least or depth > top:
        raise ValueError("depth")
    if share is not None and share >= 1.0:
        raise ValueError("share")
    return rate * depth


def hands_on(speed, levels, rows, share=None, fast=False):
    data = [0.0 for _ in range(levels)]
    if fast:
        _other(levels)
    found = 2.0 * solve(speed, levels, 2, "speed", share=share)
    return sum(data) + found if fast else solve(rows, 3, 1, "rows")


def through_another(speed, levels):
    return hands_on(speed, levels, rows=3)


def with_a_way_out(speed, levels):
    if speed == 1.0:
        return 0.0
    return hands_on(speed, levels, rows=3)


@dataclass(frozen=True)
class Law:
    scale: float
    count: int = 3

    def __post_init__(self):
        object.__setattr__(self, "scale", _positive(self.scale, "scale"))
        if self.count < 2:
            raise ValueError("count")


class Grid:
    def __init__(self, size):
        _other(size)
        self.size = size


def builds(width, number, size):
    return Law(width, count=number), Grid(size)
'''


@pytest.fixture(scope="module")
def symbol(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Return the name of a function in a module of its own."""
    folder = tmp_path_factory.mktemp("checks")
    (folder / "module_with_checks.py").write_text(_MODULE, encoding="utf-8")
    sys.path.insert(0, str(folder))
    try:
        importlib.import_module("module_with_checks")
    finally:
        sys.path.remove(str(folder))
    return "module_with_checks.method"


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        ('width = _positive(x, "x")', "x > 0"),
        ('_count(n, "n", 2)', "n >= 2"),
        ("if not 0.0 < p < 0.5:", "p > 0, p < 1/2"),
        ("if scale is not None and not scale >= 1e-3:", "scale >= 1/1000"),
        ("if len(data) < 3", "len(data) >= 3"),
        ('raise ValueError("order must be positive")', "order > 0"),
        ("if abs(low) >= 1.0:", "low > -1, low < 1"),
        ("if 2 * high - low <= 1:", "high + -1/2*low > 1/2"),
        ("if not 1 <= order <= _LIMIT:", "order >= 1, order <= 50"),
        ("if factor > 1e3:", "scale <= 1000"),
    ],
)
def test_bounds_of_each_form(symbol: str, quote: str, expected: str) -> None:
    """A bound is read from a test, a checking function, a default and a helper."""
    assert ", ".join(map(str, bounds.bounds_of(symbol, quote))) == expected


@pytest.mark.parametrize(
    "quote",
    [
        "if square > 9.0:",  # a computed value
        "if value < 0.0:",  # an entry of a loop
        "if size < 4:",  # the helper gets another value
        "return size",
        "no such line",
    ],
)
def test_lines_without_a_bound_are_left_out(symbol: str, quote: str) -> None:
    """Nothing is read from a name that may hold something else."""
    with pytest.raises(bounds.NoBound):
        bounds.bounds_of(symbol, quote)


def test_lines_that_run_on_every_call(symbol: str) -> None:
    """The checks of a whole function are found without quotes."""
    found = {str(b) for _, lines in bounds.checked_in(symbol) for b in lines}
    assert {"x > 0", "n >= 2", "p < 1/2", "scale >= 1/1000"} <= found
    assert not any("square" in item or "factor" in item for item in found)


def test_bounds_of_a_called_function(symbol: str) -> None:
    """An input that is handed on unchanged has the bounds of the called function."""
    module = symbol.rpartition(".")[0]
    found = bounds.handed_on(f"{module}.hands_on")
    call = 'solve(speed, levels, 2, "speed", share=share)'
    assert [(line, [str(b) for b in lines]) for line, lines in found] == [
        (call, ["speed > 0"]),
        (call, ["levels >= 2", "levels <= 50"]),
        (call, ["share < 1"]),
    ]
    read = bounds.bounds_of(f"{module}.hands_on", call)
    assert read == [bound for _, lines in found for bound in lines]
    further = bounds.handed_on(f"{module}.through_another")
    assert [str(b) for _, lines in further for b in lines] == [
        "speed > 0",
        "levels >= 2",
        "levels <= 50",
    ]
    assert bounds.handed_on(f"{module}.with_a_way_out") == []
    built = bounds.handed_on(f"{module}.builds")
    assert [(line, [str(b) for b in lines]) for line, lines in built] == [
        ("Law(width, count=number)", ["width > 0"]),
        ("Law(width, count=number)", ["number >= 2"]),
        ("Grid(size)", ["size >= 4"]),
    ]


def test_a_long_call_is_quoted_in_part() -> None:
    """The quote ends with the input and is found again in the code."""
    chain = "uncertis.inverse.sampling.laplace.pcn_chain"
    quotes = {str(b): line for line, found in bounds.handed_on(chain) for b in found}
    quote = quotes["max_beta <= 1"]
    assert quote.endswith("max_beta=max_beta") and len(quote) <= 120
    assert "max_beta <= 1" in map(str, bounds.bounds_of(chain, quote))


def test_constraints_have_integers_only() -> None:
    """A decimal bound is scaled, and one that needs large integers is refused."""
    bound = bounds.Bound.of({"p": 1}, "<", Fraction(1, 2))
    assert bound.constraint() == {"terms": {"p": 2}, "op": "<", "value": 1}
    assert str(bounds.Bound.of({"n": -1}, "<", -3).rounded()) == "n >= 4"
    with pytest.raises(bounds.NoBound):
        bounds.Bound.of({"p": 1}, ">", Fraction(1, 10**12)).constraint()


def test_stated_bounds_are_those_of_the_code() -> None:
    """Of all stated bounds, the quoted line contradicts none.

    The two that are named accept one unit of rounding above 1 and take it for 1.
    """
    path = Path(bounds.__file__).with_name("contracts.json")
    found = bounds.compare(json.loads(path.read_text(encoding="utf-8")))
    other = found["stated, and the quoted line does not check it"]
    assert [line.split()[0] for line in other] == [
        "uncertis.obrien_fleming_spending",
        "uncertis.pocock_spending",
    ]
    assert len(found["stated as the code checks it"]) > 6_800
    assert len(found["stated, and the quoted line cannot be read"]) < 40
