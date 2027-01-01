"""The program that runs the cited tests and watches what they start."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from science.ykn import cited_tests

_SIGNALS = "tests.test_references_signals.TransformTests::"
_DFT = "uncertis.measurement.signal.signal.dft"
_IDFT = "uncertis.measurement.signal.signal.idft"


def test_every_cited_test_has_a_file() -> None:
    """Every test of the register outside the proofs is found as a file."""
    contracts = json.loads((cited_tests.HERE / "contracts.json").read_text("utf-8"))
    cases = json.loads((cited_tests.HERE / "cases.json").read_text("utf-8"))
    want = cited_tests.wanted(contracts, cases)
    assert len(want) > 7_000
    assert [case for case in want if cited_tests.file_of(case) is None] == []
    one = cited_tests.wanted(contracts, cases, ["uncertis.dft"])
    assert set().union(*one.values()) == {_DFT}


def test_codes_of_functions_methods_and_classes() -> None:
    """A property, a method and a class are found behind their decorators."""
    law = "uncertis.stats.distributions.positive.weibull.Weibull"
    names = {
        name: {code.co_name for code in cited_tests.codes_of(name)}
        for name in (_DFT, f"{law}.quantile", f"{law}.mean", law)
    }
    assert names[_DFT] == {"dft"}
    assert names[f"{law}.quantile"] == {"quantile"}
    assert names[f"{law}.mean"] == {"mean"}
    assert {"quantile", "mean", "cdf"} <= names[law]
    with pytest.raises(ImportError):
        cited_tests.codes_of("no_such_package.function")


@pytest.mark.skipif(sys.version_info < (3, 12), reason="needs sys.monitoring")
def test_a_test_that_calls_another_function_is_named() -> None:
    """The test of ``dft`` starts ``dft`` but not ``idft``; a wrong name is found."""
    found = cited_tests.check(
        {
            f"{_SIGNALS}test_dft_by_its_defining_sum": [_DFT, _IDFT],
            f"{_SIGNALS}test_that_does_not_exist": [_DFT],
        }
    )
    assert found["passed"] == [f"{_SIGNALS}test_dft_by_its_defining_sum"]
    assert found["not found"] == [f"{_SIGNALS}test_that_does_not_exist"]
    assert found["did not start the function"] == [
        f"{_SIGNALS}test_dft_by_its_defining_sum -> {_IDFT}"
    ]


_SMALL = """
import pytest
from uncertis.measurement.signal.signal import dft


@pytest.mark.parametrize("size", [1, 2])
def test_every_size(size: int) -> None:
    assert size == 1 or dft((1.0, 1.0))[0] == 2.0


@pytest.mark.parametrize("total", [2.0, 3.0])
def test_one_value_is_wrong(total: float) -> None:
    assert dft((1.0, 1.0))[0] == total


@pytest.mark.skip(reason="an example")
def test_left_out() -> None:
    dft((1.0, 1.0))
"""


@pytest.mark.skipif(sys.version_info < (3, 12), reason="needs sys.monitoring")
def test_parameters_failures_and_skips(tmp_path: Path) -> None:
    """All parameters of a test count together, and a failure is not hidden."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_small.py").write_text(_SMALL, encoding="utf-8")
    names = ("test_every_size", "test_one_value_is_wrong", "test_left_out")
    cases = [f"tests.test_small::{name}" for name in names]
    found = cited_tests.check({case: [_DFT] for case in cases}, root=tmp_path)
    assert found["passed"] == [cases[0]]
    assert found["failed"] == [cases[1]]
    assert found["skipped"] == [cases[2]]
    assert found["did not start the function"] == []
