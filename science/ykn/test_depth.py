"""Regression test for the measures of the method contracts in ``depth.py``."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import depth  # noqa: E402


def test_depth_counts_what_is_missing() -> None:
    """One deep contract and one that only describes its ports."""
    test = {"claim_id": "uncertis.deep#a", "kind": "independent_numerical_test"}
    contracts = {
        "uncertis.deep": {
            "public_symbol": "uncertis.pkg.deep",
            "spec": {
                "conditions": [{"id": "A.smooth_function", "kind": "analytic"}],
                "limitations": ["Only for smooth functions."],
                "required_claims": [{"claim_id": "uncertis.deep#a"}],
            },
        },
        "uncertis.flat": {
            "public_symbol": "uncertis.pkg.flat",
            "spec": {
                "conditions": [{"id": "A.smooth_function", "kind": "empirical"}],
                "limitations": [],
                "required_claims": [],
            },
        },
    }
    exported = {name: {f"uncertis.pkg.{name}"} for name in ("deep", "flat", "new")}
    found = depth.measures(
        contracts, [{**test, "oracle": {}}], {"smooth_function": {}}, exported
    )
    assert found["functions without a contract"] == ["new"]
    assert found["without a limitation"] == ["uncertis.flat"]
    assert found["without an independent test"] == ["uncertis.flat"]
    assert found["names of assumptions with two kinds"] == ["A.smooth_function"]
    assert found["independent claims without shared dependencies"] == [
        "uncertis.deep#a"
    ]
    stated = {**test, "oracle": {"shared_dependencies": []}}
    found = depth.measures(contracts, [stated], {}, exported)
    assert found["independent claims without shared dependencies"] == []
    assert found["names of assumptions outside the shared register"] == [
        "A.smooth_function"
    ]
