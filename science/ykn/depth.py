"""Measure how much the method contracts say, and list those that say little.

``python science/ykn/depth.py`` prints the numbers; ``--list <measure>`` prints
the method IDs or functions behind one of them, ``--json`` all of them.

A contract is *deep* when a reader learns from it when the method may be used:
it names the assumptions that no code checks, a limit of the result and at
least one test against an independent reference. None of the numbers says that a
contract is right; ``review_queue.py`` records who has read it.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def exported_functions(signatures: Mapping[str, Any]) -> dict[str, set[str]]:
    """Map every exported function to the names under which it is found.

    Functions that draw are left out: their result is a picture.
    """
    found: dict[str, set[str]] = defaultdict(set)
    for module, names in signatures["modules"].items():
        for name, item in names.items():
            if item["kind"] != "function" or ".visualization" in module:
                continue
            target = inspect.unwrap(getattr(import_module(module), name))
            symbol = f"{target.__module__}.{target.__qualname__}"
            if ".visualization" not in symbol:
                found[symbol] |= {symbol, f"{module}.{name}"}
    return found


def measures(
    contracts: Mapping[str, Any],
    cases: Iterable[Mapping[str, Any]],
    assumptions: Mapping[str, Any],
    exported: Mapping[str, set[str]],
) -> dict[str, list[str]]:
    """Return for every measure the names that it counts."""
    records = {record["claim_id"]: record for record in cases}
    covered = {entry["public_symbol"] for entry in contracts.values()}
    found: dict[str, list[str]] = {
        "functions without a contract": sorted(
            symbol for symbol, names in exported.items() if not names & covered
        ),
        "contracts": sorted(contracts),
        "without an assumption": [],
        "without a limitation": [],
        "without an independent test": [],
        "without assumption, limitation and independent test": [],
        "independent claims without shared dependencies": [],
    }
    kinds: dict[str, set[str]] = defaultdict(set)
    for name, entry in contracts.items():
        spec = entry["spec"]
        named = [c for c in spec["conditions"] if c["kind"] != "executable"]
        for condition in named:
            kinds[condition["id"]].add(condition["kind"])
        tests = [records.get(c["claim_id"], {}) for c in spec["required_claims"]]
        independent = [r for r in tests if r.get("kind") not in (None, "code_test")]
        missing = (not named, not spec["limitations"], not independent)
        for label, lacks in zip(list(found)[2:5], missing, strict=True):
            if lacks:
                found[label].append(name)
        if all(missing):
            found["without assumption, limitation and independent test"].append(name)
        found["independent claims without shared dependencies"] += [
            record["claim_id"]
            for record in independent
            if record["kind"] == "independent_numerical_test"
            and "shared_dependencies" not in record["oracle"]
        ]
    shared = {f"A.{word}" for word in assumptions}
    found["names of assumptions"] = sorted(kinds)
    found["names of assumptions outside the shared register"] = sorted(
        set(kinds) - shared
    )
    found["names of assumptions with two kinds"] = sorted(
        name for name, both in kinds.items() if len(both) > 1
    )
    return found


def main(argv: list[str] | None = None) -> int:
    """Print the measures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print all names")
    parser.add_argument("--list", metavar="MEASURE", help="print the names of one")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))

    def read(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    found = measures(
        read(HERE / "contracts.json"),
        read(HERE / "cases.json"),
        read(HERE / "assumptions.json"),
        exported_functions(read(ROOT / "docs/api-signatures.json")),
    )
    if args.json:
        print(json.dumps(found, indent=1))
    elif args.list:
        print(*found[args.list], sep="\n")
    else:
        for name, names in found.items():
            print(f"{len(names):6}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
