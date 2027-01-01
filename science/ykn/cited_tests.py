"""Run the tests that the claims cite, and watch whether each starts its method.

A claim names a test. That the test exists and contains the quoted assertion is
checked by ``tests/test_ykn_contracts.py``. That it passes, and that it calls the
function of the contract at all, is checked here by running it:

    python -m science.ykn.cited_tests                         # all claims
    python -m science.ykn.cited_tests --method uncertis.dft   # some contracts
    python -m science.ykn.cited_tests --workers 2 --json out.json

The tests of one file run in one process of pytest, with this module as plugin. It
asks the interpreter (``sys.monitoring``, Python 3.12 or later) to report the first
start of the functions concerned and nothing else, so a test runs at its usual
speed. A compiled kernel can replace a function as a whole; a test that did not
start its function is therefore run again with the kernels switched off.

Claims of the kind ``formal_proof`` are left out: a proof starts no function.
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Generator, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from types import CodeType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
#: The name under which pytest loads this module, also when it runs as a script.
_MODULE = "science.ykn.cited_tests"
#: Variable of the environment that names the plan of one process of pytest.
_PLAN = "UNCERTIS_CITED_TESTS"
#: Number of the tool for ``sys.monitoring``; 3 and 4 are free for programs.
_TOOL = 3


def wanted(
    contracts: Mapping[str, Any],
    cases: Iterable[Mapping[str, Any]],
    methods: Iterable[str] = (),
) -> dict[str, list[str]]:
    """Map every cited test to the functions of the contracts that cite it."""
    chosen = set(methods) or set(contracts)
    found: dict[str, set[str]] = defaultdict(set)
    for record in cases:
        method = record["claim_id"].partition("#")[0]
        if method in chosen and record["kind"] != "formal_proof":
            for case in record["cases"]:
                found[case].add(contracts[method]["public_symbol"])
    return {case: sorted(symbols) for case, symbols in sorted(found.items())}


def file_of(case: str, root: Path = ROOT) -> str | None:
    """Return the file of a test written ``package.module.Class::name``."""
    parts = case.partition("::")[0].split(".")
    for cut in range(len(parts), 0, -1):
        path = "/".join(parts[:cut]) + ".py"
        if (root / path).is_file():
            return path
    return None


def case_of(nodeid: str) -> str:
    """Return the name of a test in the register for its node in pytest."""
    path, *rest = nodeid.split("[")[0].split("::")
    return ".".join([path[:-3].replace("/", "."), *rest[:-1]]) + "::" + rest[-1]


def _code_of(member: Any) -> set[CodeType]:
    """Return the code of a function behind its decorators, or nothing."""
    member = getattr(member, "fget", None) or getattr(member, "__func__", member)
    member = inspect.unwrap(getattr(member, "func", member))
    code = getattr(member, "__code__", None)
    return {code} if code else set()


def codes_of(symbol: str) -> set[CodeType]:
    """Return the code objects whose start counts as a start of ``symbol``.

    For a function or a method this is its own code; for a class it is the code of
    every function that the class and its parents in the library define.
    """
    parts = symbol.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            target = import_module(".".join(parts[:cut]))
            break
        except ImportError:
            continue
    else:
        raise ImportError(symbol)
    for part in parts[cut:]:
        owner, target = target, getattr(target, part)
        if isinstance(owner, type):
            target = inspect.getattr_static(owner, part)
    if not isinstance(target, type):
        return _code_of(target)
    return {
        code
        for parent in target.__mro__
        if parent.__module__.startswith("uncertis")
        for member in vars(parent).values()
        for code in _code_of(member)
    }


_OUTCOME: pytest.StashKey[dict[str, str]] = pytest.StashKey()


class Watcher:
    """Plugin that keeps the cited tests and notes which functions each starts."""

    def __init__(self, want: Mapping[str, list[str]], out: Path) -> None:
        """Prepare the interpreter; no function is watched before a test begins."""
        self.want, self.out = want, out
        self.codes = functools.cache(codes_of)
        self.started: set[CodeType] = set()
        self.monitoring = sys.monitoring
        self.event = self.monitoring.events.PY_START
        self.monitoring.use_tool_id(_TOOL, _MODULE)
        self.monitoring.register_callback(_TOOL, self.event, self._start)

    def _start(self, code: CodeType, _offset: int) -> object:
        """Note the first start of a function and ask for no more of them."""
        self.started.add(code)
        return self.monitoring.DISABLE

    def pytest_collection_modifyitems(self, config: Any, items: list[Any]) -> None:
        """Leave out the tests that no claim cites."""
        others = [item for item in items if case_of(item.nodeid) not in self.want]
        config.hook.pytest_deselected(items=others)
        items[:] = [item for item in items if case_of(item.nodeid) in self.want]

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item: Any) -> Generator[None, Any, Any]:
        """Watch the functions of one test while it runs, and write a row."""
        name = case_of(item.nodeid)
        codes = {symbol: self.codes(symbol) for symbol in self.want[name]}
        for code in set().union(*codes.values()):
            self.monitoring.set_local_events(_TOOL, code, self.event)
        self.started.clear()
        self.monitoring.restart_events()
        item.stash[_OUTCOME] = {}
        try:
            return (yield)
        finally:
            starts = {name: bool(code & self.started) for name, code in codes.items()}
            row = {"case": name, "starts": starts, "outcome": item.stash[_OUTCOME]}
            with self.out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            for code in set().union(*codes.values()):
                self.monitoring.set_local_events(_TOOL, code, 0)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item: Any) -> Generator[None, Any, Any]:
        """Keep the outcome of the preparation, the test and the cleaning up."""
        report = yield
        item.stash[_OUTCOME][report.when] = report.outcome
        return report


def pytest_configure(config: Any) -> None:
    """Register the plugin in the processes that this program starts."""
    if _PLAN in os.environ:
        plan = json.loads(Path(os.environ[_PLAN]).read_text(encoding="utf-8"))
        config.pluginmanager.register(Watcher(plan["wanted"], Path(plan["out"])))


def _joined(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Join the rows of a test with several parameters into one.

    It passed when every parameter passed, was skipped when all were, and started
    a function when one of them did.
    """
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        outcomes = set(row["outcome"].values())
        result = "passed" if row["outcome"].get("call") == "passed" else "skipped"
        result = "failed" if "failed" in outcomes else result
        one = found.setdefault(row["case"], {"results": set(), "starts": {}})
        one["results"].add(result)
        for symbol, started in row["starts"].items():
            one["starts"][symbol] = one["starts"].get(symbol, False) or started
    for one in found.values():
        results = one.pop("results")
        one["result"] = next(r for r in ("failed", "passed", "skipped") if r in results)
    return found


def run(
    want: Mapping[str, list[str]],
    *,
    root: Path = ROOT,
    workers: int = 1,
    kernels: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run the cited tests file by file.

    The record of a test holds its ``result`` and ``starts``, which says for each
    function whether the test started it. A test that does not exist has no record.
    """
    files: dict[str, list[str]] = defaultdict(list)
    for case in want:
        path = file_of(case, root)
        if path is not None:
            files[path].append(case)
    places = (root / "src", root, ROOT / "src", ROOT)

    def one(path: str) -> list[dict[str, Any]]:
        """Run the cited tests of one file in a process of their own."""
        with tempfile.TemporaryDirectory() as folder:
            plan, out = Path(folder) / "plan.json", Path(folder) / "rows.jsonl"
            some = {case: want[case] for case in files[path]}
            plan.write_text(json.dumps({"wanted": some, "out": str(out)}), "utf-8")
            out.touch()
            environment = dict(os.environ)
            environment[_PLAN] = str(plan)
            environment["PYTHONPATH"] = os.pathsep.join(map(str, places))
            if not kernels:
                environment["UNCERTIS_KERNELS"] = "off"
            command = [sys.executable, "-m", "pytest", "-q", "-p", _MODULE]
            command += ["-p", "no:cacheprovider", path]
            subprocess.run(command, cwd=root, env=environment, capture_output=True)
            lines = out.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    order = sorted(files, key=lambda path: -len(files[path]))
    with ThreadPoolExecutor(workers) as pool:
        return _joined(row for rows in pool.map(one, order) for row in rows)


def check(
    want: Mapping[str, list[str]], *, root: Path = ROOT, workers: int = 1
) -> dict[str, list[str]]:
    """Run the tests and sort them by what was found.

    The last list, ``did not start the function``, names tests that passed.
    """
    records = run(want, root=root, workers=workers)
    again = {
        case: want[case]
        for case, record in records.items()
        if record["result"] == "passed" and not all(record["starts"].values())
    }
    for case, second in run(again, root=root, workers=workers, kernels=False).items():
        starts = records[case]["starts"]
        records[case]["starts"] = {s: starts[s] or second["starts"][s] for s in starts}
    lists = ("passed", "failed", "skipped", "not found", "did not start the function")
    found: dict[str, list[str]] = {name: [] for name in lists}
    for case in want:
        record = records.get(case, {"result": "not found", "starts": {}})
        found[record["result"]].append(case)
        if record["result"] == "passed":
            found["did not start the function"] += [
                f"{case} -> {symbol}"
                for symbol, started in record["starts"].items()
                if not started
            ]
    return found


def main(argv: list[str] | None = None) -> int:
    """Run the cited tests of all or of some contracts and print what was found."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--method", nargs="+", default=[], metavar="METHOD_ID")
    parser.add_argument("--workers", type=int, default=1, help="processes at a time")
    parser.add_argument("--json", type=Path, metavar="FILE", help="write all names")
    options = parser.parse_args(argv)
    if sys.version_info < (3, 12):
        parser.error("this program needs Python 3.12 or later")
    contracts = json.loads((HERE / "contracts.json").read_text(encoding="utf-8"))
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    unknown = sorted(set(options.method) - set(contracts))
    if unknown:
        parser.error(f"no contract with the ID {', '.join(unknown)}")
    found = check(wanted(contracts, cases, options.method), workers=options.workers)
    for name, entries in found.items():
        print(f"{len(entries):6}  {name}")
        for entry in entries if name != "passed" else ():
            print("       ", entry)
    if options.json:
        options.json.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    return 1 if found["failed"] or found["not found"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
