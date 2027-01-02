"""Add method contracts to the registers and declare them in the source.

``python science/ykn/add_contracts.py <entries.json>``

Each entry of the file holds ``method_id``, ``operation``, ``public_symbol``,
``spec`` and ``cases``; the last two have the form of ``contracts.json`` and
``cases.json``. Nothing is written unless every entry passes these checks:

- its method ID is free, and its function is found and declares no other method;
- each assumption is one of ``assumptions.json`` and has the kind stated there;
- each claim has the prefix of its method and exactly one record of its tests;
- the summary has at most 200 characters.

The entries are then appended to both registers, and each function gets its
``@scientific_method`` declaration. ``tests/test_ykn_contracts.py`` checks the
quoted lines afterwards, and ``review_queue.py --stamp`` records who read them.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
_IMPORT = "from uncertis._scimeta import scientific_method as _scientific_method"
_LINE = 88


def find_definition(text: str, qualname: str) -> ast.FunctionDef | ast.ClassDef | None:
    """Return the function or class ``qualname`` of a module."""
    scope: list[ast.stmt] = ast.parse(text).body
    found: ast.FunctionDef | ast.ClassDef | None = None
    for part in qualname.split("."):
        found = None
        for node in scope:
            if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name == part:
                found = node
        if found is None:
            return None
        scope = found.body
    return found


def declared_method(node: ast.FunctionDef | ast.ClassDef) -> str | None:
    """Return the method ID that a definition declares."""
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call):
            name = ast.unparse(decorator.func).rpartition(".")[2].strip("_")
            if name == "scientific_method":
                return str(ast.literal_eval(decorator.args[0]))
    return None


def declaration(method_id: str, operation: str, indent: str = "") -> str:
    """Return the decorator in the layout of the repository."""
    name, task = json.dumps(method_id), f"operation={json.dumps(operation)}"
    one = f"{indent}@_scientific_method({name}, {task})"
    if len(one) <= _LINE:
        return one
    two = f"{indent}    {name}, {task}"
    inner = [two] if len(two) <= _LINE else [f"{indent}    {v}," for v in (name, task)]
    return "\n".join([f"{indent}@_scientific_method(", *inner, f"{indent})"])


def declare(text: str, methods: Mapping[str, tuple[str, str]]) -> str:
    """Return a module in which each function declares its method.

    ``methods`` maps the qualified names to pairs of method ID and operation.
    """
    lines = text.splitlines()
    places = {}
    for qualname, (method_id, operation) in methods.items():
        node = find_definition(text, qualname)
        if node is None:
            raise LookupError(f"{qualname} is not defined")
        if declared_method(node) is not None:
            continue
        line = lines[node.lineno - 1]
        indent = line[: len(line) - len(line.lstrip())]
        places[node.lineno - 1] = declaration(method_id, operation, indent)
    for number in sorted(places, reverse=True):
        lines.insert(number, places[number])
    if _IMPORT not in text:
        lines.insert(_place_of_import(ast.parse("\n".join(lines)).body), _IMPORT)
    return "\n".join(lines) + "\n"


def _place_of_import(body: list[ast.stmt]) -> int:
    """Return the line before which the import keeps the imports in order."""
    place = 0
    for node in body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            key = (
                ("", "")
                if isinstance(node, ast.Import)
                else (node.module or "", node.names[0].name)
            )
            own = key[0].split(".")[0] == "uncertis"
            if own and key > ("uncertis._scimeta", "scientific_method"):
                return node.lineno - 1
            place = node.end_lineno or node.lineno
        elif place and not (isinstance(node, ast.Expr)):
            break
    return place


def problems(
    entries: Iterable[Mapping[str, Any]],
    contracts: Mapping[str, Any],
    assumptions: Mapping[str, Any],
    sources: Mapping[str, str],
) -> list[str]:
    """Return what keeps the entries out of the registers.

    ``sources`` maps each public symbol to the text of its module.
    """
    entries = list(entries)
    found = []
    ids = Counter(entry["method_id"] for entry in entries)
    known = {item["public_symbol"] for item in contracts.values()}
    for entry in entries:
        name, symbol, spec = entry["method_id"], entry["public_symbol"], entry["spec"]
        if name in contracts or ids[name] > 1:
            found.append(f"{name}: the method ID is taken")
        if symbol in known:
            found.append(f"{name}: {symbol} has a contract")
        if len(spec["summary"]) > 200:
            found.append(f"{name}: the summary is longer than 200 characters")
        node = find_definition(sources[symbol], entry["qualname"])
        if node is None or declared_method(node) not in (None, name):
            found.append(f"{name}: {symbol} is not found or declares another method")
        for condition in spec["conditions"]:
            kind, _, word = condition["id"].partition(".")
            if (
                kind == "A"
                and assumptions.get(word, {}).get("kind") != (condition["kind"])
            ):
                found.append(f"{name}: no assumption {word} of this kind")
        claims = [claim["claim_id"] for claim in spec["required_claims"]]
        records = [record["claim_id"] for record in entry["cases"]]
        if sorted(claims) != sorted(records) or len(set(claims)) != len(claims):
            found.append(f"{name}: claims and records differ")
        if not all(claim.startswith(f"{name}#") for claim in claims):
            found.append(f"{name}: a claim has another prefix")
    return found


def _module_of(symbol: str) -> tuple[Path, str]:
    """Return the file and the qualified name of a public symbol."""
    parts = symbol.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        base = ROOT / "src" / Path(*parts[:cut])
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return path, ".".join(parts[cut:])
    raise LookupError(f"no module holds {symbol}")


def main(argv: list[str] | None = None) -> int:
    """Check the entries and write them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("entries", type=Path)
    args = parser.parse_args(argv)
    entries = json.loads(args.entries.read_text(encoding="utf-8"))
    contracts = json.loads((HERE / "contracts.json").read_text(encoding="utf-8"))
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    assumptions = json.loads((HERE / "assumptions.json").read_text(encoding="utf-8"))
    modules: dict[Path, dict[str, tuple[str, str]]] = {}
    sources = {}
    for entry in entries:
        path, entry["qualname"] = _module_of(entry["public_symbol"])
        sources[entry["public_symbol"]] = path.read_text(encoding="utf-8")
        modules.setdefault(path, {})[entry["qualname"]] = (
            entry["method_id"],
            entry["operation"],
        )
    found = problems(entries, contracts, assumptions, sources)
    if found:
        print(*found, sep="\n")
        return 1
    for path, methods in modules.items():
        text = declare(path.read_text(encoding="utf-8"), methods)
        path.write_text(text, encoding="utf-8", newline="\n")
    for entry in entries:
        contracts[entry["method_id"]] = {
            "public_symbol": entry["public_symbol"],
            "dependency_files": [],
            "spec": entry["spec"],
        }
        cases.extend(entry["cases"])
    for name, data in (("contracts.json", contracts), ("cases.json", cases)):
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        (HERE / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"added {len(entries)} contracts in {len(modules)} modules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
