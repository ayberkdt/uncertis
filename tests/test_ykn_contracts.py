"""Keep the YKN method contracts tied to the code and tests they quote.

Each contract in ``science/ykn/contracts.json`` names a public symbol, and its
conditions quote the source lines that check them (``x_condition_basis``), in the
function itself or in a private function of its module that it calls.
Each claim in ``science/ykn/cases.json`` names the tests that support it and
quotes the assertion line (``basis``). These tests fail as soon as an edit
removes a quoted line, renames a test or moves a method declaration, so a
contract cannot silently drift away from the code it describes.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import unicodedata
from functools import cache
from importlib import import_module
from pathlib import Path

from uncertis._scimeta import metadata_of

_ROOT = Path(__file__).resolve().parents[1]
_CONTRACTS = json.loads(
    (_ROOT / "science/ykn/contracts.json").read_text(encoding="utf-8")
)
_CASES = json.loads((_ROOT / "science/ykn/cases.json").read_text(encoding="utf-8"))
#: The shared names of assumptions, with their kinds (ADR-0768).
_ASSUMPTIONS = json.loads(
    (_ROOT / "science/ykn/assumptions.json").read_text(encoding="utf-8")
)
#: Claims a contract requires on purpose before any test supports them; the
#: evidence audit reports them as open (science/ykn/README.md).
_OPEN_CLAIMS = frozenset({"uncertis.orbital_cubature_transform#collision_validation"})
#: Bounds on a part of an input: an entry of a pair or a list, or a dimension.
_PARTS = frozenset(
    {
        ("uncertis.calibrate_linear_gaussian", "prior_dimension"),
        ("uncertis.delayed_acceptance_metropolis", "step"),
        ("uncertis.fit_pinn_1d", "high"),
        ("uncertis.fit_pinn_1d", "low"),
        ("uncertis.fit_stochastic_kriging", "size"),
        ("uncertis.product_grid", "count"),
        ("uncertis.pump_operating_point", "h0"),
        ("uncertis.randomized_latin_square", "symbols"),
        ("uncertis.uniform_area", "u_values"),
    }
)
#: Two frequencies of one body, which the contract describes as one quantity.
_ONE_QUANTITY = (
    "uncertis.remaining_equilibrium_frequency",
    "orbit.equilibrium.frequency",
)


def _squash(text: str) -> str:
    """Compare quotes without layout: lower-case letters and digits only."""
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKD", text).lower())


def _resolve(symbol: str) -> object:
    """Import ``symbol`` (``package.module.Name`` or ``package.module.Class.name``)."""
    parts = symbol.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            target: object = import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for part in parts[cut:]:
            target = getattr(target, part)
        return target
    raise ImportError(symbol)


@cache
def _test_functions(path: str) -> dict[str, str]:
    """Map ``Class::test`` and ``::test`` of a test file to their source."""
    text = (_ROOT / path).read_text(encoding="utf-8")
    lines = text.splitlines()
    found: dict[str, str] = {}

    def add(owner: str, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[f"{owner}::{node.name}"] = "\n".join(
                lines[node.lineno - 1 : node.end_lineno]
            )

    for node in ast.parse(text).body:
        add("", node)
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                add(node.name, item)
    return found


def _case_source(case: str) -> str | None:
    """Return the source of a registry case ``tests.module.Class::test``."""
    head, _, test = case.partition("::")
    parts = head.split(".")
    for cut in range(len(parts), 0, -1):
        path = "/".join(parts[:cut]) + ".py"
        if (_ROOT / path).is_file():
            owner = ".".join(parts[cut:])
            return _test_functions(path).get(f"{owner}::{test}")
    return None


def test_bounds_are_on_inputs_and_quantities_are_apart() -> None:
    """A bound in numbers is on an input, or on the length of one.

    YKN takes two variables with the same quantity for one, so two inputs of a
    contract need two quantities, and a quantity one domain and unit.
    """
    failures = []
    for method_id, entry in _CONTRACTS.items():
        inputs = entry["spec"]["inputs"]
        known = {port["name"] for port in inputs if not port["shape"]}
        known |= {axis for port in inputs for axis in port["shape"]}
        names: dict[str, set[str]] = {}
        kinds: dict[str, set[tuple[str | None, str | None]]] = {}
        for condition in entry["spec"]["conditions"]:
            variables = condition.get("variables", {})
            used = {
                name for c in condition.get("constraints", ()) for name in c["terms"]
            }
            if used != set(variables):
                failures.append((method_id, condition["id"], "variables"))
            for name, item in variables.items():
                names.setdefault(item["quantity"], set()).add(name)
                kind = (item.get("unit"), item.get("domain"))
                kinds.setdefault(item["quantity"], set()).add(kind)
                if name not in known and (method_id, name) not in _PARTS:
                    failures.append((method_id, condition["id"], f"input {name}"))
        for quantity, found in names.items():
            if len(found) > 1 and (method_id, quantity) != _ONE_QUANTITY:
                failures.append((method_id, quantity, f"stands for {sorted(found)}"))
        for quantity, both in kinds.items():
            if len(both) > 1:
                failures.append((method_id, quantity, f"declared as {both}"))
    assert not failures, failures[:20]


def test_contracts_name_declared_symbols() -> None:
    """Every contract's symbol exists and declares that method ID."""
    failures = []
    for method_id, entry in _CONTRACTS.items():
        try:
            target = _resolve(entry["public_symbol"])
        except (ImportError, AttributeError) as exc:
            failures.append((method_id, f"cannot import: {exc}"))
            continue
        method = (metadata_of(inspect.unwrap(target)) or {}).get("method") or {}
        if method.get("method_id") != method_id:
            failures.append((method_id, f"declares {method.get('method_id')!r}"))
    assert not failures, failures[:20]


@cache
def _parts(module: str) -> dict[str, tuple[str, frozenset[str]]]:
    """Source of each function and class of a module, with the names it uses.

    Those of the private modules in the same package from which the module imports are
    included.
    """
    text = inspect.getsource(import_module(module))
    package = module.rpartition(".")[0]
    parts: dict[str, tuple[str, frozenset[str]]] = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith(f"{package}._"):
                parts = {**_parts(node.module), **parts}
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            used = frozenset(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
            parts[node.name] = ast.get_source_segment(text, node) or "", used
    return parts


def _source_with_helpers(symbol: str) -> str:
    """Source of a function and of the helpers in its module that it calls."""
    target = inspect.unwrap(_resolve(symbol))  # type: ignore[arg-type]
    source = inspect.getsource(target)  # type: ignore[arg-type]
    parts = _parts(target.__module__)
    found, waiting = [source], [n for n in parts if re.search(rf"\b{n}\b", source)]
    seen = set(waiting)
    while waiting:
        text, names = parts[waiting.pop()]
        found.append(text)
        fresh = (names & parts.keys()) - seen
        seen |= fresh
        waiting.extend(fresh)
    return "\n".join(found)


def test_condition_basis_lines_are_in_the_source() -> None:
    """Each quoted line is still in the function, or in a helper that it calls."""
    failures = []
    for method_id, entry in _CONTRACTS.items():
        basis = entry["spec"].get("x_condition_basis") or {}
        if not basis:
            continue
        source = _squash(
            inspect.getsource(inspect.unwrap(_resolve(entry["public_symbol"])))
        )
        missing = {c: q for c, q in basis.items() if _squash(q) not in source}
        if missing:
            source = _squash(_source_with_helpers(entry["public_symbol"]))
        for condition, line in missing.items():
            if _squash(line) not in source:
                failures.append((method_id, condition, line))
    assert not failures, failures[:20]


def test_an_assumption_has_one_kind() -> None:
    """One name has one kind everywhere, and a shared name that of its register."""
    kinds: dict[str, set[str]] = {
        f"A.{name}": {item["kind"]} for name, item in _ASSUMPTIONS.items()
    }
    users: dict[str, list[str]] = {}
    for method_id, entry in _CONTRACTS.items():
        for condition in entry["spec"]["conditions"]:
            if condition["kind"] != "executable":
                kinds.setdefault(condition["id"], set()).add(condition["kind"])
                users.setdefault(condition["id"], []).append(method_id)
    failures = [
        (name, users[name][:3]) for name, both in kinds.items() if len(both) > 1
    ]
    assert not failures, failures[:20]


@cache
def _registry_entries() -> dict[str, str]:
    """Return the text of every entry of the equation registry."""
    text = (_ROOT / "docs/equation-registry.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^### (?=EQ-)", text)[1:]
    return {part.split(None, 1)[0]: part for part in parts}


def test_quoted_sentences_are_in_their_place() -> None:
    """An assumption or limitation that is quoted stands where the contract says.

    The place is the docstring of the function or an entry of the registry. What a
    contract states without a place are words of its own.
    """
    failures = []
    for method_id, entry in _CONTRACTS.items():
        spec = entry["spec"]
        quotes = [
            (item["from"], item["quote"])
            for item in (spec.get("x_assumption_basis") or {}).values()
        ]
        quotes += [
            (place, spec["limitations"][int(number)])
            for number, place in (spec.get("x_limitation_basis") or {}).items()
        ]
        if not quotes:
            continue
        target = inspect.unwrap(_resolve(entry["public_symbol"]))  # type: ignore[arg-type]
        documented = _squash(inspect.getdoc(target) or "")
        for place, quote in quotes:
            text = (
                documented
                if place == "docstring"
                else _squash(_registry_entries().get(place, ""))
            )
            if _squash(quote) not in text:
                failures.append((method_id, place, quote))
    assert not failures, failures[:20]


def test_claims_cite_existing_tests_and_assertions() -> None:
    """Each claim's tests exist and one of them contains its quoted assertion."""
    claims = {
        claim["claim_id"]
        for entry in _CONTRACTS.values()
        for claim in entry["spec"]["required_claims"]
    }
    failures = []
    for record in _CASES:
        if record["claim_id"] not in claims:
            failures.append((record["claim_id"], "no contract requires this claim"))
            continue
        sources = [_case_source(case) for case in record["cases"]]
        missing = [
            case
            for case, source in zip(record["cases"], sources, strict=True)
            if source is None
        ]
        if missing:
            failures.append((record["claim_id"], f"missing tests {missing}"))
            continue
        basis = record.get("basis")
        if basis and not any(
            _squash(basis) in _squash(source or "") for source in sources
        ):
            failures.append((record["claim_id"], f"assertion not found: {basis}"))
    assert not failures, failures[:20]


def test_every_required_claim_has_cases() -> None:
    """A contract never requires a claim that no test record supports."""
    recorded = {record["claim_id"]: record for record in _CASES}
    failures = []
    for method_id, entry in _CONTRACTS.items():
        for claim in entry["spec"]["required_claims"]:
            record = recorded.get(claim["claim_id"])
            if record is None and claim["claim_id"] not in _OPEN_CLAIMS:
                failures.append((method_id, claim["claim_id"], "no cases"))
            elif record is not None and record["kind"] != claim["requirement"]["kind"]:
                failures.append(
                    (method_id, claim["claim_id"], "kind differs from its cases")
                )
    assert not failures, failures[:20]


#: YKN's oracle kinds (``ykn.evidence.records.ORACLE_KINDS``); the evidence
#: plugin refuses any other value when it marks a test.
_ORACLE_KINDS = frozenset(
    {
        "hand_derivation",
        "symbolic_or_high_precision",
        "independent_implementation",
        "certified_bound",
        "experimental",
        "formal_proof",
        "human_review",
        "exact_solution",
        "manufactured_solution",
        "manufactured_universe",
        "none",
    }
)


def test_claims_use_ykn_oracle_kinds() -> None:
    """Each claim's oracle is a YKN kind, and an independent test has one."""
    failures = []
    for record in _CASES:
        kind = record["oracle"]["kind"]
        if kind not in _ORACLE_KINDS:
            failures.append((record["claim_id"], f"oracle kind {kind!r}"))
        elif record["kind"] == "independent_numerical_test" and kind == "none":
            failures.append((record["claim_id"], "independent test without oracle"))
    assert not failures, failures[:20]


def test_every_contract_has_a_review_stamp() -> None:
    """A contract enters the register only with a review stamp.

    ``science/ykn/review_queue.py --stamp`` records a review and
    ``--accept-unflagged`` records the risk rule's acceptance; the queue then
    reopens a contract only where its code, tests or wording change.
    """
    stamps = json.loads(
        (_ROOT / "science/ykn/review_stamps.json").read_text(encoding="utf-8")
    )["stamps"]
    assert sorted(set(_CONTRACTS) - set(stamps))[:20] == []
    assert sorted(set(stamps) - set(_CONTRACTS))[:20] == []
