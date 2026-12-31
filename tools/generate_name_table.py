"""Write the table of the places of all public names (ADR-0712).

Usage (from the repository root)::

    python tools/generate_name_table.py --check
    python tools/generate_name_table.py --write
    python tools/generate_name_table.py --alone

Every package file under ``src/uncertis`` lists its names with import statements under
``if TYPE_CHECKING``. They are not run. This program reads them and writes
``src/uncertis/_where.py``: for every package the module that defines a name. If a
package offers a name of another package, the table holds the defining module, so that
one import is enough.

``--check`` returns 1 if the file differs from what would be written. ``--alone``
starts a process for every module of the library and imports it before all others. The
order in which modules are loaded depends on the program, so any of them can be first.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src"
TARGET = SOURCE / "uncertis" / "_where.py"
WIDTH = 88
HEAD = '''"""The module that defines each public name of a package.

Written by ``tools/generate_name_table.py``; do not edit. ``uncertis._on_demand``
explains what the table is for.

References:
    [REF-PEP-562].

"""

from __future__ import annotations

from typing import Final

#: Package, defining module, names.
MODULES: Final[dict[str, dict[str, str]]] = {
'''


def packages(source: Path = SOURCE) -> dict[str, Path]:
    """Return the files of all packages by the full name of the package."""
    return {
        ".".join(path.parent.relative_to(source).parts): path
        for path in sorted(source.rglob("__init__.py"))
    }


def is_guard(node: ast.stmt) -> bool:
    """Return whether a statement is ``if TYPE_CHECKING``."""
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
    )


def statements(path: Path) -> Iterator[ast.ImportFrom]:
    """Return the import statements that list the names of a package.

    Raises:
        ValueError: If the block holds anything else than imports of names from one
            absolute place.

    """
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not is_guard(node):
            continue
        assert isinstance(node, ast.If)
        for entry in node.body:
            if (
                not isinstance(entry, ast.ImportFrom)
                or entry.level
                or entry.module is None
                or any(alias.asname not in (None, alias.name) for alias in entry.names)
            ):
                place = f"{path}:{entry.lineno}"
                raise ValueError(f"{place} is not a plain import of names")
            yield entry


def table(source: Path = SOURCE) -> dict[str, dict[str, list[str]]]:
    """Return the names of every package by the module that defines them."""
    listed = {
        package: {
            alias.name: entry.module or ""
            for entry in statements(path)
            for alias in entry.names
        }
        for package, path in packages(source).items()
    }

    def home(module: str, name: str) -> str:
        while name in listed.get(module, {}):
            module = listed[module][name]
        return module

    found: dict[str, dict[str, list[str]]] = {}
    for package, names in listed.items():
        for name, module in names.items():
            place = home(module, name)
            found.setdefault(package, {}).setdefault(place, []).append(name)
    return {
        package: {module: sorted(entries) for module, entries in sorted(places.items())}
        for package, places in sorted(found.items())
    }


def shared(
    names: dict[str, dict[str, list[str]]], source: Path = SOURCE
) -> dict[str, list[str]]:
    """Return the names of a package that one of its modules has as well."""
    found = {}
    for package, places in names.items():
        # Windows and macOS find the file "stability.py" under "Stability.py" too, so
        # the names are looked up in the list of the folder.
        folder = source.joinpath(*package.split("."))
        modules = {
            path.stem if path.suffix == ".py" else path.name
            for path in folder.iterdir()
            if path.suffix == ".py" or path.is_dir()
        }
        same = sorted(
            name for entries in places.values() for name in entries if name in modules
        )
        if same:
            found[package] = same
    return found


def text(source: Path = SOURCE) -> str:
    """Return the content of the table as a module of Python."""
    names = table(source)
    lines = []
    for package, places in names.items():
        lines.append(f'    "{package}": {{')
        for module, entries in places.items():
            value = " ".join(entries)
            line = f'        "{module}": "{value}",'
            if len(line) <= WIDTH:
                lines.append(line)
                continue
            pieces = [value]
            if len(value) > WIDTH - 14:
                pieces = textwrap.wrap(value, WIDTH - 15, break_long_words=False)
            lines.append(f'        "{module}": (')
            lines += [f'            "{piece} "' for piece in pieces[:-1]]
            lines += [f'            "{pieces[-1]}"', "        ),"]
        lines.append("    },")
    lines += [
        "}",
        "",
        "#: Names that are functions of a package and modules of it at the same time.",
        "SAME_AS_A_MODULE: Final[dict[str, frozenset[str]]] = {",
    ]
    for package, same in shared(names, source).items():
        entry = ", ".join(f'"{name}"' for name in same)
        line = f'    "{package}": frozenset({{{entry}}}),'
        if len(line) <= WIDTH:
            lines.append(line)
        else:
            lines += [
                f'    "{package}": frozenset(',
                f"        {{{entry}}}",
                "    ),",
            ]
    return HEAD + "\n".join(lines) + "\n}\n"


def refused_alone(source: Path = SOURCE) -> dict[str, str]:
    """Return the modules that cannot be imported first, with the last printed line."""
    modules = [
        ".".join(path.relative_to(source).with_suffix("").parts).removesuffix(
            ".__init__"
        )
        for path in sorted(source.rglob("*.py"))
    ]
    environment = {**os.environ, "PYTHONPATH": str(source)}

    def message(module: str) -> str:
        done = subprocess.run(
            [sys.executable, "-c", f"import {module}"],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        return done.stderr.strip().rsplit("\n", 1)[-1] if done.returncode else ""

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        found = dict(zip(modules, pool.map(message, modules), strict=True))
    return {module: text for module, text in found.items() if text}


def main(arguments: list[str] | None = None) -> int:
    """Write the table, or say whether it is up to date."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--write", action="store_true", help="write the file")
    choice.add_argument("--check", action="store_true", help="compare with the file")
    choice.add_argument("--alone", action="store_true", help="import each module first")
    options = parser.parse_args(arguments)
    if options.alone:
        refused = refused_alone()
        for module, reason in refused.items():
            print(f"{module}: {reason}")
        return int(bool(refused))
    wanted = text()
    if options.write:
        TARGET.write_text(wanted, encoding="utf-8", newline="\n")
        return 0
    if TARGET.exists() and TARGET.read_text(encoding="utf-8") == wanted:
        return 0
    print("src/uncertis/_where.py is not up to date; run this program with --write")
    return 1


if __name__ == "__main__":
    sys.exit(main())
