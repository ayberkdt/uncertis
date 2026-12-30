"""Packages load a name when somebody asks for it (ADR-0712)."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import io
import json
import os
import pickle
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import uncertis
from uncertis._where import MODULES, SAME_AS_A_MODULE

SOURCE = Path(uncertis.__file__).parent
ROOT = SOURCE.parents[1]
#: Statements and the largest number of modules of the library that they may load.
STARTS = {
    "import uncertis.inverse, uncertis.measurement, uncertis.stats.inference": 10,
    "from uncertis.numerics.linalg import matmul": 15,
    "from uncertis.stats.distributions import Normal": 36,
    "from uncertis.stats.inference import no_u_turn_sampler": 70,
    "from uncertis.uq.modeling import ProbabilisticModel": 61,
    "from uncertis.inverse.filtering import kalman_filter": 28,
}


def generator() -> Any:
    """Return the program that writes the table, or skip outside of a checkout."""
    path = ROOT / "tools" / "generate_name_table.py"
    if not path.exists():
        raise unittest.SkipTest("the tools are part of a checkout only")
    spec = importlib.util.spec_from_file_location("generate_name_table", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def in_a_new_process(code: str) -> str:
    """Return what a program prints in a new interpreter."""
    environment = {**os.environ, "PYTHONPATH": str(SOURCE.parent)}
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise AssertionError(done.stderr[-2000:])
    return done.stdout


class Table(unittest.TestCase):
    """The written table and the package files say the same."""

    def test_table_is_up_to_date(self) -> None:
        """``tools/generate_name_table.py --write`` was run after the last change."""
        program = generator()
        self.assertEqual(
            (SOURCE / "_where.py").read_text(encoding="utf-8"), program.text()
        )

    def test_the_program_refuses_other_statements(self) -> None:
        """Only names from one absolute place can be loaded later."""
        program = generator()
        for text in (
            "from .core import kernels",
            "import math",
            "from math import pi as circle",
            "limit = 3",
        ):
            with self.subTest(text=text):
                file = mock.Mock()
                file.read_text.return_value = f"if TYPE_CHECKING:\n    {text}\n"
                with self.assertRaises(ValueError):
                    list(program.statements(file))

    def test_every_package_loads_on_demand(self) -> None:
        """No package file runs an import of the library at once."""
        for path in sorted(SOURCE.rglob("__init__.py")):
            if path.parent == SOURCE:
                continue
            with self.subTest(package=str(path.parent.relative_to(SOURCE))):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                at_once = [
                    node.module
                    for node in tree.body
                    if isinstance(node, ast.ImportFrom)
                    and (node.module or "").startswith("uncertis")
                ]
                self.assertEqual(at_once, [])
                names = {
                    target.id
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Tuple)
                    for target in node.elts
                    if isinstance(target, ast.Name)
                }
                self.assertLessEqual({"__getattr__", "__dir__"}, names)


class Names(unittest.TestCase):
    """A package behaves as if it had imported all of its names."""

    def test_same_objects(self) -> None:
        """A name of a package is the object of the module that defines it."""
        for package, places in MODULES.items():
            loaded = importlib.import_module(package)
            for module, names in places.items():
                home = importlib.import_module(module)
                for name in names.split():
                    with self.subTest(package=package, name=name):
                        self.assertIs(getattr(loaded, name), getattr(home, name))
                        self.assertIn(name, vars(loaded))

    def test_declared_names(self) -> None:
        """``__all__`` holds names that the table knows, and ``dir`` lists them."""
        for package, places in MODULES.items():
            loaded = importlib.import_module(package)
            known = {name for names in places.values() for name in names.split()}
            with self.subTest(package=package):
                self.assertLessEqual(set(getattr(loaded, "__all__", ())), known)
                self.assertLessEqual(known, set(dir(loaded)))
                self.assertEqual(dir(loaded), sorted(set(dir(loaded))))
                self.assertNotIn("names_of", dir(loaded))

    def test_star_import(self) -> None:
        """``from package import *`` brings all declared names."""
        space: dict[str, Any] = {}
        exec("from uncertis.numerics.fractional import *", space)
        from uncertis.numerics import fractional

        self.assertLessEqual(set(fractional.__all__), set(space))
        self.assertIs(space["mittag_leffler"], fractional.mittag_leffler)

    def test_unknown_name(self) -> None:
        """An unknown name is an ``AttributeError`` or an ``ImportError`` as usual."""
        from uncertis import numerics

        self.assertFalse(hasattr(numerics, "no_such_name"))
        self.assertFalse(hasattr(numerics, "__no_such_name__"))
        self.assertFalse(hasattr(numerics, "ode.fixed_step"))
        with self.assertRaisesRegex(AttributeError, "'uncertis.numerics' has no"):
            _ = numerics.no_such_name
        with self.assertRaisesRegex(ImportError, "cannot import name 'no_such_name'"):
            exec("from uncertis.numerics import no_such_name")

    def test_an_error_inside_of_a_module_is_not_hidden(self) -> None:
        """A module that cannot load says why."""
        from uncertis import numerics
        from uncertis._on_demand import _submodule

        original = __import__

        def broken(name: str, *rest: Any, **more: Any) -> Any:
            if name == "uncertis.numerics.absent_reason":
                raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
            return original(name, *rest, **more)

        with (
            mock.patch("builtins.__import__", broken),
            self.assertRaisesRegex(ModuleNotFoundError, "numpy"),
        ):
            _submodule("uncertis.numerics", "absent_reason")
        self.assertFalse(hasattr(numerics, "absent_reason"))

    def test_modules_are_attributes(self) -> None:
        """``package.module`` works without an import of the module."""
        printed = in_a_new_process(
            "import uncertis.numerics\n"
            "print(uncertis.numerics.ode.fixed_step.integrate_fixed_step.__name__)"
        )
        self.assertEqual(printed.strip(), "integrate_fixed_step")

    def test_help(self) -> None:
        """``help`` shows the names that nobody has asked for."""
        printed = in_a_new_process("import uncertis.numerics.fractional as f\nhelp(f)")
        self.assertIn("solve_fractional", printed)

    def test_pickle(self) -> None:
        """An object can be read in a process that has loaded nothing."""
        from uncertis.stats.distributions import Normal

        data = pickle.dumps(Normal(1.0, 2.0))
        printed = in_a_new_process(f"import pickle\nprint(pickle.loads({data!r}))")
        self.assertEqual(printed.strip(), "Normal(mu=1.0, sigma=2.0)")


class FunctionsWithTheNameOfTheirModule(unittest.TestCase):
    """The package offers the function, whatever is imported and in which order."""

    def test_every_one(self) -> None:
        """An import of the module does not hide the function."""
        for package, names in SAME_AS_A_MODULE.items():
            for name in sorted(names):
                for first in (f"import {package}.{name}", f"import {package}"):
                    with self.subTest(package=package, name=name, first=first):
                        printed = in_a_new_process(
                            f"{first}\nimport {package} as p, sys\n"
                            f"a = p.{name}\nimport {package}.{name}\n"
                            f"from {package} import {name} as b\n"
                            f"m = sys.modules['{package}.{name}']\n"
                            f"print(a is b is p.{name}, callable(a), type(m).__name__)"
                        )
                        self.assertEqual(printed.split()[:2], ["True", "True"])
                        self.assertIn(printed.split()[2], ("module", "_Package"))

    def test_no_other_name_is_shared(self) -> None:
        """All collisions are in the table."""
        for package, places in MODULES.items():
            folder = SOURCE.parent.joinpath(*package.split("."))
            # Not exists(): Windows and macOS do not tell "Stability" from "stability".
            modules = {path.stem for path in folder.iterdir()}
            for names in places.values():
                for name in modules & set(names.split()):
                    self.assertIn(name, SAME_AS_A_MODULE.get(package, ()))

    def test_a_replacement_can_be_stored(self) -> None:
        """Tests may put something else in the place of a function."""
        from uncertis.numerics import linalg

        function = linalg.gmres
        with mock.patch.object(linalg, "gmres", "replaced"):
            self.assertEqual(linalg.gmres, "replaced")
        self.assertIs(linalg.gmres, function)
        self.assertIsInstance(linalg, ModuleType)


class Start(unittest.TestCase):
    """A statement loads what it needs and little else."""

    def test_numbers_of_modules(self) -> None:
        """The limits are a little above what is needed today."""
        for statement, most in STARTS.items():
            with self.subTest(statement=statement):
                printed = in_a_new_process(
                    f"import json, sys\n{statement}\n"
                    "print(json.dumps([m for m in sys.modules if m[:8] == 'uncertis']))"
                )
                self.assertLessEqual(len(json.loads(printed)), most, printed)

    def test_many_threads(self) -> None:
        """Threads that ask for the same names at the same time get them."""
        printed = in_a_new_process(
            "import threading\n"
            "import uncertis.numerics as n\n"
            "names, found = n.__all__[:120], []\n"
            "wait = threading.Barrier(8)\n"
            "def ask():\n"
            "    wait.wait()\n"
            "    found.append([id(getattr(n, name)) for name in names])\n"
            "threads = [threading.Thread(target=ask) for _ in range(8)]\n"
            "[t.start() for t in threads]; [t.join() for t in threads]\n"
            "print(len(found), len({tuple(f) for f in found}))"
        )
        self.assertEqual(printed.split(), ["8", "1"])

    def test_output_is_not_disturbed(self) -> None:
        """Loading prints nothing."""
        with redirect_stdout(io.StringIO()) as printed:
            importlib.import_module("uncertis.numerics.fractional").solve_fractional  # noqa: B018
        self.assertEqual(printed.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
