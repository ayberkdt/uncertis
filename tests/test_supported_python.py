"""The scripts use only names that the oldest supported Python version has.

``pyproject.toml`` promises Python 3.11, and mypy checks the library against that
version. The examples, tools and benchmarks are not part of that check. A name that came
later fails there only when its line runs on the old version: ``math.sumprod`` of Python
3.12 worked in every local run on Python 3.13 and stopped the last step of the CI job.

mypy knows since when a name of the standard library exists. This test therefore finds
such a name on every version of Python that runs it.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("benchmarks", "examples", "tools")


def oldest_version() -> str:
    """Return the version that ``requires-python`` promises, such as ``3.11``."""
    with (ROOT / "pyproject.toml").open("rb") as handle:
        wanted = tomllib.load(handle)["project"]["requires-python"]
    found = re.fullmatch(r">=\s*(\d+\.\d+)", wanted)
    if found is None:
        raise AssertionError(f"requires-python = {wanted!r} is not read here")
    return found.group(1)


def missing_names(version: str, *paths: str | Path) -> list[str]:
    """Return the messages about a name that its module does not have in a version.

    Other messages of mypy are left out, because the scripts are not written for it.
    """
    done = subprocess.run(
        [
            *(sys.executable, "-m", "mypy", "--config-file="),
            *(f"--python-version={version}", f"--cache-dir={os.devnull}"),
            *("--follow-imports=skip", "--ignore-missing-imports"),
            *("--check-untyped-defs", *map(str, paths)),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if done.returncode not in (0, 1):  # 2: mypy could not read the files
        raise AssertionError(done.stdout + done.stderr)
    wrong = re.compile(r'error: Module(?: "[\w.]+")? has no attribute')
    return [line for line in done.stdout.splitlines() if wrong.search(line)]


@unittest.skipUnless(importlib.util.find_spec("mypy"), "needs mypy")
class SupportedPythonTests(unittest.TestCase):
    """No script needs a newer Python version than the library."""

    def test_names_of_the_standard_library(self) -> None:
        """Every name exists in the oldest version."""
        self.assertEqual(missing_names(oldest_version(), *SCRIPTS), [])

    def test_a_newer_name_is_found(self) -> None:
        """Both ways to use a name of Python 3.12 are seen, also without annotations."""
        script = """
import math
from itertools import batched

def pairs(a, b):
    return math.sumprod(a, b), list(batched(a, 2))
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "newer.py"
            path.write_text(script, encoding="utf-8")
            found = "\n".join(missing_names("3.11", path))
            self.assertEqual(missing_names("3.12", path), [])
        self.assertIn('"sumprod"', found)
        self.assertIn('"batched"', found)


if __name__ == "__main__":
    unittest.main()
