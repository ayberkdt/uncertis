"""The program that compares two versions of the library (ADR-0699)."""

from __future__ import annotations

import contextlib
import io
import math
import random
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import same_results  # noqa: E402

#: A version of the library in which one number of one function has another last digit.
#: Python imports this module when it starts, if it finds it on its path.
CHANGED = """
import math
import sys

sys.path.insert(0, {source!r})
from uncertis.numerics import linalg

plain = linalg.matvec


def matvec(matrix, vector):
    found = plain(matrix, vector)
    if len(found) == 5:
        return (*found[:4], math.nextafter(found[4], math.inf))
    return found


linalg.matvec = matvec
"""


def run(*arguments: str) -> tuple[int, str]:
    """Return the exit code and the printed text."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        code = same_results.main(list(arguments))
    return code, text.getvalue()


class Comparison(unittest.TestCase):
    """Two processes, the same arguments."""

    def test_the_library_equals_itself(self) -> None:
        """Every kind of call works, and nothing depends on the process."""
        code, text = run("--old", str(ROOT / "src"), "--calls", "4")
        self.assertEqual(code, 0, text)
        self.assertIn(f"{len(same_results.KINDS)} kinds of calls", text)
        self.assertIn("0 kinds differ", text)

    def test_one_other_digit_is_found(self) -> None:
        """The report names the function and shows both numbers."""
        with tempfile.TemporaryDirectory() as folder:
            source = CHANGED.format(source=str(ROOT / "src"))
            (Path(folder) / "sitecustomize.py").write_text(source, encoding="utf-8")
            code, text = run("--old", folder, "--only", "linalg/ma", "--calls", "40")
        self.assertEqual(code, 1, text)
        self.assertIn("linalg/matvec, call", text)
        self.assertNotIn("linalg/matmul, call", text)
        self.assertIn("2 kinds of calls, 80 calls", text)
        self.assertIn("1 kinds differ", text)

    def test_a_version_that_does_not_run(self) -> None:
        """A wrong path is not mistaken for a difference."""
        with tempfile.TemporaryDirectory() as folder:
            source = "import sys\nsys.modules['uncertis'] = None\n"
            (Path(folder) / "sitecustomize.py").write_text(source, encoding="utf-8")
            code, text = run("--old", folder, "--only", "linalg/dot", "--calls", "2")
        self.assertEqual(code, 2)
        self.assertIn("did not finish", text)


class Texts(unittest.TestCase):
    """What counts as a difference."""

    def test_types_signs_and_lengths(self) -> None:
        """Values that compare equal in Python are told apart."""
        values = (0.0, -0.0, 0, False, None, (0.0,), [0.0], 0j, Fraction(0), "0", ())
        texts = {"\n".join(same_results.written(value)) for value in values}
        self.assertEqual(len(texts), len(values))
        self.assertEqual(list(same_results.written(math.nan)), ["nan"])

    def test_spoiling_changes_one_entry(self) -> None:
        """All other entries stay the same objects."""
        stream, seen = random.Random(1), set()
        plain = ((1.5, 2.5), (3.5, 4.5))
        for _ in range(400):
            found = same_results.spoiled(stream, plain)
            if not isinstance(found, tuple | list) or len(found) != 2:
                continue
            rows = [k for k in range(2) if found[k] is not plain[k]]
            self.assertLessEqual(len(rows), 1)
            for k in rows:
                seen.add(str(type(found[k])))
        self.assertGreater(len(seen), 5)


if __name__ == "__main__":
    unittest.main()
