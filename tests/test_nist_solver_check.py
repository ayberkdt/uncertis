"""Tests for ``tools/nist_solver_check.py`` on a small file in the NIST format.

The certified NIST data are not stored in the repository, so these tests write a
synthetic file whose certified values are exact.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1] / "tools"
PLACES = [77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3]


def _load_tool():
    """Import the tool as a module, with the tool that it builds on."""
    sys.path.insert(0, str(TOOLS))
    try:
        path = TOOLS / "nist_solver_check.py"
        spec = importlib.util.spec_from_file_location("nist_solver_check", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses look the module up
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(TOOLS))
    return module


tool = _load_tool()


def _misra(noise: float) -> str:
    """Return a file in the format of Misra1a, without a certified digit lost."""
    b1, b2 = 240.0, 5.5e-4
    rows = "\n".join(
        f"  {b1 * (1 - math.exp(-b2 * x)) + noise * math.sin(3 * k)!r}  {x!r}"
        for k, x in enumerate(PLACES)
    )
    return f"""Dataset Name:  Misra1a
Model:  y = b1*(1-exp[-b2*x])  +  e

  b1 =   500         250           {b1!r}  1.0E+00
  b2 =   1.0E-04     5.0E-04       {b2!r}  1.0E-06

Data:   y               x
{rows}
"""


class NistSolverCheckTests(unittest.TestCase):
    """The words that the tool gives to a run."""

    def setUp(self) -> None:
        """Write the file."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "Misra1a.dat").write_text(_misra(0.0), encoding="utf-8")
        self.problem = tool.read_problem("Misra1a", self.folder / "Misra1a.dat")

    def _main(self, *arguments: str) -> tuple[int, str]:
        """Return the exit code and the output."""
        output = io.StringIO()
        with redirect_stdout(output):
            code = tool.main([str(self.folder), *arguments])
        return code, output.getvalue()

    def test_the_problem_that_is_read(self) -> None:
        """Data, starts, certified values and derivatives."""
        p = self.problem
        self.assertEqual(p.starts, ((500.0, 1e-4), (250.0, 5e-4)))
        self.assertEqual(p.certified, (240.0, 5.5e-4))
        self.assertLess(p.cost(p.certified), 1e-20)
        b, v = (250.0, 5e-4), (2.0, 1e-5)
        moved = [
            p.curve([a + h * c for a, c in zip(b, v, strict=True)])
            for h in (1e-4, -1e-4)
        ]
        for value, up, down in zip(p.forward(b, v), *moved, strict=True):
            self.assertAlmostEqual(value, (up - down) / 2e-4, delta=1e-6)
        r = p.residual(b)
        left = math.fsum(a * c for a, c in zip(p.forward(b, v), r, strict=True))
        right = math.fsum(a * c for a, c in zip(v, p.gradient(b), strict=True))
        self.assertAlmostEqual(left / right, 1.0, delta=1e-10)

    def test_every_solver_finds_the_certified_values(self) -> None:
        """No solver knows that the parameters are 240 and ``5.5e-4``."""
        code, output = self._main("--json", str(self.folder / "runs.json"))
        self.assertEqual(code, 0, output)
        runs = json.loads((self.folder / "runs.json").read_text(encoding="utf-8"))
        self.assertEqual(len(runs), 2 * len(tool.SOLVERS))
        for run in runs:
            with self.subTest(run["solver"], case=run["case"]):
                self.assertIn(run["word"], ("right", "same fit"), run)

    def test_the_words(self) -> None:
        """A start that is called converged is wrong, and the exit code says so."""
        flat = (sum(y for _, y in self.problem.data) / len(PLACES), 1e3)
        far = {"x": (500.0, 1e-4), "message": "gradient tolerance met"}
        cases = (
            ("wrong", 1, SimpleNamespace(converged=True, **far)),
            ("not converged", 0, SimpleNamespace(converged=False, **far)),
            ("other point", 0, SimpleNamespace(converged=True, x=flat, message="step")),
            (
                "right",
                0,
                SimpleNamespace(converged=True, x=(240.0, 5.5e-4), message="step"),
            ),
        )
        for word, code, result in cases:
            with (
                self.subTest(word),
                mock.patch.dict(tool.SOLVERS, {"bfgs": lambda p, b, r=result: r}),
            ):
                found, output = self._main("--solvers", "bfgs")
                self.assertEqual(found, code)
                self.assertEqual(tool.judge(self.problem, result)[0], word)
                self.assertEqual("wrong: bfgs, Misra1a start 1" in output, code == 1)

        def broken(p, b):
            """Raise an error."""
            raise ValueError("no value")

        with mock.patch.dict(tool.SOLVERS, {"bfgs": broken}):
            runs = tool.run([self.problem], ["bfgs"])
        self.assertEqual([r.word for r in runs], ["error", "error"])

    def test_wrong_arguments(self) -> None:
        """An unknown solver, a missing folder, and a folder without a problem."""
        with tempfile.TemporaryDirectory() as empty:
            for arguments in (
                [str(self.folder), "--solvers", "magic"],
                [str(self.folder / "missing")],
                [empty],
            ):
                with (
                    self.subTest(arguments=arguments),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    tool.main(arguments)


if __name__ == "__main__":
    unittest.main()
