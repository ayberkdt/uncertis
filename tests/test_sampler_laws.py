"""Draws of every sampler against laws that are known exactly (ADR-0761).

``tools/sampler_laws.py`` compares ten million draws of every sampler with every law and
stores the errors. Here the record and its page are checked, and some ten thousand draws
of every sampler are compared, in Python and in compiled code. Planted errors in
``tools/mutation_check.py`` show that these comparisons find a wrong sampler.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from typing import Any

from uncertis.core import kernels
from uncertis.core.kernels import use_kernels

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "benchmarks" / "results" / "sampler_laws.json"
MODES = ("off", "on") if kernels.compiled_module("metropolis_walk") else ("off",)
#: The one result beyond the limit; the page explains it.
MISS = ("no U-turns, tuned", "curved")


def load_tool() -> Any:
    """Import the program that compares samplers with laws."""
    path = ROOT / "tools" / "sampler_laws.py"
    spec = importlib.util.spec_from_file_location("sampler_laws", path)
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)
    return tool


TOOL = load_tool()


class Recorded(unittest.TestCase):
    """The stored comparison and its page."""

    data: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Read the record."""
        cls.data = json.loads(RECORD.read_text(encoding="utf-8"))

    def results(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Return the results of all samplers and laws."""
        return {
            (name, kind): result
            for name, kinds in self.data["samplers"].items()
            for kind, result in kinds.items()
        }

    def test_the_errors_are_those_of_chance(self) -> None:
        """All but one are below the limit, and their mean square is one."""
        self.assertEqual(self.data["limit"], TOOL.LIMIT)
        squares = []
        for names, result in self.results().items():
            with self.subTest(names=names):
                self.assertGreaterEqual(result["draws"], 10_000_000)
                self.assertEqual(result["largest"] > TOOL.LIMIT, names == MISS)
                if names != MISS:
                    squares.append(result["root_mean_square"] ** 2)
        self.assertGreater(len(squares), 80)
        self.assertAlmostEqual(sum(squares) / len(squares), 1.0, delta=0.1)

    def test_the_page_shows_the_record(self) -> None:
        """``--page`` would write the same document."""
        text = TOOL.PAGE.read_text(encoding="utf-8")
        self.assertEqual(TOOL.page(self.data, text), text)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "needs NumPy")
class Comparisons(unittest.TestCase):
    """Fewer draws of the samplers as they are now."""

    def compare(self, name: str, kind: str, draws: int) -> None:
        """Compare a sampler with a law, in Python and in compiled code."""
        for mode in MODES:
            with self.subTest(mode=mode), use_kernels(mode):
                found = TOOL.compare(map, name, kind, draws, 1)
                self.assertGreaterEqual(found["draws"], draws)
                self.assertLess(found["largest"], TOOL.LIMIT, found["where"])

    def test_the_record_has_every_sampler_and_every_law(self) -> None:
        """No sampler and no law is left out."""
        data = json.loads(RECORD.read_text(encoding="utf-8"))["samplers"]
        names = set(TOOL.samplers(TOOL.LAWS["normal"]()))
        self.assertEqual(set(data), names | {"tempering"})
        for name in names:
            self.assertEqual(set(data[name]), set(TOOL.LAWS), name)

    def test_exact_draws(self) -> None:
        """The reference itself: draws, distribution functions and moments."""
        for kind in TOOL.LAWS:
            with self.subTest(kind=kind):
                found = TOOL.compare(map, "exact draws", kind, 100_000, 1)
                self.assertLess(found["largest"], TOOL.LIMIT, found["where"])
                self.assertLess(abs(found["independent"] / 100_000 - 1.0), 0.1)

    def test_metropolis(self) -> None:
        """Steps of a random walk."""
        self.compare("Metropolis", "heavy tails", 40_000)

    def test_langevin(self) -> None:
        """Steps along the gradient."""
        self.compare("Langevin", "normal", 40_000)

    def test_hamiltonian(self) -> None:
        """Paths of a fixed length."""
        self.compare("Hamiltonian", "normal", 20_000)

    def test_no_u_turns(self) -> None:
        """Paths that end by themselves, with weights."""
        self.compare("no U-turns", "normal", 20_000)

    def test_no_u_turns_with_slices(self) -> None:
        """Paths that end by themselves, with slices."""
        self.compare("no U-turns, slices", "heavy tails", 20_000)

    def test_crank_nicolson(self) -> None:
        """Steps that leave a normal law unchanged."""
        self.compare("Crank-Nicolson", "two humps", 200_000)

    def test_slices(self) -> None:
        """Slices along the axes; two humps can cut them into parts."""
        self.compare("slices", "two humps", 120_000)

    def test_slices_on_ellipses(self) -> None:
        """Slices along ellipses."""
        self.compare("slices on ellipses", "curved", 40_000)

    def test_walkers(self) -> None:
        """Groups of walkers."""
        self.compare("walkers", "heavy tails", 80_000)

    def test_two_stages(self) -> None:
        """A cheap density decides first."""
        self.compare("two stages", "heavy tails", 40_000)

    def test_tempering(self) -> None:
        """Chains at four temperatures."""
        self.compare("tempering", TOOL.LADDER, 40_000)


if __name__ == "__main__":
    unittest.main()
