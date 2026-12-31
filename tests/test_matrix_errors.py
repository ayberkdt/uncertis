"""Errors of general matrices against ball arithmetic (ADR-0765).

``tools/matrix_errors.py`` compares eigenvalues, exponentials, roots and logarithms of
10,000 matrices of each of ten kinds with numbers whose errors are proved. It stores the
matrix with the largest error of every measure. Ball arithmetic is not needed here: the
functions are called for the stored matrices again, in Python and in compiled code, and
compared with the stored numbers in rational arithmetic.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import unittest
from collections.abc import Callable, Iterator, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from uncertis.core import kernels
from uncertis.core.kernels import use_kernels
from uncertis.numerics import linalg

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "benchmarks" / "results" / "matrix_errors.json"
MODES = ("off", "on") if kernels.compiled_module("schur_form") else ("off",)
UNIT = 2.0**-53

Exact = list[list[Fraction]]


def load_tool() -> Any:
    """Import the measuring program, which needs its libraries only to measure."""
    path = ROOT / "tools" / "matrix_errors.py"
    spec = importlib.util.spec_from_file_location("matrix_errors", path)
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)
    return tool


TOOL = load_tool()


# -- Exact arithmetic ------------------------------------------------------------------


def numbers(rows: Sequence[Sequence[str]]) -> list[list[float]]:
    """Return a stored matrix."""
    return [[float.fromhex(v) for v in row] for row in rows]


def exact(pair: Sequence[str]) -> Fraction:
    """Return the sum of two stored doubles."""
    return sum((Fraction(float.fromhex(v)) for v in pair), Fraction(0))


def fractions(rows: Sequence[Sequence[Any]]) -> Exact:
    """Return the real parts of a matrix as fractions."""
    return [[Fraction(complex(v).real) for v in row] for row in rows]


def product(left: Exact, right: Exact) -> Exact:
    """Return the exact product of two matrices."""
    columns = list(zip(*right, strict=True))
    return [
        [sum(map(Fraction.__mul__, row, c), Fraction(0)) for c in columns]
        for row in left
    ]


def distance(one: Exact, two: Exact) -> float:
    """Return the length of the difference of two matrices as vectors."""
    return math.hypot(
        *(
            float(v - w)
            for row, other in zip(one, two, strict=True)
            for v, w in zip(row, other, strict=True)
        )
    )


def in_units(rows: Exact, scales: Sequence[float], *, load: bool) -> Exact:
    """Return ``D^-1 X D``, or ``D^-1 X D^-1`` for a covariance."""
    d = [Fraction(v) for v in scales]
    return [
        [v / x / y if load else v / x * y for v, y in zip(row, d, strict=True)]
        for row, x in zip(rows, d, strict=True)
    ]


# -- Errors in units -------------------------------------------------------------------


def triangle(function: Callable[..., Any], hardest: dict[str, Any]) -> float:
    """Return the larger one of the errors of ``A = Q T Q'`` and ``Q Q' = I``."""
    matrix = numbers(hardest["matrix"])
    n = len(matrix)
    form, turns = function(matrix)
    q = [list(row) for row in zip(*fractions(turns), strict=True)]
    back = [list(row) for row in zip(*q, strict=True)]
    whole = math.hypot(*(v for row in matrix for v in row))
    lost = distance(product(product(q, fractions(form)), back), fractions(matrix))
    unit = [[Fraction(i == j) for j in range(n)] for i in range(n)]
    return max(lost / (whole or 1.0), distance(product(q, back), unit)) / (n * UNIT)


def eigenvalue(function: Callable[..., Any], hardest: dict[str, Any]) -> float:
    """Return the distance of the closest eigenvalue from the exact one."""
    real, imaginary = map(exact, hardest["exact"])
    found = [
        math.hypot(float(Fraction(v.real) - real), float(Fraction(v.imag) - imaginary))
        for v in function(numbers(hardest["matrix"]))
    ]
    return min(found) / hardest["unit"]


def vectors(function: Callable[..., Any], hardest: dict[str, Any]) -> float:
    """Return the largest rest of ``A v - l v`` in the units of a balanced matrix."""
    matrix = numbers(hardest["matrix"])
    level, units = linalg.balance(matrix)
    whole = math.hypot(*(v for row in level for v in row))
    rows = fractions(level)
    worst = 0.0
    for value, vector in zip(*function(matrix), strict=True):
        parts = [
            [Fraction(v.real) / Fraction(s), Fraction(v.imag) / Fraction(s)]
            for v, s in zip(map(complex, vector), units, strict=True)
        ]
        turn = [
            [Fraction(value.real), Fraction(value.imag)],
            [-Fraction(value.imag), Fraction(value.real)],
        ]
        rest = distance(product(rows, parts), product(parts, turn))
        length = math.hypot(*(float(v) for pair in parts for v in pair))
        worst = max(worst, rest / length / (len(matrix) * UNIT * whole))
    return worst


def function_error(function: Callable[..., Any], hardest: dict[str, Any]) -> float:
    """Return the distance from the stored value of a function of the matrix."""
    arguments = [numbers(hardest["matrix"])]
    arguments += [
        numbers(hardest[k]) for k in ("right", "goal", "load") if k in hardest
    ]
    if hardest.get("exponent") is not None:
        arguments.append(hardest["exponent"])
    found = function(*arguments)
    rows = fractions(found[0] if isinstance(found[0][0], (tuple, list)) else found)
    if "scales" in hardest:
        rows = in_units(rows, hardest["scales"], load="load" in hardest)
    goal = [[exact(v) for v in row] for row in hardest["exact"]]
    if "load" not in hardest:
        return distance(rows, goal) / hardest["unit"]
    sizes = [math.sqrt(float(row[i])) for i, row in enumerate(goal)]
    return max(
        abs(float(rows[i][j] - goal[i][j])) / (a * b * hardest["unit"])
        for i, a in enumerate(sizes)
        for j, b in enumerate(sizes)
    )


def lyapunov(function: Callable[..., Any], hardest: dict[str, Any]) -> float:
    """Return the error of an equation whose right matrix is the transposed left one."""
    rest = {key: value for key, value in hardest.items() if key != "right"}
    return function_error(function, rest)


ERRORS: dict[str, Callable[..., float]] = {
    "triangle": triangle,
    "turns": triangle,
    "simple eigenvalues": eigenvalue,
    "vectors": vectors,
    "Lyapunov": lyapunov,
    **dict.fromkeys(
        (
            *("exponential", "square root", "logarithm", "power", "power series"),
            *("sign", "Sylvester", "long exponential", "whole power", "noise"),
            *TOOL.RELATIVE,
        ),
        function_error,
    ),
}


class Recorded(unittest.TestCase):
    """The stored comparison, and the functions as they are now."""

    data: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Read the record."""
        cls.data = json.loads(RECORD.read_text(encoding="utf-8"))

    def measures(self) -> Iterator[tuple[str, str, dict[str, Any]]]:
        """Yield the results of every kind of matrices and every measure."""
        for kind, measures in self.data["kinds"].items():
            for measure, result in measures.items():
                yield kind, measure, result

    def test_ten_thousand_matrices_of_every_kind(self) -> None:
        """No kind and no measure is left out."""
        self.assertGreaterEqual(self.data["matrices"], 10_000)
        self.assertEqual(set(self.data["kinds"]), set(TOOL.KINDS))
        for kind, measures in self.data["kinds"].items():
            with self.subTest(kind=kind):
                self.assertEqual(list(measures), list(TOOL.MEASURES))
                count = measures["triangle"]["count"]
                self.assertEqual(count, self.data["matrices"])

    def test_errors_within_the_limits(self) -> None:
        """The largest errors are those that the page explains."""
        for kind, measure, result in self.measures():
            with self.subTest(kind=kind, measure=measure):
                self.assertLessEqual(result["largest"], TOOL.limit(kind, measure))

    def test_answers_beside_a_border(self) -> None:
        """Every matrix beside a cut or the axis is refused or gets a right answer."""
        answered = refused = 0
        for kind, measure, result in self.measures():
            with self.subTest(kind=kind, measure=measure):
                # Without a reference the exact matrix has an eigenvalue on the border.
                self.assertEqual(result["answered_without_reference"], 0)
                if measure in TOOL.RELATIVE:
                    answered += result["count"]
                    refused += result["refused"]
        self.assertGreater(answered, 10_000)
        self.assertGreater(refused, 1_000)

    def test_the_hardest_matrices(self) -> None:
        """The functions as they are now, in Python and in compiled code.

        With the same C library and the same sums the errors are those of the record.
        """
        same = TOOL.digits_of_the_system() == self.data["digits_of_the_system"]
        functions = TOOL.library()
        functions["turns"] = functions["triangle"]
        functions["simple eigenvalues"] = functions["eigenvalues"]
        functions["long exponential"] = functions["exponential"]
        seen = 0
        for mode in MODES:
            for kind, measure, result in self.measures():
                if measure not in ERRORS or not result["hardest"]:
                    continue
                with (
                    self.subTest(kind=kind, measure=measure, mode=mode),
                    use_kernels(mode),
                ):
                    name = result["hardest"].get("function", measure)
                    error = ERRORS[measure](functions[name], result["hardest"])
                    self.assertLessEqual(error, TOOL.limit(kind, measure))
                    if same and measure not in ("triangle", "turns", "vectors"):
                        self.assertAlmostEqual(error / result["largest"], 1.0, 6)
                    seen += 1
        self.assertGreater(seen, 100 * len(MODES))

    def test_the_page_shows_the_record(self) -> None:
        """``--page`` would write the same document."""
        text = TOOL.PAGE.read_text(encoding="utf-8")
        self.assertEqual(TOOL.page(self.data, text), text)


if __name__ == "__main__":
    unittest.main()
