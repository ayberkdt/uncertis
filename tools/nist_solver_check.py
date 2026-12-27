"""Give the nonlinear reference problems of NIST to the solvers of the library.

``tools/nist_strd_check.py`` checks ``least_squares``. This tool gives the same
problems (27 models with two starting points each) to the optimizers, which see a sum
of squares, and to the solvers for inverse problems, which see a forward model. The
sizes of the parameters lie between ``1e-7`` and ``1e6``, and nobody tells the solvers.
The data files are public (https://www.itl.nist.gov/div898/strd/) and are not stored in
this repository:

    python tools/nist_solver_check.py <data dir> [--solvers bfgs,krylov] [--json file]

Every run gets one of these words:

- ``right``: at least four digits in every parameter.
- ``same fit``: fewer digits, but the certified sum of squares up to a millionth of it,
  or up to ``1e-8`` of the sum for a model output of zero, the tolerance of the solvers.
- ``other point``: converged at another stationary point. No single parameter could
  lower the linearized sum of squares by more than a millionth. Parameters that the fit
  does not feel at this point are left out.
- ``wrong``: converged anywhere else.
- ``not converged``: the solver says so.
- ``error``: an exception.

A solver that returns many ``not converged`` is weak. One that returns ``wrong`` is
dangerous, and the exit code is 1 then. With ``sympy`` installed the derivatives are
symbolic, otherwise they are differences with steps that fit to the model.

References:
    [REF-MORE-1978] for the cosines between the residual and the columns.

"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import nist_strd_check as strd  # noqa: E402 - it puts src on the path

from uncertis import inverse  # noqa: E402
from uncertis.numerics import optimize  # noqa: E402

WORDS = ("right", "same fit", "other point", "wrong", "not converged", "error")
# A box around every start for the optimizer with bounds.
WIDE = 1e7

Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Problem:
    """A model with its data, starting points and certified parameters."""

    name: str
    model: Callable[[Sequence[float], Sequence[float]], float]
    slopes: Callable[[Sequence[float]], list[list[float]]]
    data: list[tuple[tuple[float, ...], float]]
    starts: tuple[Vector, Vector]
    certified: Vector

    def curve(self, b: Sequence[float]) -> list[float]:
        """Return the model at all places, if it has real values there."""
        values = [self.model(b, xs) for xs, _ in self.data]
        if any(isinstance(v, complex) for v in values):
            raise ValueError("a power of a negative number is not real")
        return values

    def residual(self, b: Sequence[float]) -> list[float]:
        """Return model minus data."""
        return [a - y for a, (_, y) in zip(self.curve(b), self.data, strict=True)]

    def cost(self, b: Sequence[float]) -> float:
        """Return half the sum of squares."""
        return 0.5 * math.fsum(v * v for v in self.residual(b))

    def gradient(self, b: Sequence[float]) -> Vector:
        """Return its gradient."""
        return self.backward(b, self.residual(b))

    def forward(self, b: Sequence[float], v: Sequence[float]) -> list[float]:
        """Return ``J v``."""
        return [
            math.fsum(map(float.__mul__, row, map(float, v))) for row in self.slopes(b)
        ]

    def backward(self, b: Sequence[float], e: Sequence[float]) -> Vector:
        """Return ``J' e``."""
        rows = self.slopes(b)
        return tuple(
            math.fsum(w * row[k] for w, row in zip(e, rows, strict=True))
            for k in range(len(b))
        )

    def curvature(self, b: Sequence[float], v: Sequence[float]) -> Vector:
        """Return ``H v`` from a difference of two gradients."""
        length = math.hypot(*v)
        if length == 0.0:
            return tuple(0.0 for _ in v)
        h = 1e-6 * (math.hypot(*b) or 1.0) / length
        up = self.gradient([a + h * c for a, c in zip(b, v, strict=True)])
        down = self.gradient([a - h * c for a, c in zip(b, v, strict=True)])
        return tuple((p - q) / (2.0 * h) for p, q in zip(up, down, strict=True))


def read_problem(name: str, path: Path) -> Problem:
    """Read one data file.

    Args:
        name: Name of the problem in ``NONLINEAR_MODELS``.
        path: The ``.dat`` file.

    """
    lines = path.read_text().splitlines()
    pattern = re.compile(r"^\s*b(\d+)\s*=\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$")
    found = [m for m in map(pattern.match, lines) if m]
    first, second, certified = (tuple(float(m[k]) for m in found) for k in (2, 3, 4))
    nelson = name == "Nelson"
    rows = [[float(v) for v in r] for r in strd.data_rows(lines, 3 if nelson else 2)]
    data: list[tuple[tuple[float, ...], float]] = [
        ((r[1], r[2]), math.log(r[0])) if nelson else ((r[1],), r[0]) for r in rows
    ]
    text = strd.NONLINEAR_MODELS[name]
    symbolic = strd._symbolic(text, len(certified), nelson)
    model = symbolic[0] if symbolic else strd._plain_model(text)

    def slopes(b: Sequence[float]) -> list[list[float]]:
        """Return the Jacobian of the model."""
        if symbolic:
            return [[float(g) for g in symbolic[1](b, xs)] for xs, _ in data]
        matrix, _ = optimize.settled_jacobian(
            lambda point: [model(point, xs) for xs, _ in data], b
        )
        return [list(row) for row in matrix]

    return Problem(name, model, slopes, data, (first, second), certified)


def _forward_model(p: Problem) -> Any:
    """Return the problem as a forward model."""
    return inverse.CallbackForward(
        len(p.certified), len(p.data), p.curve, jvp=p.forward, vjp=p.backward
    )


def _data(p: Problem) -> list[float]:
    """Return the data of a problem."""
    return [y for _, y in p.data]


def _wide_box(start: Sequence[float]) -> list[tuple[float, float]]:
    """Return bounds that are far away from every start."""
    return [(-max(WIDE, 100.0 * abs(v)), max(WIDE, 100.0 * abs(v))) for v in start]


SOLVERS: dict[str, Callable[[Problem, Vector], Any]] = {
    "bfgs": lambda p, b: optimize.minimize_bfgs(p.cost, b, gradient=p.gradient),
    "bfgs-differences": lambda p, b: optimize.minimize_bfgs(p.cost, b),
    "bfgs-bounds": lambda p, b: optimize.minimize_bfgs(
        p.cost, b, gradient=p.gradient, bounds=_wide_box(b)
    ),
    "l-bfgs": lambda p, b: optimize.minimize_lbfgs(
        p.cost, p.gradient, b, max_iterations=2000
    ),
    "trust-region": lambda p, b: optimize.trust_region_newton_cg(
        p.cost, p.gradient, p.curvature, b, max_iterations=500
    ),
    "krylov": lambda p, b: inverse.gauss_newton_krylov(
        _forward_model(p), _data(p), initial=b, max_iterations=300
    ),
    "trust-region-inversion": lambda p, b: inverse.newton_trust_region_inversion(
        _forward_model(p), _data(p), initial=b, max_iterations=500
    ),
    "matrix-free": lambda p, b: optimize.operator_least_squares(
        p.residual, p.forward, p.backward, b, max_iterations=500
    ),
    "least-squares": lambda p, b: optimize.least_squares(
        p.residual, b, jacobian=p.slopes
    ),
    "least-squares-differences": lambda p, b: optimize.least_squares(p.residual, b),
}


def largest_cosine(p: Problem, b: Sequence[float]) -> float:
    """Return the largest cosine between the residual and a column that is felt.

    A column counts if a change of the parameter by its own size changes the fit by more
    than ``1e-9`` of the residual.

    References:
        [REF-MORE-1978].

    """
    r, rows = p.residual(b), p.slopes(b)
    size, largest = math.hypot(*r), 0.0
    for k, value in enumerate(b):
        column = [row[k] for row in rows]
        length = math.hypot(*column)
        if length * abs(value) > 1e-9 * size:
            product = math.fsum(u * v for u, v in zip(column, r, strict=True))
            largest = max(largest, abs(product) / length / size)
    return largest


def judge(p: Problem, result: Any) -> tuple[str, float]:
    """Return the word for a result, and its digits.

    References:
        [REF-MORE-1978] for the cosines.

    """
    b = tuple(getattr(result, "x", None) or result.estimate)
    worst = min(map(strd.digits, b, p.certified))
    if not result.converged:
        return "not converged", worst
    if worst >= strd.ACCEPT["nonlinear"]:
        return "right", worst
    silent = 0.5 * math.fsum(y * y for _, y in p.data)
    if p.cost(b) <= max((1.0 + 1e-6) * p.cost(p.certified), 1e-8 * silent):
        return "same fit", worst
    return ("other point" if largest_cosine(p, b) <= 1e-3 else "wrong"), worst


@dataclass(frozen=True, slots=True)
class Run:
    """One run of one solver."""

    solver: str
    case: str
    word: str
    digits: float
    message: str


def run(problems: Sequence[Problem], names: Sequence[str]) -> list[Run]:
    """Run solvers on problems from both starting points."""
    runs = []
    for name in names:
        for p in problems:
            for k, start in enumerate(p.starts, 1):
                case = f"{p.name} start {k}"
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        result = SOLVERS[name](p, start)
                    word, worst = judge(p, result)
                except (ArithmeticError, ValueError) as error:
                    runs.append(Run(name, case, "error", 0.0, repr(error)[:120]))
                    continue
                said = getattr(result, "message", None) or result.stop_reason
                runs.append(Run(name, case, word, worst, str(said)[:120]))
    return runs


def summary(runs: Sequence[Run]) -> str:
    """Return a table with one row for each solver, and every wrong run."""
    lines = [
        "| Solver | " + " | ".join(WORDS) + " |",
        "|---|" + "---|" * len(WORDS),
    ]
    for name in dict.fromkeys(r.solver for r in runs):
        words = Counter(r.word for r in runs if r.solver == name)
        lines.append(f"| {name} | " + " | ".join(str(words[w]) for w in WORDS) + " |")
    wrong = [r for r in runs if r.word == "wrong"]
    lines += [f"wrong: {r.solver}, {r.case}: {r.message}" for r in wrong]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line, and return 1 if a run was wrong."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data", type=Path, help="directory holding the .dat files")
    parser.add_argument(
        "--solvers", default=",".join(SOLVERS), help="names, separated by commas"
    )
    parser.add_argument("--json", type=Path, help="write every run to this file")
    args = parser.parse_args(argv)
    if not args.data.is_dir():
        parser.error(f"{args.data} is not a directory")
    names = args.solvers.split(",")
    unknown = [name for name in names if name not in SOLVERS]
    if unknown:
        parser.error(f"unknown solvers: {', '.join(unknown)}")
    files = strd.find_files(args.data)
    problems = [
        read_problem(name, files[name])
        for name in strd.NONLINEAR_MODELS
        if name in files
    ]
    if not problems:
        parser.error("no nonlinear reference problem was found")
    runs = run(problems, names)
    print(summary(runs))
    if args.json:
        args.json.write_text(json.dumps([asdict(r) for r in runs], indent=1) + "\n")
    return int(any(r.word == "wrong" for r in runs))


if __name__ == "__main__":
    raise SystemExit(main())
