"""Sparse factors without symmetry in compiled code (ADR-0739).

``tests/test_kernels.py`` compares every kernel on random and on spoiled arguments. This
file has whole factorizations, whose residuals are formed in exact arithmetic.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import partial
from typing import Any

import solver_helpers
import sparse_helpers
from loop_helpers import gaussian
from test_kernels import MODULE, needs_kernels, outcome

from uncertis.core.kernels import use_kernels
from uncertis.numerics.linalg import CSRMatrix, sparse_lu_factor
from uncertis.numerics.linalg import sparse_factorization as factors


def exact_residual(matrix: Any, x: Sequence[float], b: Sequence[float]) -> float:
    """Return the length of ``b - A x`` relative to ``b``, rounded at the end only."""
    size = Fraction(0)
    for i, right in enumerate(b):
        row = range(matrix.indptr[i], matrix.indptr[i + 1])
        terms = (Fraction(matrix.data[p]) * Fraction(x[matrix.indices[p]]) for p in row)
        size += (Fraction(right) - sum(terms)) ** 2
    return math.sqrt(size / sum(Fraction(v) ** 2 for v in b))


def csr(rows: solver_helpers.Rows) -> CSRMatrix:
    """Return a matrix from its rows."""
    return CSRMatrix((len(rows),) * 2, *sparse_helpers.compressed(rows))


class SameEverywhere(unittest.TestCase):
    """The same call without kernels, with them, and with both compared."""

    def compare(self, call: Callable[[], Any]) -> Any:
        """Compare the modes and return the outcome."""
        with use_kernels("off"):
            expected = outcome(call)
        for mode in ("on", "check"):
            with use_kernels(mode):
                self.assertEqual(outcome(call), expected)
        return expected


@needs_kernels
class WholeFactors(SameEverywhere):
    """Sparse factors without symmetry, with all options."""

    def test_random_matrices(self) -> None:
        """Factors, reports, solutions, and what is singular."""
        singular = 0
        for seed in range(250):
            stream = random.Random(3000 + seed)
            matrix = csr(solver_helpers.rows_of(stream))
            size = len(matrix.indptr) - 1
            b = gaussian(stream, size)
            orders = ("natural", "rcm", "min_degree", tuple(range(size))[::-1])
            factor = partial(
                sparse_lu_factor,
                matrix,
                stream.choice(orders),
                ordering_pattern=stream.choice(("ata", "aplusat")),
                pivot_threshold=stream.choice((1.0, 0.5, 0.1)),
            )
            with self.subTest(seed=seed):
                self.compare(factor)
                self.compare(lambda f=factor, b=b: f().solve(b))
                self.compare(lambda f=factor, b=b: f().solve_transpose(b))
                singular += factor().status == "singular"
        self.assertGreater(singular, 10)

    def test_residuals_in_exact_arithmetic(self) -> None:
        """For a strong diagonal the residual consists of rounding errors."""
        for seed in range(60):
            stream = random.Random(4000 + seed)
            rows = solver_helpers.rows_of(stream)
            for i, row in enumerate(rows):
                row[i] = 0.5 + sum(abs(v) for j, v in row.items() if j != i)
            matrix, b = csr(rows), gaussian(stream, len(rows))
            found = sparse_lu_factor(matrix)
            self.assertLess(exact_residual(matrix, found.solve(b), b), 1e-14)
            turned: solver_helpers.Rows = [{} for _ in rows]
            for i, row in enumerate(rows):
                for j, value in row.items():
                    turned[j][i] = value
            x = found.solve_transpose(b)
            self.assertLess(exact_residual(csr(turned), x, b), 1e-14)


@needs_kernels
class LargeSystems(SameEverywhere):
    """Sizes at which other parts of the kernels work."""

    def test_an_ordering_of_more_nodes_than_fit_in_a_table(self) -> None:
        """Up to 8192 nodes have one bit for every pair, more nodes have lists."""
        stream = random.Random(4)
        for size in (8192, 8193):
            rows: list[set[int]] = [{i} for i in range(size)]
            edges = [(i, i + 1) for i in range(size - 1)]
            edges += [(stream.randrange(size), stream.randrange(size)) for _ in rows]
            for i, j in edges:
                if j < 400 or abs(i - j) == 1:
                    rows[i].add(j)
                    rows[j].add(i)
            arrays = sparse_helpers.compressed([dict.fromkeys(r, 1.0) for r in rows])
            with use_kernels("off"):
                expected = factors._minimum_degree(*arrays)
            found = MODULE.attempt("sparse_minimum_degree", *arrays)
            self.assertEqual(found, expected)
            self.assertEqual(sorted(expected), list(range(size)))


if __name__ == "__main__":
    unittest.main()
