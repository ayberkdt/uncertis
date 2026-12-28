"""Sparse matrices in compiled code (ADR-0707).

``tests/test_kernels.py`` compares every kernel on random and on spoiled arguments. This
file has the arguments that chance does not find, and whole factorizations.
"""

from __future__ import annotations

import math
import random
import threading
import unittest
from collections.abc import Callable
from typing import Any

import sparse_helpers
from test_kernels import bits, needs_kernels, outcome

from uncertis.core.kernels import use_kernels
from uncertis.numerics.linalg import sparse_factorization as factors
from uncertis.numerics.linalg.sparse import (
    CSCMatrix,
    CSRMatrix,
    _flip,
    sparse_poisson_2d,
)


def pattern_of(rows: list[set[int]]) -> sparse_helpers.Arrays:
    """Return the arrays of a matrix with ones at these places."""
    return sparse_helpers.compressed([dict.fromkeys(row, 1.0) for row in rows])


@needs_kernels
class SteppingAside(unittest.TestCase):
    """Arrays that do not belong together must not lead outside of an array."""

    def compare(self, call: Callable[[], Any]) -> Any:
        """Compare the modes and return the outcome."""
        with use_kernels("off"):
            expected = outcome(call)
        for mode in ("on", "check"):
            with use_kernels(mode):
                self.assertEqual(outcome(call), expected)
        return expected

    def test_an_ordering_without_symmetry(self) -> None:
        """A search that ends at a numbered node, and a node that nobody reaches."""
        twice = pattern_of([{0, 1}, {0, 1, 2}, {0, 1, 2}, {0, 1, 2, 3}, {3, 4}])
        found = self.compare(lambda: factors._cuthill_mckee(*twice))
        self.assertEqual(len(found) - 1, 6)  # More numbers than nodes
        never = pattern_of([{0, 1, 2, 3}, {1, 2}, {1, 2, 3}, {1, 2, 3}])
        found = self.compare(lambda: factors._cuthill_mckee(*never))
        self.assertEqual(len(found) - 1, 3)

    def test_a_senseless_tolerance(self) -> None:
        """A negative pivot that is accepted has no root."""
        arguments: list[Any] = [(0, 2, 3), (0, 1, 1), (0, 1, 3), (0, 0, 1)]
        arguments += [(1.0, 2.0, 1.0), (1, -1)]
        found = self.compare(lambda: factors._cholesky_values(*arguments, -5.0))
        self.assertEqual(found[:2], ("raised", "ValueError"))
        found = self.compare(lambda: factors._cholesky_values(*arguments, 0.0))
        self.assertEqual(found[1], ("int", "1"))

    def test_a_pattern_without_room(self) -> None:
        """The pattern of the factor is empty, but the matrix is full."""
        full = [(0, 1, 2, 3), (0, 1, 2), (0, 1, 3, 6), (0, 0, 1, 0, 1, 2)]
        values = (4.0, 1.0, 4.0, 1.0, 1.0, 4.0)
        self.compare(lambda: factors._cholesky_values(*full, values, (1, 2, -1), 0.0))
        signs = [1.0, 1.0, 1.0]
        self.compare(lambda: factors._ldl_values(*full, values, (1, 2, -1), 0.0, signs))

    def test_a_tree_that_leads_elsewhere(self) -> None:
        """Parents that skip the row, or that point back."""
        for parent in ((2, 2, -1), (0, 2, -1), (-1, 2, -1), (1, 1, -1)):
            with self.subTest(parent=parent):
                self.compare(
                    lambda p=parent: factors._patterns((0, 1, 3, 5), (0, 0, 1, 1, 2), p)
                )

    def test_empty_matrices(self) -> None:
        """No rows, and rows without entries."""
        for arrays in (((0,), (), ()), ((0, 0, 0), (), ())):
            size = len(arrays[0]) - 1
            order = tuple(range(size))
            self.compare(lambda a=arrays: factors._cuthill_mckee(*a))
            self.compare(lambda a=arrays, o=order: factors._upper_triangle(*a, o))
            self.compare(lambda a=arrays, n=size: factors._tree(n, a[0], a[1]))
            self.compare(lambda a=arrays, n=size: _flip(*a, n, n))


@needs_kernels
class Factorizations(unittest.TestCase):
    """What the library returns, with and without kernels."""

    def both(self, call: Callable[[], Any]) -> Any:
        """Return the same result of all modes."""
        found = []
        for mode in ("off", "on", "check"):
            with use_kernels(mode):
                found.append(call())
        self.assertEqual(found[1], found[0])
        self.assertEqual(found[2], found[0])
        return found[0]

    def test_random_matrices(self) -> None:
        """Every field of the results, the solutions, and refused matrices."""
        stream = random.Random(1)
        statuses = set()
        for _ in range(150):
            arrays = sparse_helpers.symmetric(stream)
            size = len(arrays[0]) - 1
            kind = stream.choice((CSRMatrix, CSCMatrix))
            matrix = kind((size, size), *arrays)
            ordering = stream.choice(("rcm", "min_degree", "natural"))
            right = [stream.gauss(0.0, 1.0) for _ in range(size)]

            def solved(a: Any = matrix, o: str = ordering, b: Any = right) -> Any:
                """Factorize and solve."""
                found = factors.sparse_cholesky(a, o)  # type: ignore[arg-type]
                values = found.solve(b) if found.converged else None
                shown = [repr(getattr(found, name)) for name in found.__slots__]
                return shown, bits(values), found.status

            statuses.add(self.both(solved)[2])
        self.assertEqual(statuses, {"converged", "singular"})

    def test_saddle_points(self) -> None:
        """Pivots of both signs, with the certificate of the blocks."""
        stream = random.Random(2)
        statuses = set()
        for _ in range(120):
            dual = stream.randint(1, 4)
            arrays = sparse_helpers.symmetric(stream, dual=dual)
            size = len(arrays[0]) - 1
            matrix = CSRMatrix((size, size), *arrays)
            right = [stream.gauss(0.0, 1.0) for _ in range(size)]

            def solved(a: Any = matrix, n: int = size - dual, b: Any = right) -> Any:
                """Factorize and solve."""
                found = factors.sparse_ldl_quasidefinite(a, n)
                values = found.solve(b) if found.converged else None
                shown = [repr(getattr(found, name)) for name in found.__slots__]
                return shown, bits(values), found.status

            statuses.add(self.both(solved)[2])
        self.assertIn("converged", statuses)
        self.assertGreater(len(statuses), 1)

    def test_large_factors_in_several_threads(self) -> None:
        """A factor with more than 50,000 entries runs without the lock."""
        grid = sparse_poisson_2d(42)
        right = [math.sin(k) for k in range(42 * 42)]
        with use_kernels("off"):
            expected = bits(factors.sparse_cholesky(grid).solve(right))
        self.assertGreater(factors.symbolic_cholesky(grid).nnz_factor, 50_000)
        found: list[Any] = [None] * 3

        def work(k: int) -> None:
            for _ in range(3):
                found[k] = bits(factors.sparse_cholesky(grid).solve(right))

        with use_kernels("on"):
            threads = [threading.Thread(target=work, args=(k,)) for k in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(found, [expected] * 3)

    def test_transposing_moves_the_objects(self) -> None:
        """The values of the other format are the same objects, not copies."""
        arrays, columns = sparse_helpers.rectangular(random.Random(8))
        with use_kernels("on"):
            _, _, data = _flip(*arrays, len(arrays[0]) - 1, columns)
        self.assertEqual({id(v) for v in data}, {id(v) for v in arrays[2]})


if __name__ == "__main__":
    unittest.main()
