"""Loops of iterative methods and sparse factors in compiled code (ADR-0739, ADR-0740).

``tests/test_kernels.py`` compares every kernel on random and on spoiled arguments. This
file has whole solutions, whose residuals are formed in exact arithmetic, and operators
that a compiled loop must not step over.
"""

from __future__ import annotations

import math
import random
import unittest
import warnings
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import partial
from operator import mul
from typing import Any

import solver_helpers
import sparse_helpers
from loop_helpers import gaussian
from test_kernels import MODULE, bits, needs_kernels, outcome

from uncertis.core.kernels import use_kernels
from uncertis.numerics.linalg import (
    CallbackOperator,
    CountingOperator,
    CSRMatrix,
    DenseOperator,
    conjugate_gradient,
    gmres,
    ic0,
    ilu0,
    jacobi_preconditioner,
    sparse_convection_diffusion_2d,
    sparse_lu_factor,
    sparse_poisson_2d,
)
from uncertis.numerics.linalg import sparse_factorization as factors
from uncertis.numerics.linalg.operators import OperatorBase

warnings.filterwarnings("ignore", message="IC.0. needed a diagonal shift")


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
class WholeSolutions(SameEverywhere):
    """Systems with every kind of matrix and preconditioner."""

    def test_random_systems(self) -> None:
        """All options of both methods, also for matrices that they are not made for."""
        ways = {"converged": 0, "refused": 0}
        for seed in range(400):
            stream = random.Random(seed)
            cg = stream.random() < 0.5
            rows = solver_helpers.rows_of(stream, symmetric=cg)
            matrix = solver_helpers.operator(stream, rows)
            before = solver_helpers.preconditioner(stream, rows)
            b = gaussian(stream, len(rows))
            options: dict[str, Any] = {
                "tolerance": stream.choice((1e-10, 1e-14, 1e-3)),
                "max_iterations": stream.choice((None, 1, 3, 40)),
                "preconditioner": before,
                "initial": gaussian(stream, len(rows)) if seed % 3 == 0 else None,
            }
            if cg:
                options["verify_residual"] = stream.random() < 0.4
                options["raise_on_breakdown"] = stream.random() < 0.3
            else:
                options["restart"] = stream.choice((None, 1, 2, 5))
                options["reorthogonalize"] = stream.random() < 0.4
                options["flexible"] = before is not None and stream.random() < 0.5
            solve: Any = conjugate_gradient if cg else gmres
            with self.subTest(seed=seed):
                self.compare(partial(solve, matrix, b, **options))
            try:
                ways["converged"] += solve(matrix, b, **options).converged
            except ValueError:
                ways["refused"] += 1
        self.assertGreater(ways["converged"], 200)
        self.assertGreater(ways["refused"], 3)

    def test_residuals_in_exact_arithmetic(self) -> None:
        """A solution that is called converged solves the system."""
        for seed in range(60):
            stream = random.Random(1000 + seed)
            rows = solver_helpers.complete(stream, symmetric=seed % 2 == 0)
            for i, row in enumerate(rows):
                row[i] = 0.5 + sum(abs(v) for j, v in row.items() if j != i)
            matrix, b = csr(rows), gaussian(stream, len(rows))
            solutions = [gmres(matrix, b, tolerance=1e-12)]
            solutions += [
                gmres(matrix, b, tolerance=1e-12, preconditioner=ilu0(matrix))
            ]
            if seed % 2 == 0:
                solutions += [
                    conjugate_gradient(matrix, b, tolerance=1e-12, preconditioner=pre)
                    for pre in (
                        None,
                        ic0(matrix),
                        jacobi_preconditioner(operator=matrix),
                    )
                ]
            for found in solutions:
                self.assertTrue(found.converged)
                self.assertLess(exact_residual(matrix, found.solution, b), 1e-11)

    def test_singular_matrices(self) -> None:
        """A pivot of the size of a rounding error is no pivot."""
        for seed in range(40):
            stream = random.Random(2000 + seed)
            size = stream.randint(2, 8)
            rows = [gaussian(stream, size) for _ in range(size - 1)]
            share = gaussian(stream, size - 1)
            columns = zip(*rows, strict=True)
            rows.append(tuple([sum(map(mul, share, column)) for column in columns]))
            solve = partial(gmres, DenseOperator(rows), gaussian(stream, size))
            self.compare(solve)
            self.assertFalse(solve().converged)

    def test_a_callback_sees_every_iterate(self) -> None:
        """One step at a time gives the iterates of all steps at once."""
        matrix, stream = sparse_poisson_2d(7, 7), random.Random(5)
        b = gaussian(stream, 49)
        for pre in (None, ic0(matrix)):
            solve = partial(conjugate_gradient, matrix, b, preconditioner=pre)
            for mode in ("off", "on", "check"):
                seen: list[tuple[int, Any, float]] = []
                with use_kernels(mode):
                    whole = solve(callback=lambda *now, seen=seen: seen.append(now))
                    self.assertEqual(bits(whole), bits(solve()))
                self.assertEqual([k for k, _, _ in seen], [*range(1, len(seen) + 1)])
                for k, x, _ in seen[:12]:
                    self.assertEqual(solve(max_iterations=k).solution, x)

    def test_numbers_near_the_ends_of_the_range(self) -> None:
        """Products that overflow or vanish are left to Python."""
        table = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 5.0]]
        for exponent in (-1000, -600, -300, 300, 480, 600, 1000):
            scaled = [[math.ldexp(v, exponent) for v in row] for row in table]
            rows = [{j: v for j, v in enumerate(row) if v} for row in scaled]
            for right in (0, exponent):
                b = [math.ldexp(v, right) for v in (1.0, -2.0, 0.5)]
                for matrix in (csr(rows), DenseOperator(scaled)):
                    self.compare(partial(conjugate_gradient, matrix, b))
                    self.compare(partial(gmres, matrix, b))
                self.compare(lambda rows=rows, b=b: ilu0(csr(rows)).matvec(b))
                self.compare(lambda rows=rows, b=b: ic0(csr(rows)).matvec(b))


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


class Twice(DenseOperator):
    """A matrix whose product is not that of its rows."""

    def _forward(self, vector: Any) -> Sequence[float]:
        """Return the double of the product."""
        return [2.0 * v for v in super()._forward(vector)]


class Logged(CSRMatrix):
    """A matrix that writes down how often it is used."""

    calls: list[int]

    def matvec(self, vector: Sequence[float]) -> tuple[float, ...]:
        """Return the product and remember the call."""
        LOG.append(len(vector))
        return super().matvec(vector)


LOG: list[int] = []


class OperatorsOfUsers(SameEverywhere):
    """A compiled loop only takes the place of products that it knows."""

    TABLE = ((4.0, 1.0, 0.0), (1.0, 3.0, 1.0), (0.0, 1.0, 5.0))
    RIGHT = (1.0, -2.0, 0.5)

    def test_a_class_with_a_product_of_its_own(self) -> None:
        """The numbers that it inherits are not those of its product."""
        plain, twice = DenseOperator(self.TABLE), Twice(self.TABLE)
        self.assertIsNotNone(CountingOperator(plain)._loop_parts())
        self.assertIsNone(CountingOperator(twice)._loop_parts())
        for solve in (conjugate_gradient, gmres):
            self.compare(partial(solve, twice, self.RIGHT))
            single, double = (solve(m, self.RIGHT).solution for m in (plain, twice))
            for a, b in zip(single, double, strict=True):
                self.assertAlmostEqual(a, 2.0 * b, 12)

    def test_a_product_that_is_replaced_in_one_object(self) -> None:
        """The attribute of the object counts, not the method of its class."""

        class Open(OperatorBase):
            """An operator with attributes."""

            def __init__(self, table: Any) -> None:
                """Keep the rows."""
                super().__init__(3, 3, name="open")
                self.table = table

            def _forward(self, vector: Any) -> Sequence[float]:
                """Return the product."""
                return [math.fsum(map(mul, row, vector)) for row in self.table]

            def _transpose(self, vector: Any) -> Sequence[float]:
                """Return the same product, because the matrix is symmetric."""
                return self._forward(vector)

            def _loop_parts(self) -> Any:
                """Return the rows."""
                return "dense", 3, 3, (), (), (), self.table

        for name in ("matvec", "_forward"):
            matrix = Open(self.TABLE)
            self.assertIsNotNone(CountingOperator(matrix)._loop_parts())
            product = getattr(matrix, name)
            setattr(matrix, name, lambda v, f=product: tuple(2.0 * w for w in f(v)))
            self.assertIsNone(CountingOperator(matrix)._loop_parts())
            found = conjugate_gradient(matrix, self.RIGHT).solution
            whole = conjugate_gradient(DenseOperator(self.TABLE), self.RIGHT).solution
            for a, b in zip(whole, found, strict=True):
                self.assertAlmostEqual(a, 2.0 * b, 12)

    def test_a_matrix_that_counts_its_products(self) -> None:
        """Every product that is reported was made."""
        plain = sparse_poisson_2d(3, 3)
        logged = Logged(plain.shape, plain.indptr, plain.indices, plain.data)
        b = [1.0, -2.0, 3.0] * 3
        for solve in (conjugate_gradient, gmres):
            LOG.clear()
            found = solve(logged, b)
            self.assertEqual(len(LOG), found.counts.forward)
            self.assertEqual(bits(found), bits(solve(plain, b)))

    def test_counters_around_counters(self) -> None:
        """Whoever counts gets the number of products, whatever ran the loop."""
        matrix, b = sparse_poisson_2d(5, 5), [math.sin(k) for k in range(25)]
        for solve, make in (
            (conjugate_gradient, ic0),
            (gmres, ilu0),
            (partial(gmres, flexible=True, restart=4), ilu0),
            (partial(conjugate_gradient, max_iterations=3), ilu0),
        ):
            numbers = []
            for mode in ("off", "on", "check"):
                first = CountingOperator(CountingOperator(matrix))
                inner = make(matrix)
                second = CountingOperator(CountingOperator(inner))
                with use_kernels(mode):
                    found = solve(first, b, preconditioner=second)
                counts = [first.counts.forward, first.base.counts.forward]
                self.assertEqual(counts, [found.counts.forward] * 2)
                uses = [second.counts.forward, second.base.counts.forward]
                uses += [inner.applications]
                self.assertEqual(uses, [found.preconditioner_applications] * 3)
                numbers.append((counts, uses))
            self.assertEqual(numbers[0], numbers[1])
            self.assertEqual(numbers[0], numbers[2])

    def test_a_function_that_fails(self) -> None:
        """The error of the user comes out, whichever step it belongs to."""
        matrix, left = sparse_poisson_2d(4, 4), [5]

        def product(vector: Sequence[float]) -> Sequence[float]:
            left[0] -= 1
            if left[0] < 0:
                raise ZeroDivisionError("mine")
            return matrix.matvec(vector)

        operator = CallbackOperator((16, 16), product, matrix.rmatvec)
        for solve in (conjugate_gradient, gmres):
            left[0] = 5
            with self.assertRaisesRegex(ZeroDivisionError, "mine"):
                solve(operator, [1.0, *[0.0] * 15])


@needs_kernels
class LargeSystems(SameEverywhere):
    """Sizes at which other parts of the kernels work."""

    def test_a_system_with_many_unknowns(self) -> None:
        """Hundreds of steps, and cycles with vectors that are nearly orthogonal."""
        stream = random.Random(3)
        matrix = sparse_convection_diffusion_2d(17, 19)
        b = gaussian(stream, 17 * 19)
        for solve in (
            partial(gmres, matrix, b),
            partial(gmres, matrix, b, preconditioner=ilu0(matrix)),
            partial(gmres, matrix, b, reorthogonalize=True, restart=12),
            partial(conjugate_gradient, sparse_poisson_2d(17, 19), b),
        ):
            with use_kernels("off"):
                expected = bits(solve())
            with use_kernels("on"):
                self.assertEqual(bits(solve()), expected)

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
