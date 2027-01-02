"""Numerical functions, each against a reference written out here.

Their contracts cited only tests of error messages or stored values. The
references are derivatives by hand, elimination in exact fractions, sums written
as loops and small problems with a closed form (ADR-0768).
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction

from uncertis.core import RandomStream
from uncertis.dynamics.symmetry.brackets import poisson_bracket
from uncertis.numerics import admath
from uncertis.numerics.autodiff.reverse import (
    reverse_gradient,
    reverse_jacobian,
    vector_jacobian_product,
)
from uncertis.numerics.autodiff.sparse import (
    SparsityPattern,
    hessian_sparsity,
    recover_hessian_direct,
    recover_hessian_substitution,
)
from uncertis.numerics.linalg import DenseOperator, conjugate_gradient, lsqr
from uncertis.numerics.linalg.amg import amg_strength_of_connection
from uncertis.numerics.linalg.covariance_like import LowRankPlusDiagonalCovariance
from uncertis.numerics.linalg.dense import cholesky_of_covariance, solve_spd
from uncertis.numerics.linalg.minres import check_operator_symmetry
from uncertis.numerics.linalg.sparse import CSRMatrix
from uncertis.numerics.optimize.convex.inequality_qp import (
    verify_infeasibility_certificate,
)
from uncertis.numerics.optimize.convex.proximal import prox_pointwise_l2
from uncertis.numerics.optimize.stochastic.sample_average import streaming_objective
from uncertis.numerics.optimize.stochastic.variance_reduced import (
    saga_initial_quantity,
    saga_theorem_check,
)
from uncertis.numerics.transforms.correlation import cross_covariance


def exact_solution(
    matrix: Sequence[Sequence[Fraction]], right: Sequence[Fraction]
) -> list[Fraction]:
    """Return the solution of a regular system by elimination in fractions."""
    rows = [[*row, b] for row, b in zip(matrix, right, strict=True)]
    size = len(rows)
    for k in range(size):
        best = next(i for i in range(k, size) if rows[i][k] != 0)
        rows[k], rows[best] = rows[best], rows[k]
        rows[k] = [v / rows[k][k] for v in rows[k]]
        for i in range(size):
            if i != k:
                factor = rows[i][k]
                rows[i] = [
                    a - factor * b for a, b in zip(rows[i], rows[k], strict=True)
                ]
    return [row[size] for row in rows]


def sparse(rows: Sequence[Sequence[float]]) -> CSRMatrix:
    """Return a matrix in compressed rows without its zeros."""
    starts, columns, values = [0], [], []
    for row in rows:
        for j, value in enumerate(row):
            if value != 0.0:
                columns.append(j)
                values.append(value)
        starts.append(len(columns))
    return CSRMatrix((len(rows), len(rows[0])), starts, columns, values)


def dense(matrix: CSRMatrix) -> list[list[float]]:
    """Return the entries of a sparse matrix."""
    rows = [[0.0] * matrix.shape[1] for _ in range(matrix.shape[0])]
    for i, row in enumerate(rows):
        for at in range(matrix.indptr[i], matrix.indptr[i + 1]):
            row[matrix.indices[at]] = matrix.data[at]
    return rows


class DerivativeTests(unittest.TestCase):
    """Derivatives against formulas differentiated by hand."""

    def test_reverse_mode_by_hand(self) -> None:
        """Gradient, Jacobian and product of ``x y + sin x`` and ``exp(x z) / y``."""
        x, y, z = 0.7, 1.3, -0.4

        def first(v: Sequence[float]) -> float:
            return v[0] * v[1] + admath.sin(v[0])

        def both(v: Sequence[float]) -> tuple[float, float]:
            return first(v), admath.exp(v[0] * v[2]) / v[1]

        growth = math.exp(x * z) / y
        rows = ((y + math.cos(x), x, 0.0), (z * growth, -growth / y, x * growth))
        for value, exact in zip(
            reverse_gradient(first, (x, y, z)), rows[0], strict=True
        ):
            self.assertAlmostEqual(value, exact, places=15)
        for row, hand in zip(reverse_jacobian(both, (x, y, z)), rows, strict=True):
            for value, exact in zip(row, hand, strict=True):
                self.assertAlmostEqual(value, exact, places=14)
        weights = (2.0, -3.0)
        found = vector_jacobian_product(both, (x, y, z), weights)
        for j, value in enumerate(found):
            exact = weights[0] * rows[0][j] + weights[1] * rows[1][j]
            self.assertAlmostEqual(value, exact, places=14)

    def test_hessian_sparsity_by_hand(self) -> None:
        """Only products and nonlinear terms couple variables."""
        found = hessian_sparsity(
            lambda v: v[0] * v[1] + admath.sin(v[2]) + 3.0 * v[3] + v[1] * v[1],
            (0.3, 0.4, 0.5, 0.6),
        )
        self.assertEqual(
            [set(row) for row in found.pattern.rows], [{1}, {0, 1}, {2}, set()]
        )

    def test_hessians_from_compressed_products(self) -> None:
        """An arrow is read directly, and a path by substitution."""
        arrow = [
            [4.0, 1.0, 2.0, 3.0],
            [1.0, 5.0, 0.0, 0.0],
            [2.0, 0.0, 6.0, 0.0],
            [3.0, 0.0, 0.0, 7.0],
        ]
        path = [
            [2.0, 5.0, 0.0, 0.0],
            [5.0, 3.0, 7.0, 0.0],
            [0.0, 7.0, 4.0, 11.0],
            [0.0, 0.0, 11.0, 6.0],
        ]
        for matrix, colors, recover in (
            (arrow, (0, 1, 1, 1), recover_hessian_direct),
            (path, (0, 1, 0, 1), recover_hessian_substitution),
        ):
            pattern = SparsityPattern(
                (4, 4), [[j for j, v in enumerate(row) if v != 0.0] for row in matrix]
            )
            self.assertEqual(
                pattern.adjacency_graph(),
                tuple(
                    frozenset(j for j, v in enumerate(row) if v != 0.0 and j != i)
                    for i, row in enumerate(matrix)
                ),
            )
            compressed = [
                [
                    math.fsum(v for v, c in zip(row, colors, strict=True) if c == color)
                    for color in range(2)
                ]
                for row in matrix
            ]
            self.assertEqual(dense(recover(pattern, colors, compressed)), matrix)

    def test_poisson_bracket_of_a_rotating_body(self) -> None:
        """``{x, y} = z`` and its turns give the equations of Euler."""
        bracket = poisson_bracket(
            lambda s: [[0, s[2], -s[1]], [-s[2], 0, s[0]], [s[1], -s[0], 0]], "xyz"
        )
        system = bracket.system(lambda s: s[0] ** 2 / 2 + s[1] ** 2 / 4 + s[2] ** 2 / 6)
        # dx/dt = {x, H} = z H_y - y H_z = z y / 2 - y z / 3, and so on.
        self.assertEqual(
            [system.written(p) for p in system.rates],
            ["1/6*y*z", "-2/3*x*z", "1/2*x*y"],
        )


class LinearAlgebraTests(unittest.TestCase):
    """Linear systems against elimination in fractions."""

    matrix = ((4.0, 1.0, 0.5), (1.0, 3.0, -1.0), (0.5, -1.0, 2.5))
    right = (1.0, -2.0, 0.25)

    def solution(self) -> list[float]:
        """Return the exact solution, rounded once."""
        exact = exact_solution(
            [[Fraction(v) for v in row] for row in self.matrix],
            [Fraction(v) for v in self.right],
        )
        return [float(v) for v in exact]

    def test_solvers_of_a_definite_system(self) -> None:
        """Cholesky and conjugate gradients."""
        exact = self.solution()
        found = (
            solve_spd(self.matrix, self.right),
            conjugate_gradient(DenseOperator(self.matrix), self.right).solution,
        )
        for values in found:
            for value, entry in zip(values, exact, strict=True):
                self.assertAlmostEqual(value, entry, places=13)

    def test_lsqr_with_damping(self) -> None:
        """The normal equations with the squared damping, in fractions."""
        matrix = ((1.0, 2.0), (0.5, -1.0), (3.0, 0.25))
        data, damping = (1.0, 2.0, -1.0), 0.5
        rows = [[Fraction(v) for v in row] for row in matrix]
        gram = [
            [
                sum((r[i] * r[j] for r in rows), Fraction(0))
                + (Fraction(1, 4) if i == j else 0)
                for j in range(2)
            ]
            for i in range(2)
        ]
        side = [
            sum(
                (r[i] * Fraction(b) for r, b in zip(rows, data, strict=True)),
                Fraction(0),
            )
            for i in range(2)
        ]
        exact = exact_solution(gram, side)
        found = lsqr(DenseOperator(matrix), data, damping=damping, atol=1e-14)
        for value, entry in zip(found.solution, exact, strict=True):
            self.assertAlmostEqual(value, float(entry), places=12)

    def test_cholesky_of_covariance_of_two_units(self) -> None:
        """The factor of order two by hand, with variables of unlike size."""
        a, b, rho = 1e6, 1e-3, 0.6
        found = cholesky_of_covariance(
            ((a * a, rho * a * b), (rho * a * b, b * b)), tolerance=1e-12
        )
        for i, row in enumerate(((a, 0.0), (rho * b, 0.8 * b))):
            for j, entry in enumerate(row):
                self.assertAlmostEqual(found[i][j], entry, delta=1e-14 * (a, b)[i])

    def test_low_rank_plus_diagonal_product(self) -> None:
        """``D v + F W F' v`` with every entry of the matrix written out."""
        d, f, w = (1.0, 2.0, 3.0), ((1.0, 0.5), (-1.0, 2.0), (0.0, 1.0)), (0.5, 4.0)
        vector = (1.0, -2.0, 0.5)
        found = LowRankPlusDiagonalCovariance(d, f, w).apply(vector)
        for i in range(3):
            entry = math.fsum(
                (
                    (d[i] if i == j else 0.0)
                    + math.fsum(f[i][k] * w[k] * f[j][k] for k in range(2))
                )
                * vector[j]
                for j in range(3)
            )
            self.assertAlmostEqual(found[i], entry, places=14)

    def test_strength_of_connection(self) -> None:
        """``|a_ij| >= t sqrt(a_ii a_jj)`` entry by entry."""
        rows = (
            (4.0, -1.0, 0.1, 0.0),
            (-1.0, 9.0, -0.4, 2.0),
            (0.1, -0.4, 1.0, 0.0),
            (0.0, 2.0, 0.0, 16.0),
        )
        found = amg_strength_of_connection(sparse(rows), 0.15)
        expected = tuple(
            tuple(
                j
                for j in range(4)
                if j != i
                and rows[i][j] != 0.0
                and abs(rows[i][j]) >= 0.15 * math.sqrt(rows[i][i] * rows[j][j])
            )
            for i in range(4)
        )
        self.assertEqual(expected, ((1,), (0, 3), (), (1,)))
        self.assertEqual(found, expected)

    def test_symmetry_check_finds_one_changed_entry(self) -> None:
        """A symmetric matrix passes, and the same with one entry moved not."""
        check_operator_symmetry(DenseOperator(self.matrix))
        broken = [list(row) for row in self.matrix]
        broken[0][1] += 1e-3
        with self.assertRaisesRegex(ValueError, "not symmetric"):
            check_operator_symmetry(DenseOperator(broken))


class OptimizationTests(unittest.TestCase):
    """Certificates, proximal points and stochastic objectives."""

    def test_infeasibility_certificate(self) -> None:
        """``x + y = 1`` and ``x + y <= 1/2``: weights ``-1`` and ``1``."""
        equality, rows = [[1.0, 1.0]], [[1.0, 1.0], [-1.0, 0.0]]
        self.assertTrue(
            verify_infeasibility_certificate(
                equality, [1.0], rows, [0.5, 0.0], [-1], [1, 0]
            )
        )
        for y, z in (([-1], [0, 1]), ([-1], [2, 0]), ([1], [-1, 0])):
            self.assertFalse(
                verify_infeasibility_certificate(
                    equality, [1.0], rows, [0.5, 0.0], y, z
                )
            )
        # The same rows with a wide bound have a solution, so nothing certifies.
        self.assertFalse(
            verify_infeasibility_certificate(
                equality, [1.0], rows, [2.0, 0.0], [-1], [1, 0]
            )
        )

    def test_prox_pointwise_l2_shrinks_each_block(self) -> None:
        """``v (1 - t w / |v|)`` where the block is longer than ``t w``."""
        vector, weights = (3.0, -1.0, 0.1, 4.0, 0.2, 0.0), (1.0, 2.0, 1.0)
        # Three points with two components, stored one component after the other.
        found = prox_pointwise_l2(vector, 0.5, components=2, weights=weights)
        for i, weight in enumerate(weights):
            block = (vector[i], vector[i + 3])
            length = math.hypot(*block)
            factor = max(0.0, 1.0 - 0.5 * weight / length)
            self.assertAlmostEqual(found[i], factor * block[0], places=14)
            self.assertAlmostEqual(found[i + 3], factor * block[1], places=14)

    def test_streaming_objective_averages_its_draws(self) -> None:
        """Mean loss and gradient over the scenarios that were drawn."""
        drawn: list[float] = []

        def sampler(stream: RandomStream) -> float:
            drawn.append(stream.generator().gauss(0.0, 1.0))
            return drawn[-1]

        objective = streaming_objective(
            sampler,
            lambda x, s: 0.5 * (x[0] - s) ** 2,
            lambda x, s: (x[0] - s,),
            batch_size=5,
        )
        value, gradient = objective((0.3,), RandomStream(4))
        self.assertEqual(len(drawn), 5)
        self.assertAlmostEqual(
            value, math.fsum(0.5 * (0.3 - s) ** 2 for s in drawn) / 5.0, places=14
        )
        self.assertAlmostEqual(
            gradient[0], math.fsum(0.3 - s for s in drawn) / 5.0, places=14
        )

    def test_saga_bound_holds_on_a_quadratic(self) -> None:
        """The bracket times the contraction bounds the distance that is left."""
        rng = random.Random(6)
        n, steps, repeats = 8, 160, 40
        bends = [1.0 + 5.0 * i / (n - 1) for i in range(n)]
        centres = [rng.gauss(0.0, 1.0) for _ in range(n)]
        mu, top = min(bends), max(bends)
        best = math.fsum(b * c for b, c in zip(bends, centres, strict=True)) / sum(
            bends
        )

        def value(x: float) -> float:
            return (
                math.fsum(
                    0.5 * b * (x - c) ** 2 for b, c in zip(bends, centres, strict=True)
                )
                / n
            )

        start = 3.0
        bracket = saga_initial_quantity(
            n=n,
            component_strong_convexity=mu,
            smoothness=top,
            distance_squared=(start - best) ** 2,
            gap=value(start) - value(best),
        )
        self.assertAlmostEqual(
            bracket,
            (start - best) ** 2 + n / (mu * n + top) * (value(start) - value(best)),
            places=12,
        )
        step = 1.0 / (2.0 * (mu * n + top))
        check = saga_theorem_check(
            n=n, component_strong_convexity=mu, smoothness=top, step_size=step
        )
        self.assertTrue(check.applies)
        total = 0.0
        for _ in range(repeats):
            x = start
            table = [b * (x - c) for b, c in zip(bends, centres, strict=True)]
            for _ in range(steps):
                j = rng.randrange(n)
                fresh = bends[j] * (x - centres[j])
                x -= step * (fresh - table[j] + math.fsum(table) / n)
                table[j] = fresh
            total += (x - best) ** 2
        self.assertLess(total / repeats, (1.0 - mu * step) ** steps * bracket)


class TransformTests(unittest.TestCase):
    """Correlation sequences."""

    def test_cross_covariance_by_its_sums(self) -> None:
        """Both methods against the double sum with the means taken off."""
        x, y = (1.0, 3.0, -2.0, 0.5, 4.0), (0.5, -1.0, 2.0, 2.5, 1.0)
        n = len(x)
        mx, my = math.fsum(x) / n, math.fsum(y) / n
        for method in ("direct", "fft"):
            found = cross_covariance(x, y, max_lag=3, method=method)
            self.assertEqual(len(found), 7)
            for at, lag in enumerate(range(-3, 4)):
                total = math.fsum(
                    (x[i + lag] - mx) * (y[i] - my)
                    for i in range(n)
                    if 0 <= i + lag < n
                )
                self.assertAlmostEqual(found[at], total / n, places=13)


if __name__ == "__main__":
    unittest.main()
