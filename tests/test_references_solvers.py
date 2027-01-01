"""Fields, filters and solvers against references written out here.

Kernels are integrated, filters written out for one variable, and solutions of
linear systems compared with elimination in exact fractions (ADR-0768).
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from statistics import NormalDist

from uncertis.core.random_streams import RandomStream
from uncertis.inverse.benchmarks.gravity import centroid_depth, gravity_kernel_matrix
from uncertis.inverse.benchmarks.gravity_sphere import kaula_prior_sd, omission_variance
from uncertis.inverse.benchmarks.inference_comparison import (
    offset_marginal_covariance,
    offset_marginal_log_likelihood,
)
from uncertis.inverse.filtering.benchmark_models import lorenz63
from uncertis.inverse.filtering.consistency import nees_series
from uncertis.inverse.filtering.particle import systematic_resample
from uncertis.inverse.forward.elliptic_2d import explicit_stability
from uncertis.inverse.function_space.representation import SpectralGaussianPrior
from uncertis.inverse.identification.inertia import (
    inertia_entries,
    rotational_energy,
    theta_from_inertia,
)
from uncertis.inverse.identification.profile import efficient_information
from uncertis.inverse.linear.iterative import expected_noise_norm
from uncertis.inverse.linear.parameter_selection import logarithmic_grid
from uncertis.inverse.linear.spectral import generalized_svd, gsvd_tikhonov
from uncertis.inverse.nonlinear.constrained import robust_loss
from uncertis.inverse.nonlinear.error_correlation import error_correlation_kernel
from uncertis.numerics.autodiff.sparse.coloring import is_column_partition
from uncertis.numerics.autodiff.sparse.pattern import SparsityPattern
from uncertis.numerics.linalg import DenseOperator
from uncertis.numerics.linalg.incomplete_factorization import (
    preconditioned_cg,
    preconditioned_gmres,
    preconditioned_minres,
)
from uncertis.numerics.linalg.operators import weighted_adjoint
from uncertis.numerics.linalg.preconditioners import identity_preconditioner
from uncertis.numerics.optimize.manifold.embedded import Stiefel
from uncertis.numerics.optimize.stochastic.variance_reduced import (
    uniform_component_objective,
)
from uncertis.numerics.spectral.pseudospectra import distance_to_instability

_NORMAL = NormalDist()


def simpson(f: Callable[[float], float], low: float, high: float, count: int) -> float:
    """Return the integral of ``f`` by the rule of Simpson with ``2 count`` cells."""
    h = (high - low) / (2 * count)
    parts = [f(low), f(high)]
    parts += [4.0 * f(low + (2 * i + 1) * h) for i in range(count)]
    parts += [2.0 * f(low + 2 * i * h) for i in range(1, count)]
    return math.fsum(parts) * h / 3.0


def solve(matrix: Sequence[Sequence[float]], right: Sequence[float]) -> list[Fraction]:
    """Return the solution of a small system in exact fractions."""
    n = len(right)
    rows = [
        [*map(Fraction, row), Fraction(b)] for row, b in zip(matrix, right, strict=True)
    ]
    for k in range(n):
        pivot = next(i for i in range(k, n) if rows[i][k] != 0)
        rows[k], rows[pivot] = rows[pivot], rows[k]
        for i in range(n):
            if i != k:
                factor = rows[i][k] / rows[k][k]
                rows[i] = [
                    a - factor * b for a, b in zip(rows[i], rows[k], strict=True)
                ]
    return [rows[i][n] / rows[i][i] for i in range(n)]


class FieldTests(unittest.TestCase):
    """Gravity, heat and random fields."""

    def test_gravity_of_a_buried_block(self) -> None:
        """A long prism by an integral over the lines of mass in it.

        A line of unit density at the offset ``x`` and the depth ``z`` pulls down
        with ``2 G z / (x^2 + z^2)``.
        """
        edges, depths = (-1.0, 0.5, 2.0), (0.5, 1.5)
        found = gravity_kernel_matrix((0.0, 3.0), edges, depths, height=0.2)
        for row, station in zip(found, (0.0, 3.0), strict=True):
            self.assertEqual(len(row), 2)
            for value, (left, right) in zip(
                row, itertools.pairwise(edges), strict=True
            ):

                def line(
                    z: float,
                    left: float = left,
                    right: float = right,
                    s: float = station,
                ) -> float:
                    return 2.0 * (
                        math.atan((right - s) / z) - math.atan((left - s) / z)
                    )

                self.assertAlmostEqual(value, simpson(line, 0.7, 1.7, 400), places=11)
        self.assertAlmostEqual(centroid_depth((1.0, 3.0), (2.0, 4.0)), 3.5, places=14)

    def test_degree_laws_of_a_field(self) -> None:
        """Kaula's rule for three coefficients, and the degrees left out."""
        found = kaula_prior_sd(((2, 0, "c"), (3, 1, "s"), (5, 5, "c")), kappa=2e-5)
        for value, degree in zip(found, (2, 3, 5), strict=True):
            self.assertAlmostEqual(value, 2e-5 / degree**2, places=20)
        radius = 1.3
        exact = math.fsum(
            (2 * k + 1) * (k + 1) ** 2 * radius ** -(2 * k + 4) * (1e-5 / k**2) ** 2
            for k in range(5, 9)
        )
        self.assertAlmostEqual(omission_variance(4, 8, radius) / exact, 1.0, places=13)

    def test_explicit_steps_of_the_heat_equation(self) -> None:
        """The growth of each sine wave under one step, applied here."""
        found = explicit_stability(0.5, 0.1, 0.009, 9)
        ratio = 0.5 * 0.009 / 0.01
        # The limit of the step is ``h^2 / (2 kappa)``, 0.01 here.
        self.assertAlmostEqual(found.ratio, 0.9, places=13)
        self.assertTrue(found.stable)
        self.assertFalse(explicit_stability(0.5, 0.1, 0.0101, 9).stable)
        for mode in (1, 4, 9):
            wave = [math.sin(mode * math.pi * j / 10.0) for j in range(11)]
            k = 3 if mode != 4 else 1
            after = wave[k] + ratio * (wave[k - 1] - 2.0 * wave[k] + wave[k + 1])
            self.assertAlmostEqual(found.factors[mode - 1], after / wave[k], places=12)

    def test_trace_left_out_of_a_series(self) -> None:
        """The bound lies above the sum it bounds, and close to it."""
        prior = SpectralGaussianPrior(2.0, 1.5, 0.0, 1.5, 20)
        bound = prior.remaining_trace_bound(20)
        rest = math.fsum(1.5**2 * (math.pi * k / 2.0) ** -3 for k in range(21, 20_000))
        self.assertGreater(bound, rest)
        self.assertLess(bound / rest, 1.06)

    def test_kernels_and_losses(self) -> None:
        """Three correlations and two losses written out."""
        h = 0.7
        for name, exact in (
            ("exponential", math.exp(-h)),
            ("matern32", (1.0 + math.sqrt(3.0) * h) * math.exp(-math.sqrt(3.0) * h)),
            (
                "matern52",
                (1.0 + math.sqrt(5.0) * h + 5.0 * h * h / 3.0)
                * math.exp(-math.sqrt(5.0) * h),
            ),
        ):
            self.assertAlmostEqual(error_correlation_kernel(name, h), exact, places=15)
        self.assertAlmostEqual(robust_loss("huber", 1.5, 1.0), 0.5, places=15)
        self.assertAlmostEqual(robust_loss("huber", 1.5, -4.0), 6.0 - 1.125, places=14)
        self.assertAlmostEqual(
            robust_loss("cauchy", 2.0, 2.0), 2.0 * math.log(2.0), places=15
        )
        grid = logarithmic_grid(1e-3, 10.0, 5)
        for k, value in enumerate(grid):
            self.assertAlmostEqual(value / 10.0 ** (k - 3), 1.0, places=14)
        self.assertEqual(expected_noise_norm(49), 7.0)


class EstimationTests(unittest.TestCase):
    """Filters, offsets and rotating bodies."""

    def test_offset_shared_by_four_readings(self) -> None:
        """The density with the offset integrated out by quadrature."""
        rest, sigma, spread = (0.3, -0.2, 0.9, 0.5), 0.4, 0.7
        law = NormalDist(0.0, sigma)

        def product(m: float) -> float:
            total = NormalDist(0.0, spread).pdf(m)
            for r in rest:
                total *= law.pdf(r - m)
            return total

        exact = math.log(simpson(product, -4.0, 4.0, 1000))
        self.assertAlmostEqual(
            offset_marginal_log_likelihood(rest, sigma, spread), exact, places=11
        )
        found = offset_marginal_covariance(3, sigma, spread)
        for i, j in itertools.product(range(3), repeat=2):
            self.assertAlmostEqual(found[i][j], 0.49 + 0.16 * (i == j), places=15)

    def test_squared_errors_of_order_two(self) -> None:
        """Two quadratic forms with the inverse worked out by hand."""
        found = nees_series(
            ((1.0, -0.5), (0.0, 2.0)),
            (((2.0, 0.5), (0.5, 1.0)), ((1.0, 0.0), (0.0, 4.0))),
        )
        self.assertAlmostEqual(found[0], (1.0 + 0.5 + 0.5) / 1.75, places=14)
        self.assertAlmostEqual(found[1], 1.0, places=15)

    def test_one_step_of_the_lorenz_system(self) -> None:
        """The classical Runge-Kutta step written out."""
        model = lorenz63(step=0.02)
        state = (1.0, 2.0, 20.0)

        def rate(s: Sequence[float]) -> tuple[float, ...]:
            x, y, z = s
            return 10.0 * (y - x), x * (28.0 - z) - y, x * y - 8.0 / 3.0 * z

        def move(s: Sequence[float], k: Sequence[float], h: float) -> tuple[float, ...]:
            return tuple(a + h * b for a, b in zip(s, k, strict=True))

        k1 = rate(state)
        k2 = rate(move(state, k1, 0.01))
        k3 = rate(move(state, k2, 0.01))
        k4 = rate(move(state, k3, 0.02))
        found = model.transition_function(state)
        for i in range(3):
            exact = state[i] + 0.02 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0
            self.assertAlmostEqual(found[i], exact, places=12)

    def test_systematic_copies_in_fractions(self) -> None:
        """Ancestors from the cumulated weights, compared exactly."""
        weights = (Fraction(1, 8), Fraction(1, 2), Fraction(0), Fraction(3, 8))
        for offset in (Fraction(0), Fraction(1, 4), Fraction(3, 4)):
            exact = []
            for j in range(4):
                level, total = (offset + j) / 4, Fraction(0)
                for i, w in enumerate(weights):
                    total += w
                    if total > level:
                        exact.append(i)
                        break
            found = systematic_resample([float(w) for w in weights], float(offset))
            self.assertEqual(tuple(found), tuple(exact))

    def test_rotating_body_by_hand(self) -> None:
        """Energy, factor and entries of one inertia matrix."""
        inertia = ((4.0, 8.0, 10.0), (8.0, 25.0, 38.0), (10.0, 38.0, 62.0))
        # The factor has the rows (2), (4, 3) and (5, 6, 1).
        exact = (math.log(2.0), math.log(3.0), 0.0, 4.0, 5.0, 6.0)
        for value, entry in zip(theta_from_inertia(inertia), exact, strict=True):
            self.assertAlmostEqual(value, entry, places=13)
        self.assertEqual(
            tuple(inertia_entries(inertia)), (4.0, 25.0, 62.0, 8.0, 10.0, 38.0)
        )
        rate = (1.0, -1.0, 0.5)
        # 4 + 25 + 62/4 - 16 + 10 - 38, halved.
        self.assertAlmostEqual(rotational_energy(inertia, rate), 0.25, places=14)

    def test_information_about_one_of_three(self) -> None:
        """The inverse of the corner of the inverse, in fractions."""
        fisher = ((4, 1, 0), (1, 3, 1), (0, 1, 2))
        column = solve(fisher, (1, 0, 0))
        found = efficient_information(fisher, (0,))
        self.assertAlmostEqual(found[0][0], float(1 / column[0]), places=14)


class SolverTests(unittest.TestCase):
    """Linear systems and matrices."""

    def test_regularized_solution_in_fractions(self) -> None:
        """``(A'A + l^2 L'L) x = A'b`` with a matrix ``L`` of differences."""
        a = ((2, 1, 0), (1, 3, 1), (0, 1, 1), (1, 0, 2))
        penalty = ((-1, 1, 0), (0, -1, 1), (1, 0, 0))
        right, level = (1, 2, 0, 3), Fraction(1, 2)
        gram = [
            [
                sum(r[i] * r[j] for r in a)
                + level**2 * sum(r[i] * r[j] for r in penalty)
                for j in range(3)
            ]
            for i in range(3)
        ]
        load = [sum(r[i] * b for r, b in zip(a, right, strict=True)) for i in range(3)]
        found = gsvd_tikhonov(generalized_svd(a, penalty), right, 0.5)
        for value, exact in zip(found, solve(gram, load), strict=True):
            self.assertAlmostEqual(value, float(exact), places=12)

    def test_krylov_solutions_in_fractions(self) -> None:
        """Three solvers on systems of order four."""
        definite = ((4, 1, 0, 0), (1, 5, 1, 0), (0, 1, 6, 1), (0, 0, 1, 3))
        skew = ((4, 1, 0, 0), (-2, 5, 1, 0), (0, 3, 6, 1), (1, 0, 1, 3))
        right = (1.0, 2.0, 0.0, -1.0)
        plain = identity_preconditioner(4)
        for solver, matrix, options in (
            (preconditioned_cg, definite, {"assume_spd": True}),
            (preconditioned_minres, definite, {"assume_spd": True}),
            (preconditioned_gmres, skew, {}),
        ):
            rows = [[float(v) for v in row] for row in matrix]
            found = solver(DenseOperator(rows), right, plain, **options)
            for value, exact in zip(found.solution, solve(matrix, right), strict=True):
                self.assertAlmostEqual(value, float(exact), places=8)

    def test_adjoint_in_weighted_products(self) -> None:
        """``(A x, y)_M = (x, A* y)_N`` for two weights, by hand."""
        rng = random.Random(7)
        rows = ((1.0, 2.0, 0.5), (0.0, -1.0, 3.0))
        domain = ((2.0, 0.5, 0.0), (0.5, 1.0, 0.2), (0.0, 0.2, 3.0))
        target = ((1.5, 0.3), (0.3, 2.0))
        adjoint = weighted_adjoint(
            DenseOperator(rows),
            domain_metric=Metric(domain),
            range_metric=Metric(target),
        )
        x = [rng.gauss(0.0, 1.0) for _ in range(3)]
        y = [rng.gauss(0.0, 1.0) for _ in range(2)]
        image = [math.fsum(a * b for a, b in zip(r, x, strict=True)) for r in rows]
        back = adjoint.matvec(y)
        left = math.fsum(
            image[i] * target[i][j] * y[j] for i in range(2) for j in range(2)
        )
        right = math.fsum(
            x[i] * domain[i][j] * back[j] for i in range(3) for j in range(3)
        )
        self.assertAlmostEqual(left, right, places=12)

    def test_polar_retraction_of_one_column(self) -> None:
        """For one column the factor is the vector over its length."""
        sphere = Stiefel(3, 1)
        found = sphere.polar_retract((1.0, 0.0, 0.0), (0.0, 0.3, -0.4))
        length = math.sqrt(1.25)
        for value, exact in zip(found, (1.0, 0.3, -0.4), strict=True):
            self.assertAlmostEqual(value, exact / length, places=14)
        # Two columns: the factor is orthogonal and A'Z is symmetric.
        frame = Stiefel(3, 2)
        base, step = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), (0.0, 0.2, -0.2, 0.0, 0.5, 0.1)
        z = frame.polar_retract(base, step)
        a = [p + q for p, q in zip(base, step, strict=True)]

        def inner(u: Sequence[float], v: Sequence[float], i: int, j: int) -> float:
            return math.fsum(u[2 * k + i] * v[2 * k + j] for k in range(3))

        for i, j in itertools.product(range(2), repeat=2):
            self.assertAlmostEqual(inner(z, z, i, j), float(i == j), places=13)
        self.assertAlmostEqual(inner(a, z, 0, 1), inner(a, z, 1, 0), places=13)

    def test_distance_of_a_matrix_to_instability(self) -> None:
        """The smallest singular value along the imaginary axis, on a fine grid."""
        matrix = ((-1.0, 3.0), (-0.5, -0.4))

        def smallest(w: float) -> float:
            a, b = complex(-1.0, -w), complex(3.0, 0.0)
            c, d = complex(-0.5, 0.0), complex(-0.4, -w)
            total = abs(a) ** 2 + abs(b) ** 2 + abs(c) ** 2 + abs(d) ** 2
            det = abs(a * d - b * c) ** 2
            return math.sqrt(0.5 * (total - math.sqrt(max(0.0, total**2 - 4.0 * det))))

        exact = min(smallest(0.0005 * k) for k in range(8000))
        found = distance_to_instability(matrix, tolerance=1e-4)
        self.assertLessEqual(found.lower, exact + 1e-9)
        self.assertGreaterEqual(found.upper, exact - 1e-6)
        self.assertLess(found.upper - found.lower, 2e-4)

    def test_partition_of_columns(self) -> None:
        """Two columns may share a colour when no row holds both."""
        pattern = SparsityPattern((3, 4), ((0, 1), (1, 2), (0, 3)))
        for colors in itertools.product(range(3), repeat=4):
            exact = all(
                colors[a] != colors[b]
                for row in ((0, 1), (1, 2), (0, 3))
                for a, b in [row]
            )
            self.assertEqual(is_column_partition(pattern, colors), exact)

    def test_mean_of_components(self) -> None:
        """The mean of 3,000 drawn slopes is the mean of the three slopes."""
        objective = uniform_component_objective(
            lambda x, i: ((i + 1.0) * x[0], (i + 1.0,)), 3
        )
        root = RandomStream(5)
        slopes = [objective((2.0,), root.child(k))[1][0] for k in range(3000)]
        self.assertEqual(set(slopes), {1.0, 2.0, 3.0})
        # One draw has the variance 2/3.
        error = math.sqrt(2.0 / 3.0 / 3000.0)
        self.assertLess(abs(math.fsum(slopes) / 3000.0 - 2.0), 4.0 * error)


class Metric:
    """A definite matrix with its product and its solution by elimination."""

    def __init__(self, rows: Sequence[Sequence[float]]) -> None:
        """Keep the matrix."""
        self.rows = rows
        self.size = len(rows)
        self.dimension = self.size

    def apply(self, x: Sequence[float]) -> tuple[float, ...]:
        """Return the product with a vector."""
        return tuple(
            math.fsum(a * b for a, b in zip(r, x, strict=True)) for r in self.rows
        )

    def solve(self, b: Sequence[float]) -> tuple[float, ...]:
        """Return the solution of the system."""
        return tuple(float(v) for v in solve(self.rows, b))


if __name__ == "__main__":
    unittest.main()
