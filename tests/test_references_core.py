"""The functions that the library calls most, against references written here.

Linear algebra and sums use exact fractions, laws use their densities written out,
and discrete quantiles use sums of exact probabilities (ADR-0768).
"""

from __future__ import annotations

import cmath
import hashlib
import itertools
import json
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction

from uncertis.core.evidence_records import canonical_json, sha256_digest
from uncertis.measurement.signal.signal import idft
from uncertis.numerics.autodiff.reverse import hessian_vector_product
from uncertis.numerics.linalg import (
    BlockDiagonalCovariance,
    DenseCovariance,
    DiagonalCovariance,
)
from uncertis.numerics.linalg.dense import (
    cholesky_solve,
    inverse_spd,
    lu_solve_probability_scale,
    matmul,
    matvec,
    norm,
    sandwich,
)
from uncertis.numerics.transforms.fourier import irfft, rfft
from uncertis.stats.descriptive.order import spearman_correlation
from uncertis.stats.descriptive.streaming import RunningMoments
from uncertis.stats.distributions import (
    Beta,
    GeneralizedPareto,
    Geometric,
    LogNormal,
    NegativeBinomial,
    Poisson,
    Uniform,
    Weibull,
)
from uncertis.stats.inference.bayesian.conjugate import (
    NormalInverseGamma,
    student_t_quantile,
)
from uncertis.stats.information.discrete import mutual_information
from uncertis.stats.multivariate import (
    DirichletMultinomial,
    InverseWishart,
    MultivariateNormal,
    NormalInverseWishart,
    Wishart,
)
from uncertis.stats.probability import FiniteProbabilityMeasure, FiniteSampleSpace
from uncertis.uq.modeling.inputs import standard_normal_cdf, standard_normal_quantile

Matrix = Sequence[Sequence[float]]

#: The normal distribution function at 1 and at -2, to 16 digits
#: (Abramowitz and Stegun, Table 26.1, gives 15 decimals).
PHI_1 = 0.8413447460685429
PHI_MINUS_2 = 0.0227501319481792


def product(a: Matrix, b: Matrix) -> list[list[Fraction]]:
    """Return the product of two matrices of floats in exact fractions."""
    return [
        [
            sum(
                (
                    Fraction(x) * Fraction(row[j])
                    for x, row in zip(line, b, strict=True)
                ),
                Fraction(0),
            )
            for j in range(len(b[0]))
        ]
        for line in a
    ]


def transpose(a: Matrix) -> list[list[float]]:
    """Return the transposed matrix."""
    return [list(column) for column in zip(*a, strict=True)]


def solve(matrix: Matrix, right: Sequence[float]) -> list[Fraction]:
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


def determinant(a: Matrix) -> Fraction:
    """Return the determinant of order two or three in exact fractions."""
    if len(a) == 2:
        return Fraction(a[0][0]) * Fraction(a[1][1]) - Fraction(a[0][1]) * Fraction(
            a[1][0]
        )
    (p, q, r), (s, t, u), (v, w, x) = ([Fraction(e) for e in row] for row in a)
    return p * (t * x - u * w) - q * (s * x - u * v) + r * (s * w - t * v)


class DenseTests(unittest.TestCase):
    """Dense matrices of order two and three."""

    lower = ((2.0, 0.0, 0.0), (1.0, 3.0, 0.0), (0.5, -1.0, 1.5))
    definite = ((4.0, 1.0, 0.5), (1.0, 3.0, -0.25), (0.5, -0.25, 2.0))

    def same(
        self, found: Matrix, exact: Sequence[Sequence[Fraction]], places: int
    ) -> None:
        """Compare all entries of two matrices."""
        self.assertEqual(len(found), len(exact))
        for row, line in zip(found, exact, strict=True):
            for value, entry in zip(row, line, strict=True):
                self.assertAlmostEqual(value, float(entry), places=places)

    def test_products_of_dyadic_numbers_are_exact(self) -> None:
        """Entries with few bits have products that a float holds exactly."""
        rng = random.Random(1)
        a = [[rng.randrange(-64, 64) / 8.0 for _ in range(4)] for _ in range(3)]
        b = [[rng.randrange(-64, 64) / 8.0 for _ in range(2)] for _ in range(4)]
        self.assertEqual(
            [list(r) for r in matmul(a, b)],
            [[float(v) for v in r] for r in product(a, b)],
        )
        column = [row[:1] for row in b]
        found = matvec(a, [row[0] for row in b])
        self.assertEqual(list(found), [float(r[0]) for r in product(a, column)])

    def test_norm_of_known_length(self) -> None:
        """Pythagorean lengths, also where a square would overflow or vanish."""
        self.assertEqual(norm((3.0, -4.0, 12.0)), 13.0)
        for scale in (1e200, 1e-200):
            self.assertAlmostEqual(
                norm((3.0 * scale, 4.0 * scale)) / scale, 5.0, places=15
            )

    def test_solutions_in_fractions(self) -> None:
        """Inverse, Cholesky and LU solutions of order three."""
        right = (1.0, -2.0, 0.75)
        columns = [
            solve(self.definite, [float(i == j) for i in range(3)]) for j in range(3)
        ]
        self.same(inverse_spd(self.definite), columns, 15)
        full = product(self.lower, transpose(self.lower))
        self.same([cholesky_solve(self.lower, right)], [solve(full, right)], 14)
        skew = ((0.5, 0.25, 0.25), (0.125, 0.0, 0.875), (0.375, 0.5, 0.0))
        self.same([lu_solve_probability_scale(skew, right)], [solve(skew, right)], 13)

    def test_propagated_covariance(self) -> None:
        """``H S H'`` for two rows, in fractions."""
        design = ((1.0, -0.5, 2.0), (0.25, 3.0, 0.0))
        exact = product(product(design, self.definite), transpose(design))
        self.same(sandwich(design, self.definite), exact, 14)

    def test_covariance_factors(self) -> None:
        """Determinants in fractions, and the factor that the product came from."""
        full = [
            [float(v) for v in row]
            for row in product(self.lower, transpose(self.lower))
        ]
        dense = DenseCovariance(full)
        exact = math.log(determinant(full))
        self.assertAlmostEqual(dense.log_det(), exact, places=14)
        vector = (1.0, 2.0, -1.0)
        self.same(
            [dense.unwhiten(vector)],
            [[row[0] for row in product(self.lower, [[v] for v in vector])]],
            14,
        )
        small = ((2.0, 0.5), (0.5, 1.0))
        blocks = BlockDiagonalCovariance(
            (dense, DiagonalCovariance((4.0, 0.25)), DenseCovariance(small))
        )
        whole = exact + math.log(determinant(small))
        self.assertAlmostEqual(blocks.log_det(), whole, places=13)

    def test_hessian_vector_product_by_hand(self) -> None:
        """``f = x^2 y + y^3`` has the second derivatives ``2y, 2x, 6y``."""
        found = hessian_vector_product(
            lambda v: v[0] * v[0] * v[1] + v[1] * v[1] * v[1], (1.5, -2.0), (0.5, 3.0)
        )
        self.assertAlmostEqual(found[0], -4.0 * 0.5 + 3.0 * 3.0, places=14)
        self.assertAlmostEqual(found[1], 3.0 * 0.5 - 12.0 * 3.0, places=13)


class TransformTests(unittest.TestCase):
    """Fourier transforms of real records."""

    def test_real_transform_by_its_defining_sum(self) -> None:
        """Even and odd lengths, and the way back from half of the spectrum."""
        rng = random.Random(2)
        for n in (1, 2, 5, 8, 12, 15):
            data = [rng.gauss(0.0, 1.0) for _ in range(n)]
            whole = [
                sum(
                    x * cmath.exp(-2j * math.pi * ((j * k) % n) / n)
                    for j, x in enumerate(data)
                )
                for k in range(n)
            ]
            found = rfft(data)
            self.assertEqual(len(found), n // 2 + 1)
            for value, exact in zip(found, whole, strict=False):
                self.assertLess(abs(value - exact), 1e-13)
            half = whole[: n // 2 + 1]
            half[0] = complex(half[0].real)
            if n % 2 == 0:
                half[-1] = complex(half[-1].real)
            for value, x in zip(irfft(half, n), data, strict=True):
                self.assertAlmostEqual(value, x, places=13)
            for value, x in zip(idft(whole), data, strict=True):
                self.assertLess(abs(value - x), 1e-13)


class QuantileTests(unittest.TestCase):
    """Quantiles and hazards."""

    def test_quantiles_in_closed_form(self) -> None:
        """Weibull, uniform and log-normal laws at probabilities of known points."""
        law = Weibull(1.7, 3.0)
        for p in (1e-9, 0.2, 0.95):
            self.assertAlmostEqual(
                law.quantile(p) / (3.0 * (-math.log1p(-p)) ** (1.0 / 1.7)),
                1.0,
                places=13,
            )
        flat = Uniform(-2.0, 6.0)
        self.assertEqual(flat.quantile(0.25), 0.0)
        self.assertEqual(flat.isf(0.25), 4.0)
        # The normal law puts PHI_1 below 1 and PHI_MINUS_2 below -2.
        logs = LogNormal(0.3, 0.5)
        self.assertAlmostEqual(logs.quantile(PHI_1), math.exp(0.8), places=13)
        self.assertAlmostEqual(logs.quantile(PHI_MINUS_2), math.exp(-0.7), places=13)

    def test_standard_normal_at_tabled_points(self) -> None:
        """The distribution function at 1 and -2, and its inverse there."""
        self.assertAlmostEqual(standard_normal_cdf(1.0), PHI_1, places=15)
        self.assertAlmostEqual(standard_normal_cdf(-2.0), PHI_MINUS_2, places=15)
        self.assertAlmostEqual(standard_normal_quantile(PHI_1), 1.0, places=13)
        self.assertAlmostEqual(standard_normal_quantile(PHI_MINUS_2), -2.0, places=13)

    def test_student_quantiles_of_one_two_and_four_degrees(self) -> None:
        """Closed forms of the quantile for one, two and four degrees of freedom."""
        for p in (0.6, 0.9, 0.975, 0.02):
            one = math.tan(math.pi * (p - 0.5))
            a = 4.0 * p * (1.0 - p)
            two = (2.0 * p - 1.0) * math.sqrt(2.0 / a)
            q = math.cos(math.acos(math.sqrt(a)) / 3.0) / math.sqrt(a)
            four = math.copysign(2.0 * math.sqrt(q - 1.0), p - 0.5)
            for dof, exact in ((1.0, one), (2.0, two), (4.0, four)):
                self.assertAlmostEqual(
                    student_t_quantile(p, dof) / exact, 1.0, places=11
                )

    def test_discrete_quantiles_by_exact_sums(self) -> None:
        """The smallest count whose sum of exact probabilities reaches the level."""
        share = Fraction(3, 10)
        rate = Fraction(7, 2)

        def smallest(
            pmf: Callable[[int], Fraction], level: float, scale: float = 1.0
        ) -> int:
            total, k = Fraction(0), 0
            while True:
                total += pmf(k)
                if float(total) * scale >= level:
                    return k
                k += 1

        for level in (0.05, 0.5, 0.9, 0.999):
            self.assertEqual(
                Geometric(float(share)).quantile(level),
                smallest(lambda k: share * (1 - share) ** k, level),
            )
            self.assertEqual(
                NegativeBinomial(4, float(share)).quantile(level),
                smallest(
                    lambda k: math.comb(k + 3, k) * share**4 * (1 - share) ** k, level
                ),
            )
            self.assertEqual(
                Poisson(float(rate)).quantile(level),
                smallest(lambda k: rate**k / math.factorial(k), level, math.exp(-3.5)),
            )

    def test_hazard_is_density_over_survival(self) -> None:
        """For the generalized Pareto law with a finite and with no upper end."""
        for shape in (0.4, -0.3):
            law = GeneralizedPareto(1.0, 2.0, shape)
            for x in (1.2, 3.0, 6.0):
                base = 1.0 + shape * (x - 1.0) / 2.0
                density = base ** (-1.0 / shape - 1.0) / 2.0
                self.assertAlmostEqual(
                    law.hazard(x), density / base ** (-1.0 / shape), places=14
                )


class DensityTests(unittest.TestCase):
    """Densities of matrices and vectors of order two."""

    scale = ((2.0, 0.6), (0.6, 1.0))
    point = ((1.5, -0.2), (-0.2, 0.8))

    def trace(self, a: Matrix, b: Matrix) -> float:
        """Return the trace of ``a`` times the inverse of ``b`` for order two."""
        det = float(determinant(b))
        inverse = ((b[1][1] / det, -b[0][1] / det), (-b[1][0] / det, b[0][0] / det))
        return math.fsum(a[i][j] * inverse[j][i] for i in range(2) for j in range(2))

    def gamma2(self, x: float) -> float:
        """Return the gamma function of two dimensions."""
        return math.sqrt(math.pi) * math.gamma(x) * math.gamma(x - 0.5)

    def normal(self, x: Sequence[float], mean: Sequence[float], v: Matrix) -> float:
        """Return the bivariate normal density."""
        d = [a - b for a, b in zip(x, mean, strict=True)]
        det = float(determinant(v))
        q = (
            v[1][1] * d[0] ** 2 - 2.0 * v[0][1] * d[0] * d[1] + v[0][0] * d[1] ** 2
        ) / det
        return math.exp(-0.5 * q) / (2.0 * math.pi * math.sqrt(det))

    def test_wishart_and_its_inverse(self) -> None:
        """Both densities written out for 5.5 degrees of freedom."""
        n = 5.5
        v, x = float(determinant(self.scale)), float(determinant(self.point))
        exact = x ** (0.5 * (n - 3.0)) * math.exp(
            -0.5 * self.trace(self.point, self.scale)
        )
        exact /= 2.0**n * v ** (0.5 * n) * self.gamma2(0.5 * n)
        found = Wishart(self.scale, n).log_pdf(self.point)
        self.assertAlmostEqual(found, math.log(exact), places=13)
        other = v ** (0.5 * n) * x ** (-0.5 * (n + 3.0))
        other *= math.exp(-0.5 * self.trace(self.scale, self.point))
        other /= 2.0**n * self.gamma2(0.5 * n)
        found = InverseWishart(self.scale, n).log_pdf(self.point)
        self.assertAlmostEqual(found, math.log(other), places=13)
        # The joint law: a normal mean whose covariance is the matrix over kappa.
        mean, kappa = (0.4, -1.0), 3.0
        shrunk = [[e / kappa for e in row] for row in self.point]
        joint = other * self.normal(mean, (0.1, -0.5), shrunk)
        found = NormalInverseWishart((0.1, -0.5), kappa, self.scale, n).log_pdf(
            mean, self.point
        )
        self.assertAlmostEqual(found, math.log(joint), places=13)

    def test_bivariate_normal_density(self) -> None:
        """The density with the inverse written out."""
        law = MultivariateNormal((0.1, -0.5), self.scale)
        for x in ((0.0, 0.0), (2.5, -3.0)):
            exact = math.log(self.normal(x, (0.1, -0.5), self.scale))
            self.assertAlmostEqual(law.log_pdf(x), exact, places=13)

    def test_dirichlet_multinomial_as_an_urn(self) -> None:
        """Draws from an urn that gains a ball of the colour drawn, in fractions."""
        weights = (Fraction(1, 2), Fraction(2), Fraction(3, 2))
        law = DirichletMultinomial(4, [float(a) for a in weights])
        for counts in ((1, 2, 1), (0, 4, 0), (2, 0, 2)):
            sequence = [c for c, k in enumerate(counts) for _ in range(k)]
            urn, p = list(weights), Fraction(1)
            for colour in sequence:
                p *= urn[colour] / sum(urn)
                urn[colour] += 1
            orders = math.factorial(4) // math.prod(math.factorial(k) for k in counts)
            self.assertAlmostEqual(law.log_pmf(counts), math.log(orders * p), places=13)


class DrawTests(unittest.TestCase):
    """Random draws against moments known in closed form."""

    def test_beta_draws(self) -> None:
        """Mean 2/5 and variance 1/25 of a beta law, within four standard errors."""
        draws = Beta(2.0, 3.0).sample(20_000, seed=5)
        mean = math.fsum(draws) / len(draws)
        self.assertLess(abs(mean - 0.4), 4.0 * 0.2 / math.sqrt(len(draws)))
        variance = math.fsum((x - 0.4) ** 2 for x in draws) / len(draws)
        self.assertAlmostEqual(variance / 0.04, 1.0, delta=0.04)

    def test_covariance_draws(self) -> None:
        """The mean of an inverse Wishart law is its scale over ``dof - p - 1``."""
        scale = ((2.0, 0.6), (0.6, 1.0))
        draws = InverseWishart(scale, 12.0).sample(6_000, seed=6)
        pairs = NormalInverseWishart((1.0, -2.0), 4.0, scale, 12.0).sample(
            6_000, seed=7
        )
        for i, j in ((0, 0), (0, 1), (1, 1)):
            exact = scale[i][j] / 9.0
            # The variance of an entry (Press, Applied Multivariate Analysis).
            spread = (13.0 * scale[i][j] ** 2 + 9.0 * scale[i][i] * scale[j][j]) / (
                10.0 * 81.0 * 7.0
            )
            error = 4.0 * math.sqrt(spread / 6_000)
            self.assertLess(
                abs(math.fsum(d[i][j] for d in draws) / 6_000 - exact), error
            )
            self.assertLess(
                abs(math.fsum(c[i][j] for _, c in pairs) / 6_000 - exact), error
            )
            # The mean has the covariance E[Sigma] / kappa.
            cross = math.fsum(
                (m[i] - (1.0, -2.0)[i]) * (m[j] - (1.0, -2.0)[j]) for m, _ in pairs
            )
            self.assertAlmostEqual(cross / 6_000, exact / 4.0, delta=0.006)

    def test_normal_inverse_gamma_draws(self) -> None:
        """``E[s^2] = b / (a - 1)`` and ``Cov(beta) = E[s^2] V``."""
        law = NormalInverseGamma((1.0, 2.0), ((0.5, 0.1), (0.1, 0.3)), 6.0, 10.0)
        pairs = law.sample(8_000, seed=8)
        variance = math.fsum(s for _, s in pairs) / len(pairs)
        # The variance of s^2 is b^2 / ((a - 1)^2 (a - 2)).
        self.assertLess(abs(variance - 2.0), 4.0 * math.sqrt(1.0 / 8_000))
        cross = math.fsum((b[0] - 1.0) * (b[1] - 2.0) for b, _ in pairs) / len(pairs)
        self.assertAlmostEqual(cross, 0.2, delta=0.04)


class SampleTests(unittest.TestCase):
    """Sums over samples and tables."""

    data = (1.5, -2.25, 4.0, 0.5, 3.0, -1.0)

    def test_running_moments_with_fractions(self) -> None:
        """Mean and central sums after each value, in exact fractions."""
        running = RunningMoments()
        for count, value in enumerate(self.data, start=1):
            running.push(value)
            seen = [Fraction(x) for x in self.data[:count]]
            mean = sum(seen, Fraction(0)) / count
            second = sum(((x - mean) ** 2 for x in seen), Fraction(0))
            self.assertAlmostEqual(running.mean, float(mean), places=14)
            if count > 1:
                self.assertAlmostEqual(
                    running.variance(ddof=1), float(second / (count - 1)), places=13
                )

    def test_expectation_over_a_die(self) -> None:
        """A loaded die: the sum of weights times values in fractions."""
        weights = {k: Fraction(k, 21) for k in range(1, 7)}
        law = FiniteProbabilityMeasure(
            FiniteSampleSpace(tuple(weights)), {k: float(w) for k, w in weights.items()}
        )
        exact = sum((w * k * k for k, w in weights.items()), Fraction(0))
        self.assertAlmostEqual(
            law.expectation(lambda k: float(k * k)), float(exact), places=13
        )

    def test_rank_correlation_by_hand(self) -> None:
        """Five pairs without ties: ``1 - 6 sum d^2 / (n (n^2 - 1))``, and a tie."""
        first, second = (1.0, 5.0, 2.0, 8.0, 3.0), (2.0, 7.0, 9.0, 8.0, 1.0)
        # The ranks are 1 4 2 5 3 and 2 3 5 4 1, so the sum of squares is 16.
        self.assertAlmostEqual(
            spearman_correlation(first, second), 1.0 - 96.0 / 120.0, places=15
        )
        # Ranks 1.5 1.5 3 and 1 2 3: covariance 1.5, variances 1.5 and 2.
        self.assertAlmostEqual(
            spearman_correlation((1.0, 1.0, 2.0), (1.0, 2.0, 3.0)),
            1.5 / math.sqrt(3.0),
            places=15,
        )

    def test_mutual_information_of_a_noisy_channel(self) -> None:
        """A fair bit flipped with probability 1/4 loses the entropy of the flip."""
        joint = ((0.375, 0.125), (0.125, 0.375))
        entropy = -0.25 * math.log2(0.25) - 0.75 * math.log2(0.75)
        self.assertAlmostEqual(
            mutual_information(joint, unit="bits"), 1.0 - entropy, places=14
        )

    def test_digest_and_canonical_text(self) -> None:
        """The digest of the standard library, and its JSON with sorted keys."""
        for text in ("", "abc", "ölçü"):
            exact = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
            self.assertEqual(sha256_digest(text), exact)
        data = {"b": [1, 2.5, None], "a": {"z": True, "y": "ölçü"}}
        exact = json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        self.assertEqual(canonical_json(data), exact)
        for order in itertools.permutations(data):
            self.assertEqual(canonical_json({k: data[k] for k in order}), exact)


if __name__ == "__main__":
    unittest.main()
