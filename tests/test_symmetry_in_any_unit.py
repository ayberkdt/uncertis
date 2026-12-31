"""One check of symmetry, which gives the same answer in every unit (ADR-0760).

Before, 25 functions compared the difference of two entries with ``1e-12`` or with
``1e-12`` of the larger one of the entry and one. A covariance in square nanometres,
written in square metres, passed with any entries.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable
from typing import Any

from uncertis.core._checks import is_symmetric
from uncertis.engineering.cost import method_of_moments_total
from uncertis.measurement.calibration.calibration import inverse_prediction
from uncertis.measurement.calibration.calibration_nonlinear import gls_line
from uncertis.measurement.comparison.proficiency import mcdonald_omega
from uncertis.measurement.data.quality import check_covariance
from uncertis.measurement.estimation.consistency import eliminate_nuisance
from uncertis.measurement.estimation.fusion import fuse_independent
from uncertis.measurement.inference.imputation_vector import rubin_pool_vector
from uncertis.measurement.inference.structured_covariance import BlockDiagonalMatrix
from uncertis.measurement.signal.instruments import affine_observation_covariance
from uncertis.numerics.sets import Ellipsoid
from uncertis.stats.information import gaussian_wasserstein
from uncertis.stats.multivariate import MultivariateNormal
from uncertis.uq import matrix_definiteness
from uncertis.uq.validation import mahalanobis_metric

GOOD = ((4.0, 1.0), (1.0, 9.0))
#: One of the two covariances has a wrong digit.
WRONG = ((4.0, 1.0), (1.5, 9.0))
SCALES = (1.0, 1e-18, 1e-100, 1e100)
UNIT = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def scaled(rows: Any, factor: float) -> tuple[tuple[float, ...], ...]:
    """Return a matrix times a number."""
    return tuple(tuple(factor * v for v in row) for row in rows)


class Check(unittest.TestCase):
    """The function itself."""

    def test_other_units(self) -> None:
        """A change of the units of the rows does not change the answer."""
        r = random.Random(4)
        for _ in range(200):
            n = r.randint(2, 5)
            half = [[r.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
            rows = [
                [math.fsum(a * b for a, b in zip(u, v, strict=True)) for v in half]
                for u in half
            ]
            units = [2.0 ** r.randint(-60, 60) for _ in range(n)]
            i, j = r.sample(range(n), 2)
            for change, answer in ((0.0, True), (1e-12, True), (1e-6, False)):
                rows[i][j] = rows[j][i] + change * math.sqrt(rows[i][i] * rows[j][j])
                other = [
                    [v * a * b for v, b in zip(row, units, strict=True)]
                    for row, a in zip(rows, units, strict=True)
                ]
                self.assertIs(is_symmetric(rows), answer)
                self.assertIs(is_symmetric(other), answer)

    def test_without_a_diagonal(self) -> None:
        """Entries beside zeros on the diagonal are compared with each other."""
        self.assertTrue(is_symmetric(((0.0, 2.0), (2.0, 0.0))))
        self.assertTrue(is_symmetric(((0.0, 2.0), (2.0 + 1e-10, 0.0))))
        self.assertFalse(is_symmetric(((0.0, 2.0), (-2.0, 0.0))))
        self.assertTrue(is_symmetric(((0.0, 0.0), (0.0, 0.0))))
        self.assertTrue(is_symmetric(()))

    def test_no_number(self) -> None:
        """A missing entry is not equal to anything."""
        self.assertFalse(is_symmetric(((1.0, math.nan), (math.nan, 1.0))))


class Functions(unittest.TestCase):
    """Functions with a covariance in small and in large units."""

    def check(self, call: Callable[[Any], Any], scales: Any = SCALES) -> None:
        """Refuse the wrong matrix in every unit and take the right one."""
        for scale in scales:
            with self.subTest(scale=scale):
                call(scaled(GOOD, scale))
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    call(scaled(WRONG, scale))

    def test_laws(self) -> None:
        """A normal law and the distance of two of them."""
        self.check(lambda c: MultivariateNormal((0.0, 0.0), c))
        self.check(lambda c: gaussian_wasserstein((0.0, 0.0), c, (0.0, 0.0), c))

    def test_uncertainty(self) -> None:
        """The class of a covariance, and a distance from observations."""
        self.check(matrix_definiteness)
        self.check(lambda c: mahalanobis_metric((1.0, 2.0), (0.0, 0.0), c))
        self.check(lambda c: rubin_pool_vector(((1.0, 2.0), (1.5, 2.5)), (c, c)))
        self.check(lambda c: BlockDiagonalMatrix((c,)))

    def test_calibration(self) -> None:
        """Lines through correlated points, and what is read from them."""
        points = ((1.0, 2.0, 4.0), (1.0, 2.0, 3.0))

        def with_a_third(c: Any) -> Any:
            return ((*c[0], 0.0), (*c[1], 0.0), (0.0, 0.0, c[0][0]))

        self.check(lambda c: gls_line(*points, with_a_third(c)), (1.0, 1e-18))
        self.check(
            lambda c: inverse_prediction(2.0, 1.0, c, 5.0, 0.0),
            (1.0, 1e-18),
        )

    def test_a_scale_of_several_items(self) -> None:
        """Errors of items that belong together."""
        self.check(
            lambda c: mcdonald_omega(
                (1.0, 1.0), uniquenesses=(1.0, 1.0), error_covariances=c
            ),
            (1.0, 1e-18),
        )

    def test_a_small_entry_beside_a_large_one(self) -> None:
        """A position in millimetres beside a velocity in metres per second."""
        good = ((1e12, 1.0), (1.0, 1.0))
        wrong = ((1e12, 1.0), (0.0, 1.0))
        for call in (
            lambda c: MultivariateNormal((0.0, 0.0), c),
            lambda c: fuse_independent(((1.0, 2.0), (1.0, 2.0)), (c, c)),
            lambda c: Ellipsoid((0.0, 0.0), c),
            lambda c: affine_observation_covariance((1.0, 1.0), c, 0.0, (1.0, 1.0)),
            lambda c: eliminate_nuisance(c, (0,)),
            check_covariance,
        ):
            call(good)
            with self.assertRaisesRegex(ValueError, "symmetric"):
                call(wrong)

    def test_no_covariance(self) -> None:
        """Symmetric matrices that no costs and no laws can have, in small units."""
        rows = ((1.0, -0.9, -0.9), (-0.9, 1.0, -0.9), (-0.9, -0.9, 1.0))
        for scale in SCALES[:2]:
            with self.assertRaisesRegex(ValueError, "semi-definite"):
                method_of_moments_total((0.0,) * 3, (scale,) * 3, rows)
            with self.assertRaisesRegex(ValueError, "semidefinite"):
                gaussian_wasserstein((0.0,) * 3, scaled(rows, scale), (0.0,) * 3, UNIT)


if __name__ == "__main__":
    unittest.main()
