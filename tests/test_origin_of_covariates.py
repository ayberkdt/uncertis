"""Slopes and their errors do not depend on the origin of a covariate.

A regression on the calendar year is a regression on the years since the first one, with
another intercept. Slope, standard error and p-value have to be the same. The reference
of every function is its own answer for a covariate around zero, and the intercept is
compared by hand: ``b_0 + c b_1`` is the value at the origin ``c``.
"""

from __future__ import annotations

import math
import random
import unittest
import warnings
from collections.abc import Callable
from typing import Any

from uncertis.numerics.linalg import sandwich
from uncertis.stats import inference
from uncertis.stats.inference import survival
from uncertis.stats.inference._design_basis import DesignBasis

N = 96
_LAW = random.Random(4)
GROUPS = [i % 8 for i in range(N)]
# Years around zero, with some months.
YEARS = [float(i // 8) - 5.5 + 0.3 * math.sin(i) for i in range(N)]
TREND = [
    -0.3 + 0.15 * y + 0.4 * math.sin(2.0 * g)
    for y, g in zip(YEARS, GROUPS, strict=True)
]


def _count(mean: float) -> int:
    """Return a number with the law of Poisson, by adding its probabilities."""
    level, k, part = _LAW.random(), 0, math.exp(-mean)
    total = part
    while level > total and k < 200:
        k += 1
        part *= mean / k
        total += part
    return k


HITS = [int(_LAW.random() < 1.0 / (1.0 + math.exp(-e))) for e in TREND]
COUNTS = [0 if _LAW.random() < 0.25 else _count(math.exp(0.9 + 0.5 * e)) for e in TREND]
READINGS = [e + _LAW.gauss(0.0, 1.0) for e in TREND]
LEVELS = [(r > -0.6) + (r > 0.7) for r in READINGS]
LIVES = survival.SurvivalData(
    [math.exp(0.2 * e) * (-math.log(_LAW.random())) ** 0.6 for e in TREND],
    [_LAW.random() < 0.85 for _ in TREND],
)

Rows = list[tuple[float, ...]]


def _line(fit: Any, part: str = "") -> tuple[float, ...]:
    """Return slope, its error, the value at the origin and its error."""
    b = getattr(fit, f"{part}coefficients")[:2]
    errors = getattr(fit, f"{part}standard_errors")[:2]
    return (b[1], errors[1], b[0], errors[0])


FITS: dict[str, Callable[[Rows], tuple[float, ...]]] = {
    "generalized mixed model": lambda rows: _line(
        inference.fit_generalized_linear_mixed_model(
            rows, HITS, [inference.random_effect(GROUPS)]
        )
    ),
    "zero-inflated counts": lambda rows: _line(
        inference.fit_zero_inflated(rows, COUNTS), "count_"
    ),
    "zero-inflated, both parts": lambda rows: _line(
        inference.fit_zero_inflated(rows, COUNTS, zero_design=rows), "count_"
    ),
    "hurdle": lambda rows: _line(inference.fit_hurdle(rows, COUNTS), "count_"),
    "robust line": lambda rows: _line(
        inference.fit_robust_linear_model(rows, READINGS)
    ),
    "survival": lambda rows: _line(
        survival.fit_parametric_survival(LIVES, covariates=[row[1:] for row in rows])
    ),
    "logistic": lambda rows: _line(inference.fit_glm(rows, HITS, family="binomial")),
    "counts": lambda rows: _line(inference.fit_poisson_regression(rows, COUNTS)),
}


class OriginOfACovariateTests(unittest.TestCase):
    """The same trend with years since the first one and since the birth of Christ."""

    def test_slopes_and_their_errors(self) -> None:
        """Calendar years, ordinal days and an origin a hundred thousand spans away."""
        for name, fit in FITS.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exact = fit([(1.0, y) for y in YEARS])
            for origin in (2020.0, 737_000.0):
                with self.subTest(fit=name, origin=origin):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        found = fit([(1.0, origin + y) for y in YEARS])
                    for a, b in zip(found[:2], exact[:2], strict=True):
                        self.assertAlmostEqual(a / b, 1.0, delta=2e-5)
                    # The intercept belongs to the year zero: b_0 = f(c) - c b_1.
                    start = exact[2] - origin * exact[0]
                    self.assertAlmostEqual(found[2] / start, 1.0, delta=2e-5)
                    self.assertAlmostEqual(
                        found[3] / (origin * exact[1]), 1.0, delta=0.05
                    )

    def test_degrees_of_freedom_of_a_mixed_model(self) -> None:
        """The degrees of freedom follow from derivatives of a covariance."""
        found = []
        for origin in (0.0, 2020.0, 737_000.0):
            fit = inference.fit_linear_mixed_model(
                [(1.0, origin + y) for y in YEARS],
                READINGS,
                [inference.random_effect(GROUPS)],
            )
            found.append((fit.degrees_of_freedom[1], fit.p_values[1]))
        for (freedom, p), limit in zip(found[1:], (1e-6, 1e-3), strict=True):
            self.assertAlmostEqual(freedom / found[0][0], 1.0, delta=limit)
            self.assertAlmostEqual(p / found[0][1], 1.0, delta=limit)

    def test_covariances_between_all_parts(self) -> None:
        """Moving both origins of a zero-inflated model moves its whole covariance."""
        near = [(1.0, y) for y in YEARS]
        fit = inference.fit_zero_inflated(near, COUNTS, zero_design=near)
        far = [(1.0, 2020.0 + y) for y in YEARS]
        moved = inference.fit_zero_inflated(far, COUNTS, zero_design=far)
        size = len(fit.covariance)
        back = [[float(i == j) for j in range(size)] for i in range(size)]
        back[0][1] = back[2][3] = -2020.0
        wanted = sandwich(tuple(map(tuple, back)), fit.covariance)
        for i in range(size):
            for j in range(size):
                unit = math.sqrt(wanted[i][i] * wanted[j][j])
                self.assertAlmostEqual(
                    moved.covariance[i][j] / unit, wanted[i][j] / unit, delta=1e-5
                )


class DesignBasisTests(unittest.TestCase):
    """The way into orthogonal columns and back."""

    def test_the_columns_and_the_way_back(self) -> None:
        """``X = Z R``, ``Z'Z = n I``, and both directions are inverse."""
        design = tuple((1.0, 2020.0 + y, y * y) for y in YEARS)
        basis = DesignBasis.of(design)
        for i in range(3):
            for j in range(3):
                total = math.fsum(row[i] * row[j] for row in basis.rows) / N
                self.assertAlmostEqual(total, float(i == j), delta=1e-12)
        beta = (3.0, -0.25, 0.5)
        inner = basis.inner(beta)
        for row, orthogonal in zip(design, basis.rows, strict=True):
            self.assertAlmostEqual(
                math.fsum(a * b for a, b in zip(row, beta, strict=True)),
                math.fsum(a * b for a, b in zip(orthogonal, inner, strict=True)),
                delta=1e-9,
            )
        for a, b in zip(basis.outer(inner), beta, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-8)

    def test_several_designs_and_other_parameters(self) -> None:
        """The blocks stand one after the other, and other parameters stay."""
        one = DesignBasis.of(tuple((1.0, y) for y in YEARS))
        two = DesignBasis.of(tuple((2.0,) for _ in YEARS))
        whole = DesignBasis.joined([one, two], 1)
        values = (0.5, -2.0, 7.0, 0.3)
        self.assertEqual(
            whole.inner(values), (*one.inner(values[:2]), *two.inner(values[2:3]), 0.3)
        )
        self.assertEqual(whole.outer(values)[3], 0.3)

    def test_dependent_columns_stay_as_they_are(self) -> None:
        """Without full rank there is no way back, and the fit has to refuse."""
        design = tuple((1.0, y, 1.0 + 2.0 * y) for y in YEARS)
        basis = DesignBasis.of(design)
        self.assertEqual(basis.rows, design)
        self.assertEqual(basis.outer((1.0, 2.0, 3.0)), (1.0, 2.0, 3.0))
        with self.assertRaises((ArithmeticError, ValueError)):
            inference.fit_zero_inflated(design, COUNTS)


if __name__ == "__main__":
    unittest.main()
