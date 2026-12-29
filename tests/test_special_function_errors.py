"""Errors of the special functions against proved values (ADR-0724).

``tools/special_function_errors.py`` compares the functions with ball arithmetic at a
hundred thousand points each and stores the hardest point of every region with its exact
value. Ball arithmetic is not needed here: the functions are evaluated at the stored
points again, in Python and in compiled code. The identities behind the changed formulas
are checked in rational arithmetic.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
import unittest
from collections.abc import Iterator
from decimal import Context, Decimal, Inexact, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

from uncertis.core import kernels
from uncertis.core.kernels import use_kernels
from uncertis.numerics.special import _double_double as dd
from uncertis.numerics.special import polygamma as psi
from uncertis.stats import distributions as d
from uncertis.stats.distributions import _special as special

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "benchmarks" / "results" / "special_function_errors.json"
MODES = ("off", "on") if kernels.compiled_module("wrap") is not None else ("off",)
UNIT = Fraction(1, 2**53)


def load_tool() -> Any:
    """Import the measuring tool, which needs its library only to measure."""
    path = ROOT / "tools" / "special_function_errors.py"
    spec = importlib.util.spec_from_file_location("special_function_errors", path)
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)
    return tool


TOOL = load_tool()


def units(value: float, exact: Fraction, floor: float = 0.0) -> float:
    """Return a relative error in units of ``2^-53``.

    An entropy or a kurtosis passes through zero. There the error is divided by a floor.
    """
    size = max(abs(exact), Fraction(floor))
    return float(abs(Fraction(value) - exact) / size / UNIT)


class Recorded(unittest.TestCase):
    """The stored campaign, and the functions as they are now."""

    data: dict[str, Any]
    functions: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Read the record and the list of functions."""
        cls.data = json.loads(RECORD.read_text(encoding="utf-8"))
        cls.functions = {f.name: f for f in TOOL.functions()}

    def regions(self) -> Iterator[tuple[Any, dict[str, Any], str, dict[str, Any]]]:
        """Yield every function with each of its regions."""
        for name, found in self.data["functions"].items():
            for region, numbers in found["regions"].items():
                yield self.functions[name], found, region, numbers

    def test_the_campaign_covers_every_function(self) -> None:
        """At least 100,000 points for each, and few of them without a reference."""
        self.assertEqual(set(self.data["functions"]), set(self.functions))
        self.assertGreaterEqual(self.data["points"], 100_000)
        for name, found in self.data["functions"].items():
            numbers = found["regions"].values()
            compared = sum(r["points"] for r in numbers)
            asked = compared + sum(r["without_reference"] for r in numbers)
            self.assertEqual(asked, self.data["points"], name)
            self.assertGreater(compared, 0.8 * asked, name)

    def test_the_recorded_errors_keep_the_limits(self) -> None:
        """No region has a larger error than the page allows."""
        for function, found, region, numbers in self.regions():
            with self.subTest(function=function.name, region=region):
                self.assertEqual(found["floor"], function.floor)
                self.assertEqual(found["plain_limit"], TOOL.finite(function.plain))
                self.assertEqual(found["limit"], TOOL.finite(function.limit))
                self.assertLessEqual(numbers["largest"], function.plain)
                self.assertLessEqual(numbers["largest_conditioned"], function.limit)

    def test_the_hardest_points(self) -> None:
        """The functions as they are now, in Python and in compiled code."""
        seen = 0
        for mode in MODES:
            for function, _, region, numbers in self.regions():
                for key, exact in (("at", "exact"), ("hardest", "exact_there")):
                    if not numbers[key]:
                        continue
                    arguments = [float.fromhex(value) for value in numbers[key]]
                    with (
                        self.subTest(function.name, region=region, mode=mode),
                        use_kernels(mode),
                    ):
                        value = function.value(*arguments)
                        error = units(value, Fraction(numbers[exact]), function.floor)
                        self.assertLessEqual(error, function.plain)
                        if key == "hardest":
                            size = 1.0 + numbers["condition"]
                            self.assertLessEqual(error / size, function.limit)
                        seen += 1
        self.assertGreater(seen, 200 * len(MODES))

    def test_the_page_shows_the_record(self) -> None:
        """``--page`` would write the same document."""
        text = TOOL.PAGE.read_text(encoding="utf-8")
        self.assertEqual(TOOL.page(self.data, text), text)


class FormerErrors(unittest.TestCase):
    """Arguments with wrong digits before; the exact values are of ball arithmetic."""

    def test_incomplete_beta(self) -> None:
        """Far tails for large shapes, tiny shapes, and points near the mean."""
        cases = (
            # x, 1 - x, a, b, exact, units allowed
            (
                *(0.8044727338714236, 0.1955272661285764),
                *(12515.867199966047, 1489.3026251720705),
                *("3.275702547474685573837e-180", 100),
            ),
            (0.9999, 0.0001, 9515.0, 0.00347, "8.2913150971612792441e-4", 60),
            (0.5, 0.5, 1e-20, 3.0, "1.0", 1),
        )
        for x, y, a, b, exact, allowed in cases:
            for mode in MODES:
                with self.subTest(a=a, b=b, mode=mode), use_kernels(mode):
                    value = special.regularized_beta_pair(x, y, a, b)
                    self.assertLessEqual(units(value, Fraction(exact)), allowed)

    def test_the_context_of_decimals_changes_nothing(self) -> None:
        """A probability does not depend on the precision that the caller works with."""
        expected = Fraction("0.02181821752555739155906")
        before = dict(dd._log_table)
        try:
            for precision in (3, 6, 28):
                dd._log_table.clear()
                dd.half_log_minus_stirling.cache_clear()
                with localcontext(Context(prec=precision, traps=[Inexact])):
                    with use_kernels("off"):
                        value = d.Gamma(30.0, 1.0).cdf(20.0)
                self.assertLess(units(value, expected), 4.0, precision)
        finally:
            dd._log_table.clear()
            dd._log_table.update(before)
            dd.half_log_minus_stirling.cache_clear()


class EvenPart(unittest.TestCase):
    """The continued fraction of the incomplete beta function."""

    @staticmethod
    def original(a: Fraction, b: Fraction, x: Fraction, terms: int) -> Fraction:
        """Return ``1 + d_1/(1 + d_2/(1 + ...))`` of DLMF 8.17.22 with some terms."""
        value = Fraction(1)
        for n in range(terms, 0, -1):
            m = n // 2
            if n % 2:
                part = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            else:
                part = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
            value = 1 + part / value
        return value

    @staticmethod
    def contracted(a: Fraction, b: Fraction, x: Fraction, rows: int) -> Fraction:
        """Return the fraction of the equation EQ-NUM-BETA-004 with some rows."""
        start = 1 + a * (1 - x) - b * x
        value = Fraction(0)
        for m in range(rows, 0, -1):
            odd = a + 2 * m - 1
            lead = (a + m - 1) if m > 1 else Fraction(1)
            numerator = lead * (a + b + m - 1) * m * (b - m) * x * x / (odd * odd)
            row = m + m * (b - m) * x / odd
            row += (a + m) * (start + m * (2 - x)) / (a + 2 * m + 1)
            value = numerator / (row + value)
        return start / (a + 1) + value

    def test_convergents(self) -> None:
        """Every row of the new fraction does the work of two of the original one."""
        stream = random.Random(1)
        for _ in range(40):
            a, b = (Fraction(stream.randint(1, 400), 16) for _ in range(2))
            x = Fraction(stream.randint(1, 63), 64)
            for rows in range(6):
                with self.subTest(a=a, b=b, x=x, rows=rows):
                    self.assertEqual(
                        self.contracted(a, b, x, rows),
                        self.original(a, b, x, 2 * rows + 1),
                    )

    def test_value(self) -> None:
        """The function in doubles has the limit of the convergents."""
        stream = random.Random(2)
        for _ in range(60):
            a, b = (Fraction(stream.randint(1, 800), 16) for _ in range(2))
            x = Fraction(stream.randint(1, 63), 64)
            if not x < (a + 1) / (a + b + 2):
                continue
            exact = 1 / self.original(a, b, x, 120)
            value = special._beta_continued_fraction(
                float(a), float(b), float(x), float(1 - x)
            )
            with self.subTest(a=a, b=b, x=x):
                self.assertLess(units(value, exact), 12.0)

    def test_first_denominator(self) -> None:
        """It is right to about one rounding, also near the mean of large shapes."""
        stream = random.Random(3)
        for _ in range(400):
            a, b = (10.0 ** stream.uniform(-3.0, 9.0) for _ in range(2))
            mean = a / (a + b)
            x = min(1.0, mean * (1.0 + stream.gauss(0.0, 1e-4)))
            y = 1.0 - x
            if x == 0.0 or y == 0.0:
                continue
            small = Fraction(x) if x <= 0.5 else 1 - Fraction(y)
            exact = Fraction(a) + 1 - (Fraction(a) + Fraction(b)) * small
            value = special._beta_first_denominator(a, b, x, y)
            with self.subTest(a=a, b=b, x=x):
                self.assertLessEqual(units(value, exact), 2.0)


class GammaRatios(unittest.TestCase):
    """The logarithms of the gamma function behind the incomplete functions."""

    @staticmethod
    def zeta_minus_one(k: int) -> Fraction:
        """Return ``zeta(k) - 1`` by the formula of Euler and Maclaurin."""
        n = 24
        total = sum((Fraction(1, j**k) for j in range(2, n)), Fraction(0))
        total += Fraction(1, 2 * n**k) + Fraction(1, (k - 1) * n ** (k - 1))
        rising = Fraction(k)
        numbers = (Fraction(1, 6), Fraction(-1, 30), Fraction(1, 42))
        numbers += (Fraction(-1, 30), Fraction(5, 66), Fraction(-691, 2730))
        numbers += (Fraction(7, 6), Fraction(-3617, 510))
        for j, bernoulli in enumerate(numbers, start=1):
            total += bernoulli * rising / (math.factorial(2 * j) * n ** (k + 2 * j - 1))
            rising *= (k + 2 * j - 1) * (k + 2 * j)
        return total

    def test_coefficients(self) -> None:
        """``(-1)^k (zeta(k) - 1) / k``, and their sum gives Euler's constant."""
        sum_of_all = Fraction(0)
        for k in range(2, 90):
            exact = self.zeta_minus_one(k) / k
            sum_of_all += exact
            if k - 2 < len(special._LOG_GAMMA_SERIES):
                value = special._LOG_GAMMA_SERIES[k - 2]
                self.assertEqual(value, float(exact if k % 2 == 0 else -exact), k)
        # The logarithm of the gamma function has a pole at z = -1: the series and
        # log(1 + z) cancel there, which leaves 1 - gamma_E = sum (zeta(k) - 1)/k.
        self.assertLess(units(special._ONE_MINUS_EULER_GAMMA, sum_of_all), 1.0)

    def test_products_around_a_centre(self) -> None:
        """For half integers the ratio of gamma functions is a product."""
        for center in (1e4, 12345.5, 1e6, 1e8):
            for m in (1, 2, 3, 10, 51, 400):
                half = 0.5 * m
                if half**3 > 3.0 * center**2:
                    continue
                start = Fraction(center) - Fraction(half) + Fraction(1, 2)
                product = Fraction(1)
                for j in range(m):
                    product *= (start + j) / Fraction(center)
                with localcontext(Context(prec=60)):
                    ratio = Decimal(product.numerator) / Decimal(product.denominator)
                    exact = Fraction(ratio.ln())
                value = special._log_central_gamma_ratio(center, half)
                with self.subTest(center=center, m=m):
                    if exact == 0:
                        self.assertLess(abs(value), 1e-24)
                    else:
                        self.assertLess(units(value, exact), 12.0)

    def test_scaled_ratio(self) -> None:
        """For ``b = 1`` it is ``log(y a)``, also below the normal range."""
        for a in (1e-10, 0.3, 14.5, 1e5):
            for y in (1e-318, 1e-305, 1e-200, 1e-3, 0.4):
                with localcontext(Context(prec=50)):
                    exact = Fraction((Decimal(a) * Decimal(y)).ln())
                value = special._log_scaled_gamma_ratio(a, 1.0, y)
                with self.subTest(a=a, y=y):
                    self.assertLess(abs(float(Fraction(value) - exact)), 1e-13)


class Digamma(unittest.TestCase):
    """The logarithmic derivatives of the gamma function."""

    def test_sums_of_reciprocals(self) -> None:
        """``psi(n) - psi(1)`` is a harmonic number, and there is a root near 1.46."""
        gamma = Fraction("0.57721566490153286060651209008240243104")
        for n in (1, 2, 3, 7, 40, 200):
            exact = sum((Fraction(1, j) for j in range(1, n)), -gamma)
            self.assertLess(units(psi.digamma(float(n)), exact), 8.0, n)
        root = 1.4616321449683623
        self.assertLess(abs(psi.digamma(root)), 4e-16)
        self.assertLess(psi.digamma(root - 1e-9), 0.0)
        self.assertGreater(psi.digamma(root + 1e-9), 0.0)

    def test_difference_from_the_logarithm(self) -> None:
        """``log x - psi(x)`` keeps its digits where both terms agree to fifteen."""
        for x in (1e3, 1e8, 1e15):
            point = Fraction(x)
            exact = 1 / (2 * point) + 1 / (12 * point**2) - 1 / (120 * point**4)
            self.assertLess(units(psi.log_minus_digamma(x), exact), 3.0, x)


class Tails(unittest.TestCase):
    """Both members of a pair of tails have a small relative error."""

    def test_exact_sums(self) -> None:
        """Binomial tails by rational sums, as long as they are normal doubles."""
        for n, p, step in ((60, Fraction(3, 8), 1), (400, Fraction(31, 32), 7)):
            law = d.Binomial(n, float(p))
            lower = Fraction(0)
            for k in range(n):
                lower += math.comb(n, k) * p**k * (1 - p) ** (n - k)
                if k % step or not 1e-300 < lower < 1 - Fraction(1, 10**300):
                    continue
                for mode in MODES:
                    with self.subTest(law=law, k=k, mode=mode), use_kernels(mode):
                        self.assertLess(units(law.cdf(k), lower), 60.0)
                        self.assertLess(units(law.sf(k), 1 - lower), 60.0)


if __name__ == "__main__":
    unittest.main()
