"""Faster paths return the bits of the plain definition (ADR-0699).

Every reference below is the definition written out: one rounded product per term and
one sum by ``math.fsum``, the full test for a dip, the formula in a loop.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import partial
from operator import mul
from typing import Any

from uncertis.core._elementwise import _LONGEST, Elementwise
from uncertis.core.validation import coerce_finite_sample, require_finite_real
from uncertis.engineering.reliability.population_posterior import (
    GaussianProcessPopulationPosterior,
)
from uncertis.inverse.assimilation.enkf import Ensemble
from uncertis.inverse.assimilation.square_root import etkf_analysis
from uncertis.inverse.filtering import kalman
from uncertis.numerics import admath
from uncertis.numerics.autodiff.forward import Dual
from uncertis.numerics.linalg import dense
from uncertis.numerics.ode import fixed_step
from uncertis.numerics.ode.fixed_step import UnresolvedEventError, integrate_to_event
from uncertis.stats.distributions.constraints import RealIntervalConstraint
from uncertis.uq.surrogates.gaussian_process import (
    KERNELS,
    fit_gaussian_process,
    kernel_value,
)

Rows = tuple[tuple[float, ...], ...]


def rows(stream: random.Random, m: int, n: int, spread: int = 0) -> Rows:
    """Return a random matrix; ``spread`` widens the range of the exponents."""
    return tuple(
        tuple(
            stream.gauss(0.0, 1.0) * 10.0 ** stream.randint(-spread, spread)
            for _ in range(n)
        )
        for _ in range(m)
    )


def bits(value: Any) -> Any:
    """Return a nested result with every number in hexadecimal notation."""
    if isinstance(value, float):
        return "nan" if value != value else value.hex()
    return tuple(bits(v) for v in value)


def result(call: Callable[[], Any]) -> Any:
    """Return the bits of a result, or the error with its text."""
    try:
        return bits(call())
    except (ArithmeticError, ValueError, TypeError) as error:
        return type(error), str(error)


class Products(unittest.TestCase):
    """Matrix products against one inner product per entry."""

    def test_same_bits_for_all_shapes(self) -> None:
        """Ordinary numbers, and exponents that differ by up to 300 decades."""
        stream = random.Random(1)
        for _ in range(300):
            m, k, n = (stream.randint(1, 7) for _ in range(3))
            spread = stream.choice((0, 0, 3, 150))
            a, b = rows(stream, m, k, spread), rows(stream, k, n, spread)
            x = rows(stream, 1, k, spread)[0]
            columns = list(zip(*b, strict=True))
            self.assertEqual(
                result(lambda a=a, b=b: dense.matmul(a, b)),
                result(
                    lambda a=a, c=columns: [[dense.dot(r, q) for q in c] for r in a]
                ),
            )
            self.assertEqual(
                result(lambda a=a, x=x: dense.matvec(a, x)),
                result(lambda a=a, x=x: [dense.dot(r, x) for r in a]),
            )

    def test_products_beyond_the_range(self) -> None:
        """One entry overflows on the way; it and its neighbours are right."""
        a = ((1e200, 1e200, 1.0), (1.0, 2.0, 3.0))
        b = ((1e200, 1.0), (-1e200, 1.0), (5.0, 1.0))
        self.assertEqual(dense.matmul(a, b), ((5.0, 2e200), (15.0 - 1e200, 6.0)))
        self.assertEqual(dense.matvec(a, (1e200, -1e200, 5.0))[0], 5.0)
        self.assertEqual(dense.matvec(((1e200,),), (1e200,)), (math.inf,))

    def test_infinities_and_missing_numbers_pass_through(self) -> None:
        """They follow the rules of ``dot`` and do not spoil other rows."""
        a = ((math.inf, 1.0), (math.nan, 1.0), (2.0, 3.0))
        self.assertEqual(
            bits(dense.matvec(a, (1.0, 1.0))), bits((math.inf, math.nan, 5.0))
        )

    def test_rows_of_other_lengths_are_refused(self) -> None:
        """Also if only a later row is too short."""
        with self.assertRaisesRegex(ValueError, "equal length"):
            dense.matvec(((1.0, 2.0), (1.0,)), (1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "equal length"):
            dense.matmul(((1.0, 2.0), (1.0,)), ((1.0,), (1.0,)))
        with self.assertRaisesRegex(ValueError, "inner matrix"):
            dense.matmul(((1.0,), (1.0,)), ((1.0,), (1.0,)))

    def test_exact_numbers_are_accepted(self) -> None:
        """Integers and fractions become floats, as in ``dot``."""
        third = Fraction(1, 3)
        self.assertEqual(dense.matmul(((1, third),), ((3,), (3,))), ((4.0,),))

    def test_sandwich_and_inverse_are_symmetric(self) -> None:
        """Mean of the two halves, in every bit."""
        stream = random.Random(2)
        for n in range(1, 8):
            b = rows(stream, n, n)
            s = dense.add(dense.matmul(b, dense.transpose(b)), dense.identity(n))
            h = rows(stream, 3, n)
            whole = dense.matmul(dense.matmul(h, s), dense.transpose(h))
            expected = [
                [0.5 * (whole[i][j] + whole[j][i]) for j in range(3)] for i in range(3)
            ]
            self.assertEqual(bits(dense.sandwich(h, s)), bits(expected))
            inverse = dense.inverse_spd(s)
            self.assertEqual(inverse, dense.transpose(inverse))
            lower = dense.cholesky(s)
            columns = [
                dense.cholesky_solve(lower, tuple(float(i == j) for i in range(n)))
                for j in range(n)
            ]
            self.assertEqual(
                bits(inverse),
                bits(
                    [
                        [0.5 * (columns[j][i] + columns[i][j]) for j in range(n)]
                        for i in range(n)
                    ]
                ),
            )


class Solves(unittest.TestCase):
    """Triangular solves against the definition."""

    @staticmethod
    def backward(upper: Rows, right: Sequence[float]) -> list[float]:
        """Solve from the last row on with one exact sum per row."""
        size = len(right)
        x = [0.0] * size
        for i in range(size - 1, -1, -1):
            total = math.fsum(upper[i][j] * x[j] for j in range(i + 1, size))
            x[i] = (right[i] - total) / upper[i][i]
        return x

    def test_same_bits(self) -> None:
        """Random systems with entries of very different sizes."""
        stream = random.Random(3)
        for _ in range(200):
            n = stream.randint(1, 9)
            full = rows(stream, n, n, stream.choice((0, 4)))
            upper = tuple(
                tuple(v if j >= i else 0.0 for j, v in enumerate(row))
                for i, row in enumerate(full)
            )
            right = rows(stream, 1, n)[0]
            expected = self.backward(upper, right)
            self.assertEqual(bits(dense.solve_upper(upper, right)), bits(expected))
            # The same system in the opposite order is lower triangular.
            lower = tuple(tuple(reversed(row)) for row in reversed(upper))
            found = dense.solve_lower(lower, tuple(reversed(right)))
            self.assertEqual(bits(found), bits(expected[::-1]))

    def test_a_short_row_is_named(self) -> None:
        """The row that lacks entries is in the message."""
        with self.assertRaisesRegex(IndexError, "row 0 has fewer than 2 entries"):
            dense.solve_upper(((1.0,), (0.0, 1.0)), (1.0, 1.0))


class SmallFunctions(unittest.TestCase):
    """Functions whose loops were shortened, against their definitions."""

    def test_the_factor_of_cholesky(self) -> None:
        """Row by row with one exact sum per entry."""
        stream = random.Random(715)
        for _ in range(150):
            n = stream.randint(1, 9)
            root = rows(stream, n, n, stream.choice((0, 2)))
            matrix = dense.matmul(root, dense.transpose(root))
            expected = [[0.0] * n for _ in range(n)]
            wrong = False
            for i in range(n):
                for j in range(i + 1):
                    known = [expected[i][k] * expected[j][k] for k in range(j)]
                    rest = matrix[i][j] - math.fsum(known)
                    if i == j and rest <= 0.0:
                        wrong = True
                        break
                    expected[i][j] = (
                        math.sqrt(rest) if i == j else rest / expected[j][j]
                    )
                if wrong:
                    break
            if wrong:
                with self.assertRaisesRegex(ValueError, "positive definite"):
                    dense.cholesky(matrix)
            else:
                self.assertEqual(bits(dense.cholesky(matrix)), bits(expected))

    def test_identity_and_sums(self) -> None:
        """Every entry from its definition; other shapes are refused."""
        stream = random.Random(716)
        for n in range(1, 8):
            unit = tuple(tuple(float(i == j) for j in range(n)) for i in range(n))
            self.assertEqual(bits(dense.identity(n)), bits(unit))
            a, b = rows(stream, n, 3, 5), rows(stream, n, 3, 5)
            for scale in (1.0, -1.0, 0.3):
                expected = [
                    [x + scale * y for x, y in zip(p, q, strict=True)]
                    for p, q in zip(a, b, strict=True)
                ]
                self.assertEqual(bits(dense.add(a, b, scale=scale)), bits(expected))
            for other in (b[:-1], (*b[:-1], b[-1][:-1]), (*b, b[0])):
                with self.assertRaisesRegex(ValueError, "shapes must agree"):
                    dense.add(a, other)

    def test_exact_numbers_do_not_change_their_result(self) -> None:
        """Integers and fractions become floats in the first step already."""
        found = dense.solve_lower(((2, 0), (1, 4)), (3, 5))
        self.assertEqual((bits(found), type(found[0])), (bits((1.5, 0.875)), float))
        found = dense.solve_upper(((2, 1), (0, 4)), (3, 6))
        self.assertEqual((bits(found), type(found[1])), (bits((0.75, 1.5)), float))
        self.assertEqual(dense.cholesky(((4, 2), (2, 5))), ((2.0, 0.0), (1.0, 2.0)))


class SharedProducts(unittest.TestCase):
    """A product that the filter of Kalman forms once and not twice (ADR-0710)."""

    def test_symmetric_covariances_and_others(self) -> None:
        """One entry that differs from its mirror image in the last digit is enough."""
        stream = random.Random(5)
        for _ in range(200):
            n = stream.randint(1, 6)
            design, root = rows(stream, stream.randint(1, 6), n), rows(stream, n, n)
            covariance = [list(row) for row in dense.sandwich(root, dense.identity(n))]
            if n > 1 and stream.random() < 0.5:
                covariance[0][n - 1] = math.nextafter(covariance[0][n - 1], math.inf)
            table = tuple(map(tuple, covariance))
            spread, cross = kalman._spread(design, table)
            self.assertEqual(bits(spread), bits(dense.sandwich(design, table)))
            self.assertEqual(
                bits(cross), bits(dense.matmul(table, dense.transpose(design)))
            )


class Checks(unittest.TestCase):
    """Whole vectors are checked at once; the offender is still named."""

    def test_the_first_offender_is_named(self) -> None:
        """At every position, for every kind of offender."""
        for size in (1, 3, 8, 20):
            for place in range(size):
                for bad, error in (
                    (math.nan, ValueError),
                    (math.inf, ValueError),
                    ("1", TypeError),
                    (True, TypeError),
                ):
                    values: list[Any] = [0.5] * size
                    values[place] = bad
                    for check in (dense.as_vector, coerce_finite_sample):
                        with self.assertRaisesRegex(error, rf"x\[{place}\]"):
                            check(values, name="x")

    def test_opposite_infinities_and_a_sum_beyond_the_range(self) -> None:
        """A sum that is not finite only means that the values are looked at."""
        with self.assertRaisesRegex(ValueError, r"\[0\]"):
            dense.as_vector([math.inf, -math.inf])
        large = [1.7e308] * 10
        self.assertEqual(dense.as_vector(large), tuple(large))
        self.assertEqual(coerce_finite_sample(large), tuple(large))

    def test_other_real_numbers_become_floats(self) -> None:
        """Integers and fractions, alone or among floats."""
        for values in ([1, 2.0, Fraction(1, 4)], [1.0] * 9 + [2]):
            for check in (dense.as_vector, coerce_finite_sample):
                found = check(iter(values))
                self.assertEqual(found, tuple(map(float, values)))
                self.assertEqual({type(v) for v in found}, {float})

    def test_intervals_with_open_and_closed_ends(self) -> None:
        """Every combination, on both sides of both ends."""
        for low_closed in (False, True):
            for high_closed in (False, True):
                law = RealIntervalConstraint(
                    0.0, 1.0, lower_closed=low_closed, upper_closed=high_closed
                )
                expected = {
                    -1e-9: False,
                    0.0: low_closed,
                    0.5: True,
                    1.0: high_closed,
                    1.0 + 1e-9: False,
                }
                for value, inside in expected.items():
                    self.assertEqual(law.contains(value), inside)
                    if inside:
                        self.assertEqual(law.validate(value, name="p"), value)
                    else:
                        with self.assertRaisesRegex(ValueError, "p lies outside"):
                            law.validate(value, name="p")
        with self.assertRaisesRegex(ValueError, "p must be finite"):
            RealIntervalConstraint().validate(math.nan, name="p")

    def test_parameters_of_every_kind(self) -> None:
        """The quick answer for plain numbers is that of the definition."""

        class Own(float):
            """A float of the user."""

        def by_definition(law: RealIntervalConstraint, value: Any) -> float:
            number = require_finite_real(value, name="p")
            if not law._holds(number):
                raise ValueError(f"p lies outside {law!r}")
            return number

        def answer(call: Callable[[], float]) -> str:
            try:
                found = call()
            except (TypeError, ValueError, OverflowError) as error:
                return f"{type(error).__name__}: {error}"
            return f"{type(found).__name__} {found!r}"

        ends = (None, -1.5, -0.0, 0.0, 2.0)
        values = (
            *(-2.0, -1.5, -0.0, 0.0, 5e-324, 1.0, 2.0, math.nextafter(2.0, 3.0), 1e308),
            *(math.inf, -math.inf, math.nan, 1, True, "1", None, Fraction(1, 2)),
            *(Own(0.5), 10**400),
        )
        checked = 0
        for lower in ends:
            for upper in ends:
                if None not in (lower, upper) and lower >= upper:
                    continue
                for closed in (False, True):
                    law = RealIntervalConstraint(
                        lower, upper, lower_closed=closed, upper_closed=not closed
                    )
                    for value in values:
                        expected = answer(partial(by_definition, law, value))
                        for check in (law.validate, law.validate_parameter):
                            self.assertEqual(
                                answer(partial(check, value, name="p")), expected
                            )
                            checked += 1
        self.assertGreater(checked, 1000)

    def test_a_parameter_with_a_derivative_stays_one(self) -> None:
        """It is checked by its value and returned as it is."""
        law = RealIntervalConstraint(0.0, None, lower_closed=False)
        inside, outside = Dual(1.5, (1.0,)), Dual(0.0, (1.0,))
        self.assertIs(law.validate_parameter(inside, name="p"), inside)
        with self.assertRaisesRegex(ValueError, "p lies outside"):
            law.validate_parameter(outside, name="p")


class Formulas(unittest.TestCase):
    """Formulas written out for a length against the loop."""

    def test_same_bits_for_every_length(self) -> None:
        """Also for names that begin like one another, and beyond the limit."""
        formula = Elementwise(
            "a + aa * (b - 2.0 * ab)", vectors=("a", "aa", "ab"), scalars=("b",)
        )
        stream = random.Random(4)
        for n in (*range(1, 12), _LONGEST, _LONGEST + 1, 100):
            a, c, d = rows(stream, 3, n)
            b = stream.random()
            expected = [x + y * (b - 2.0 * z) for x, y, z in zip(a, c, d, strict=True)]
            self.assertEqual(formula.of(n)(b, a, c, d), expected)
            self.assertIs(formula.of(n), formula.of(n))
        self.assertEqual(formula.of(0)(1.0, [], [], []), [])

    def test_a_vector_of_another_length_is_refused(self) -> None:
        """In the written-out form and in the loop."""
        line = Elementwise("y + h * k", vectors=("y", "k"), scalars=("h",))
        for n in (1, 4, _LONGEST + 1):
            with self.assertRaises(ValueError):
                line.of(n)(1.0, [1.0] * n, [1.0] * (n + 1))
            with self.assertRaises(ValueError):
                line.of(n)(1.0, [1.0] * (n - 1), [1.0] * n)

    def test_components_of_other_types(self) -> None:
        """Fractions stay exact."""
        line = Elementwise("y + h * k", vectors=("y", "k"), scalars=("h",))
        found = line.of(2)(Fraction(1, 3), [1, 2], [3, Fraction(1, 2)])
        self.assertEqual(found, [2, Fraction(13, 6)])


class Covariances(unittest.TestCase):
    """The covariance of two points, and of one point with many."""

    def test_points_of_another_length(self) -> None:
        """The error names the arguments."""
        good, short = (0.1, 0.2), (0.3,)
        for left, right, scales in (
            (good, short, good),
            (short, good, good),
            (good, good, short),
        ):
            with self.assertRaisesRegex(ValueError, "must have the same length"):
                kernel_value("matern32", left, right, scales, 1.0)

    def test_a_population_follows_the_definition(self) -> None:
        """Rows, means and variances, before and after a reading is added."""
        stream = random.Random(6)
        for kernel in KERNELS:
            points = [(stream.gauss(0, 1), stream.gauss(0, 1)) for _ in range(6)]
            process = fit_gaussian_process(
                points,
                [math.sin(a) + b for a, b in points],
                kernel=kernel,
                optimize=False,
                initial_log_parameters=(0.0, 0.0, 0.0),
            )
            places = [(stream.gauss(0, 1), stream.gauss(0, 1)) for _ in range(9)]
            found = GaussianProcessPopulationPosterior(process, places)
            for reading in ((0.3, -0.4), (1.1, 0.2)):
                found.add_training(reading, 0.7)
            for x, row in zip(places, found.v, strict=True):
                expected: list[float] = []
                for line, known in zip(found.lower, found.training, strict=True):
                    size = len(expected)
                    past = math.fsum(map(mul, line, expected))
                    expected.append((found.covariance(x, known) - past) / line[size])
                self.assertEqual(row[:6], expected[:6])
                for a, b in zip(row, expected, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-13)


class Ensembles(unittest.TestCase):
    """Updates of ensembles by products of matrices."""

    def test_states_beyond_the_range(self) -> None:
        """An infinite member is an error, and a large finite one is not."""
        noise = ((0.5,),)

        def update(size: float) -> Any:
            members = Ensemble(((size, 0.1), (-size, 0.2), (0.5 * size, 0.9)))
            return etkf_analysis(members, (0.3,), lambda x: (x[1],), noise)

        for member in update(1e150).ensemble.members:
            self.assertTrue(all(map(math.isfinite, member)))
        with self.assertRaisesRegex(OverflowError, "beyond the range of floats"):
            update(1.7e308)


class DipInsideAStep(unittest.TestCase):
    """The quick decision never contradicts the full test [EQ-NUM-ODE-011]."""

    @staticmethod
    def dips(seen: Sequence[float]) -> bool:
        """Return the full test for values that are all positive."""
        for a, b, c in zip(seen, seen[1:], seen[2:], strict=False):
            curvature = c - 2.0 * b + a
            if curvature > 0.0 and abs((c - a) / (2.0 * curvature)) < 1.0:
                if b - (c - a) ** 2 / (8.0 * curvature) < 0.0:
                    return True
        return False

    def test_the_quick_decision_is_never_wrong(self) -> None:
        """100,000 random sets of five values, most of them close to the limit."""
        stream = random.Random(5)
        limit = fixed_step._FAR_FROM_ZERO
        dips = skipped = 0
        for _ in range(100_000):
            top = 10.0 ** stream.uniform(-3, 3)
            floor = top * stream.choice((0.0, 0.05, 0.1, 0.11, 0.115)) + 1e-300
            seen = [stream.uniform(floor, top) for _ in range(5)]
            if stream.random() < 0.5:
                seen[stream.randrange(5)] = floor
            low = min(seen)
            quick = low > limit * (max(seen) - low)
            dip = self.dips(seen)
            self.assertFalse(quick and dip)
            dips += dip
            skipped += quick
        self.assertGreater(dips, 1000)
        self.assertGreater(skipped, 1000)

    def test_the_bound_is_sharp(self) -> None:
        """Just below an eighth of the spread a dip exists, just above it none."""
        for low, expected in ((0.1249, True), (0.1251, False)):
            self.assertEqual(self.dips((low, low, low + 1.0)), expected)
        self.assertLess(fixed_step._FAR_FROM_ZERO, 0.14)

    def test_a_dip_is_still_refused(self) -> None:
        """Two crossings inside one step, at every offset."""
        for k in range(20):
            centre = 0.405 + 0.01 * k

            def event(t: float, y: Sequence[float], centre: float = centre) -> float:
                return (y[0] - centre) ** 2 - 1e-6

            with self.assertRaises(UnresolvedEventError):
                integrate_to_event(
                    lambda t, y: (1.0,), (0.0,), event, step=0.1, max_steps=20
                )

    def test_large_values_of_an_event_do_not_overflow(self) -> None:
        """Squares of differences are formed only when they are needed."""
        found = integrate_to_event(
            lambda t, y: (1.0,), (0.0,), lambda t, y: 1e160 * (1.05 - y[0]), step=0.1
        )
        self.assertAlmostEqual(found.time, 1.05, places=12)


class PlainNumbers(unittest.TestCase):
    """The functions of ``admath`` are those of ``math`` for floats."""

    def test_same_bits_and_same_errors(self) -> None:
        """All functions of one argument, at special points as well."""
        points = [
            0.0,
            -0.0,
            0.3,
            -0.3,
            1.0,
            -1.0,
            2.5,
            -2.5,
            1e300,
            710.0,
            math.inf,
            -math.inf,
            math.nan,
        ]
        names = "exp expm1 log log1p log2 log10 sqrt sin cos tan asin acos atan"
        names += " sinh cosh tanh erf erfc lgamma"
        for name in names.split():
            for x in points:
                self.assertEqual(
                    result(partial(getattr(admath, name), x)),
                    result(partial(getattr(math, name), x)),
                )
        for x in points:
            self.assertEqual(admath.isfinite(x), math.isfinite(x))
            self.assertEqual(admath.isnan(x), math.isnan(x))
            self.assertEqual(admath.isinf(x), math.isinf(x))


if __name__ == "__main__":
    unittest.main()
