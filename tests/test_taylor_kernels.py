"""Series and Taylor models in compiled code, against exact arithmetic (ADR-0745)."""

from __future__ import annotations

import copy
import math
import pickle
import random
import unittest
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import starmap
from typing import Any

from test_kernel_memory import loses_memory

from uncertis.core import kernels
from uncertis.core.kernels import kernel_report, use_kernels
from uncertis.numerics import admath
from uncertis.numerics.differential_algebra import MonomialBasis, series_variables
from uncertis.numerics.differential_algebra.monomials import monomial_basis
from uncertis.numerics.differential_algebra.series import truncated_product
from uncertis.numerics.verified import (
    Interval,
    TaylorModel,
    taylor_model,
    taylor_model_variables,
    verified_flow_map,
)
from uncertis.numerics.verified._models import (
    Model,
    bound_of_polynomial,
    product_of_models,
    scaled_model,
    shifted_model,
    sum_of_models,
)

HAS_KERNELS = kernels.compiled_module("series") is not None
MODES = ("off", "on") if HAS_KERNELS else ("off",)
KERNELS = "uncertis.numerics.verified._models."
#: Number of variables and order. A basis with more than 4,096 monomials is among them.
SHAPES = ((1, 5), (2, 4), (3, 3), (4, 2), (18, 2), (1, 18), (3, 28))


def random_model(stream: random.Random, basis: MonomialBasis) -> Model:
    """Return a model with short coefficients and a finite rest."""
    chosen = min(basis.size, stream.choice((1, 3, 12, 40)))
    places = tuple(sorted(stream.sample(range(basis.size), chosen)))
    if stream.random() < 0.5:  # The terms that the bound takes together
        places = tuple(range(min(basis.size, chosen)))
    values = tuple([stream.choice((-1.0, 1.0)) * stream.random() for _ in places])
    ends = sorted(stream.gauss(0.0, 0.1) for _ in range(2))
    return places, values, *stream.choice((ends, (0.0, 0.0)))


def random_point(stream: random.Random, count: int) -> tuple[Fraction, ...]:
    """Return a point of the box, often a corner or a place on a side."""
    inner = [Fraction(stream.randint(-64, 64), 64) for _ in range(count)]
    if stream.random() < 0.3:
        return tuple(inner)
    share = stream.random()
    return tuple([x if stream.random() < share else sign(stream) for x in inner])


def sign(stream: random.Random) -> Fraction:
    """Return one or minus one."""
    return Fraction(stream.choice((-1, 1)))


def exact_value(
    positions: Sequence[int],
    values: Sequence[float],
    basis: MonomialBasis,
    point: Sequence[Fraction],
) -> Fraction:
    """Return the value of a polynomial without rounding."""
    total = Fraction(0)
    for position, value in zip(positions, values, strict=True):
        exponents = basis.exponents[position]
        powers = [x**a for x, a in zip(point, exponents, strict=True) if a]
        total += Fraction(value) * math.prod(powers)
    return total


class Enclosures(unittest.TestCase):
    """The bounds of the arithmetic contain the exact results."""

    def holds(
        self,
        model: Model,
        basis: MonomialBasis,
        point: Sequence[Fraction],
        value: Fraction,
    ) -> None:
        """Check that a model encloses a value at a point of the box."""
        positions, values, lo, hi = model
        rest = value - exact_value(positions, values, basis, point)
        self.assertLessEqual(Fraction(lo), rest)
        self.assertGreaterEqual(Fraction(hi), rest)

    def one_pair(self, stream: random.Random) -> None:
        """Compare all operations with two models at some points of the box."""
        basis = monomial_basis(*stream.choice(SHAPES))
        left, right = random_model(stream, basis), random_model(stream, basis)
        lo, hi = sorted(stream.gauss(0.0, 1.0) for _ in range(2))
        lo = stream.choice((lo, lo, hi, 0.0, 1.0))
        hi = max(lo, stream.choice((hi, lo)))
        way = stream.choice((-1.0, 1.0))
        product = product_of_models(left, right, basis)
        total = sum_of_models(left, right, way)
        scaled = scaled_model(left, lo, hi, basis)
        shifted = shifted_model(left, lo, hi, way)
        bounds = bound_of_polynomial(*left[:2], basis)
        for _ in range(4):
            point = random_point(stream, basis.dimension)
            p = exact_value(*left[:2], basis, point)
            q = exact_value(*right[:2], basis, point)
            self.assertLessEqual(Fraction(bounds[0]), p)
            self.assertGreaterEqual(Fraction(bounds[1]), p)
            for one in left[2:]:
                f = p + Fraction(one)
                for two in right[2:]:
                    g = q + Fraction(two)
                    self.holds(product, basis, point, f * g)
                    self.holds(total, basis, point, f + Fraction(way) * g)
                for x in (Fraction(lo), Fraction(hi)):
                    self.holds(scaled, basis, point, f * x)
                    self.holds(shifted, basis, point, f + Fraction(way) * x)

    def test_operations(self) -> None:
        """All operations at 1,200 points, many of them corners of the box."""
        for mode in MODES:
            stream = random.Random(20)
            with use_kernels(mode), self.subTest(mode=mode):
                for _ in range(300):
                    self.one_pair(stream)

    def test_bounds_of_squares_are_sharp(self) -> None:
        """The terms ``a s + b s^2`` of one variable are bounded without a loss."""
        basis = monomial_basis(2, 2)
        cases = (
            (0.5, 1.0, -0.0625, 1.5),  # The vertex lies inside.
            (2.0, 1.0, -1.0, 3.0),  # It is a corner.
            (3.0, 1.0, -2.0, 4.0),  # It lies outside.
            (-0.5, -1.0, -1.5, 0.0625),
        )
        for mode in MODES:
            for a, b, lo, hi in cases:
                with use_kernels(mode), self.subTest(mode=mode, a=a, b=b):
                    for k in (1, 2):  # The place of the variable
                        square = 3 if k == 1 else 5
                        found = bound_of_polynomial((k, square), (a, b), basis)
                        self.assertLessEqual(found[0], lo)
                        self.assertGreaterEqual(found[1], hi)
                        self.assertAlmostEqual(found[0], lo, delta=1e-14)
                        self.assertAlmostEqual(found[1], hi, delta=1e-14)

    def test_an_infinite_rest_stays_infinite(self) -> None:
        """A model that knows nothing gives results that say so."""
        basis = monomial_basis(2, 3)
        nothing = ((0,), (1.0,), -math.inf, math.inf)
        for mode in MODES:
            with use_kernels(mode), self.subTest(mode=mode):
                other = ((0, 1), (2.0, 1.0), 0.0, 0.5)
                results = [
                    product_of_models(nothing, other, basis),
                    sum_of_models(nothing, other, -1.0),
                    scaled_model(nothing, 0.5, 0.75, basis),
                    shifted_model(nothing, 1.0, 2.0, 1.0),
                ]
                for result in results:
                    self.assertEqual(result[2:], (-math.inf, math.inf))


class Tables(unittest.TestCase):
    """The tables of integers that belong to a basis."""

    @unittest.skipUnless(HAS_KERNELS, "there is no compiled module here")
    def test_tables_are_made_when_a_kernel_misses_them(self) -> None:
        """The first product runs in Python, and the others do not."""
        basis = MonomialBasis(2, 4)  # Not the shared one, so nothing is there yet.
        stream = random.Random(3)
        left, right = (random_model(stream, basis) for _ in range(2))
        name = KERNELS + "product_of_models"
        with use_kernels("on"):
            before = kernel_report().calls[name]
            first = product_of_models(left, right, basis)
            between = kernel_report().calls[name]
            second = product_of_models(left, right, basis)
            after = kernel_report().calls[name]
        self.assertEqual(first, second)
        self.assertEqual((between[0] - before[0], between[1] - before[1]), (0, 1))
        self.assertEqual((after[0] - between[0], after[1] - between[1]), (1, 0))

    @unittest.skipUnless(HAS_KERNELS, "there is no compiled module here")
    def test_few_terms_in_a_large_basis(self) -> None:
        """Python multiplies series with few of many monomials."""
        basis = monomial_basis(3, 40)
        self.assertGreater(basis.size, 4096)
        small = ((0, 5), (1.0, 2.0))
        basis.pack(range(60))
        full = (tuple(range(60)), tuple([1.0 + k for k in range(60)]))
        name = "uncertis.numerics.differential_algebra.series.truncated_product"
        with use_kernels("on"):
            before = kernel_report().calls[name]
            few = truncated_product(*small, *small, basis)
            between = kernel_report().calls[name]
            many = truncated_product(*full, *full, basis)
            after = kernel_report().calls[name]
        self.assertEqual(between[0], before[0])
        self.assertEqual(after[0], between[0] + 1)
        with use_kernels("off"):
            self.assertEqual(truncated_product(*small, *small, basis), few)
            self.assertEqual(truncated_product(*full, *full, basis), many)

    @unittest.skipUnless(HAS_KERNELS, "there is no compiled module here")
    def test_large_bases_leave_no_memory_behind(self) -> None:
        """More than 16 variables, or orders above 15, take memory of their own."""
        for shape in ((20, 2), (1, 17)):
            basis = monomial_basis(*shape)
            places = tuple(range(basis.size))
            values = tuple([1.0 / (1.0 + k) for k in places])
            model = (places, values, -0.1, 0.2)

            def work(basis: MonomialBasis = basis, model: Model = model) -> None:
                bound_of_polynomial(*model[:2], basis)
                product_of_models(model, model, basis)
                scaled_model(model, 0.25, 0.5, basis)

            with use_kernels("on"), self.subTest(shape=shape):
                work()  # This one makes the tables.
                self.assertFalse(loses_memory(work, 50))

    def test_kinds(self) -> None:
        """Constants, variables, squares, even monomials and all others."""
        basis = MonomialBasis(2, 4)
        found = dict(zip(basis.exponents, basis.kinds, strict=True))
        self.assertEqual(found[0, 0], 0)
        self.assertEqual((found[1, 0], found[2, 0]), (3, 4))
        self.assertEqual((found[0, 1], found[0, 2]), (5, 6))
        self.assertEqual([found[a] for a in ((4, 0), (2, 2), (0, 4))], [2, 2, 2])
        others = ((1, 1), (3, 0), (1, 2), (1, 3), (3, 1))
        self.assertEqual({found[a] for a in others}, {1})

    def test_copies_share_the_tables(self) -> None:
        """A series is stored without them, and its copy finds the shared ones."""
        x, y, z = series_variables([1.0, 2.0, 0.5], 9)
        value = admath.exp(x * y) / z
        text = pickle.dumps(value * value)
        self.assertLess(len(text), 20 * (value * value).stored_terms + 2_000)
        for other in (pickle.loads(text), copy.deepcopy(value * value)):
            self.assertIs(other.basis, value.basis)
            self.assertTrue(other.same_terms(value * value))
        limited = MonomialBasis(2, 3, max_degrees=(3, 1))
        again = pickle.loads(pickle.dumps(limited))
        self.assertEqual(again, limited)
        self.assertEqual(again.exponents, limited.exponents)
        large = MonomialBasis(2, 330, max_coefficients=60_000)
        self.assertEqual(copy.copy(large), large)

    def test_threads(self) -> None:
        """Several threads that multiply with one new basis get the same bits."""

        def work(basis: MonomialBasis, seed: int) -> list[Any]:
            stream = random.Random(seed)
            models = [random_model(stream, basis) for _ in range(12)]
            pairs = zip(models, models[1:], strict=False)
            return [product_of_models(one, two, basis) for one, two in pairs]

        with ThreadPoolExecutor(4) as pool, use_kernels(MODES[-1]):
            for order in (3, 5, 7):
                basis = MonomialBasis(3, order)
                jobs = [(basis, seed % 4) for seed in range(16)]
                found = list(pool.map(lambda job: work(*job), jobs))
                expected = list(starmap(work, jobs))
                self.assertEqual(found, expected)


class WholeCalculations(unittest.TestCase):
    """Functions that consist of thousands of these operations."""

    @staticmethod
    def shown(value: Any) -> Any:
        """Return all numbers of a model or of a sequence of models."""
        if isinstance(value, TaylorModel):
            ends = (value.bound(), value.tight_bound())
            return *value._parts(), [(bound.lo, bound.hi) for bound in ends]
        return [WholeCalculations.shown(one) for one in value]

    def test_same_bits(self) -> None:
        """Models of functions and verified flows are the same in every mode."""

        def surface(v: Sequence[Any]) -> Any:
            x, y, z = v
            return admath.exp(x * y) / (1.0 + z * z) + admath.sqrt(2.0 + x - y) * z

        def swing(_t: Any, y: Sequence[Any]) -> tuple[Any, Any]:
            return y[1], -admath.sin(y[0]) - 0.1 * y[1]

        def work() -> list[Any]:
            box = [(-0.2, 0.3), (0.5, 0.75), (-0.5, 0.5)]
            x, y, z = taylor_model_variables(box, 5)
            flow = verified_flow_map(swing, [(0.9, 1.0), (0.0, 0.01)], 0.5, degree=3)
            found = [taylor_model(surface, box, order) for order in (1, 4, 8)]
            found += [(x - y) ** 3 / (z + 2.0), 1.0 - x * Interval(0.1, 0.3) * y]
            return [self.shown(value) for value in (*found, *flow.models)]

        results = []
        for mode in (*MODES, *(("check",) if HAS_KERNELS else ())):
            with use_kernels(mode):
                results.append(work())
        for result in results[1:]:
            self.assertEqual(result, results[0])


if __name__ == "__main__":
    unittest.main()
