"""Laws in compiled code have the bits of their classes (ADR-0718).

``tests/test_kernels.py`` compares the kernels with their functions on random and on
spoiled arguments. Here the classes are compared, with kernels, without them and
checked, together with what lies around the kernels: the register, the tables, the tests
that the library makes before it uses them.
"""

from __future__ import annotations

import importlib.util
import math
import random
import re
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import law_helpers

from uncertis.core import kernels
from uncertis.core.kernels import use_kernels
from uncertis.stats import distributions as d
from uncertis.stats.distributions import _families, _special

ROOT = Path(__file__).resolve().parents[1]
MODULE: Any = kernels.compiled_module("wrap")
MODES = ("on", "check") if MODULE is not None else ()
needs_kernels = unittest.skipIf(MODULE is None, "the compiled kernels are not built")


def outcome(call: Callable[[], Any]) -> str:
    """Return a result or an error as text."""
    try:
        return repr(call())
    except (ArithmeticError, TypeError, ValueError) as error:
        return repr(error)


class SameBits(unittest.TestCase):
    """A result without kernels is the result with them."""

    def same(self, call: Callable[[], Any]) -> str:
        """Return the result as text; all modes have to agree."""
        with use_kernels("off"):
            expected = outcome(call)
        for mode in MODES:
            with use_kernels(mode):
                self.assertEqual(outcome(call), expected)
        return expected


class Laws(SameBits):
    """All methods that a kernel stands behind."""

    def test_quantiles_and_tails(self) -> None:
        """Both tails of the quantiles of random laws, also far from the middle."""
        stream = random.Random(1)
        for _ in range(400):
            law = stream.choice(law_helpers.LAWS)(stream)
            p = law_helpers.probability(stream)
            with self.subTest(law=law, p=p):
                self.same(lambda law=law, p=p: (law.quantile(p), law.isf(p)))
                x = law.quantile(stream.random() or 0.5)
                self.same(lambda law=law, x=x: (law.cdf(x), law.sf(x)))

    def test_counts(self) -> None:
        """Laws of counts use the incomplete functions and sums of masses."""
        laws = (
            *(d.Poisson(0.3), d.Poisson(40.5), d.Poisson(1e6)),
            *(d.Binomial(12, 0.25), d.Binomial(256, 0.5), d.Binomial(4000, 1e-3)),
            *(d.Binomial(30, 0.0), d.Binomial(30, 1.0), d.NegativeBinomial(3, 0.2)),
        )
        for law in laws:
            for x in (-1.0, 0.0, 1.0, 7.5, 40.0, 255.0, 256.0):
                with self.subTest(law=law, x=x):
                    self.same(lambda law=law, x=x: (law.cdf(x), law.sf(x)))
            for p in (0.0, 1e-9, 0.3, 0.999, 1.0):
                with self.subTest(law=law, p=p):
                    self.same(lambda law=law, p=p: law.quantile(p))

    def test_draws(self) -> None:
        """Samples of every size, with seeds of every length."""
        stream = random.Random(2)
        seeds = (0, 1, 2**32 - 1, 2**32, 2**64 - 1, 2**64, 2**90 + 5)
        for make in law_helpers.LAWS:
            law = make(stream)
            for size, seed in zip((0, 1, 2, 5, 700, 3, 4), seeds, strict=True):
                with self.subTest(law=law, size=size, seed=seed):
                    self.same(lambda s=size, k=seed, law=law: law.sample(s, seed=k))

    def test_errors_of_samples(self) -> None:
        """Wrong arguments and draws beyond the range end with the same error."""
        law = d.Normal(0.0, 1.0)
        for size in (-1, 2.0, True, "3", None):
            with self.subTest(size=size):
                self.same(lambda n=size: law.sample(n, seed=1))
        for seed in (1.5, "a", True):
            with self.subTest(seed=seed):
                self.same(lambda s=seed: law.sample(2, seed=s))
        for far in (d.LogNormal(705.0, 9.0), d.Weibull(0.001, 1.0), d.Gamma(2.0, 1e-4)):
            with self.subTest(law=far):
                self.same(lambda law=far: law.sample(40, seed=3))
        found = self.same(lambda: d.LogNormal(705.0, 9.0).sample(40, seed=3))
        self.assertIn("OverflowError", found)

    def test_ends_of_the_range(self) -> None:
        """Where a kernel steps aside, Python goes on and finds the nearest double."""
        cases: tuple[tuple[Any, float], ...] = (
            *((d.Beta(1e-3, 1e-3), p) for p in (0.1, 0.49, 0.51, 0.9)),
            *((d.Beta(0.05, 5.0), p) for p in (1e-20, 0.2, 0.999)),
            *((d.Beta(3e4, 2e4), p) for p in (0.01, 0.6)),
            *((d.Beta(1.0, 1e-200), p) for p in (0.25, 0.75)),
            *((d.Gamma(1e-4, 1.0), p) for p in (1e-30, 0.5, 0.9999)),
            *((d.Gamma(1e300, 1.0), p) for p in (0.4, 0.6)),
            *((d.FisherF(0.01, 0.01), p) for p in (0.1, 0.5, 0.9)),
            *((d.StudentT(0.01), p) for p in (1e-3, 0.5, 0.75)),
            *((d.StudentT(1e6), p) for p in (0.025, 0.975)),
        )
        for law, p in cases:
            with self.subTest(law=law, p=p):
                self.same(lambda law=law, p=p: (law.quantile(p), law.isf(p)))


class Prefactors(unittest.TestCase):
    """The front of the incomplete functions, whose exponent is formed only once."""

    def test_zero_far_below_the_range(self) -> None:
        """An exponent below -760 gives zero, with either way to form it."""
        for a, x in ((3.0, 900.0), (1e-3, 760.5), (5e4, 5.95e4), (1e3, 1e-3)):
            with self.subTest(a=a, x=x):
                self.assertEqual(math.exp(_special.log_gamma_kernel(a, x)), 0.0)
                self.assertEqual(repr(_special.gamma_prefactor(a, x)), "0.0")
        for a, b, x in ((2e4, 3.0, 0.9), (5.0, 1e6, 2e-3), (900.0, 2.0, 0.4)):
            with self.subTest(a=a, b=b, x=x):
                exponent = _special.log_beta_kernel(a, b, x, 1.0 - x)
                self.assertEqual(math.exp(exponent), 0.0)
                self.assertEqual(repr(_special.beta_prefactor(a, b, x, 1.0 - x)), "0.0")

    def test_the_two_exponents_agree(self) -> None:
        """The exponent in two doubles is the one in doubles, to its rounding error."""
        stream = random.Random(4)
        for _ in range(300):
            a, x = law_helpers.gamma_point(stream)
            if not 1e-6 < x < 1e6:
                continue
            exponent = _special.log_gamma_kernel(a, x)
            if exponent > -700.0:
                scale = 1.0 + a * abs(math.log(x)) + x + abs(math.lgamma(a))
                front = _special.gamma_prefactor(a, x) / math.exp(exponent)
                self.assertLess(abs(front - 1.0), 1e-15 * scale + 1e-14)

    def test_outside_of_the_safe_range(self) -> None:
        """Beyond 1e-280 and 1e280 the exponent of doubles is used."""
        for a, x in ((1e-300, 1.0), (1.0, 1e-290), (1e-150, 1e140)):
            with self.subTest(a=a, x=x):
                expected = math.exp(_special.log_gamma_kernel(a, x))
                self.assertEqual(_special.gamma_prefactor(a, x), expected)


class Register(unittest.TestCase):
    """The families of the Python side are those of the C side."""

    def test_the_numbers_are_those_of_the_header(self) -> None:
        """``enum family`` has the same names in the same order."""
        header = (ROOT / "native" / "laws.h").read_text(encoding="utf-8")
        found = re.search(r"enum family \{([^}]*)\}", header)
        assert found is not None
        names = [name.strip() for name in found[1].split(",")]
        self.assertEqual(names.pop(), "FAMILIES")
        numbers = {n: v for n, v in vars(_families).items() if n in names}
        self.assertEqual(sorted(numbers, key=numbers.__getitem__), names)
        self.assertEqual(sorted(numbers.values()), list(range(len(names))))

    def test_every_family_has_a_class(self) -> None:
        """All numbers are in use, and every law of the helpers is known."""
        stream, seen = random.Random(3), set()
        for _ in range(8):
            for make in law_helpers.LAWS:
                known = _families.known_law(make(stream))
                assert known is not None
                self.assertTrue(all(type(value) is float for value in known[1]), known)
                seen.add(known[0])
        self.assertEqual(seen, set(range(max(seen) + 1)))
        self.assertEqual(max(seen), _families.PERT)

    def test_a_derived_class_is_not_known(self) -> None:
        """It may have changed the tails, so its own methods answer."""

        class Shifted(d.Gamma):
            def cdf(self, x: float) -> float:
                return super().cdf(x - 1.0)

            def sf(self, x: float) -> float:
                return super().sf(x - 1.0)

        self.assertIsNone(_families.known_law(Shifted(2.0, 1.0)))
        expected = 1.0 + d.Gamma(2.0, 1.0).quantile(0.3)
        self.assertAlmostEqual(Shifted(2.0, 1.0).quantile(0.3), expected, places=12)

    def test_the_law_that_was_asked_for_last(self) -> None:
        """Equal laws and other laws in between change nothing."""
        first, second = d.Gamma(2.0, 1.0), d.Gamma(2.0, 3.0)
        for law in (first, second, first, d.Gamma(2.0, 1.0), second, d.Affine(first)):
            known = _families.known_law(law)
            if isinstance(law, d.Gamma):
                self.assertEqual(known, (_families.GAMMA, (law.shape, law.rate)))
            else:
                self.assertIsNone(known)

    def test_parameters_with_derivatives(self) -> None:
        """A kernel takes floats only; the methods treat the rest as before."""
        from uncertis.numerics import Dual

        law = d.Gamma(Dual(2.0, (1.0,)), 1.0)  # type: ignore[arg-type]
        found = [outcome(lambda: law.quantile(0.3))]
        with use_kernels("off"):
            found.append(outcome(lambda: law.quantile(0.3)))
        self.assertEqual(found[0], found[1])


class Tables(unittest.TestCase):
    """The numbers in ``native/constants.h``."""

    def test_the_file_is_up_to_date(self) -> None:
        """``tools/kernel_tables.py`` would write the same text."""
        path = ROOT / "tools" / "kernel_tables.py"
        spec = importlib.util.spec_from_file_location("kernel_tables", path)
        assert spec is not None and spec.loader is not None
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        self.assertEqual(tool.TARGET.read_text(encoding="utf-8"), tool.text())


@needs_kernels
class BeforeTheFirstDraw(unittest.TestCase):
    """The comparison with ``random.Random``."""

    def test_a_difference_leaves_the_kernels_out(self) -> None:
        """One other bit in 400 draws is enough."""
        layer = kernels._layer
        before = layer.compared, layer.excluded

        class Other:
            def __getattr__(self, name: str) -> Any:
                return getattr(MODULE, name)

            def attempt(self, name: str, *arguments: Any) -> Any:
                found = MODULE.attempt(name, *arguments)
                return (*found[:-1], math.nextafter(found[-1], 9.0))

        try:
            layer.compared = set()
            with mock.patch.object(layer, "module", Other()):
                layer.compare("matmul")
                self.assertEqual(layer.compared, set())
                layer.compare("law_draws")
            self.assertLessEqual({"law_draws"}, layer.excluded)
            self.assertEqual(layer.compared, {"draws"})
        finally:
            layer.compared, layer.excluded = before
        if not layer.different:  # The functions behind the draws are those of Python.
            self.assertNotIn("law_draws", layer.excluded)

    def test_the_kernels_answer(self) -> None:
        """They do not leave ordinary laws to Python."""
        stream = random.Random(6)
        for make in law_helpers.INVERTED:
            law = make(stream)
            known = _families.known_law(law)
            assert known is not None
            with self.subTest(law=law):
                found = MODULE.attempt("law_inverse", 0.3, 0.7, *known, None, None)
                self.assertIsInstance(found, float)
        for law, p in ((d.Beta(2.0, 5.0), 0.99), (d.StudentT(4.0), 1e-12)):
            known = _families.known_law(law)
            assert known is not None
            found = MODULE.attempt("law_inverse", p, 1.0 - p, *known, None, None)
            self.assertIsInstance(found, float)


if __name__ == "__main__":
    unittest.main()
