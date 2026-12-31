"""Squares and cubes without the power function have the bits of ``**`` (ADR-0713)."""

from __future__ import annotations

import math
import os
import platform
import random
import sys
import unittest
from collections.abc import Iterator
from typing import Any

from uncertis.core import kernels

MODULE: Any = kernels.compiled_module("pow")
needs_kernels = unittest.skipIf(
    MODULE is None, "there is no module with the power function of Python"
)


def numbers(stream: random.Random, count: int) -> Iterator[float]:
    """Yield ordinary, very large and very small numbers, and some with few digits."""
    for k in range(count):
        sign = stream.choice((-1.0, 1.0))
        if k % 4 == 0:
            yield sign * math.ldexp(
                stream.uniform(0.5, 1.0), stream.randrange(-340, 340)
            )
        elif k % 4 == 1:
            yield sign * (1.0 + math.ldexp(stream.uniform(-0.5, 0.5), -(k % 45)))
        elif k % 4 == 2:
            yield sign * stream.randrange(1, 10**5) / stream.randrange(1, 10**3)
        else:
            yield sign * stream.uniform(0.0, 8.0)


@needs_kernels
class Powers(unittest.TestCase):
    """``power(x, y)`` of the compiled module against ``x ** y``."""

    def compare(self, x: float, exponent: float) -> None:
        """Compare with and without the quick way."""
        expected = x**exponent
        for quick in (True, False):
            before = MODULE.quick_powers(quick and self.usual)
            try:
                found = MODULE.power(x, exponent)
                square = MODULE.square(x)
            finally:
                MODULE.quick_powers(before)
            self.assertIsNotNone(found)
            self.assertEqual(found.hex(), expected.hex(), (x.hex(), exponent, quick))
            self.assertEqual(square.hex(), (x**2).hex(), (x.hex(), quick))

    def setUp(self) -> None:
        """Ask whether this machine has a power function whose error is known."""
        self.usual = MODULE.quick_powers(False)
        MODULE.quick_powers(self.usual)

    def test_used_where_the_error_is_known(self) -> None:
        """The GNU library from version 2.29 on, and no failure when it was tested."""
        known = False
        if sys.platform == "linux" and "CS_GNU_LIBC_VERSION" in os.confstr_names:
            version = (os.confstr("CS_GNU_LIBC_VERSION") or "glibc 0.0").split()[1]
            usual = platform.machine() in ("x86_64", "aarch64")
            known = usual and tuple(map(int, version.split(".")[:2])) >= (2, 29)
        self.assertEqual(self.usual, known)

    def test_random_numbers(self) -> None:
        """Numbers of all sizes whose powers are neither too large nor too small."""
        for x in numbers(random.Random(1), 20_000):
            if 1e-100 < abs(x) < 1e100:
                self.compare(x, 2.0)
                self.compare(x, 3.0)

    def test_ties(self) -> None:
        """Integers whose power lies in the middle between two doubles.

        An odd square or cube with 54 binary digits is such a number. The rounding of a
        product takes the even neighbour, and the power function need not.
        """
        stream = random.Random(2)
        squares = (int(2**26.5) + 1, 2**27)
        cubes = (int(2 ** (53 / 3)) + 1, 2**18)
        for (low, high), exponent in ((squares, 2), (cubes, 3)):
            for _ in range(3_000):
                n = stream.randrange(low, high) | 1
                self.assertEqual((n**exponent).bit_length(), 54)
                x = math.ldexp(float(n), stream.randrange(-60, 60))
                self.compare(x, float(exponent))
                self.compare(-x, float(exponent))

    def test_powers_of_two_and_special_values(self) -> None:
        """Below a power of two the doubles lie closer together."""
        for k in range(-300, 300):
            self.compare(math.ldexp(1.0, k), 2.0)
            self.compare(math.ldexp(-1.0, k), 3.0)
            for root in (2.0 ** (1 / 3), 4.0 ** (1 / 3), math.sqrt(2.0)):
                for x in (root, math.nextafter(root, 2), math.nextafter(root, 0)):
                    self.compare(math.ldexp(x, k), 2.0)
                    self.compare(math.ldexp(x, k), 3.0)
        for x in (0.0, -0.0, 1.0, -1.0):
            self.compare(x, 2.0)
            self.compare(x, 3.0)
        for x in (math.inf, -math.inf, math.nan, 1e200, 1e-200):
            for exponent in (2.0, 3.0):  # Python has to look at these.
                self.assertIsNone(MODULE.power(x, exponent))

    def test_other_exponents(self) -> None:
        """They go to the power function."""
        stream = random.Random(3)
        for _ in range(2_000):
            x, y = stream.uniform(0.01, 30.0), stream.uniform(-9.0, 9.0)
            self.assertEqual(MODULE.power(x, y).hex(), (x**y).hex())
            whole = float(stream.randrange(-9, 9))
            self.assertEqual(MODULE.power(-x, whole).hex(), ((-x) ** whole).hex())
        self.assertIsNone(MODULE.power(-2.0, 0.5))
        self.assertIsNone(MODULE.power(0.0, -1.0))

    def test_the_library_is_tested_when_the_module_is_loaded(self) -> None:
        """A quick way that returns something else is switched off."""

        class Other:
            """A module whose cubes are wrong in the last place."""

            @staticmethod
            def power(x: float, y: float) -> float:
                """Return a power, or its neighbour."""
                return math.nextafter(x**y, 0.0) if y == 3.0 else x**y

        self.assertTrue(kernels._same_powers(MODULE, (2.0, 3.0, 0.5, -1.5)))
        self.assertTrue(kernels._same_powers(Other, (2.0,)))
        self.assertFalse(kernels._same_powers(Other, (2.0, 3.0)))


if __name__ == "__main__":
    unittest.main()
