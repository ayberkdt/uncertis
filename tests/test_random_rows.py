"""Rows of random numbers are the numbers that a loop would draw (ADR-0720)."""

from __future__ import annotations

import random
import unittest
from collections.abc import Callable
from typing import Any

from uncertis.core import _draws
from uncertis.core.kernels import use_kernels
from uncertis.uq.sampling import designs


class Counted(random.Random):
    """A generator that counts its uniform numbers."""

    drawn = 0

    def random(self) -> float:
        """Return a number and count it."""
        self.drawn += 1
        return super().random()


def loop(draw: Callable[[], Any], size: int, dimension: int) -> tuple[Any, ...]:
    """Return rows, one number after the other."""
    return tuple(tuple(draw() for _ in range(dimension)) for _ in range(size))


class Rows(unittest.TestCase):
    """Tables and the loops that they stand for."""

    def compare(
        self,
        table: Callable[[random.Random], Any],
        loops: Callable[[random.Random], Any],
        seed: int,
    ) -> None:
        """Compare the numbers and the generator behind them, in all modes."""
        expected = random.Random(seed)
        expected.gauss(0.0, 1.0)  # A second number is waiting now.
        rows = loops(expected)
        for mode in ("off", "on", "check"):
            generator = random.Random(seed)
            generator.gauss(0.0, 1.0)
            with self.subTest(mode=mode, seed=seed), use_kernels(mode):
                self.assertEqual(table(generator), rows)
                self.assertEqual(generator.getstate(), expected.getstate())

    def test_uniform_and_normal_rows(self) -> None:
        """Sizes below and above the one from which a kernel draws."""
        for seed, (size, d) in enumerate(
            ((0, 3), (1, 1), (7, 3), (60, 2), (64, 4), (200, 3), (700, 2))
        ):
            centre = [0.5 * k - 1.0 for k in range(d)]
            self.compare(
                lambda g, n=size, d=d: _draws.uniform_rows(g, n, d),
                lambda g, n=size, d=d: loop(g.random, n, d),
                seed,
            )
            self.compare(
                lambda g, n=size, d=d: _draws.normal_rows(g, n, d),
                lambda g, n=size, d=d: loop(lambda: g.gauss(0.0, 1.0), n, d),
                seed,
            )
            self.compare(
                lambda g, n=size, d=d, c=centre: _draws.normal_rows(g, n, d, c),
                lambda g, n=size, c=centre: tuple(
                    tuple(g.gauss(0.0, 1.0) + v for v in c) for _ in range(n)
                ),
                seed,
            )

    def test_both_in_turns(self) -> None:
        """A normal variable, then a chance, and so on."""

        def loops(generator: random.Random) -> Any:
            """Return both tables."""
            pairs = loop(
                lambda: (generator.gauss(0.0, 1.0), generator.random()), 90, 3
            )
            return tuple(
                tuple(tuple(pair[k] for pair in row) for row in pairs) for k in (0, 1)
            )

        for seed in range(5):
            self.compare(
                lambda g: _draws.normal_and_uniform_rows(g, 90, 3), loops, seed
            )

    def test_a_generator_of_the_user(self) -> None:
        """A derived class may draw in another way, so its methods are called."""
        generator = Counted(5)
        rows = _draws.uniform_rows(generator, 200, 3)
        self.assertEqual(rows, loop(random.Random(5).random, 200, 3))
        self.assertEqual(generator.drawn, 600)

    def test_a_centre_of_another_length(self) -> None:
        """An error in every mode, for few and for many rows."""
        for size in (2, 500):
            for mode in ("off", "on", "check"):
                with (
                    self.subTest(size=size, mode=mode),
                    use_kernels(mode),
                    self.assertRaises(ValueError),
                ):
                    _draws.normal_rows(random.Random(1), size, 3, (1.0, 2.0))

    def test_the_ends_of_the_interval(self) -> None:
        """Zero and one become the next numbers inside."""
        least = 2.0**-53
        self.assertEqual(
            _draws.open_unit_row([0.0, 0.5, 1.0]), (least, 0.5, 1.0 - least)
        )
        self.assertEqual(_draws.open_unit_row([least, 0.25]), (least, 0.25))


class Nets(unittest.TestCase):
    """Points of a net that is entered at any place."""

    def test_points_that_are_left_out(self) -> None:
        """The first point follows from its number, without the points before it."""
        for scramble in (False, True):
            for mode in ("off", "on", "check"):
                with self.subTest(scramble=scramble, mode=mode), use_kernels(mode):
                    # The number of digits depends on the last point: it is the same.
                    whole = designs.sobol(256, 5, seed=3, scramble=scramble).points
                    for skip in (128, 192, 224, 255):
                        rest = designs.sobol(
                            256 - skip, 5, seed=3, scramble=scramble, skip=skip
                        )
                        self.assertEqual(rest.points, whole[skip:])

    def test_a_far_place(self) -> None:
        """Entering a sequence behind 2**40 points takes no time."""
        points = designs.sobol(16, 3, skip=2**40).points
        self.assertEqual(len(set(points)), 16)
        with use_kernels("off"):
            self.assertEqual(designs.sobol(16, 3, skip=2**40).points, points)


if __name__ == "__main__":
    unittest.main()
