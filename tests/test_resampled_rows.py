"""Resamples and permutations are those of the methods of a generator (ADR-0723)."""

from __future__ import annotations

import itertools
import random
import unittest
from collections.abc import Callable, Iterator, Sequence
from typing import Any
from unittest import mock

from uncertis.core import _draws
from uncertis.core._draws import picks, resamples, shuffles
from uncertis.core.kernels import use_kernels

MODES = ("off", "on", "check")
#: Objects of several kinds; two of them are equal, and none are the same.
ITEMS = (0.5, 1, "x", None, (1, 2), [3], 0.5, True)


class _Counting(random.Random):
    """A generator of the user that counts its calls."""

    def __init__(self, seed: int) -> None:
        """Start the counter."""
        self.calls = 0
        super().__init__(seed)

    def random(self) -> float:
        """Return the next number and count it."""
        self.calls += 1
        return super().random()


def by_choices(g: random.Random, items: Sequence[Any], rows: int, size: int) -> Any:
    """Return what the loop of the method wrote before: ``choices``."""
    return [tuple(g.choices(items, k=size)) for _ in range(rows)]


def by_randrange(g: random.Random, items: Sequence[Any], rows: int, size: int) -> Any:
    """Return what the loop of the method wrote before: ``randrange``."""
    n = len(items)
    return [tuple(items[g.randrange(n)] for _ in range(size)) for _ in range(rows)]


def by_shuffle(g: random.Random, items: Sequence[Any], rows: int, first: int) -> Any:
    """Return what the loop of the method wrote before: ``shuffle``."""
    order, found = list(items), []
    for _ in range(rows):
        g.shuffle(order)
        found.append(tuple(order[:first]))
    return found


PAIRS: tuple[tuple[Callable[..., Iterator[Any]], Callable[..., Any]], ...] = (
    (resamples, by_choices),
    (picks, by_randrange),
    (shuffles, by_shuffle),
)


class RowTests(unittest.TestCase):
    """The rows are those of the methods of ``random.Random``, one after the other."""

    def assert_same(
        self, items: Sequence[Any], rows: int, size: int, seed: int
    ) -> None:
        """Compare the rows, the objects in them and the state that is left."""
        for (drawn, plain), mode in itertools.product(PAIRS, MODES):
            if drawn is shuffles and size > len(items):
                continue
            with self.subTest(drawn=drawn.__name__, mode=mode, rows=rows, size=size):
                g, reference = random.Random(seed), random.Random(seed)
                with use_kernels(mode):
                    found = list(drawn(g, items, rows, size))
                expected = plain(reference, items, rows, size)
                self.assertEqual(len(found), rows)
                for row, other in zip(found, expected, strict=True):
                    self.assertIs(type(row), tuple)
                    self.assertEqual(list(map(id, row)), list(map(id, other)))
                self.assertEqual(g.getstate(), reference.getstate())

    def test_the_rows_are_those_of_the_methods(self) -> None:
        """Rows of any size, of one item and of many, with objects of any kind."""
        for items, rows, size in (
            (ITEMS, 40, 8),
            (list(ITEMS), 40, 3),
            (ITEMS[:1], 200, 1),
            (ITEMS[:2], 90, 2),
            (tuple(range(1000)), 5, 1000),
            (tuple(range(257)), 9, 100),
            (ITEMS, 300, 0),
            (ITEMS, 0, 8),
            (ITEMS, 1, 7),
        ):
            for seed in (0, 12345):
                self.assert_same(items, rows, size, seed)

    def test_the_size_of_a_row_may_be_left_out(self) -> None:
        """By default a row has as many items as there are."""
        for drawn, plain in PAIRS:
            g, reference = random.Random(3), random.Random(3)
            self.assertEqual(
                list(drawn(g, ITEMS, 50)), plain(reference, ITEMS, 50, len(ITEMS))
            )

    def test_a_long_run_is_drawn_in_parts(self) -> None:
        """The parts join to the same rows, and one part is in memory at a time."""
        for drawn, plain in PAIRS:
            for most, mode in itertools.product((1, 7, 24, 1000), MODES):
                g, reference = random.Random(9), random.Random(9)
                with mock.patch.object(_draws, "_AT_ONCE", most), use_kernels(mode):
                    found = list(drawn(g, ITEMS, 60))
                self.assertEqual(found, plain(reference, ITEMS, 60, len(ITEMS)))
                self.assertEqual(g.getstate(), reference.getstate())

    def test_nothing_is_drawn_before_the_first_row_is_asked_for(self) -> None:
        """A generator whose rows nobody reads keeps its state."""
        for drawn, _ in PAIRS:
            g = random.Random(4)
            before = g.getstate()
            rows = drawn(g, ITEMS, 10**12)
            self.assertEqual(g.getstate(), before)
            next(rows)
            self.assertNotEqual(g.getstate(), before)

    def test_a_generator_of_the_user_is_asked_itself(self) -> None:
        """A subclass may draw its numbers in another way."""
        g, reference = _Counting(5), _Counting(5)
        found = list(resamples(g, ITEMS, 100))
        self.assertEqual(found, by_choices(reference, ITEMS, 100, len(ITEMS)))
        self.assertEqual(g.calls, reference.calls)
        self.assertEqual(g.calls, 100 * len(ITEMS))

    def test_no_items(self) -> None:
        """There is nothing to draw from; an empty order can be shuffled."""
        for mode in MODES:
            with use_kernels(mode):
                with self.assertRaises(IndexError):
                    next(resamples(random.Random(1), (), 3, 200))
                with self.assertRaises(ValueError):
                    next(picks(random.Random(1), (), 3, 200))
                self.assertEqual(list(shuffles(random.Random(1), (), 3)), [()] * 3)

    def test_the_given_order_is_not_changed(self) -> None:
        """A list that is shuffled keeps its order."""
        order = list(range(300))
        for mode in MODES:
            with use_kernels(mode):
                list(shuffles(random.Random(8), order, 4))
            self.assertEqual(order, list(range(300)))


if __name__ == "__main__":
    unittest.main()
