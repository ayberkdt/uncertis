"""Recorded programs as one function: same bits, same types, same errors (ADR-0700)."""

from __future__ import annotations

import pickle
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import partial
from typing import Any

from program_helpers import SPECIAL, outcome, random_function

from uncertis.core.kernels import use_kernels
from uncertis.numerics import admath
from uncertis.numerics.autodiff import _straight
from uncertis.numerics.autodiff._straight import PATIENCE, straight_code
from uncertis.numerics.autodiff.graph import Program, trace_program


def by_list(program: Program, point: Sequence[float]) -> tuple[Any, ...]:
    """Evaluate through the list of operations; a new callable forces it."""
    return program.evaluate(
        point, constant=lambda v: v.midpoint if hasattr(v, "midpoint") else v
    )


def translated(program: Program) -> Callable[[Sequence[float]], tuple[Any, ...]]:
    """Return the straight code of a program."""
    tape, places = program._compiled()
    return straight_code(tape, places, lambda v: v)


class StraightCode(unittest.TestCase):
    """The function and the list agree everywhere."""

    def test_random_programs_give_the_same_bits_types_and_errors(self) -> None:
        """300 programs with every operation, at ordinary and at special points."""
        stream = random.Random(20261227)
        errors = numbers = programs = 0
        while programs < 300:
            size = stream.randrange(4, 40)
            try:
                program = trace_program(random_function(stream, size), 3)
            except ZeroDivisionError:
                continue  # The function divides by a difference like x - x.
            programs += 1
            run = translated(program)
            for _ in range(12):
                point = [
                    stream.choice(SPECIAL)
                    if stream.random() < 0.15
                    else stream.uniform(-3.0, 3.0)
                    for _ in range(3)
                ]
                expected = outcome(partial(by_list, program, point))
                found = outcome(partial(run, point))
                self.assertEqual(found, expected)
                errors += len(expected) == 2
                numbers += len(expected) > 2
        self.assertGreater(errors, 200)
        self.assertGreater(numbers, 1000)

    def test_derivatives_of_random_programs(self) -> None:
        """Jacobian matrices contain the sign of a number and polygamma functions."""
        stream = random.Random(7)
        names: set[str] = set()
        for _ in range(60):
            program = trace_program(random_function(stream, 12), 3).jacobian()
            names.update(name for name, _, _ in program._compiled()[0])
            run = translated(program)
            for _ in range(8):
                point = [stream.uniform(0.1, 2.0) for _ in range(3)]
                self.assertEqual(
                    outcome(partial(run, point)),
                    outcome(partial(by_list, program, point)),
                )
        self.assertTrue({"sign", "polygamma", "sqr", "pow", "neg"} <= names)

    def test_constants_keep_their_type_where_nothing_converts_them(self) -> None:
        """An integer that is a result stays an integer."""
        program = trace_program(lambda x: [2, x[0] + 2, Fraction(1, 3), 0 * x[0]], 1)
        # The derivative of a size has the sign as a factor, and that is an integer.
        size = trace_program(lambda x: 2 * abs(3 * x[0]) * Fraction(1, 3), 1)
        for recorded in (program, size.jacobian()):
            found, expected = translated(recorded)([0.5]), by_list(recorded, [0.5])
            self.assertEqual(found, expected)
            self.assertEqual(list(map(type, found)), list(map(type, expected)))

    def test_a_large_integer_is_rounded_as_the_operation_rounds_it(self) -> None:
        """2**53 + 1 beside a float is the double nearest to it."""
        for large in (2**53 + 1, 2**70 + 2**17 + 1, Fraction(2**60 + 1, 3)):
            program = trace_program(
                lambda x, c=large: [x[0] * c, c - x[0], x[0] / c], 1
            )
            for value in (1.0, 0.1, 3.0, 1e-300):
                self.assertEqual(
                    outcome(partial(translated(program), [value])),
                    outcome(partial(by_list, program, [value])),
                )

    def test_an_integer_beyond_the_range_raises_when_it_is_used(self) -> None:
        """The error comes from the evaluation, not from the translation."""
        program = trace_program(lambda x: x[0] * 10**400, 1)
        run = translated(program)
        with self.assertRaises(OverflowError):
            run([1.0])

    def test_long_chains_do_not_exceed_the_reader_of_python(self) -> None:
        """Ten thousand nested operations; only short texts are nested."""

        def chain(x: Sequence[Any]) -> Any:
            value = x[0]
            for k in range(10_000):
                value = (value + 0.1) * 0.5 if k % 3 else -value
            return value

        program = trace_program(chain, 1)
        self.assertEqual(translated(program)([0.3]), by_list(program, [0.3]))


class Patience(unittest.TestCase):
    """When a program is translated into Python, without compiled kernels."""

    def setUp(self) -> None:
        """Switch the kernels off; the compiled loop would take over earlier."""
        self.enterContext(use_kernels("off"))

    def program(self) -> Program:
        """Return a small program."""
        return trace_program(lambda x: x[0] * admath.sin(x[1]) + 0.1, 2)

    def test_after_thirty_evaluations_and_not_before(self) -> None:
        """The first evaluations go through the list."""
        program = self.program()
        for _ in range(PATIENCE):
            program.evaluate([0.5, 0.25])
        self.assertIsNone(program._straight.run)
        before = program.evaluate([0.5, 0.25])
        self.assertIsNotNone(program._straight.run)
        self.assertEqual(program.evaluate((0.5, 0.25)), before)
        self.assertEqual(before, by_list(program, [0.5, 0.25]))

    def test_other_numbers_do_not_count(self) -> None:
        """Integers and dual numbers go through the list and are not counted."""
        program = self.program()
        for _ in range(3 * PATIENCE):
            program.evaluate([1, 2])
        self.assertEqual(program._straight.calls, 0)
        self.assertIs(type(trace_program(lambda x: x[0] * 3, 1).evaluate([2])[0]), int)

    def test_a_copy_starts_again_and_a_pickle_works(self) -> None:
        """The function is not part of the state of a program."""
        program = self.program()
        for _ in range(PATIENCE + 5):
            program.evaluate([0.5, 0.25])
        copy = pickle.loads(pickle.dumps(program))
        self.assertIsNone(copy._straight.run)
        self.assertEqual(copy.evaluate([0.5, 0.25]), program.evaluate([0.5, 0.25]))

    def test_a_very_long_program_stays_a_list(self) -> None:
        """The limit protects the memory."""
        program = self.program()
        limit, _straight.MOST_OPERATIONS = _straight.MOST_OPERATIONS, 3  # type: ignore[misc]
        try:
            for _ in range(2 * PATIENCE):
                program.evaluate([0.5, 0.25])
        finally:
            _straight.MOST_OPERATIONS = limit  # type: ignore[misc]
        self.assertIsNone(program._straight.run)

    def test_the_length_of_the_point_is_still_checked(self) -> None:
        """Also after the translation."""
        program = self.program()
        for _ in range(PATIENCE + 2):
            program.evaluate([0.5, 0.25])
        with self.assertRaises(ValueError):
            program.evaluate([0.5])


if __name__ == "__main__":
    unittest.main()
