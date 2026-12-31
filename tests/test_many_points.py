"""Values at many points that are known in advance (ADR-0719)."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Iterable
from typing import Any

from uncertis.core.many_points import (
    Ahead,
    Composition,
    outcomes_at,
    search_together,
    takes_many,
    values_at,
    values_of_groups,
)
from uncertis.numerics import uniform_gauss_rule
from uncertis.numerics.optimize import (
    brent_root,
    central_gradient,
    central_hessian,
    central_jacobian,
    forward_gradient,
    settled_gradient,
    settled_jacobian,
)
from uncertis.numerics.optimize._gradients_at import values_and_gradients
from uncertis.numerics.optimize.root_finding import brent_search
from uncertis.numerics.tensor import fit_function_train

Point = tuple[float, ...]


class Together:
    """A function with ``many`` and ``outcomes`` that notes what it was asked."""

    def __init__(self, function: Callable[[Point], Any]) -> None:
        """Keep the function."""
        self.function = function
        self.asked: list[list[Point]] = []
        self.alone: list[Point] = []

    def __call__(self, point: Point) -> Any:
        """Return one value."""
        self.alone.append(point)
        return self.function(point)

    def many(self, points: Iterable[Point]) -> list[Any]:
        """Return many values, or raise the first error."""
        self.asked.append(list(points))
        return [self.function(point) for point in self.asked[-1]]

    def outcomes(self, points: Iterable[Point]) -> list[Any]:
        """Return many values or errors."""
        self.asked.append(list(points))
        found: list[Any] = []
        for point in self.asked[-1]:
            try:
                found.append(self.function(point))
            except Exception as error:
                found.append(error)
        return found

    @property
    def runs(self) -> int:
        """Number of evaluations."""
        return len(self.alone) + sum(map(len, self.asked))


class Counted:
    """An ordinary function that counts its calls."""

    def __init__(self, function: Callable[[Point], Any]) -> None:
        """Keep the function."""
        self.function = function
        self.runs = 0

    def __call__(self, point: Point) -> Any:
        """Return one value."""
        self.runs += 1
        return self.function(point)


def bent(x: Point) -> float:
    """Return a smooth function of three variables."""
    return math.exp(0.3 * x[0]) * math.sin(x[1]) + x[2] ** 3 + x[0] * x[2]


def bits(value: Any) -> Any:
    """Return numbers in nested tuples as text with all digits."""
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, tuple | list):
        return tuple(map(bits, value))
    return value


class Helpers(unittest.TestCase):
    """The functions that ask."""

    def test_values_come_from_many_if_it_is_there(self) -> None:
        """One request for all points, or one call for each."""
        points = [(1.0,), (2.0,), (3.0,)]
        both = Together(lambda x: 2.0 * x[0])
        self.assertEqual(values_at(both, iter(points)), [2.0, 4.0, 6.0])
        self.assertEqual((both.asked, both.alone), ([points], []))
        self.assertEqual(values_at(both.function, iter(points)), [2.0, 4.0, 6.0])
        self.assertTrue(takes_many(both))
        self.assertFalse(takes_many(both.function))

    def test_attributes_that_are_no_methods(self) -> None:
        """An object of the user may keep a list of outcomes, or a number of many."""

        class Experiment:
            """A function that writes down what it returns."""

            many = 3

            def __init__(self) -> None:
                """Start without outcomes."""
                self.outcomes: list[Any] = []

            def __call__(self, x: Point) -> tuple[float, ...]:
                """Return two numbers."""
                self.outcomes.append(x)
                return x[0] * x[1], x[0]

        experiment, points = Experiment(), [(1.0, 2.0), (3.0, 4.0)]
        self.assertFalse(takes_many(experiment))
        for ask in (values_at, outcomes_at):
            self.assertEqual(ask(experiment, points), [(2.0, 1.0), (12.0, 3.0)])
        self.assertEqual(experiment.outcomes, points * 2)
        rows, used = central_jacobian(experiment, (1.0, 2.0))
        self.assertEqual((len(rows), used, len(experiment.outcomes)), (2, 4, 8))

    def test_the_number_of_values_is_checked(self) -> None:
        """Neither too few nor too many values pass."""
        for wrong in ([1.0], [1.0, 2.0, 3.0]):
            function = Together(lambda x: x[0])
            function.many = lambda points, found=wrong: found  # type: ignore[method-assign]
            function.outcomes = function.many  # type: ignore[method-assign]
            for ask in (values_at, outcomes_at):
                with self.subTest(wrong=wrong, ask=ask.__name__):
                    with self.assertRaisesRegex(ValueError, "expected 2 values"):
                        ask(function, [(1.0,), (2.0,)])

    def test_errors_take_the_place_of_values(self) -> None:
        """An error at one point does not hide the others."""

        def inverse(x: Point) -> float:
            return 1.0 / x[0]

        for function in (inverse, Together(inverse)):
            first, second, third = outcomes_at(function, [(2.0,), (0.0,), (4.0,)])
            self.assertEqual((first, third), (0.5, 0.25))
            self.assertIsInstance(second, ZeroDivisionError)
            with self.assertRaises(ZeroDivisionError):
                values_at(function, [(2.0,), (0.0,), (4.0,)])

    def test_what_a_function_returns_is_copied(self) -> None:
        """A function may use the same list for all of its values."""
        room = [0.0]

        def reused(x: Point) -> list[float]:
            room[0] = x[0]
            return room

        self.assertEqual(values_at(reused, [(1.0,), (2.0,)]), [[1.0], [2.0]])

    def test_groups_are_joined_up_to_a_size(self) -> None:
        """Groups come back one by one, and no request is much larger than needed."""
        groups = [[(float(10 * k + j),) for j in range(k % 4)] for k in range(12)]
        drawn: list[int] = []

        def lazily() -> Iterable[list[Point]]:
            for k, group in enumerate(groups):
                drawn.append(k)
                yield group

        function = Together(lambda x: x[0])
        found = values_of_groups(function, lazily(), together=5)
        first = next(found)
        self.assertEqual((first, len(drawn)), ([], 4))  # 0 + 1 + 2 + 3 points
        self.assertEqual([first, *found], [[x[0] for x in g] for g in groups])
        self.assertEqual([len(asked) for asked in function.asked], [6, 6, 6])
        drawn.clear()
        plain = values_of_groups(function.function, lazily())
        next(plain), next(plain)
        self.assertEqual(len(drawn), 2)  # An ordinary function does not wait.
        self.assertEqual(list(values_of_groups(function, [])), [])

    def test_a_composition_is_the_composition(self) -> None:
        """One by one, together, and with errors in every part."""

        def before(x: Point) -> Point:
            return (math.sqrt(x[0]),)

        def joined(x: Point, value: float) -> float:
            return value - x[0]

        def expected(x: Point) -> float:
            return joined(x, 1.0 / inner.function(before(x)))

        inner = Together(lambda x: x[0] - 1.0)
        whole = Composition(
            inner, before=before, after=lambda v: 1.0 / v, joined=joined
        )
        good = [(4.0,), (9.0,), (0.25,)]
        self.assertEqual([whole(x) for x in good], list(map(expected, good)))
        inner.alone.clear()
        self.assertEqual(whole.many(good), list(map(expected, good)))
        self.assertEqual(whole.outcomes(iter(good)), list(map(expected, good)))
        self.assertEqual((len(inner.asked), inner.alone), (2, []))
        self.assertTrue(takes_many(whole))
        a, b, c, d = whole.outcomes([(4.0,), (-1.0,), (1.0,), (9.0,)])
        self.assertEqual((a, d), (expected((4.0,)), expected((9.0,))))
        self.assertIsInstance(b, ValueError)  # in the first part
        self.assertIsInstance(c, ZeroDivisionError)  # in the last one
        self.assertEqual(len(inner.asked[-1]), 3)
        ordinary = Composition(lambda x: x[0])
        self.assertFalse(takes_many(ordinary))
        self.assertEqual(ordinary.many(iter(good)), [4.0, 9.0, 0.25])

    def test_an_ordinary_function_stops_at_the_first_error(self) -> None:
        """What comes after a value is done before the next call."""
        seen: list[float] = []

        def check(value: float) -> float:
            if value > 1.0:
                raise ValueError("too large")
            return value

        def function(x: Point) -> float:
            seen.append(x[0])
            return x[0]

        with self.assertRaises(ValueError):
            Composition(function, after=check).many([(1.0,), (2.0,), (0.0,)])
        self.assertEqual(seen, [1.0, 2.0])

    def test_values_that_were_asked_for_in_advance(self) -> None:
        """Every value is used once, and errors wait for their call."""
        function = Together(lambda x: 1.0 / x[0])
        ahead = Ahead(function)
        self.assertTrue(takes_many(ahead))
        self.assertFalse(takes_many(Ahead(function.function)))
        ahead.ask([(2.0,), (4.0,), (2.0,), (0.0,)])
        self.assertEqual(function.runs, 4)
        self.assertEqual(ahead.seen((2.0,)), 0.5)
        self.assertEqual(
            [ahead((4.0,)), ahead((2.0,)), ahead((2.0,))], [0.25, 0.5, 0.5]
        )
        with self.assertRaises(ZeroDivisionError):
            ahead((0.0,))
        self.assertEqual(function.runs, 4)
        self.assertIsNone(ahead.seen((2.0,)))
        self.assertEqual(ahead((2.0,)), 0.5)  # used up, so the function is asked
        self.assertEqual((function.runs, function.alone), (5, [(2.0,)]))
        ahead.ask([(5.0,)])
        self.assertEqual(ahead.outcomes([(8.0,), (5.0,), (10.0,)]), [0.125, 0.2, 0.1])
        self.assertEqual(function.asked[-1], [(8.0,), (10.0,)])

    def test_the_two_zeros_are_different_points(self) -> None:
        """``0.0`` and ``-0.0`` are equal, but a function can tell them apart."""
        ahead = Ahead(Together(lambda x: math.copysign(1.0, x[0])))
        ahead.ask([(0.0, 1.0), (-0.0, 1.0)])
        self.assertEqual([ahead((-0.0, 1.0)), ahead((0.0, 1.0))], [-1.0, 1.0])


class Searches(unittest.TestCase):
    """Searches that take their steps together."""

    def test_brackets_of_many_functions(self) -> None:
        """The results are those of one search after the other."""
        stream = random.Random(3)
        levels = [stream.uniform(0.2, 7.0) for _ in range(12)]
        calls: list[int] = []

        def cube(x: float, level: float) -> float:
            return x * x * x + x - level

        def answer(asked: list[tuple[int, float]]) -> list[float]:
            calls.append(len(asked))
            return [cube(x, levels[k]) for k, x in asked]

        found = search_together([brent_search(0.0, 2.0) for _ in levels], answer)
        alone = [brent_root(lambda x, a=a: cube(x, a), 0.0, 2.0) for a in levels]
        self.assertEqual(found, alone)
        self.assertEqual(sum(calls), sum(result.evaluations for result in alone))
        self.assertEqual(len(calls), max(result.evaluations for result in alone))
        self.assertEqual(search_together([], answer), [])

    def test_errors_of_a_search(self) -> None:
        """A wrong bracket or value is an error in both forms."""
        with self.assertRaisesRegex(ValueError, "must change sign"):
            brent_root(lambda x: 1.0 + x * x, -1.0, 1.0)
        for wrong in (math.nan, math.inf, "text", True):
            with self.subTest(wrong=wrong), self.assertRaises((TypeError, ValueError)):
                values: Any = iter([-1.0, 1.0, wrong])
                brent_root(lambda _, values=values: next(values), 0.0, 1.0)

    def test_an_error_of_the_function_that_ends_loops(self) -> None:
        """``StopIteration`` from a function is an error and no end of the search."""
        with self.assertRaises(StopIteration):
            brent_root(lambda _: next(iter(())), 0.0, 1.0)

    def test_integers_count_as_numbers(self) -> None:
        """A function may return an integer."""
        self.assertEqual(brent_root(lambda x: 1 if x > 0.5 else -1, 0.0, 1.0).value, 1)


class Differences(unittest.TestCase):
    """Derivatives by differences hand over the places that they know."""

    def test_the_same_numbers_and_counts(self) -> None:
        """A function that takes many points changes nothing but the calls."""
        stream = random.Random(4)
        points = [tuple(stream.gauss(0.0, 2.0) for _ in range(3)) for _ in range(5)]
        points += [(0.0, 1.0, 1e-9), (0.0, 0.0, 0.0)]

        def ending(x: Point) -> float:
            if x[0] > 1.0:
                raise ValueError("the end of the function")
            return bent(x)

        def pair(x: Point) -> Point:
            return bent(x), x[0] * x[1]

        rules: list[tuple[str, Callable[..., Any], Callable[[Point], Any]]] = [
            ("central", central_gradient, bent),
            ("central at an end", central_gradient, ending),
            ("forward", forward_gradient, bent),
            (
                "forward from a value",
                lambda f, x: forward_gradient(f, x, value=1),
                bent,
            ),
            ("Hessian", central_hessian, bent),
            ("settled", settled_gradient, bent),
            ("Jacobian", central_jacobian, pair),
            ("settled Jacobian", settled_jacobian, pair),
        ]
        for name, rule, function in rules:
            places = [*points, (1.0, 0.3, 0.2)] if function is ending else points
            for x in places:
                if function is ending and x[0] > 1.0:
                    continue
                with self.subTest(rule=name, x=x):
                    one, many = Counted(function), Together(function)
                    expected, found = rule(one, x), rule(many, x)
                    self.assertEqual(bits(found), bits(expected))
                    self.assertEqual(many.runs, one.runs)
                    self.assertEqual(found[1], one.runs)
                    if name == "central":
                        self.assertEqual((len(many.asked), many.alone), (1, []))

    def test_a_jacobian_from_one_request(self) -> None:
        """Vectors of floats come back as rows at once; everything else goes on."""

        def odd(kind: str) -> Callable[[Point], Any]:
            def function(x: Point) -> Any:
                beyond = x[0] > 1.0
                if kind == "error" and beyond:
                    raise ValueError("the end of the function")
                if kind == "nowhere":
                    raise ZeroDivisionError
                return {
                    "list": [bent(x), x[0] * x[1], 1.0],
                    "whole numbers": (bent(x), 3),
                    "missing": (bent(x), math.nan if beyond else x[0]),
                    "longer": (bent(x),) * (3 if beyond else 2),
                    "empty": (),
                    "generator": (x[k] * x[0] for k in range(2)),
                }.get(kind, (bent(x), x[1]))

            return function

        kinds = ("list", "whole numbers", "missing", "longer", "empty", "generator")
        for kind in (*kinds, "error", "nowhere"):
            for x in ((0.3, 0.2, 0.1), (1.0, 0.7, -0.4), (0.0, -0.0, 1e-9)):
                with self.subTest(kind=kind, x=x):
                    one, many = Counted(odd(kind)), Together(odd(kind))
                    results = []
                    for function in (one, many):
                        try:
                            results.append(bits(central_jacobian(function, x)))
                        except (ValueError, ArithmeticError) as error:
                            results.append(repr(error))
                    self.assertEqual(results[1], results[0])
                    if kind == "list":
                        self.assertEqual((len(many.asked), many.alone), (1, []))
                    if not isinstance(results[0], str):
                        self.assertEqual(many.runs, one.runs)

    def test_three_requests_for_a_settled_gradient(self) -> None:
        """Where a function is smooth, nothing is asked one by one."""
        many = Together(bent)
        settled_gradient(many, (1.0, 0.7, -0.4))
        self.assertEqual((len(many.asked), many.alone), (2, []))
        self.assertEqual([len(asked) for asked in many.asked], [7, 3])

    def test_an_error_that_ends_a_gradient(self) -> None:
        """Both ways report it."""

        def nowhere(x: Point) -> float:
            if x != (1.0, 1.0):
                raise ValueError("no value")
            return 1.0

        for rule in (central_gradient, forward_gradient):
            messages = []
            for function in (nowhere, Together(nowhere)):
                with self.assertRaises(ValueError) as caught:
                    rule(function, (1.0, 1.0))
                messages.append(str(caught.exception))
            self.assertEqual(messages[0], messages[1])
        for function in (nowhere, Together(nowhere)):
            with self.assertRaisesRegex(ValueError, "no value"):
                central_hessian(function, (1.0, 1.0))

    def test_other_errors_are_passed_on(self) -> None:
        """An error that says nothing about the domain ends the derivative."""

        def broken(x: Point) -> float:
            raise KeyError("a mistake in the function")

        for rule in (central_gradient, settled_gradient, central_hessian):
            for function in (broken, Together(broken)):
                with self.assertRaises(KeyError):
                    rule(function, (1.0, 1.0))

    def test_gradients_at_many_points(self) -> None:
        """A block of points has the numbers and counts of single ones."""
        stream = random.Random(8)
        points = [tuple(stream.gauss(0.0, 1.0) for _ in range(3)) for _ in range(9)]
        for settled in (False, True):
            rule = settled_gradient if settled else central_gradient
            for step in (None, 1e-5):
                with self.subTest(settled=settled, step=step):
                    one, many = Counted(bent), Together(bent)
                    expected = [
                        (one(x), rule(one, x, relative_step=step)[0]) for x in points
                    ]
                    for function in (bent, many):
                        found = values_and_gradients(
                            function, iter(points), relative_step=step, settled=settled
                        )
                        self.assertEqual(bits(list(found)), bits(expected))
                    self.assertEqual(many.runs, one.runs)
                    self.assertLessEqual(len(many.asked), 3)
                    # Only the search for another step asks one by one.
                    self.assertLess(len(many.alone), 0.1 * many.runs)
        self.assertEqual(list(values_and_gradients(Together(bent), [])), [])

    def test_a_tensor_train_asks_for_lines(self) -> None:
        """The cross approximation uses the points it is given together."""
        rules = [uniform_gauss_rule(5)] * 3
        many = Together(bent)
        expected = fit_function_train(bent, rules)
        found = fit_function_train(many, rules)
        self.assertEqual(found.evaluations, expected.evaluations)
        self.assertEqual(bits(found.train.cores), bits(expected.train.cores))
        self.assertEqual((many.runs, many.alone), (expected.evaluations, []))


if __name__ == "__main__":
    unittest.main()
