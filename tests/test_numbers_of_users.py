"""Arrays, numbers of NumPy and whole numbers reach the kernels (ADR-0730).

The results have to be those of the same numbers as floats of Python, and they have to
be floats of Python. What is no plain array of numbers, such as a masked array, must not
be read behind the back of the function.
"""

from __future__ import annotations

import math
import random
import unittest
from array import array
from collections.abc import Callable
from fractions import Fraction
from functools import partial
from typing import Any

import test_kernels as cases
from test_kernels import MODULE, needs_kernels, outcome

from uncertis.core import use_kernels, validation
from uncertis.core._plain import floats_by_the_first, floats_of, nested, plain
from uncertis.numerics.linalg import dense
from uncertis.numerics.transforms import fft, irfft, rfft
from uncertis.stats import descriptive

try:
    import numpy as np
except ImportError:  # the job of the workflow without other packages
    np = None  # type: ignore[assignment]

needs_numpy = unittest.skipIf(np is None, "NumPy is not installed")
MODES = ("off", "on", "check")


class Other(float):
    """A float of another type."""


def replaced(value: Any, change: Callable[[float], Any]) -> Any:
    """Return a nested argument with other numbers."""
    if type(value) is float:
        return change(value)
    if isinstance(value, list | tuple):
        return type(value)([replaced(v, change) for v in value])
    return value


def whole(value: float) -> float:
    """Return a whole number of moderate size as a float."""
    return float(round(value)) if abs(value) < 1e6 else 7.0


def as_integer(value: float) -> Any:
    """Return the integer that is equal to a whole number, but not for -0.0."""
    return value if math.copysign(1.0, value) < 0.0 == value else int(value)


def chosen(stream: random.Random, kinds: tuple[Any, ...], value: float) -> Any:
    """Return a number as one of several types."""
    return stream.choice(kinds)(value)


def in_arrays(value: Any) -> Any:
    """Return an argument with arrays instead of rectangular lists of floats."""
    if isinstance(value, list | tuple) and value:
        kinds = {type(v) for v in value}
        if kinds == {float}:
            return np.array(value)
        lengths = {len(v) for v in value if isinstance(v, list | tuple)}
        flat = [w for v in value if isinstance(v, list | tuple) for w in v]
        if (
            kinds <= {list, tuple}
            and len(lengths) == 1
            and set(map(type, flat)) == {float}
        ):
            return np.array(value)
    return value


#: Public functions, and arguments that they take
CALLS: dict[str, tuple[Callable[..., Any], tuple[Any, ...]]] = {
    "as_vector": (dense.as_vector, ((1.5, -2.0, 0.25),)),
    "as_matrix": (dense.as_matrix, (((1.5, 2.0), (-3.0, 0.5)),)),
    "symmetrize": (dense.symmetrize, (((1.5, 2.0), (2.0, 0.5)),)),
    "dot": (dense.dot, ((1.5, 2.0, 3.0), (0.1, 0.2, 0.3))),
    "matvec": (dense.matvec, (((1.5, 0.2), (0.3, 0.4)), (0.1, 0.7))),
    "matmul": (dense.matmul, (((1.5, 0.2), (0.3, 0.4)), ((0.1, 0.7), (0.9, 0.3)))),
    "sandwich": (dense.sandwich, (((1.5, 0.2),), ((2.1, 0.7), (0.7, 1.3)))),
    "quadratic_form": (dense.quadratic_form, (((2.1, 0.7), (0.7, 1.3)), (0.1, 0.9))),
    "cholesky": (dense.cholesky, (((2.1, 0.7), (0.7, 1.3)),)),
    "solve_lower": (dense.solve_lower, (((2.1, 0.0), (0.7, 1.3)), (0.1, 0.9))),
    "solve_upper": (dense.solve_upper, (((2.1, 0.7), (0.0, 1.3)), (0.1, 0.9))),
    "cholesky_solve": (dense.cholesky_solve, (((2.1, 0.0), (0.7, 1.3)), (0.1, 0.9))),
    "lu_solve": (dense.lu_solve, (((2.1, 0.7), (0.4, 1.3)), (0.1, 0.9))),
    "lu_solve_many": (
        dense.lu_solve_many,
        (((2.1, 0.7), (0.4, 1.3)), ((0.1, 0.9), (0.3, 0.2))),
    ),
    "inverse_spd": (dense.inverse_spd, (((2.1, 0.7), (0.7, 1.3)),)),
    "determinant": (dense.determinant, (((2.1, 0.7), (0.4, 1.3)),)),
    "symmetric_eigen": (dense.symmetric_eigen, (((2.1, 0.7), (0.7, 1.3)),)),
    "sample": (validation.coerce_finite_sample, ((0.1, 0.4, 0.2, 0.3, 0.5, 0.6),)),
    "long sample": (validation.coerce_finite_sample, (tuple([0.1] * 20),)),
    "mean": (descriptive.mean, ((0.1, 0.4, 0.2, 0.3, 0.5, 0.6),)),
    "variance": (descriptive.variance, ((0.1, 0.4, 0.2, 0.3, 0.5, 0.6),)),
    "median": (descriptive.median, ((0.1, 0.4, 0.2, 0.3, 0.5, 0.6),)),
    "rfft": (rfft, ((0.1, 0.4, 0.2, 0.3, 0.5, 0.6),)),
    "fft": (fft, ((0.1, 0.4, 0.2, 0.3, 0.5, 0.6, 0.7),)),
}


class PublicFunctions(unittest.TestCase):
    """The same results for the same numbers, in all modes."""

    def expect(
        self, change: Callable[[Any], Any], values: Callable[[Any], Any]
    ) -> None:
        """Compare every function on changed arguments with floats of the same value."""
        for name, (function, arguments) in CALLS.items():
            given = tuple(map(change, arguments))
            floats = tuple(map(values, arguments))
            with use_kernels("off"):
                expected = outcome(lambda f=function, a=floats: f(*a))
            self.assertNotEqual(expected[0], "raised", name)
            for mode in MODES:
                with self.subTest(function=name, mode=mode), use_kernels(mode):
                    self.assertEqual(
                        outcome(lambda f=function, a=given: f(*a)), expected
                    )

    def test_floats_of_another_type(self) -> None:
        """The first number decides, or all are read; the result is plain."""
        for name, (function, arguments) in CALLS.items():
            given = replaced(arguments, Other)
            with use_kernels("off"):
                expected = outcome(lambda f=function, a=arguments: f(*a))
            for mode in MODES:
                with self.subTest(function=name, mode=mode), use_kernels(mode):
                    self.assertEqual(
                        outcome(lambda f=function, a=given: f(*a)), expected
                    )

    def test_whole_numbers(self) -> None:
        """An integer counts as the float of the same value."""
        scaled = {
            name: (f, replaced(a, lambda v: float(round(10.0 * v))))
            for name, (f, a) in CALLS.items()
        }
        for name, (function, arguments) in scaled.items():
            with use_kernels("off"):
                expected = outcome(lambda f=function, a=arguments: f(*a))
            given = replaced(arguments, int)
            for mode in MODES:
                with self.subTest(function=name, mode=mode), use_kernels(mode):
                    self.assertEqual(
                        outcome(lambda f=function, a=given: f(*a)), expected
                    )

    @needs_numpy
    def test_arrays(self) -> None:
        """Every type of number that an array of NumPy can hold, and every layout."""
        self.expect(np.array, lambda a: a)
        self.expect(lambda a: np.array(a, order="F"), lambda a: a)
        self.expect(lambda a: np.array([a, a])[1], lambda a: a)
        self.expect(lambda a: np.repeat(np.array(a), 2, axis=-1)[..., ::2], lambda a: a)
        self.expect(lambda a: replaced(a, np.float64), lambda a: a)
        rounded = lambda a: replaced(a, lambda v: float(np.float32(v)))  # noqa: E731
        self.expect(lambda a: np.array(a, dtype=np.float32), rounded)
        self.expect(lambda a: np.array(a, dtype=">f8"), lambda a: a)
        for kind in ("int8", "int16", "int32", "int64", "uint8", "uint32", "uint64"):
            with self.subTest(kind=kind):
                self.expect(
                    lambda a, k=kind: np.array(np.abs(np.array(a)) * 10, dtype=k),
                    lambda a: replaced(a, lambda v: float(int(abs(v) * 10))),
                )

    def test_arrays_of_the_standard_library(self) -> None:
        """Vectors only; there is no array of the standard library for a matrix."""
        for name in (
            "as_vector",
            "dot",
            "long sample",
            "mean",
            "variance",
            "rfft",
            "fft",
        ):
            function, arguments = CALLS[name]
            given = tuple(array("d", a) for a in arguments)
            with use_kernels("off"):
                expected = outcome(lambda f=function, a=arguments: f(*a))
            for mode in MODES:
                with self.subTest(function=name, mode=mode), use_kernels(mode):
                    self.assertEqual(
                        outcome(lambda f=function, a=given: f(*a)), expected
                    )

    @needs_numpy
    def test_signals_with_complex_numbers(self) -> None:
        """Arrays of complex numbers, and lists of them."""
        signal = [complex(math.sin(k), 0.1 * k) for k in range(12)]
        half = (1.0, 2.0 + 1.0j, 0.5 - 0.25j, 3.0)
        for given in (
            np.array(signal),
            list(map(np.complex128, signal)),
            np.array([signal, signal]).T[:, 0],
        ):
            for mode in MODES:
                with self.subTest(kind=type(given), mode=mode), use_kernels(mode):
                    self.assertEqual(
                        outcome(lambda g=given: fft(g)), outcome(lambda: fft(signal))
                    )
                    self.assertEqual(
                        outcome(lambda: irfft(np.array(half), 6)),
                        outcome(lambda: irfft(half, 6)),
                    )
        for mode in MODES:
            with use_kernels(mode):
                self.assertEqual(
                    fft(np.array(signal, dtype=np.complex64)),
                    fft([complex(np.complex64(v)) for v in signal]),
                )

    @needs_numpy
    def test_products_of_small_types(self) -> None:
        """A product is not rounded to 32 bits, and whole numbers do not overflow."""
        a = np.array([[1.1, 2.3], [3.7, 0.9]], dtype=np.float32)
        large = np.array([2**62, 2**62], dtype=np.int64)
        for mode in MODES:
            with self.subTest(mode=mode), use_kernels(mode):
                self.assertEqual(
                    dense.matmul(a, a), dense.matmul(a.tolist(), a.tolist())
                )
                self.assertEqual(dense.dot(large, large), 2.0**125)

    @needs_numpy
    def test_special_arrays_are_not_read(self) -> None:
        """Hidden entries of a masked array never become part of a result."""
        masked = np.ma.masked_array([1.0, 2.0, 4.0], mask=[False, True, False])
        square = np.matrix([[2.0, 1.0], [1.0, 3.0]])
        calls: list[Callable[[], Any]] = [
            lambda: descriptive.mean(masked),
            lambda: dense.as_vector(masked),
            lambda: dense.as_matrix(square),
            lambda: dense.as_vector(np.array([1.0, math.nan])),
            lambda: dense.as_vector(np.array([True, False])),
            lambda: dense.as_vector(np.array([1.0, "2.0"], dtype=object)),
            lambda: dense.as_vector(np.array(3.0)),
            lambda: dense.as_matrix(np.zeros((2, 2, 2))),
            lambda: dense.as_matrix(np.zeros((0, 2))),
            lambda: dense.cholesky(np.array([[1.0, 2.0], [2.0, 1.0]])),
            lambda: rfft(np.array([1.0, math.inf])),
            lambda: rfft(np.array([])),
        ]
        for k, call in enumerate(calls):
            found = []
            for mode in MODES:
                with use_kernels(mode):
                    found.append(outcome(call))
            with self.subTest(call=k):
                self.assertEqual(found[0][0], "raised")
                self.assertEqual(found, found[:1] * 3)

    def test_text_and_large_integers(self) -> None:
        """What float() reads as well, but the function refuses."""
        for vector in (("1.0", "2.0"), (1.0, 10**400), (True, 2.0), (1.0, None)):
            found = []
            for mode in MODES:
                with use_kernels(mode):
                    found.append(outcome(lambda v=vector: dense.as_vector(v)))
                    found.append(outcome(lambda v=vector: dense.cholesky((v, v))))
            with self.subTest(vector=str(vector)[:20]):
                self.assertEqual(found[0][0], "raised")
                self.assertEqual(found, found[:2] * 3)


@needs_kernels
class KernelsWithOtherNumbers(unittest.TestCase):
    """Every kernel that may read other numbers does, with the bits of the function."""

    def readers(self) -> list[Any]:
        """Return the wrappers of all kernels that read other numbers."""
        reading = MODULE.kernel_numbers()
        return [
            w
            for w in MODULE.wrappers
            if reading.get(w.kernel) and w.kernel in cases.ARGUMENTS
        ]

    def agree(self, change: Callable[[Any], Any], before: Callable[[Any], Any]) -> None:
        """Compare the kernels with the functions; they have to answer."""
        for wrapper in self.readers():
            make = cases.ARGUMENTS[wrapper.kernel]
            taken = wrapper.taken
            with self.subTest(kernel=wrapper.kernel, module=wrapper.__module__):
                for seed in range(80):
                    arguments = tuple(map(before, cases.made(make, seed)))
                    given = partial(lambda a: tuple(map(change, a)), arguments)
                    with use_kernels("off"):
                        expected = outcome(lambda w=wrapper, g=given: w(*g()))
                    for mode in ("on", "check"):
                        with use_kernels(mode):
                            self.assertEqual(
                                outcome(lambda w=wrapper, g=given: w(*g())), expected
                            )
                self.assertGreater(wrapper.taken - taken, 40)

    @needs_numpy
    def test_numbers_of_numpy(self) -> None:
        """Lists of numbers of the type float64."""
        self.agree(lambda a: replaced(a, np.float64), lambda a: a)

    @needs_numpy
    def test_arrays_of_numpy(self) -> None:
        """Vectors and matrices in arrays."""
        self.agree(in_arrays, lambda a: a)

    def test_whole_numbers(self) -> None:
        """Integers of Python in lists."""
        self.agree(lambda a: replaced(a, as_integer), lambda a: replaced(a, whole))

    def test_mixtures(self) -> None:
        """Some numbers of other types among floats: all modes agree."""
        for wrapper in self.readers():
            make = cases.ARGUMENTS[wrapper.kernel]
            with self.subTest(kernel=wrapper.kernel):
                for seed in range(60):
                    stream = random.Random(seed)
                    kinds: tuple[Any, ...] = (float, float, Other, as_integer)
                    if np is not None:
                        kinds += (np.float64, np.float32)
                    given = [
                        replaced(replaced(a, whole), partial(chosen, stream, kinds))
                        for a in cases.made(make, seed)
                    ]
                    found = []
                    for mode in MODES:
                        with use_kernels(mode):
                            found.append(outcome(lambda w=wrapper, g=given: w(*g)))
                    self.assertEqual(found, found[:1] * 3)


@needs_kernels
class Refusals(unittest.TestCase):
    """A kernel that knows why there is no result raises the error of the function."""

    def test_the_same_error_at_once(self) -> None:
        """The function does not run again, except for the comparison."""
        singular = ((1.0, 2.0), (2.0, 4.0))
        for function, arguments in (
            (dense.cholesky, (((1.0, 2.0), (2.0, 1.0)),)),
            (dense.cholesky, (((0.0,),),)),
            (dense.inverse_spd, (((1.0, 2.0), (2.0, 1.0)),)),
            (dense._lu_solve_with_floor, (singular, (1.0, 1.0), 0.0)),
            (dense._lu_solve_many_with_floor, (singular, ((1.0, 1.0),), 0.0)),
        ):
            with self.subTest(function=function.__name__):
                with use_kernels("off"):
                    expected = outcome(lambda f=function, a=arguments: f(*a))
                self.assertEqual(expected[0], "raised")
                for mode in ("on", "check"):
                    before = function.taken, function.declined
                    with use_kernels(mode):
                        found = outcome(lambda f=function, a=arguments: f(*a))
                    self.assertEqual(found, expected)
                    after = function.taken, function.declined
                    self.assertEqual(after, (before[0] + 1, before[1]))

    def test_a_small_pivot_is_no_refusal(self) -> None:
        """A matrix has a factor as long as its pivots are above zero."""
        for small in (1e-13, 1e-40, 5e-300, 0.0, -1e-40, math.nan):
            matrix = ((1.0, 0.0, 0.0), (0.0, small, 0.0), (0.0, 0.0, 2.0))
            with self.subTest(pivot=small):
                found = []
                for mode in MODES:
                    with use_kernels(mode):
                        found.append(outcome(lambda m=matrix: dense.cholesky(m)))
                self.assertEqual(repr(found), repr(found[:1] * 3))
                self.assertEqual(found[0][0] == "raised", not small > 0.0)

    def test_a_wrong_result_for_other_numbers_is_found(self) -> None:
        """The checked mode looks at the second attempt of a kernel as well."""
        from uncertis.core.kernels import KernelMismatchError

        def function(left: Any, right: Any) -> float:
            return 1.0 + sum(a * b for a, b in zip(left, right, strict=True))

        wrapped = MODULE.wrap("dot_unchecked", function)
        MODULE.wrappers.pop()
        for numbers in ((1.0, 2.0), (1, 2), array("d", [1.0, 2.0])):
            with self.subTest(numbers=numbers):
                with use_kernels("on"):
                    self.assertEqual(wrapped(numbers, (3.0, 4.0)), 11.0)
                with use_kernels("check"), self.assertRaises(KernelMismatchError):
                    wrapped(numbers, (3.0, 4.0))

    def test_a_wrong_text_is_found(self) -> None:
        """The checked mode compares the type and the text of the error."""
        from uncertis.core.kernels import KernelMismatchError

        def function(matrix: Any) -> Any:
            raise ValueError("no factor")

        def result(matrix: Any) -> Any:
            return ((1.0,),)

        bad = ((-1.0,),)
        for wrapped in (
            MODULE.wrap("cholesky", function, ValueError("no root")),
            MODULE.wrap("cholesky", function, TypeError("no factor")),
            MODULE.wrap("cholesky", result, ValueError("no factor")),
        ):
            with use_kernels("check"), self.assertRaises(KernelMismatchError):
                wrapped(bad)
        silent = MODULE.wrap("cholesky", result)  # without a text the function runs
        with use_kernels("on"):
            self.assertEqual(silent(bad), ((1.0,),))
        right = MODULE.wrap("cholesky", function, ValueError("no factor"))
        with use_kernels("check"), self.assertRaisesRegex(ValueError, "^no factor$"):
            right(bad)
        with self.assertRaises(TypeError):
            MODULE.wrap("cholesky", function, "no factor")
        del MODULE.wrappers[-5:]

    def test_the_cause_of_an_error(self) -> None:
        """An error that has a cause in the function has it in the kernel."""
        from uncertis.core.kernels import KernelMismatchError, kernel_answers
        from uncertis.uq.surrogates import gaussian_process

        if not kernel_answers("gp_likelihood"):
            self.skipTest("there is no such kernel")
        likelihood = gaussian_process._likelihood_parts
        points = ((0.0,), (0.0,))
        arguments = (points, (1.0, 2.0), (1.0,), 1.0, 0.0, "squared_exponential")
        found = []
        for mode in MODES:
            before = likelihood.taken
            with use_kernels(mode), self.assertRaises(ValueError) as caught:
                likelihood(*arguments)
            self.assertEqual(likelihood.taken - before, int(mode != "off"))
            cause = caught.exception.__cause__
            found.append((str(caught.exception), type(cause), str(cause)))
        self.assertEqual(found, found[:1] * 3)
        self.assertIs(found[0][1], ValueError)

        def without(matrix: Any) -> Any:
            raise ValueError("no factor")

        refusal = ValueError("no factor")
        refusal.__cause__ = ValueError("a reason")
        wrapped = MODULE.wrap("cholesky", without, refusal)
        MODULE.wrappers.pop()
        with use_kernels("check"), self.assertRaises(KernelMismatchError):
            wrapped(((-1.0,),))


class Reading(unittest.TestCase):
    """The functions that read numbers of other types."""

    def test_what_stays_as_it_is(self) -> None:
        """Only arrays are changed by one function, only other numbers by the others."""
        for value in ((1.0, 2.0), [1, 2], "text", None, array("d", [1.0])):
            self.assertIs(plain(value), value)
        self.assertEqual(floats_of((1, 2.5, Other(3.0))), (1.0, 2.5, 3.0))
        for numbers in ((True, 1.0), (1.0, 10**400), (1.0, "2"), (1.0, 1j)):
            self.assertIs(floats_of(numbers), numbers)
        for value in ((), ((),), (1.0, 2), ((1.0, 2), (3, 4)), "ab", None):
            self.assertIs(floats_by_the_first(value), value)
        self.assertEqual(
            floats_by_the_first([[1, 2], (3.5, 4)]), ((1.0, 2.0), (3.5, 4.0))
        )
        self.assertEqual(floats_by_the_first([["1"], ["2"]]), (("1",), ("2",)))

    @needs_numpy
    def test_arrays(self) -> None:
        """Numbers become numbers of Python, truth values and masks stay."""
        read = (
            (np.array([[1.5, 2.0]]), [[1.5, 2.0]]),
            (np.array([1, 2], np.int32), [1.0, 2.0]),
            (np.array([1.5], np.float32), [1.5]),
            (np.array([1.0 + 2.0j]), [1.0 + 2.0j]),
            (np.array([Fraction(1, 3), None]), [Fraction(1, 3), None]),
        )
        for value, expected in read:
            with self.subTest(kind=value.dtype):
                self.assertEqual(plain(value), expected)
                self.assertEqual(
                    [type(v) for v in plain(value)], [type(v) for v in expected]
                )
        groups = [np.array([1.0, 2.0]), (np.array([3.0]), [4.0, np.array([5.0])])]
        self.assertEqual(nested(groups), [[1.0, 2.0], [[3.0], [4.0, [5.0]]]])
        row = (1.0, 2.0)
        self.assertIs(nested(row), row)
        for value in (
            np.array([True]),
            np.array(["1"]),
            np.array([1.0], np.longdouble),
            np.ma.masked_array([1.0, 2.0], [False, True]),
        ):
            with self.subTest(kind=value.dtype):
                self.assertIs(plain(value), value)


if __name__ == "__main__":
    unittest.main()
