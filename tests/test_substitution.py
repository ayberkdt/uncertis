"""Functions that are written with ``math``, for numbers that are more than a value."""

from __future__ import annotations

import functools
import importlib
import math
import statistics
import struct
import sys
import tempfile
import unittest
import warnings
from collections.abc import Callable, Sequence
from functools import partial
from math import exp
from math import log as logarithm
from pathlib import Path
from types import FunctionType
from typing import Any

from uncertis.numerics import (
    AutodiffUnsupportedError,
    RecordedFunction,
    admath,
    gradient,
    recorded,
    reverse_gradient,
    with_admath,
)
from uncertis.numerics.autodiff import substitution

#: One, two and more arguments with a float as their result, besides special values.
ONE = (
    *("acos", "acosh", "asin", "asinh", "atan", "atanh", "cbrt", "cos", "cosh"),
    *("degrees", "erf", "erfc", "exp", "exp2", "expm1", "fabs", "gamma", "lgamma"),
    *("log", "log10", "log1p", "log2", "radians", "sin", "sinh", "sqrt", "tan"),
    *("tanh", "ulp"),
)
TWO = (
    *("atan2", "copysign", "fmod", "hypot", "log", "nextafter", "pow", "remainder"),
    *("fmax", "fmin", "isclose"),
)
#: Tests of one number; the last three came with Python 3.15.
TESTS = ("isfinite", "isinf", "isnan", "isnormal", "issubnormal", "signbit")
SPECIAL = (
    *(0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 3.0, 1e-300, 5e-324, 1e300, -1e300),
    *(math.inf, -math.inf, math.nan, 0.1, 0.7, 1.5, 709.0, 710.0, -745.0, 171.5),
)
#: With these, the derivatives have a rule.
SMOOTH = (
    *("acos", "asin", "atan", "cos", "cosh", "erf", "erfc", "exp", "expm1"),
    *("degrees", "radians", "fabs", "lgamma", "log", "log10", "log1p", "log2"),
    *("sin", "sinh", "sqrt", "tan", "tanh"),
)
SCALE = 2.0
KINDS = [True, True, False]


def outcome(work: Callable[[], Any]) -> Any:
    """Return the bits of a result, or the type and the text of the error."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            found = work()
    except (ArithmeticError, ValueError, TypeError) as error:
        return type(error), str(error)
    numbers = found if isinstance(found, tuple) else (found,)
    return [struct.pack("d", v if v == v else math.nan) for v in numbers]


def called(name: str, count: int) -> Callable[[Sequence[Any]], Any]:
    """Return a function that says ``math.<name>`` in its code."""
    arguments = ", ".join(f"x[{k}]" for k in range(count))
    scope = {"math": math, "__name__": __name__}
    exec(f"def function(x):\n    return math.{name}({arguments})\n", scope)
    return scope["function"]  # type: ignore[return-value]


# -- Functions with the names of this module -------------------------------------------


def scaled(x: Sequence[Any]) -> Any:
    """Use a constant and two names of the module."""
    return SCALE * exp(x[0]) + logarithm(x[1])


def twice(x: Sequence[Any]) -> Any:
    """Call another function of the module."""
    return 2.0 * scaled(x)


def power_by_steps(x: Any, count: int) -> Any:
    """Call itself."""
    return 1.0 if count == 0 else x * math.cos(power_by_steps(x, count - 1))


def even(x: Any, count: int) -> Any:
    """Call a function that calls this one."""
    return math.sin(x) if count == 0 else odd(x * 1.5, count - 1)


def odd(x: Any, count: int) -> Any:
    """Call a function that calls this one."""
    return math.cos(x) if count == 0 else even(x * 0.5, count - 1)


def with_defaults(x: Sequence[Any], f: Any = math.exp, *, g: Any = math.sin) -> Any:
    """Find functions of ``math`` in the defaults."""
    return f(x[0]) + g(x[1])


def with_local_imports(x: Sequence[Any]) -> Any:
    """Import inside of the function."""
    import math as m
    from math import atan2, sqrt

    return m.exp(x[0]) + sqrt(x[1]) + atan2(x[0], x[1])


def checked(x: Sequence[Any]) -> Any:
    """Convert and check numbers, as careful code does."""
    first = float(x[0])
    if not isinstance(first, float) or not isinstance(x[1], int | float):
        raise TypeError("a number is needed")
    if not math.isfinite(first) or math.isnan(x[1]) or math.isinf(x[1]):
        raise ValueError("a finite number is needed")
    return float(first * float(x[1])) + float(3) + float("0.5")


def added(x: Sequence[Any]) -> tuple[Any, ...]:
    """Add in all ways."""
    terms = [x[0], 1e16, x[1], -1e16, x[0] * x[1], 0.1]
    products = (terms[0:3], terms[3:6])
    return (
        sum(terms),
        sum(terms, 0.3),
        sum((v * v for v in x), x[1]),
        sum([x[0], 1, x[1], 2]),
        math.fsum(terms),
        math.prod(x),
        math.prod(terms[3:], start=x[1]),
        math.dist(x, (0.3, 0.4)),
        math.hypot(*x, 0.5),
        getattr(math, "sumprod", lambda p, q: sum(map(float.__mul__, p, q)))(*products)
        if hasattr(math, "sumprod")
        else 0.0,
        sum([]) + x[0],
    )


def split(x: Sequence[Any]) -> tuple[Any, ...]:
    """Take numbers apart."""
    fraction, whole = math.modf(x[0] * 7.0)
    return fraction, whole, math.ldexp(x[1], 3), x[0] % 0.25, x[1] // 0.1


class Beam:
    """An object that can be called, with a method."""

    def __init__(self, width: float) -> None:
        """Keep a number."""
        self.width = width

    def __call__(self, x: Sequence[Any]) -> Any:
        """Return a number."""
        return self.width * math.exp(x[0]) * x[1]

    def bend(self, x: Sequence[Any]) -> Any:
        """Return another number."""
        return self.width * math.sin(x[0]) + x[1]


def decorated(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return a function around another one."""

    @functools.wraps(function)
    def around(*arguments: Any) -> Any:
        return function(*arguments) + math.cosh(arguments[0][0])

    return around


@decorated
def inside(x: Sequence[Any]) -> Any:
    """Return a number."""
    return math.tanh(x[0] * x[1])


def closed() -> Callable[[Sequence[Any]], Any]:
    """Return a function that finds others around it."""
    factor, sine = 1.5, math.sin

    def helper(value: Any) -> Any:
        return factor * sine(value)

    def function(x: Sequence[Any]) -> Any:
        return helper(x[0]) + helper(x[1])

    return function


LAWS = {"power": lambda v: math.pow(v, 1.5), "wave": math.sin, "scale": 3.0}


def from_a_table(x: Sequence[Any], laws: Any = (math.exp, scaled)) -> Any:
    """Look functions up in a dictionary and in a tuple."""
    first, second = laws
    wave: Any = LAWS["wave"]
    power: Any = LAWS["power"]
    return power(x[0]) * LAWS["scale"] + wave(x[1]) + first(x[0]) * second(x)


def from_a_list() -> Callable[[Sequence[Any]], Any]:
    """Return a function with a list of functions around it."""
    parts = [math.cos, lambda v: math.exp(-v), abs]
    return lambda x: sum(part(x[k % 2]) for k, part in enumerate(parts))


FUNCTIONS: dict[str, Callable[[Sequence[Any]], Any]] = {
    "dictionary": from_a_table,
    "list": from_a_list(),
    "names": scaled,
    "calls": twice,
    "itself": lambda x: power_by_steps(x[0], 5) + x[1],
    "each other": lambda x: even(x[0], 6) + odd(x[1], 5),
    "defaults": with_defaults,
    "partial": partial(with_defaults, g=math.cos),
    "positions": partial(lambda f, x: f(x[0]) * f(x[1]), math.atan),
    "local imports": with_local_imports,
    "checks": checked,
    "sums": added,
    "parts": split,
    "object": Beam(2.5),
    "method": Beam(0.5).bend,
    "decorator": inside,
    "closure": closed(),
}
POINTS = ((0.3, 0.7), (0.31, 0.72), (1.25, 0.1), (0.05, 2.5), (0.3, 0.7), (2.0, 3.0))


class Rules(unittest.TestCase):
    """Every function of ``math`` that returns floats."""

    def test_all_functions_are_known(self) -> None:
        """The others return integers or several kinds of results."""
        others = {
            *("ceil", "comb", "factorial", "floor", "gcd", "isqrt", "lcm", "perm"),
            *("trunc", "frexp"),
        }
        names = {n for n in dir(math) if callable(getattr(math, n)) and n[0] != "_"}
        replaced = {n for n in names if n in substitution._RULES}
        self.assertEqual(names - replaced - others, set())

    def test_floats_have_the_same_results_and_errors(self) -> None:
        """What takes the place of a function is that function for floats."""
        for name in (*ONE, *TESTS):
            if not hasattr(math, name):
                continue
            function = called(name, 1)
            copy = with_admath(function)
            self.assertIsNot(copy, function)
            for x in SPECIAL:
                with self.subTest(name=name, x=x):
                    expected = outcome(partial(function, (x,)))
                    found = outcome(partial(copy, (x,)))
                    if isinstance(expected, tuple):  # The texts of errors may differ.
                        expected, found = expected[0], found[0]
                    self.assertEqual(found, expected)

    def test_records_have_the_same_results_and_errors(self) -> None:
        """A function of ``math`` is one operation of a record, or a call."""
        for name, count in [*((n, 1) for n in (*ONE, *TESTS)), *((n, 2) for n in TWO)]:
            if not hasattr(math, name):
                continue
            function = called(name, count)
            record = recorded(function, count)
            usual = tuple([0.5 + 0.25 * k for k in range(count)])
            if name == "acosh":
                usual = (1.5,)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertEqual(record(usual), function(usual), name)
            self.assertEqual(record.report().paths, 1, name)
            others = SPECIAL if count == 1 else SPECIAL[::2]
            for x in others:
                for y in others if count == 2 else (0.0,):
                    point = (x, y)[:count]
                    with self.subTest(name=name, point=point):
                        self.assertEqual(
                            outcome(partial(record, point)),
                            outcome(partial(function, point)),
                        )

    def test_what_came_with_python_3_15(self) -> None:
        """Derivatives go through the larger number, and tests are comparisons."""
        larger, smaller = substitution._larger, substitution._smaller
        for function, expected in (
            (lambda x: larger(2.0 * x[0], x[1]), (2.0, 0.0)),
            (lambda x: larger(x[1], 2.0 * x[0]), (2.0, 0.0)),
            (lambda x: smaller(2.0 * x[0], x[1]), (0.0, 1.0)),
            (lambda x: smaller(x[1] * x[0], math.nan), (1.5, 1.0)),
            (lambda x: larger(math.nan, x[1] * x[0]), (1.5, 1.0)),
        ):
            for slopes in (gradient, reverse_gradient):
                self.assertEqual(tuple(slopes(function, (1.0, 1.5))), expected)

        def tested(x: Sequence[Any]) -> Any:
            """Use the outcome of all tests as factors."""
            normal = substitution._is_normal(x[0])
            tiny = substitution._is_subnormal(x[0])
            minus = substitution._has_minus(x[0])
            return x[1] * (1.0 + normal + 2.0 * tiny + 4.0 * minus)

        for value, factor in (
            *((1.5, 2.0), (-1.5, 6.0), (0.0, 1.0), (-0.0, 5.0), (5e-324, 3.0)),
            *((-1e-310, 7.0), (2.0**-1022, 2.0), (-math.inf, 5.0), (math.nan, 1.0)),
        ):
            with self.subTest(value=value):
                self.assertEqual(tested((value, 2.0)), 2.0 * factor)
                for slopes in (gradient, reverse_gradient):
                    if math.isfinite(value):
                        self.assertEqual(slopes(tested, (value, 2.0))[1], factor)

    def test_gradients_have_the_rules_of_admath(self) -> None:
        """Both modes of differentiation go through a copy."""
        for name in SMOOTH:
            function = with_admath(called(name, 1))
            with self.subTest(name=name):
                (slope,) = gradient(function, (0.4,))
                step = 1e-6
                expected = (
                    getattr(math, name)(0.4 + step) - getattr(math, name)(0.4 - step)
                ) / (2.0 * step)
                self.assertAlmostEqual(slope, expected, delta=1e-7 * abs(expected))
                self.assertEqual(reverse_gradient(function, (0.4,)), (slope,))
        product = with_admath(lambda x: math.pow(x[0], x[1]) * math.dist(x, (0.0, 0.0)))
        by_hand = gradient(lambda x: x[0] ** x[1] * admath.hypot(*x), (1.5, 2.5))
        for found, value in zip(gradient(product, (1.5, 2.5)), by_hand, strict=True):
            self.assertAlmostEqual(found, value, places=12)

    def test_functions_without_a_rule(self) -> None:
        """A record calls them; there are no derivatives."""
        for name in ("gamma", "fmod", "cbrt", "asinh"):
            function = called(name, 2 if name == "fmod" else 1)
            with self.assertRaises((AutodiffUnsupportedError, TypeError)):
                gradient(with_admath(function), (0.7, 0.3)[: 1 + (name == "fmod")])

    def test_comparisons_with_tolerances(self) -> None:
        """``isclose`` consists of comparisons; each outcome is a path."""

        def function(x: Sequence[Any]) -> Any:
            near = math.isclose(x[0], x[1], rel_tol=1e-3, abs_tol=1e-4)
            return x[0] if near else -x[1]

        record = recorded(function, 2)
        points = [
            *((1.0, 1.0), (1.0, 1.0005), (1.0, 1.1), (1e-5, 2e-5), (-1.0, 1.0)),
            *((math.inf, math.inf), (math.inf, 1.0), (1.0, -math.inf), (0.0, 1e-3)),
            *((math.nan, 1.0), (1000.0, 1000.5), (1000.0, 1002.0), (1.0011, 1.0)),
        ]
        for _ in range(3):
            for point in points:
                self.assertEqual(
                    outcome(partial(record, point)), outcome(partial(function, point))
                )
        self.assertEqual(record.report().refusals, {})
        with self.assertRaisesRegex(ValueError, "non-negative"):
            with_admath(lambda x: math.isclose(x[0], 1.0, abs_tol=x[0]))((-1.0,))

    def test_errors_of_the_replacements(self) -> None:
        """They are those of ``math``."""
        cases: list[Callable[[Sequence[Any]], Any]] = [
            lambda x: math.dist(x, (1.0,)),
            lambda x: math.pow(-x[0], 0.5),
            lambda x: math.isclose(x[0], x[1], rel_tol=-x[0]),
            lambda x: math.ldexp(x[0], 5000),
            lambda x: sum(["a"], x[0]),
        ]
        if hasattr(math, "sumprod"):
            cases.append(lambda x: math.sumprod(x, (1.0,)))
        for function in cases:
            expected = outcome(partial(function, (0.5, 0.25)))
            self.assertIsInstance(expected, tuple)
            self.assertEqual(
                outcome(partial(recorded(function, 2), (0.5, 0.25))), expected
            )


class Copies(unittest.TestCase):
    """Where a copy finds ``math``, and what it leaves alone."""

    def test_records_of_functions_with_math(self) -> None:
        """All of them have a record with the same bits."""
        for name, function in FUNCTIONS.items():
            with self.subTest(name=name), warnings.catch_warnings():
                warnings.simplefilter("error")
                record = recorded(function, 2)
                for point in POINTS:
                    self.assertEqual(
                        outcome(partial(record, point)),
                        outcome(partial(function, point)),
                    )
                self.assertGreater(record.report().answered, 0)
                self.assertEqual(record.report().refusals, {})

    def test_floats_have_the_same_bits(self) -> None:
        """A copy may be used in the place of the function."""
        for name, function in FUNCTIONS.items():
            copy = with_admath(function)
            for point in POINTS:
                with self.subTest(name=name, point=point):
                    self.assertEqual(copy(point), function(point))

    def test_the_original_is_not_changed(self) -> None:
        """Neither the function nor its module nor ``math``."""
        before = (dict(globals()), vars(math).copy(), twice.__globals__["exp"])
        with_admath(twice)
        with_admath(with_defaults)
        self.assertEqual(dict(globals()), before[0])
        self.assertEqual(vars(math), before[1])
        self.assertIs(exp, math.exp)
        self.assertEqual(with_defaults.__defaults__, (math.exp,))
        self.assertEqual(with_defaults.__kwdefaults__, {"g": math.sin})
        with self.assertRaises(TypeError):
            gradient(twice, (0.3, 0.7))

    def test_functions_that_need_no_copy(self) -> None:
        """They are returned as they are."""
        for function in (
            lambda x: x[0] * x[1],
            lambda x: admath.sin(x[0]),
            statistics.NormalDist().cdf,
            len,
            Beam,
            admath.exp,
            partial(pow, 2),
        ):
            self.assertIs(with_admath(function), function)

    def test_a_copy_looks_like_the_function(self) -> None:
        """Its name, its text and its attributes are those of the function."""

        def function(x: Any) -> Any:
            """Return a number."""
            return math.exp(x)

        function.unit = "metre"  # type: ignore[attr-defined]
        copy: Any = with_admath(function)
        self.assertEqual(
            (copy.__name__, copy.__qualname__, copy.__doc__, copy.__module__),
            (
                function.__name__,
                function.__qualname__,
                function.__doc__,
                function.__module__,
            ),
        )
        self.assertEqual(copy.unit, "metre")

    def test_a_cell_that_changes(self) -> None:
        """A function and its copy share the numbers around them."""
        factor = 2.0

        def function(x: Any) -> Any:
            return factor * math.exp(x)

        copy = with_admath(function)
        self.assertEqual(copy(0.0), 2.0)
        factor = 3.0
        self.assertEqual(copy(0.0), 3.0)

    def test_a_list_that_changes(self) -> None:
        """A list without functions is shared, one with functions is looked at anew."""
        numbers, functions = [2.0], [math.exp]

        def function(x: Any) -> Any:
            return numbers[0] * functions[0](x[0])

        record = recorded(function, 1)
        self.assertEqual(record((0.0,)), 2.0)
        self.assertEqual(with_admath(function)((0.0,)), 2.0)
        numbers[0] = 3.0
        self.assertEqual(with_admath(function)((0.0,)), 3.0)
        functions[0] = math.sin
        self.assertEqual(with_admath(function)((0.5,)), 3.0 * math.sin(0.5))
        long = [math.exp] * 65
        table = with_admath(lambda x: long[0](x[0]) + math.sin(x[0]))
        self.assertIs(table.__closure__[0].cell_contents, long)  # type: ignore[index]

    def test_an_empty_cell(self) -> None:
        """The function may be copied before all names around it exist."""

        def function(x: Any) -> Any:
            return later * math.exp(x)

        copy = with_admath(function)
        with self.assertRaises(NameError):
            copy(0.0)
        later = 2.0
        self.assertEqual(copy(0.0), 2.0)

    def test_a_long_chain_of_calls(self) -> None:
        """Three thousand functions that call each other need no recursion."""
        lines = [f"def f{k}(x):\n    return g(x, f{k + 1})\n" for k in range(3000)]
        text = "import math\ndef g(x, f):\n    return x\n" + "".join(lines)
        text += "def f3000(x):\n    return math.exp(x)\n"
        scope: dict[str, Any] = {"__name__": "chain"}
        exec(text, scope)
        copy = with_admath(scope["f0"])
        self.assertIsNot(copy, scope["f0"])
        last = copy.__globals__["f3000"]
        self.assertIsNot(last, scope["f3000"])
        self.assertIsInstance(last, FunctionType)
        self.assertEqual(gradient(last_of(last), (0.0,)), (1.0,))

    def test_objects_that_cannot_be_called(self) -> None:
        """They are refused."""
        with self.assertRaisesRegex(TypeError, "callable"):
            with_admath(3.0)  # type: ignore[type-var]

    def test_the_type_float(self) -> None:
        """What a copy finds under ``float`` is that type for floats."""
        kind = substitution._Float
        self.assertEqual((kind("1.5"), kind(3), kind()), (1.5, 3.0, 0.0))
        self.assertIs(type(kind(3)), float)
        self.assertEqual([kind == other for other in (float, kind, int)], KINDS)
        self.assertEqual(hash(kind), hash(float))
        self.assertTrue(isinstance(1.0, kind))
        self.assertFalse(isinstance(1, kind))
        self.assertEqual(kind.fromhex("0x1p-2"), 0.25)
        with self.assertRaises(ValueError):
            kind("text")


def last_of(function: Callable[[Any], Any]) -> Callable[[Sequence[Any]], Any]:
    """Return a function of a vector with one number."""
    return lambda x: function(x[0])


class Modules(unittest.TestCase):
    """Functions in other modules, written into a directory."""

    TEXT = "import math\n\ndef rate(x):\n    return math.exp(-x) + float(x)\n"

    def setUp(self) -> None:
        """Make a directory for modules."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def load(self, name: str, text: str, *below: str) -> Any:
        """Write a module into a directory below, and import it."""
        directory = self.path.joinpath(*below)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{name}.py").write_text(text, encoding="utf-8")
        sys.path.insert(0, str(directory))
        self.addCleanup(sys.modules.pop, name, None)
        self.addCleanup(sys.path.remove, str(directory))
        importlib.invalidate_caches()
        return importlib.import_module(name)

    def test_modules_of_the_user(self) -> None:
        """Their functions are copied, by name and through the module."""
        other = self.load("rates_of_the_user", self.TEXT)
        direct = other.rate
        for function in (lambda x: other.rate(x[0]), lambda x: direct(x[0])):
            record = recorded(function, 1)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                for x in (0.5, 0.6, 0.7):
                    self.assertEqual(record((x,)), function((x,)))
            self.assertEqual(record.report().paths, 1)

    def test_packages_that_are_installed(self) -> None:
        """They are left alone, unless the function itself is part of them."""
        other = self.load("rates_installed", self.TEXT, "site-packages")
        record = recorded(lambda x: other.rate(x[0]), 1)
        with self.assertWarnsRegex(RuntimeWarning, "function of math"):
            self.assertEqual(record((0.5,)), other.rate(0.5))
        itself: RecordedFunction = recorded(other.rate, (None,))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for x in (0.5, 0.6):
                self.assertEqual(itself(x), other.rate(x))
        self.assertEqual(itself.report().paths, 1)

    def test_a_sum_in_an_installed_package(self) -> None:
        """Its correction is missing for numbers that are no floats, and this shows."""
        text = (
            "import operator\nfrom functools import reduce\n\n"
            "def total(x):\n    return sum(x)\n\n"
            "def from_start(x):\n    return sum(x[1:], start=x[0])\n\n"
            "def turned(x):\n    return reduce(operator.add, x)\n"
        )
        other = self.load("sums_installed", text, "site-packages")
        points = [(1e16, 1.0, -1e16), (0.1, 0.2, 0.3), (0.5, 0.25, 0.125)]
        for name in ("total", "from_start", "turned"):
            part = getattr(other, name)
            record = recorded(lambda x, part=part: part(x) + 1.0, 3)
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                for point in points[::-1]:  # At the first ones no digit is lost.
                    self.assertEqual(record(point), part(point) + 1.0)
            refused = sys.version_info >= (3, 12) and name != "turned"
            self.assertEqual(record.report().paths, 0 if refused else 1)
            self.assertEqual(len(seen), 1 if refused else 0)
            if refused:
                self.assertIn("sum()", str(seen[0].message))
                self.assertIn("sums_installed.py", str(seen[0].message))

    def test_the_warning_names_the_line(self) -> None:
        """Both the line that cannot be recorded and the line of the call."""
        text = "import math\n\ndef rate(x):\n    return math.floor(x) + x\n"
        other = self.load("rates_with_integers", text)
        record = recorded(other.rate, (None,))
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            record(1.5)
        self.assertEqual(len(seen), 1)
        self.assertIn("rates_with_integers.py, line 4", str(seen[0].message))
        self.assertEqual(Path(seen[0].filename).name, Path(__file__).name)


if __name__ == "__main__":
    unittest.main()
