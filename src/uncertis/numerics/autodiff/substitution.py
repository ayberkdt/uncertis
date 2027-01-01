"""Functions that are written with ``math``, for numbers that are more than a value.

The numbers of the automatic derivatives and of :func:`~uncertis.numerics.recorded`
overload the arithmetic operators. The functions of the module ``math`` accept only
floats, so a model has to be written with :class:`~uncertis.numerics.admath` to be
differentiated or recorded. Most models exist already and are written with ``math``.

:func:`with_admath` returns a copy of such a function. The copy runs the same code, but
where the code says ``math.exp``, it finds a function that also takes the other numbers.
The function of the user stays as it is, and so does the module ``math``.

Main entry points:
    ``with_admath``: the copy of a function.

Assumptions:
    What the function calls is found by its name: in its own module, in the function
    around it, or in another module of the user. It may also stand in a list, a tuple or
    a dictionary with up to 64 entries that has such a name. Methods of objects and
    functions of other packages run as they are. Functions of this library do so too,
    but a function of the user that one of them holds is reached. A function with a
    cache of ``functools`` gets a new cache for every use of the copy.

Common pitfalls:
    - A copy sees the global names of its module as they were when it was made. It is
      meant for one use.
    - ``math.floor``, ``math.ceil`` and ``int`` return integers. They are not replaced,
      and other numbers than floats are refused there.
    - A search that is steered by comparisons, such as a bisection, returns a constant.
      It has the right value and no slope
      (:mod:`uncertis.numerics.autodiff.differentiated`).

References:
    [REF-PYTHON-DATAMODEL], [REF-PYTHON-MATH], [REF-GRIEWANK-WALTHER-2008].

"""

from __future__ import annotations

import builtins
import math
import sys
from collections.abc import Callable, Iterable
from functools import lru_cache, partial, reduce
from operator import mul
from types import CellType, CodeType, FunctionType, MethodType, ModuleType
from typing import Any, Final, TypeVar, cast

from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._followed import Followed, on_floats
from uncertis.numerics.autodiff._watch import COPIES
from uncertis.numerics.autodiff.forward import Dual, _TapeOperand, admath

__all__ = ["with_admath"]

F = TypeVar("F", bound=Callable[..., Any])

_TRACKED: Final = (Dual, _TapeOperand)
#: The first one is missing in Python 3.11, and the others came with 3.15. Nobody asks
#: for them where they are missing.
_SUMPROD: Final[Callable[..., Any]] = getattr(math, "sumprod", sum)
_FMAX: Final[Callable[..., Any]] = getattr(math, "fmax", max)
_FMIN: Final[Callable[..., Any]] = getattr(math, "fmin", min)


# -- What takes the place of math, sum and float ---------------------------------------


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _is_tracked(value: Any) -> bool:
    """Return whether a number has derivatives, or writes down what happens to it.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

    """
    return isinstance(value, _TRACKED)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _degrees(x: Any) -> Any:
    """Return ``math.degrees(x)``, a product with a constant.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    return x * (180.0 / math.pi) if _is_tracked(x) else math.degrees(x)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _radians(x: Any) -> Any:
    """Return ``math.radians(x)``, a product with a constant.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    return x * (math.pi / 180.0) if _is_tracked(x) else math.radians(x)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _power(x: Any, y: Any) -> Any:
    """Return ``math.pow(x, y)``.

    It differs from ``x ** y`` in the errors: a negative base with a broken exponent
    has no complex result here.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    for number in (x, y):
        if isinstance(number, Followed):
            return cast(Any, number)._admath("math.pow", (x, y))
    return admath.pow(x, y)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _distance(p: Iterable[Any], q: Iterable[Any]) -> Any:
    """Return ``math.dist(p, q)``, the length of the difference.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    first, second = tuple(p), tuple(q)
    if any(_is_tracked(v) for v in (*first, *second)):
        if len(first) != len(second):
            raise ValueError("both points must have the same number of dimensions")
        return admath.hypot(*[a - b for a, b in zip(first, second, strict=True)])
    return math.dist(first, second)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _product(factors: Iterable[Any], *, start: Any = 1) -> Any:
    """Return ``math.prod(factors)``, one multiplication after the other.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    return reduce(mul, factors, start)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _sum_of_products(size: int, *numbers: float) -> float:
    """Return ``math.sumprod`` of the first ``size`` numbers and the others.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    return float(_SUMPROD(numbers[:size], numbers[size:]))


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _inner_product(p: Iterable[Any], q: Iterable[Any]) -> Any:
    """Return ``math.sumprod(p, q)``.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    first, second = tuple(p), tuple(q)
    if any(isinstance(v, Followed) for v in (*first, *second)):
        if len(first) != len(second):
            raise ValueError("Inputs are not the same length")
        return on_floats(partial(_sum_of_products, len(first)), *first, *second)
    if any(_is_tracked(v) for v in (*first, *second)):
        return admath.fsum([a * b for a, b in zip(first, second, strict=True)])
    return _SUMPROD(first, second)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _is_close(a: Any, b: Any, *, rel_tol: Any = 1e-09, abs_tol: Any = 0.0) -> bool:
    """Return ``math.isclose(a, b)`` by the comparisons that it consists of.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    if not any(_is_tracked(v) for v in (a, b, rel_tol, abs_tol)):
        return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
    if rel_tol < 0.0 or abs_tol < 0.0:
        raise ValueError("tolerances must be non-negative")
    if a == b:
        return True
    if admath.isinf(a) or admath.isinf(b):
        return False
    gap = abs(b - a)
    return bool(gap <= abs(rel_tol * b) or gap <= abs(rel_tol * a) or gap <= abs_tol)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _larger(x: Any, y: Any) -> Any:
    """Return ``math.fmax(x, y)``: a NaN counts as a missing number.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    if any(isinstance(v, Followed) for v in (x, y)):
        return on_floats(_FMAX, x, y)
    if not any(_is_tracked(v) for v in (x, y)):
        return _FMAX(x, y)
    if admath.isnan(x) or admath.isnan(y):
        return y if admath.isnan(x) else x
    return y if y > x else x


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _smaller(x: Any, y: Any) -> Any:
    """Return ``math.fmin(x, y)``: a NaN counts as a missing number.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    if any(isinstance(v, Followed) for v in (x, y)):
        return on_floats(_FMIN, x, y)
    if not any(_is_tracked(v) for v in (x, y)):
        return _FMIN(x, y)
    if admath.isnan(x) or admath.isnan(y):
        return y if admath.isnan(x) else x
    return y if y < x else x


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _is_normal(x: Any) -> bool:
    """Return ``math.isnormal(x)`` by comparisons.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    return bool(sys.float_info.min <= abs(x) <= sys.float_info.max)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _is_subnormal(x: Any) -> bool:
    """Return ``math.issubnormal(x)`` by comparisons.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    return bool(0.0 < abs(x) < sys.float_info.min)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _has_minus(x: Any) -> bool:
    """Return ``math.signbit(x)``, which tells the zeros apart.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    if _is_tracked(x) and not isinstance(x, Followed):
        # The angle of (-1, x) has the sign of x.
        return bool(admath.atan2(x, -1.0) < 0.0)
    return bool(on_floats(partial(math.copysign, 1.0), x) < 0.0)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _parts(x: Any) -> tuple[Any, Any]:
    """Return ``math.modf(x)``, the part behind the point and the part before it.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    if isinstance(x, Followed):
        return on_floats(_fraction, x), on_floats(_whole, x)  # type: ignore[arg-type]
    return math.modf(x)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _fraction(x: float) -> float:
    """Return the part of a number behind the point.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    return math.modf(x)[0]


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _whole(x: float) -> float:
    """Return the part of a number before the point as a float.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    return math.modf(x)[1]


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _scaled_by(exponent: int, x: float) -> float:
    """Return ``math.ldexp(x, exponent)``.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    return math.ldexp(x, exponent)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _shifted(x: Any, i: int) -> Any:
    """Return ``math.ldexp(x, i)``.

    References:
        [REF-PYTHON-MATH]. No named equation is needed.

    """
    if isinstance(x, Followed):
        return on_floats(partial(_scaled_by, i), x)  # type: ignore[arg-type]
    return math.ldexp(x, i)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _sum_with(pattern: tuple[Any, ...], *numbers: float) -> float:
    """Return the built-in ``sum`` of numbers with integers between them.

    ``pattern`` has the integers at their places and ``None`` at the others.

    References:
        [REF-PYTHON-DATAMODEL]. No named equation is needed.

    """
    rest = iter(numbers)
    start, *items = [next(rest) if v is None else v for v in pattern]
    return float(sum(items, start))


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _sum(iterable: Iterable[Any], /, start: Any = 0) -> Any:
    """Return the built-in ``sum``.

    From Python 3.12 on it corrects its rounding errors, but only for floats. With other
    numbers it adds one after the other and gives other last digits. So a sum of
    followed numbers is written down as one operation.

    References:
        [REF-PYTHON-DATAMODEL]. No named equation is needed.

    """
    items = list(iterable)
    followed = next((v for v in (start, *items) if isinstance(v, Followed)), None)
    if followed is None:
        return sum(items, start)
    if type(start) is int and start == 0:
        start = 0.0
    numbers = (start, *items)
    kinds = [isinstance(v, float | Followed) for v in numbers]
    if all(kinds):
        return cast(Any, followed)._admath("sum", numbers)
    pattern = tuple([None if k else v for k, v in zip(kinds, numbers, strict=True)])
    floats = [v for k, v in zip(kinds, numbers, strict=True) if k]
    return on_floats(partial(_sum_with, pattern), *floats)


class _FloatKind(type):
    """The type of the type that takes the place of ``float``.

    References:
        [REF-PYTHON-DATAMODEL].

    """

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __instancecheck__(cls, value: object) -> bool:
        """Return whether a value is a float, or stands for one.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return isinstance(value, float | Dual | _TapeOperand)

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __eq__(cls, other: object) -> bool:
        """Return whether another type is this one or ``float``.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return other is cls or other is float

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __hash__(cls) -> int:
        """Return the hash of ``float``.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return hash(float)


class _Float(float, metaclass=_FloatKind):
    """What a copy finds under the name ``float``.

    ``float(x)`` returns ``x`` itself if it stands for a float.

    References:
        [REF-PYTHON-DATAMODEL].

    """

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __new__(cls, value: Any = 0.0, /) -> Any:
        """Return a float, or the number itself.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return value if _is_tracked(value) else float(value)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _key_of(value: Any) -> Any:
    """Return a key for an argument; numbers with derivatives count by their identity.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    if type(value) is tuple:
        return tuple([_key_of(part) for part in value])
    return (_Memory, id(value)) if _is_tracked(value) else value


class _Memory:
    """What a copy finds in the place of a function with a cache of ``functools``.

    Numbers with derivatives are equal if their values are. Such a cache would return
    the result of an earlier call with the derivatives of then. Here they are told apart
    by their identity. A copy is made for one use, and so is its memory.

    Attributes:
        function: The copy of the function behind the cache.

    References:
        [REF-PYTHON-DATAMODEL].

    """

    __slots__ = ("_known", "function")

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __init__(self) -> None:
        """Start without a result; the function is added later.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        self.function: Callable[..., Any] = len
        self._known: dict[Any, tuple[Any, Any]] = {}

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __call__(self, *given: Any, **named: Any) -> Any:
        """Return the result for these arguments, the one of before if there is one.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        arguments = (*given, *named.values())
        key = (len(given), *named, *map(_key_of, arguments))
        if key not in self._known:
            # The arguments are kept, so that no other number gets their identity.
            self._known[key] = arguments, self.function(*given, **named)
        return self._known[key][1]

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def cache_clear(self) -> None:
        """Forget all results.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        self._known.clear()


#: Type of what ``functools.lru_cache`` and ``functools.cache`` return
_CACHED: Final = type(lru_cache(len))
#: Most entries of a list or a dictionary in which functions are looked for.
_LARGEST_TABLE: Final = 64
#: Functions of floats without a rule for derivatives. A record calls them.
_CALLED: Final = (
    *("acosh", "asinh", "atanh", "cbrt", "copysign", "exp2", "fma", "fmod", "gamma"),
    *("nextafter", "remainder", "ulp"),
)
_RULES: Final[dict[str, Any]] = {
    **{
        name: getattr(admath, name)
        for name in dir(admath)
        if not name.startswith("_") and callable(getattr(math, name, None))
    },
    **{
        name: partial(on_floats, getattr(math, name))
        for name in _CALLED
        if hasattr(math, name)
    },
    "degrees": _degrees,
    "dist": _distance,
    "fmax": _larger,
    "fmin": _smaller,
    "isclose": _is_close,
    "isnormal": _is_normal,
    "issubnormal": _is_subnormal,
    "ldexp": _shifted,
    "modf": _parts,
    "pow": _power,
    "prod": _product,
    "radians": _radians,
    "signbit": _has_minus,
    "sumprod": _inner_product,
}


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _module_for_all() -> ModuleType:
    """Return a module with the names of ``math``.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    made = ModuleType("math", math.__doc__)
    for name in dir(math):
        if not name.startswith("__"):
            setattr(made, name, _RULES.get(name, getattr(math, name)))
    return made


_MATH: Final = _module_for_all()
#: What takes the place of an object, by its identity. All of them live forever.
_REPLACED: Final[dict[int, Any]] = {
    id(math): _MATH,
    id(float): _Float,
    id(sum): _sum,
    **{
        id(getattr(math, name)): getattr(_MATH, name)
        for name in _RULES
        if hasattr(math, name)
    },
}


# -- Copies ----------------------------------------------------------------------------


@lru_cache(maxsize=1024)
@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _names_in(code: CodeType) -> frozenset[str]:
    """Return the names that some code looks up, also in functions inside of it.

    Names of attributes are among them. A global name that is an attribute somewhere may
    lead to a copy that is not needed.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            names |= _names_in(constant)
    return frozenset(names)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _is_code(value: Any) -> bool:
    """Return whether something is a function or a module, or a part of ``math``.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    kinds = (FunctionType, MethodType, partial, ModuleType, _CACHED)
    return id(value) in _REPLACED or isinstance(value, kinds)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _package(module: object) -> str:
    """Return the first part of the name of a module.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    return str(module or "").partition(".")[0]


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _packages_of(function: Any) -> set[str]:
    """Return the packages in which a function, or the parts of a partial, are written.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    kind = type(function)
    if kind is partial:
        parts = (function.func, *function.args, *function.keywords.values())
        kinds = (FunctionType, MethodType, partial)
        found = [_packages_of(part) for part in parts if isinstance(part, kinds)]
        return set().union(*found)
    if kind is MethodType:
        return _packages_of(function.__func__)
    if kind is _CACHED:
        return _packages_of(function.__wrapped__)
    if kind is FunctionType:
        return {_package(function.__globals__.get("__name__"))}
    return {_package(kind.__module__)}


class _View(ModuleType):
    """A module of the user whose functions are copied when they are asked for.

    References:
        [REF-PYTHON-DATAMODEL].

    """

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __init__(self, module: ModuleType, copies: _Copies) -> None:
        """Keep the module.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        super().__init__(module.__name__, module.__doc__)
        self.__dict__["_module"], self.__dict__["_copies"] = module, copies

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __getattr__(self, name: str) -> Any:
        """Return what the module has under a name, or its copy.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return self._copies.of(getattr(self._module, name))


class _Copies:
    """Copies of functions that call each other.

    Attributes:
        needed: Whether one of the functions uses something that is replaced.

    References:
        [REF-PYTHON-DATAMODEL].

    """

    __slots__ = (
        *("_builtins", "_kept", "_known", "_packages", "_pending", "_scopes"),
        "needed",
    )

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __init__(self, packages: set[str]) -> None:
        """Start without copies.

        Args:
            packages: Packages whose functions are copied, also if they are installed.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        self.needed = False
        self._packages = packages
        self._known: dict[int, Any] = {}
        self._scopes: dict[int, dict[str, Any]] = {}
        #: Copies whose names still have to be replaced. A list and no recursion,
        #: because functions may call each other in long chains.
        self._pending: list[tuple[FunctionType, Any]] = []
        #: An object that is gone could leave its identity to another one.
        self._kept: list[Any] = []
        self._builtins = {
            **vars(builtins),
            "__import__": self._import,
            "float": _Float,
            "sum": _sum,
        }

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _are_copied(self, scope: dict[str, Any]) -> bool:
        """Return whether the functions with these global names are copied.

        Functions of this library know numbers that are no floats. Those of Python and
        of other installed packages are left as they are.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        package = _package(scope.get("__name__"))
        if package == "uncertis" or package in sys.stdlib_module_names:
            return False
        if package in self._packages:
            return True
        where = str(scope.get("__file__") or "").replace("\\", "/")
        return "/site-packages/" not in where and "/dist-packages/" not in where

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _import(self, name: str, *options: Any, **more: Any) -> Any:
        """Import a module inside of a function.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return self.of(builtins.__import__(name, *options, **more))

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def of(self, value: Any) -> Any:
        """Return what takes the place of an object; most stay as they are.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        found = self._instead_of(value)
        while self._pending:
            self._complete(*self._pending.pop())
        return found

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _instead_of(self, value: Any) -> Any:
        """Return the same as :meth:`of`, but do not complete new copies yet.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        key = id(value)
        if key in _REPLACED:
            self.needed = True
            return _REPLACED[key]
        if key in self._known:
            return self._known[key]
        kind = type(value)
        if kind is FunctionType:
            return self._function(value)
        if kind is _CACHED:
            behind = value.__wrapped__
            names = getattr(behind, "__globals__", None)
            if names is None or not self._are_copied(names):
                return value
            self.needed = True
            memory = self._remember(value, _Memory())
            memory.function = self._instead_of(behind)
            return memory
        if kind is MethodType:
            function = self._instead_of(value.__func__)
            same = function is value.__func__
            return value if same else MethodType(function, value.__self__)
        if kind is partial:
            parts = (value.func, *value.args, *value.keywords.values())
            found = [self._instead_of(part) for part in parts]
            if all(new is old for new, old in zip(found, parts, strict=True)):
                return value
            called, *rest = found
            count = len(value.args)
            named = dict(zip(value.keywords, rest[count:], strict=True))
            return partial(called, *rest[:count], **named)
        if isinstance(value, ModuleType) and self._are_copied(vars(value)):
            self.needed = True  # What is asked for later may use ``math``.
            return self._remember(value, _View(value, self))
        if self._has_functions(value):
            table = value.values() if kind is dict else value
            found = [self._instead_of(v) if _is_code(v) else v for v in table]
            if any(new is not old for new, old in zip(found, table, strict=True)):
                made = zip(value, found, strict=True) if kind is dict else found
                return self._remember(value, kind(made))
        return value

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _remember(self, value: Any, made: Any) -> Any:
        """Use one copy for all places at which an object stands.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        self._kept += [value, made]
        self._known[id(value)] = self._known[id(made)] = made
        return made

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _function(self, given: FunctionType) -> Any:
        """Return the copy of a function of the user, and others as they are.

        Functions of one module share the copy of its global names. A function of this
        library that was made inside of another one keeps its names. Only what stands in
        its cells is replaced: there may be functions of the user.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        names = given.__globals__
        scope = self._scopes.get(id(names))
        if not self._are_copied(names):
            if not given.__closure__ or _package(names.get("__name__")) != "uncertis":
                return given
            scope = names
        elif scope is None:
            scope = {**names, "__builtins__": self._builtins}
            self._scopes[id(names)] = scope
            self._kept.append(names)
        cells = tuple(
            [
                CellType() if self._may_change(self._content(cell)) else cell
                for cell in given.__closure__ or ()
            ]
        )
        made = FunctionType(given.__code__, scope, given.__name__, None, cells)
        made.__dict__.update(given.__dict__)
        made.__qualname__, made.__doc__ = given.__qualname__, given.__doc__
        self._pending.append((given, made))
        return self._remember(given, made)

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _complete(self, given: FunctionType, made: Any) -> None:
        """Replace what a copy finds: in its cells, its defaults and its module.

        Only the names that the code looks up are replaced.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        cells = zip(given.__closure__ or (), made.__closure__ or (), strict=True)
        for old, new in cells:
            if new is not old:
                new.cell_contents = self._instead_of(self._content(old))
        made.__defaults__ = self._each(given.__defaults__) or None
        if given.__kwdefaults__:
            values = self._each(tuple(given.__kwdefaults__.values()))
            made.__kwdefaults__ = dict(zip(given.__kwdefaults__, values, strict=True))
        scope = made.__globals__
        if scope is given.__globals__:
            return  # A function of this library keeps its names.
        for name in _names_in(given.__code__):
            if name in scope:
                scope[name] = self._instead_of(scope[name])
            elif name in ("float", "sum", "math"):  # built in, or imported inside
                self.needed = True

    @staticmethod
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _content(cell: CellType) -> Any:
        """Return what a function finds in a cell, or ``None`` for an empty one.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        try:
            return cell.cell_contents
        except ValueError:
            return None

    @staticmethod
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _has_functions(value: Any) -> bool:
        """Return whether something is a small list or dictionary with functions.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        if type(value) not in (dict, list, tuple) or len(value) > _LARGEST_TABLE:
            return False
        return any(map(_is_code, value.values() if type(value) is dict else value))

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _may_change(self, value: Any) -> bool:
        """Return whether something may take the place of an object.

        A cell with any other content is shared with the original function, so that both
        see what is stored there.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return _is_code(value) or self._has_functions(value)

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _each(self, values: tuple[Any, ...] | None) -> tuple[Any, ...]:
        """Return what takes the places of several objects.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return tuple([self._instead_of(value) for value in values or ()])


@_source("REF-PYTHON-MATH", where=None, relation="background")
@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
@_scientific_method("uncertis.with_admath", operation="numerics.autodiff.function_copy")
def with_admath(function: F) -> F:
    """Return a copy of a function that uses ``admath`` in the place of ``math``.

    The copy can be differentiated with :func:`~uncertis.numerics.gradient` and
    :func:`~uncertis.numerics.reverse_gradient`. For floats it returns the same results
    as the function. It also takes the copy of every function that is called by its
    name. In all of them

    - the functions of ``math`` that return floats accept the other numbers. ``gamma``,
      ``fmod`` and some others have no derivatives; :func:`~uncertis.numerics.recorded`
      can follow them;
    - ``float(x)`` returns a number that stands for a float as it is, and ``isinstance``
      takes it for a float;
    - ``sum`` keeps its last digits when the function is recorded.

    ``recorded`` and :meth:`~uncertis.uq.modeling.ProbabilisticModel.recorded` make such
    a copy on their own.

    Args:
        function: Function, method, ``functools.partial`` or object that can be called.

    Returns:
        The copy, or the function itself if it uses none of these names.

    Raises:
        TypeError: If ``function`` cannot be called.

    References:
        [REF-PYTHON-DATAMODEL], [REF-PYTHON-MATH], [REF-GRIEWANK-WALTHER-2008]. No
        equation is evaluated.

    """
    if not callable(function):
        raise TypeError("function must be callable")
    copies = _Copies(_packages_of(function))
    made = copies.of(function)
    if made is function:
        kinds = [vars(kind) for kind in type(function).__mro__]
        call = next((kind["__call__"] for kind in kinds if "__call__" in kind), None)
        if type(call) is FunctionType:
            made = cast(F, MethodType(copies.of(call), function))
    if not copies.needed:
        return function
    COPIES[0] += 1
    return cast(F, made)
