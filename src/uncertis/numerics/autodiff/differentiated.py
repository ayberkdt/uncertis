"""Functions of the user that a method of the library differentiates.

The automatic modes differentiate the operations that a function performs. This is the
derivative of the function, exact up to rounding, unless one of three things happens:

- The function is written with ``math``, which refuses numbers with derivatives. Then a
  copy with ``admath`` can take its place (:func:`~uncertis.numerics.with_admath`).
- The function asks for the type of its argument and goes another way. Then the value is
  another one as well.
- A result comes from a search that halves an interval, or from another loop that is
  steered by comparisons alone. The numbers on the way are constants. The value is
  right, and the derivative lacks what the function has.

:class:`Differentiated` stands for the function in a method that chooses automatic
derivatives. It makes the copy when it is needed. The first call in which the function
compares more than eight numbers with derivatives is looked at: its derivatives at this
point are compared with quotients of the function.

Main entry points:
    ``Differentiated``: the function for floats and for numbers with derivatives.
        It raises :class:`~uncertis.numerics.LostDerivativeError` if values or
        derivatives contradict the function.

Assumptions:
    The function depends on its arguments alone. Its values have relative errors of
    about ``1e-14``.

Common pitfalls:
    - This is a test at one point and no proof. A search that is not reached there is
      not seen.
    - A derivative that lacks less than one percent is accepted, and so are those of a
      function that is rough over 0.1 to 0.8 percent of an input.
    - :func:`~uncertis.numerics.gradient`, :func:`~uncertis.numerics.jacobian` and the
      other functions that differentiate on request compare nothing.

References:
    [EQ-AD-CONFIRM-001], [EQ-OPT-FD-001], [REF-GRIEWANK-WALTHER-2008].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import partial
from numbers import Real
from types import MappingProxyType
from typing import Any, ClassVar, Final, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._followed import Followed
from uncertis.core._plain import plain
from uncertis.numerics.autodiff._watch import COPIES, DECISIONS, FEW
from uncertis.numerics.autodiff.forward import (
    Dual,
    LostDerivativeError,
    _primal,
    _TapeOperand,
)
from uncertis.numerics.autodiff.substitution import with_admath

__all__ = ["Differentiated"]

Vector = tuple[float, ...]
Build = Callable[[Sequence[Any]], Any]

_TRACKED: Final = (Dual, _TapeOperand)
_NUMBERS: Final = (Real, *_TRACKED)
#: Largest relative difference between a value of the function and of its copy
_SAME_VALUE: Final = 1e-6


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _has_derivatives(value: Any) -> bool:
    """Return whether there is a number with derivatives in tuples, lists or mappings.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    if type(value) in (tuple, list):
        return any(map(_has_derivatives, value))
    if isinstance(value, dict | MappingProxyType):
        return any(map(_has_derivatives, value.values()))
    return isinstance(value, _TRACKED)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _taken_apart(value: Any, kinds: tuple[type, ...]) -> tuple[list[Any], Build]:
    """Return the numbers in tuples, lists and mappings.

    Args:
        value: A number, or an object that may contain numbers.
        kinds: Types that count as numbers. Everything else stays as it is.

    Returns:
        The numbers, and a function that puts others into the same places.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    numbers: list[Any] = []

    def take(part: Any) -> Build:
        """Add the numbers of a part to the list.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        if isinstance(part, kinds) and not isinstance(part, bool):
            place = len(numbers)
            numbers.append(part)
            return lambda new: new[place]
        if isinstance(part, dict | MappingProxyType):
            table = {key: take(entry) for key, entry in part.items()}
            return lambda new: {key: build(new) for key, build in table.items()}
        if type(part) in (tuple, list):
            kind, builds = type(part), [take(entry) for entry in part]
            return lambda new: kind([build(new) for build in builds])
        return lambda new: part

    build = take(value)
    return numbers, build


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _numbers_in(value: Any) -> list[Any]:
    """Return the numbers in what a function returned.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    return _taken_apart(plain(value), _NUMBERS)[0]


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _values_of(numbers: Sequence[Any]) -> list[Any] | None:
    """Return the values of numbers with derivatives, or ``None`` if one has no value.

    Intervals, complex series and the variables of a program that is written down have
    no real value.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

    """
    try:
        values = [_primal(number) for number in numbers]
    except (AttributeError, TypeError):
        return None
    return values if all([isinstance(v, (Real, Followed)) for v in values]) else None


@_equation("EQ-AD-CONFIRM-001")
def _agree(values: Sequence[float], expected: Sequence[float]) -> bool:
    """Return whether two results of a function are the same but for rounding errors.

    References:
        [EQ-AD-CONFIRM-001].

    """
    return len(values) == len(expected) and all(
        a == b or math.isclose(a, b, rel_tol=_SAME_VALUE) or (a != a and b != b)
        for a, b in zip(values, expected, strict=True)
    )


class Differentiated:
    """A function of the user, for floats and for numbers with derivatives.

    It is called like the function. Numbers with derivatives go to the function. If it
    refuses them, a copy with ``admath`` takes its place, now and from then on. The copy
    is made for every use, so it sees the global names as they are.

    After the first call in which a copy took part, here or inside of the function, the
    value is compared with the function. After the first call with more than eight
    decisions on numbers with derivatives, the derivatives are compared with quotients
    of the function: this takes one run of the forward mode, one call for floats, and
    six more for each of up to 64 directions.

    A function that compares itself is left alone, also as an argument of
    ``functools.partial``. This is another function of this kind or a recorded one.

    Attributes:
        function: The function itself.
        copied: Whether a copy takes its place.
        comparisons: Number of calls of the function that the comparisons took.

    References:
        [EQ-AD-CONFIRM-001], [REF-GRIEWANK-WALTHER-2008].

    """

    __slots__ = (
        *("_copies", "_slopes_known", "_value_known"),
        *("comparisons", "copied", "function"),
    )
    #: What the types of functions have that compare their derivatives themselves
    compares_itself: ClassVar = True

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __init__(self, function: Callable[..., Any], *, copies: bool = True) -> None:
        """Stand for a function; nothing is called yet.

        Args:
            function: The function.
            copies: Whether a copy may take its place.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        self.function = function
        self.copied = False
        self.comparisons = 0
        self._copies = copies
        parts = (function, *(function.args if type(function) is partial else ()))
        known = any([getattr(type(part), "compares_itself", False) for part in parts])
        self._value_known = self._slopes_known = known

    @_equation("EQ-AD-CONFIRM-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def __call__(self, *arguments: Any) -> Any:
        """Call the function or its copy.

        Raises:
            TypeError: If the function refuses the numbers, and its copy as well. This
                is the error of the function, which says more to its user, unless the
                numbers have no real value.
            LostDerivativeError: If values or derivatives contradict the function.
            Exception: What the function raises.

        References:
            [EQ-AD-CONFIRM-001], [REF-GRIEWANK-WALTHER-2008].

        """
        decisions, copies = DECISIONS[0], COPIES[0]
        used = self.function
        if self.copied and _has_derivatives(arguments):
            used = with_admath(used)
        try:
            result = used(*arguments)
        except TypeError as refusal:
            if used is not self.function or not self._copies:
                raise
            used = with_admath(self.function)
            if used is self.function:
                raise
            result = self._by_copy(used, arguments, refusal)
        if DECISIONS[0] - decisions > FEW:
            if not self._slopes_known:
                compared = self._compare(used, arguments, result, slopes=True)
                self._value_known = self._slopes_known = compared
        elif COPIES[0] != copies and not self._value_known:
            self._value_known = self._compare(used, arguments, result, slopes=False)
        return result

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def _by_copy(
        self, copy: Callable[..., Any], arguments: tuple[Any, ...], refusal: TypeError
    ) -> Any:
        """Return the result of a copy after the function has refused the numbers.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No equation is evaluated.

        """
        try:
            result = copy(*arguments)
        except Exception:
            numbers, build = _taken_apart(arguments, _TRACKED)
            floats = _values_of(numbers)
            if floats is None:
                raise  # The copy knows these numbers, and its error says more.
            if floats and not any([isinstance(v, Followed) for v in floats]):
                self.function(*build(floats))  # Its error for floats says more.
            raise refusal from None
        self.copied = True
        return result

    @_equation("EQ-AD-CONFIRM-001")
    def _compare(
        self,
        used: Callable[..., Any],
        arguments: tuple[Any, ...],
        result: Any,
        *,
        slopes: bool,
    ) -> bool:
        """Compare a result, and perhaps its derivatives, with the function.

        Args:
            used: What gave the result: the function or its copy.
            arguments: Arguments with derivatives.
            result: The result.
            slopes: Whether the derivatives are compared too.

        Returns:
            Whether nothing is left to be done. Operations that are written down are not
            compared, because whoever writes them down does so.

        Raises:
            LostDerivativeError: If the function contradicts the result.

        References:
            [EQ-AD-CONFIRM-001].

        """
        numbers, build = _taken_apart(arguments, _TRACKED)
        values = _values_of(numbers)
        if values is None:
            return True
        if not values or any([isinstance(v, Followed) for v in values]):
            return False
        centre = [float(v) for v in values]

        def at(point: Sequence[float]) -> list[float]:
            """Return the results of the function for floats.

            References:
                [EQ-AD-CONFIRM-001]. The function is evaluated.

            """
            self.comparisons += 1
            return [float(v) for v in _numbers_in(self.function(*build(point)))]

        def along(point: Sequence[Any]) -> list[Any]:
            """Return the results for numbers with derivatives.

            References:
                [EQ-AD-CONFIRM-001]. The function is evaluated.

            """
            self.comparisons += 1
            return _numbers_in(used(*build(point)))

        try:
            expected = at(centre)
        except TypeError:
            return True  # There are more numbers with derivatives, inside of objects.
        found = [cast(float, _primal(v)) for v in _numbers_in(result)]
        if not _agree(found, expected):
            if not _agree(at(centre), expected):
                return True  # The function is random, and nothing can be compared.
            raise LostDerivativeError(
                f"the function returns {expected!r} for floats and {found!r} for "
                "numbers with derivatives; it may ask for the type of its argument"
            )
        if slopes and all(map(math.isfinite, expected)):
            # Most programs do without this module.
            from uncertis.numerics.autodiff._contradictions import (
                refuse_lost_derivatives,
            )

            refuse_lost_derivatives(along, at, centre, expected)
        return True
