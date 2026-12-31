"""Sum, mean and variance that do not depend on the order or on the blocks of the data.

A sum of floats depends on the order of the terms, and a sum of blocks depends on how
the data were cut. The differences are small, but they make a run with 8 workers differ
from one with 16 in the last digits, and nobody can tell such a difference from a
mistake.

:class:`ExactMoments` keeps the exact sum of the values and the exact sum of their
squares as integers. Merging two of them adds integers. So the state is the same for
every order and every division of the data, and each result is rounded once, at the end.

Main entry points:
    ``ExactMoments``: count, sum, mean, variance, standard deviation, standard error.

Assumptions:
    The values are finite floats. Their squares may lie outside the range of floats.

Common pitfalls:
    - The mean is the exact mean, rounded once. ``math.fsum(x) / len(x)`` rounds twice
      and can differ in the last digit.
    - One value at a time is slow. Give whole lists to :meth:`ExactMoments.extend`.

Experimental (unreleased; ADR-0704).

References:
    [EQ-STAT-EXACT-001], [REF-NEAL-2015], [REF-DEMMEL-NGUYEN-2015].

"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from itertools import islice, repeat
from operator import mul
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis.core.kernels import compiled
from uncertis.core.validation import require_finite_real
from uncertis.stats.descriptive.accumulator_state import (
    ACCUMULATOR_STATE_VERSION,
    StateReader,
)

__all__ = ["ExactMoments"]

#: The smallest positive double is ``2**-_UNIT``, and all doubles are multiples of it.
_UNIT: Final = 1074
#: Values are taken in portions of this size.
_PORTION: Final = 1 << 16
_FIELDS = ("count", "total", "squares")
_NUMBER = re.compile(r"-?0x[0-9a-f]+p[0-9]+")


@_equation("EQ-STAT-EXACT-001")
def _units(value: float) -> int:
    """Return a float as a multiple of the smallest positive double.

    References:
        [EQ-STAT-EXACT-001]. Exact.

    """
    numerator, denominator = value.as_integer_ratio()
    return numerator << (_UNIT + 1 - denominator.bit_length())


@_equation("EQ-STAT-EXACT-001")
@compiled("exact_sums")
def _float_sums(values: Sequence[float]) -> tuple[int, int] | None:
    """Return the sum in units of ``2**-1074`` and the squares in those of ``2**-2148``.

    The last digit of the smallest value decides by which power of two all values
    become integers. Multiplying by a power of two is exact.

    Returns:
        Both sums, or ``None`` if one of the values is not a finite ``float``.

    Equation:
        [EQ-STAT-EXACT-001].

    References:
        [EQ-STAT-EXACT-001].

    """
    if not ({float}.issuperset(map(type, values)) and all(map(math.isfinite, values))):
        return None
    sizes = [abs(x) for x in values if x]
    if not sizes:
        return 0, 0
    power = 53 - math.frexp(min(sizes))[1]
    if power < 1000 and power + math.frexp(max(sizes))[1] < 1024:
        whole = list(map(int, map(mul, values, repeat(2.0**power))))
    else:
        power, whole = _UNIT, list(map(_units, values))
    left = _UNIT - power
    return sum(whole) << left, sum(map(mul, whole, whole)) << 2 * left


@_equation("EQ-STAT-EXACT-001")
def _exact_sums(values: Sequence[float]) -> tuple[int, int]:
    """Return the sums of :func:`_float_sums` for all kinds of real numbers.

    Raises:
        TypeError: If a value is not a real number.
        ValueError: If a value is not finite.

    References:
        [EQ-STAT-EXACT-001].

    """
    found = _float_sums(values)
    if found is None:
        found = _float_sums([require_finite_real(v, name="value") for v in values])
        assert found is not None
    return found


@_equation("EQ-STAT-EXACT-001")
def _quotient(numerator: int, denominator: int, units: int, name: str) -> float:
    """Return ``numerator / (denominator 2**units)``, rounded once.

    Raises:
        OverflowError: If the result is not representable.

    References:
        [EQ-STAT-EXACT-001]. The division of integers in Python is rounded once.

    """
    try:
        return numerator / (denominator << units)
    except OverflowError:
        raise OverflowError(f"{name} exceeds the largest float") from None


@_equation("EQ-STAT-EXACT-001")
def _root(numerator: int, denominator: int, units: int) -> float:
    """Return ``sqrt(numerator / denominator) / 2**units``, rounded once.

    The integer square root has at least 65 digits in base two. One more digit is set if
    anything is left, so that a tie cannot appear where there is none.

    References:
        [EQ-STAT-EXACT-001].

    """
    if not numerator:
        return 0.0
    shift = 132 + denominator.bit_length() - numerator.bit_length()
    shift += shift % 2
    if shift >= 0:
        left, numerator = 0, numerator << shift
    else:  # digits that only matter for the last one
        left, numerator = numerator & ((1 << -shift) - 1), numerator >> -shift
    whole, rest = divmod(numerator, denominator)
    root = math.isqrt(whole)
    digits = 2 * root + (left != 0 or rest != 0 or root * root != whole)
    places = units + shift // 2 + 1
    return digits / (1 << places) if places >= 0 else float(digits << -places)


class ExactMoments:
    """Count, sum, mean and variance, the same for every order and every division.

    ``ExactMoments(a).merge(ExactMoments(b))`` equals ``ExactMoments(a + b)`` and
    ``ExactMoments(b + a)``, not only up to rounding.

    Args:
        values: Finite real values to start with.

    References:
        [EQ-STAT-EXACT-001], [REF-NEAL-2015], [REF-DEMMEL-NGUYEN-2015].

    """

    __slots__ = ("_count", "_squares", "_total")

    @_equation("EQ-STAT-EXACT-001")
    def __init__(self, values: Iterable[float] = ()) -> None:
        """Take the first values.

        Raises:
            TypeError: If a value is not a real number.
            ValueError: If a value is not finite.

        References:
            [EQ-STAT-EXACT-001].

        """
        self._count = self._total = self._squares = 0
        self.extend(values)

    @_equation("EQ-STAT-EXACT-001")
    def extend(self, values: Iterable[float]) -> None:
        """Add many values. If one of them is refused, none is added.

        Raises:
            TypeError: If a value is not a real number.
            ValueError: If a value is not finite.

        Equation:
            [EQ-STAT-EXACT-001].

        References:
            [EQ-STAT-EXACT-001].

        """
        count = total = squares = 0
        stream = iter(values)
        while portion := list(islice(stream, _PORTION)):
            more, more_squares = _exact_sums(portion)
            count += len(portion)
            total += more
            squares += more_squares
        self._add(count, total, squares)

    @_equation("EQ-STAT-EXACT-001")
    def _add(self, count: int, total: int, squares: int) -> None:
        """Add the sums of some values, in the units of :func:`_float_sums`.

        References:
            [EQ-STAT-EXACT-001]. Sums of integers.

        """
        self._count += count
        self._total += total
        self._squares += squares

    @_equation("EQ-STAT-EXACT-001")
    def push(self, value: float) -> None:
        """Add one value.

        Raises:
            TypeError: If the value is not a real number.
            ValueError: If the value is not finite.

        References:
            [EQ-STAT-EXACT-001].

        """
        units = _units(require_finite_real(value, name="value"))
        self._count += 1
        self._total += units
        self._squares += units * units

    @_equation("EQ-STAT-EXACT-001")
    def merge(self, other: ExactMoments) -> ExactMoments:
        """Return the moments of both sets of values together.

        Raises:
            TypeError: If ``other`` is something else.

        Equation:
            [EQ-STAT-EXACT-001].

        References:
            [EQ-STAT-EXACT-001]. Sums of integers.

        """
        if not isinstance(other, ExactMoments):
            raise TypeError("other must be an ExactMoments")
        result = ExactMoments()
        result._count = self._count + other._count
        result._total = self._total + other._total
        result._squares = self._squares + other._squares
        return result

    @property
    @_equation("EQ-STAT-EXACT-001")
    def count(self) -> int:
        """Return the number of values.

        References:
            [EQ-STAT-EXACT-001].

        """
        return self._count

    @property
    @_equation("EQ-STAT-EXACT-001")
    def sum(self) -> float:
        """Return the exact sum, rounded once.

        Raises:
            OverflowError: If the sum exceeds the largest float.

        References:
            [EQ-STAT-EXACT-001].

        """
        return _quotient(self._total, 1, _UNIT, "the sum")

    @property
    @_equation("EQ-STAT-EXACT-001")
    def mean(self) -> float:
        """Return the exact mean, rounded once.

        Raises:
            ValueError: If there are no values.

        References:
            [EQ-STAT-EXACT-001].

        """
        self._require(1)
        return _quotient(self._total, self._count, _UNIT, "the mean")

    @_equation("EQ-STAT-EXACT-001")
    def variance(self, *, ddof: int = 0) -> float:
        """Return the variance ``sum (x - mean)**2 / (count - ddof)``, rounded once.

        Args:
            ddof: Non-negative integer below the number of values; 1 for the
                unbiased estimate from a sample.

        Raises:
            TypeError: If ``ddof`` is not an integer.
            ValueError: If there are not more than ``ddof`` values.
            OverflowError: If the variance exceeds the largest float.

        Equation:
            [EQ-STAT-EXACT-001].

        References:
            [EQ-STAT-EXACT-001].

        """
        spread, divisor = self._spread(ddof)
        return _quotient(spread, divisor, 2 * _UNIT, "the variance")

    @_equation("EQ-STAT-EXACT-001")
    def standard_deviation(self, *, ddof: int = 0) -> float:
        """Return the root of the exact variance, rounded once.

        It is representable also where the variance is not.

        Args:
            ddof: As in :meth:`variance`.

        Raises:
            TypeError: If ``ddof`` is not an integer.
            ValueError: If there are not more than ``ddof`` values.

        References:
            [EQ-STAT-EXACT-001].

        """
        spread, divisor = self._spread(ddof)
        return _root(spread, divisor, _UNIT)

    @_equation("EQ-STAT-EXACT-001")
    def standard_error(self) -> float:
        """Return the standard error of the mean, rounded once.

        Raises:
            ValueError: If there are fewer than two values.

        References:
            [EQ-STAT-EXACT-001].

        """
        spread, divisor = self._spread(1)
        return _root(spread, divisor * self._count, _UNIT)

    @_equation("EQ-STAT-EXACT-001")
    def _require(self, count: int) -> None:
        """Refuse a result that needs more values.

        References:
            [EQ-STAT-EXACT-001]. No equation is evaluated.

        """
        if self._count < count:
            raise ValueError(f"at least {count} value(s) are needed, got {self._count}")

    @_equation("EQ-STAT-EXACT-001")
    def _spread(self, ddof: int) -> tuple[int, int]:
        """Return numerator and divisor of the variance as integers.

        References:
            [EQ-STAT-EXACT-001].

        """
        if isinstance(ddof, bool) or not isinstance(ddof, int):
            raise TypeError("ddof must be an integer")
        if ddof < 0:
            raise ValueError("ddof must be non-negative")
        self._require(ddof + 1)
        spread = self._count * self._squares - self._total * self._total
        return spread, self._count * (self._count - ddof)

    @_equation("EQ-STAT-EXACT-001")
    def __eq__(self, other: object) -> bool:
        """Return whether both have the same count and the same exact sums.

        References:
            [EQ-STAT-EXACT-001]. No equation is evaluated.

        """
        if not isinstance(other, ExactMoments):
            return NotImplemented
        return (self._count, self._total, self._squares) == (
            other._count,
            other._total,
            other._squares,
        )

    __hash__ = None  # type: ignore[assignment]

    @_equation("EQ-STAT-EXACT-001")
    def __repr__(self) -> str:
        """Return count, mean and standard deviation.

        References:
            [EQ-STAT-EXACT-001]. No equation is evaluated.

        """
        if not self._count:
            return "ExactMoments(count=0)"
        return (
            f"ExactMoments(count={self._count}, mean={self.mean!r}, "
            f"standard_deviation={self.standard_deviation()!r})"
        )

    @_equation("EQ-STAT-EXACT-001")
    def to_state(self) -> dict[str, object]:
        """Return the state as plain JSON data, without loss.

        References:
            [EQ-STAT-EXACT-001]. No equation is evaluated.

        """
        return {
            "schema_version": ACCUMULATOR_STATE_VERSION,
            "type": "ExactMoments",
            "count": self._count,
            "total": _text(self._total),
            "squares": _text(self._squares),
        }

    @classmethod
    @_equation("EQ-STAT-EXACT-001")
    def from_state(cls, state: Mapping[str, Any]) -> ExactMoments:
        """Return the moments that :meth:`to_state` wrote.

        Raises:
            AccumulatorStateError: If a field is missing, unknown or malformed, or if no
                values can have these sums.

        References:
            [EQ-STAT-EXACT-001]. ``count sum x**2 >= (sum x)**2`` is tested exactly.

        """
        reader = StateReader(state, _FIELDS, type_name="ExactMoments")
        result = cls()
        result._count = count = reader.integer("count")
        result._total = total = _number(reader, "total", state["total"])
        result._squares = squares = _number(reader, "squares", state["squares"])
        spread = count * squares - total * total
        if spread < 0 or (count < 2 and spread) or (not count and squares):
            raise reader.refuse("squares", "does not fit to the count and the total")
        return result


@_equation("EQ-STAT-EXACT-001")
def _text(value: int) -> str:
    """Return an integer as an odd hexadecimal number and a power of two.

    References:
        [EQ-STAT-EXACT-001]. No equation is evaluated.

    """
    zeros = max(0, (value & -value).bit_length() - 1)
    return f"{value >> zeros:#x}p{zeros}"


@_equation("EQ-STAT-EXACT-001")
def _number(reader: StateReader, name: str, text: object) -> int:
    """Return the integer that :func:`_text` wrote.

    Raises:
        AccumulatorStateError: If the text is another one.

    References:
        [EQ-STAT-EXACT-001]. No equation is evaluated.

    """
    if isinstance(text, str) and _NUMBER.fullmatch(text) and len(text) < 10_000:
        digits, zeros = text.split("p")
        if len(zeros) < 5:
            value = int(digits, 16) << int(zeros)
            if _text(value) == text:
                return value
    raise reader.refuse(name, "must be a hexadecimal integer and a power of two")
