"""Quantiles of data that nobody keeps, between two numbers that hold them.

The quantiles of a sample follow from the sorted sample, but a hundred million numbers
take gigabytes. :class:`BinnedCounts` keeps how many numbers lie in each bin. A bin
holds all floats with the same sign, the same exponent and the same first binary digits
behind the leading one, so its width is a fixed part of its numbers. The bins do not
depend on the data. So two sets of counts can be added, and the result is the same for
every order and every division of the data.

Every number of the sorted sample lies in a known bin. So the answers are pairs of
floats with the quantile between them, and not estimates.

Main entry points:
    ``BinnedCounts``: counts, bounds for quantiles and for numbers above a threshold.

Assumptions:
    The values are finite floats. The intervals with a confidence are for independent
    draws from one law.

Common pitfalls:
    - One value at a time is slow. Give whole lists to :meth:`BinnedCounts.extend`.
    - The bounds are 0.1 % apart with ten digits, however many values there are. If a
      certain threshold matters, count the values above it
      (:class:`~uncertis.stats.descriptive.ExceedanceCounter`).

Experimental (unreleased; ADR-0722).

References:
    [EQ-STAT-BINS-001], [REF-MASSON-RIM-LEE-2019], [REF-HARTMANN-SCHLOSSNAGLE-2020].

"""

from __future__ import annotations

import math
import struct
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from itertools import accumulate, islice
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import confidence_probability, integer_at_least
from uncertis.core.kernels import compiled
from uncertis.core.validation import require_finite_real
from uncertis.stats.descriptive.accumulator_state import (
    ACCUMULATOR_STATE_VERSION,
    StateReader,
    encode_float,
)

__all__ = ["BinnedCounts"]

#: Binary digits of a float behind the leading one.
_DIGITS: Final = 52
#: More digits need too much memory for one exponent.
MOST_DIGITS: Final = 20
#: Values are taken in portions of this size.
_PORTION: Final = 1 << 16
_FIELDS = ("digits", "minimum", "maximum", "bins")
#: The chance of each side of an interval is taken a little smaller than it has to be,
#: because the distribution function of a count is not exact.
_CAUTION: Final = 1.0 - 1e-6

Lists = tuple[list[int], list[int], float, float]


@_equation("EQ-STAT-BINS-001")
@compiled("binned_counts")
def _binned(values: Sequence[float], digits: int) -> Lists | None:
    """Return the keys of the bins that values are in, and their counts.

    The bits of a positive float, read as an integer, are in the order of the numbers.
    So the first of them are the key of a bin, and keys are in the order of the bins.
    The key of a negative number is ``-1 - k`` if ``k`` is that of its absolute value.

    Returns:
        Ascending keys, their counts, the smallest and the largest value; ``None`` if
        one of the values is not a finite ``float``.

    Equation:
        [EQ-STAT-BINS-001].

    References:
        [EQ-STAT-BINS-001].

    """
    if not ({float}.issuperset(map(type, values)) and all(map(math.isfinite, values))):
        return None
    numbers = [value + 0.0 for value in values]  # Minus zero becomes zero.
    size, shift = len(numbers), _DIGITS - digits
    whole = struct.unpack(f"{size}Q", struct.pack(f"{size}d", *map(abs, numbers)))
    pairs = zip(whole, numbers, strict=True)
    keys = [k >> shift if x >= 0.0 else -1 - (k >> shift) for k, x in pairs]
    counts = Counter(keys)
    ordered = sorted(counts)
    return ordered, [counts[k] for k in ordered], min(numbers), max(numbers)


@_equation("EQ-STAT-BINS-001")
def _float_of(bits: int) -> float:
    """Return the positive float with these bits.

    References:
        [EQ-STAT-BINS-001]. No equation is evaluated.

    """
    return float(struct.unpack("d", struct.pack("Q", bits))[0])


class BinnedCounts:
    """Counts of floats in bins whose width is a fixed part of their numbers.

    ``BinnedCounts(a).merge(BinnedCounts(b))`` equals ``BinnedCounts(a + b)``.

    Args:
        values: Finite real values to start with.
        digits: Binary digits behind the leading one that two numbers of a bin have in
            common, 1 to 20. A bin is at most ``2**-digits`` of its numbers wide. With
            the ten digits of the default this is 0.1 %.

    References:
        [EQ-STAT-BINS-001], [REF-MASSON-RIM-LEE-2019],
        [REF-HARTMANN-SCHLOSSNAGLE-2020].

    """

    __slots__ = ("_bins", "_digits", "_ordered", "_smallest", "_largest")

    @_equation("EQ-STAT-BINS-001")
    def __init__(self, values: Iterable[float] = (), *, digits: int = 10) -> None:
        """Take the first values.

        Raises:
            TypeError: If a value is not a real number.
            ValueError: If a value is not finite or ``digits`` is out of its range.

        References:
            [EQ-STAT-BINS-001].

        """
        self._digits = integer_at_least(digits, "digits")
        if digits > MOST_DIGITS:
            raise ValueError(f"digits must be at most {MOST_DIGITS}")
        self._bins: dict[int, int] = {}
        #: Ascending keys and the sums of counts up to them, or None after a change.
        self._ordered: tuple[list[int], list[int]] | None = None
        self._smallest, self._largest = math.inf, -math.inf
        self.extend(values)

    @_equation("EQ-STAT-BINS-001")
    def extend(self, values: Iterable[float]) -> None:
        """Add many values. If one of them is refused, none is added.

        Raises:
            TypeError: If a value is not a real number.
            ValueError: If a value is not finite.

        Equation:
            [EQ-STAT-BINS-001].

        References:
            [EQ-STAT-BINS-001].

        """
        stream, found = iter(values), []
        while portion := list(islice(stream, _PORTION)):
            some = _binned(portion, self._digits)
            if some is None:
                real = [require_finite_real(v, name="value") for v in portion]
                some = _binned(real, self._digits)
                assert some is not None
            found.append(some)
        for keys, counts, smallest, largest in found:
            self._add(keys, counts, smallest, largest)

    @_equation("EQ-STAT-BINS-001")
    def _add(
        self,
        keys: Iterable[int],
        counts: Iterable[int],
        smallest: float,
        largest: float,
    ) -> None:
        """Add counts of bins.

        References:
            [EQ-STAT-BINS-001].

        """
        bins = self._bins
        for key, count in zip(keys, counts, strict=True):
            bins[key] = bins.get(key, 0) + count
        self._ordered = None
        self._smallest = min(self._smallest, smallest)
        self._largest = max(self._largest, largest)

    @_equation("EQ-STAT-BINS-001")
    def merge(self, other: BinnedCounts) -> BinnedCounts:
        """Return the counts of both sets of values together.

        Raises:
            TypeError: If ``other`` is something else.
            ValueError: If it has another number of digits.

        Equation:
            [EQ-STAT-BINS-001].

        References:
            [EQ-STAT-BINS-001].

        """
        if not isinstance(other, BinnedCounts):
            raise TypeError("other must be a BinnedCounts")
        if other._digits != self._digits:
            raise ValueError("both must have the same number of digits")
        result = BinnedCounts(digits=self._digits)
        for part in (self, other):
            keys, counts = part._bins.keys(), part._bins.values()
            result._add(keys, counts, part._smallest, part._largest)
        return result

    @property
    @_equation("EQ-STAT-BINS-001")
    def digits(self) -> int:
        """Return how many binary digits the numbers of a bin have in common.

        References:
            [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        return self._digits

    @property
    @_equation("EQ-STAT-BINS-001")
    def count(self) -> int:
        """Return the number of values.

        References:
            [EQ-STAT-BINS-001].

        """
        ends = self._in_order()[1]
        return ends[-1] if ends else 0

    @property
    @_equation("EQ-STAT-BINS-001")
    def minimum(self) -> float:
        """Return the smallest value.

        Raises:
            ValueError: If there are no values.

        References:
            [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        self._require_values()
        return self._smallest

    @property
    @_equation("EQ-STAT-BINS-001")
    def maximum(self) -> float:
        """Return the largest value.

        Raises:
            ValueError: If there are no values.

        References:
            [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        self._require_values()
        return self._largest

    @_equation("EQ-STAT-BINS-001")
    def _require_values(self) -> None:
        """Refuse a question about no values.

        References:
            [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        if not self._bins:
            raise ValueError("at least one value is needed")

    @_equation("EQ-STAT-BINS-001")
    def _in_order(self) -> tuple[list[int], list[int]]:
        """Return the ascending keys and how many values lie in the bins up to each.

        References:
            [EQ-STAT-BINS-001].

        """
        if self._ordered is None:
            keys = sorted(self._bins)
            self._ordered = keys, list(accumulate(map(self._bins.__getitem__, keys)))
        return self._ordered

    @_equation("EQ-STAT-BINS-001")
    def _ends_of(self, key: int) -> tuple[float, float]:
        """Return the smallest and the largest float of a bin.

        References:
            [EQ-STAT-BINS-001].

        """
        shift = _DIGITS - self._digits
        place = key if key >= 0 else -1 - key
        near, far = _float_of(place << shift), _float_of((place + 1 << shift) - 1)
        if key >= 0:
            return near, far
        return -far, -near if near else -_float_of(1)

    @_equation("EQ-STAT-BINS-001")
    def bins(self) -> tuple[tuple[float, float, int], ...]:
        """Return the smallest float, the largest float and the count of every bin.

        Only bins with values are listed, in ascending order.

        References:
            [EQ-STAT-BINS-001].

        """
        keys, _ = self._in_order()
        return tuple([(*self._ends_of(key), self._bins[key]) for key in keys])

    @_equation("EQ-STAT-BINS-001")
    def order_statistic(self, rank: int) -> tuple[float, float]:
        """Return two floats with one number of the sorted sample between them.

        Args:
            rank: 1 for the smallest value up to :attr:`count` for the largest one.

        Returns:
            The bounds; they are equal for the first and the last number.

        Raises:
            TypeError: If the rank is not an integer.
            ValueError: If there is no such number.

        Equation:
            [EQ-STAT-BINS-001].

        References:
            [EQ-STAT-BINS-001].

        """
        size = self.count
        if integer_at_least(rank, "rank") > size:
            raise ValueError(f"rank must be at most {size}")
        if rank in (1, size):
            end = self._smallest if rank == 1 else self._largest
            return end, end
        keys, ends = self._in_order()
        low, high = self._ends_of(keys[bisect_left(ends, rank)])
        return max(low, self._smallest), min(high, self._largest)

    @_equation("EQ-STAT-BINS-001")
    @_equation("EQ-STAT-QUANT-001")
    def quantile(self, probability: float) -> tuple[float, float]:
        """Return two floats with a quantile of the sample between them.

        The quantile of type 7 lies between two neighbours of the sorted sample. The
        bounds hold both, and so every number that is formed between them.

        Args:
            probability: From 0 for the smallest value to 1 for the largest one.

        Raises:
            TypeError: If the probability is not a real number.
            ValueError: If it lies outside of ``[0, 1]`` or there are no values.

        Equation:
            [EQ-STAT-BINS-001], [EQ-STAT-QUANT-001].

        References:
            [EQ-STAT-BINS-001].

        """
        level = require_finite_real(probability, name="probability")
        if not 0.0 <= level <= 1.0:
            raise ValueError("probability must lie between zero and one")
        self._require_values()
        numerator, denominator = level.as_integer_ratio()
        before, rest = divmod((self.count - 1) * numerator, denominator)
        low, high = self.order_statistic(before + 1)
        return low, self.order_statistic(before + 2)[1] if rest else high

    @_equation("EQ-PROP-QCI-001")
    @_equation("EQ-STAT-BINS-001")
    @_source("REF-DAVID-NAGARAJA-2003", where="Section 7.1", relation="background")
    def quantile_interval(
        self, probability: float, *, confidence: float = 0.95
    ) -> tuple[float, float]:
        """Return an interval that holds the quantile of the law of the values.

        The values have to be independent draws. The interval lies between two numbers
        of the sorted sample, whose ranks follow from the binomial law, whatever the law
        of the values is. The outer ends of their bins take their places.

        Args:
            probability: Level of the quantile, strictly between 0 and 1.
            confidence: Smallest probability with which the interval holds it.

        Raises:
            TypeError: If a level is not a real number.
            ValueError: If a level is outside of its range, or if there are too few
                values for this confidence.

        Equation:
            [EQ-PROP-QCI-001], [EQ-STAT-BINS-001].

        References:
            [REF-DAVID-NAGARAJA-2003, Section 7.1], [EQ-STAT-BINS-001].

        """
        level = require_finite_real(probability, name="probability")
        if not 0.0 < level < 1.0:
            raise ValueError("probability must be strictly between zero and one")
        tail = 0.5 * (1.0 - confidence_probability(confidence)) * _CAUTION
        self._require_values()
        from uncertis.stats.distributions.discrete.binomial import Binomial

        size = self.count
        law = Binomial(size, level)
        lower = int(law.quantile(tail))
        ranks = range(size + 1)
        upper = 1 + bisect_left(ranks, True, key=lambda k: law.sf(float(k)) <= tail)
        if lower < 1 or upper > size:
            raise ValueError(
                f"{size} values are too few for the {level:g} quantile with the "
                f"confidence {confidence:g}"
            )
        return self.order_statistic(lower)[0], self.order_statistic(upper)[1]

    @_equation("EQ-STAT-BINS-001")
    def count_above(self, threshold: float) -> tuple[int, int]:
        """Return the smallest and the largest possible number of values above a number.

        They differ by the count of the bin that holds the threshold.

        Args:
            threshold: Finite real number.

        Raises:
            TypeError: If the threshold is not a real number.
            ValueError: If it is not finite.

        Equation:
            [EQ-STAT-BINS-001].

        References:
            [EQ-STAT-BINS-001].

        """
        limit = require_finite_real(threshold, name="threshold")
        size = self.count
        if not size or limit >= self._largest:
            return 0, 0
        if limit < self._smallest:
            return size, size
        found = _binned([limit], self._digits)
        assert found is not None
        key = found[0][0]
        keys, ends = self._in_order()
        place = bisect_left(keys, key)
        before = ends[place - 1] if place else 0
        inside = place < len(keys) and keys[place] == key
        if not inside or limit == self._ends_of(key)[1]:
            above = size - (ends[place] if inside else before)
            return above, above
        # The smallest value is at most the threshold and the largest one is above it.
        least = size - ends[place] + (self._largest <= self._ends_of(key)[1])
        most = size - before - (self._smallest >= self._ends_of(key)[0])
        return least, most

    @_equation("EQ-STAT-BINS-001")
    def __eq__(self, other: object) -> bool:
        """Return whether both have the same bins, counts and extreme values.

        References:
            [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        if not isinstance(other, BinnedCounts):
            return NotImplemented
        return (self._digits, self._smallest, self._largest, self._bins) == (
            other._digits,
            other._smallest,
            other._largest,
            other._bins,
        )

    __hash__ = None  # type: ignore[assignment]

    @_equation("EQ-STAT-BINS-001")
    def __repr__(self) -> str:
        """Return the count, the number of bins and the extreme values.

        References:
            [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        if not self._bins:
            return f"BinnedCounts(count=0, digits={self._digits})"
        return (
            f"BinnedCounts(count={self.count}, digits={self._digits}, "
            f"bins={len(self._bins)}, minimum={self._smallest!r}, "
            f"maximum={self._largest!r})"
        )

    @_equation("EQ-STAT-BINS-001")
    def to_state(self) -> dict[str, object]:
        """Return the state as plain JSON data, without loss.

        Neighbouring bins are written as one key and a list of their counts.

        References:
            [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        rows: list[list[int]] = []
        for key in self._in_order()[0]:
            if rows and key == rows[-1][0] + len(rows[-1]) - 1:
                rows[-1].append(self._bins[key])
            else:
                rows.append([key, self._bins[key]])
        ends = (self._smallest, self._largest) if self._bins else (0.0, 0.0)
        return {
            "schema_version": ACCUMULATOR_STATE_VERSION,
            "type": "BinnedCounts",
            "digits": self._digits,
            "minimum": encode_float(ends[0]),
            "maximum": encode_float(ends[1]),
            "bins": rows,
        }

    @classmethod
    @_equation("EQ-STAT-BINS-001")
    def from_state(cls, state: Mapping[str, Any]) -> BinnedCounts:
        """Return the counts that :meth:`to_state` wrote.

        Raises:
            AccumulatorStateError: If a field is missing, unknown or malformed, or if
                the extreme values do not lie in the first and the last bin.

        References:
            [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        reader = StateReader(state, _FIELDS, type_name="BinnedCounts")
        digits = reader.integer("digits", minimum=1)
        if digits > MOST_DIGITS:
            raise reader.refuse("digits", f"must be at most {MOST_DIGITS}")
        smallest, largest = reader.real("minimum"), reader.real("maximum")
        result = cls(digits=digits)
        last = -(1 << 11 + digits) - 1
        for item in reader.items("bins"):
            row = list(item) if isinstance(item, list | tuple) else []
            whole = {int}.issuperset(map(type, row))
            if not whole or len(row) < 2 or row[0] <= last or min(row[1:]) < 1:
                raise reader.refuse("bins", "must be ascending keys with their counts")
            last = row[0] + len(row) - 2
            keys = range(row[0], last + 1)
            result._add(keys, row[1:], smallest, largest)
        if last >= 2047 << digits or min(result._bins, default=0) < -(2047 << digits):
            raise reader.refuse("bins", "has a key that no finite float has")
        if result._bins:
            ends = _binned([smallest, largest], digits)
            keys_there = result._in_order()[0]
            if ends is None or (ends[0][0], ends[0][-1]) != (
                keys_there[0],
                keys_there[-1],
            ):
                raise reader.refuse("bins", "does not fit to the extreme values")
        return result
