"""Variance and standard deviation of the module ``statistics`` from exact sums.

``statistics.variance`` adds fractions and rounds once, so its result does not depend
on how it is calculated. The functions here return the same floats, and the same kinds
of errors, from the exact sums of :mod:`uncertis.stats.descriptive.exact_moments`.
Everything that is not a finite ``float`` is left to ``statistics``.

References:
    [EQ-STAT-EXACT-001], [REF-PYTHON-STATISTICS].

"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.stats.descriptive.exact_moments import (
    _UNIT,
    _float_sums,
    _quotient,
    _root,
)

__all__ = ["pstdev", "pvariance", "stdev", "variance", "variance_and_stdev"]


@_equation("EQ-STAT-EXACT-001")
def _spread(values: Sequence[float], less: int) -> tuple[int, int] | None:
    """Return numerator and divisor of the variance in units of ``2**-2148``.

    Args:
        values: The data.
        less: 1 for a sample, 0 for a population.

    Returns:
        Two integers, or ``None`` if ``statistics`` has to find the answer or the error.

    References:
        [EQ-STAT-EXACT-001].

    """
    count = len(values)
    sums = _float_sums(values) if count > less else None
    if sums is None:
        return None
    total, squares = sums
    return count * squares - total * total, count * (count - less)


@_source("REF-PYTHON-STATISTICS", where=None, relation="background")
def _as_sequence(values: Iterable[float]) -> Sequence[float]:
    """Return a list or tuple as it is, and everything else as a list.

    References:
        [REF-PYTHON-STATISTICS]. No equation is evaluated.

    """
    return values if isinstance(values, list | tuple) else list(values)


@_equation("EQ-STAT-EXACT-001")
def variance(values: Iterable[float]) -> float:
    """Return ``statistics.variance(values)``, the variance with ``n - 1``.

    References:
        [EQ-STAT-EXACT-001].

    """
    data = _as_sequence(values)
    found = _spread(data, 1)
    if found is None:
        return statistics.variance(data)
    return _quotient(*found, 2 * _UNIT, "the variance")


@_equation("EQ-STAT-EXACT-001")
def pvariance(values: Iterable[float]) -> float:
    """Return ``statistics.pvariance(values)``, the variance with ``n``.

    References:
        [EQ-STAT-EXACT-001].

    """
    data = _as_sequence(values)
    found = _spread(data, 0)
    if found is None:
        return statistics.pvariance(data)
    return _quotient(*found, 2 * _UNIT, "the variance")


@_equation("EQ-STAT-EXACT-001")
def stdev(values: Iterable[float]) -> float:
    """Return ``statistics.stdev(values)``, the root of :func:`variance`.

    References:
        [EQ-STAT-EXACT-001].

    """
    data = _as_sequence(values)
    found = _spread(data, 1)
    return statistics.stdev(data) if found is None else _root(*found, _UNIT)


@_equation("EQ-STAT-EXACT-001")
def variance_and_stdev(values: Iterable[float]) -> tuple[float, float]:
    """Return both :func:`variance` and :func:`stdev`, which rest on the same sums.

    References:
        [EQ-STAT-EXACT-001].

    """
    data = _as_sequence(values)
    found = _spread(data, 1)
    if found is None:
        return statistics.variance(data), statistics.stdev(data)
    return _quotient(*found, 2 * _UNIT, "the variance"), _root(*found, _UNIT)


@_equation("EQ-STAT-EXACT-001")
def pstdev(values: Iterable[float]) -> float:
    """Return ``statistics.pstdev(values)``, the root of :func:`pvariance`.

    References:
        [EQ-STAT-EXACT-001].

    """
    data = _as_sequence(values)
    found = _spread(data, 0)
    return statistics.pstdev(data) if found is None else _root(*found, _UNIT)
