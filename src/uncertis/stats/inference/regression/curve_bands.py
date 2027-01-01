"""Bands that contain a whole regression curve and not only one of its points.

The usual interval around a fitted curve holds for one place that was chosen before.
Whoever reads off a maximum, a crossing or the whole course needs a band that contains
the true curve everywhere at once. The band of Scheffé does this for all combinations of
the coefficients, also for those that belong to no place, and is therefore too wide.

The narrower band comes from geometry. The standardized curve is a path on a sphere.
The band misses the true curve if it does so at the start or if the limit is crossed
later, and the mean number of crossings is proportional to the length of this path
([EQ-LM-BAND-001]). The result is an inequality: the band never has less than the wanted
confidence, for every number of observations.

Main entry points:
    ``regression_band``: the band for a linear model with smooth basis functions.
    ``CurveBand``: limits at any place, and the numbers that belong to them.

Assumptions:
    The model is linear in its coefficients and contains the true curve. The errors are
    independent and normal with one variance.

Common pitfalls:
    - The band says nothing about new observations. They scatter around the curve.
    - The interval must be chosen before the data are seen, and the band holds there
      only.
    - A model that is wrong gives a wrong band, however wide it is.

Guide: docs/foundations/curves-and-surfaces.md

References:
    [EQ-LM-BAND-001], [REF-HOTELLING-1939], [REF-NAIMAN-1986],
    [REF-JOHANSEN-JOHNSTONE-1990], [REF-SUN-LOADER-1994].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import mul
from typing import Any, Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import confidence_probability, finite_entries, finite_real
from uncertis.numerics.geometry.curves import Curve
from uncertis.numerics.linalg import cholesky_of_covariance
from uncertis.numerics.quadrature.gauss_kronrod import gauss_kronrod
from uncertis.stats.distributions import Normal
from uncertis.stats.inference.testing.sampling_distributions import (
    chi_square_sf,
    f_sf,
    student_t_two_sided_p,
)

__all__ = ["CurveBand", "regression_band"]

Side = Literal["both", "lower", "upper"]


@dataclass(frozen=True, slots=True)
class CurveBand:
    """A band that contains a whole curve with some confidence.

    Attributes:
        factor: Half width of the band in standard errors of the fit.
        pointwise: The factor for one place that was chosen before.
        scheffe: The factor for all combinations of the coefficients.
        length: Length of the path of the standardized curve on the sphere.
        interval: The places for which the band holds.
        confidence: Probability that the band contains the whole curve, at least.
        side: ``"both"``, or the side on which the band has a limit.

    References:
        [EQ-LM-BAND-001].

    """

    factor: float
    pointwise: float
    scheffe: float
    length: float
    interval: tuple[float, float]
    confidence: float
    side: Side
    _basis: Callable[[Any], Sequence[Any]] = field(repr=False)
    _coefficients: tuple[float, ...] = field(repr=False)
    _half: tuple[tuple[float, ...], ...] = field(repr=False)

    @_equation("EQ-LM-BAND-001")
    def at(self, place: float) -> tuple[float, float, float]:
        """Return the lower limit, the fitted value and the upper limit at a place.

        Raises:
            ValueError: If the place lies outside of the interval.

        References:
            [EQ-LM-BAND-001].

        """
        x = finite_real(place, "the place")
        low, high = self.interval
        if not low <= x <= high:
            raise ValueError("the band holds inside of its interval only")
        row = [float(v) for v in self._basis(x)]
        value = math.fsum(a * b for a, b in zip(self._coefficients, row, strict=True))
        size = math.hypot(*_scaled(self._half, row))
        below = value - self.factor * size if self.side != "upper" else -math.inf
        above = value + self.factor * size if self.side != "lower" else math.inf
        return below, value, above


@_equation("EQ-LM-BAND-001")
def _scaled(half: Sequence[Sequence[float]], row: Sequence[float]) -> tuple[float, ...]:
    """Return ``L' b`` for a lower triangular matrix.

    References:
        [EQ-LM-BAND-001].

    """
    size = len(row)
    return tuple(
        math.fsum(half[i][j] * row[i] for i in range(j, size)) for j in range(size)
    )


@_equation("EQ-LM-BAND-001")
@_source("REF-NAIMAN-1986", where=None, relation="background")
@_source("REF-JOHANSEN-JOHNSTONE-1990", where=None, relation="background")
@_source("REF-SUN-LOADER-1994", where=None, relation="background")
@_scientific_method(
    "uncertis.regression_band", operation="stats.regression.simultaneous_band"
)
def regression_band(
    basis: Callable[[Any], Sequence[Any]],
    coefficients: Sequence[float],
    covariance: Sequence[Sequence[float]],
    interval: tuple[float, float],
    *,
    degrees: int | None = None,
    confidence: float = 0.95,
    side: Side = "both",
) -> CurveBand:
    """Return a band that contains a whole regression curve.

    For a result of ``fit_linear_model`` use its ``coefficients``, ``covariance`` and
    ``df_residual``.

    Args:
        basis: The row of the design at a place, written with operators and ``admath``.
        coefficients: Fitted coefficients.
        covariance: Their estimated covariance.
        interval: The places for which the band shall hold.
        degrees: Degrees of freedom of the estimated variance; none if it is known.
        confidence: Probability that the band contains the whole curve.
        side: ``"both"``, or ``"lower"`` or ``"upper"`` for one limit only.

    Raises:
        ValueError: If the sizes do not fit, the covariance is not positive definite, or
            all basis functions vanish at a place.

    Equation:
        [EQ-LM-BAND-001].

    References:
        [EQ-LM-BAND-001], [REF-NAIMAN-1986], [REF-JOHANSEN-JOHNSTONE-1990],
        [REF-SUN-LOADER-1994].

    """
    level = confidence_probability(confidence)
    if side not in {"both", "lower", "upper"}:
        raise ValueError("side must be 'both', 'lower' or 'upper'")
    if degrees is not None and degrees < 1:
        raise ValueError("at least one degree of freedom is needed")
    low, high = (finite_real(v, "the interval") for v in interval)
    if not low < high:
        raise ValueError("the interval must not be empty")
    values = tuple(map(float, coefficients))
    rows = tuple(tuple(map(float, row)) for row in covariance)
    finite_entries((values, rows), "coefficients and covariance")
    size = len(values)
    if len(rows) != size or any(len(row) != size for row in rows):
        raise ValueError("the covariance needs a row for every coefficient")
    half = cholesky_of_covariance(rows)
    path = _path(basis, half, low, high) if size > 1 else _Path(0.0, 0.0, 1.0)

    @_equation("EQ-LM-BAND-001")
    def missed(factor: float) -> float:
        """Return a bound of the probability that the band misses the curve.

        References:
            [EQ-LM-BAND-001].

        """
        return _missed(factor, path, size, degrees, side)

    pointwise = _solved(lambda c: _ends(c, degrees, side), 1.0 - level)
    tube = _solved(missed, 1.0 - level)
    scheffe = _solved(lambda c: _beyond(c, size, degrees), 1.0 - level)
    return CurveBand(
        min(tube, scheffe),
        pointwise,
        scheffe,
        path.length,
        (low, high),
        level,
        side,
        basis,
        values,
        half,
    )


@dataclass(frozen=True, slots=True)
class _Path:
    """The standardized curve as a path on a sphere.

    Attributes:
        length: Its length.
        gap: Angle between its ends.
        narrow: Cosine of half of the largest angle between two of its points.

    References:
        [EQ-LM-BAND-001].

    """

    length: float
    gap: float
    narrow: float


@_equation("EQ-LM-BAND-001")
def _path(
    basis: Callable[[Any], Sequence[Any]],
    half: Sequence[Sequence[float]],
    low: float,
    high: float,
) -> _Path:
    """Return the length of the path on the sphere and the positions of its points.

    Raises:
        ValueError: If all basis functions vanish at a place.

    References:
        [EQ-LM-BAND-001].

    """
    curve = Curve(basis, len(half))

    @_equation("EQ-LM-BAND-001")
    def seen(x: float) -> tuple[list[float], float]:
        """Return the point on the sphere and its speed.

        References:
            [EQ-LM-BAND-001].

        """
        row, slope = (_scaled(half, v) for v in curve.derivatives(x, 1))
        size = math.hypot(*row)
        if size == 0.0:
            raise ValueError("all basis functions vanish at a place")
        spot = [v / size for v in row]
        share = math.fsum(map(mul, spot, slope))
        return spot, math.hypot(
            *((b - share * a) / size for a, b in zip(spot, slope, strict=True))
        )

    # A little more than the computed length keeps the band on the safe side.
    found = gauss_kronrod(lambda x: seen(x)[1], low, high, abs_tol=1e-9, rel_tol=1e-9)
    # Every pair of points gives a correct bound. The one that is farthest apart on a
    # grid is nearly the best.
    count = 64
    spots = [seen(low + (high - low) * k / count)[0] for k in range(count + 1)]
    widest = min(math.fsum(map(mul, a, b)) for a, b in itertools.combinations(spots, 2))
    apart = math.dist(spots[0], spots[-1])
    return _Path(
        found.value + found.error_estimate,
        2.0 * math.asin(min(0.5 * apart, 1.0)),
        math.sqrt(max(0.5 * (1.0 + widest), 0.0)),
    )


@_equation("EQ-LM-BAND-001")
def _missed(
    factor: float, path: _Path, size: int, degrees: int | None, side: Side
) -> float:
    """Return the smallest bound of the probability that the band misses the curve.

    References:
        [EQ-LM-BAND-001].

    """
    if size == 1:
        return _ends(factor, degrees, side)
    open_path = _along(factor, path.length, degrees, side)
    open_path += _ends(factor, degrees, side)
    if size == 2 and side == "both":
        open_path -= _overlap(factor, path.length, degrees)
    # The path is closed by the shortest way between its ends. A limit that is never
    # crossed on a closed path is exceeded everywhere, also at two distant points.
    round_trip = _along(factor, path.length + path.gap, degrees, side)
    if path.narrow > 0.0:
        round_trip += _ends(factor / path.narrow, degrees, side)
    if side != "both":
        return min(open_path, round_trip)
    # With two limits the path may as well end at the opposite of its start.
    other = _along(factor, path.length + math.pi - path.gap, degrees, side)
    return min(open_path, round_trip, other)


@_equation("EQ-LM-BAND-001")
def _along(factor: float, length: float, degrees: int | None, side: Side) -> float:
    """Return the mean number of times that the limit is crossed outwards.

    References:
        [EQ-LM-BAND-001].

    """
    if degrees is None:
        near = math.exp(-0.5 * factor * factor)
    else:
        near = math.exp(-0.5 * degrees * math.log1p(factor * factor / degrees))
    return length / math.pi * near * (1.0 if side == "both" else 0.5)


@_equation("EQ-LM-BAND-001")
def _ends(factor: float, degrees: int | None, side: Side) -> float:
    """Return the probability that the limit is exceeded at one place.

    References:
        [EQ-LM-BAND-001].

    """
    if degrees is None:
        both = 2.0 * Normal(0.0, 1.0).sf(factor)
    else:
        both = student_t_two_sided_p(factor, degrees)
    return both if side == "both" else 0.5 * both


@_equation("EQ-LM-BAND-001")
def _overlap(factor: float, length: float, degrees: int | None) -> float:
    """Return what the bound counts twice if the path lies on a circle.

    With two coefficients the path is an arc. The directions of the errors for which the
    band fails are an arc and its opposite, and both meet if they are longer than half
    of the circle.

    References:
        [EQ-LM-BAND-001].

    """
    if length >= math.pi or factor <= 0.0:
        return 0.0
    start = factor / math.sin(0.5 * length)

    @_equation("EQ-LM-BAND-001")
    def excess(share: float) -> float:
        """Return the excess, weighted with the law of the distance.

        References:
            [EQ-LM-BAND-001]. ``share`` is the probability of a larger distance,
            relative to that of ``start``.

        """
        if share <= 0.0:
            return length / math.pi
        if degrees is None:
            square = start * start - 2.0 * math.log(share)
        else:
            whole = (
                math.log1p(start * start / degrees) - 2.0 * math.log(share) / degrees
            )
            square = degrees * math.expm1(whole)
        angle = math.acos(min(factor / math.sqrt(square), 1.0))
        return (length + 2.0 * angle) / math.pi - 1.0

    if degrees is None:
        weight = math.exp(-0.5 * start * start)
    else:
        weight = math.exp(-0.5 * degrees * math.log1p(start * start / degrees))
    found = gauss_kronrod(excess, 0.0, 1.0, abs_tol=1e-10, rel_tol=1e-9)
    return weight * max(found.value - found.error_estimate, 0.0)


@_equation("EQ-LM-BAND-001")
def _beyond(factor: float, size: int, degrees: int | None) -> float:
    """Return the probability that some combination misses, for all combinations.

    References:
        [EQ-LM-BAND-001].

    """
    if degrees is None:
        return chi_square_sf(factor * factor, size)
    return f_sf(factor * factor / size, size, degrees)


@_equation("EQ-LM-BAND-001")
def _solved(tail: Callable[[float], float], share: float) -> float:
    """Return the smallest factor whose bound does not exceed a share.

    References:
        [EQ-LM-BAND-001].

    """
    low, high = 0.0, 1.0
    while tail(high) > share:
        low, high = high, 2.0 * high
    while True:
        middle = 0.5 * (low + high)
        if middle in {low, high}:
            return high
        if tail(middle) > share:
            low = middle
        else:
            high = middle
