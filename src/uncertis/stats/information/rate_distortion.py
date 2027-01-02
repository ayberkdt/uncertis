"""How few bits describe a quantity up to a given error, with proof.

A measured value is stored, sent or used in a decision with a limited accuracy. For a
law of the value and a measure of the error, the rate-distortion function is the least
information that any description must carry so that the mean error stays below a limit.
It is a limit for quantizers, for data links and for models that replace a table.

The least information solves a convex problem. Every law of the descriptions gives a
lower bound by duality, and every way to describe the value gives an upper bound
([EQ-INFO-RD-001]). Both are evaluated with outward rounding.

Main entry points:
    ``rate_distortion``: finite laws with any measure of the error.
    ``reverse_water_filling``: normal vectors with the squared error.
    ``squared_error_rate``: two bounds for any law with a density.
    ``information_bottleneck``: a short description that keeps the information about
        something else. Its problem is not convex; the result is a local optimum.

Assumptions:
    Many values are described together. A single value on its own can need more.

Common pitfalls:
    - The mean error is limited, not the largest one. Forbid a pair of value and
      description with an infinite error.
    - The rate depends on the law. For the law with the largest variance, the normal
      one, the squared error is the most expensive.

Guide: docs/foundations/information-limits.md

References:
    [EQ-INFO-RD-001], [EQ-INFO-RD-002], [EQ-INFO-RD-003], [EQ-INFO-RD-004],
    [REF-BLAHUT-1972], [REF-CSISZAR-1974], [REF-COVER-THOMAS-2006],
    [REF-TISHBY-PEREIRA-BIALEK-2000].

"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real, integer_at_least
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.linalg import cholesky, cholesky_solve
from uncertis.numerics.verified import Interval
from uncertis.stats.distributions import ContinuousDistribution
from uncertis.stats.information._proof import exp as _exp
from uncertis.stats.information._proof import log as _log
from uncertis.stats.information._units import InformationUnit, unit_factor
from uncertis.stats.information.channels import _numbers
from uncertis.stats.information.differential import differential_entropy

__all__ = [
    "Bottleneck",
    "RateDistortion",
    "ReverseWaterFilling",
    "information_bottleneck",
    "rate_distortion",
    "reverse_water_filling",
    "squared_error_rate",
]

Vector = tuple[float, ...]
Rows = tuple[Vector, ...]


@dataclass(frozen=True, slots=True)
class RateDistortion:
    """The least information that keeps the mean error below a limit.

    Attributes:
        lower: Proved lower bound of the information.
        upper: Proved upper bound; ``conditional`` needs no more.
        conditional: For every value the probabilities of its descriptions.
        outputs: Law of the descriptions.
        distortion: Mean error of ``conditional``; at most the limit.
        slope: By how much the information falls if the limit grows by one unit;
            infinite if only the best description of every value keeps the limit.
        converged: Whether the bounds are as near as was asked for.
        unit: Unit of the information.

    References:
        [EQ-INFO-RD-001].

    """

    lower: float
    upper: float
    conditional: Rows
    outputs: Vector
    distortion: float
    slope: float
    converged: bool
    unit: str

    @property
    @_equation("EQ-INFO-RD-001")
    def value(self) -> float:
        """Return the middle of both bounds.

        References:
            [EQ-INFO-RD-001].

        """
        return 0.5 * (self.lower + self.upper)


class _Dual:
    """The dual problem ``max p . u - s`` subject to one constraint per description.

    ``c_y = sum_x p_x exp(u_x - s d_xy)`` must stay below one. Errors are counted from
    the smallest one of every value on, in units of what the limit allows beyond it.

    References:
        [EQ-INFO-RD-001], [REF-CSISZAR-1974].

    """

    @_equation("EQ-INFO-RD-001")
    def __init__(self, source: Vector, errors: Rows, limited: bool) -> None:
        """Store the law of the values and their errors; infinite ones are forbidden.

        References:
            [EQ-INFO-RD-001].

        """
        self.source, self.errors, self.limited = source, errors, limited
        self.count, self.width = len(source), len(errors[0])
        self.logs = [0.0] * self.count
        self.slope = 1.0 if limited else 0.0
        top = max(self._loads(self.logs, self.slope)[1])
        self.logs = [-math.log(2.0 * top)] * self.count

    @_equation("EQ-INFO-RD-001")
    def _loads(
        self, logs: Sequence[float], slope: float
    ) -> tuple[list[list[float]], list[float]]:
        """Return the terms of all constraints and their sums.

        References:
            [EQ-INFO-RD-001].

        """
        terms = []
        for p, u, line in zip(self.source, logs, self.errors, strict=True):
            terms.append(
                [
                    p * math.exp(min(u - slope * d, 700.0)) if d < math.inf else 0.0
                    for d in line
                ]
            )
        return terms, [math.fsum(column) for column in zip(*terms, strict=True)]

    @_equation("EQ-INFO-RD-001")
    def follow(self, tolerance: float) -> Vector:
        """Follow the central path and return the law of the descriptions.

        The probabilities ``q_y``, the slacks ``z_y`` of the constraints and the dual
        variables move together, so that no small number is the difference of two large
        ones.

        References:
            [EQ-INFO-RD-001].

        """
        terms, loads = self._loads(self.logs, self.slope)
        slack = [1.0 - c for c in loads]
        goal = 1.0 / self.width
        shares = [goal / z for z in slack]
        spare = goal / self.slope if self.limited else 0.0
        last = 0.25 * tolerance / (self.width + 1)
        small = 0
        for _ in range(400):
            size = self.count + self.limited
            weighted = [
                [w * q for w, q in zip(line, shares, strict=True)] for line in terms
            ]
            steep = [q / z for q, z in zip(shares, slack, strict=True)]
            miss = [1.0 - c - z for c, z in zip(loads, slack, strict=True)]
            pull = [
                (goal - q * z - q * r) / z
                for q, z, r in zip(shares, slack, miss, strict=True)
            ]
            slopes = [line[:] for line in terms]  # rows of the derivatives of c_y
            turned = [
                [w * d if w > 0.0 else 0.0 for w, d in zip(line, errors, strict=True)]
                for line, errors in zip(terms, self.errors, strict=True)
            ]
            if self.limited:
                slopes.append(
                    [-math.fsum(column) for column in zip(*turned, strict=True)]
                )
            matrix = [[0.0] * size for _ in range(size)]
            for i, line in enumerate(slopes):
                bent = [v * h for v, h in zip(line, steep, strict=True)]
                for j in range(i + 1):
                    matrix[i][j] = math.fsum(map(mul, bent, slopes[j]))
            right = []
            for i, line in enumerate(weighted):
                total = math.fsum(line)
                matrix[i][i] += total
                right.append(self.source[i] - total)
            if self.limited:
                row = matrix[-1]
                for i, line in enumerate(turned):
                    row[i] -= math.fsum(map(mul, line, shares))
                row[-1] += (
                    math.fsum(
                        v * d * q
                        for line, errors in zip(turned, self.errors, strict=True)
                        for v, d, q in zip(line, errors, shares, strict=True)
                        if v > 0.0
                    )
                    + spare / self.slope
                )
                right.append(
                    -1.0
                    - math.fsum(map(mul, slopes[-1], shares))
                    + spare
                    + (goal - spare * self.slope) / self.slope
                )
            residual = math.sqrt(math.fsum(v * v for v in right))
            right = [
                r - math.fsum(map(mul, line, pull))
                for r, line in zip(right, slopes, strict=True)
            ]
            try:
                step = cholesky_solve(cholesky(tuple(map(tuple, matrix))), tuple(right))
            except ValueError:
                break
            along = [
                math.fsum(map(mul, column, step))
                for column in zip(*slopes, strict=True)
            ]
            d_slack = [r - v for r, v in zip(miss, along, strict=True)]
            d_shares = [
                (goal - q * z - q * d) / z
                for q, z, d in zip(shares, slack, d_slack, strict=True)
            ]
            pairs = [*zip(shares, d_shares, strict=True)]
            pairs += zip(slack, d_slack, strict=True)
            d_spare = 0.0
            if self.limited:
                d_spare = (goal - spare * self.slope - spare * step[-1]) / self.slope
                pairs += [(self.slope, step[-1]), (spare, d_spare)]
            length = min(
                [1.0, *(-0.99 * v / d for v, d in pairs if d < -0.99 * v)], default=1.0
            )
            length = min(length, 2.0 / max(map(abs, step[: self.count]), default=1.0))
            moves = step[: self.count]
            self.logs = [u + length * d for u, d in zip(self.logs, moves, strict=True)]
            shares = [q + length * d for q, d in zip(shares, d_shares, strict=True)]
            slack = [z + length * d for z, d in zip(slack, d_slack, strict=True)]
            if self.limited:
                self.slope += length * step[-1]
                spare += length * d_spare
            terms, loads = self._loads(self.logs, self.slope)
            if length > 0.5 and residual < 1e-3:
                if goal <= last:
                    small += 1
                    if small == 3:
                        break
                goal = max((0.1 if length > 0.9 else 0.4) * goal, last)
        total = math.fsum(shares)
        return tuple(q / total for q in shares)


@_equation("EQ-INFO-RD-001")
@_source("REF-BLAHUT-1972", where=None, relation="background")
def _conditional(errors: Rows, outputs: Vector, slope: float) -> list[list[float]]:
    """Return the probabilities ``q_y exp(-s d_xy)``, divided by their sums.

    References:
        [EQ-INFO-RD-001], [REF-BLAHUT-1972].

    """
    rows = []
    for line in errors:
        weights = [
            q * math.exp(-slope * d) if d < math.inf else 0.0
            for q, d in zip(outputs, line, strict=True)
        ]
        total = math.fsum(weights)
        rows.append([w / total for w in weights])
    return rows


@_equation("EQ-INFO-RD-001")
def _proved_lower(
    source: Sequence[Interval], errors: Rows, outputs: Vector, slope: float
) -> float:
    """Return a lower bound of the information that no rounding error can spoil.

    ``errors`` are intervals in the sense of their differences: they were computed from
    the given numbers with outward rounding by the caller, which passes the lower ends.

    References:
        [EQ-INFO-RD-001].

    """
    table = [
        [None if d == math.inf else _exp(Interval(-slope) * d) for d in line]
        for line in errors
    ]
    norms = []
    for line in table:
        total = Interval(0.0)
        for q, w in zip(outputs, line, strict=True):
            if w is not None and q > 0.0:
                total = total + w * q
        norms.append(total)
    if any(n.lo <= 0.0 for n in norms):
        return 0.0
    top = Interval(0.0)
    for y in range(len(outputs)):
        load = Interval(0.0)
        for p, line, n in zip(source, table, norms, strict=True):
            w = line[y]
            if w is not None:
                load = load + p * w / n
        top = Interval(max(top.lo, load.lo), max(top.hi, load.hi))
    value = -_log(top)
    for p, n in zip(source, norms, strict=True):
        value = value - p * _log(n)
    if slope > 0.0:
        value = value - slope
    return max(float(value.lo), 0.0)


@_equation("EQ-INFO-RD-001")
def _proved_upper(source: Sequence[Interval], rows: Sequence[Sequence[float]]) -> float:
    """Return an upper bound of the information of value and description.

    References:
        [EQ-INFO-RD-001].

    """
    exact = []
    for row in rows:
        total = Interval(0.0)
        for v in row:
            total = total + v
        exact.append([Interval(v) / total if v > 0.0 else None for v in row])
    value = Interval(0.0)
    for y in range(len(rows[0])):
        mean = Interval(0.0)
        for p, line in zip(source, exact, strict=True):
            w = line[y]
            if w is not None:
                mean = mean + p * w
        if mean.hi <= 0.0:
            continue
        level = _log(mean)
        for p, line in zip(source, exact, strict=True):
            w = line[y]
            if w is not None:
                value = value + p * w * (_log(w) - level)
    return max(float(value.hi), 0.0)


@_equation("EQ-INFO-RD-001")
@_source("REF-BLAHUT-1972", where=None, relation="background")
@_source("REF-CSISZAR-1974", where=None, relation="background")
@_scientific_method(
    "uncertis.rate_distortion", operation="stats.information.rate_distortion"
)
def rate_distortion(
    source: Iterable[object],
    errors: Iterable[Iterable[object]],
    limit: float,
    *,
    tolerance: float = 1e-9,
    unit: InformationUnit = "nats",
) -> RateDistortion:
    """Return the least information that keeps the mean error below a limit.

    Args:
        source: Probabilities of the values.
        errors: For every value the error of every description; ``math.inf`` forbids a
            pair.
        limit: Largest mean error.
        tolerance: Wanted distance of both bounds in nats.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the probabilities or the errors are not valid, or no description
            keeps the limit.

    Equation:
        [EQ-INFO-RD-001].

    References:
        [EQ-INFO-RD-001], [REF-BLAHUT-1972], [REF-CSISZAR-1974].

    """
    law = _numbers(source, "the law of the values")
    table = tuple(
        tuple(float(v) for v in row)  # type: ignore[arg-type]
        for row in errors
    )
    (bound,) = _numbers((limit,), "the limit")
    factor = unit_factor(unit)
    if not 0.0 < tolerance < 1.0:
        raise ValueError("the tolerance must lie between zero and one")
    if not law or min(law) < 0.0 or abs(math.fsum(law) - 1.0) > 1e-9:
        raise ValueError("the probabilities of the values must sum to one")
    if len(table) != len(law) or not table[0]:
        raise ValueError("every value needs a row of errors")
    if any(len(row) != len(table[0]) for row in table):
        raise ValueError("all rows of the errors must have the same length")
    if any(math.isnan(v) or v == -math.inf for row in table for v in row):
        raise ValueError("an error is missing or minus infinity")
    if any(min(row) == math.inf for row in table):
        raise ValueError("a value has no allowed description")
    used = [x for x, p in enumerate(law) if p > 0.0]
    p_used = [law[x] for x in used]
    whole = Interval(0.0)
    for p in p_used:
        whole = whole + p
    weights = [Interval(p) / whole for p in p_used]
    least = [min(table[x]) for x in used]
    room = Interval(bound)
    for w, d in zip(weights, least, strict=True):
        room = room - w * d
    scale = max(abs(bound), *map(abs, least))
    if room.hi < 0.0:
        raise ValueError("no description keeps the mean error below the limit")
    limited = room.lo > 1e-15 * scale
    extra = [
        [Interval(d) - m if d < math.inf else None for d in table[x]]
        for x, m in zip(used, least, strict=True)
    ]
    if limited:
        lows = tuple(
            tuple(math.inf if v is None else max((v / room).lo, 0.0) for v in row)
            for row in extra
        )
        highs = [
            [math.inf if v is None else (v / room).hi for v in row] for row in extra
        ]
    else:  # Only the best descriptions of every value are allowed.
        lows = tuple(
            tuple(0.0 if v is not None and v.hi <= 0.0 else math.inf for v in row)
            for row in extra
        )
        highs = [[0.0] * len(row) for row in extra]
    floats = tuple(p / math.fsum(p_used) for p in p_used)
    free = min(
        math.fsum(p * row[y] for p, row in zip(floats, lows, strict=True))
        for y in range(len(table[0]))
    )
    slope = steepest = 0.0
    if free > 1.0:
        steepest = math.inf
        dual = _Dual(floats, lows, limited)
        outputs = dual.follow(0.25 * tolerance)
        slope = dual.slope
        rows = _conditional(lows, outputs, slope)
        lower = _proved_lower(weights, lows, outputs, slope)
    else:  # One description serves for all values.
        y_best = min(
            range(len(table[0])),
            key=lambda y: math.fsum(
                p * row[y] for p, row in zip(floats, lows, strict=True)
            ),
        )
        rows = [[float(y == y_best) for y in range(len(table[0]))] for _ in used]
        lower = 0.0
    if limited:
        rows = _within_limit(floats, rows, highs)
    upper = max(_proved_upper(weights, rows), lower)
    conditional = []
    place = 0
    for x in range(len(law)):
        if law[x] > 0.0:
            conditional.append(tuple(rows[place]))
            place += 1
        else:
            best = table[x].index(min(table[x]))
            conditional.append(tuple(float(y == best) for y in range(len(table[x]))))
    marginal = tuple(
        math.fsum(map(mul, law, column)) for column in zip(*conditional, strict=True)
    )
    reached = math.fsum(
        p * w * d
        for p, line, row in zip(law, conditional, table, strict=True)
        for w, d in zip(line, row, strict=True)
        if w > 0.0 and p > 0.0
    )
    exact = factor == 1.0
    return RateDistortion(
        lower if exact else lower * factor * (1.0 - 1e-15),
        upper if exact else upper * factor * (1.0 + 1e-15),
        tuple(conditional),
        marginal,
        reached,
        slope / room.midpoint * factor if limited else steepest,
        upper - lower <= tolerance,
        unit,
    )


@_equation("EQ-INFO-RD-001")
def _within_limit(
    source: Vector, rows: list[list[float]], errors: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Return rows whose mean error stays below one, also after rounding.

    A small share of the best description of every value is mixed in if necessary.

    References:
        [EQ-INFO-RD-001].

    """
    mean = math.fsum(
        p * w * d
        for p, line, row in zip(source, rows, errors, strict=True)
        for w, d in zip(line, row, strict=True)
        if w > 0.0
    )
    if mean <= 1.0 - 1e-14:
        return rows
    share = (1.0 - 1e-13) / mean
    mixed = []
    for line, row in zip(rows, errors, strict=True):
        best = min((d, y) for y, d in enumerate(row) if d < math.inf)[1]
        new = [share * w for w in line]
        new[best] += 1.0 - share
        mixed.append(new)
    return mixed


@dataclass(frozen=True, slots=True)
class ReverseWaterFilling:
    """The best division of a squared error among independent normal components.

    Attributes:
        errors: Mean squared error of every component.
        level: Error of all components that are described at all.
        information: Least information of the description.
        unit: Unit of the information.

    References:
        [EQ-INFO-RD-002].

    """

    errors: Vector
    level: float
    information: float
    unit: str


@_equation("EQ-INFO-RD-002")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.reverse_water_filling",
    operation="stats.information.reverse_water_filling",
)
def reverse_water_filling(
    variances: Sequence[float], error: float, *, unit: InformationUnit = "nats"
) -> ReverseWaterFilling:
    """Return the least information for a normal vector and a squared error.

    For a vector with correlated components use the eigenvalues of its covariance.

    Args:
        variances: Variances of independent normal components.
        error: Largest sum of the mean squared errors.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If a variance is negative or the error is not positive.

    Equation:
        [EQ-INFO-RD-002].

    References:
        [EQ-INFO-RD-002], [REF-COVER-THOMAS-2006].

    """
    values = _numbers(variances, "the variances")
    (total,) = _numbers((error,), "the error")
    factor = unit_factor(unit)
    if not values or min(values) < 0.0 or total <= 0.0:
        raise ValueError("variances must not be negative and the error be positive")
    if total >= math.fsum(values):
        return ReverseWaterFilling(values, max(values), 0.0, unit)
    ordered = sorted(values)
    below, level = 0.0, 0.0
    for k, v in enumerate(ordered):
        level = (total - below) / (len(ordered) - k)
        if level <= v:
            break
        below += v
    errors = tuple(min(level, v) for v in values)
    information = 0.5 * math.fsum(math.log(v / level) for v in values if v > level)
    return ReverseWaterFilling(errors, level, information * factor, unit)


@_equation("EQ-INFO-RD-003")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.squared_error_rate", operation="stats.information.squared_error_rate"
)
def squared_error_rate(
    law: ContinuousDistribution, error: float, *, unit: InformationUnit = "nats"
) -> tuple[float, float]:
    """Return two bounds of the information for a mean squared error.

    The lower bound is that of Shannon, the upper one holds because a normal law with
    the same variance is the hardest to describe. Both agree for the normal law.

    Args:
        law: A law with a density, a finite variance and a known entropy.
        error: Largest mean squared error.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the error is not positive or the variance is not finite.

    Equation:
        [EQ-INFO-RD-003].

    References:
        [EQ-INFO-RD-003], [REF-COVER-THOMAS-2006].

    """
    (largest,) = _numbers((error,), "the error")
    factor = unit_factor(unit)
    variance = finite_real(getattr(law, "variance", math.nan), "the variance")
    if largest <= 0.0 or variance <= 0.0:
        raise ValueError("the error must be positive and the variance finite")
    least = differential_entropy(law) - 0.5 * math.log(2.0 * math.pi * math.e * largest)
    most = 0.5 * math.log(variance / largest)
    return max(least, 0.0) * factor, max(most, 0.0) * factor


@dataclass(frozen=True, slots=True)
class Bottleneck:
    """A description of ``x`` with few levels that keeps information about ``y``.

    Attributes:
        conditional: For every ``x`` the probabilities of the levels.
        levels: Law of the levels.
        predictions: For every level the law of ``y``.
        relevance: Information of the levels about ``y``.
        complexity: Information of the levels about ``x``.
        available: Information of ``x`` itself about ``y``; no description has more.
        unit: Unit of the three numbers.

    References:
        [EQ-INFO-RD-004].

    """

    conditional: Rows
    levels: Vector
    predictions: Rows
    relevance: float
    complexity: float
    available: float
    unit: str


@_equation("EQ-INFO-RD-004")
@_source("REF-TISHBY-PEREIRA-BIALEK-2000", where=None, relation="background")
@_scientific_method(
    "uncertis.information_bottleneck", operation="stats.information.bottleneck"
)
def information_bottleneck(
    joint: Iterable[Iterable[object]],
    levels: int,
    weight: float,
    *,
    starts: int = 10,
    max_iterations: int = 2000,
    seed: int | RandomStream | None = None,
    unit: InformationUnit = "nats",
) -> Bottleneck:
    """Return a description of the rows that predicts the columns.

    The information about the rows minus ``weight`` times that about the columns is
    made small by a fixed-point iteration from several random starts. The problem is not
    convex, so the result is a local optimum and no limit. For two hypotheses
    :func:`~uncertis.stats.information.best_quantizer` gives the best levels.

    Args:
        joint: Probabilities of row and column together.
        levels: Number of levels of the description.
        weight: How much information about the columns is worth; above one.
        starts: Number of random starts.
        max_iterations: Largest number of steps of every start.
        seed: Seed or stream of the starts.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the joint law is not valid or the weight is not above one.

    Equation:
        [EQ-INFO-RD-004].

    References:
        [EQ-INFO-RD-004], [REF-TISHBY-PEREIRA-BIALEK-2000].

    """
    table = tuple(_numbers(row, "the joint law") for row in joint)
    count = integer_at_least(levels, "levels")
    integer_at_least(starts, "starts")
    integer_at_least(max_iterations, "max_iterations")
    factor = unit_factor(unit)
    if not table or not table[0] or any(len(r) != len(table[0]) for r in table):
        raise ValueError("the joint law must be a table")
    if min(min(row) for row in table) < 0.0:
        raise ValueError("the probabilities must not be negative")
    if abs(math.fsum(v for row in table for v in row) - 1.0) > 1e-9:
        raise ValueError("the joint law must sum to one")
    if not 1.0 < weight < math.inf:
        raise ValueError("the weight must be above one")
    generator = resolve_stream(seed).generator()
    masses = [math.fsum(row) for row in table]
    given = [
        [v / m for v in row] if m > 0.0 else [0.0] * len(row)
        for row, m in zip(table, masses, strict=True)
    ]
    columns = [math.fsum(column) for column in zip(*table, strict=True)]
    best: tuple[float, list[list[float]]] | None = None
    for _ in range(starts):
        rows = []
        for _ in table:
            raw = [-math.log(1.0 - generator.random()) for _ in range(count)]
            total = math.fsum(raw)
            rows.append([v / total for v in raw])
        last = math.inf
        for _ in range(max_iterations):
            shares, laws = _levels(masses, given, rows)
            fresh = []
            value = 0.0
            for m, line in zip(masses, given, strict=True):
                exponents = [
                    math.log(s) - weight * _distance(line, law)
                    if s > 0.0
                    else -math.inf
                    for s, law in zip(shares, laws, strict=True)
                ]
                top = max(exponents)
                if top == -math.inf:
                    fresh.append([1.0 / count] * count)
                    continue
                raw = [math.exp(e - top) for e in exponents]
                total = math.fsum(raw)
                fresh.append([v / total for v in raw])
                value -= m * (top + math.log(total))
            rows = fresh
            if last - value <= 1e-14 * (1.0 + abs(value)):
                break
            last = value
        shares, laws = _levels(masses, given, rows)
        score = _shared(masses, rows, shares) - weight * _shared(shares, laws, columns)
        if best is None or score < best[0]:
            best = (score, rows)
    assert best is not None
    rows = best[1]
    shares, laws = _levels(masses, given, rows)
    return Bottleneck(
        tuple(map(tuple, rows)),
        tuple(shares),
        tuple(map(tuple, laws)),
        max(_shared(shares, laws, columns), 0.0) * factor,
        max(_shared(masses, rows, shares), 0.0) * factor,
        max(_shared(masses, given, columns), 0.0) * factor,
        unit,
    )


@_equation("EQ-INFO-RD-004")
def _levels(
    masses: Sequence[float], given: Sequence[Sequence[float]], rows: list[list[float]]
) -> tuple[list[float], list[list[float]]]:
    """Return the probabilities of the levels and what each of them predicts.

    References:
        [EQ-INFO-RD-004].

    """
    shares, laws = [], []
    for column in zip(*rows, strict=True):
        weights = list(map(mul, masses, column))
        total = math.fsum(weights)
        shares.append(total)
        laws.append(
            [
                math.fsum(map(mul, weights, line)) / total if total > 0.0 else 0.0
                for line in zip(*given, strict=True)
            ]
        )
    return shares, laws


@_equation("EQ-INFO-RD-004")
def _distance(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the divergence of two laws; infinite if the second one misses a value.

    References:
        [EQ-INFO-RD-004].

    """
    if any(p > 0.0 and q <= 0.0 for p, q in zip(first, second, strict=True)):
        return math.inf
    return math.fsum(
        p * math.log(p / q) for p, q in zip(first, second, strict=True) if p > 0.0
    )


@_equation("EQ-INFO-RD-004")
def _shared(
    masses: Sequence[float], rows: Sequence[Sequence[float]], columns: Sequence[float]
) -> float:
    """Return the information between the index of a row and its entries.

    References:
        [EQ-INFO-RD-004].

    """
    return math.fsum(
        m * w * math.log(w / c)
        for m, row in zip(masses, rows, strict=True)
        for w, c in zip(row, columns, strict=True)
        if m > 0.0 and w > 0.0
    )
