"""How much a reading can say at most: the capacity of channels, with proof.

A sensor, a telemetry link or a quantizer turns an input into an output with random
errors. For every law of the inputs the output carries some information about the input;
the largest value is the capacity. Its use is not limited to communication: no design of
the inputs, and no evaluation, extracts more than this from one use of the channel.

The capacity is the solution of a convex problem, and convexity gives a proof. For any
law of the inputs the information is a lower bound. For any law ``q`` of outputs, the
largest divergence of a row of the channel from ``q`` is an upper bound
([EQ-INFO-CAP-001]). Both are evaluated here with outward rounding, so that the result
does not depend on how well the solver has worked.

Codes of finite length come with three numbers: a size that some code reaches for
certain, the usual estimate, and a size that no code exceeds ([EQ-INFO-CAP-002]). For
two inputs the best way to reduce the readings to a few levels is found exactly
([EQ-INFO-CAP-003]).

Main entry points:
    ``channel_capacity``: the capacity of a finite channel, with a cost of the inputs if
        wanted.
    ``ChannelCapacity.code_size``: how many messages ``n`` uses can tell apart.
    ``code_error_bound``: an error probability that the best code does not exceed.
    ``best_quantizer``: the levels that keep most information about two hypotheses.
    ``water_filling``, ``vector_channel_capacity``: channels with normal noise and a
        limit of the power.

Assumptions:
    The channel has no memory: the errors of different uses are independent. Rows of a
    channel are divided by their sums before anything is proved.

Common pitfalls:
    - The law of the inputs that reaches the capacity need not be unique. The law of the
      outputs is.
    - A capacity is a statement about long codes. For one reading use the mutual
      information of the inputs that really occur.

Guide: docs/foundations/information-limits.md

References:
    [EQ-INFO-CAP-001], [EQ-INFO-CAP-002], [EQ-INFO-CAP-003], [EQ-INFO-CAP-004],
    [REF-BLAHUT-1972], [REF-ARIMOTO-1972], [REF-GALLAGER-1965],
    [REF-POLYANSKIY-POOR-VERDU-2010], [REF-KURKOSKI-YAGI-2014], [REF-COVER-THOMAS-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least
from uncertis.numerics.linalg import (
    cholesky,
    cholesky_solve,
    cholesky_solve_many,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.verified import Interval
from uncertis.stats.distributions import Normal
from uncertis.stats.information._proof import exp as _exp
from uncertis.stats.information._proof import log as _log
from uncertis.stats.information._units import InformationUnit, unit_factor

__all__ = [
    "ChannelCapacity",
    "CodeSize",
    "PowerAllocation",
    "Quantizer",
    "best_quantizer",
    "channel_capacity",
    "code_error_bound",
    "vector_channel_capacity",
    "water_filling",
]

Vector = tuple[float, ...]
Rows = tuple[Vector, ...]


@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def _numbers(values: Iterable[object], name: str) -> Vector:
    """Return finite numbers as floats.

    Raises:
        ValueError: If a number is missing or infinite.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    plain = tuple(float(v) for v in values)  # type: ignore[arg-type]
    finite_entries(plain, name)
    return plain


#: Up to this number of inputs the central path is followed; beyond it the fixed-point
#: iteration of Blahut and Arimoto is used, whose steps are cheap.
_LARGEST_NEWTON = 120


@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
def _checked_rows(channel: Iterable[Iterable[object]]) -> Rows:
    """Return the rows of a channel as floats that sum to one up to rounding.

    Raises:
        ValueError: If the table is empty, ragged, negative or not normalized.

    References:
        [REF-COVER-THOMAS-2006]. No numbered equation is evaluated.

    """
    rows = tuple(_numbers(row, "the channel") for row in channel)
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("a channel needs a row of the same length for every input")
    if any(v < 0.0 for row in rows for v in row):
        raise ValueError("the probabilities of a channel must not be negative")
    sums = [math.fsum(row) for row in rows]
    if any(abs(s - 1.0) > 1e-9 for s in sums):
        raise ValueError("every row of a channel must sum to one")
    return tuple(tuple(v / s for v in row) for row, s in zip(rows, sums, strict=True))


@_equation("EQ-INFO-CAP-001")
def _divergences(rows: Rows, own: Sequence[float], outputs: Sequence[float]) -> Vector:
    """Return the divergence of every row from a law of the outputs.

    ``own`` holds ``sum_y W log W`` of the rows.

    References:
        [EQ-INFO-CAP-001].

    """
    logs = [math.log(q) if q > 0.0 else 0.0 for q in outputs]
    return tuple(
        h - math.fsum(map(mul, row, logs)) for row, h in zip(rows, own, strict=True)
    )


@_equation("EQ-INFO-CAP-001")
def _mixture(rows: Rows, inputs: Sequence[float]) -> Vector:
    """Return the law of the outputs.

    References:
        [EQ-INFO-CAP-001].

    """
    return tuple(
        math.fsum(map(mul, inputs, column)) for column in zip(*rows, strict=True)
    )


class _Bounds:
    """Two bounds of a capacity for a law of the inputs, with outward rounding.

    References:
        [EQ-INFO-CAP-001], [REF-BLAHUT-1972].

    """

    @_equation("EQ-INFO-CAP-001")
    def __init__(self, rows: Rows, costs: Vector, budget: float | None) -> None:
        """Store the channel with rows that sum to one exactly.

        References:
            [EQ-INFO-CAP-001].

        """
        self.costs, self.budget, self.least = costs, budget, min(costs)
        self.rows: list[list[Interval | None]] = []
        self.own: list[Interval] = []
        for row in rows:
            total = Interval(0.0)
            for v in row:
                total = total + v
            exact = [Interval(v) / total if v > 0.0 else None for v in row]
            own = Interval(0.0)
            for w in exact:
                if w is not None:
                    own = own + w * _log(w)
            self.rows.append(exact)
            self.own.append(own)

    @_equation("EQ-INFO-CAP-001")
    def of(self, inputs: Sequence[float], price: float) -> tuple[float, float]:
        """Return the bounds that a law of the inputs and a price of the cost give.

        References:
            [EQ-INFO-CAP-001].

        """
        total = Interval(0.0)
        for p in inputs:
            total = total + p
        weights = [Interval(p) / total if p > 0.0 else None for p in inputs]
        outputs: list[Interval | None] = [None] * len(self.rows[0])
        for share, row in zip(weights, self.rows, strict=True):
            if share is None:
                continue
            for y, w in enumerate(row):
                if w is not None:
                    before = outputs[y]
                    outputs[y] = share * w if before is None else before + share * w
        logs = [None if q is None else _log(q) for q in outputs]
        lower, highest = Interval(0.0), -math.inf
        spent = Interval(0.0)
        for x, (share, row) in enumerate(zip(weights, self.rows, strict=True)):
            distance = self.own[x]
            for w, log_q in zip(row, logs, strict=True):
                if w is None:
                    continue
                if log_q is None:
                    distance = Interval(math.inf)
                    break
                distance = distance - w * log_q
            if share is not None:
                lower = lower + share * distance
            if self.budget is not None:
                if share is not None:
                    spent = spent + share * (Interval(self.costs[x]) - self.least)
                distance = distance + (Interval(self.budget) - self.costs[x]) * price
            highest = max(highest, distance.hi)
        low = max(lower.lo, 0.0)
        if self.budget is not None:
            if spent.hi > (Interval(self.budget) - self.least).lo:
                low = 0.0
        return low, max(highest, low)


@_equation("EQ-INFO-CAP-001")
@_source("REF-BLAHUT-1972", where=None, relation="background")
def _start(costs: Vector, budget: float | None, count: int) -> Vector:
    """Return a law of the inputs with positive entries that stays below the budget.

    References:
        [EQ-INFO-CAP-001], [REF-BLAHUT-1972].

    """
    even = [1.0 / count] * count
    if budget is None:
        return tuple(even)
    mean = math.fsum(costs) / count
    least = min(costs)
    if mean < budget - 0.1 * (budget - least):
        return tuple(even)
    cheap = [float(c == least) for c in costs]
    share = 0.5 * (budget - least) / (mean - least)
    number = math.fsum(cheap)
    return tuple(
        share * e + (1.0 - share) * c / number for e, c in zip(even, cheap, strict=True)
    )


@_equation("EQ-INFO-CAP-001")
def _best_price(distance: Vector, costs: Vector, budget: float) -> float:
    """Return the price ``z >= 0`` with the smallest ``max_x D_x + z (B - b_x)``.

    The function is convex with straight pieces. The crossing of a falling and a rising
    piece is replaced by the piece above it until there is none.

    References:
        [EQ-INFO-CAP-001].

    """
    lines = [(d, budget - c) for d, c in zip(distance, costs, strict=True)]

    @_equation("EQ-INFO-CAP-001")
    def top(price: float) -> tuple[float, float]:
        """Return the highest line at a price, the steepest one if several meet.

        References:
            [EQ-INFO-CAP-001].

        """
        return max(lines, key=lambda line: (line[0] + price * line[1], line[1]))

    falling = top(0.0)
    if falling[1] >= 0.0:
        return 0.0
    rising = max((line for line in lines if line[1] > 0.0), default=None)
    if rising is None:
        return 0.0
    price = 0.0
    for _ in range(2 * len(lines) + 2):
        price = (falling[0] - rising[0]) / (rising[1] - falling[1])
        above = top(price)
        if above in (falling, rising):
            break
        if above[1] >= 0.0:
            rising = above
        else:
            falling = above
    return max(price, 0.0)


@_equation("EQ-INFO-CAP-001")
def _within(inputs: Vector, costs: Vector) -> Vector:
    """Return a law whose mean cost is below one also after rounding.

    The cheapest inputs have the cost zero.

    References:
        [EQ-INFO-CAP-001].

    """
    spent = math.fsum(map(mul, inputs, costs))
    if spent <= 1.0 - 1e-14:
        return inputs
    share = (1.0 - 1e-13) / spent
    lower = [p if c == 0.0 else share * p for p, c in zip(inputs, costs, strict=True)]
    free = math.fsum(p for p, c in zip(lower, costs, strict=True) if c == 0.0)
    missing = 1.0 - math.fsum(lower)
    count = sum(c == 0.0 for c in costs)
    return tuple(
        p if c > 0.0 else p + missing * (p / free if free > 0.0 else 1.0 / count)
        for p, c in zip(lower, costs, strict=True)
    )


@_equation("EQ-INFO-CAP-001")
@_source("REF-ARIMOTO-1972", where=None, relation="background")
def _central_path(
    rows: Rows, own: Vector, costs: Vector, budget: float | None, tolerance: float
) -> Vector:
    """Return a law of the inputs near the best one.

    The information plus ``1/s`` times the logarithms of all probabilities and of the
    unspent budget is maximized for growing ``s`` by Newton's method.

    References:
        [EQ-INFO-CAP-001], [REF-ARIMOTO-1972].

    """
    count = len(rows)
    limited = budget is not None
    inputs = list(_start(costs, budget, count))
    limit = budget if budget is not None else 1.0

    @_equation("EQ-INFO-CAP-001")
    def value(p: Sequence[float], sharp: float) -> float:
        """Return the information with the logarithmic terms.

        References:
            [EQ-INFO-CAP-001].

        """
        q = _mixture(rows, p)
        total = math.fsum(map(mul, p, own))
        total -= math.fsum(v * math.log(v) for v in q if v > 0.0)
        extra = math.fsum(map(math.log, p))
        if limited:
            extra += math.log(limit - math.fsum(map(mul, p, costs)))
        return total + extra / sharp

    sharp = 4.0 * count
    last = 4.0 * (count + 1) / tolerance
    unspent = 1.0
    while True:
        for _ in range(40):
            outputs = _mixture(rows, inputs)
            distance = _divergences(rows, own, outputs)
            scaled = [
                [
                    w / math.sqrt(q) if q > 0.0 else 0.0
                    for w, q in zip(row, outputs, strict=True)
                ]
                for row in rows
            ]
            slope = [
                d + 1.0 / (sharp * p) for d, p in zip(distance, inputs, strict=True)
            ]
            if limited:
                unspent = limit - math.fsum(map(mul, inputs, costs))
                slope = [
                    g - c / (sharp * unspent) for g, c in zip(slope, costs, strict=True)
                ]
                root = math.sqrt(sharp) * unspent
                for line, c in zip(scaled, costs, strict=True):
                    line.append(c / root)
            matrix = [
                [math.fsum(map(mul, scaled[i], scaled[j])) for j in range(i + 1)]
                + [0.0] * (count - 1 - i)
                for i in range(count)
            ]
            for i, p in enumerate(inputs):
                matrix[i][i] += 1.0 / (sharp * p * p)
            try:
                factor = cholesky(tuple(map(tuple, matrix)))
            except ValueError:
                return tuple(inputs)
            first = cholesky_solve(factor, tuple(slope))
            second = cholesky_solve(factor, (1.0,) * count)
            level = math.fsum(first) / math.fsum(second)
            step = [a - level * b for a, b in zip(first, second, strict=True)]
            gain = math.fsum(map(mul, step, slope))
            size = 1.0
            for p, d in zip(inputs, step, strict=True):
                if d < 0.0:
                    size = min(size, -0.99 * p / d)
            if limited:
                spend = math.fsum(map(mul, step, costs))
                if spend > 0.0:
                    size = min(size, 0.99 * unspent / spend)
            before = value(inputs, sharp)
            while size > 1e-12:
                trial = [p + size * d for p, d in zip(inputs, step, strict=True)]
                total = math.fsum(trial)
                trial = [p / total for p in trial]
                if value(trial, sharp) >= before + 1e-4 * size * gain - 1e-15:
                    break
                size *= 0.5
            else:
                break
            inputs = trial
            if gain * sharp < 1e-3 and size == 1.0:
                break
        if sharp >= last:
            break
        sharp = min(12.0 * sharp, last)
    return tuple(inputs)


@_equation("EQ-INFO-CAP-001")
@_source("REF-ARIMOTO-1972", where=None, relation="background")
@_source("REF-BLAHUT-1972", where=None, relation="background")
def _fixed_point(
    rows: Rows,
    own: Vector,
    costs: Vector,
    price: float,
    start: Vector,
    tolerance: float,
    max_iterations: int,
) -> Vector:
    """Return the law after the iteration of Blahut and Arimoto for a given price.

    The probabilities are multiplied by a power of the exponential of the divergence.
    A power above one is tried as long as the information grows.

    References:
        [EQ-INFO-CAP-001], [REF-ARIMOTO-1972], [REF-BLAHUT-1972].

    """
    inputs, power, best = start, 1.0, -math.inf
    kept = start
    for _ in range(max_iterations):
        distance = _divergences(rows, own, _mixture(rows, inputs))
        gains = [d - price * c for d, c in zip(distance, costs, strict=True)]
        value = math.fsum(map(mul, inputs, gains))
        if value < best and power > 1.0:
            inputs, power = kept, 1.0
            continue
        best, kept = value, inputs
        top = max(g for g, p in zip(gains, inputs, strict=True) if p > 0.0)
        if max(gains) - value <= tolerance:
            break
        weights = [
            p * math.exp(power * (g - top)) for p, g in zip(inputs, gains, strict=True)
        ]
        total = math.fsum(weights)
        inputs = tuple(w / total for w in weights)
        power = min(1.1 * power, 50.0)
    return kept


@dataclass(frozen=True, slots=True)
class CodeSize:
    """How many messages a number of uses of a channel can tell apart.

    Attributes:
        guaranteed: Logarithm of a number of messages that some code reaches with the
            wanted error. It holds for certain.
        estimate: The usual approximation with a correction for the finite length. It
            is no bound.
        limit: No code with this error has more messages. It holds for certain.
        length: Number of uses.
        error: Largest mean probability of a wrong message.
        unit: Unit of the three logarithms.

    References:
        [EQ-INFO-CAP-002].

    """

    guaranteed: float
    estimate: float
    limit: float
    length: int
    error: float
    unit: str


@dataclass(frozen=True, slots=True)
class ChannelCapacity:
    """The largest information that one use of a channel can give.

    Attributes:
        lower: Proved lower bound; the information that ``inputs`` reaches.
        upper: Proved upper bound.
        inputs: A law of the inputs.
        outputs: The law of the outputs that belongs to it.
        cost: Mean cost of the inputs, or ``None`` without a budget.
        price: How much more information a unit of the budget would give; zero without
            a budget, and nearly zero if the budget is not spent.
        converged: Whether the bounds are as near as was asked for.
        unit: Unit of the information.

    References:
        [EQ-INFO-CAP-001], [EQ-INFO-CAP-002].

    """

    lower: float
    upper: float
    inputs: Vector
    outputs: Vector
    cost: float | None
    price: float
    converged: bool
    unit: str
    _rows: Rows = field(repr=False)

    @property
    @_equation("EQ-INFO-CAP-001")
    def value(self) -> float:
        """Return the middle of both bounds.

        References:
            [EQ-INFO-CAP-001].

        """
        return 0.5 * (self.lower + self.upper)

    @_equation("EQ-INFO-CAP-002")
    @_source("REF-POLYANSKIY-POOR-VERDU-2010", where=None, relation="background")
    def dispersion(self) -> float:
        """Return the mean variance of the information of one use, in squared units.

        It says how fast long codes come near to the capacity. If several laws of the
        inputs reach the capacity, the value belongs to the one that was found.

        References:
            [EQ-INFO-CAP-002], [REF-POLYANSKIY-POOR-VERDU-2010].

        """
        total = 0.0
        for p, row in zip(self.inputs, self._rows, strict=True):
            parts = [
                (w, math.log(w / q))
                for w, q in zip(row, self.outputs, strict=True)
                if w > 0.0 and q > 0.0
            ]
            mean = math.fsum(w * v for w, v in parts)
            total += p * math.fsum(w * (v - mean) ** 2 for w, v in parts)
        return total * unit_factor(self.unit) ** 2

    @_equation("EQ-INFO-CAP-002")
    @_source("REF-GALLAGER-1965", where=None, relation="background")
    @_source("REF-POLYANSKIY-POOR-VERDU-2010", where=None, relation="background")
    def code_size(self, length: int, error: float) -> CodeSize:
        """Return how many messages ``length`` uses can tell apart.

        With a budget the statement about the limit holds for codes whose mean cost per
        use stays within it; the guaranteed size is only given without a budget.

        Args:
            length: Number of uses.
            error: Mean probability of a wrong message, between zero and one half.

        Raises:
            ValueError: If the error is not between zero and one half, or the capacity
                belongs to a problem with a budget.

        References:
            [EQ-INFO-CAP-002], [REF-GALLAGER-1965], [REF-POLYANSKIY-POOR-VERDU-2010].

        """
        n = integer_at_least(length, "length")
        if not 0.0 < error < 0.5:
            raise ValueError("the error must lie between zero and one half")
        if self.cost is not None:
            raise ValueError("the size of codes is only given without a budget")
        factor = unit_factor(self.unit)
        exponent = _Exponent(self._rows, self.inputs)
        guaranteed = exponent.size(n, error)
        capacity, spread = self.value / factor, math.sqrt(self.dispersion()) / factor
        estimate = n * capacity - math.sqrt(n) * spread * Normal(0.0, 1.0).isf(error)
        if spread > 0.0:
            estimate += 0.5 * math.log(n)
        doubt = -error * math.log(error) - (1.0 - error) * math.log1p(-error)
        limit = (n * self.upper / factor * (1.0 + 1e-15) + doubt) / (1.0 - error)
        return CodeSize(
            guaranteed * factor,
            max(estimate, 0.0) * factor,
            limit * (1.0 + 1e-15) * factor,
            n,
            error,
            self.unit,
        )


@_equation("EQ-INFO-CAP-001")
@_source("REF-ARIMOTO-1972", where=None, relation="background")
@_source("REF-BLAHUT-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.channel_capacity", operation="stats.information.channel_capacity"
)
def channel_capacity(
    channel: Iterable[Iterable[object]],
    *,
    costs: Sequence[float] | None = None,
    budget: float | None = None,
    tolerance: float = 1e-9,
    max_iterations: int = 5000,
    unit: InformationUnit = "nats",
) -> ChannelCapacity:
    """Return the capacity of a finite channel without memory.

    Args:
        channel: One row for every input with the probabilities of the outputs.
        costs: Cost of every input, for example its energy.
        budget: Largest mean cost.
        tolerance: Wanted distance of both bounds in nats.
        max_iterations: Largest number of steps for channels with more than 120 inputs.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the rows are no probability laws, or no input is cheap enough.

    Equation:
        [EQ-INFO-CAP-001].

    References:
        [EQ-INFO-CAP-001], [REF-BLAHUT-1972], [REF-ARIMOTO-1972].

    """
    rows = _checked_rows(channel)
    factor = unit_factor(unit)
    if not 0.0 < tolerance < 1.0:
        raise ValueError("the tolerance must lie between zero and one")
    integer_at_least(max_iterations, "max_iterations")
    if (costs is None) != (budget is None):
        raise ValueError("costs and a budget belong together")
    price_of = (0.0,) * len(rows) if costs is None else _numbers(costs, "the costs")
    if len(price_of) != len(rows):
        raise ValueError("every input needs a cost")
    active = list(range(len(rows)))
    limit: float | None = None
    if budget is not None:
        (limit,) = _numbers((budget,), "the budget")
        least = min(price_of)
        if limit < least:
            raise ValueError("the budget is smaller than the cost of every input")
        if limit == least:
            active = [x for x in active if price_of[x] == least]
        elif limit >= max(price_of):
            limit = None  # The budget can never be exceeded.
    chosen = tuple(rows[x] for x in active)
    paid = tuple(price_of[x] for x in active)
    if limit is not None and limit == min(price_of):
        limit = None
    used = [y for y in range(len(rows[0])) if any(row[y] > 0.0 for row in chosen)]
    small = tuple(tuple(row[y] for y in used) for row in chosen)
    own = tuple(math.fsum(w * math.log(w) for w in row if w > 0.0) for row in small)
    bounds = _Bounds(small, paid, limit)
    # Costs are counted from the cheapest input on, in units of the rest of the budget.
    least, room = min(paid), 1.0
    if limit is not None:
        room = limit - least
    scaled = tuple((c - least) / room for c in paid)
    rest = None if limit is None else 1.0
    if len(small) == 1:
        law: Vector = (1.0,)
    elif len(small) <= _LARGEST_NEWTON:
        law = _central_path(small, own, scaled, rest, 0.25 * tolerance)
    else:
        law = _large(small, own, scaled, rest, 0.25 * tolerance, max_iterations)
    price = 0.0
    if limit is not None:
        law = _within(law, scaled)
        far = _divergences(small, own, _mixture(small, law))
        price = _best_price(far, scaled, 1.0) / room
    low, high = bounds.of(law, price)
    inputs = [0.0] * len(rows)
    for x, p in zip(active, law, strict=True):
        inputs[x] = p
    outputs = [0.0] * len(rows[0])
    for y, q in zip(used, _mixture(small, law), strict=True):
        outputs[y] = q
    spent = None
    if budget is not None:
        spent = math.fsum(map(mul, inputs, price_of))
    return ChannelCapacity(
        max(low * factor * (1.0 - 1e-15), 0.0) if factor != 1.0 else low,
        high * factor * (1.0 + 1e-15) if factor != 1.0 else high,
        tuple(inputs),
        tuple(outputs),
        spent,
        price * factor,
        high - low <= tolerance,
        unit,
        rows,
    )


@_equation("EQ-INFO-CAP-001")
@_source("REF-BLAHUT-1972", where=None, relation="background")
def _large(
    rows: Rows,
    own: Vector,
    costs: Vector,
    budget: float | None,
    tolerance: float,
    max_iterations: int,
) -> Vector:
    """Return a law of many inputs by fixed points.

    With a budget the price is found by bisection; the law stays below the budget.

    References:
        [EQ-INFO-CAP-001], [REF-BLAHUT-1972].

    """
    start = _start(costs, budget, len(rows))

    @_equation("EQ-INFO-CAP-001")
    def at(price: float) -> Vector:
        """Return the best law for a price.

        References:
            [EQ-INFO-CAP-001].

        """
        return _fixed_point(rows, own, costs, price, start, tolerance, max_iterations)

    law = at(0.0)
    if budget is None or math.fsum(map(mul, law, costs)) <= budget:
        return law
    low, high = 0.0, 1.0 / (max(costs) - min(costs))
    while math.fsum(map(mul, at(high), costs)) > budget:
        low, high = high, 4.0 * high
        if high > 1e300:
            return start
    for _ in range(60):
        middle = 0.5 * (low + high)
        if math.fsum(map(mul, at(middle), costs)) > budget:
            low = middle
        else:
            high = middle
        if high - low <= 1e-12 * high:
            break
    return at(high)


class _Exponent:
    """The bound of Gallager for the error of the best code.

    References:
        [EQ-INFO-CAP-002], [REF-GALLAGER-1965].

    """

    @_equation("EQ-INFO-CAP-002")
    def __init__(self, rows: Rows, inputs: Vector) -> None:
        """Store a channel and the law from which the words of a code are drawn.

        References:
            [EQ-INFO-CAP-002].

        """
        self.pairs = [(p, row) for p, row in zip(inputs, rows, strict=True) if p > 0.0]
        self.width = len(rows[0])

    @_equation("EQ-INFO-CAP-002")
    @_source("REF-GALLAGER-1965", where=None, relation="background")
    def at(self, rho: float) -> float:
        """Return ``E_0(rho)``.

        References:
            [EQ-INFO-CAP-002], [REF-GALLAGER-1965].

        """
        root = 1.0 / (1.0 + rho)
        total = 0.0
        for y in range(self.width):
            inner = math.fsum(p * row[y] ** root for p, row in self.pairs if row[y] > 0)
            total += inner ** (1.0 + rho)
        return -math.log(total)

    @_equation("EQ-INFO-CAP-002")
    def proved(self, rho: float) -> float:
        """Return a lower bound of ``E_0(rho)`` with all rounding errors.

        References:
            [EQ-INFO-CAP-002].

        """
        one = Interval(1.0)
        slope = Interval(rho)
        root = one / (one + slope)
        whole = Interval(0.0)
        for p, _ in self.pairs:
            whole = whole + p
        sums = []
        for _, row in self.pairs:
            line = Interval(0.0)
            for w in row:
                line = line + w
            sums.append(line)
        total = Interval(0.0)
        for y in range(self.width):
            inner = Interval(0.0)
            for (p, row), line in zip(self.pairs, sums, strict=True):
                if row[y] > 0.0:
                    inner = inner + p / whole * (row[y] / line) ** root
            if inner.lo > 0.0:
                total = total + inner ** (one + slope)
        return float((-_log(total)).lo)

    @_equation("EQ-INFO-CAP-002")
    def best(self, rate: float) -> float:
        """Return the ``rho`` in ``[0, 1]`` with the largest ``E_0(rho) - rho rate``.

        References:
            [EQ-INFO-CAP-002].

        """
        return _largest(lambda rho: self.at(rho) - rho * rate, 0.0, 1.0)

    @_equation("EQ-INFO-CAP-002")
    def size(self, length: int, error: float) -> float:
        """Return the logarithm of a number of messages with at most this error.

        ``error >= M^rho exp(-n E_0(rho))`` is solved for ``M`` and the best ``rho`` is
        taken. The number is rounded down to an integer as long as it is small.

        References:
            [EQ-INFO-CAP-002].

        """
        doubt = math.log(error)

        def gain(rho: float) -> float:
            """Return the logarithm of the number of messages for one ``rho``.

            References:
                [EQ-INFO-CAP-002].

            """
            return (length * self.at(rho) + doubt) / rho

        rho = _largest(gain, 1e-6, 1.0)
        value = (length * self.proved(rho) + doubt * (1.0 + 1e-15)) / rho
        value -= 1e-13 * abs(value)
        if value < 30.0:
            return math.log(max(math.floor(math.exp(value)), 1))
        return value


@_source("REF-GALLAGER-1965", where=None, relation="background")
def _largest(function: Callable[[float], float], low: float, high: float) -> float:
    """Return the place of the largest value of a function with one maximum.

    References:
        [REF-GALLAGER-1965]. No numbered equation is evaluated.

    """
    ratio = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = high - ratio * (high - low), low + ratio * (high - low)
    at_a, at_b = function(a), function(b)
    ends = [(function(low), low), (function(high), high)]
    for _ in range(60):
        if at_a >= at_b:
            high, b, at_b = b, a, at_a
            a = high - ratio * (high - low)
            at_a = function(a)
        else:
            low, a, at_a = a, b, at_b
            b = low + ratio * (high - low)
            at_b = function(b)
    return max([*ends, (at_a, a), (at_b, b)])[1]


@_equation("EQ-INFO-CAP-002")
@_source("REF-GALLAGER-1965", where=None, relation="background")
@_scientific_method(
    "uncertis.code_error_bound", operation="stats.information.code_error_bound"
)
def code_error_bound(
    channel: Iterable[Iterable[object]],
    messages: int,
    length: int,
    *,
    inputs: Sequence[float] | None = None,
) -> float:
    """Return an error probability that the best code of a length does not exceed.

    The bound is the mean error of random codes, so at least one code is as good.

    Args:
        channel: One row for every input with the probabilities of the outputs.
        messages: Number of messages, all equally likely.
        length: Number of uses of the channel for one message.
        inputs: Law from which the words are drawn; by default the one that reaches the
            capacity.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-INFO-CAP-002].

    References:
        [EQ-INFO-CAP-002], [REF-GALLAGER-1965].

    """
    rows = _checked_rows(channel)
    count = integer_at_least(messages, "messages")
    n = integer_at_least(length, "length")
    if inputs is None:
        law = channel_capacity(rows).inputs
    else:
        law = _numbers(inputs, "the law of the inputs")
        if len(law) != len(rows) or min(law) < 0.0 or abs(math.fsum(law) - 1.0) > 1e-9:
            raise ValueError("the law of the inputs must fit to the channel")
    if count == 1:
        return 0.0
    exponent = _Exponent(rows, law)
    rate = math.log(count - 1) / n
    rho = exponent.best(rate)
    power = Interval(rho) * _log(Interval(float(count - 1)))
    bound = _exp(power - Interval(float(n)) * exponent.proved(rho))
    return min(float(bound.hi), 1.0)


@dataclass(frozen=True, slots=True)
class Quantizer:
    """Readings that are put together to a few levels.

    Attributes:
        groups: The outputs of every level, as indices, by growing odds of the first
            input.
        information: Information of the levels about the input.
        full: Information of the readings themselves.
        unit: Unit of both numbers.

    References:
        [EQ-INFO-CAP-003].

    """

    groups: tuple[tuple[int, ...], ...]
    information: float
    full: float
    unit: str


@_equation("EQ-INFO-CAP-003")
@_source("REF-KURKOSKI-YAGI-2014", where=None, relation="background")
@_scientific_method(
    "uncertis.best_quantizer", operation="stats.information.best_quantizer"
)
def best_quantizer(
    joint: Iterable[Iterable[object]],
    levels: int,
    *,
    unit: InformationUnit = "nats",
) -> Quantizer:
    """Return the levels that keep the largest information about two hypotheses.

    For two inputs the best levels are neighbours if the outputs are ordered by their
    odds. All divisions of the ordered list are compared by dynamic programming, so the
    result is the best one among all ways to reduce the outputs, also random ones.

    Args:
        joint: Two rows with the probabilities of input and output together. For a
            channel multiply its rows with the probabilities of the inputs.
        levels: Largest number of levels.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If there are not two rows or they do not sum to one.

    Equation:
        [EQ-INFO-CAP-003].

    References:
        [EQ-INFO-CAP-003], [REF-KURKOSKI-YAGI-2014].

    """
    table = tuple(_numbers(row, "the joint law") for row in joint)
    count = integer_at_least(levels, "levels")
    factor = unit_factor(unit)
    if len(table) != 2 or len(table[0]) != len(table[1]) or not table[0]:
        raise ValueError("the joint law needs two rows of the same length")
    if min(min(row) for row in table) < 0.0:
        raise ValueError("the probabilities must not be negative")
    first, second = math.fsum(table[0]), math.fsum(table[1])
    if abs(first + second - 1.0) > 1e-9:
        raise ValueError("the joint law must sum to one")
    order = sorted(
        (y for y in range(len(table[0])) if table[0][y] + table[1][y] > 0.0),
        key=lambda y: table[0][y] / (table[0][y] + table[1][y]),
    )
    ahead = [(0.0, 0.0)]
    for y in order:
        ahead.append((ahead[-1][0] + table[0][y], ahead[-1][1] + table[1][y]))

    @_equation("EQ-INFO-CAP-003")
    def part(i: int, j: int) -> float:
        """Return what a level with the outputs ``i`` to ``j - 1`` adds.

        References:
            [EQ-INFO-CAP-003].

        """
        a, b = ahead[j][0] - ahead[i][0], ahead[j][1] - ahead[i][1]
        both, value = a + b, 0.0
        if a > 0.0:
            value += a * math.log(a / (both * first))
        if b > 0.0:
            value += b * math.log(b / (both * second))
        return value

    size = len(order)
    best = [[-math.inf] * (size + 1) for _ in range(min(count, size) + 1)]
    cut = [[0] * (size + 1) for _ in best]
    best[0][0] = 0.0
    for k in range(1, len(best)):
        for j in range(k, size + 1):
            best[k][j], cut[k][j] = max(
                (best[k - 1][i] + part(i, j), i) for i in range(k - 1, j)
            )
    used = max(range(1, len(best)), key=lambda k: (best[k][size], -k))
    groups, end = [], size
    for k in range(used, 0, -1):
        start = cut[k][end]
        groups.append(tuple(order[start:end]))
        end = start
    full = math.fsum(part(i, i + 1) for i in range(size))
    return Quantizer(
        tuple(reversed(groups)),
        max(best[used][size], 0.0) * factor,
        max(full, 0.0) * factor,
        unit,
    )


@dataclass(frozen=True, slots=True)
class PowerAllocation:
    """The best division of a power among channels with normal noise.

    Attributes:
        powers: Power of every channel; zero for the noisiest ones.
        level: Common sum of noise and power of all channels that are used.
        information: Capacity for one use of all channels.
        unit: Unit of the information.

    References:
        [EQ-INFO-CAP-004].

    """

    powers: Vector
    level: float
    information: float
    unit: str


@_equation("EQ-INFO-CAP-004")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.water_filling", operation="stats.information.water_filling"
)
def water_filling(
    noise: Sequence[float], power: float, *, unit: InformationUnit = "nats"
) -> PowerAllocation:
    """Return how a power is divided best among parallel channels with normal noise.

    Args:
        noise: Variance of the noise of every channel, referred to its input.
        power: Largest sum of the variances of the inputs.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If a variance or the power is not positive.

    Equation:
        [EQ-INFO-CAP-004].

    References:
        [EQ-INFO-CAP-004], [REF-COVER-THOMAS-2006].

    """
    levels = _numbers(noise, "the noise")
    (amount,) = _numbers((power,), "the power")
    if not levels or min(levels) <= 0.0 or amount <= 0.0:
        raise ValueError("the noise of every channel and the power must be positive")
    ordered = sorted(levels)
    level, total = 0.0, 0.0
    for k, v in enumerate(ordered, start=1):
        total += v
        level = (amount + total) / k
        if k == len(ordered) or level <= ordered[k]:
            break
    powers = tuple(max(level - v, 0.0) for v in levels)
    information = 0.5 * math.fsum(
        math.log1p(p / v) for p, v in zip(powers, levels, strict=True)
    )
    return PowerAllocation(powers, level, information * unit_factor(unit), unit)


@_equation("EQ-INFO-CAP-004")
@_source("REF-COVER-THOMAS-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.vector_channel_capacity",
    operation="stats.information.vector_channel_capacity",
)
def vector_channel_capacity(
    gain: Sequence[Sequence[float]],
    noise: Sequence[Sequence[float]],
    power: float,
    *,
    unit: InformationUnit = "nats",
) -> tuple[float, Rows]:
    """Return the capacity of ``y = G x + e`` and the covariance of the best input.

    The channel is divided into independent ones along the directions in which signal
    and noise do not mix. The power is the trace of the covariance of ``x``.

    Args:
        gain: The matrix ``G``.
        noise: Covariance of the normal error ``e``, positive definite.
        power: Largest sum of the variances of the inputs.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the sizes do not fit or the noise is not positive definite.

    Equation:
        [EQ-INFO-CAP-004].

    References:
        [EQ-INFO-CAP-004], [REF-COVER-THOMAS-2006].

    """
    rows = tuple(_numbers(row, "the gain") for row in gain)
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("the gain must be a matrix")
    if len(noise) != len(rows):
        raise ValueError("the noise needs one row for every output")
    factor = cholesky(tuple(_numbers(row, "the noise") for row in noise))
    columns = cholesky_solve_many(factor, transpose(rows))
    width = len(rows[0])
    square = [
        [math.fsum(map(mul, column, line)) for line in columns]
        for column in zip(*rows, strict=True)
    ]
    square = [
        [0.5 * (square[i][j] + square[j][i]) for j in range(width)]
        for i in range(width)
    ]
    values, vectors = symmetric_eigen(tuple(map(tuple, square)))
    top = max(values)
    if top <= 0.0:
        return 0.0, tuple((0.0,) * width for _ in range(width))
    kept = [k for k, v in enumerate(values) if v > 1e-14 * top]
    plan = water_filling([1.0 / values[k] for k in kept], power, unit=unit)
    covariance = tuple(
        tuple(
            math.fsum(
                p * vectors[i][k] * vectors[j][k]
                for p, k in zip(plan.powers, kept, strict=True)
            )
            for j in range(width)
        )
        for i in range(width)
    )
    return plan.information, covariance
