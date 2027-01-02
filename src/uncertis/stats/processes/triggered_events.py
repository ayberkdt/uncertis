"""Events that trigger other events: faults, alarms, aftershocks.

Events of a kind come at a base rate, and every event raises the rates of all kinds for
a while. The rise fades exponentially ([EQ-PROC-TRIGGER-001]). The process is the sum
of families: a spontaneous event, its direct followers, their followers, and so on. The
mean number of direct followers says whether events only cluster or run away
([EQ-PROC-TRIGGER-003]).

Main entry points:
    ``TriggeredEvents``: likelihood, rates, forecasts, checks and random records.
    ``fit_triggered_events``: the model from a record, with standard errors.

Assumptions:
    The record begins without a past and is complete until its end. Rises of several
    events add up.

Common pitfalls:
    - A base rate that changes with time looks like triggering. Compare the times on
      the scale of the model ([EQ-PROC-TRIGGER-004]) before you believe in causes.
    - Times that were rounded put events on top of each other, which the model takes
      for very quick triggering.
    - Standard errors have no meaning for a number of followers at zero.
    - A few events do not determine a delay. ``open_decays`` names the kinds for which
      the fit ended at a border of the search.

Guide: docs/foundations/faults-that-cause-faults.md

References:
    [EQ-PROC-TRIGGER-001], [EQ-PROC-TRIGGER-002], [EQ-PROC-TRIGGER-003],
    [EQ-PROC-TRIGGER-004], [REF-HAWKES-1971], [REF-OGATA-1988].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    integer_at_least,
    non_negative_real,
    positive_real,
)
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.linalg import (
    cholesky,
    cholesky_solve,
    cholesky_solve_many,
    eigenvalues_nonsymmetric,
    identity,
    lu_solve,
    matrix_exponential,
)

__all__ = ["TriggeredEvents", "TriggeredEventsFit", "fit_triggered_events"]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]


@_equation("EQ-PROC-TRIGGER-001")
def _record(
    times: Sequence[float], kinds: Sequence[int] | None, end: float, count: int | None
) -> tuple[Vector, tuple[int, ...], float, int]:
    """Return a checked record: times in order, kinds, its end and number of kinds.

    Raises:
        ValueError: If times are not in order or outside of the record, or a kind is
            wrong.

    References:
        [EQ-PROC-TRIGGER-001]. No equation is evaluated.

    """
    moments = tuple(float(t) for t in times)
    finite_entries(moments, "times")
    last = positive_real(end, "end")
    if any(a > b for a, b in zip(moments, moments[1:], strict=False)):
        raise ValueError("times must be in order")
    if moments and not 0.0 <= moments[0] <= moments[-1] <= last:
        raise ValueError("times must lie between zero and the end of the record")
    names = (0,) * len(moments) if kinds is None else tuple(kinds)
    if len(names) != len(moments):
        raise ValueError("every time needs one kind")
    for name in names:
        integer_at_least(name, "kinds", 0)
    size = count if count is not None else 1 + max(names, default=0)
    if any(name >= size for name in names):
        raise ValueError(f"kinds must be below {size}")
    return moments, names, last, size


@_equation("EQ-PROC-TRIGGER-002")
def _memory(
    times: Vector, kinds: tuple[int, ...], end: float, size: int, decay: float
) -> tuple[list[list[list[float]]], list[list[float]]]:
    """Return sums over the past at every event, and over the time after every event.

    For every event and source: sums of ``exp(-b s)``, ``s exp(-b s)`` and
    ``s^2 exp(-b s)`` over the earlier events of this source, ``s`` their distance. For
    every source: sums of ``1 - exp(-b u)``, ``u exp(-b u)`` and ``u^2 exp(-b u)`` with
    the time ``u`` from the event to the end.

    References:
        [EQ-PROC-TRIGGER-002]. The sums follow from those at the event before.

    """
    now = [[0.0] * 3 for _ in range(size)]
    seen: list[list[list[float]]] = []
    before = 0.0
    for time, kind in zip(times, kinds, strict=True):
        step = time - before
        fade = math.exp(-decay * step)
        for row in now:
            a, b, c = row
            row[0] = fade * a
            row[1] = fade * (b + step * a)
            row[2] = fade * (c + step * (2.0 * b + step * a))
        seen.append([list(row) for row in now])
        now[kind][0] += 1.0
        before = time
    rest = [[0.0] * 3 for _ in range(size)]
    for time, kind in zip(times, kinds, strict=True):
        left = end - time
        share = math.exp(-decay * left)
        rest[kind][0] -= math.expm1(-decay * left)
        rest[kind][1] += left * share
        rest[kind][2] += left * left * share
    return seen, rest


@dataclass(frozen=True, slots=True)
class TriggeredEvents:
    """Events with base rates and rates that rise after every event.

    Args:
        rates: Base rate of every kind.
        followers: ``followers[i][j]`` is the mean number of events of kind ``i`` that
            an event of kind ``j`` triggers directly.
        decays: Rate at which the rise of kind ``i`` fades. The mean delay of a direct
            follower is its inverse.

    References:
        [EQ-PROC-TRIGGER-001], [REF-HAWKES-1971].

    """

    rates: Vector
    followers: Matrix
    decays: Vector

    @_equation("EQ-PROC-TRIGGER-001")
    def __post_init__(self) -> None:
        """Check sizes and signs.

        Raises:
            ValueError: If a size does not fit or a number is wrong.

        References:
            [EQ-PROC-TRIGGER-001]. No equation is evaluated.

        """
        rates = tuple(non_negative_real(v, "rates") for v in self.rates)
        decays = tuple(positive_real(v, "decays") for v in self.decays)
        table = tuple(
            tuple(non_negative_real(v, "followers") for v in row)
            for row in self.followers
        )
        size = len(rates)
        if not size or len(decays) != size or len(table) != size:
            raise ValueError(
                "rates, followers and decays need one entry for every kind"
            )
        if any(len(row) != size for row in table):
            raise ValueError("followers must be a square table")
        object.__setattr__(self, "rates", rates)
        object.__setattr__(self, "decays", decays)
        object.__setattr__(self, "followers", table)

    @_equation("EQ-PROC-TRIGGER-002")
    @_source("REF-OGATA-1988", where=None, relation="background")
    def log_likelihood(
        self, times: Sequence[float], kinds: Sequence[int] | None = None, *, end: float
    ) -> float:
        """Return the logarithm of the density of a record.

        It is minus infinity if an event was impossible.

        References:
            [EQ-PROC-TRIGGER-002], [REF-OGATA-1988].

        """
        moments, names, last, size = _record(times, kinds, end, len(self.rates))
        terms: list[float] = []
        for i, decay in enumerate(self.decays):
            seen, rest = _memory(moments, names, last, size, decay)
            row = self.followers[i]
            for sums, name in zip(seen, names, strict=True):
                if name == i:
                    rise = math.fsum(map(mul, row, [s[0] for s in sums]))
                    rate = self.rates[i] + decay * rise
                    if rate <= 0.0:
                        return -math.inf
                    terms.append(math.log(rate))
            terms.append(-self.rates[i] * last)
            terms += [-a * r[0] for a, r in zip(row, rest, strict=True)]
        return math.fsum(terms)

    @_equation("EQ-PROC-TRIGGER-001")
    def intensities(
        self, times: Sequence[float], kinds: Sequence[int] | None = None, *, at: float
    ) -> Vector:
        """Return the rates of all kinds at a time after the last event of a record.

        References:
            [EQ-PROC-TRIGGER-001].

        """
        moments, names, last, _ = _record(times, kinds, at, len(self.rates))
        return tuple(
            rate
            + decay
            * math.fsum(
                row[name] * math.exp(-decay * (last - time))
                for time, name in zip(moments, names, strict=True)
            )
            for rate, row, decay in zip(
                self.rates, self.followers, self.decays, strict=True
            )
        )

    @_equation("EQ-PROC-TRIGGER-003")
    def growth(self) -> float:
        """Return the largest eigenvalue of the table of followers.

        Below one, every family dies out. The size of a generation of a family changes
        by this factor in the long run.

        References:
            [EQ-PROC-TRIGGER-003].

        """
        return max(abs(v) for v in eigenvalues_nonsymmetric(self.followers))

    @_equation("EQ-PROC-TRIGGER-003")
    @_source("REF-HAWKES-1971", where=None, relation="background")
    def mean_rates(self) -> Vector:
        """Return the rates in the long run, with all followers.

        Raises:
            ValueError: If the events run away.

        References:
            [EQ-PROC-TRIGGER-003], [REF-HAWKES-1971].

        """
        if self.growth() >= 1.0:
            raise ValueError("every event has on average one follower or more")
        size = range(len(self.rates))
        table = tuple(
            tuple(float(i == j) - self.followers[i][j] for j in size) for i in size
        )
        return tuple(lu_solve(table, self.rates))

    @_equation("EQ-PROC-TRIGGER-004")
    @_source("REF-OGATA-1988", where=None, relation="background")
    def rescaled_gaps(
        self, times: Sequence[float], kinds: Sequence[int] | None = None, *, end: float
    ) -> Matrix:
        """Return the gaps between events of the same kind, on the scale of the model.

        For the right model they are independent and have the exponential law with the
        mean one, for every kind. The gap from the last event to the end is left out.

        References:
            [EQ-PROC-TRIGGER-004], [REF-OGATA-1988].

        """
        moments, names, last, size = _record(times, kinds, end, len(self.rates))
        found = []
        for i, decay in enumerate(self.decays):
            seen, _ = _memory(moments, names, last, size, decay)
            row, counts = self.followers[i], [0] * size
            gaps, before = [], 0.0
            for time, name, sums in zip(moments, names, seen, strict=True):
                if name == i:
                    whole = self.rates[i] * time + math.fsum(
                        a * (n - s[0])
                        for a, n, s in zip(row, counts, sums, strict=True)
                    )
                    gaps.append(whole - before)
                    before = whole
                counts[name] += 1
            found.append(tuple(gaps))
        return tuple(found)

    @_equation("EQ-PROC-TRIGGER-004")
    def no_event(
        self,
        times: Sequence[float],
        kinds: Sequence[int] | None = None,
        *,
        end: float,
        horizon: float,
    ) -> float:
        """Return the probability that no event follows within a time after the end.

        References:
            [EQ-PROC-TRIGGER-004].

        """
        ahead = non_negative_real(horizon, "horizon")
        now = self.intensities(times, kinds, at=end)
        return math.exp(
            -math.fsum(
                rate * ahead - (level - rate) * math.expm1(-decay * ahead) / decay
                for rate, level, decay in zip(self.rates, now, self.decays, strict=True)
            )
        )

    @_equation("EQ-PROC-TRIGGER-003")
    def expected_events(
        self,
        times: Sequence[float],
        kinds: Sequence[int] | None = None,
        *,
        end: float,
        horizon: float,
    ) -> Vector:
        """Return the mean number of events of every kind within a time after the end.

        References:
            [EQ-PROC-TRIGGER-003]. The mean rates follow a linear differential equation,
            and their integral is part of one matrix exponential.

        """
        ahead = non_negative_real(horizon, "horizon")
        now = [ahead * v for v in self.intensities(times, kinds, at=end)]
        size = len(self.rates)
        # Unknowns: rates, their integrals, and the constant one. The unit of time is
        # the horizon, so that all entries are plain numbers.
        table = [[0.0] * (2 * size + 1) for _ in range(2 * size + 1)]
        for i, decay in enumerate(self.decays):
            for j in range(size):
                table[i][j] = ahead * decay * (self.followers[i][j] - float(i == j))
            table[i][-1] = ahead * decay * (ahead * self.rates[i])
            table[size + i][i] = 1.0
        flow = matrix_exponential(tuple(map(tuple, table)))
        return tuple(
            math.fsum(map(mul, flow[size + i][:size], now)) + flow[size + i][-1]
            for i in range(size)
        )

    @_equation("EQ-PROC-TRIGGER-001")
    @_source("REF-HAWKES-1971", where=None, relation="background")
    def sample(
        self,
        end: float,
        seed: int | RandomStream | None = None,
        *,
        most: int = 1_000_000,
    ) -> tuple[Vector, tuple[int, ...]]:
        """Return times and kinds of a random record.

        Families are drawn generation after generation, which is exact.

        Args:
            end: End of the record.
            seed: Seed of the random numbers.
            most: Largest number of events.

        Raises:
            ArithmeticError: If the events run away beyond this number.

        References:
            [EQ-PROC-TRIGGER-001], [REF-HAWKES-1971].

        """
        last = positive_real(end, "end")
        integer_at_least(most, "most")
        rng = resolve_stream(seed).generator()
        waiting: list[tuple[float, int]] = []
        for i, rate in enumerate(self.rates):
            time = 0.0
            while rate > 0.0:
                time += rng.expovariate(rate)
                if time > last:
                    break
                waiting.append((time, i))
        found: list[tuple[float, int]] = []
        while waiting:
            time, kind = waiting.pop()
            found.append((time, kind))
            if len(found) + len(waiting) > most:
                raise ArithmeticError(f"more than {most} events; they may run away")
            for i, decay in enumerate(self.decays):
                # Arrivals of a rate of one within the mean number of followers.
                mean, spent = self.followers[i][kind], 0.0
                while mean > 0.0:
                    spent += rng.expovariate(1.0)
                    if spent > mean:
                        break
                    later = time + rng.expovariate(decay)
                    if later <= last:
                        waiting.append((later, i))
        found.sort()
        return tuple(t for t, _ in found), tuple(k for _, k in found)


@dataclass(frozen=True, slots=True)
class TriggeredEventsFit:
    """A model of triggered events from a record.

    Attributes:
        model: The model.
        log_likelihood: Logarithm of the likelihood.
        gaps: For every kind, how much the logarithm could still be larger with the
            decay that was found. This is proved. Over the decays the search compares
            values on a grid first, which proves nothing.
        deviations: Standard errors of base rate, followers and decay of every kind, in
            this order. A number of followers at zero has none, written as ``nan``.
        criterion: Minus two times the logarithm of the likelihood, plus the logarithm
            of the number of events for every parameter that is not at zero.
        open_decays: Kinds whose decay has no best value within the range that was
            searched. The likelihood still rises at the end of the range, by little, so
            the record does not determine delay and followers of this kind.

    References:
        [EQ-PROC-TRIGGER-002], [EQ-PROC-TRIGGER-005].

    """

    model: TriggeredEvents
    log_likelihood: float
    gaps: Vector
    deviations: Matrix
    criterion: float
    open_decays: tuple[int, ...]

    @_equation("EQ-PROC-TRIGGER-005")
    def interval(
        self, kind: int, parameter: int, level: float = 0.95
    ) -> tuple[float, float]:
        """Return an interval of a parameter that is above zero.

        Args:
            kind: The kind whose rate the parameter belongs to.
            parameter: Zero for the base rate, one and more for the followers of the
                kinds zero and more, the last one for the decay.
            level: Wanted probability.

        Raises:
            ValueError: If the parameter is at zero.

        References:
            [EQ-PROC-TRIGGER-005]. The interval belongs to the logarithm.

        """
        model = self.model
        values = (model.rates[kind], *model.followers[kind], model.decays[kind])
        value, spread = values[parameter], self.deviations[kind][parameter]
        if not value > 0.0 or not math.isfinite(spread):
            raise ValueError("a parameter at zero has no interval of this kind")
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie between zero and one")
        factor = math.exp(NormalDist().inv_cdf(0.5 + 0.5 * level) * spread / value)
        return value / factor, value * factor


@_equation("EQ-PROC-TRIGGER-005")
def _best_row(
    rows: Sequence[Vector], prices: Vector, begin: Vector | None, tolerance: float
) -> tuple[float, Vector, float]:
    """Maximize ``sum log(x . row) - x . prices`` over ``x >= 0``.

    Returns:
        The value, ``x``, and a proved bound of what is missing to the best value.

    References:
        [EQ-PROC-TRIGGER-005]. The value is concave. A step of Newton for the unknowns
        above zero is taken if it helps, and else the multiplication that never fails.

    """
    count, size = len(rows), len(prices)
    # Kinds without events before those of this kind do not help and stay at zero.
    useful = [k for k in range(size) if any(row[k] for row in rows)]
    even = [
        count / (len(useful) * prices[k]) if k in useful else 0.0 for k in range(size)
    ]
    # A start from a neighbouring decay is mixed with an even one, so none is at zero.
    x = [0.99 * a + 0.01 * b for a, b in zip(begin or even, even, strict=True)]
    levels = [_dot(x, row) for row in rows]
    value = math.fsum(map(math.log, levels)) - _dot(x, prices)
    gap = math.inf
    for _ in range(2000):
        shares = [
            [v / level for v in row] for row, level in zip(rows, levels, strict=True)
        ]
        slopes = [math.fsum(column) for column in zip(*shares, strict=True)]
        ratio = max(slopes[k] / prices[k] for k in useful)
        gap = count * math.log(ratio) - count + _dot(x, prices)
        if gap <= tolerance * count:
            break
        plain = [
            x[k] * slopes[k] / prices[k] if k in useful else 0.0 for k in range(size)
        ]
        trials = [plain]
        free = [
            k
            for k in useful
            if x[k] * prices[k] > 1e-7 * count or slopes[k] > prices[k]
        ]
        table = tuple(
            tuple(
                _dot([s[a] for s in shares], [s[b] for s in shares])
                * (1 + 1e-13 * (a == b))
                for b in free
            )
            for a in free
        )
        try:
            step = cholesky_solve(
                cholesky(table), tuple(slopes[k] - prices[k] for k in free)
            )
        except ValueError:
            step = ()
        if step:
            trial = [0.0] * size
            for k, move in zip(free, step, strict=True):
                # An unknown that would pass zero keeps a tenth of its value.
                trial[k] = max(x[k] + move, 0.1 * x[k])
            trials.insert(0, trial)
        for trial in trials:
            reached = [_dot(trial, row) for row in rows]
            if min(reached) > 0.0:
                other = math.fsum(map(math.log, reached)) - _dot(trial, prices)
                if other > value or trial is plain:
                    x, levels, value = trial, reached, other
                    break
    return value, tuple(x), max(gap, 0.0)


@_equation("EQ-PROC-TRIGGER-005")
def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the sum of the products of two sequences.

    References:
        [EQ-PROC-TRIGGER-005]. No equation is evaluated.

    """
    return math.fsum(map(mul, a, b))


@dataclass(frozen=True, slots=True)
class _Row:
    """What the rate of one kind needs from a record.

    References:
        [EQ-PROC-TRIGGER-002].

    """

    times: Vector
    kinds: tuple[int, ...]
    end: float
    size: int
    kind: int

    @_equation("EQ-PROC-TRIGGER-005")
    def best(
        self, decay: float, begin: Vector | None = None, tolerance: float = 1e-11
    ) -> tuple[float, Vector, float]:
        """Return the largest likelihood for a decay, base rate with followers, gap.

        References:
            [EQ-PROC-TRIGGER-005].

        """
        seen, rest = _memory(self.times, self.kinds, self.end, self.size, decay)
        rows = [
            (1.0, *(decay * s[0] for s in sums))
            for sums, kind in zip(seen, self.kinds, strict=True)
            if kind == self.kind
        ]
        prices = (self.end, *(r[0] for r in rest))
        return _best_row(rows, prices, begin, tolerance)

    @_equation("EQ-PROC-TRIGGER-005")
    def slopes(self, x: Vector, decay: float) -> tuple[float, Vector, Matrix]:
        """Return value, slope and curvature for base rate, followers and decay.

        References:
            [EQ-PROC-TRIGGER-005].

        """
        seen, rest = _memory(self.times, self.kinds, self.end, self.size, decay)
        size = self.size + 2
        base, row = x[0], x[1:]
        terms = [-base * self.end, *(-a * r[0] for a, r in zip(row, rest, strict=True))]
        slope = [-self.end, *(-r[0] for r in rest), 0.0]
        slope[-1] = -_dot(row, [r[1] for r in rest])
        bend = [[0.0] * size for _ in range(size)]
        for j, r in enumerate(rest):
            bend[j + 1][-1] = -r[1]
        bend[-1][-1] = _dot(row, [r[2] for r in rest])
        for sums, kind in zip(seen, self.kinds, strict=True):
            if kind != self.kind:
                continue
            rate = base + decay * _dot(row, [s[0] for s in sums])
            mixed = [s[0] - decay * s[1] for s in sums]
            first = [1.0, *(decay * s[0] for s in sums), _dot(row, mixed)]
            terms.append(math.log(rate))
            for a in range(size):
                slope[a] += first[a] / rate
                for b in range(a, size):
                    bend[a][b] -= first[a] * first[b] / rate**2
            for j, value in enumerate(mixed):
                bend[j + 1][-1] += value / rate
            bend[-1][-1] += _dot(row, [decay * s[2] - 2.0 * s[1] for s in sums]) / rate
        for a in range(size):
            for b in range(a):
                bend[a][b] = bend[b][a]
        return math.fsum(terms), tuple(slope), tuple(map(tuple, bend))


@_equation("EQ-PROC-TRIGGER-005")
def _search(row: _Row, low: float, high: float) -> tuple[float, Vector, float]:
    """Return the decay with the largest likelihood, with rates and proved gap.

    References:
        [EQ-PROC-TRIGGER-005]. A grid with two values per factor of ``e``, then golden
        sections around the best one until two values differ by 2 %.

    """
    steps = max(2, math.ceil(2.0 * math.log(high / low)))
    grid = [low * (high / low) ** (k / steps) for k in range(steps + 1)]
    found: list[tuple[float, Vector, float]] = []
    for decay in grid:
        found.append(row.best(decay, found[-1][1] if found else None, 1e-5))
    k = max(range(len(grid)), key=lambda n: found[n][0])
    left, right = math.log(grid[max(k - 1, 0)]), math.log(grid[min(k + 1, steps)])
    ratio, begin = 0.5 * (math.sqrt(5.0) - 1.0), found[k][1]
    inner = [right - ratio * (right - left), left + ratio * (right - left)]
    known = [row.best(math.exp(b), begin, 1e-8)[0] for b in inner]
    while right - left > 0.02:
        if known[0] >= known[1]:
            right, inner[1], known[1] = inner[1], inner[0], known[0]
            inner[0] = right - ratio * (right - left)
            known[0] = row.best(math.exp(inner[0]), begin, 1e-8)[0]
        else:
            left, inner[0], known[0] = inner[0], inner[1], known[1]
            inner[1] = left + ratio * (right - left)
            known[1] = row.best(math.exp(inner[1]), begin, 1e-8)[0]
    side = int(known[1] > known[0])
    decay = math.exp(inner[side]) if known[side] >= found[k][0] else grid[k]
    return decay, *row.best(decay, begin)[1:]


@_equation("EQ-PROC-TRIGGER-005")
@_source("REF-OGATA-1988", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_triggered_events", operation="stats.processes.triggered_events_fit"
)
def fit_triggered_events(
    times: Sequence[float],
    kinds: Sequence[int] | None = None,
    *,
    end: float,
    decays: Sequence[float] | None = None,
) -> TriggeredEventsFit:
    """Estimate base rates, followers and decays from a record, by the likelihood.

    For given decays the logarithm of the likelihood is concave, and the best base
    rates and followers come with a proof. The decays are searched on a grid between
    the length of the record and the smallest gap, and refined around the best one.

    Args:
        times: Times of the events in order.
        kinds: Kind of every event, counted from zero; one kind if missing.
        end: End of the record, which begins at zero.
        decays: The decays if they are known.

    Raises:
        ValueError: If the record is wrong, a kind has no event, or two events have the
            same time.

    Equation:
        [EQ-PROC-TRIGGER-005].

    References:
        [EQ-PROC-TRIGGER-005], [REF-OGATA-1988].

    """
    moments, names, last, size = _record(times, kinds, end, None)
    counts = [names.count(i) for i in range(size)]
    if not moments or 0 in counts:
        raise ValueError("every kind needs at least one event")
    gaps = [b - a for a, b in zip(moments, moments[1:], strict=False)]
    if gaps and min(gaps) <= 0.0:
        raise ValueError(
            "two events have the same time; times that were rounded must be spread "
            "within their rounding"
        )
    if decays is not None and len(decays) != size:
        raise ValueError("every kind needs one decay")
    low, high = 0.5 / last, 3.0 / min(gaps, default=last)
    rates, table, speeds, proofs, errors = [], [], [], [], []
    whole = 0.0
    used, unsettled = 0, []
    for i in range(size):
        row = _Row(moments, names, last, size, i)
        if decays is None:
            decay, x, gap = _search(row, low, max(high, 2.0 * low))
        else:
            decay = positive_real(decays[i], "decays")
            x, gap = row.best(decay)[1:]
        # Followers that explain less than a millionth of an event are none.
        x = tuple(0.0 if k and v * len(moments) < 1e-6 else v for k, v in enumerate(x))
        free = [0, *(k for k in range(1, size + 1) if x[k] > 0.0)]
        if decays is None and len(free) > 1:
            free.append(size + 1)
        value, slope, bend = row.slopes(x, decay)
        # Steps of Newton for all parameters together give the last digits.
        for _ in range(20):
            at = [*x, decay]
            try:
                step = cholesky_solve(
                    cholesky(tuple(tuple(-bend[a][b] for b in free) for a in free)),
                    tuple(slope[a] for a in free),
                )
            except ValueError:
                break
            for a, move in zip(free, step, strict=True):
                at[a] += move
            if min(at[a] for a in free) <= 0.0:
                break
            other = row.slopes(tuple(at[:-1]), at[-1])
            if not other[0] >= value - 1e-12 * abs(value):
                break
            x, decay = tuple(at[:-1]), at[-1]
            value, slope, bend = other
            if max(abs(m / at[a]) for a, m in zip(free, step, strict=True)) < 1e-10:
                break
        if size + 1 in free and abs(slope[-1]) * decay > 1e-6 * counts[i]:
            unsettled.append(i)
        spread = [math.nan] * (size + 2)
        try:
            factor = cholesky(tuple(tuple(-bend[a][b] for b in free) for a in free))
        except ValueError:
            factor = ()
        if factor:
            columns = cholesky_solve_many(factor, identity(len(free)))
            for place, a in enumerate(free):
                spread[a] = math.sqrt(columns[place][place])
        rates.append(x[0])
        table.append(x[1:])
        speeds.append(decay)
        proofs.append(gap)
        errors.append(tuple(spread))
        whole += value
        used += len(free)
    return TriggeredEventsFit(
        TriggeredEvents(tuple(rates), tuple(table), tuple(speeds)),
        whole,
        tuple(proofs),
        tuple(errors),
        used * math.log(len(moments)) - 2.0 * whole,
        tuple(unsettled),
    )
