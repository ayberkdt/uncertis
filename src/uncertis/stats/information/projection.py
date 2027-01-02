"""The nearest law that fulfils given conditions.

A model gives a law for the states of a system, and then a mean is measured that the
model does not reproduce. Which law should replace it? The one that fulfils the new
condition and otherwise changes as little as possible: every other choice would claim
something that nobody measured. "As little as possible" means the smallest divergence,
and the answer multiplies the old probabilities by the exponential of a sum of the
measured quantities ([EQ-INFO-PROJECT-001]).

A table with known sums is the case that occurs most often: counts of a survey are
adjusted to the known numbers of a census. The same law is found there by scaling rows
and columns in turn ([EQ-INFO-PROJECT-002]).

Both functions return a proof with the law: a lower bound of the divergence. If no law
fulfils the conditions, they return a combination of conditions that contradicts itself
([EQ-INFO-PROJECT-003]).

Main entry points:
    ``information_projection``: conditions on means.
    ``fit_margins``: tables of any number of variables with known sums.

Assumptions:
    States with probability zero stay impossible.

Common pitfalls:
    - Conditions that come from few observations are not exact. Then one should not
      force the law to fulfil them exactly.
    - If a condition can only just be fulfilled, some states get the probability zero,
      and the multipliers grow without limit.

Guide: docs/foundations/shared-information.md

References:
    [EQ-INFO-PROJECT-001], [EQ-INFO-PROJECT-002], [EQ-INFO-PROJECT-003],
    [REF-CSISZAR-1975], [REF-COVER-THOMAS-2006].

"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.numerics.linalg import cholesky, cholesky_solve
from uncertis.numerics.optimize.convex.conic import solve_linear_program
from uncertis.stats.information.dependence import _checked_table

#: Largest number of sums for which the general search is tried.
_LARGEST_SEARCH = 200

__all__ = [
    "FittedTable",
    "Projection",
    "fit_margins",
    "information_projection",
]


@dataclass(frozen=True, slots=True)
class Projection:
    """The nearest law that fulfils conditions on means.

    Attributes:
        possible: False if it is proved that no law fulfils the conditions within the
            tolerance.
        law: The probabilities of all states; empty if no law exists.
        multipliers: One number for every condition. The new probabilities are the old
            ones times the exponential of their sum with the measured quantities. If no
            law exists, they are the combination that contradicts itself.
        divergence: Divergence of the new law from the old one.
        lower: Lower bound of the divergence of every law that fulfils the conditions.
        error: Largest error of a condition.
        converged: Whether the conditions are fulfilled as exactly as wanted. If not,
            it is open whether a law fulfils them; the lower bound holds all the same.

    References:
        [EQ-INFO-PROJECT-001], [EQ-INFO-PROJECT-003].

    """

    possible: bool
    law: tuple[float, ...]
    multipliers: tuple[float, ...]
    divergence: float
    lower: float
    error: float
    converged: bool


@_equation("EQ-INFO-PROJECT-001")
def _power(weights: Sequence[float], row: Sequence[float]) -> tuple[float, float]:
    """Return a sum of products and its rounding error.

    Every product is split, so that the error of its rounding is known exactly. Without
    it a power of thirty changes its exponential in the fourteenth digit.

    References:
        [EQ-INFO-PROJECT-001].

    """
    terms = []
    for a, b in zip(weights, row, strict=True):
        product = a * b
        big, other = 134217729.0 * a, 134217729.0 * b
        high, top = big - (big - a), other - (other - b)
        low, rest = a - high, b - top
        error = ((high * top - product) + high * rest + low * top) + low * rest
        terms += [product, error]
    total = math.fsum(terms)
    return total, math.fsum([*terms, -total])


@_equation("EQ-INFO-PROJECT-001")
def _tilted(
    logs: Sequence[float], rows: Sequence[Sequence[float]], weights: Sequence[float]
) -> tuple[list[float], float]:
    """Return the changed law and the logarithm of its normalization.

    Every row holds the quantities of a state and then their rounding errors.

    References:
        [EQ-INFO-PROJECT-001].

    """
    powers = [_power([*weights, *weights], row) for row in rows]
    top = max(math.fsum((a, *power)) for a, power in zip(logs, powers, strict=True))
    parts = [
        math.exp(math.fsum((a, *power, -top)))
        for a, power in zip(logs, powers, strict=True)
    ]
    total = math.fsum(parts)
    return [v / total for v in parts], top + math.log(total)


@_equation("EQ-INFO-PROJECT-001")
@_equation("EQ-INFO-PROJECT-003")
@_source("REF-CSISZAR-1975", where=None, relation="background")
@_scientific_method(
    "uncertis.information_projection", operation="stats.information.projection"
)
def information_projection(
    law: Sequence[float],
    features: Sequence[Sequence[float]],
    means: Sequence[float],
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 500,
) -> Projection:
    """Return the law nearest to a given one among those with given means.

    Args:
        law: Probabilities of the states.
        features: For every condition its measured quantity in all states.
        means: The wanted means.
        tolerance: Allowed error of a mean, relative to the range of its quantity.
        max_iterations: Largest number of Newton steps.

    Raises:
        ValueError: If the sizes do not fit or the numbers are no law.

    Equation:
        [EQ-INFO-PROJECT-001], [EQ-INFO-PROJECT-003].

    References:
        [EQ-INFO-PROJECT-001], [EQ-INFO-PROJECT-003], [REF-CSISZAR-1975].

    """
    positive_real(tolerance, "the tolerance")
    integer_at_least(max_iterations, "max_iterations")
    table: dict[tuple[Hashable, ...], float] = {
        (i,): float(p) for i, p in enumerate(law)
    }
    given = _checked_table(table)
    if len(features) != len(means) or any(len(f) != len(table) for f in features):
        raise ValueError("every condition needs a value for every state and a mean")
    finite_entries([tuple(f) for f in features], "the features")
    finite_entries(tuple(means), "the means")
    states = [int(i) for (i,) in given]  # type: ignore[call-overload]
    logs = [math.log(p) for p in given.values()]
    # Every quantity is counted from its wanted mean in units of its range, a power of
    # two. The second half of a row holds the rounding errors of the differences, so
    # both halves together are exact.
    scales, columns, tails = [], [], []
    for f, t in zip(features, means, strict=True):
        values = [float(f[i]) for i in states]
        width = max(max(values) - min(values), max(abs(v - t) for v in values))
        scale = 2.0 ** math.frexp(width)[1] if width else 1.0
        scales.append(scale)
        gaps = [v - t for v in values]
        columns.append([gap / scale for gap in gaps])
        tails.append(
            [
                math.fsum((v, -t, -gap)) / scale
                for v, gap in zip(values, gaps, strict=True)
            ]
        )
    rows = [list(row) for row in zip(*columns, *tails, strict=True)]
    rows = rows or [[] for _ in states]
    found = _climb(logs, rows, tolerance, max_iterations)
    lower = _dual(logs, rows, found.weights, 0.0)
    if not found.converged and not found.contradiction:
        # A condition can only just be fulfilled: some states must vanish.
        kept, direction = _possible_states(rows)
        if _impossible(direction, rows, tolerance):
            found = replace(found, weights=direction, contradiction=True)
        elif 0 < len(kept) < len(rows):
            part = _climb(
                [logs[i] for i in kept],
                [rows[i] for i in kept],
                tolerance,
                max_iterations,
            )
            # Far along the direction the other states count for nothing. Every sum of
            # both gives a bound, so none depends on how well the direction is known.
            size = max(map(abs, direction)) or 1.0
            sums = [
                [
                    w + length / size * d
                    for w, d in zip(part.weights, direction, strict=True)
                ]
                for length in (10.0 ** (0.25 * k) for k in range(-8, 49))
            ]
            proofs = [w for w in sums if _impossible(w, rows, tolerance)]
            if proofs:
                found = replace(part, weights=proofs[0], contradiction=True)
            elif part.converged or part.error <= tolerance:
                # Rounding errors of the means could make the conditions impossible at
                # this border and the bound infinite. So it holds for near means too.
                lower = max(_dual(logs, rows, w, part.error) for w in sums)
                states = [states[i] for i in kept]
                rows = [rows[i] for i in kept]
                logs = [logs[i] for i in kept]
                found = part
    weights, q, total = found.weights, found.law, found.total
    error, converged, contradiction = found.error, found.converged, found.contradiction
    multipliers = tuple(w / s for w, s in zip(weights, scales, strict=True))
    if contradiction:
        return Projection(False, (), multipliers, math.inf, math.inf, error, True)
    full = [0.0] * len(table)
    for i, p in zip(states, q, strict=True):
        full[i] = p
    # log(q / p) is the power minus the logarithm of the normalization.
    gains = (_power([*weights, *weights], row)[0] for row in rows)
    divergence = math.fsum(map(mul, q, gains)) - total
    return Projection(
        True,
        tuple(full),
        multipliers,
        max(divergence, 0.0),
        max(min(lower, divergence), 0.0),
        error,
        converged or error <= tolerance,
    )


@_equation("EQ-INFO-PROJECT-001")
def _dual(
    logs: Sequence[float],
    rows: Sequence[Sequence[float]],
    weights: Sequence[float],
    error: float,
) -> float:
    """Return a divergence that no law with means near the wanted ones falls below.

    References:
        [EQ-INFO-PROJECT-001]. It holds for all weights and for all laws whose means
        are at most ``error`` away. The sums of the products are exact up to their last
        digit, so few rounding errors are left to subtract.

    """
    total = _tilted(logs, rows, weights)[1]
    doubt = 9e-16 * (1.0 + abs(total) + max(map(abs, logs)))
    return -total - doubt - error * math.fsum(map(abs, weights))


@_equation("EQ-INFO-PROJECT-003")
def _impossible(
    weights: Sequence[float], rows: Sequence[Sequence[float]], tolerance: float
) -> bool:
    """Return whether every law misses a condition by more than the tolerance.

    A sum of the quantities is then negative in all states, and by more than errors of
    this size, or rounding errors, can explain.

    References:
        [EQ-INFO-PROJECT-003].

    """
    edge = max(math.fsum(map(mul, weights, row)) for row in rows)
    return edge < -(tolerance + 1e-15) * math.fsum(map(abs, weights))


@dataclass(frozen=True, slots=True)
class _Climb:
    """State of the search for the multipliers.

    References:
        [EQ-INFO-PROJECT-001].

    """

    weights: list[float]
    law: list[float]
    total: float
    error: float
    converged: bool
    contradiction: bool


@_equation("EQ-INFO-PROJECT-001")
@_equation("EQ-INFO-PROJECT-003")
def _climb(
    logs: Sequence[float],
    rows: Sequence[Sequence[float]],
    tolerance: float,
    max_iterations: int,
) -> _Climb:
    """Search the multipliers for conditions with the wanted mean zero.

    Every row holds the quantities of a state and then their rounding errors.

    References:
        [EQ-INFO-PROJECT-001], [EQ-INFO-PROJECT-003].

    """
    both = list(zip(*rows, strict=True)) if rows[0] else []
    columns, tails = both[: len(both) // 2], both[len(both) // 2 :]
    weights = [0.0] * len(columns)
    q, total = _tilted(logs, rows, weights)
    error, polished = 0.0, 0
    nearest, best = math.inf, None
    for _ in range(max_iterations):
        off = [
            math.fsum((*map(mul, q, a), *map(mul, q, b)))
            for a, b in zip(columns, tails, strict=True)
        ]
        error = max(map(abs, off), default=0.0)
        if error <= tolerance:
            # The bounds meet up to the sum of the errors times the multipliers.
            apart = abs(math.fsum(map(mul, weights, off)))
            if apart < nearest:
                nearest = apart
                best = _Climb(weights, q, total, error, apart <= tolerance, False)
            if best is not None and (nearest <= 0.1 * tolerance or polished == 25):
                return best
            polished += 1
        if _impossible(weights, rows, tolerance):
            return _Climb(weights, q, total, error, False, True)
        matrix = [
            [
                math.fsum(p * x * y for p, x, y in zip(q, a, b, strict=True))
                - off[i] * off[j]
                for j, b in enumerate(columns)
            ]
            for i, a in enumerate(columns)
        ]
        step = _ascent(matrix, off)
        rise = -math.fsum(map(mul, step, off))
        # Where one state has nearly all the weight the curvature is tiny and the step
        # far too long: no state may get much more weight than all have now.
        gains = [math.fsum(map(mul, step, row)) for row in rows]
        mean = math.fsum(map(mul, q, gains))
        length = 1.0
        for p, gain in zip(q, gains, strict=True):
            if p > 0.0 and gain > mean:
                length = min(length, (2.0 - math.log(p)) / (gain - mean))
        while length >= 1e-10:
            fresh = [w + length * s for w, s in zip(weights, step, strict=True)]
            # Weights beyond this size have no digits left for the probabilities.
            if max(map(abs, fresh)) < 1e13:
                new, value = _tilted(logs, rows, fresh)
                if value <= total - 1e-4 * length * rise + 1e-15:
                    break
            length *= 0.5
        else:
            break
        weights, q, total = fresh, new, value
    if best is not None:
        return best
    return _Climb(weights, q, total, error, False, False)


@_equation("EQ-INFO-PROJECT-003")
def _possible_states(
    rows: Sequence[Sequence[float]],
) -> tuple[list[int], list[float]]:
    """Return the states that can have a positive probability, and a direction.

    Along the direction every quantity of the other states is negative, and none is
    positive. A mean of zero is therefore only possible without them.

    References:
        [EQ-INFO-PROJECT-003].

    """
    size = len(rows[0]) // 2
    rows = [row[:size] for row in rows]
    count = len(rows)
    # Largest sum of numbers s between zero and one with s_x <= -d . f_x.
    limits = [
        [*row, *(float(x == other) for other in range(count))]
        for x, row in enumerate(rows)
    ]
    found = solve_linear_program(
        [0.0] * size + [-1.0] * count,
        upper=limits,
        upper_level=[0.0] * count,
        bounds=[(-math.inf, math.inf)] * size + [(0.0, 1.0)] * count,
    )
    direction = list(found.x[:size])
    gains = [-math.fsum(map(mul, direction, row)) for row in rows]
    return [x for x, gain in enumerate(gains) if gain < 0.5], direction


@_equation("EQ-INFO-PROJECT-001")
def _ascent(matrix: list[list[float]], off: Sequence[float]) -> list[float]:
    """Return the Newton step, also when conditions depend on each other.

    References:
        [EQ-INFO-PROJECT-001].

    """
    top = max((matrix[i][i] for i in range(len(matrix))), default=0.0)
    if top <= 0.0:
        return [-v for v in off]
    shift = 1e-15 * top
    while True:
        try:
            factor = cholesky(
                tuple(
                    (*row[:i], row[i] + shift, *row[i + 1 :])
                    for i, row in enumerate(matrix)
                )
            )
        except ValueError:
            shift *= 10.0
            continue
        return list(cholesky_solve(factor, tuple(-v for v in off)))


@dataclass(frozen=True, slots=True)
class FittedTable:
    """A table with given sums that is nearest to another one.

    Attributes:
        possible: Whether a table with these sums exists.
        table: The probabilities; empty if none exists.
        factors: Logarithms of the factors of every margin: the new entries are the old
            ones times the exponential of the sum of their factors. If no table exists,
            they are the combination of sums that contradicts itself.
        divergence: Divergence of the new table from the old one.
        lower: Lower bound of the divergence of every table with these sums.
        error: Largest error of a sum.
        converged: Whether the sums are as exact as wanted.
        rounds: Number of times all margins were adjusted.

    References:
        [EQ-INFO-PROJECT-002], [EQ-INFO-PROJECT-003].

    """

    possible: bool
    table: Mapping[tuple[Hashable, ...], float] = field(repr=False)
    factors: Mapping[tuple[int, ...], Mapping[tuple[Hashable, ...], float]] = field(
        repr=False
    )
    divergence: float
    lower: float
    error: float
    converged: bool
    rounds: int


@_equation("EQ-INFO-PROJECT-002")
@_equation("EQ-INFO-PROJECT-003")
@_source("REF-CSISZAR-1975", where=None, relation="background")
@_scientific_method("uncertis.fit_margins", operation="stats.information.fitted_table")
def fit_margins(
    table: Mapping[tuple[Hashable, ...], float],
    margins: Mapping[tuple[int, ...], Mapping[tuple[Hashable, ...], float]],
    *,
    tolerance: float = 1e-12,
    max_rounds: int = 200,
) -> FittedTable:
    """Return the table nearest to a given one among those with given sums.

    Args:
        table: Probability of every combination of states. Missing ones stay impossible.
        margins: For every group of positions the wanted law of these variables, for
            example ``{(0,): {("a",): 0.4, ("b",): 0.6}, (1, 2): {...}}``.
        tolerance: Allowed error of a sum.
        max_rounds: Largest number of times all margins are adjusted.

    Raises:
        ValueError: If a table is no law or a position does not exist.

    Equation:
        [EQ-INFO-PROJECT-002], [EQ-INFO-PROJECT-003].

    References:
        [EQ-INFO-PROJECT-002], [EQ-INFO-PROJECT-003], [REF-CSISZAR-1975].

    """
    positive_real(tolerance, "the tolerance")
    integer_at_least(max_rounds, "max_rounds")
    given = _checked_table(table)
    width = len(next(iter(given)))
    wanted = {}
    for group, target in margins.items():
        if any(not 0 <= i < width for i in group) or len(set(group)) != len(group):
            raise ValueError("a margin names a position that does not exist")
        wanted[tuple(group)] = _checked_table(target)
        if any(len(key) != len(group) for key in target):
            raise ValueError("a margin needs a state for each of its positions")
    keys = list(given)
    start = [given[key] for key in keys]
    # Entries whose wanted sum is zero vanish; every other factor stays finite.
    alive = [
        all(tuple(key[i] for i in g) in t for g, t in wanted.items()) for key in keys
    ]
    places = {
        g: [
            tuple(key[i] for i in g) if ok else None
            for key, ok in zip(keys, alive, strict=True)
        ]
        for g in wanted
    }
    missing = {
        g: [state for state in t if state not in set(places[g])]
        for g, t in wanted.items()
    }
    factors: dict[tuple[int, ...], dict[tuple[Hashable, ...], float]] = {
        g: dict.fromkeys(t, 0.0) for g, t in wanted.items()
    }
    for g, states in missing.items():
        if states:
            # A sum that must be positive has only impossible entries.
            factors = {h: dict.fromkeys(t, 0.0) for h, t in wanted.items()}
            factors[g][states[0]] = 1.0
            return FittedTable(
                False, {}, factors, math.inf, math.inf, wanted[g][states[0]], True, 0
            )
    now = [p if ok else 0.0 for p, ok in zip(start, alive, strict=True)]
    error, rounds, converged = math.inf, 0, False
    for turn in range(1, max_rounds + 1):
        rounds, error = turn, 0.0
        for g, target in wanted.items():
            sums = dict.fromkeys(target, 0.0)
            spots = places[g]
            for place, p in zip(spots, now, strict=True):
                if place is not None:
                    sums[place] += p
            error = max(error, *(abs(sums[s] - t) for s, t in target.items()))
            ratio = {s: t / sums[s] for s, t in target.items()}
            for s, r in ratio.items():
                factors[g][s] += math.log(r)
            now = [
                p * ratio[place] if place is not None else 0.0
                for place, p in zip(spots, now, strict=True)
            ]
        if error <= 0.1 * tolerance:
            exact, high, low = _from_factors(start, wanted, factors, places)
            if abs(high - low) <= tolerance:
                now, converged = exact, True
                break
        if turn % 10 == 0 and _contradiction(wanted, factors, places):
            return FittedTable(
                False, {}, factors, math.inf, math.inf, error, True, turn
            )
    if not converged and sum(map(len, wanted.values())) <= _LARGEST_SEARCH:
        # Adjusting the sums in turn is slow when an entry must vanish.
        return _searched(keys, start, wanted, places, tolerance, rounds)
    if not converged:
        now, high, low = _from_factors(start, wanted, factors, places)
    return FittedTable(
        True,
        {key: p for key, p in zip(keys, now, strict=True) if p > 0.0},
        factors,
        max(high, 0.0),
        max(low, 0.0),
        error,
        converged,
        rounds,
    )


@_equation("EQ-INFO-PROJECT-002")
@_equation("EQ-INFO-PROJECT-003")
def _from_factors(
    start: Sequence[float],
    wanted: Mapping[tuple[int, ...], Mapping[tuple[Hashable, ...], float]],
    factors: Mapping[tuple[int, ...], Mapping[tuple[Hashable, ...], float]],
    places: Mapping[tuple[int, ...], Sequence[tuple[Hashable, ...] | None]],
) -> tuple[list[float], float, float]:
    """Return the table that belongs to some factors and both bounds.

    References:
        [EQ-INFO-PROJECT-002], [EQ-INFO-PROJECT-003].

    """
    table, gains = [], []
    for i, p in enumerate(start):
        parts = [
            factors[g][place]
            for g, spots in places.items()
            if (place := spots[i]) is not None
        ]
        gain = math.fsum(parts)
        alive = len(parts) == len(places)
        gains.append(gain)
        table.append(p * math.exp(gain) if alive else 0.0)
    mean = math.fsum(
        t * factors[g][s] for g, target in wanted.items() for s, t in target.items()
    )
    high = math.fsum(map(mul, table, gains))
    return table, high, mean - math.log(math.fsum(table))


@_equation("EQ-INFO-PROJECT-001")
@_equation("EQ-INFO-PROJECT-002")
def _searched(
    keys: Sequence[tuple[Hashable, ...]],
    start: Sequence[float],
    wanted: Mapping[tuple[int, ...], Mapping[tuple[Hashable, ...], float]],
    places: Mapping[tuple[int, ...], Sequence[tuple[Hashable, ...] | None]],
    tolerance: float,
    rounds: int,
) -> FittedTable:
    """Return the table from the general search, with one condition for every sum.

    References:
        [EQ-INFO-PROJECT-001], [EQ-INFO-PROJECT-002].

    """
    sums = [
        (g, state, t) for g, target in wanted.items() for state, t in target.items()
    ]
    alive = [
        all(spots[i] is not None for spots in places.values()) for i in range(len(keys))
    ]
    found = information_projection(
        [p if ok else 0.0 for p, ok in zip(start, alive, strict=True)],
        [[float(place == state) for place in places[g]] for g, state, _ in sums],
        [t for _, _, t in sums],
        tolerance=tolerance,
    )
    factors: dict[tuple[int, ...], dict[tuple[Hashable, ...], float]] = {
        g: {} for g in wanted
    }
    for (g, state, _), value in zip(sums, found.multipliers, strict=True):
        factors[g][state] = value
    return FittedTable(
        found.possible,
        {key: p for key, p in zip(keys, found.law, strict=True) if p > 0.0},
        factors,
        found.divergence,
        found.lower,
        found.error,
        found.converged,
        rounds,
    )


@_equation("EQ-INFO-PROJECT-003")
def _contradiction(
    wanted: Mapping[tuple[int, ...], Mapping[tuple[Hashable, ...], float]],
    factors: Mapping[tuple[int, ...], Mapping[tuple[Hashable, ...], float]],
    places: Mapping[tuple[int, ...], Sequence[tuple[Hashable, ...] | None]],
) -> bool:
    """Return whether the factors prove that no table has the wanted sums.

    The mean of the factors under the wanted sums would have to be larger than their
    largest value in any possible entry.

    References:
        [EQ-INFO-PROJECT-003].

    """
    mean = math.fsum(
        t * factors[g][s] for g, target in wanted.items() for s, t in target.items()
    )
    columns = [
        [factors[g][place] if place is not None else math.nan for place in spots]
        for g, spots in places.items()
    ]
    top = max(
        (math.fsum(c) for c in zip(*columns, strict=True) if not math.isnan(c[0])),
        default=-math.inf,
    )
    size = max(abs(v) for f in factors.values() for v in f.values())
    return mean > top + 1e-10 * size
