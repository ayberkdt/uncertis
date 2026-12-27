"""Random channels, sources, samples and sequences with known answers.

References:
    [EQ-INFO-CAP-001], [EQ-INFO-CAP-002], [EQ-INFO-CAP-003], [EQ-INFO-RD-001],
    [EQ-INFO-NML-001], [EQ-INFO-NML-002], [EQ-INFO-CTW-001], [EQ-INFO-CTW-002].

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence
from fractions import Fraction

from tools.groups_campaign._tally import Tally
from tools.information_campaign import _cones
from uncertis.stats.information import (
    best_quantizer,
    channel_capacity,
    code_error_bound,
    fit_context_trees,
    multinomial_regret,
    rate_distortion,
    shortest_histogram,
)

#: Accuracy that is expected from the conic solver.
REFERENCE = 2e-7


def _law(rng: random.Random, size: int, sharp: int) -> list[float]:
    """Return a random law; some entries are zero.

    References:
        [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

    """
    parts = [
        rng.expovariate(1.0) ** sharp if rng.random() < 0.85 else 0.0
        for _ in range(size)
    ]
    parts[rng.randrange(size)] += 0.1
    return [v / math.fsum(parts) for v in parts]


def channels(rng: random.Random, count: int) -> Tally:
    """Compare the bounds of random channels with a conic solver.

    References:
        [EQ-INFO-CAP-001].

    """
    tally = Tally()
    for k in range(count):
        size, width = rng.randint(2, 12), rng.randint(2, 12)
        channel = [_law(rng, width, rng.choice([1, 3])) for _ in range(size)]
        found = channel_capacity(channel)
        gap = found.upper - found.lower
        tally.note("distance of the bounds", gap)
        tally.expect(found.converged and gap <= 1e-9, f"{k}: bounds {gap:.1e} apart")
        exact = _cones.capacity(channel, [0.0] * size, math.inf)
        off = max(found.lower - exact, exact - found.upper, 0.0)
        tally.note("reference outside of the bounds by", off)
        tally.expect(off <= REFERENCE, f"{k}: reference outside by {off:.1e}")
    return tally


def costs(rng: random.Random, count: int) -> Tally:
    """Compare the bounds for channels with a budget with a conic solver.

    References:
        [EQ-INFO-CAP-001].

    """
    tally = Tally()
    for k in range(count):
        size, width = rng.randint(2, 10), rng.randint(2, 10)
        channel = [_law(rng, width, rng.choice([1, 3])) for _ in range(size)]
        paid = [rng.random() * 10.0 ** rng.randint(-2, 2) for _ in range(size)]
        free = channel_capacity(channel)
        mean = math.fsum(p * c for p, c in zip(free.inputs, paid, strict=True))
        share = rng.choice([1e-3, 0.1, 0.5, 0.9, 1.3])
        budget = min(paid) + share * max(mean - min(paid), 1e-9)
        found = channel_capacity(channel, costs=paid, budget=budget)
        gap = found.upper - found.lower
        tally.note("distance of the bounds", gap)
        tally.expect(found.converged and gap <= 1e-9, f"{k}: bounds {gap:.1e} apart")
        spent = math.fsum(p * c for p, c in zip(found.inputs, paid, strict=True))
        tally.expect(spent <= budget * (1.0 + 1e-12), f"{k}: spends too much")
        exact = _cones.capacity(channel, paid, budget)
        off = max(found.lower - exact, exact - found.upper, 0.0)
        tally.note("reference outside of the bounds by", off)
        tally.expect(off <= REFERENCE, f"{k}: reference outside by {off:.1e}")
    return tally


def rates(rng: random.Random, count: int) -> Tally:
    """Compare the least information of random sources with a conic solver.

    References:
        [EQ-INFO-RD-001].

    """
    tally = Tally()
    for k in range(count):
        size, width = rng.randint(2, 7), rng.randint(2, 7)
        source = [v + 1e-3 for v in _law(rng, size, rng.choice([1, 3]))]
        source = [v / math.fsum(source) for v in source]
        errors = [[rng.random() for _ in range(width)] for _ in range(size)]
        low = math.fsum(p * min(row) for p, row in zip(source, errors, strict=True))
        high = min(
            math.fsum(p * row[y] for p, row in zip(source, errors, strict=True))
            for y in range(width)
        )
        limit = low + rng.choice([0.0, 1e-3, 0.1, 0.5, 0.9, 1.0]) * (high - low)
        found = rate_distortion(source, errors, limit)
        gap = found.upper - found.lower
        tally.note("distance of the bounds", gap)
        tally.expect(found.converged and gap <= 1e-8, f"{k}: bounds {gap:.1e} apart")
        exact = _cones.rate(source, errors, limit + 1e-12)
        off = max(found.lower - exact, exact - found.upper, 0.0)
        tally.note("reference outside of the bounds by", off)
        tally.expect(off <= 10.0 * REFERENCE, f"{k}: reference outside by {off:.1e}")
    return tally


def codes(rng: random.Random, count: int) -> Tally:
    """Enumerate or simulate random codes and compare their error with the bound.

    References:
        [EQ-INFO-CAP-002].

    """
    tally = Tally()
    for k in range(count):
        width, messages = rng.randint(2, 3), rng.randint(2, 4)
        channel = [_law(rng, width, 2) for _ in range(2)]
        length = rng.randint(1, 6)
        law = [0.5, 0.5]
        words = list(itertools.product(range(2), repeat=length))
        received = list(itertools.product(range(width), repeat=length))
        weight = {
            w: [
                math.prod(channel[a][b] for a, b in zip(w, y, strict=True))
                for y in received
            ]
            for w in words
        }
        total, trials = 0.0, 400
        exact = len(words) ** messages <= 5000
        codes = (
            itertools.product(words, repeat=messages)
            if exact
            else ([rng.choice(words) for _ in range(messages)] for _ in range(trials))
        )
        number, squares = 0, 0.0
        for code in codes:
            rows = [weight[w] for w in code]
            error = 1.0 - math.fsum(map(max, *rows)) / messages
            total += error
            squares += error * error
            number += 1
        mean = total / number
        doubt = 0.0
        if not exact:
            doubt = 4.0 * math.sqrt(max(squares / number - mean**2, 0.0) / number)
        bound = code_error_bound(channel, messages, length, inputs=law)
        tally.outcomes["enumerated" if exact else "simulated"] += 1
        tally.note("bound over mean error", bound / max(mean, 1e-12))
        tally.expect(mean - doubt <= bound, f"{k}: mean error {mean} above {bound}")
    return tally


def quantizers(rng: random.Random, count: int) -> Tally:
    """Compare the best levels with an exhaustive search.

    References:
        [EQ-INFO-CAP-003].

    """
    tally = Tally()
    for k in range(count):
        width, levels = rng.randint(2, 8), rng.randint(1, 4)
        parts = [_law(rng, width, 2) for _ in range(2)]
        prior = rng.uniform(0.05, 0.95)
        joint = [[prior * v for v in parts[0]], [(1.0 - prior) * v for v in parts[1]]]
        best = 0.0
        for groups in itertools.product(range(levels), repeat=width):
            value = 0.0
            for level in range(levels):
                cells = [
                    math.fsum(row[y] for y in range(width) if groups[y] == level)
                    for row in joint
                ]
                for cell, weight in zip(cells, (prior, 1.0 - prior), strict=True):
                    if cell > 0.0:
                        value += cell * math.log(cell / (weight * math.fsum(cells)))
            best = max(best, value)
        off = abs(best_quantizer(joint, levels).information - best)
        tally.note("difference", off)
        tally.expect(off <= 1e-13, f"{k}: {off:.1e}")
    return tally


def _regret(n: int, classes: int) -> float:
    """Return the price of a law by enumeration in rational numbers.

    References:
        [EQ-INFO-NML-001].

    """
    total = Fraction(0)
    for cuts in itertools.combinations(range(n + classes - 1), classes - 1):
        ends = (-1, *cuts, n + classes - 1)
        term = Fraction(math.factorial(n))
        for a, b in itertools.pairwise(ends):
            c = b - a - 1
            term *= Fraction(c, n) ** c / math.factorial(c)
        total += term
    return math.log(total)


def descriptions(rng: random.Random, count: int) -> Tally:
    """Compare prices with rational numbers and histograms with all others.

    References:
        [EQ-INFO-NML-001], [EQ-INFO-NML-002].

    """
    tally = Tally()
    for n in range(1, 13):
        for classes in range(1, 6):
            off = abs(multinomial_regret(n, classes) - _regret(n, classes))
            tally.note("error of the price", off)
            tally.expect(off <= 1e-12, f"price {n} {classes}: {off:.1e}")
    for k in range(count):
        size, cells = rng.randint(2, 60), rng.randint(2, 9)
        a, b = rng.uniform(0.3, 3.0), rng.uniform(0.3, 3.0)
        sample = [rng.betavariate(a, b) for _ in range(size)]
        best = math.inf
        for bins in range(1, cells + 1):
            price = math.log(math.comb(cells - 1, bins - 1)) + multinomial_regret(
                size, bins
            )
            for cuts in itertools.combinations(range(1, cells), bins - 1):
                length = price
                for low, high in itertools.pairwise((0, *cuts, cells)):
                    inside = sum(low <= v * cells < high for v in sample)
                    if inside:
                        length -= inside * math.log(inside / size / (high - low))
                best = min(best, length)
        found = shortest_histogram(sample, cells=cells, max_bins=cells, limits=(0, 1))
        off = abs(found.length - best)
        tally.note("difference of the length", off)
        tally.expect(off <= 1e-9, f"histogram {k}: {off:.1e}")
    return tally


def _trees(symbols: int, depth: int) -> list[tuple[tuple[int, ...], ...]]:
    """Return the contexts of every tree up to a depth.

    References:
        [EQ-INFO-CTW-001].

    """
    if depth == 0:
        return [((),)]
    below = _trees(symbols, depth - 1)
    found: list[tuple[tuple[int, ...], ...]] = [((),)]
    for choice in itertools.product(below, repeat=symbols):
        found.append(tuple((j, *leaf) for j, t in enumerate(choice) for leaf in t))
    return found


def _likelihood(
    data: Sequence[int], tree: Sequence[tuple[int, ...]], symbols: int, depth: int
) -> float:
    """Return the likelihood of a sequence, symbol by symbol, in logarithms.

    References:
        [EQ-INFO-CTW-001].

    """
    counts = {leaf: [0] * symbols for leaf in tree}
    total = 0.0
    for t in range(depth, len(data)):
        past = tuple(data[t - 1 - i] for i in range(depth))
        row = counts[next(s for s in tree if past[: len(s)] == s)]
        total += math.log((row[data[t]] + 0.5) / (sum(row) + 0.5 * symbols))
        row[data[t]] += 1
    return total


def trees(rng: random.Random, count: int) -> Tally:
    """Compare context trees with the sum over all trees, and test the evidence.

    References:
        [EQ-INFO-CTW-001], [EQ-INFO-CTW-002], [EQ-INFO-CTW-003].

    """
    tally = Tally()
    for k in range(count):
        symbols, depth = rng.choice([(2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (4, 1)])
        data = [rng.randrange(symbols)]
        for _ in range(rng.randint(depth + 1, 50)):
            stay = rng.random() < 0.6
            data.append(data[-1] if stay else rng.randrange(symbols))
        keep = 1.0 - 2.0 ** (1 - symbols)
        values = []
        for tree in _trees(symbols, depth):
            inner = (len(tree) - 1) // (symbols - 1)
            short = sum(len(leaf) < depth for leaf in tree)
            prior = inner * math.log1p(-keep) + short * math.log(keep)
            values.append(prior + _likelihood(data, tree, symbols, depth))
        top = max(values)
        total = top + math.log(math.fsum(math.exp(v - top) for v in values))
        found = fit_context_trees(data, depth, symbols=symbols)
        off = abs(found.log_likelihood - total)
        tally.note("error of the sum over all trees", off)
        tally.expect(off <= 1e-10, f"{k}: {off:.1e}")
        off = abs(found.posterior - math.exp(top - total))
        tally.expect(off <= 1e-10, f"{k}: posterior {off:.1e}")
    alarms, runs = 0, 2000
    for _ in range(runs):
        p = rng.uniform(0.1, 0.9)
        data = [int(rng.random() < p) for _ in range(80)]
        alarms += any(
            fit_context_trees(data[:n], 3).evidence > math.log(20.0)
            for n in range(20, 81, 5)
        )
    tally.outcomes[f"false alarms in {runs} sequences at a level of 5 %"] = alarms
    tally.expect(alarms <= 0.05 * runs + 25, f"{alarms} false alarms")
    return tally
