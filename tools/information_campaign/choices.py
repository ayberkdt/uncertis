"""Whole numbers, several goals, rough functions and hidden states.

References:
    [EQ-OPT-INT-001], [EQ-OPT-GOALS-002], [EQ-OPT-GOALS-003], [EQ-OPT-EVO-002],
    [EQ-PROC-HMM-001], [EQ-PROC-HMM-002], [EQ-PROC-HMM-004].

"""

from __future__ import annotations

import itertools
import math
import random
import statistics
import warnings
from collections.abc import Callable, Sequence
from fractions import Fraction
from operator import mul
from typing import Any

import numpy as np
from scipy import optimize

from tools.groups_campaign._tally import Tally
from uncertis.numerics.optimize import (
    dominated_volume,
    evolve,
    minimize_goals,
    solve_integer_program,
)
from uncertis.stats.processes import (
    HiddenMarkovModel,
    NormalReadings,
    PoissonReadings,
    TableReadings,
    fit_hidden_markov,
)


def whole_numbers(rng: random.Random, count: int) -> Tally:
    """Compare integer programs with enumeration, and mixed ones with HiGHS.

    References:
        [EQ-OPT-INT-001].

    """
    tally = Tally()
    while tally.outcomes["enumerated"] < count or tally.outcomes["empty"] < 50:
        n = rng.randint(1, 6)
        high = [rng.randint(1, 3) for _ in range(n)]
        cost = [rng.randint(-9, 9) for _ in range(n)]
        m, e = rng.randint(1, 4), rng.choice((0, 0, 1, 2))
        less = [[rng.randint(-5, 9) for _ in range(n)] for _ in range(m)]
        right = [rng.randint(-4, 25) for _ in range(m)]
        equal = [[rng.randint(-3, 5) for _ in range(n)] for _ in range(e)]
        sums = [rng.randint(0, 12) for _ in range(e)]
        points = [
            x
            for x in itertools.product(*(range(h + 1) for h in high))
            if all(
                sum(map(lambda a, v: a * v, row, x)) <= b
                for row, b in zip(less, right, strict=True)
            )
            and all(
                sum(map(lambda a, v: a * v, row, x)) == b
                for row, b in zip(equal, sums, strict=True)
            )
        ]
        found = solve_integer_program(
            cost, bounds=[(0, h) for h in high], less=(less, right), equal=(equal, sums)
        )
        if not points:
            tally.outcomes["empty"] += 1
            tally.expect(found.status == "infeasible", "an empty problem")
            continue
        tally.outcomes["enumerated"] += 1
        best = min(sum(a * v for a, v in zip(cost, x, strict=True)) for x in points)
        tally.expect(found.status == "optimal", "a problem with an answer")
        tally.expect(found.value == best == found.bound, "value and bound")

    def number() -> float:
        """Return a number of any size between 1e-9 and 1e10, or zero.

        References:
            [EQ-OPT-INT-001]. No equation is evaluated.

        """
        if rng.random() < 0.2:
            return 0.0
        return rng.choice((-1, 1)) * rng.uniform(1, 9) * 10.0 ** rng.randint(-9, 9)

    for _ in range(5 * count):
        n, m = rng.randint(1, 4), rng.randint(1, 3)
        high = [rng.randint(1, 4) for _ in range(n)]
        cost = [number() for _ in range(n)]
        less = [[number() for _ in range(n)] for _ in range(m)]
        begin = [rng.randint(0, h) for h in high]
        right = [
            math.fsum(map(mul, row, begin)) + rng.choice((0, 0, 1, -1)) * abs(number())
            for row in less
        ]
        sums = [
            [
                sum(map(mul, map(Fraction, row), x)) - Fraction(b)
                for x in itertools.product(*(range(h + 1) for h in high))
            ]
            for row, b in zip(less, right, strict=True)
        ]
        costs = [
            sum(map(mul, map(Fraction, cost), x))
            for x in itertools.product(*(range(h + 1) for h in high))
        ]
        allowed = [
            c
            for c, gaps in zip(costs, zip(*sums, strict=True), strict=True)
            if max(gaps) <= 0
        ]
        try:
            found = solve_integer_program(
                cost, bounds=[(0, h) for h in high], less=(less, right)
            )
        except ArithmeticError:
            tally.outcomes["refused, numbers of very different size"] += 1
            continue
        tally.outcomes["answered, numbers of very different size"] += 1
        if allowed:
            best = min(allowed)
            # Limits may be passed by a billionth of their numbers, never more.
            fair = found.status == "optimal" and found.value <= best + 1e-9 * (
                1 + abs(best)
            )
            tally.expect(fair, "numbers of very different size")
    for _ in range(100):
        n, m = rng.randint(5, 20), rng.randint(2, 10)
        whole = sorted(rng.sample(range(n), rng.randint(1, n)))
        cost = [rng.uniform(-9, 9) for _ in range(n)]
        table = [[rng.uniform(-3, 9) for _ in range(n)] for _ in range(m)]
        right = [rng.uniform(5, 40) for _ in range(m)]
        found = solve_integer_program(
            cost, bounds=[(0, 5)] * n, whole=whole, less=(table, right)
        )
        other = optimize.milp(
            cost,
            integrality=[int(j in whole) for j in range(n)],
            bounds=optimize.Bounds(0, 5),
            constraints=optimize.LinearConstraint(np.array(table), ub=right),
            options={"mip_rel_gap": 0.0},
        )
        gap = abs(found.value - other.fun) / (1 + abs(other.fun))
        tally.note("mixed problems against HiGHS", gap)
        tally.expect(found.status == "optimal" and gap <= 1e-7, f"mixed {gap:.1e}")
        inside = found.bound <= other.fun + 1e-6 * (1 + abs(other.fun))
        tally.expect(inside, "bound of a mixed problem")
        tally.note("linear programs of a mixed problem", found.cases)
        for name, point in (("", found.x), (" by HiGHS", map(float, other.x))):
            exact = [Fraction(v) for v in point]
            beyond = max(
                sum(Fraction(a) * v for a, v in zip(row, exact, strict=True))
                - Fraction(b)
                for row, b in zip(table, right, strict=True)
            )
            uneven = max(abs(exact[j] - round(exact[j])) for j in whole)
            tally.note(f"violation{name}", float(max(beyond, uneven, Fraction(0))))
        tally.note(
            "distance of value and bound",
            (found.value - found.bound) / (1 + abs(found.value)),
        )
    return tally


def _fronts() -> dict[str, tuple[Any, Any, Any]]:
    """Return four usual problems with bounds and points of the exact front.

    References:
        [EQ-OPT-GOALS-003].

    """

    def rest(x: Sequence[float]) -> float:
        """Return one plus nine times the mean of the other unknowns.

        References:
            [EQ-OPT-GOALS-003].

        """
        return 1 + 9 * sum(x[1:]) / (len(x) - 1)

    def uneven(x: Sequence[float]) -> tuple[float, float]:
        """Return goals whose front is hard to cover evenly.

        References:
            [EQ-OPT-GOALS-003].

        """
        f = 1 - math.exp(-4 * x[0]) * math.sin(6 * math.pi * x[0]) ** 6
        g = 1 + 9 * (sum(x[1:]) / (len(x) - 1)) ** 0.25
        return f, g * (1 - (f / g) ** 2)

    waves = 10 * math.pi
    low = min(uneven((k / 1e5, 0.0))[0] for k in range(100_001))
    grid = [k / 20_000 for k in range(20_001)]
    return {
        "bent inwards": (
            lambda x: (x[0], rest(x) - math.sqrt(x[0] * rest(x))),
            [(0, 1)] * 30,
            [(t, 1 - math.sqrt(t)) for t in grid],
        ),
        "bent outwards": (
            lambda x: (x[0], rest(x) - x[0] ** 2 / rest(x)),
            [(0, 1)] * 30,
            [(t, 1 - t * t) for t in grid],
        ),
        "in pieces": (
            lambda x: (
                x[0],
                rest(x) - math.sqrt(x[0] * rest(x)) - x[0] * math.sin(waves * x[0]),
            ),
            [(0, 1)] * 30,
            [(t, 1 - math.sqrt(t) - t * math.sin(waves * t)) for t in grid],
        ),
        "uneven": (
            uneven,
            [(0, 1)] * 10,
            [(low + (1 - low) * t, 1 - (low + (1 - low) * t) ** 2) for t in grid],
        ),
    }


def goals(rng: random.Random, count: int) -> Tally:
    """Compare volumes with inclusion and exclusion, and fronts with exact ones.

    References:
        [EQ-OPT-GOALS-002], [EQ-OPT-GOALS-003].

    """
    tally = Tally()
    for _ in range(count):
        size, number = rng.randint(1, 4), rng.randint(1, 9)
        points = [
            tuple(Fraction(rng.randint(0, 12), 10) for _ in range(size))
            for _ in range(number)
        ]
        exact = Fraction(0)
        for k in range(1, number + 1):
            for chosen in itertools.combinations(points, k):
                box = Fraction(1)
                for values in zip(*chosen, strict=True):
                    box *= max(1 - max(values), Fraction(0))
                exact += box if k % 2 else -box
        found = dominated_volume(points, (Fraction(1),) * size)
        tally.expect(found == exact, "volume in rational numbers")
        rough = dominated_volume([tuple(map(float, p)) for p in points], (1.0,) * size)
        tally.note("volume in floating point", abs(rough - float(exact)))
    for name, (function, bounds, line) in _fronts().items():
        whole = dominated_volume(line, (1.1, 1.1))
        for seed in range(3):
            found = minimize_goals(
                function, bounds, designs=100, evaluations=20_000, seed=seed
            )
            share = dominated_volume(found.goals, (1.1, 1.1)) / whole
            tally.note(f"{name}: share of the volume of the front", share)
            tally.expect(share >= 0.99, f"{name}: {share:.4f}")

    def many(x: Sequence[float]) -> tuple[float, float]:
        """Return goals with a hundred wrong fronts.

        References:
            [EQ-OPT-GOALS-003].

        """
        g = 1 + 10 * (len(x) - 1)
        g += sum(v * v - 10 * math.cos(4 * math.pi * v) for v in x[1:])
        return x[0], g * (1 - math.sqrt(x[0] / g))

    line = [(k / 1e4, 1 - math.sqrt(k / 1e4)) for k in range(10_001)]
    whole = dominated_volume(line, (1.1, 1.1))
    for seed in range(5):
        found = minimize_goals(
            many, [(0, 1)] + [(-5, 5)] * 9, designs=100, evaluations=20_000, seed=seed
        )
        share = dominated_volume(found.goals, (1.1, 1.1)) / whole
        tally.note("many wrong fronts (no target)", share)
    return tally


def _limited() -> dict[str, tuple[Any, Any, Any, Any, Any]]:
    """Return goals, bounds, limits, reference and front of problems with limits.

    References:
        [EQ-OPT-GOALS-003].

    """
    grid = [k / 20_000 for k in range(20_001)]
    curved = [(8 * (3 * t) ** 2, 2 * (3 * t - 5) ** 2) for t in grid]
    curved += [(4 * (3 + 2 * t) ** 2 + 36, (2 * t - 2) ** 2 + 4) for t in grid]
    pieces = []
    for k in range(1, 200_000):
        angle = 0.5 * math.pi * k / 200_000
        radius = math.sqrt(1 + 0.1 * math.cos(16 * angle))
        x, y = radius * math.sin(angle), radius * math.cos(angle)
        if (x - 0.5) ** 2 + (y - 0.5) ** 2 <= 0.5:
            pieces.append((x, y))
    return {
        "product of two unknowns": (
            lambda x: x,
            [(0.1, 10.0)] * 2,
            lambda x: (1 - x[0] * x[1],),
            (10.0, 10.0),
            [(0.1 * 100**t, 10 / 100**t) for t in grid],
        ),
        "two circles": (
            lambda x: (
                4 * x[0] ** 2 + 4 * x[1] ** 2,
                (x[0] - 5) ** 2 + (x[1] - 5) ** 2,
            ),
            [(0.0, 5.0), (0.0, 3.0)],
            lambda x: (
                (x[0] - 5) ** 2 + x[1] ** 2 - 25,
                7.7 - (x[0] - 8) ** 2 - (x[1] + 3) ** 2,
            ),
            (150.0, 55.0),
            curved,
        ),
        "limit with waves": (
            lambda x: x,
            [(1e-9, math.pi)] * 2,
            lambda x: (
                1 + 0.1 * math.cos(16 * math.atan2(x[0], x[1])) - x[0] ** 2 - x[1] ** 2,
                (x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2 - 0.5,
            ),
            (1.2, 1.2),
            pieces,
        ),
    }


def goals_with_limits(rng: random.Random, count: int) -> Tally:
    """Compare designs within limits with exact fronts.

    References:
        [EQ-OPT-GOALS-002], [EQ-OPT-GOALS-003].

    """
    tally = Tally()
    for name, (function, bounds, limits, reference, line) in _limited().items():
        whole = dominated_volume(line, reference)
        for _ in range(count):
            found = minimize_goals(
                function,
                bounds,
                limits=limits,
                evaluations=20_000,
                seed=rng.randrange(10**9),
            )
            tally.expect(
                all(max(limits(x)) <= 0 for x in found.designs), f"{name}: limits"
            )
            share = dominated_volume(found.goals, reference) / whole
            tally.note(f"{name}: share of the volume of the front", share)
            tally.expect(share >= 0.98, f"{name}: {share:.4f}")
    return tally


def rough_functions(rng: random.Random, count: int) -> Tally:
    """Compare the evolution strategy with the program of the author of the method.

    References:
        [EQ-OPT-EVO-002].

    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import cma

    tally, n = Tally(), 10
    functions: dict[str, tuple[Callable[[Any], float], float, float]] = {
        "ball": (lambda x: sum(v * v for v in x), 3.0, 1.0),
        "ellipsoid": (
            lambda x: sum(10 ** (6 * i / (n - 1)) * v * v for i, v in enumerate(x)),
            3.0,
            1.0,
        ),
        "tablet": (lambda x: 1e6 * x[0] ** 2 + sum(v * v for v in x[1:]), 3.0, 1.0),
        "cigar": (lambda x: x[0] ** 2 + 1e6 * sum(v * v for v in x[1:]), 3.0, 1.0),
        "bent valley": (
            lambda x: sum(
                100 * (b - a * a) ** 2 + (1 - a) ** 2
                for a, b in zip(x[:-1], x[1:], strict=True)
            ),
            0.0,
            0.3,
        ),
        "powers": (
            lambda x: sum(abs(v) ** (2 + 4 * i / (n - 1)) for i, v in enumerate(x)),
            3.0,
            1.0,
        ),
    }
    for name, (function, start, width) in functions.items():
        mine, theirs, reached = [], [], 0
        for _ in range(count):
            seed = rng.randrange(1, 10**6)
            found = evolve(
                function,
                [start] * n,
                width,
                goal=1e-9,
                seed=seed,
                max_evaluations=50_000,
            )
            mine.append(found.evaluations)
            reached += found.status == "goal"
            other = cma.CMAEvolutionStrategy(
                [start] * n,
                width,
                {"verbose": -9, "ftarget": 1e-9, "seed": seed, "maxfevals": 50_000},
            )
            other.optimize(function)
            theirs.append(other.result.evaluations)
        share = statistics.median(mine) / statistics.median(theirs)
        tally.note(f"{name}: evaluations over those of the reference", share)
        tally.note(f"{name}: runs that reach the goal", reached)
        tally.expect(reached >= 0.95 * count, f"{name}: {reached} runs")
        tally.expect(share <= 1.3, f"{name}: {share:.2f} times the evaluations")
    return tally


def hidden_states(rng: random.Random, count: int) -> Tally:
    """Compare hidden Markov chains with sums over all sequences of states.

    References:
        [EQ-PROC-HMM-001], [EQ-PROC-HMM-002], [EQ-PROC-HMM-003], [EQ-PROC-HMM-004].

    """
    tally = Tally()

    def shares(size: int, zero: float = 0.0) -> list[float]:
        """Return random probabilities, some of them zero.

        References:
            [EQ-PROC-HMM-001].

        """
        raw = [rng.random() * (rng.random() >= zero) for _ in range(size)]
        raw[rng.randrange(size)] += 0.3
        return [v / math.fsum(raw) for v in raw]

    for number in range(count):
        size, length = rng.randint(1, 3), rng.randint(1, 8)
        kind = number % 3
        readings: Any
        if kind == 0:
            readings = TableReadings(tuple(tuple(shares(4, 0.2)) for _ in range(size)))
        elif kind == 1:
            readings = NormalReadings(
                tuple(rng.gauss(0, 2) for _ in range(size)),
                tuple(rng.uniform(0.3, 2) for _ in range(size)),
            )
        else:
            readings = PoissonReadings(tuple(rng.uniform(0.5, 9) for _ in range(size)))
        model = HiddenMarkovModel(
            shares(size, 0.2), [shares(size, 0.2) for _ in range(size)], readings
        )
        _, seen = model.sample(length, seed=rng.randrange(10**9))
        logs = [readings.logs(y) for y in seen]
        paths = {}
        for path in itertools.product(range(size), repeat=length):
            weight = model.start[path[0]]
            for a, b in itertools.pairwise(path):
                weight *= model.transitions[a][b]
            if weight:
                total = math.fsum(row[s] for row, s in zip(logs, path, strict=True))
                if total > -math.inf:
                    paths[path] = weight * math.exp(total)
        whole = math.fsum(paths.values())
        found = model.probabilities(seen)
        gaps = [abs(found.log_likelihood - math.log(whole))]
        gaps.append(abs(model.log_likelihood(seen) - math.log(whole)))
        for t in range(length):
            for k in range(size):
                exact = math.fsum(w for p, w in paths.items() if p[t] == k) / whole
                gaps.append(abs(found.states[t][k] - exact))
        for i in range(size):
            for j in range(size):
                exact = math.fsum(
                    w * sum(pair == (i, j) for pair in itertools.pairwise(p))
                    for p, w in paths.items()
                )
                gaps.append(abs(found.changes[i][j] - exact / whole))
        path, value = model.most_probable(seen)
        gaps.append(abs(value - math.log(max(paths.values()))))
        gaps.append(abs(math.log(paths[path]) - value))
        tally.note("largest difference to all sequences of states", max(gaps))
        tally.expect(max(gaps) <= 1e-12, f"enumeration {max(gaps):.1e}")
    for _ in range(5):
        stay, back = rng.uniform(0.5, 0.8), rng.uniform(0.2, 0.5)
        table = TableReadings((tuple(shares(2)), tuple(shares(2))))
        model = HiddenMarkovModel(
            (0.5, 0.5), ((stay, 1 - stay), (back, 1 - back)), table
        )
        low, high = model.entropy_rate(14)
        tally.note("distance of the bounds of the entropy", high - low)
        tally.expect(0 <= high - low <= 1e-6, f"entropy {high - low:.1e}")
        _, seen = model.sample(200_000, seed=rng.randrange(10**9))
        blocks = [seen[k : k + 2000] for k in range(0, len(seen), 2000)]
        rates = [-model.log_likelihood(b) / len(b) for b in blocks]
        mean = statistics.fmean(rates)
        error = statistics.stdev(rates) / math.sqrt(len(rates))
        tally.note("entropy by simulation, standard errors", abs(mean - low) / error)
        tally.expect(abs(mean - low) <= 4 * error, "entropy by simulation")
    for kind in range(3):
        truth = HiddenMarkovModel(
            (0.6, 0.4),
            ((0.95, 0.05), (0.1, 0.9)),
            (
                TableReadings(((0.7, 0.2, 0.1), (0.1, 0.3, 0.6))),
                NormalReadings((0.0, 2.0), (1.0, 0.7)),
                PoissonReadings((2.0, 6.0)),
            )[kind],
        )
        data = [truth.sample(1500, seed=rng.randrange(10**9))[1]]
        found = fit_hidden_markov(data, truth, starts=4, seed=1)
        rises = [b - a for a, b in itertools.pairwise(found.history)]
        tally.expect(min(rises) >= -1e-8, "likelihood during a fit")
        tally.expect(
            found.log_likelihood >= truth.log_likelihood(data[0]), "fit below the truth"
        )
        tally.note("largest fall of the likelihood in a round", max(0, -min(rises)))
        pairs = zip(found.model.transitions, truth.transitions, strict=True)
        gap = max(abs(a[0] - b[0]) for a, b in pairs)
        tally.note("error of the transitions from 1,500 readings", gap)
    return tally
