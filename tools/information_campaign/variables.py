"""Random tables, samples, tests and conditions with known answers.

References:
    [EQ-INFO-MULTI-001], [EQ-INFO-MULTI-003], [EQ-INFO-SAMPLE-001],
    [EQ-INFO-SAMPLE-003], [EQ-INFO-SAMPLE-004], [EQ-INFO-LIMIT-001],
    [EQ-INFO-LIMIT-003], [EQ-INFO-LIMIT-004], [EQ-INFO-PROJECT-001],
    [EQ-INFO-PROJECT-002], [EQ-INFO-PROJECT-003].

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Iterator, Sequence

import numpy as np
from scipy import optimize, stats

from tools.groups_campaign._tally import Tally
from tools.information_campaign import _cones
from uncertis.stats.information import (
    bhattacharyya_coefficient,
    chernoff_information,
    conditional_independence_test,
    conditional_information,
    count_entropy,
    finite_information,
    fit_margins,
    information_parts,
    information_projection,
    interval_risk_bound,
    normal_information,
    observations_needed,
    test_error_limits,
    two_point_bound,
)

Table = dict[tuple[int, ...], float]


def _table(rng: random.Random, sizes: Sequence[int], sharp: int, zeros: float) -> Table:
    """Return a random table of probabilities, some of them zero.

    References:
        [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

    """
    table = {
        key: rng.expovariate(1.0) ** sharp
        for key in itertools.product(*map(range, sizes))
        if rng.random() >= zeros
    } or {(0,) * len(sizes): 1.0}
    total = math.fsum(table.values())
    return {key: p / total for key, p in table.items()}


def several(rng: random.Random, count: int) -> Tally:
    """Check the chain rules of random tables and normal laws.

    References:
        [EQ-INFO-MULTI-001].

    """
    tally = Tally()
    for k in range(count):
        if k % 2:
            law = finite_information(
                _table(rng, [rng.randint(2, 3) for _ in range(4)], 2, 0.2)
            )
        else:
            rows = np.array([[rng.gauss(0, 1) for _ in range(7)] for _ in range(4)])
            law = normal_information((rows @ rows.T).tolist())
        whole = law.information(0, (1, 2, 3))
        parts = [law.information(0, i, given=tuple(range(1, i))) for i in (1, 2, 3)]
        off = abs(whole - math.fsum(parts))
        chain = math.fsum(law.information(i, tuple(range(i))) for i in (1, 2, 3))
        off = max(off, abs(law.total_correlation() - chain))
        triple = law.information(0, 1) - law.information(0, 1, given=2)
        off = max(off, abs(law.balance((0, 1, 2)) - triple))
        tally.note("error of the chain rules", off)
        tally.expect(off <= 1e-12, f"{k}: {off:.1e}")
    return tally


def parts(rng: random.Random, count: int) -> Tally:
    """Compare shared and joint information with a conic solver.

    References:
        [EQ-INFO-MULTI-002], [EQ-INFO-MULTI-003].

    """
    tally = Tally()
    for k in range(count):
        sizes = [rng.randint(2, 4) for _ in range(3)]
        table = _table(rng, sizes, rng.choice([1, 3]), rng.choice([0.0, 0.3]))
        found = information_parts(table)
        tally.note("proved error", found.error)
        tally.expect(found.error <= 1e-7, f"{k}: error {found.error:.1e}")
        law = finite_information(table)
        least = law.information(0, (1, 2)) - found.joint
        off = abs(_cones.least_information(table) - least)
        tally.note("difference from the reference", off)
        tally.expect(off <= 1e-6 + found.error, f"{k}: reference differs by {off:.1e}")
    return tally


def samples(rng: random.Random, count: int) -> Tally:
    """Compare estimates with normal laws, and count false alarms of the test.

    References:
        [EQ-INFO-SAMPLE-001], [EQ-INFO-SAMPLE-003].

    """
    tally = Tally()
    # Weights of the common part and of the direct one, and number of conditions.
    cases = ((0.0, 0.0, 0), (0.0, 0.8, 0), (1.0, 0.0, 1), (1.0, 0.6, 1), (0.7, 0.5, 2))
    for common, direct, width in cases:
        values = []
        for _ in range(12):
            given, x, y = [], [], []
            for _ in range(1000):
                z = [rng.gauss(0, 1) for _ in range(width)]
                a = common * math.fsum(z) + rng.gauss(0, 1)
                b = common * math.fsum(z) + direct * a + rng.gauss(0, 1)
                given.append(z)
                x.append(a)
                y.append(b)
            values.append(conditional_information(x, y, given if width else None))
        exact = 0.5 * math.log1p(direct**2)
        spread = float(np.std(values, ddof=1))
        name = f"common {common}, direct {direct}, {width} conditions"
        tally.note(f"{name}: standard errors off", abs(values[0] - exact) / spread)
        tally.note(f"{name}: mean error", float(np.mean(values)) - exact)
        tally.expect(
            abs(values[0] - exact) <= 3.0 * spread,
            f"{name}: {values[0]:.4f} instead of {exact:.4f}, spread {spread:.4f}",
        )
    for width in (0, 1):
        small = 0
        for k in range(count):
            z = [rng.gauss(0, 1) for _ in range(80)]
            x = [math.sin(v) * width + rng.gauss(0, 0.7) for v in z]
            y = [v * v * width / 2 + rng.gauss(0, 0.7) for v in z]
            result = conditional_independence_test(
                x, y, z if width else None, permutations=99, seed=k
            )
            small += result.p_value <= 0.05
        low, high = stats.binom.interval(0.99, count, 0.05)
        name = "with a condition" if width else "without a condition"
        tally.outcomes[
            f"{name}: alarms in {count} at 5 % ({low:.0f} to {high:.0f})"
        ] = small
        tally.expect(low <= small <= high, f"{name}: {small} alarms")
    return tally


def counted(rng: random.Random, count: int) -> Tally:
    """Check the limits of entropies from counts and the error of the estimate.

    References:
        [EQ-INFO-SAMPLE-004].

    """
    tally = Tally()
    outside, better = 0, 0
    for _ in range(count):
        size, n = rng.randint(2, 50), rng.choice([10, 50, 200, 1000])
        weights = [rng.expovariate(1.0) ** 2 for _ in range(size)]
        law = [w / math.fsum(weights) for w in weights]
        exact = -math.fsum(p * math.log(p) for p in law if p > 0.0)
        draws = rng.choices(range(size), law, k=n)
        result = count_entropy([draws.count(i) for i in range(size)])
        outside += not result.lower <= exact <= result.upper
        better += abs(result.value - exact) < abs(result.plug_in - exact)
        tally.checks += 1
    tally.outcomes[f"outside of the limits in {count} at 95 %"] = outside
    tally.outcomes["nearer than the entropy of the shares"] = better
    tally.expect(outside <= 0.05 * count, f"{outside} outside")
    return tally


def _counts(total: int, parts: int) -> Iterator[tuple[int, ...]]:
    """Yield all counts with a sum.

    References:
        [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

    """
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _counts(total - first, parts - 1):
            yield (first, *rest)


def tests(rng: random.Random, count: int) -> Tally:
    """Compare the limits of test errors with the exact error by enumeration.

    References:
        [EQ-INFO-LIMIT-001].

    """
    tally = Tally()

    def error(p: Sequence[float], q: Sequence[float], prior: float, n: int) -> float:
        """Return the error of the best test.

        References:
            [EQ-INFO-LIMIT-001].

        """
        total = []
        for counts in _counts(n, len(p)):
            many = math.factorial(n)
            a, b = prior, 1.0 - prior
            for x, y, c in zip(p, q, counts, strict=True):
                many //= math.factorial(c)
                a, b = a * x**c, b * y**c
            total.append(many * min(a, b))
        return math.fsum(total)

    for k in range(count):
        size, n = rng.randint(2, 4), rng.randint(1, 12)
        p, q = (list(_table(rng, (size,), 2, 0.0).values()) for _ in range(2))
        prior = rng.choice([0.5, 0.5, 0.1, 0.8])
        exact = error(p, q, prior, n)
        overlap, chernoff = bhattacharyya_coefficient(p, q), chernoff_information(p, q)
        limits = test_error_limits(overlap, n, prior=prior, chernoff=chernoff)
        tally.note("lower limit over exact error", limits.lower / exact)
        tally.note("upper limit over exact error", limits.upper / exact)
        tally.expect(
            limits.lower <= exact * (1 + 1e-12) and exact <= limits.upper * (1 + 1e-12),
            f"{k}: {limits.lower} {exact} {limits.upper}",
        )
        wanted = rng.choice([0.2, 0.1])
        if size == 2 and overlap < 0.97 and min(prior, 1 - prior) > wanted:
            need, enough = observations_needed(
                overlap, wanted, prior=prior, chernoff=chernoff
            )
            first = 1
            while error(p, q, prior, first) > wanted:
                first += 1
            tally.expect(need <= first <= enough, f"{k}: {need} {first} {enough}")
            tally.outcomes["exact numbers of observations"] += 1
    return tally


def estimators(rng: random.Random, count: int) -> Tally:
    """Simulate six estimators and compare their worst error with the bounds.

    References:
        [EQ-INFO-LIMIT-003], [EQ-INFO-LIMIT-004].

    """
    tally = Tally()
    generator = np.random.default_rng(rng.randrange(2**32))
    runs = 1000 * count

    def worst(
        draw: Callable[[float], np.ndarray],
        estimate: Callable[[np.ndarray], np.ndarray],
        values: Sequence[float],
    ) -> tuple[float, float]:
        """Return the largest mean squared error and its standard error.

        References:
            [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

        """
        found = (0.0, 0.0)
        for value in values:
            errors = (estimate(draw(value)) - value) ** 2
            mean = float(np.mean(errors))
            doubt = float(np.std(errors)) / math.sqrt(runs)
            found = max(found, (mean, doubt))
        return found

    for n in (5, 20):
        grid = [0.1 * i for i in range(-20, 21)]
        bound = interval_risk_bound(1.0, -2.0, 2.0, n).risk
        near = two_point_bound(lambda h: math.exp(-h * h / 8), n, largest=4.0).risk
        normal = {
            "mean": lambda x: x.mean(axis=1),
            "median": lambda x: np.median(x, axis=1),
            "mean, limited": lambda x: np.clip(x.mean(axis=1), -2.0, 2.0),
            "mean, shrunk": lambda x, n=n: x.mean(axis=1) * n / (n + 0.5),
        }
        for name, estimate in normal.items():
            risk, doubt = worst(
                lambda t, n=n: generator.normal(t, 1.0, (runs, n)), estimate, grid[::8]
            )
            tally.note("normal mean: risk over the bound", risk / bound)
            for limit in (bound, near):
                tally.expect(risk >= limit - 4.0 * doubt, f"{name} {n}: {risk} {limit}")
        # The end of a uniform law: from 1 to 2.
        bound = two_point_bound(lambda h: 1.0 / math.sqrt(1.0 + h), n, largest=1.0).risk
        uniform = {
            "largest": lambda x: x.max(axis=1),
            "largest, corrected": lambda x, n=n: x.max(axis=1) * (n + 1) / n,
            "twice the mean": lambda x: 2.0 * x.mean(axis=1),
            "best multiple": lambda x, n=n: x.max(axis=1) * (n + 2) / (n + 1),
        }
        for name, estimate in uniform.items():
            risk, doubt = worst(
                lambda t, n=n: generator.uniform(0.0, t, (runs, n)),
                estimate,
                (1.0, 2.0),
            )
            tally.note("uniform end: risk over the bound", risk / bound)
            tally.expect(risk >= bound - 4.0 * doubt, f"{name} {n}: {risk} {bound}")
    return tally


def projections(rng: random.Random, count: int) -> Tally:
    """Solve random conditions, and prove contradictions of all sizes.

    References:
        [EQ-INFO-PROJECT-001], [EQ-INFO-PROJECT-002], [EQ-INFO-PROJECT-003].

    """
    tally = Tally()
    for k in range(count):
        size, number = rng.randint(2, 12), rng.randint(1, 4)
        law = list(_table(rng, (size,), 2, 0.0).values())
        other = list(_table(rng, (size,), 2, 0.0).values())
        if rng.random() < 0.3:
            other = [p if rng.random() < 0.5 else 0.0 for p in other]
            other[0] += 1e-3
            other = [p / math.fsum(other) for p in other]
        features = [
            [rng.gauss(0, 10.0 ** rng.randint(-3, 4)) for _ in range(size)]
            for _ in range(number)
        ]
        if number > 2:
            features[2] = [
                a + 2.0 * b for a, b in zip(features[0], features[1], strict=True)
            ]
        means = [
            math.fsum(p * v for p, v in zip(other, f, strict=True)) for f in features
        ]
        found = information_projection(law, features, means)
        tally.expect(found.possible and found.converged, f"{k}: not solved")
        off = max(
            abs(math.fsum(p * (v - t) for p, v in zip(found.law, f, strict=True)))
            / max(max(f) - min(f), max(abs(v - t) for v in f))
            for f, t in zip(features, means, strict=True)
        )
        tally.note("error of a mean, relative to the range", off)
        tally.expect(off <= 1e-12, f"{k}: mean off by {off:.1e}")
        gap = found.divergence - found.lower
        tally.note("distance of the bounds", abs(gap))
        tally.expect(abs(gap) <= 1e-12, f"{k}: bounds {gap:.1e} apart")
    for k in range(count):
        table = _table(rng, [rng.randint(2, 4) for _ in range(3)], 2, 0.2)
        other = {key: rng.expovariate(1.0) ** 2 for key in table}
        total = math.fsum(other.values())
        groups = rng.choice(
            [((0,), (1,), (2,)), ((0, 1), (1, 2)), ((0, 1), (1, 2), (0, 2))]
        )
        sums: dict[tuple[int, ...], Table] = {g: {} for g in groups}
        for key, p in other.items():
            for g in groups:
                short = tuple(key[i] for i in g)
                sums[g][short] = sums[g].get(short, 0.0) + p / total
        fitted = fit_margins(table, sums)
        tally.expect(fitted.possible and fitted.converged, f"table {k}: not solved")
        gap = abs(fitted.divergence - fitted.lower)
        tally.note("tables: error of a sum", fitted.error)
        tally.note("tables: distance of the bounds", gap)
        tally.expect(gap <= 1e-12, f"table {k}: bounds {gap:.1e} apart")
    for k in range(count // 3):
        size, number = rng.randint(2, 12), rng.randint(1, 4)
        features = [[rng.gauss(0, 1) for _ in range(size)] for _ in range(number)]
        way = [rng.gauss(0, 1) for _ in range(number)]
        length = math.sqrt(math.fsum(a * a for a in way))
        top = max(
            range(size),
            key=lambda i: math.fsum(
                a * f[i] for a, f in zip(way, features, strict=True)
            ),
        )
        push = 10.0 ** rng.randint(-6, 0)
        means = [f[top] + push * a / length for a, f in zip(way, features, strict=True)]
        found = information_projection([1.0 / size] * size, features, means)
        proof = not found.possible and all(
            math.fsum(
                w * (f[i] - t)
                for w, f, t in zip(found.multipliers, features, means, strict=True)
            )
            < 0.0
            for i in range(size)
        )
        # The reference asks a linear program for any law with these means.
        lines = np.array([*features, [1.0] * size])
        solved = optimize.linprog(
            np.zeros(size), A_eq=lines, b_eq=[*means, 1.0], bounds=(0, None)
        )
        tally.outcomes[f"linear program: {solved.status == 2}"] += 1
        tally.expect(proof, f"contradiction {k} not proved")
    return tally
