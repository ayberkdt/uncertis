"""Information of several variables, estimates from samples, limits and projections."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Iterator, Sequence
from operator import mul

from uncertis.stats.information import (
    bhattacharyya_coefficient,
    chernoff_information,
    conditional_independence_test,
    conditional_information,
    count_entropy,
    fano_bound,
    finite_information,
    fit_margins,
    information_parts,
    information_projection,
    interval_risk_bound,
    ksg_mutual_information,
    mutual_information,
    normal_information,
    observations_needed,
    test_error_limits,
    transfer_entropy,
    two_point_bound,
)

Table = dict[tuple[object, ...], float]


def gate(rule: Callable[..., tuple[object, ...]], bits: int) -> Table:
    """Return the law of the values of a rule for independent fair bits."""
    table: Table = {}
    for state in itertools.product((0, 1), repeat=bits):
        key = rule(*state)
        table[key] = table.get(key, 0.0) + 0.5**bits
    return table


def random_table(rng: random.Random, sizes: Sequence[int], sharp: int = 1) -> Table:
    """Return a random table of probabilities."""
    table: Table = {
        key: rng.expovariate(1.0) ** sharp
        for key in itertools.product(*map(range, sizes))
    }
    total = math.fsum(table.values())
    return {key: p / total for key, p in table.items()}


def margin(table: Table, group: Sequence[int]) -> Table:
    """Return the law of some positions."""
    found: Table = {}
    for key, p in table.items():
        short = tuple(key[i] for i in group)
        found[short] = found.get(short, 0.0) + p
    return found


class SeveralVariablesTests(unittest.TestCase):
    """Entropies of groups and the balance of common and joint information."""

    def test_chain_rules(self) -> None:
        """All numbers fit together, for tables and for normal laws."""
        rng = random.Random(3)
        laws = [finite_information(random_table(rng, (2, 3, 2, 3))) for _ in range(5)]
        rows = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(4)]
        laws.append(
            normal_information(
                [
                    [sum(a * b for a, b in zip(r, s, strict=True)) for s in rows]
                    for r in rows
                ]
            )
        )
        for law in laws:
            whole = law.information(0, (1, 2, 3))
            parts = [
                law.information(0, 1),
                law.information(0, 2, given=1),
                law.information(0, 3, given=(1, 2)),
            ]
            self.assertAlmostEqual(whole, math.fsum(parts), places=12)
            chain = math.fsum(law.information(i, tuple(range(i))) for i in (1, 2, 3))
            self.assertAlmostEqual(law.total_correlation(), chain, places=12)
            self.assertAlmostEqual(law.balance((0, 1)), 0.0, places=12)
            difference = law.information(0, 1) - law.information(0, 1, given=2)
            self.assertAlmostEqual(law.balance((0, 1, 2)), difference, places=12)
            self.assertGreaterEqual(law.dual_total_correlation(), -1e-12)

    def test_two_variables(self) -> None:
        """The known function for two variables gives the same information."""
        table = {(0, 0): 0.3, (0, 1): 0.1, (1, 0): 0.2, (1, 1): 0.4}
        exact = mutual_information([[0.3, 0.1], [0.2, 0.4]], unit="bits")
        law = finite_information(table, unit="bits")
        self.assertAlmostEqual(law.information(0, 1), exact, places=14)
        law = normal_information([[2.0, 1.0], [1.0, 3.0]])
        self.assertAlmostEqual(
            law.information(0, 1), -0.5 * math.log(1 - 1 / 6), places=14
        )

    def test_signs(self) -> None:
        """Copies repeat each other, the exclusive or is joint."""
        copies = finite_information(gate(lambda x: (x, x, x), 1), unit="bits")
        joint = finite_information(gate(lambda x, y: (x ^ y, x, y), 2), unit="bits")
        self.assertAlmostEqual(copies.balance(), 1.0, places=14)
        self.assertAlmostEqual(joint.balance(), -1.0, places=14)

    def test_wrong_arguments(self) -> None:
        """Tables that hold no law are refused."""
        for table in ({}, {(0,): 0.5, (0, 1): 0.5}, {(0,): 0.7}, {(0,): -1, (1,): 2}):
            with self.assertRaises(ValueError):
                finite_information(table)
        with self.assertRaises(ValueError):
            normal_information([[1.0, 2.0], [2.0, 1.0]])
        with self.assertRaises(ValueError):
            finite_information({(0,): 1.0}).entropy(1)


class InformationPartsTests(unittest.TestCase):
    """Shared, unique and joint information about a target."""

    def test_gates(self) -> None:
        """The parts of logical gates are known."""
        half = 0.311278124459133
        cases = {
            "copy": (gate(lambda x: (x, x, x), 1), (1, 0, 0, 0)),
            "two bits": (gate(lambda x, y: ((x, y), x, y), 2), (0, 1, 1, 0)),
            "xor": (gate(lambda x, y: (x ^ y, x, y), 2), (0, 0, 0, 1)),
            "and": (gate(lambda x, y: (x & y, x, y), 2), (half, 0, 0, 0.5)),
            "or": (gate(lambda x, y: (x | y, x, y), 2), (half, 0, 0, 0.5)),
            "sum": (gate(lambda x, y: (x + y, x, y), 2), (0.5, 0, 0, 1)),
            "one source": (gate(lambda x, y: (x, x, y), 2), (0, 1, 0, 0)),
            "copy and xor": (
                gate(lambda r, x, y: ((r, x ^ y), (r, x), (r, y)), 3),
                (1, 0, 0, 1),
            ),
        }
        for name, (table, wanted) in cases.items():
            with self.subTest(gate=name):
                found = information_parts(table, unit="bits")
                parts = (found.shared, found.first, found.second, found.joint)
                self.assertLess(found.error, 1e-9)
                for part, value in zip(parts, wanted, strict=True):
                    self.assertAlmostEqual(part, value, delta=1e-9)

    def test_random_tables(self) -> None:
        """The bounds meet, the pairs are kept, and no other law has less."""
        rng = random.Random(11)
        for trial in range(20):
            sizes = [rng.randint(2, 3) for _ in range(3)]
            table = random_table(rng, sizes, rng.choice([1, 4]))
            found = information_parts(table)
            self.assertLess(found.error, 1e-9)
            law = finite_information(table)
            total = found.shared + found.first + found.second + found.joint
            self.assertAlmostEqual(total, law.information(0, (1, 2)), places=9)
            self.assertAlmostEqual(
                found.shared + found.first, law.information(0, 1), places=9
            )
            for group in ((0, 1), (0, 2)):
                old, new = margin(table, group), margin(dict(found.law), group)
                for key, p in old.items():
                    self.assertAlmostEqual(new[key], p, places=14)
            # Move weight in a square that keeps both pairs of one target.
            least = law.information(0, (1, 2)) - found.joint
            other = dict(table)
            corner = [(trial % 2, a, b) for a in (0, 1) for b in (0, 1)]
            size = 0.5 * min(table[corner[1]], table[corner[2]])
            for key, sign in zip(corner, (1, -1, -1, 1), strict=True):
                other[key] += sign * size
            value = finite_information(other).information(0, (1, 2))
            self.assertGreaterEqual(value, least - 2 * found.error)

    def test_very_rare_states(self) -> None:
        """Probabilities of any size leave the bounds together."""
        table = {(0, 0, 0): 1e-40, (0, 1, 0): 0.4, (1, 0, 0): 0.3, (1, 1, 1): 0.3}
        table[0, 0, 1] = 1e-17
        self.assertLess(information_parts(table).error, 1e-9)

    def test_wrong_arguments(self) -> None:
        """Three variables are needed."""
        with self.assertRaises(ValueError):
            information_parts({(0, 0): 1.0})


class SampleTests(unittest.TestCase):
    """Estimates from samples and from counts."""

    def test_same_as_the_estimate_for_two(self) -> None:
        """Without a condition it is the known estimate of scaled data."""
        rng = random.Random(4)
        x = [rng.gauss(0, 1) for _ in range(120)]
        y = [0.6 * a + 0.8 * rng.gauss(0, 1) for a in x]

        def scaled(values: list[float]) -> list[float]:
            """Return the values in units of their standard deviation."""
            mean = math.fsum(values) / len(values)
            size = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values))
            return [v / size for v in values]

        exact = ksg_mutual_information(scaled(x), scaled(y), k=4)
        self.assertAlmostEqual(conditional_information(x, y, k=4), exact, places=12)

    def test_common_cause(self) -> None:
        """Two readings of one quantity are independent when it is known."""
        rng = random.Random(7)
        z = [rng.gauss(0, 1) for _ in range(300)]
        x = [v + rng.gauss(0, 0.5) for v in z]
        y = [v + rng.gauss(0, 0.5) for v in z]
        alone = -0.5 * math.log(1 - (1 / 1.25) ** 2)
        self.assertAlmostEqual(conditional_information(x, y), alone, delta=0.15)
        self.assertAlmostEqual(conditional_information(x, y, z), 0.0, delta=0.08)
        known = conditional_independence_test(x, y, z, permutations=39, seed=1)
        plain = conditional_independence_test(x, y, permutations=39, seed=1)
        self.assertGreater(known.p_value, 0.05)
        self.assertEqual(plain.p_value, 1 / 40)
        self.assertGreater(plain.information, plain.level + 0.3)

    def test_size_of_the_test(self) -> None:
        """Independent samples give small shares as often as they should."""
        rng = random.Random(2)
        small = 0
        for trial in range(100):
            x = [rng.random() for _ in range(25)]
            y = [rng.random() for _ in range(25)]
            result = conditional_independence_test(x, y, permutations=19, seed=trial)
            small += result.p_value <= 0.2
        self.assertTrue(8 <= small <= 34, small)

    def test_direction_of_transfer(self) -> None:
        """The series that drives the other one is found."""
        rng = random.Random(9)
        a, b = [0.0], [0.0]
        for _ in range(500):
            b.append(0.5 * b[-1] + 0.6 * a[-1] + rng.gauss(0, 1))
            a.append(0.4 * a[-1] + rng.gauss(0, 1))
        forward, backward = transfer_entropy(a, b), transfer_entropy(b, a)
        self.assertGreater(forward.information, 0.1)
        self.assertLess(abs(backward.information), 0.06)
        self.assertTrue(math.isnan(forward.p_value))
        late = transfer_entropy(a, b, lag=2, history=2, source_history=2)
        self.assertLess(late.information, forward.information)

    def test_mean_of_the_estimate_from_counts(self) -> None:
        """The mean over all samples has the error that the formula names."""
        law, n = (0.5, 0.3, 0.2), 7
        exact = -sum(p * math.log(p) for p in law)
        mean = plain = 0.0
        for counts in compositions(n, 3):
            weight = math.factorial(n) * math.prod(
                p**c / math.factorial(c) for p, c in zip(law, counts, strict=True)
            )
            result = count_entropy(counts, classes=10**6)
            mean += weight * result.value
            plain += weight * result.plug_in
            self.assertTrue(result.lower <= result.plug_in <= result.upper)
        missing = sum(sum(p * (1 - p) ** v for p in law) / v for v in range(n, 400))
        self.assertAlmostEqual(mean, exact - missing, places=12)
        self.assertGreater(exact - plain, 5 * missing)

    def test_limits_from_counts(self) -> None:
        """The limits contain the entropy in nearly all samples."""
        rng = random.Random(1)
        weights = [1 / (i + 1) for i in range(12)]
        law = [w / sum(weights) for w in weights]
        exact = -sum(p * math.log(p) for p in law)
        for _ in range(50):
            draws = rng.choices(range(12), law, k=200)
            result = count_entropy([draws.count(i) for i in range(12)])
            self.assertTrue(result.lower <= exact <= result.upper)
        self.assertLessEqual(result.upper, math.log(12))

    def test_wrong_arguments(self) -> None:
        """Series of different length, equal points and empty counts are refused."""
        with self.assertRaises(ValueError):
            conditional_information([1.0, 2.0, 3.0], [1.0, 2.0], k=1)
        with self.assertRaises(ValueError):
            conditional_information([1.0] * 9, [2.0] * 9, k=2)
        with self.assertRaises(ValueError):
            transfer_entropy([1.0, 2.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            transfer_entropy([1.0] * 20, [2.0] * 20, permutations=9)
        with self.assertRaises(ValueError):
            count_entropy([0, 0])
        with self.assertRaises(ValueError):
            count_entropy([1, 2, 3], classes=2)


def compositions(total: int, parts: int) -> Iterator[tuple[int, ...]]:
    """Yield all counts with a given sum."""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, parts - 1):
            yield (first, *rest)


class LimitTests(unittest.TestCase):
    """What no test and no estimator can do better."""

    def test_exact_errors(self) -> None:
        """The error of the best test, by enumeration, lies between the bounds."""
        rng = random.Random(5)
        for _ in range(40):
            size, n = rng.randint(2, 3), rng.randint(1, 8)
            p = [v / 1 for v in random_table(rng, (size,), 2).values()]
            q = [v / 1 for v in random_table(rng, (size,), 2).values()]
            prior = rng.choice([0.5, 0.2])
            exact = 0.0
            for counts in compositions(n, size):
                many = math.factorial(n)
                a, b = prior, 1 - prior
                for x, y, c in zip(p, q, counts, strict=True):
                    many //= math.factorial(c)
                    a, b = a * x**c, b * y**c
                exact += many * min(a, b)
            overlap = bhattacharyya_coefficient(p, q)
            wide = test_error_limits(overlap, n, prior=prior)
            near = test_error_limits(
                overlap, n, prior=prior, chernoff=chernoff_information(p, q)
            )
            self.assertLessEqual(wide.lower, exact * (1 + 1e-12))
            self.assertLessEqual(exact, near.upper * (1 + 1e-12))
            self.assertLessEqual(near.upper, wide.upper * (1 + 1e-15))

    def test_rate_of_chernoff(self) -> None:
        """Symmetric laws have their best exponent in the middle."""
        rate, s = chernoff_information([0.9, 0.1], [0.1, 0.9])
        self.assertAlmostEqual(rate, -math.log(0.6), places=14)
        self.assertAlmostEqual(s, 0.5, places=12)
        self.assertEqual(chernoff_information([1, 0], [0, 1])[0], math.inf)
        self.assertAlmostEqual(chernoff_information([0.5, 0.5], [0.5, 0.5])[0], 0.0)
        # A state that only one law has: the best exponent lies at the end.
        rate, s = chernoff_information([0.5, 0.5, 0.0], [0.25, 0.25, 0.5])
        self.assertAlmostEqual(rate, math.log(2), places=12)

    def test_numbers_of_observations(self) -> None:
        """Fewer observations miss the error, more reach it."""
        need, enough = observations_needed(0.95, 0.01)
        self.assertLess(need, enough)
        self.assertGreater(test_error_limits(0.95, need - 1).lower, 0.01)
        self.assertLessEqual(test_error_limits(0.95, need).lower, 0.01)
        self.assertLessEqual(test_error_limits(0.95, enough).upper, 0.01)
        self.assertGreater(test_error_limits(0.95, enough - 1).upper, 0.01)
        self.assertEqual(observations_needed(0.95, 0.3, prior=0.2), (0, 0))
        with self.assertRaises(ValueError):
            observations_needed(1.0, 0.1)

    def test_many_hypotheses(self) -> None:
        """The inequality holds with equality for a symmetric channel."""
        m, e = 5, 0.2
        doubt = -e * math.log(e) - (1 - e) * math.log(1 - e) + e * math.log(m - 1)
        self.assertAlmostEqual(fano_bound(math.log(m) - doubt, m), e, places=9)
        self.assertEqual(fano_bound(3.0, 5), 0.0)
        self.assertAlmostEqual(fano_bound(0.0, 5), 0.8, places=6)

    def test_mean_of_a_normal_law(self) -> None:
        """The bound of two laws is the known part of the exact error."""
        found = two_point_bound(lambda h: math.exp(-h * h / 8), 25, largest=10.0)
        self.assertAlmostEqual(found.risk, 1 / (25 * math.e), places=12)
        self.assertAlmostEqual(found.step, 0.4, places=4)
        self.assertAlmostEqual(found.error, math.sqrt(found.risk), places=15)
        wide = interval_risk_bound(1.0, -50, 50, 25)
        self.assertAlmostEqual(wide.risk, 1 / (25 + (math.pi / 50) ** 2), places=15)

    def test_end_of_a_uniform_law(self) -> None:
        """The largest reading obeys the bound, although it is better than usual."""
        n = 20
        found = two_point_bound(lambda h: 1 / math.sqrt(1 + h), n, largest=1.0)
        # The best multiple of the largest reading has the risk (t^2) / (n + 1)^2.
        self.assertLess(found.risk, 1 / (n + 1) ** 2)
        self.assertGreater(found.risk, 0.1 / n**2)

    def test_share_over_an_interval(self) -> None:
        """No estimator of a share beats the bound over the interval."""
        n, low, high = 40, 0.2, 0.8
        found = interval_risk_bound(lambda p: 1 / (p * (1 - p)), low, high, n)
        for estimate in (
            lambda k: k / n,
            lambda k: (k + 1) / (n + 2),
            lambda k: min(max(k / n, low), high),
            lambda k: 0.5,
        ):
            worst = 0.0
            for i in range(61):
                p = low + (high - low) * i / 60
                worst = max(
                    worst,
                    math.fsum(
                        math.comb(n, k)
                        * p**k
                        * (1 - p) ** (n - k)
                        * (estimate(k) - p) ** 2
                        for k in range(n + 1)
                    ),
                )
            self.assertGreaterEqual(worst, found.risk)
        self.assertGreater(found.risk, 0.5 * 0.25 / n)

    def test_wrong_arguments(self) -> None:
        """Numbers outside their range are refused."""
        with self.assertRaises(ValueError):
            test_error_limits(1.5)
        with self.assertRaises(ValueError):
            two_point_bound(lambda h: 2.0, 5, largest=1.0)
        with self.assertRaises(ValueError):
            interval_risk_bound(1.0, 1.0, 1.0, 5)
        with self.assertRaises(ValueError):
            fano_bound(-0.1, 4)


class ProjectionTests(unittest.TestCase):
    """The nearest law with given means or sums."""

    def test_die(self) -> None:
        """A loaded die with a known mean has geometric probabilities."""
        found = information_projection([1 / 6] * 6, [list(range(1, 7))], [4.5])
        self.assertTrue(found.converged)
        ratios = [b / a for a, b in itertools.pairwise(found.law)]
        for ratio in ratios:
            self.assertAlmostEqual(ratio, math.exp(found.multipliers[0]), places=10)
        mean = math.fsum((i + 1) * p for i, p in enumerate(found.law))
        self.assertAlmostEqual(mean, 4.5, places=11)
        self.assertAlmostEqual(found.divergence, found.lower, places=12)

    def test_random_conditions(self) -> None:
        """Bounds meet for conditions of any scale, also dependent ones."""
        rng = random.Random(8)
        for trial in range(60):
            size = rng.randint(2, 9)
            law = list(random_table(rng, (size,), 2).values())
            other = list(random_table(rng, (size,), 2).values())
            if trial % 3 == 0:
                other = [p if i % 2 else 0.0 for i, p in enumerate(other)]
                other = [p / sum(other) for p in other]
            scale = 10.0 ** rng.randint(-3, 4)
            features = [[rng.gauss(0, scale) for _ in law] for _ in range(2)]
            features.append(
                [a + 2 * b for a, b in zip(features[0], features[1], strict=True)]
            )
            means = [
                math.fsum(p * v for p, v in zip(other, f, strict=True))
                for f in features
            ]
            found = information_projection(law, features, means)
            self.assertTrue(found.possible and found.converged)
            self.assertLessEqual(found.divergence - found.lower, 1e-11)
            distance = math.fsum(
                p * math.log(p / q) for p, q in zip(other, law, strict=True) if p > 0
            )
            self.assertGreaterEqual(distance, found.lower - 1e-12)

    def test_condition_at_the_edge(self) -> None:
        """If a mean can only just be reached, states vanish."""
        found = information_projection([0.2, 0.3, 0.5], [[1, 2, 2]], [2])
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.law[0], 0.0, places=11)
        self.assertAlmostEqual(found.law[1], 0.375, places=11)
        self.assertAlmostEqual(found.divergence, -math.log(0.8), places=11)

    def test_tiny_probabilities(self) -> None:
        """A known law with a tiny probability is no contradiction, and bounds hold."""
        problems = [
            # The conditions can only just be fulfilled, up to rounding errors.
            (
                [1.0999879001330986e-05, 0.9999890001209987],
                [[0.019, -5.25e-06], [17200.0, -0.032], [1.72e-05, -531000.0]],
                [1.0 - 3.186651407523381e-09, 3.186651407523381e-09],
            ),
            # A state seems to vanish and has the probability 2e-11.
            (
                [0.7724284029817935, 0.005136199212582689, 0.01558846453624318]
                + [0.20684693326938067],
                [[-221.0, 90.0, -0.0107, 94.8], [5.35e-06, -1.09e-06, 1.22, -0.00102]],
                [0.20010363140838167, 2.0267227327984978e-11, 0.0, 0.799896368571351],
            ),
        ]
        rng = random.Random(9)
        for _ in range(100):
            size, count = rng.randint(2, 7), rng.randint(1, 4)
            law, other = (
                [10.0 ** rng.uniform(-12, 0) for _ in range(size)] for _ in range(2)
            )
            other = [p * (rng.random() < 0.7) for p in other]
            other[0] += 1e-3
            features = [
                [rng.gauss(0, 1) * 10.0 ** rng.uniform(-6, 6) for _ in law]
                for _ in range(count)
            ]
            problems.append(
                (
                    [p / math.fsum(law) for p in law],
                    features,
                    [p / math.fsum(other) for p in other],
                )
            )
        for law, features, other in problems:
            means = [math.fsum(map(mul, f, other)) for f in features]
            found = information_projection(law, features, means)
            self.assertTrue(found.possible)
            self.assertLessEqual(found.lower, found.divergence)
            distance = math.fsum(
                p * math.log(p / q) for p, q in zip(other, law, strict=True) if p
            )
            # The means are rounded; large multipliers magnify this.
            slack = 1e-15 * math.fsum(
                abs(w) * max(map(abs, f))
                for w, f in zip(found.multipliers, features, strict=True)
            )
            self.assertLessEqual(found.lower, distance + 1e-10 + slack)

    def test_contradictions(self) -> None:
        """If no law exists, a combination of the conditions proves it."""
        rng = random.Random(3)
        for _ in range(20):
            size = rng.randint(2, 8)
            features = [[rng.gauss(0, 1) for _ in range(size)] for _ in range(2)]
            top = max(range(size), key=lambda i: features[0][i])
            means = [features[0][top] + 10.0 ** rng.randint(-6, 0), features[1][top]]
            found = information_projection([1 / size] * size, features, means)
            self.assertFalse(found.possible)
            for state in range(size):
                gain = math.fsum(
                    w * (f[state] - t)
                    for w, f, t in zip(found.multipliers, features, means, strict=True)
                )
                self.assertLess(gain, 0.0)

    def test_tables(self) -> None:
        """Tables get the wanted sums and keep their interactions."""
        rng = random.Random(6)
        for _ in range(15):
            table, other = (random_table(rng, (2, 3, 2)) for _ in range(2))
            groups = [(0, 1), (1, 2)]
            sums = {g: margin(other, g) for g in groups}
            found = fit_margins(table, sums)
            self.assertTrue(found.possible and found.converged)
            for g in groups:
                fitted = margin(dict(found.table), g)
                for key, p in sums[g].items():
                    self.assertAlmostEqual(fitted[key], p, places=11)
            self.assertLessEqual(found.divergence - found.lower, 1e-11)
            for y in range(3):

                def odds(t: Table, y: int = y) -> float:
                    """Return the ratio of odds that no sum fixes."""
                    return t[0, y, 0] * t[1, y, 1] / (t[0, y, 1] * t[1, y, 0])

                self.assertAlmostEqual(odds(dict(found.table)) / odds(table), 1.0)

    def test_impossible_tables(self) -> None:
        """Sums that contradict the impossible entries are found."""
        table = {(0, 0): 0.4, (0, 1): 0.3, (1, 1): 0.3}
        half = {(0,): 0.5, (1,): 0.5}
        found = fit_margins(table, {(0,): {(0,): 0.3, (1,): 0.7}, (1,): half})
        self.assertFalse(found.possible)
        mean = sum(
            0.5 * found.factors[(1,)][(i,)] + (0.3, 0.7)[i] * found.factors[(0,)][(i,)]
            for i in range(2)
        )
        top = max(
            found.factors[(0,)][(a,)] + found.factors[(1,)][(b,)] for a, b in table
        )
        self.assertGreater(mean, top)
        edge = fit_margins(table, {(0,): half, (1,): half})
        self.assertTrue(edge.possible and edge.converged)
        self.assertAlmostEqual(edge.table[0, 0], 0.5, places=11)
        missing = fit_margins(table, {(0,): {(0,): 0.5, (2,): 0.5}})
        self.assertFalse(missing.possible)

    def test_wrong_arguments(self) -> None:
        """Conditions that do not fit are refused."""
        with self.assertRaises(ValueError):
            information_projection([0.5, 0.5], [[1.0]], [1.0])
        with self.assertRaises(ValueError):
            fit_margins({(0, 0): 1.0}, {(2,): {(0,): 1.0}})
        with self.assertRaises(ValueError):
            fit_margins({(0, 0): 1.0}, {(0,): {(0,): 0.4}})


if __name__ == "__main__":
    unittest.main()
