"""Cycles, life curves, growth of cracks and inspections."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.engineering.fatigue import (
    Crack,
    DetectionCurve,
    GrowthLaw,
    LifeCurve,
    LoadCycle,
    count_cycles,
    equivalent_range,
    fit_life_curve,
    inspection_risk,
    turning_points,
)
from uncertis.numerics import admath, derivative
from uncertis.uq.modeling import standard_normal_quantile


class CycleTests(unittest.TestCase):
    """Cycles in irregular loads."""

    def test_small_loops_in_a_large_one(self) -> None:
        """Loops come out from the inside."""
        signal = (0.0, 5.0, 1.0, 4.0, 2.0, 3.0, -2.0, 6.0)
        found = count_cycles(signal, rest="open")
        self.assertEqual(
            [(c.low, c.high) for c in found.cycles], [(2.0, 3.0), (1.0, 4.0)]
        )
        self.assertEqual(found.rest, (0.0, 5.0, -2.0, 6.0))
        halves = count_cycles(signal).cycles[2:]
        self.assertEqual(
            [(c.range, c.count) for c in halves], [(5.0, 0.5), (7.0, 0.5), (8.0, 0.5)]
        )

    def test_repeated_signal(self) -> None:
        """A signal that is repeated closes all of its loops, wherever it begins."""
        rng = random.Random(3)
        signal = [rng.randint(-20, 20) for _ in range(30)]
        wanted = None
        for start in range(30):
            turned = [*signal[start:], *signal[:start]]
            found = count_cycles(turned, rest="repeat").cycles
            pairs = sorted((c.low, c.high, c.count) for c in found)
            wanted = wanted or pairs
            self.assertEqual(pairs, wanted)
        ranges = [c.range for c in found]
        self.assertEqual(max(ranges), max(signal) - min(signal))

    def test_turning_points(self) -> None:
        """Flat parts and small moves are no turns."""
        self.assertEqual(turning_points((1, 1, 2, 3, 3, 3, 2, 2, 5)), (0, 3, 6, 8))
        noisy = (0.0, 3.0, 2.9, 5.0, 4.95, 0.0, 0.1, -1.0, 4.0)
        self.assertEqual(turning_points(noisy, gate=0.2), (0, 3, 7, 8))
        self.assertEqual(turning_points((2.0, 2.0)), (0,))
        self.assertEqual(turning_points(()), ())
        self.assertEqual(count_cycles((1.0, 1.0)).cycles, ())

    def test_mean_and_ratio(self) -> None:
        """The influence of the mean load by three rules."""
        cycle = LoadCycle(100.0, 300.0)
        self.assertEqual((cycle.range, cycle.mean), (200.0, 200.0))
        self.assertAlmostEqual(cycle.ratio, 1.0 / 3.0)
        self.assertAlmostEqual(equivalent_range(cycle, "goodman", 600.0), 300.0)
        self.assertAlmostEqual(equivalent_range(cycle, "gerber", 600.0), 225.0)
        self.assertAlmostEqual(
            equivalent_range(cycle, "walker"), 2.0 * math.sqrt(300.0 * 100.0)
        )
        even = LoadCycle(-100.0, 100.0)
        for rule, value in (("goodman", 500.0), ("gerber", 500.0), ("walker", 0.3)):
            self.assertAlmostEqual(equivalent_range(even, rule, value), 200.0)
        with self.assertRaises(ValueError):
            equivalent_range(cycle, "goodman", 150.0)
        with self.assertRaises(ValueError):
            LoadCycle(2.0, 1.0)


class LifeTests(unittest.TestCase):
    """Life curves and damage."""

    def test_curve(self) -> None:
        """Life, damage and shares of the parts."""
        curve = LifeCurve(100.0, 2e6, 3.0, slope_below=5.0, scatter=0.4)
        self.assertAlmostEqual(curve.life(200.0), 2.5e5)
        self.assertAlmostEqual(curve.life(50.0), 6.4e7, places=4)
        early = curve.life(200.0, 0.975)
        self.assertAlmostEqual(
            early / 2.5e5, math.exp(-0.4 * standard_normal_quantile(0.975))
        )
        load = (LoadCycle(0.0, 200.0, 1e5), LoadCycle(-25.0, 25.0, 6.4e6))
        self.assertAlmostEqual(curve.damage(load), 0.5)
        endless = LifeCurve(100.0, 2e6, 3.0, slope_below=math.inf)
        self.assertEqual(endless.life(99.0), math.inf)
        self.assertAlmostEqual(endless.damage(load), 0.4)

    def test_random_load(self) -> None:
        """Mean damage of a random load against an integral over the highs."""
        for below in (None, 5.0, math.inf):
            curve = LifeCurve(100.0, 2e6, 3.0, slope_below=below)
            count, total = 40_000, []
            for k in range(count):
                u = (k + 0.5) / count
                high = 40.0 * math.sqrt(-2.0 * math.log(u))
                total.append(1.0 / curve.life(2.0 * high))
            mean = math.fsum(total) / count
            self.assertAlmostEqual(
                curve.random_damage(40.0, 1e4) / (1e4 * mean), 1.0, delta=3e-4
            )

    def test_fit(self) -> None:
        """Without stops the fit is the line of least squares."""
        loads = [300.0, 300.0, 300.0, 400.0, 400.0, 400.0, 500.0, 500.0, 500.0]
        lives = [9.1e5, 1.4e6, 7.0e5, 2.4e5, 1.9e5, 3.3e5, 6.0e4, 9.8e4, 7.7e4]
        found = fit_life_curve(loads, lives)
        x, y = [math.log(v) for v in loads], [math.log(v) for v in lives]
        n, mx, my = 9, math.fsum(x) / 9, math.fsum(y) / 9
        sxx = math.fsum((a - mx) ** 2 for a in x)
        slope = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sxx
        rest = math.fsum(
            (b - my - slope * (a - mx)) ** 2 for a, b in zip(x, y, strict=True)
        )
        self.assertAlmostEqual(found.curve.slope, -slope, places=10)
        self.assertAlmostEqual(math.log(found.curve.cycles), my, places=10)
        self.assertAlmostEqual(found.curve.scatter, math.sqrt(rest / n), places=10)
        self.assertAlmostEqual(found.covariance[2][2], 0.5 / n, places=10)
        self.assertAlmostEqual(found.covariance[1][1], rest / n / sxx, places=10)
        self.assertTrue(found.exact)
        # The tables give 3.03 for nine readings of one law at 95 % and 95 %.
        design = math.log(found.design(math.exp(mx)))
        spread = math.sqrt(rest / (n - 2))
        self.assertTrue(3.0 < (my - design) / spread < 3.3)

    def test_stopped_tests(self) -> None:
        """Tests that were stopped raise the life and widen the design."""
        loads = [300.0] * 4 + [400.0] * 4 + [500.0] * 4
        lives = [2e6, 2e6, 1.1e6, 2e6, 2.4e5, 5e5, 3.3e5, 4e5, 6e4, 9.8e4, 7.7e4, 8e4]
        stops = [v == 2e6 for v in lives]
        with_stops = fit_life_curve(loads, lives, stops)
        without = fit_life_curve(loads, lives)
        longer = with_stops.curve.life(300.0) / without.curve.life(300.0)
        self.assertGreater(longer, 1.15)
        self.assertFalse(with_stops.exact)
        self.assertEqual(with_stops.failures, 9)
        self.assertLess(with_stops.design(300.0), 0.5 * with_stops.curve.life(300.0))
        far = fit_life_curve(
            [1.0, 1.0, 2.0, 2.0, 0.5],
            [1e6, 1.2e6, 1e5, 1.3e5, 1e12],
            [False] * 4 + [True],
        )
        self.assertTrue(math.isfinite(far.log_likelihood))
        with self.assertRaises(ValueError):
            fit_life_curve([1.0, 1.0, 1.0], [1e5, 2e5, 3e5])
        with self.assertRaises(ValueError):
            fit_life_curve([1.0, 2.0, 4.0], [1e6, 1e5, 1e4])


class CrackTests(unittest.TestCase):
    """Growth of cracks."""

    def test_closed_form(self) -> None:
        """The law of Paris for a wide sheet, with derivatives."""
        c, m, stress = 1e-11, 3.0, 100.0
        crack, load = Crack(GrowthLaw.paris(c, m)), LoadCycle(0.0, stress)

        def exact(first: float, last: float, s: float = stress) -> float:
            """Return the integral of the law."""
            speed = 0.5 * c * (s * math.sqrt(math.pi)) ** m
            return (first**-0.5 - last**-0.5) / speed

        life = crack.life(1e-3, 0.02, load)
        self.assertAlmostEqual(life / exact(1e-3, 0.02), 1.0, places=13)
        by_load = derivative(lambda v: crack.life(1e-3, 0.02, load, scale=v), 1.0)
        self.assertAlmostEqual(by_load / life, -m, places=11)
        by_size = derivative(lambda v: crack.life(v, 0.02, load), 1e-3)
        self.assertAlmostEqual(by_size * crack.growth(1e-3, (load,)), -1.0, places=11)
        grown = crack.grown(1e-3, 0.4 * life, load, 0.02)
        self.assertAlmostEqual(exact(1e-3, grown) / life, 0.4, places=11)
        self.assertEqual(crack.grown(1e-3, 1.1 * life, load, 0.02), math.inf)
        self.assertAlmostEqual(
            crack.critical(stress, 50.0, 1.0), 0.25 / math.pi, places=11
        )

    def test_laws(self) -> None:
        """Influence of the ratio, of the threshold and of the toughness."""
        plain = GrowthLaw.paris(1e-11, 3.0)
        self.assertEqual(plain.rate(20.0, 0.0), plain.rate(20.0, 0.5))
        walker = GrowthLaw.paris(1e-11, 3.0, walker=0.5)
        self.assertAlmostEqual(walker.rate(20.0, 0.75) / plain.rate(20.0), 8.0)
        forman = GrowthLaw.with_fracture(1e-9, 3.0, 60.0)
        self.assertAlmostEqual(forman.rate(20.0, 0.5), 1e-9 * 8000.0 / 10.0)
        self.assertEqual(forman.rate(30.0, 0.5), math.inf)
        closing = GrowthLaw.with_closure(1e-11, 3.0, threshold=3.0, toughness=60.0)
        self.assertEqual(closing.rate(3.0), 0.0)
        for ratio in (0.0, 0.6):
            open_part = (1.0 - closing.opening(ratio)) / (1.0 - ratio)
            shape = math.sqrt(0.85 / (1.0 - 20.0 / (1.0 - ratio) / 60.0))
            self.assertAlmostEqual(
                closing.rate(20.0, ratio) / (1e-11 * (20.0 * open_part) ** 3 * shape),
                1.0,
                places=12,
            )
        self.assertLess(closing.opening(0.0), 0.35)
        # A thick part under a small load opens at 0.33 of a load from zero.
        thick = GrowthLaw.with_closure(
            1.0, 1.0, threshold=0.0, toughness=1.0, constraint=1.0, load_share=0.8
        )
        self.assertAlmostEqual(
            thick.opening(0.0), 0.535 * math.cos(0.4 * math.pi), places=12
        )
        values = [closing.opening(0.02 * k - 0.5) for k in range(74)]
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(closing.opening(0.97), 0.97, places=3)
        with self.assertRaises(ValueError):
            plain.rate(1.0, 1.0)

    def test_blocks(self) -> None:
        """A block of loads equals the sum over its cycles."""
        law = GrowthLaw.paris(5e-11, 3.0, walker=0.6)
        crack = Crack(law, lambda a: 1.12 + 20.0 * a)
        block = (
            LoadCycle(0.0, 120.0),
            LoadCycle(40.0, 100.0, 5.0),
            LoadCycle(-90.0, -10.0),
        )
        size = 1e-3
        for _ in range(2000):
            size += crack.growth(size, block)
        self.assertAlmostEqual(
            crack.grown(1e-3, 2000, block, 0.1) / size, 1.0, places=4
        )

    def test_cracks_that_stop(self) -> None:
        """Below the threshold a crack rests."""
        law = GrowthLaw.with_closure(1e-11, 3.0, threshold=5.0, toughness=60.0)
        crack, small = Crack(law), LoadCycle(0.0, 60.0)
        self.assertEqual(crack.life(1e-3, 0.01, small), math.inf)
        self.assertAlmostEqual(crack.grown(1e-3, 1e9, small, 0.01), 1e-3, places=15)
        # A shape that falls stops a crack on its way.
        falling = Crack(law, lambda a: admath.exp(-120.0 * a))
        rest = falling.grown(3e-3, 1e12, LoadCycle(0.0, 120.0), 0.05)
        self.assertAlmostEqual(falling.intensity(120.0, rest), 5.0, places=6)

    def test_inspections(self) -> None:
        """Probabilities add up, and a simulation agrees."""
        rng = random.Random(5)
        crack, load = Crack(GrowthLaw.paris(1e-11, 3.0)), LoadCycle(0.0, 100.0)
        speed = 0.5e-11 * (100.0 * math.sqrt(math.pi)) ** 3
        finder = DetectionCurve(3e-3, 0.5, 0.95)
        times, end, limit = (6e5, 9e5), 1.2e6, 0.02

        def size(p: float) -> float:
            """Return a quantile of the size at the begin."""
            return 5e-4 * math.exp(0.6 * standard_normal_quantile(p))

        found = inspection_risk(
            crack, load, size, limit, finder, times, end, scatter=0.3
        )
        whole = math.fsum((*found.failures, *found.found, found.survival))
        self.assertAlmostEqual(whole, 1.0, places=11)
        self.assertAlmostEqual(found.total, math.fsum(found.failures), places=14)
        count, results = 40_000, [0] * 6
        for _ in range(count):
            start = size(rng.random()) ** -0.5
            rate = speed * math.exp(0.3 * rng.gauss(0.0, 1.0))
            until = (start - limit**-0.5) / rate
            for k, time in enumerate((*times, end)):
                if until <= time:
                    results[k] += 1
                    break
                now = (start - rate * time) ** -2
                if time < end and rng.random() < finder.probability(now):
                    results[3 + k] += 1
                    break
            else:
                results[5] += 1
        for value, hits in zip(
            (*found.failures, *found.found, found.survival), results, strict=True
        ):
            error = math.sqrt(value * (1.0 - value) / count)
            self.assertLess(abs(hits / count - value), 4.0 * error + 1e-9)
        # Looking earlier or not at all is worse.
        never = inspection_risk(crack, load, size, limit, finder, (), end, scatter=0.3)
        self.assertGreater(never.total, 3.0 * found.total)
        with self.assertRaises(ValueError):
            inspection_risk(
                crack, load, size, limit, finder, (9e5, 6e5), end, scatter=0.3
            )

    def test_resting_cracks_in_a_plan(self) -> None:
        """Cracks below the threshold are found or stay, but break nothing."""
        law = GrowthLaw.with_closure(1e-10, 3.0, threshold=1e3, toughness=2e3)
        finder = DetectionCurve(1e-3, 0.5, 0.9)
        found = inspection_risk(
            Crack(law),
            LoadCycle(0.0, 100.0),
            lambda p: 1e-3 * math.exp(1e-9 * standard_normal_quantile(p)),
            100.0,
            finder,
            (1e5, 2e5),
            3e5,
            scatter=0.3,
        )
        self.assertAlmostEqual(found.total, 0.0, places=12)
        self.assertAlmostEqual(found.found[0], 0.45, places=7)
        self.assertAlmostEqual(found.found[1], 0.55 * 0.45, places=7)
        self.assertAlmostEqual(found.survival, 0.55**2, places=7)


if __name__ == "__main__":
    unittest.main()
