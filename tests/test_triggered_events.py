"""Events that trigger events: likelihood, fit, forecasts and random records."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.stats.processes import TriggeredEvents, fit_triggered_events
from uncertis.stats.processes.triggered_events import _best_row

TWO = TriggeredEvents((0.3, 0.1), ((0.3, 0.5), (0.2, 0.1)), (1.0, 3.0))


class TriggeredEventsTests(unittest.TestCase):
    """The process, its likelihood and its fit."""

    def test_double_sum(self) -> None:
        """The likelihood equals its definition as a double sum."""
        times, kinds = TWO.sample(60.0, seed=1)
        terms = []
        for n, (time, kind) in enumerate(zip(times, kinds, strict=True)):
            decay = TWO.decays[kind]
            rise = math.fsum(
                TWO.followers[kind][k] * decay * math.exp(-decay * (time - t))
                for t, k in zip(times[:n], kinds[:n], strict=True)
            )
            terms.append(math.log(TWO.rates[kind] + rise))
        for i in range(2):
            terms.append(-60.0 * TWO.rates[i])
            terms += [
                -TWO.followers[i][k] * (1.0 - math.exp(-TWO.decays[i] * (60.0 - t)))
                for t, k in zip(times, kinds, strict=True)
            ]
        found = TWO.log_likelihood(times, kinds, end=60.0)
        self.assertAlmostEqual(found, math.fsum(terms), places=11)
        silent = TriggeredEvents((0.0, 1.0), ((0.0, 0.0), (0.0, 0.0)), (1.0, 1.0))
        self.assertEqual(silent.log_likelihood((1.0,), (0,), end=2.0), -math.inf)

    def test_clock(self) -> None:
        """Gaps on the clock of the model are integrals of the rate."""
        times, kinds = TWO.sample(20.0, seed=2)
        gaps = TWO.rescaled_gaps(times, kinds, end=20.0)
        self.assertEqual([len(g) for g in gaps], [kinds.count(0), kinds.count(1)])
        for i in range(2):
            last = max(t for t, k in zip(times, kinds, strict=True) if k == i)
            # Integrate the rate piece by piece between the events.
            whole, marks = 0.0, [0.0, *(t for t in times if t < last), last]
            for a, b in zip(marks, marks[1:], strict=False):
                count = sum(t <= a for t in times) if a > 0.0 else 0
                level = TWO.intensities(
                    times[:count], kinds[:count], at=max(a, 1e-300)
                )[i]
                rate, decay = TWO.rates[i], TWO.decays[i]
                whole += rate * (b - a)
                whole -= (level - rate) * math.expm1(-decay * (b - a)) / decay
            self.assertAlmostEqual(math.fsum(gaps[i]), whole, places=10)

    def test_forecasts(self) -> None:
        """Expected numbers and silence agree with random records."""
        draws = [TWO.sample(3.0, seed=k) for k in range(4000)]
        whole = TWO.expected_events((), end=1e-9, horizon=3.0)
        for kind in range(2):
            numbers = [kinds.count(kind) for _, kinds in draws]
            mean = math.fsum(numbers) / 4000
            spread = math.fsum((n - mean) ** 2 for n in numbers) / 3999
            self.assertAlmostEqual(
                mean, whole[kind], delta=4.0 * math.sqrt(spread / 4000)
            )
        calm = TWO.no_event((), end=1e-9, horizon=3.0)
        self.assertAlmostEqual(calm, math.exp(-1.2), places=12)
        self.assertAlmostEqual(
            sum(not t for t, _ in draws) / 4000, calm, delta=4.0 * 0.0073
        )
        # An event raises the danger, and far away the rates are those of the long run.
        after = TWO.no_event((1.0,), (1,), end=1.0, horizon=3.0)
        self.assertLess(after, calm)
        far = TWO.expected_events((), end=1e-9, horizon=1000.0)
        near = TWO.expected_events((), end=1e-9, horizon=999.0)
        for a, b, rate in zip(far, near, TWO.mean_rates(), strict=True):
            self.assertAlmostEqual(a - b, rate, places=9)

    def test_growth(self) -> None:
        """The growth decides whether there are rates in the long run."""
        self.assertAlmostEqual(
            TWO.growth(), 0.5 * (0.4 + math.sqrt(0.2**2 + 4 * 0.1)), places=12
        )
        wild = TriggeredEvents((1.0,), ((1.5,),), (1.0,))
        self.assertAlmostEqual(wild.growth(), 1.5)
        with self.assertRaises(ValueError):
            wild.mean_rates()
        with self.assertRaises(ArithmeticError):
            wild.sample(100.0, seed=1, most=1000)

    def test_fit(self) -> None:
        """No other parameters have a larger likelihood, and the truth is near."""
        truth = TriggeredEvents((0.5,), ((0.5,),), (2.0,))
        times, _ = truth.sample(300.0, seed=3)
        fit = fit_triggered_events(times, end=300.0)
        model, best = fit.model, fit.log_likelihood
        self.assertAlmostEqual(best, model.log_likelihood(times, end=300.0), places=9)
        self.assertEqual(fit.open_decays, ())
        self.assertGreater(best, truth.log_likelihood(times, end=300.0))
        self.assertLess(fit.gaps[0], 1e-6)
        rng = random.Random(4)
        for _ in range(200):
            size = 10.0 ** rng.uniform(-4, 0)
            other = TriggeredEvents(
                (model.rates[0] * math.exp(size * rng.gauss(0, 1)),),
                ((model.followers[0][0] * math.exp(size * rng.gauss(0, 1)),),),
                (model.decays[0] * math.exp(size * rng.gauss(0, 1)),),
            )
            self.assertLess(other.log_likelihood(times, end=300.0), best)
        for k, value in enumerate((0.5, 0.5, 2.0)):
            low, high = fit.interval(0, k, 0.999)
            self.assertLess(low, value)
            self.assertLess(value, high)

    def test_proved_gap(self) -> None:
        """A search that stops early says truly how much is missing at most."""
        rng = random.Random(8)
        for _ in range(30):
            rows = [(1.0, rng.random() ** 3, 5.0 * rng.random()) for _ in range(20)]
            prices = (rng.uniform(1, 40), rng.uniform(1, 20), rng.uniform(1, 90))
            best, x, gap = _best_row(rows, prices, None, 1e-12)
            self.assertLessEqual(gap, 2e-11)
            self.assertGreaterEqual(min(x), 0.0)
            for tolerance in (0.3, 0.01):
                early, _, missing = _best_row(rows, prices, None, tolerance)
                self.assertLessEqual(missing, tolerance * 20)
                self.assertLessEqual(best, early + missing + 1e-9)
            for _ in range(20):
                y = [v * math.exp(0.1 * rng.gauss(0, 1)) for v in x]
                value = math.fsum(
                    math.log(sum(a * b for a, b in zip(y, row, strict=True)))
                    for row in rows
                ) - sum(a * b for a, b in zip(y, prices, strict=True))
                self.assertLessEqual(value, best + 1e-9)

    def test_record_that_determines_no_delay(self) -> None:
        """The fit names a kind whose best delay is longer than the record."""
        times = [0.127, 0.724, 0.9445]
        fit = fit_triggered_events(times, (0, 1, 1), end=1.0)
        self.assertEqual(fit.open_decays, (1,))
        slow = TriggeredEvents(
            fit.model.rates,
            tuple(tuple(20.0 * v for v in row) for row in fit.model.followers),
            (fit.model.decays[0], fit.model.decays[1] / 20.0),
        )
        self.assertGreater(
            slow.log_likelihood(times, (0, 1, 1), end=1.0), fit.log_likelihood
        )

    def test_standard_errors(self) -> None:
        """Standard errors come from the curvature of the likelihood."""
        times, _ = TriggeredEvents((0.5,), ((0.5,),), (2.0,)).sample(300.0, seed=5)
        fit = fit_triggered_events(times, end=300.0)
        at = [fit.model.rates[0], fit.model.followers[0][0], fit.model.decays[0]]

        def value(moves: dict[int, float]) -> float:
            """Return the likelihood after some moves."""
            x = [v + moves.get(k, 0.0) for k, v in enumerate(at)]
            model = TriggeredEvents((x[0],), ((x[1],),), (x[2],))
            return model.log_likelihood(times, end=300.0)

        step = [1e-3 * v for v in at]
        table = [[0.0] * 3 for _ in range(3)]
        for a in range(3):
            for b in range(3):
                total = 0.0
                for s in (1, -1):
                    for t in (1, -1):
                        moves = {a: s * step[a]}
                        moves[b] = moves.get(b, 0.0) + t * step[b]
                        total += s * t * value(moves)
                table[a][b] = -total / (4 * step[a] * step[b])
        (a, b, c), (_, d, e), (_, _, f) = table
        det = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
        spread = [(d * f - e * e) / det, (a * f - c * c) / det, (a * d - b * b) / det]
        for found, exact in zip(fit.deviations[0], spread, strict=True):
            self.assertAlmostEqual(found / math.sqrt(exact), 1.0, places=4)

    def test_two_kinds(self) -> None:
        """A kind that never triggers another one is found with zero followers."""
        truth = TriggeredEvents((0.05, 0.02), ((0.3, 0.0), (0.5, 0.1)), (0.5, 1.0))
        times, kinds = truth.sample(1500.0, seed=6)
        fit = fit_triggered_events(times, kinds, end=1500.0)
        self.assertEqual(fit.model.followers[0][1], 0.0)
        self.assertTrue(math.isnan(fit.deviations[0][2]))
        with self.assertRaises(ValueError):
            fit.interval(0, 2)
        self.assertAlmostEqual(fit.model.followers[1][0], 0.5, delta=0.25)
        # Zero is the best value: a small number of followers lowers the likelihood.
        first, second = fit.model.followers
        other = TriggeredEvents(
            fit.model.rates, ((first[0], 1e-3), second), fit.model.decays
        )
        self.assertLess(
            other.log_likelihood(times, kinds, end=1500.0), fit.log_likelihood
        )
        held = fit_triggered_events(times, kinds, end=1500.0, decays=(0.5, 1.0))
        self.assertEqual(held.model.decays, (0.5, 1.0))
        self.assertLessEqual(held.log_likelihood, fit.log_likelihood)

    def test_no_followers(self) -> None:
        """Events at equal gaps do not follow from each other."""
        times = [float(k) + 0.5 for k in range(40)]
        fit = fit_triggered_events(times, end=40.0)
        self.assertEqual(fit.model.followers, ((0.0,),))
        self.assertAlmostEqual(fit.model.rates[0], 1.0, places=9)
        single = fit_triggered_events([3.0], end=10.0)
        self.assertAlmostEqual(single.model.rates[0], 0.1, places=9)

    def test_wrong_input(self) -> None:
        """Wrong records and parameters are refused."""
        for wrong in (
            lambda: TriggeredEvents((), (), ()),
            lambda: TriggeredEvents((1.0,), ((-0.1,),), (1.0,)),
            lambda: TriggeredEvents((1.0,), ((0.1, 0.2),), (1.0,)),
            lambda: TriggeredEvents((1.0,), ((0.1,),), (0.0,)),
            lambda: TWO.log_likelihood((2.0, 1.0), (0, 0), end=3.0),
            lambda: TWO.log_likelihood((2.0,), (0,), end=1.0),
            lambda: TWO.log_likelihood((2.0,), (2,), end=3.0),
            lambda: TWO.log_likelihood((2.0,), (0, 1), end=3.0),
            lambda: fit_triggered_events((), end=1.0),
            lambda: fit_triggered_events((1.0, 2.0), (0, 2), end=3.0),
            lambda: fit_triggered_events((1.0, 1.0), end=3.0),
            lambda: fit_triggered_events((1.0, 2.0), end=3.0, decays=(1.0, 2.0)),
        ):
            with self.assertRaises(ValueError):
                wrong()


if __name__ == "__main__":
    unittest.main()
