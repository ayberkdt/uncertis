"""Cycles, life curves, cracks and inspections against independent computations.

References:
    [EQ-FATIGUE-CYCLE-001], [EQ-FATIGUE-LIFE-004], [EQ-FATIGUE-LIFE-005],
    [EQ-FATIGUE-GROWTH-002], [EQ-FATIGUE-INSPECT-001].

"""

from __future__ import annotations

import math
import random
from collections import Counter
from fractions import Fraction
from typing import Any

import mpmath
import numpy as np
from scipy import optimize, stats

from tools.groups_campaign._tally import Tally
from uncertis.engineering.fatigue import (
    Crack,
    DetectionCurve,
    GrowthLaw,
    LifeCurve,
    LoadCycle,
    count_cycles,
    fit_life_curve,
    inspection_risk,
)
from uncertis.uq.modeling import standard_normal_quantile


def _loops(turns: list[Fraction]) -> tuple[list[tuple[Fraction, ...]], list[Fraction]]:
    """Take out the smallest inner loop, again and again.

    References:
        [EQ-FATIGUE-CYCLE-001]. The definition, without any order of the work.

    """
    left, found = list(turns), []
    while True:
        inner = [
            (abs(left[i + 1] - left[i]), i)
            for i in range(1, len(left) - 2)
            if abs(left[i + 1] - left[i]) <= abs(left[i] - left[i - 1])
            and abs(left[i + 1] - left[i]) <= abs(left[i + 2] - left[i + 1])
        ]
        if not inner:
            return found, left
        _, place = min(inner)
        found.append((min(left[place : place + 2]), max(left[place : place + 2])))
        del left[place : place + 2]


def cycles(rng: random.Random, count: int) -> Tally:
    """Compare the count with nested loops, and damage with its closed form.

    References:
        [EQ-FATIGUE-CYCLE-001], [EQ-FATIGUE-LIFE-004].

    """
    tally = Tally()
    for _ in range(count):
        high = rng.choice((4, 20, 1000))
        signal = [rng.randint(0, high) for _ in range(rng.randint(2, 40))]
        turns: list[Fraction] = []
        for value in map(Fraction, signal):
            if turns and value == turns[-1]:
                continue
            if len(turns) > 1 and (value - turns[-1]) * (turns[-1] - turns[-2]) > 0:
                turns[-1] = value
            else:
                turns.append(value)
        exact, left = _loops(turns)
        found = count_cycles([float(v) for v in signal], rest="open")
        same = Counter((c.low, c.high) for c in found.cycles)
        tally.expect(
            same == Counter((float(a), float(b)) for a, b in exact), "closed cycles"
        )
        tally.expect(list(map(float, left)) == list(found.rest) or not exact, "rest")
        # A repeated signal, cut open at its highest load, closes every loop.
        if len(set(signal)) > 1:
            place = signal.index(max(signal))
            ring = [*signal[place:], *signal[:place], signal[place]]
            clean: list[Fraction] = []
            for value in map(Fraction, ring):
                if clean and value == clean[-1]:
                    continue
                if len(clean) > 1 and (value - clean[-1]) * (clean[-1] - clean[-2]) > 0:
                    clean[-1] = value
                else:
                    clean.append(value)
            exact, left = _loops(clean)
            whole = [*exact, (min(left), max(left))]
            again = count_cycles([float(v) for v in signal], rest="repeat")
            tally.expect(
                Counter((c.low, c.high) for c in again.cycles)
                == Counter((float(a), float(b)) for a, b in whole),
                "cycles of a repeated signal",
            )
    # A load with one frequency and a slowly changing size.
    numbers = np.random.default_rng(rng.randrange(2**32))
    curve = LifeCurve(2.0, 1e6, 3.5, slope_below=6.0)
    for slow in (0.02, 0.01):
        parts, waves, dense = [], 1500, 24
        for _ in range(24):
            steps = waves * dense
            keep = math.exp(-slow * 2 * math.pi / dense)
            noise = numbers.standard_normal((2, steps)) * math.sqrt(1 - keep**2)
            size = np.zeros((2, steps))
            size[:, 0] = numbers.standard_normal(2)
            for k in range(1, steps):
                size[:, k] = keep * size[:, k - 1] + noise[:, k]
            # A second pass makes the size smooth.
            window = np.hanning(dense + 1)
            window /= math.sqrt((window**2).sum())
            smooth = np.stack([np.convolve(row, window, "same") for row in size])
            smooth /= smooth.std()
            turn = 2 * math.pi * np.arange(steps) / dense
            load = smooth[0] * np.cos(turn) + smooth[1] * np.sin(turn)
            damage = curve.damage(count_cycles(load.tolist(), rest="repeat").cycles)
            parts.append(damage / curve.random_damage(float(load.std()), waves))
        mean, error = np.mean(parts), np.std(parts, ddof=1) / math.sqrt(len(parts))
        tally.note(f"narrow-band damage over closed form, width {slow}", float(mean))
        tally.note("its deviation in standard errors", float(abs(mean - 1) / error))
        tally.expect(abs(mean - 1) <= 4 * error, f"narrow band {mean:.3f}")
    return tally


def life_curves(rng: random.Random, count: int) -> Tally:
    """Compare fits with a direct maximization, and count how often a design holds.

    References:
        [EQ-FATIGUE-LIFE-005].

    """
    tally = Tally()
    numbers = np.random.default_rng(rng.randrange(2**32))

    def tests(size: int, limit: float) -> tuple[Any, Any, Any]:
        """Return loads, lives and stops of simulated tests.

        References:
            [EQ-FATIGUE-LIFE-005].

        """
        loads = np.repeat(np.linspace(1.0, 2.0, 5), size // 5)
        lives = 1e5 * loads**-5.0 * np.exp(0.5 * numbers.standard_normal(len(loads)))
        return loads, np.minimum(lives, limit), lives > limit

    for _ in range(50):
        loads, lives, early = tests(rng.choice((10, 15, 25)), rng.choice((4e4, 1e5)))
        if (~early).sum() < 4 or len(set(loads[~early])) < 2:
            continue
        x, y = np.log(loads), np.log(lives)

        def minus(v: Any, x: Any = x, y: Any = y, early: Any = early) -> float:
            """Return minus the logarithm of the likelihood.

            References:
                [EQ-FATIGUE-LIFE-005].

            """
            z = (y - v[0] + v[1] * x) / math.exp(v[2])
            parts = np.where(early, stats.norm.logsf(z), stats.norm.logpdf(z) - v[2])
            return -float(parts.sum())

        best = optimize.minimize(minus, (11.0, 5.0, -0.7), method="BFGS")
        for _ in range(4):
            best = optimize.minimize(
                minus,
                best.x,
                method="Nelder-Mead",
                options={"xatol": 1e-11, "fatol": 0},
            )
        found = fit_life_curve(loads.tolist(), lives.tolist(), early.tolist())
        mine = (
            math.log(found.curve.life(1.0)),
            found.curve.slope,
            math.log(found.curve.scatter),
        )
        gap = max(
            abs(a - b) / max(1, abs(b)) for a, b in zip(mine, best.x, strict=True)
        )
        tally.note("difference to a direct maximization", float(gap))
        tally.expect(gap <= 1e-6, f"fit {gap:.1e}")
        rise = minus(best.x) - minus(mine)
        tally.note("gain of the likelihood", float(rise))
    truth = math.log(1e5) - 5.0 * math.log(1.2) + 0.5 * standard_normal_quantile(0.1)
    for limit, name in ((math.inf, "all failed"), (6e4, "some stopped")):
        holds = tried = 0
        for _ in range(count):
            loads, lives, early = tests(15, limit)
            if (~early).sum() < 4 or len(set(loads[~early])) < 2:
                continue
            found = fit_life_curve(loads.tolist(), lives.tolist(), early.tolist())
            tried += 1
            holds += math.log(found.design(1.2, share=0.9, confidence=0.95)) <= truth
        share = holds / tried
        tally.note(f"design holds, {name}", share)
        if math.isinf(limit):
            low, high = stats.binom.interval(0.99, tried, 0.95)
            tally.expect(low <= holds <= high, f"design holds in {share:.3f}")
    return tally


def _shape(a: Any) -> Any:
    """Return a factor that rises with the size.

    References:
        [EQ-FATIGUE-GROWTH-001].

    """
    return 1.12 - 0.9 * a + 40.0 * a * a


def _slowness(
    a: Any,
    kind: int,
    c: float,
    m: float,
    change: float,
    ratio: float,
    tough: float,
    small: float,
    walker: float,
    p: float,
    q: float,
    thick: float,
    share: float,
) -> Any:
    """Return cycles per length for four laws, written again for many digits.

    References:
        [EQ-FATIGUE-GROWTH-001].

    """
    dk = change * mpmath.sqrt(mpmath.pi * a) * _shape(a)
    r = mpmath.mpf(ratio)
    if kind == 0:
        return 1 / (c * dk**m)
    if kind == 1:
        return ((1 - r) ** (1 - walker) / dk) ** m / c
    if kind == 2:
        return ((1 - r) * tough - dk) / (c * dk**m)
    cosine = mpmath.cos(mpmath.pi / 2 * share) ** (1 / mpmath.mpf(thick))
    a0 = (0.825 - 0.34 * thick + 0.05 * thick**2) * cosine
    a1 = (0.415 - 0.071 * thick) * share
    a3 = 2 * a0 + a1 - 1
    a2 = 1 - a0 - a1 - a3
    f = a0 + a1 * r
    if r >= 0:
        f = max(r, a0 + a1 * r + a2 * r**2 + a3 * r**3)
    upper = (1 - small / dk) ** p / (1 - dk / (1 - r) / tough) ** q
    return 1 / (c * ((1 - f) / (1 - r) * dk) ** m * upper)


def cracks(rng: random.Random, count: int) -> Tally:
    """Compare lives with closed forms, 30 digits, and sums over single cycles.

    References:
        [EQ-FATIGUE-GROWTH-001], [EQ-FATIGUE-GROWTH-002].

    """
    tally = Tally()
    for _ in range(count):
        c, m = math.exp(rng.uniform(-30, -22)), rng.uniform(2.1, 5.0)
        first = math.exp(rng.uniform(-9, -6))
        last, load = first * rng.uniform(1.5, 50), rng.uniform(20, 200)
        life = Crack(GrowthLaw.paris(c, m)).life(first, last, LoadCycle(0.0, load))
        power = 1 - 0.5 * m
        exact = (last**power - first**power) / (
            power * c * (load * math.sqrt(math.pi)) ** m
        )
        tally.note("closed form of Paris", abs(life / exact - 1))
        tally.expect(abs(life / exact - 1) <= 1e-10, "Paris")
    with mpmath.workdps(30):
        for k in range(count):
            c, m = math.exp(rng.uniform(-28, -24)), rng.uniform(2.1, 4.0)
            first, last = 1e-3 * rng.uniform(0.5, 2), 1e-2 * rng.uniform(1, 2)
            ratio, change = rng.uniform(-0.5, 0.7), rng.uniform(60, 120)
            tough, small = rng.uniform(150, 250), rng.uniform(0.5, 1.5)
            walker = rng.uniform(0.3, 1.0)
            p, q = rng.uniform(0.2, 1.0), rng.uniform(0.2, 1.0)
            thick, share = rng.uniform(1, 3), rng.uniform(0, 0.8)
            laws = (
                GrowthLaw.paris(c, m),
                GrowthLaw.paris(c, m, walker=walker),
                GrowthLaw.with_fracture(c, m, tough),
                GrowthLaw.with_closure(
                    c, m, threshold=small, toughness=tough, powers=(p, q),
                    constraint=thick, load_share=share,
                ),
            )  # fmt: skip

            numbers = (c, m, change, ratio, tough, small, walker, p, q, thick, share)
            exact = mpmath.quad(
                lambda a, kind=k % 4, given=numbers: _slowness(a, kind, *given),
                [first, 0.5 * (first + last), last],
            )
            high = change / (1 - ratio)
            found = Crack(laws[k % 4], _shape).life(
                first, last, LoadCycle(ratio * high, high)
            )
            gap = float(abs(found / exact - 1))
            tally.note("four laws against 30 digits", gap)
            tally.expect(gap <= 1e-8, f"law {k % 4}: {gap:.1e}")
    for k in range(10):
        block = []
        for _ in range(12):
            low = rng.uniform(-30, 60)
            block.append(LoadCycle(low, low + rng.uniform(10, 120), rng.randint(1, 5)))
        law = (
            GrowthLaw.paris(2e-11, 3.2, walker=0.5)
            if k % 2
            else GrowthLaw.with_closure(2e-11, 2.9, threshold=2.0, toughness=120.0)
        )
        crack, size, blocks = Crack(law), 1e-3, 3000
        order = [c for c in block for _ in range(int(c.count))]
        for _ in range(blocks):
            for cycle in order:
                size += crack.growth(size, (LoadCycle(cycle.low, cycle.high),))
        found = crack.grown(1e-3, blocks, block, 0.5)
        grown, summed = found - 1e-3, size - 1e-3
        gap = abs(grown / summed - 1)
        tally.note("blocks against single cycles", gap)
        tally.expect(gap <= 1e-3, f"blocks: {gap:.1e}")
    return tally


def inspections(rng: random.Random, count: int) -> Tally:
    """Compare the risk of plans with a simulation of a million parts each.

    References:
        [EQ-FATIGUE-INSPECT-001].

    """
    tally = Tally()
    numbers = np.random.default_rng(rng.randrange(2**32))
    parts = 1_000_000
    for _ in range(count):
        m, load = rng.uniform(2.4, 4.0), 100.0
        median, wide = math.exp(rng.uniform(-8.2, -7.2)), rng.uniform(0.3, 0.8)
        scatter, limit = rng.uniform(0.1, 0.5), 0.02
        speed = 10 ** (-12 + rng.uniform(0, 0.5))
        crack = Crack(GrowthLaw.paris(speed, m))
        whole = crack.life(median, limit, LoadCycle(0.0, load))
        end = whole * rng.uniform(0.5, 1.2)
        times = [end * k / 4 for k in (1, 2, 3)]
        finder = DetectionCurve(
            math.exp(rng.uniform(-6.6, -5.6)), rng.uniform(0.3, 0.8), 0.97
        )

        def size(p: float, middle: float = median, width: float = wide) -> float:
            """Return a quantile of the size at the begin.

            References:
                [EQ-FATIGUE-INSPECT-001].

            """
            return middle * math.exp(width * standard_normal_quantile(p))

        found = inspection_risk(
            crack,
            LoadCycle(0.0, load),
            size,
            limit,
            finder,
            times,
            end,
            scatter=scatter,
        )
        balance = math.fsum((*found.failures, *found.found, found.survival))
        tally.note("sum of all probabilities minus one", abs(balance - 1))
        tally.expect(abs(balance - 1) <= 1e-9, "sum of the probabilities")
        power = 1 - 0.5 * m
        rate = speed * (load * math.sqrt(math.pi)) ** m * power
        begin = median * np.exp(wide * numbers.standard_normal(parts))
        rate = rate * np.exp(scatter * numbers.standard_normal(parts))
        until = (limit**power - begin**power) / rate
        until[begin >= limit] = 0.0
        alive = np.ones(parts, bool)
        counts = []
        for time in (*times, end):
            lost = alive & (until <= time)
            counts.append(lost.sum())
            alive &= ~lost
            if time < end:
                now = np.where(alive, begin**power + rate * time, 1.0) ** (1 / power)
                chance = finder.ceiling * stats.norm.cdf(
                    np.log(now / finder.median) / finder.width
                )
                seen = alive & (numbers.random(parts) < chance)
                counts.append(seen.sum())
                alive &= ~seen
        mine = [
            v
            for pair in zip(found.failures, (*found.found, 0.0), strict=True)
            for v in pair
        ][:-1]
        for value, hits in zip(mine, counts, strict=True):
            error = math.sqrt(max(value * (1 - value), 1e-12) / parts)
            far = abs(hits / parts - value) / error
            tally.note("distance in standard errors", float(far))
            tally.expect(far <= 4.0 or value * parts < 5, f"risk {far:.1f} errors")
        tally.note("probability of a failure", found.total)
    _with_a_threshold(tally, numbers)
    return tally


def _with_a_threshold(tally: Tally, numbers: Any) -> None:
    """Compare a law with a threshold with parts that grow in small steps.

    References:
        [EQ-FATIGUE-INSPECT-001]. Runge-Kutta steps for the logarithm of the size.

    """
    law = GrowthLaw.with_closure(1e-10, 2.8, threshold=4.0, toughness=60.0)
    load, limit, parts = LoadCycle(0.0, 110.0), 0.02, 100_000
    median, wide, scatter, times, end = 5e-4, 0.5, 0.3, (1.2e5, 2.0e5), 2.8e5
    finder = DetectionCurve(2e-3, 0.5, 0.97)
    found = inspection_risk(
        Crack(law),
        load,
        lambda p: median * math.exp(wide * standard_normal_quantile(p)),
        limit,
        finder,
        times,
        end,
        scatter=scatter,
    )
    opening = law.opening(0.0)

    def speed(x: Any) -> Any:
        """Return the growth of the logarithm of the size.

        References:
            [EQ-FATIGUE-GROWTH-001].

        """
        size = np.exp(np.minimum(x, math.log(limit)))
        k = 110.0 * np.sqrt(np.pi * size)
        rise = 1e-10 * ((1 - opening) * k) ** 2.8
        rise = rise * np.sqrt(np.maximum(1 - 4.0 / k, 0.0) / (1 - k / 60.0))
        return factor * rise / size

    factor = np.exp(scatter * numbers.standard_normal(parts))
    place = math.log(median) + wide * numbers.standard_normal(parts)
    alive, counts, before = place < math.log(limit), [], 0.0
    first = int((~alive).sum())
    for time in (*times, end):
        steps = 1500
        h = (time - before) / steps
        for _ in range(steps):
            a = speed(place)
            b = speed(place + 0.5 * h * a)
            c = speed(place + 0.5 * h * b)
            place = place + h / 6 * (a + 2 * b + 2 * c + speed(place + h * c))
        lost = alive & (place >= math.log(limit))
        counts.append(int(lost.sum()) + first)
        first, before = 0, time
        alive &= ~lost
        if time < end:
            chance = 0.97 * stats.norm.cdf((place - math.log(2e-3)) / 0.5)
            seen = alive & (numbers.random(parts) < chance)
            counts.append(int(seen.sum()))
            alive &= ~seen
    mine = [found.failures[0], found.found[0], found.failures[1], found.found[1]]
    mine.append(found.failures[2])
    for value, hits in zip(mine, counts, strict=True):
        error = math.sqrt(value * (1 - value) / parts)
        far = abs(hits / parts - value) / error
        tally.note("with a threshold, distance in standard errors", float(far))
        tally.expect(far <= 4.0, f"risk with a threshold {far:.1f} errors")
