"""Missing and infinite numbers in information theory, geometry and the new core parts.

Every call is made once with good numbers. Then one number after the other is replaced,
and the call must refuse. The cases below answered, or did not end, when
``tools/missing_number_screen.py`` tried them.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import math
import random
import unittest
from typing import Any

from test_wrong_numbers import Trial, Trials, places, replaced

from uncertis.engineering import fatigue
from uncertis.numerics import admath, consistent_start, geometry, optimize, surfaces
from uncertis.stats import information, processes

RNG = random.Random(1)
SERIES = [RNG.gauss(0.0, 1.0) for _ in range(40)]
OTHER = [RNG.gauss(0.0, 1.0) for _ in range(40)]
EDGE = fatigue.Crack(fatigue.GrowthLaw.paris(1e-11, 3.0), lambda size: 1.12)
LOAD = fatigue.LoadCycle(0.0, 120.0)
FINDER = fatigue.DetectionCurve(0.002, 0.4)
BALL = surfaces.TriangleSurface.sphere(1)
HELIX = geometry.Curve(lambda t: (admath.cos(t), admath.sin(t), 0.5 * t), 3)
MODEL = processes.HiddenMarkovModel(
    (0.5, 0.5),
    ((0.9, 0.1), (0.2, 0.8)),
    processes.TableReadings(((0.8, 0.2), (0.1, 0.9))),
)
PAIR = processes.TriggeredEvents((0.5,), ((0.4,),), (2.0,))
TIMES = [0.3, 1.1, 1.4, 3.0, 4.2]


def _risk(limit: float, end: float, scatter: float, plan: list[float]) -> Any:
    """Return the risk of a crack between inspections."""
    return fatigue.inspection_risk(
        EDGE,
        LOAD,
        lambda share: 2e-4 * math.exp(share - 0.5),
        limit,
        FINDER,
        plan,
        end,
        scatter=scatter,
    )


#: Neither missing nor infinite numbers make sense here.
FINITE: Trials = {
    "inspection_risk": Trial(_risk, (0.02, 2e5, 0.2, [1e5])),
    "consistent_start": Trial(
        lambda t, y: consistent_start(
            lambda t, y: (y[0], y[1] - 1.0), y, (0.0, 0.0), time=t
        ),
        (0.0, [0.5, 0.5]),
    ),
    "quiet_frame": Trial(
        lambda a, b, e: HELIX.quiet_frame(a, b, tolerance=e), (0.0, 1.0, 1e-8)
    ),
    "surface_spectrum": Trial(
        lambda e: surfaces.surface_spectrum(BALL, 2, tolerance=e), (1e-8,)
    ),
    "transfer_entropy": Trial(
        lambda a, b: information.transfer_entropy(a, b), (SERIES, OTHER)
    ),
    "test_error_limits": Trial(
        lambda a, c: information.test_error_limits(a, 5, chernoff=c), (0.9, [0.1, 0.5])
    ),
    "observations_needed": Trial(
        lambda a, e, p: information.observations_needed(a, e, prior=p), (0.9, 0.05, 0.5)
    ),
    "evolve": Trial(
        lambda x, w, b, e: optimize.evolve(
            lambda x: x[0] ** 2 + x[1] ** 2,
            x,
            w,
            bounds=b,
            tolerance=e,
            max_evaluations=60,
            seed=1,
        ),
        ([0.5, 0.5], 0.3, [[-1.0, 1.0], [-1.0, 1.0]], 1e-9),
    ),
    "minimize_goals": Trial(
        lambda b, s: optimize.minimize_goals(
            lambda x: (x[0], 1.0 - x[0]), b, start=s, designs=4, evaluations=8, seed=1
        ),
        ([[0.0, 1.0]], [[0.5]]),
    ),
    "dominated_volume": Trial(
        lambda r: optimize.dominated_volume([(0.2, 0.7), (0.6, 0.1)], r), ([1.0, 1.0],)
    ),
    "fit_hidden_markov": Trial(
        lambda e: processes.fit_hidden_markov(
            [[0, 1, 1, 0, 0, 1]], MODEL, starts=1, tolerance=e, seed=1
        ),
        (1e-6,),
    ),
    "TriggeredEvents.sample": Trial(
        lambda end, most: PAIR.sample(end, seed=1, most=most), (5.0, 1000)
    ),
    "fit_triggered_events": Trial(
        lambda t, end, b: processes.fit_triggered_events(t, end=end, decays=b),
        (TIMES, 5.0, [2.0]),
    ),
    "TriggeredEvents": Trial(
        lambda m, a, b: processes.TriggeredEvents(m, a, b), ([0.5], [[0.4]], [2.0])
    ),
}

#: Infinity has a meaning here: a limit that is never reached or a goal that is not met.
NOT_MISSING: Trials = {
    "ShortestHistogram.density": Trial(
        information.shortest_histogram(SERIES).density, (0.3,)
    ),
    "front": Trial(optimize.front, ([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]],)),
    "dominated_volume": Trial(
        lambda p: optimize.dominated_volume(p, (4.0, 4.0)), ([[1.0, 2.0], [2.0, 1.0]],)
    ),
    "evolve": Trial(
        lambda g: optimize.evolve(
            lambda x: x[0] ** 2, (0.5,), 0.3, goal=g, max_evaluations=40, seed=1
        ),
        (0.1,),
    ),
}


class WrongNumberTests(unittest.TestCase):
    """One number of a call is missing or infinite."""

    def refuse(self, trials: Trials, *wrong: float) -> None:
        """Make every call once, then with one number after the other replaced."""
        for name, trial in trials.items():
            trial.call(*trial.numbers)
            found = list(places(trial.numbers))
            if len(found) > 6:
                found = [found[0], *random.Random(3).sample(found[1:-1], 4), found[-1]]
            for place in found:
                for number in wrong:
                    with (
                        self.subTest(name, place=place, number=number),
                        self.assertRaises((ValueError, TypeError)),
                    ):
                        trial.call(*replaced(trial.numbers, place, number))

    def test_finite(self) -> None:
        """Tolerances, limits and data must be finite."""
        self.refuse(FINITE, math.nan, math.inf)

    def test_missing(self) -> None:
        """A missing number is refused where infinity is allowed."""
        self.refuse(NOT_MISSING, math.nan)
        for name, trial in NOT_MISSING.items():
            first = next(places(trial.numbers))
            with self.subTest(name):
                trial.call(*replaced(trial.numbers, first, math.inf))

    def test_unused_seed(self) -> None:
        """A seed that is no integer is an error, also without permutations."""
        with self.assertRaises((ValueError, TypeError)):
            information.transfer_entropy(SERIES, OTHER, seed=math.nan)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
