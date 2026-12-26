"""The same question in other units has the same answer.

A length in metres or in light-years, a cost in euros or in millions: the numbers change
and the answer must not. Every entry below asks a question whose numbers are multiplied
by a power of two, and returns the answer in units of this factor. A number that is
fixed in the code, such as "smaller than 1e-9", shows up here, because it means
something else in other units. Powers of two change no digit, so the answers may differ
by the rounding of a few operations only.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from typing import Any

from uncertis.dynamics.control import (
    information_for_control,
    least_data_rate,
    solve_continuous_riccati,
    solve_discrete_riccati,
)
from uncertis.engineering import fatigue
from uncertis.numerics import (
    admath,
    consistent_start,
    geometry,
    integrate_stiff,
    optimize,
    surfaces,
)
from uncertis.numerics.linalg import cholesky_of_covariance
from uncertis.stats import information, processes
from uncertis.stats.distributions import Normal
from uncertis.stats.inference import model_limits, nonlinearity, regression_band
from uncertis.uq.surrogates import (
    NeighbourProcess,
    fit_neighbour_process,
    neighbour_process,
)

RNG = random.Random(3)
A = [RNG.gauss(0.0, 1.0) for _ in range(60)]
B = [0.5 * a + RNG.gauss(0.0, 1.0) for a in A]
C = [RNG.gauss(0.0, 1.0) for _ in A]
TIMES = sorted(RNG.uniform(0.0, 50.0) for _ in range(60))
PLACES = [(RNG.random(), RNG.random()) for _ in range(60)]
HEIGHTS = [math.sin(4.0 * x) + y * y + RNG.gauss(0.0, 0.01) for x, y in PLACES]
SPREAD = [[2.0, 0.5, 0.3], [0.5, 1.0, 0.2], [0.3, 0.2, 1.5]]
DAYS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
PLANT = [[1.1, 0.2], [0.1, 0.9]]
PUSH = [[0.1], [1.0]]
GUSTS = [[0.1, 0.01], [0.01, 0.2]]
SEEN = [[1.0, 0.0], [0.0, 0.5]]

Question = Callable[[float], Sequence[Any]]


def scaled(rows: Sequence[Sequence[float]], *units: float) -> list[list[float]]:
    """Return a table whose rows and columns are multiplied by some units."""
    return [
        [v * a * b for v, b in zip(row, units, strict=True)]
        for row, a in zip(rows, units, strict=True)
    ]


def controlled(s: float, *, state: float = 1.0, cost: float = 1.0) -> Sequence[Any]:
    """Return the least information for a cost with states, noise or cost rescaled."""
    plant = [[PLANT[0][0], PLANT[0][1] / state], [PLANT[1][0] * state, PLANT[1][1]]]
    found = information_for_control(
        plant,
        [PUSH[0], [PUSH[1][0] * state]],
        [[s * v for v in row] for row in scaled(GUSTS, 1.0, state)],
        [[cost * v for v in row] for row in scaled(SEEN, 1.0, 1.0 / state)],
        [[0.1 * cost]],
        3.0 * s * cost,
    )
    return found.information, found.lower, found.cost / s / cost


def regulated(solve: Callable[..., Any], s: float, u: float) -> Sequence[Any]:
    """Return the gain of a regulator for a state and a control in other units."""
    found = solve(
        [[1.1, 0.2 / s], [0.1 * s, 0.9]],
        [[0.1 * u, 0.2], [1.0 * u * s, 0.1 * s]],
        scaled(SEEN, 1.0, 1.0 / s),
        [[0.1 * u * u, 0.01 * u], [0.01 * u, 0.2]],
    )
    (a, b), (c, d) = found.gain
    return a * u, b * u * s, c, d * s, found.cost[1][1] * s * s


def rested(t: Any, y: Any, unit: float, clock: float) -> Sequence[Any]:
    """Return the slopes of a reaction with rates of very different size."""
    a, b = 0.04 * y[0], 1e4 / unit * y[1] * y[2]
    c = 3e7 / unit * y[1] * y[1]
    return (b - a) / clock, (a - b - c) / clock, c / clock


def mixed(s: float) -> optimize.IntegerSolution:
    """Return the best numbers of parts for costs and limits in other units."""
    rows, right = [[2, 3, 1], [4, 1, 2], [3, 4, 2]], [5, 11, 8]
    return optimize.solve_integer_program(
        [-5.0 * s, -4.0 * s, -3.0 * s],
        bounds=[(0, 10)] * 3,
        less=([[s * v for v in row] for row in rows], [s * v for v in right]),
    )


def listened(s: float) -> processes.HiddenMarkovModel:
    """Return a chain with two states and readings in other units."""
    readings = processes.NormalReadings((0.0, 2.0 * s), (s, 0.5 * s))
    return processes.HiddenMarkovModel((0.5, 0.5), ((0.9, 0.1), (0.2, 0.8)), readings)


def mapped(x: float, y: float) -> NeighbourProcess:
    """Return a map from readings with coordinates and heights in other units."""
    return neighbour_process(
        [(x * a, b) for a, b in PLACES],
        [y * h for h in HEIGHTS],
        lengths=(0.5 * x, 0.6),
        variance=y * y,
        noise=1e-4 * y * y,
        neighbours=10,
    )


def ball(s: float) -> surfaces.TriangleSurface:
    """Return a sphere made of triangles."""
    return surfaces.TriangleSurface.sphere(1, s)


INFORMATION: dict[str, Question] = {
    "histogram": lambda s: [
        *(e / s for e in information.shortest_histogram([s * a for a in A]).edges),
        information.shortest_histogram([s * a for a in A]).length,
    ],
    "information under a condition": lambda s: [
        information.conditional_information([s * a for a in A], B, C),
        information.conditional_information(A, B, [s * c for c in C]),
    ],
    "transfer of information": lambda s: [
        information.transfer_entropy([s * a for a in A], B).information,
        information.transfer_entropy(A, [s * b for b in B]).information,
    ],
    "powers of channels": lambda s: [
        *(
            p / s
            for p in information.water_filling([0.3 * s, s, 2.5 * s], 2.0 * s).powers
        ),
        information.water_filling([0.3 * s, s, 2.5 * s], 2.0 * s).information,
    ],
    "capacity with costs": lambda s: [
        *information.channel_capacity(
            [[0.8, 0.2, 0.0], [0.1, 0.8, 0.1], [0.0, 0.3, 0.7]],
            costs=[0.0, s, 3.0 * s],
            budget=0.7 * s,
        ).inputs
    ],
    "rate and distortion": lambda s: [
        information.rate_distortion(
            [0.5, 0.3, 0.2],
            [[0.0, s, 2 * s], [s, 0.0, s], [4 * s, s, 0.0]],
            0.25 * s,
        ).value,
        *information.squared_error_rate(Normal(0.0, s), 0.1 * s * s),
    ],
    "information of normal variables": lambda s: [
        information.normal_information(scaled(SPREAD, 1.0, s, 1.0)).information(0, 1),
        information.normal_information(scaled(SPREAD, 1.0, s, 1.0)).total_correlation(),
    ],
    "way between normal laws": lambda s: [
        information.normal_geodesic(
            (0.0, s),
            scaled([[1.0, 0.2], [0.2, 1.0]], 1.0, s),
            (1.0, -0.5 * s),
            scaled([[2.0, 0.1], [0.1, 0.5]], 1.0, s),
        ).distance
    ],
    "limits of estimates": lambda s: [
        information.two_point_bound(
            lambda h: math.exp(-((h / s) ** 2) / 8.0), 50, largest=5.0 * s
        ).error
        / s,
        information.interval_risk_bound(1.0 / s / s, 0.0, 2.0 * s, 50).error / s,
    ],
    "nearest law": lambda s: [
        *information.information_projection(
            [0.2, 0.3, 0.1, 0.4], [[0.0, s, 2.0 * s, 3.0 * s]], [1.1 * s]
        ).law
    ],
    "parameters of a normal law": lambda s: [
        s * information.ExponentialFamily.normal().natural((0.3 * s, 1.3 * s * s))[0]
    ],
}

GEOMETRY: dict[str, Question] = {
    "curve": lambda s: [
        *(
            k * s
            for k in geometry.Curve(
                lambda t: (s * admath.cos(t), s * admath.sin(2.0 * t), 0.5 * s * t), 3
            )
            .frame(0.7)
            .curvatures
        )
    ],
    "curve and its parameter": lambda s: [
        *geometry.Curve(
            lambda t: (admath.cos(t / s), admath.sin(2.0 * t / s), 0.5 * t / s), 3
        )
        .frame(0.7 * s)
        .curvatures
    ],
    "curve from its curvatures": lambda s: [
        v / s
        for v in geometry.curve_from_curvatures(
            [1.0 / s, lambda x: (0.5 + 0.2 * x / s) / s], 3.0 * s
        ).at(2.0 * s)[0]
    ],
    "level set": lambda s: [
        k * s
        for k in geometry.level_set_shape(
            lambda p: p[0] * p[0] + 2.0 * p[1] * p[1] + 3.0 * p[2] * p[2] - s * s,
            (0.5 * s, 0.4 * s, 0.38 * s),
        ).principal()[0]
    ],
    "surface": lambda s: [
        *(v * s * s for v in surfaces.surface_spectrum(ball(s), 4).values),
        *(v / s for v in surfaces.surface_distances(ball(s), [0]).distances),
        ball(s).volume / s**3,
    ],
}

NUMERICS: dict[str, Question] = {
    "reaction in another clock": lambda s: [
        *integrate_stiff(
            lambda t, y: rested(t, y, 1.0, s), (1.0, 0.0, 0.0), (0.0, 40.0 * s)
        ).final
    ],
    "reaction with other amounts": lambda s: [
        v / s
        for v in integrate_stiff(
            lambda t, y: rested(t, y, s, 1.0),
            (s, 0.0, 0.0),
            (0.0, 40.0),
            absolute=1e-10 * s,
        ).final
    ],
    "start of a reaction": lambda s: [
        *(
            v / s
            for v in consistent_start(
                lambda t, y: (-y[0], y[1] ** 3 - y[0] * s * s, y[1] * y[2] - s),
                (s, 0.1 * s, 7.0),
                (1.0, 0.0, 0.0),
            )[:2]
        ),
        consistent_start(
            lambda t, y: (-y[0], y[1] ** 3 - y[0] * s * s, y[1] * y[2] - s),
            (s, 0.1 * s, 7.0),
            (1.0, 0.0, 0.0),
        )[2],
    ],
    "whole numbers": lambda s: [*mixed(s).x, mixed(s).value / s, mixed(s).bound / s],
    "several goals": lambda s: [
        v / s
        for g in optimize.minimize_goals(
            lambda x: (x[0], s * (1.0 - 0.9 * math.sqrt(x[0] / s)) + x[1]),
            [(0.0, s), (0.0, s)],
            designs=8,
            evaluations=300,
            seed=1,
        ).goals
        for v in g
    ],
    "rough function": lambda s: [
        v / s
        for v in optimize.evolve(
            lambda x: (x[0] / s - 1.0) ** 2 + 10.0 * ((x[1] + x[0]) / s) ** 2,
            (3.0 * s, s),
            0.5 * s,
            seed=1,
            max_evaluations=400,
        ).x
    ],
    "products of powers": lambda s: [
        *(
            v / s
            for v in optimize.minimize_posynomial(
                (lambda x, y: x * y / s / s + 2.0 * s * s / x / y + 0.1 * x / s)(
                    *optimize.positive_variables("x", "y")
                ),
                [optimize.positive_variables("x")[0] >= 0.5 * s],
            ).values.values()
        )
    ],
    "covariance": lambda s: [
        cholesky_of_covariance(tuple(map(tuple, scaled(SPREAD, 1.0, s, 1.0))))[2][1]
    ],
}

STATISTICS: dict[str, Question] = {
    "band of a curve": lambda s: [
        regression_band(
            lambda x: (1.0, x / s), (1.0, 2.0), ((0.1, 0.01), (0.01, 0.2)), (0.0, 5 * s)
        ).factor,
        regression_band(lambda x: (1.0, x), (s, s), scaled(GUSTS, s, s), (0.0, 5.0)).at(
            2.0
        )[0]
        / s,
    ],
    "curved model": lambda s: [
        nonlinearity(
            lambda p: [p[0] * admath.exp(-p[1] * x) for x in DAYS],
            (2.0 * s, 0.4),
            0.05 * s,
        ).bias[0]
        / s,
        nonlinearity(
            lambda p: [p[0] * admath.exp(-p[1] / s * x) for x in DAYS],
            (2.0, 0.4 * s),
            0.05,
        ).effects,
    ],
    "edges of a model": lambda s: [
        edge.loss
        for edge in model_limits(
            lambda p: [p[0] * (1.0 - admath.exp(-p[1] / s * x)) for x in DAYS],
            (2.0, 0.4 * s),
            0.05,
        )
    ],
    "hidden states": lambda s: [
        *listened(s).probabilities([s * a for a in A[:30]]).states[7],
        listened(s).log_likelihood([s * a for a in A[:30]]) + 30.0 * math.log(s),
    ],
    "triggered events": lambda s: [
        processes.TriggeredEvents((0.5 / s,), ((0.4,),), (2.0 / s,)).expected_events(
            [s * t for t in TIMES], end=50.0 * s, horizon=2.0 * s
        )[0],
        s
        * processes.fit_triggered_events(
            [s * t for t in TIMES], end=50.0 * s
        ).model.rates[0],
    ],
    "field on a surface": lambda s: [
        *processes.SurfaceField(ball(s), 0.5 * s, 2.0)
        .predict([0, 3], [1.0, -1.0], noise=0.1)
        .values
    ],
    "map from neighbours": lambda s: [
        mapped(s, 1.0).log_likelihood,
        *mapped(s, 1.0).predict_with_variance((0.3 * s, 0.4)),
        mapped(1.0, s).predict((0.3, 0.4)) / s,
    ],
    "fitted map": lambda s: [
        *fit_neighbour_process(
            [(s * a, b) for a, b in PLACES], HEIGHTS, neighbours=10
        ).lengths[1:]
    ],
}

ENGINEERING: dict[str, Question] = {
    "control: noise": lambda s: controlled(s),
    "control: state": lambda s: controlled(1.0, state=s),
    "control: cost": lambda s: controlled(1.0, cost=s),
    "regulator in steps": lambda s: regulated(solve_discrete_riccati, s, 1.0),
    "regulator in time": lambda s: regulated(solve_continuous_riccati, s, 1.0),
    "regulator: control": lambda s: [
        *regulated(solve_discrete_riccati, 1.0, s),
        *regulated(solve_continuous_riccati, 1.0, s),
    ],
    "least rate": lambda s: [least_data_rate([[1.1, 0.2 / s], [0.1 * s, 0.9]])],
    "cycles": lambda s: [
        c.high / s for c in fatigue.count_cycles([s * a for a in A]).cycles
    ],
    "life curve": lambda s: [
        fatigue.fit_life_curve(
            [s * v for v in (300.0, 280.0, 250.0, 220.0, 200.0)],
            [3e4, 5e4, 1e5, 2.3e5, 5e5],
            [False] * 5,
        ).curve.life(230.0 * s)
    ],
    "crack": lambda s: [
        fatigue.Crack(
            fatigue.GrowthLaw.paris(1e-11 * s / s**1.5, 3.0), lambda a: 1.12
        ).life(1e-3 * s, 1e-2 * s, fatigue.LoadCycle(0.0, 100.0))
    ],
}


class UnitTests(unittest.TestCase):
    """Answers in units of the factor are the same numbers for every factor."""

    def compare(self, questions: dict[str, Question]) -> None:
        """Ask every question in units that differ by up to thirty orders."""
        for name, question in questions.items():
            wanted = [float(v) for v in question(1.0)]
            size = max(map(abs, wanted))
            for k in (-100, -40, 40, 100):
                with self.subTest(question=name, unit=f"2^{k}"):
                    found = [float(v) for v in question(2.0**k)]
                    self.assertEqual(len(found), len(wanted))
                    for a, b in zip(found, wanted, strict=True):
                        self.assertAlmostEqual(a / size, b / size, delta=1e-7)

    def test_information(self) -> None:
        """Bins, channels, laws and limits."""
        self.compare(INFORMATION)

    def test_geometry(self) -> None:
        """Curves and surfaces in other lengths."""
        self.compare(GEOMETRY)

    def test_numerics(self) -> None:
        """Equations and best designs."""
        self.compare(NUMERICS)

    def test_statistics(self) -> None:
        """Models, processes and maps."""
        self.compare(STATISTICS)

    def test_engineering(self) -> None:
        """Control loops, cycles and cracks."""
        self.compare(ENGINEERING)

    def test_a_wrong_covariance_does_not_hide(self) -> None:
        """An error between small variables counts, also beside a very large one."""
        rows = scaled(SPREAD, 1.0, 1.0, 2.0**60)
        cholesky_of_covariance(tuple(map(tuple, rows)))
        rows[0][1] *= 1.01
        with self.assertRaisesRegex(ValueError, "symmetric"):
            cholesky_of_covariance(tuple(map(tuple, rows)))
        for call in (
            lambda: information.normal_information(rows),
            lambda: regression_band(lambda x: (1, x, x * x), (1, 1, 1), rows, (0, 1)),
        ):
            with self.assertRaises(ValueError):
                call()
        weights = [[1e20, 0.0], [0.0, -1.0]]
        for solve in (solve_discrete_riccati, solve_continuous_riccati):
            with self.assertRaisesRegex(ValueError, "semidefinite"):
                solve(PLANT, PUSH, weights, [[1.0]])


if __name__ == "__main__":
    unittest.main()
