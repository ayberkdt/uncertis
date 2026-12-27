"""Stiff equations, constraints, events and derivatives against SciPy.

References:
    [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-003], [EQ-ODE-RADAU-004], [EQ-ODE-DAE-001],
    [REF-HAIRER-WANNER-1996].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from tools.groups_campaign._tally import Tally
from uncertis.numerics import (
    StiffEvent,
    admath,
    consistent_start,
    integrate_stiff,
)

Rhs = Callable[..., Sequence[Any]]
RATES = (0.04, 1e4, 3e7)


@dataclass(frozen=True)
class Problem:
    """An equation with its start, its end and the size of its unknowns.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """

    name: str
    rhs: Rhs
    start: tuple[float, ...]
    end: float
    small: float


def _robertson(t: Any, y: Any, k: Any = RATES) -> list[Any]:
    """Return the reaction of Robertson.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    one, two, three = k[0] * y[0], k[1] * y[1] * y[2], k[2] * y[1] * y[1]
    return [two - one, one - two - three, three]


def _hires(t: Any, y: Any) -> list[Any]:
    """Return the reaction of a plant to light, eight substances.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    a, b, c, d, e, f, g, h = y
    bound = 280.0 * f * h
    return [
        -1.71 * a + 0.43 * b + 8.32 * c + 0.0007,
        1.71 * a - 8.75 * b,
        -10.03 * c + 0.43 * d + 0.035 * e,
        8.32 * b + 1.71 * c - 1.12 * d,
        -1.745 * e + 0.43 * f + 0.43 * g,
        -bound + 0.69 * d + 1.71 * e - 0.43 * f + 0.69 * g,
        bound - 1.81 * g,
        -bound + 1.81 * g,
    ]


def _oregonator(t: Any, y: Any) -> list[Any]:
    """Return the oscillating reaction of Belousov and Zhabotinsky.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    a, b, c = y
    return [
        77.27 * (b + a * (1.0 - 8.375e-6 * a - b)),
        (c - (1.0 + a) * b) / 77.27,
        0.161 * (a - c),
    ]


def _pollution(t: Any, y: Any) -> list[Any]:
    """Return a model of polluted air, 20 substances and 25 reactions.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    k = (0.35, 26.6, 1.23e4, 8.6e-4, 8.2e-4, 1.5e4, 1.3e-4, 2.4e4, 1.65e4, 9e3, 0.022)
    k += (1.2e4, 1.88, 1.63e4, 4.8e6, 3.5e-4, 0.0175, 1e8, 4.44e11, 1.24e3, 2.1, 5.78)
    k += (0.0474, 1.78e3, 3.12)
    pairs = (
        (0,), (1, 3), (4, 1), (6,), (6,), (6, 5), (8,), (8, 5), (10, 1), (10, 0),
        (12,), (9, 1), (13,), (0, 5), (2,), (3,), (3,), (15,), (15,), (16, 5), (18,),
        (18,), (0, 3), (18, 0), (19,),
    )  # fmt: skip
    r = [0.0]
    for rate, names in zip(k, pairs, strict=True):
        value = rate * y[names[0]]
        r.append(value * y[names[1]] if len(names) == 2 else value)
    return [
        r[2] + r[3] + r[9] + r[11] + r[12] + r[22] + r[25]
        - r[1] - r[10] - r[14] - r[23] - r[24],
        r[1] + r[21] - r[2] - r[3] - r[9] - r[12],
        r[1] + r[17] + r[19] + r[22] - r[15],
        r[15] - r[2] - r[16] - r[17] - r[23],
        2.0 * r[4] + r[6] + r[7] + r[13] + r[20] - r[3],
        r[3] + 2.0 * r[18] - r[6] - r[8] - r[14] - r[20],
        r[13] - r[4] - r[5] - r[6],
        r[4] + r[5] + r[6] + r[7],
        -r[7] - r[8],
        r[7] + r[9] - r[12],
        r[8] + r[11] - r[9] - r[10],
        r[9],
        r[10] - r[11],
        r[12] - r[13],
        r[14],
        r[16] - r[18] - r[19],
        -r[20],
        r[20],
        r[23] + r[25] - r[21] - r[22] - r[24],
        r[24] - r[25],
    ]  # fmt: skip


def _decomposition(t: Any, y: Any) -> list[Any]:
    """Return a reaction with constants over 18 orders of magnitude.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    one, two = 7.89e-10 * y[0], 1.1e7 * y[0] * y[2]
    three, four = 1.13e9 * y[1] * y[2], 1.13e3 * y[3]
    second, fourth = one - three, two - four
    # The third substance is what the second and the fourth leave, also in rounding.
    return [-one - two, second, second - fourth, fourth]


def _reduced(t: Any, y: Any) -> list[Any]:
    """Return the same reaction without the second substance, for the reference.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    first, second, third, fourth = _decomposition(t, (y[0], y[1] + y[2], y[1], y[2]))
    return [first, third, fourth]


CELLS = 24


def _brusselator(t: Any, y: Any) -> list[Any]:
    """Return a reaction with diffusion along a line, two substances in every cell.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    share = 0.02 * (CELLS + 1) ** 2
    found = []
    for i in range(CELLS):
        u, v = y[2 * i], y[2 * i + 1]
        left = (y[2 * i - 2], y[2 * i - 1]) if i else (1.0, 3.0)
        right = (y[2 * i + 2], y[2 * i + 3]) if i < CELLS - 1 else (1.0, 3.0)
        square = u * u * v
        found.append(1.0 + square - 4.0 * u + share * (left[0] - 2.0 * u + right[0]))
        found.append(3.0 * u - square + share * (left[1] - 2.0 * v + right[1]))
    return found


def _modulator(t: Any, y: Any) -> list[Any]:
    """Return a circuit with four diodes, 15 unknowns.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    signal = 0.5 * admath.sin(2e3 * math.pi * t)
    carrier = 2.0 * admath.sin(2e4 * math.pi * t)

    def diode(u: Any) -> Any:
        """Return the current through a diode.

        References:
            [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

        """
        return 40.67286402e-9 * (admath.exp(17.7493332 * u) - 1.0)

    q1 = diode(y[2] - y[4] - y[6] - carrier)
    q2 = diode(-y[3] + y[5] - y[6] - carrier)
    q3 = diode(y[3] + y[4] + y[6] + carrier)
    q4 = diode(-y[2] - y[5] + y[6] + carrier)
    c, cs, cp = 1.6e-8, 2e-12, 1e-8
    return [
        (y[7] - 0.5 * y[9] + 0.5 * y[10] + y[13] - y[0] / 25e3) / c,
        (y[8] - 0.5 * y[11] + 0.5 * y[12] + y[14] - y[1] / 25e3) / c,
        (y[9] - q1 + q4) / cs,
        (-y[10] + q2 - q3) / cs,
        (y[11] + q1 - q3) / cs,
        (-y[12] - q2 + q4) / cs,
        (-y[6] / 50.0 + q1 + q2 - q3 - q4) / cp,
        -y[0] / 4.45,
        -y[1] / 4.45,
        (0.5 * y[0] - y[2] - 17.3 * y[9]) / 5e-4,
        (-0.5 * y[0] + y[3] - 17.3 * y[10]) / 5e-4,
        (0.5 * y[1] - y[4] - 17.3 * y[11]) / 5e-4,
        (-0.5 * y[1] + y[5] - 17.3 * y[12]) / 5e-4,
        (-y[0] + signal - 86.3 * y[13]) / 2e-3,
        (-y[1] - 636.3 * y[14]) / 2e-3,
    ]


def problems() -> list[Problem]:
    """Return the eight stiff problems.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    air = [0.0] * 20
    for k, v in ((1, 0.2), (3, 0.04), (6, 0.1), (7, 0.3), (8, 0.01), (16, 0.007)):
        air[k] = v
    line = []
    for i in range(CELLS):
        x = (i + 1) / (CELLS + 1)
        line += [1.0 + math.sin(2.0 * math.pi * x), 3.0]
    return [
        Problem("reaction of Robertson", _robertson, (1.0, 0.0, 0.0), 1e6, 1e-6),
        Problem(
            "oscillator of van der Pol",
            lambda t, y: [y[1], 1e3 * (1.0 - y[0] * y[0]) * y[1] - y[0]],
            (2.0, 0.0),
            2000.0,
            1e-2,
        ),
        Problem("plant in light", _hires, (1.0, *[0.0] * 6, 0.0057), 321.8122, 1e-4),
        Problem("oscillating reaction", _oregonator, (1.0, 2.0, 3.0), 360.0, 1e-2),
        Problem("polluted air", _pollution, tuple(air), 60.0, 1e-6),
        Problem("18 orders", _decomposition, (1.76e-3, 0.0, 0.0, 0.0), 1e9, 1e-18),
        Problem("reaction and diffusion", _brusselator, tuple(line), 10.0, 1e-2),
        Problem("ring modulator", _modulator, (0.0,) * 15, 1e-4, 1e-3),
    ]


def _for_scipy(rhs: Rhs) -> Callable[[float, Any], Any]:
    """Return a function for SciPy, with no value where it overflows.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """

    def values(t: float, y: Any) -> Any:
        """Return the values, or no numbers.

        References:
            [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

        """
        try:
            return [float(v) for v in rhs(t, y.tolist())]
        except OverflowError:
            return [math.nan] * len(y)

    return values


def _exact(problem: Problem, end: float | None = None) -> Any:
    """Return the final state with a much smaller tolerance, by SciPy.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    rhs, start = problem.rhs, problem.start
    if rhs is _decomposition:
        # With four unknowns rounding errors of the reference spoil its conserved sum.
        rhs, start = _reduced, (start[0], start[2], start[3])
    found = solve_ivp(
        _for_scipy(rhs),
        (0.0, problem.end if end is None else end),
        start,
        method="Radau",
        rtol=3e-13,
        atol=1e-13 * problem.small,
    )
    last = found.y[:, -1]
    if rhs is _reduced:
        return np.array([last[0], last[1] + last[2], last[1], last[2]])
    return last


def stiff(rng: random.Random, count: int) -> Tally:
    """Solve eight problems with four tolerances and compare with SciPy.

    References:
        [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-002].

    """
    tally = Tally()
    for problem in problems()[:count]:
        exact = _exact(problem)
        widths = np.maximum(np.abs(exact), problem.small)
        for tolerance in (1e-4, 1e-6, 1e-8, 1e-10):
            floor = tolerance * problem.small
            mine = integrate_stiff(
                problem.rhs,
                problem.start,
                (0.0, problem.end),
                relative=tolerance,
                absolute=floor,
            )
            other = solve_ivp(
                _for_scipy(problem.rhs),
                (0.0, problem.end),
                problem.start,
                method="Radau",
                rtol=tolerance,
                atol=floor,
            )
            error = float(np.max(np.abs(np.array(mine.final) - exact) / widths))
            theirs = float(np.max(np.abs(other.y[:, -1] - exact) / widths))
            share = mine.evaluations / other.nfev
            tally.note(f"{problem.name}: error / tolerance", error / tolerance)
            tally.note(f"{problem.name}: the same of SciPy", theirs / tolerance)
            tally.note(f"{problem.name}: share of evaluations", share)
            tally.expect(error <= 100.0 * tolerance, f"{problem.name}: {error:.1e}")
            tally.expect(share <= 3.0, f"{problem.name}: evaluations {share:.2f}")
    return tally


# -- constraints ----------------------------------------------------------------


def _absorber(t: Any, y: Any) -> list[Any]:
    """Return a tank in which carbon dioxide reacts, with one balance of ions.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    a, b, c, d, e, f = y
    root = admath.sqrt(b)
    r1, r2, r3 = 18.7 * a**4 * root, 0.58 * c * d, 0.58 / 34.4 * a * e
    r4, r5 = 0.09 * a * d * d, 0.42 * f * f * root
    return [
        -2.0 * r1 + r2 - r3 - r4,
        -0.5 * r1 - r4 - 0.5 * r5 + 3.3 * (0.9 / 737.0 - b),
        r1 - r2 + r3,
        -r2 + r3 - 2.0 * r4,
        r2 - r3 + r5,
        115.83 * a * d - f,
    ]


def _amplifier(t: Any, y: Any) -> list[Any]:
    """Return a circuit with two transistors.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """

    def current(u: Any) -> Any:
        """Return the current of a transistor.

        References:
            [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

        """
        return 1e-6 * (admath.exp(u / 0.026) - 1.0)

    one, two, big = current(y[1] - y[2]), current(y[4] - y[5]), 9000.0
    return [
        (y[0] - 0.1 * admath.sin(200.0 * math.pi * t)) / 1000.0,
        (2.0 * y[1] - 6.0) / big + 0.01 * one,
        y[2] / big - one,
        (y[3] - 6.0) / big + 0.99 * one,
        (2.0 * y[4] - 6.0) / big + 0.01 * two,
        y[5] / big - two,
        (y[6] - 6.0) / big + 0.99 * two,
        y[7] / big,
    ]


def _capacities() -> list[list[float]]:
    """Return the matrix of the capacities of the amplifier, with the rank five.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    table = [[0.0] * 8 for _ in range(8)]
    for i, j, size in ((0, 1, 1e-6), (3, 4, 3e-6), (6, 7, 5e-6)):
        table[i][i] = table[j][j] = -size
        table[i][j] = table[j][i] = size
    table[2][2], table[5][5] = -2e-6, -4e-6
    return table


def _pendulum(t: Any, y: Any) -> list[Any]:
    """Return a pendulum with the force in its rod as an unknown, index one.

    References:
        [REF-HAIRER-WANNER-1996]. No numbered equation is evaluated.

    """
    x, z, u, v, force = y
    return [
        u,
        v,
        -force * x,
        -force * z - 9.81,
        u * u + v * v - force * (x * x + z * z) - 9.81 * z,
    ]


def constraints(rng: random.Random, count: int) -> Tally:
    """Compare equations with constraints with equations without them.

    In the references the unknowns without a derivative are eliminated by a formula, or
    the constraints are differentiated.

    References:
        [EQ-ODE-DAE-001], [EQ-ODE-DAE-002].

    """
    tally = Tally()
    k1, k2, k3 = RATES
    capacities = np.array(_capacities())

    def amplifier(t: float, y: Any) -> Any:
        """Return the slopes of the amplifier from its differentiated constraints.

        References:
            [EQ-ODE-DAE-001].

        """
        value = np.array([float(v) for v in _amplifier(t, y.tolist())])
        table, right = capacities.copy(), value.copy()
        for i, j in ((0, 1), (3, 4), (6, 7)):
            # The sum of two rows has no derivative; its own derivative replaces it.
            table[i], right[i] = 0.0, 0.0
            for r in (i, j):
                for s, slope in _slopes(r, y):
                    table[i, s] += slope
            if i == 0:
                right[i] = 0.1 * 200 * math.pi * math.cos(200 * math.pi * t) / 1000.0
        return np.linalg.solve(table, right)

    def _slopes(row: int, y: Any) -> list[tuple[int, float]]:
        """Return the derivatives of one current of the amplifier.

        References:
            [EQ-ODE-DAE-001].

        """
        one = 1e-6 / 0.026 * math.exp((y[1] - y[2]) / 0.026)
        two = 1e-6 / 0.026 * math.exp((y[4] - y[5]) / 0.026)
        return {
            0: [(0, 1e-3)],
            1: [(1, 2 / 9e3 + 0.01 * one), (2, -0.01 * one)],
            3: [(3, 1 / 9e3), (1, 0.99 * one), (2, -0.99 * one)],
            4: [(4, 2 / 9e3 + 0.01 * two), (5, -0.01 * two)],
            6: [(6, 1 / 9e3), (4, 0.99 * two), (5, -0.99 * two)],
            7: [(7, 1 / 9e3)],
        }[row]

    ions = 115.83 * 0.444 * 0.007
    cases: list[tuple[Any, ...]] = [
        (
            "Robertson with the sum as a constraint",
            lambda t, y: [*_robertson(t, y)[:2], y[0] + y[1] + y[2] - 1.0],
            [1.0, 1.0, 0.0],
            (1.0, 0.0, 0.0),
            1e4,
            1e-6,
            lambda t, v: [
                -k1 * v[0] + k2 * v[1] * (1 - v[0] - v[1]),
                k1 * v[0] - k2 * v[1] * (1 - v[0] - v[1]) - k3 * v[1] ** 2,
            ],
            (1.0, 0.0),
            lambda v: [v[0], v[1], 1 - v[0] - v[1]],
        ),
        (
            "absorber",
            _absorber,
            [1.0] * 5 + [0.0],
            (0.444, 0.00123, 0.0, 0.007, 0.0, ions),
            180.0,
            1e-3,
            lambda t, v: [
                float(x) for x in _absorber(t, (*v.tolist(), 115.83 * v[0] * v[3]))[:5]
            ],
            (0.444, 0.00123, 0.0, 0.007, 0.0),
            lambda v: [*v, 115.83 * v[0] * v[3]],
        ),
        (
            "amplifier",
            _amplifier,
            _capacities(),
            (0.0, 3.0, 3.0, 6.0, 3.0, 3.0, 6.0, 0.0),
            0.2,
            1e-2,
            amplifier,
            None,
            lambda v: v,
        ),
        (
            "pendulum with the force in its rod",
            _pendulum,
            [1.0, 1.0, 1.0, 1.0, 0.0],
            (1.0, 0.0, 0.0, 0.0, 0.0),
            5.0,
            1e-2,
            lambda t, v: [v[1], -9.81 * math.cos(v[0])],
            (0.0, 0.0),
            lambda v: [
                math.cos(v[0]),
                math.sin(v[0]),
                -math.sin(v[0]) * v[1],
                math.cos(v[0]) * v[1],
                v[1] ** 2 - 9.81 * math.sin(v[0]),
            ],
        ),
    ]
    for name, rhs, mass, guess, end, small, other, start, back in cases[:count]:
        begin = consistent_start(rhs, guess, mass)
        exact = np.array(
            back(
                solve_ivp(
                    other,
                    (0.0, end),
                    begin if start is None else start,
                    method="Radau",
                    rtol=1e-12,
                    atol=1e-12 * small,
                ).y[:, -1]
            ),
            dtype=float,
        )
        for tolerance in (1e-4, 1e-6, 1e-8, 1e-10):
            mine = integrate_stiff(
                rhs,
                begin,
                (0.0, end),
                mass=mass,
                relative=tolerance,
                absolute=tolerance * small,
            )
            widths = np.maximum(np.abs(exact), small)
            error = float(np.max(np.abs(np.array(mine.final) - exact) / widths))
            tally.note(f"{name}: error / tolerance", error / tolerance)
            tally.expect(error <= 100.0 * tolerance, f"{name}: {error:.1e}")
            left = max(
                abs(math.fsum(float(v) * w for v, w in zip(row, u, strict=True)))
                for u in _constraint_rows(mass)
                for row in [rhs(end, mine.final)]
            )
            tally.note(f"{name}: what is left of the constraints", left)
    position = lambda y: y[0] * y[0] + y[1] * y[1] - 1.0  # noqa: E731
    speed = lambda y: y[0] * y[2] + y[1] * y[3]  # noqa: E731
    for higher in (position, speed):
        try:
            integrate_stiff(
                lambda t, y, c=higher: [*_pendulum(t, y)[:4], c(y)],
                (1.0, 0.0, 0.0, 0.0, 0.0),
                (0.0, 1.0),
                mass=[1.0, 1.0, 1.0, 1.0, 0.0],
            )
            tally.expect(False, "a constraint of higher index was accepted")
        except ValueError:
            tally.expect(True, "")
            tally.outcomes["constraints of higher index refused"] += 1
    return tally


def _constraint_rows(mass: Any) -> list[list[float]]:
    """Return the combinations of equations without a derivative.

    References:
        [EQ-ODE-DAE-001].

    """
    table = np.diag(mass) if np.ndim(mass) == 1 else np.array(mass)
    turned, sizes, _ = np.linalg.svd(table)
    found: list[list[float]] = turned[:, sizes < 1e-12 * sizes[0]].T.tolist()
    return found


# -- events and derivatives -----------------------------------------------------


def happenings(rng: random.Random, count: int) -> Tally:
    """Compare times of events with closed forms and with a reference.

    References:
        [EQ-ODE-RADAU-003], [EQ-ODE-RADAU-004].

    """
    tally = Tally()
    for _ in range(count):
        gravity, bounce = rng.uniform(1.0, 20.0), rng.uniform(0.6, 0.95)
        height = rng.uniform(0.5, 5.0)
        fall = math.sqrt(2 * height / gravity)
        times, speed = [fall], gravity * fall
        for _ in range(5):
            speed *= bounce
            times.append(times[-1] + 2 * speed / gravity)
        ball = StiffEvent(
            lambda t, y, p: y[0], -1, change=lambda t, y, p: (0.0, -p[1] * y[1])
        )
        end = 0.5 * (times[4] + times[5])
        found = integrate_stiff(
            lambda t, y, p: [y[1], -p[0]],
            (height, 0.0),
            (0.0, end),
            parameters=(gravity, bounce),
            events=[ball],
            relative=1e-10,
            absolute=1e-12,
        )
        tally.expect(len(found.events) == 5, "number of bounces")
        for k, event in enumerate(found.events):
            gap = abs(event.time - times[k])
            tally.note("time of a bounce", gap)
            tally.expect(gap <= 1e-9, f"bounce {gap:.1e}")
            # t_k = fall (1 + 2 (b + ... + b^k)), and fall goes like g^(-1/2).
            slopes = (
                -0.5 * times[k] / gravity,
                2 * fall * math.fsum(j * bounce ** (j - 1) for j in range(1, k + 1)),
            )
            for a, b in zip(event.time_derivatives, slopes, strict=True):
                error = abs(a - b) / max(abs(b), 1e-3)
                tally.note("derivatives of the times", error)
                tally.expect(error <= 1e-5, f"derivative of a time {error:.1e}")
    for problem, place in ((problems()[1], 0), (problems()[3], 1)):
        level = 0.0 if place == 0 else 1.0
        end = 1700.0 if place == 0 else 330.0
        mine = integrate_stiff(
            problem.rhs,
            problem.start,
            (0.0, end),
            events=[StiffEvent(lambda t, y, i=place, v=level: y[i] - v)],
            relative=1e-12,
            absolute=1e-14,
        )
        for event in mine.events:
            # The state at this time by SciPy, and one step of Newton to the level.
            state = _exact(problem, event.time)
            slope = float(problem.rhs(event.time, state.tolist())[place])
            gap = abs((state[place] - level) / slope)
            tally.note(f"{problem.name}: time of a crossing", gap)
            tally.expect(gap <= 1e-9, f"{problem.name}: crossing {gap:.1e}")
    return tally


def sensitivities(rng: random.Random, count: int) -> Tally:
    """Compare derivatives by parameters with differences of the reference.

    References:
        [EQ-ODE-RADAU-004].

    """
    tally = Tally()

    def shifted(rhs: Rhs, start: Any, end: float, p: Any, small: float) -> Any:
        """Return the derivatives by five solutions for every parameter.

        References:
            [EQ-ODE-RADAU-004].

        """
        columns = []
        for q, value in enumerate(p):
            step = 1e-3 * value
            parts = []
            for k in (-2, -1, 1, 2):
                moved = [v + (k * step if i == q else 0.0) for i, v in enumerate(p)]
                found = solve_ivp(
                    lambda t, y, m=moved: [float(v) for v in rhs(t, y.tolist(), m)],
                    (0.0, end),
                    start,
                    method="Radau",
                    rtol=1e-13,
                    atol=1e-13 * small,
                )
                parts.append(found.y[:, -1])
            columns.append(
                (parts[0] - 8 * parts[1] + 8 * parts[2] - parts[3]) / (12 * step)
            )
        return np.stack(columns, axis=1)

    def heated(t: Any, y: Any, p: Any) -> list[Any]:
        """Return a chain of three bodies that radiate, with a strong coupling.

        References:
            [EQ-ODE-RADAU-004]. No equation is evaluated.

        """
        a, b, c = y
        return [
            p[0] - p[1] * (a**4 - b**4) - 1e4 * (a - b),
            p[1] * (a**4 - b**4) + 1e4 * (a - b) - p[2] * (b - c),
            p[2] * (b - c) - 0.3 * c**4,
        ]

    def relaxing(t: Any, y: Any, p: Any) -> list[Any]:
        """Return an oscillator with a parameter in its fast part.

        References:
            [EQ-ODE-RADAU-004]. No equation is evaluated.

        """
        return [y[1], p[0] * (1.0 - y[0] * y[0]) * y[1] - p[1] * y[0]]

    cases: list[tuple[Any, ...]] = [
        ("Robertson", _robertson, (1.0, 0.0, 0.0), 40.0, RATES, 1e-6, None),
        (
            "Robertson with a constraint",
            lambda t, y, k: [*_robertson(t, y, k)[:2], y[0] + y[1] + y[2] - 1.0],
            (1.0, 0.0, 0.0),
            40.0,
            RATES,
            1e-6,
            [1.0, 1.0, 0.0],
        ),
        ("three bodies", heated, (1.0, 1.0, 0.5), 5.0, (2.0, 0.7, 1.5), 1e-2, None),
        ("van der Pol", relaxing, (2.0, 0.0), 1.2 * 100, (100.0, 1.0), 1e-2, None),
    ]
    for name, rhs, start, end, p, small, mass in cases[:count]:
        exact = shifted(_robertson if mass else rhs, start, end, p, small)
        mine = integrate_stiff(
            rhs,
            start,
            (0.0, end),
            mass=mass,
            parameters=p,
            relative=1e-9,
            absolute=1e-9 * small,
        )
        scale = np.abs(exact).max(axis=0)
        gaps = np.abs(np.array(mine.derivatives[-1]) - exact) / scale
        tally.note(f"{name}: derivatives", float(gaps.max()))
        tally.expect(gaps.max() <= 1e-5, f"{name}: {gaps.max():.1e}")
    return tally
