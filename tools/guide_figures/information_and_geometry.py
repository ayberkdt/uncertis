"""Figures of the guides on information theory and geometry (ADR-0674 and later).

- ``information-limits``: a histogram whose bins follow from the data, against bins of
  equal width and the true density.
- ``shared-information``: the error of the best test between two failure rates, with
  the bounds that hold for every test.
- ``geometric-programs``: the mass of the lightest bracket against the allowed bending.
- ``information-for-control``: bits per second that keep a rod upright, against the
  cost, for the best reading and for a reading of the angle only.

References:
    [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB].

"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

from matplotlib import ticker

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.control import (
    information_for_control,
    least_data_rate,
    solve_discrete_riccati,
)
from uncertis.numerics.linalg import Matrix, matmul, transpose
from uncertis.numerics.optimize import (
    OptimalDesign,
    minimize_posynomial,
    positive_variables,
)
from uncertis.stats.information import (
    bhattacharyya_coefficient,
    chernoff_information,
    observations_needed,
    shortest_histogram,
    test_error_limits,
)
from uncertis.visualization import theme

from . import GuideFigure
from .applied_mathematics import SIZE

# -- information theory --------------------------------------------------------


@_equation("EQ-INFO-NML-002")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _bins() -> tuple[Any, dict[str, str]]:
    """Draw a histogram with bins from the data and one with equal bins.

    References:
        [EQ-INFO-NML-002], [REF-UNCERTIS-REPORTING].

    """
    rng = random.Random(7)
    delays = [
        rng.gauss(2.0, 0.05) if rng.random() < 0.4 else rng.expovariate(0.25)
        for _ in range(1500)
    ]
    found = shortest_histogram(delays, limits=(0.0, 40.0), cells=800)

    @_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
    def truth(t: float) -> float:
        """Return the density from which the delays were drawn.

        References:
            [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

        """
        peak = math.exp(-0.5 * ((t - 2.0) / 0.05) ** 2) / (0.05 * math.sqrt(math.tau))
        return 0.4 * peak + 0.6 * 0.25 * math.exp(-0.25 * t)

    axes = theme.new_axes(figsize=SIZE)
    wide = [sum(k <= d < k + 1.0 for d in delays) / len(delays) for k in range(12)]
    grey, blue, dark = (
        theme.role_colour(r) for r in ("reference", "observed", "model")
    )
    axes.stairs(wide, range(13), color=grey, linewidth=1.6)
    axes.stairs(found.densities, found.edges, color=blue, linewidth=2.0)
    grid = [0.01 * i for i in range(1, 1201)]
    axes.plot(grid, [truth(t) for t in grid], color=dark, linewidth=1.2, linestyle="--")
    axes.set_yscale("log")
    axes.set_xlim(0.0, 12.0)
    axes.set_ylim(5e-3, 6.0)
    axes.yaxis.set_major_locator(ticker.FixedLocator([0.01, 0.1, 1.0]))
    axes.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    axes.yaxis.set_minor_formatter(ticker.NullFormatter())
    theme.direct_labels(
        axes,
        [
            (2.35, 2.6, "bins from the data", blue),
            (3.1, 0.33, "bins of width 1", grey),
            (8.2, 0.028, "true density", dark),
        ],
    )
    theme.axis_labels(axes, "Delay in ms", "Density per ms")
    theme.title_block(
        axes,
        "The data choose narrow bins where they need them",
        "1,500 delays with a sharp peak at 2 ms and a long tail",
    )
    widths = [b - a for a, b in itertools.pairwise(found.edges)]
    return axes.figure, {
        "bins": f"{len(found.counts)}",
        "narrow": f"{min(widths):.2f}",
        "height": f"{max(found.densities):.1f}",
        "true": f"{truth(2.0):.1f}",
        "flat": f"{max(wide):.1f}",
    }


@_equation("EQ-INFO-LIMIT-001")
def _best_error(first: float, second: float, parts: int) -> float:
    """Return the error of the best decision between two failure rates.

    References:
        [EQ-INFO-LIMIT-001].

    """
    a, b = parts * math.log1p(-first), parts * math.log1p(-second)
    step_a = math.log(first / (1.0 - first))
    step_b = math.log(second / (1.0 - second))
    choice, terms = 0.0, []
    for failures in range(parts + 1):
        low = min(a + failures * step_a, b + failures * step_b)
        terms.append(0.5 * math.exp(choice + low))
        if choice + low < -60.0 and failures > 3 * parts * max(first, second):
            break
        choice += (
            math.log((parts - failures) / (failures + 1.0)) if failures < parts else 0.0
        )
    return math.fsum(terms)


@_equation("EQ-INFO-LIMIT-001")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _test_error() -> tuple[Any, dict[str, str]]:
    """Draw the error of the best test with its bounds.

    References:
        [EQ-INFO-LIMIT-001], [REF-UNCERTIS-REPORTING].

    """
    old, new = [0.02, 0.98], [0.01, 0.99]
    affinity = bhattacharyya_coefficient(old, new)
    chernoff = chernoff_information(old, new)
    counts = range(0, 3001, 20)
    exact = [0.5 if n == 0 else _best_error(0.02, 0.01, n) for n in counts]
    limits = [test_error_limits(affinity, max(n, 1), chernoff=chernoff) for n in counts]
    axes = theme.new_axes(figsize=SIZE)
    blue, dark = (theme.role_colour(r) for r in ("observed", "model"))
    lower, upper = [v.lower for v in limits], [v.upper for v in limits]
    axes.fill_between(counts, lower, upper, color=blue, alpha=0.14, linewidth=0.0)
    axes.plot(counts, lower, color=blue, linewidth=1.2)
    axes.plot(counts, upper, color=blue, linewidth=1.2)
    axes.plot(counts, exact, color=dark, linewidth=2.0)
    axes.set_xlim(0.0, 3000.0)
    axes.set_ylim(0.0, 0.52)
    theme.direct_labels(
        axes,
        [
            (1180.0, 0.235, "a test that has at most this error exists", blue),
            (60.0, 0.05, "no test is better", blue),
            (1040.0, 0.115, "best test", dark),
        ],
    )
    theme.axis_labels(axes, "Number of tested parts", "Probability of a wrong decision")
    theme.title_block(
        axes,
        "No test can decide earlier than the lower bound says",
        "Failure rate of 1 % or 2 %, both equally likely before",
    )
    first = 1
    while _best_error(0.02, 0.01, first) > 0.05:
        first += 1
    need, enough = observations_needed(affinity, 0.05, chernoff=chernoff)
    return axes.figure, {
        "need": f"{need:,}",
        "first": f"{first:,}",
        "enough": f"{enough:,}",
    }


# -- designs --------------------------------------------------------------------


@_equation("EQ-OPT-GP-001")
def _bracket(bend: float) -> OptimalDesign:
    """Return the lightest bracket for an allowed bending.

    References:
        [EQ-OPT-GP-001].

    """
    load, length = 2000.0, 0.5
    w, h = positive_variables("w", "h")
    return minimize_posynomial(
        7850.0 * length * w * h,
        [
            6 * load * length / (w * h**2) <= 160e6,
            4 * load * length**3 / (200e9 * w * h**3) <= bend,
            h / w <= 8.0,
        ],
    )


@_equation("EQ-OPT-GP-002")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _mass() -> tuple[Any, dict[str, str]]:
    """Draw the mass of the lightest bracket against the allowed bending.

    References:
        [EQ-OPT-GP-002], [REF-UNCERTIS-REPORTING].

    """
    bends = [0.3 * 10.0 ** (0.025 * i) for i in range(57)]
    designs = [_bracket(1e-3 * b) for b in bends]
    masses = [d.value for d in designs]
    low, high = 1.0, 8.0
    while high - low > 1e-4:
        middle = 0.5 * (low + high)
        if _bracket(1e-3 * middle).sensitivities[1] > 1e-3:
            low = middle
        else:
            high = middle
    axes = theme.new_axes(figsize=SIZE)
    blue, dark = (theme.role_colour(r) for r in ("observed", "reference"))
    axes.plot(bends, masses, color=blue, linewidth=2.0)
    axes.axvline(high, color=dark, linewidth=1.2, linestyle="--")
    axes.set_xscale("log")
    axes.set_xlim(0.3, 7.5)
    axes.set_ylim(0.0, 6.0)
    axes.xaxis.set_major_locator(ticker.FixedLocator([0.3, 0.5, 1, 2, 4, 7]))
    axes.xaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    axes.xaxis.set_minor_formatter(ticker.NullFormatter())
    theme.direct_labels(
        axes,
        [
            (0.62, 4.3, "bending decides", blue),
            (high * 1.08, 1.6, "strength decides", dark),
        ],
    )
    theme.axis_labels(axes, "Allowed bending in mm", "Smallest mass in kg")
    theme.title_block(
        axes,
        "If it may bend more it can be lighter, up to a point",
        "2 kN at the end of 0.5 m; height at most eight times the width",
    )
    return axes.figure, {
        "one": f"{_bracket(1e-3).value:.2f}",
        "two": f"{_bracket(2e-3).value:.2f}",
        "point": f"{high:.2f}",
        "flat": f"{masses[-1]:.2f}",
    }


# -- control --------------------------------------------------------------------


def _angle_only(
    a: Matrix, w: Matrix, cost: Matrix, weight: Matrix, exact: float
) -> tuple[float, float]:
    """Return cost and information per step if only the first state is read.

    ``exact`` is one over the variance of the reading.

    References:
        [EQ-CTL-INFO-002].

    """
    p = w
    for _ in range(4000):
        ahead = matmul(matmul(a, p), transpose(a))
        ahead = tuple(
            tuple(x + y for x, y in zip(r, s, strict=True))
            for r, s in zip(ahead, w, strict=True)
        )
        share = exact / (1.0 + exact * ahead[0][0])
        p = tuple(
            tuple(ahead[i][j] - share * ahead[i][0] * ahead[0][j] for j in range(2))
            for i in range(2)
        )

    def total(x: Matrix, y: Matrix) -> float:
        """Return the trace of a product of symmetric matrices.

        References:
            [EQ-CTL-INFO-002].

        """
        return math.fsum(x[i][j] * y[i][j] for i in range(2) for j in range(2))

    return total(cost, w) + total(weight, p), 0.5 * math.log2(1.0 + exact * ahead[0][0])


def _rod() -> tuple[Any, dict[str, str]]:
    """Draw the bits that keep a rod upright against the cost.

    References:
        [EQ-CTL-INFO-001], [EQ-CTL-INFO-002], [REF-UNCERTIS-REPORTING].

    """
    period, speed = 0.05, math.sqrt(9.81 / 0.98)
    c, s = math.cosh(speed * period), math.sinh(speed * period)
    rod = ((c, s / speed), (speed * s, c))
    push = ((0.5 * period**2,), (period,))
    gusts = ((2e-7, 5e-6), (5e-6, 2e-4))
    angle, force = ((1.0, 0.0), (0.0, 0.0)), ((1e-4,),)
    regulator = solve_discrete_riccati(rod, push, angle, force)
    least = information_for_control(rod, push, gusts, angle, force, 1.0).least_cost
    k, future = regulator.gain[0], regulator.cost
    inner = force[0][0] + math.fsum(
        push[i][0] * future[i][j] * push[j][0] for i in range(2) for j in range(2)
    )
    weight = tuple(tuple(inner * k[i] * k[j] for j in range(2)) for i in range(2))
    factors = [1.0 + 0.02 * 1.0595**i for i in range(97)]
    best = [
        information_for_control(rod, push, gusts, angle, force, f * least).information
        / period
        for f in factors
    ]
    camera = [
        _angle_only(rod, gusts, future, weight, 10.0 ** (1.5 + 0.05 * i))
        for i in range(120)
    ]
    axes = theme.new_axes(figsize=SIZE)
    blue, dark, grey = (
        theme.role_colour(r) for r in ("model", "observed", "reference")
    )
    axes.plot(factors, best, color=blue, linewidth=2.0)
    axes.plot(
        [cost / least for cost, _ in camera],
        [used / period for _, used in camera],
        color=dark,
        linewidth=2.0,
    )
    rate = least_data_rate(rod) / period
    axes.axhline(rate, color=grey, linewidth=1.2, linestyle="--")
    axes.set_xlim(1.0, 6.0)
    axes.set_ylim(0.0, 60.0)
    theme.direct_labels(
        axes,
        [
            (2.05, 24.0, "camera that sees the angle only", dark),
            (1.12, 11.0, "best reading", blue),
            (4.3, 1.6, "needed for stability", grey),
        ],
    )
    theme.axis_labels(
        axes, "Cost over the least cost", "Information in bits per second"
    )
    theme.title_block(
        axes,
        "A few bits per second keep a rod upright",
        "Rod of 0.98 m, controlled 20 times per second",
    )
    low, high = 1.5, 9.0
    while high - low > 1e-9:
        middle = 0.5 * (low + high)
        cost, used = _angle_only(rod, gusts, future, weight, 10.0**middle)
        low, high = (middle, high) if cost > 1.5 * least else (low, middle)
    half = information_for_control(rod, push, gusts, angle, force, 1.5 * least)
    return axes.figure, {
        "stable": f"{rate:.1f}",
        "best": f"{half.information / period:.1f}",
        "camera": f"{used / period:.1f}",
    }


FIGURES = [
    GuideFigure(
        name="bins-from-the-data",
        guide="information-limits",
        alt=(
            "Density of delays: a histogram with bins of different widths follows a "
            "narrow peak and a long tail, while bins of equal width flatten the peak"
        ),
        draw=_bins,
    ),
    GuideFigure(
        name="error-of-the-best-test",
        guide="shared-information",
        alt=(
            "Error of the best test against the number of tested parts: the exact "
            "curve falls between a lower and an upper bound"
        ),
        draw=_test_error,
    ),
    GuideFigure(
        name="mass-of-a-bracket",
        guide="geometric-programs",
        alt=(
            "Mass of the lightest bracket against the allowed bending: a falling line "
            "that becomes flat where the strength decides"
        ),
        draw=_mass,
    ),
    GuideFigure(
        name="information-for-a-rod",
        guide="information-for-control",
        alt=(
            "Bits per second against the cost: the curve of the best sensor falls to "
            "the rate that stability needs, the curve for a camera that sees only the "
            "angle lies above it"
        ),
        draw=_rod,
    ),
]
