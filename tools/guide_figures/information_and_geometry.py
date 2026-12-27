"""Figures of the guides on information theory and geometry (ADR-0674 and later).

- ``information-limits``: a histogram whose bins follow from the data, against bins of
  equal width and the true density.
- ``shared-information``: the error of the best test between two failure rates, with
  the bounds that hold for every test.
- ``geometric-programs``: the mass of the lightest bracket against the allowed bending.
- ``information-for-control``: bits per second that keep a rod upright, against the
  cost, for the best reading and for a reading of the angle only.
- ``curves-and-surfaces``: straight ways on a flattened ball near the opposite point,
  with the points where neighbours meet; and two bands around a fitted curve.
- ``round-trips``: the turn per area for two booms, with the loop of a plan.
- ``spaces-of-laws``: ellipses along the straight way between two normal laws.
- ``model-geometry``: the way from a fit to a simpler model along a flat valley.
- ``triangle-surfaces``: the wall of a pipe elbow, unrolled, as a map from readings.
- ``stiff-equations``: the lengths of the steps for a battery with a thermostat.
- ``fatigue-and-cracks``: the risk of a failure against the number of inspections.
- ``whole-numbers-and-several-goals``: worth and mass of all packages of instruments.
- ``hidden-states``: what is known about a change on each day, and afterwards.
- ``thousands-of-readings``: a map of craters from readings along straight tracks.
- ``faults-that-cause-faults``: the rate of faults, which jumps with every fault.

References:
    [REF-UNCERTIS-REPORTING], [REF-MATPLOTLIB].

"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import replace
from operator import mul
from typing import Any

from matplotlib import ticker

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.control import (
    information_for_control,
    least_data_rate,
    solve_discrete_riccati,
)
from uncertis.dynamics.geometric import BodyPart, JointedBody
from uncertis.engineering.fatigue import (
    Crack,
    DetectionCurve,
    GrowthLaw,
    count_cycles,
    inspection_risk,
)
from uncertis.numerics import StiffEvent, admath, integrate_stiff
from uncertis.numerics.geometry import (
    CoordinateMap,
    GeodesicFlow,
    GeodesicSpread,
    Metric,
    Submanifold,
    cartesian,
    tensor,
)
from uncertis.numerics.linalg import (
    Matrix,
    cholesky,
    matmul,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.optimize import (
    OptimalDesign,
    front,
    minimize_posynomial,
    positive_variables,
)
from uncertis.numerics.surfaces import TriangleSurface
from uncertis.stats.distributions import LogNormal
from uncertis.stats.inference import (
    fit_linear_model,
    model_limits,
    regression_band,
)
from uncertis.stats.information import (
    bhattacharyya_coefficient,
    chernoff_information,
    normal_geodesic,
    observations_needed,
    shortest_histogram,
    test_error_limits,
)
from uncertis.stats.processes import (
    HiddenMarkovModel,
    NormalReadings,
    SurfaceField,
    TriggeredEvents,
    fit_triggered_events,
)
from uncertis.uq.surrogates import fit_neighbour_process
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


# -- geometry -------------------------------------------------------------------


@_equation("EQ-GEO-JACOBI-002")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _meeting() -> tuple[Any, dict[str, str]]:
    """Draw geodesics of a flattened ball near the opposite point.

    References:
        [EQ-GEO-JACOBI-002], [REF-UNCERTIS-REPORTING].

    """
    flat = 0.9
    ball = Submanifold(
        lambda u: (
            admath.cos(u[0]) * admath.cos(u[1]),
            admath.cos(u[0]) * admath.sin(u[1]),
            flat * admath.sin(u[0]),
        ),
        2,
        3,
    )
    flow = GeodesicFlow(Metric.induced(ball.map))
    chart = flow.metric.chart
    axes = theme.new_axes(figsize=SIZE)
    blue, dark, grey = (
        theme.role_colour(r) for r in ("observed", "model", "reference")
    )
    meetings, times = [], []
    count = 12
    for k in range(count):
        angle = math.radians(90.0 * (k + 0.5) / count)
        # At the equator a step to the north has the length ``flat`` per radian.
        start = tensor(
            chart, (0.0, 0.0), "u", (math.sin(angle) / flat, math.cos(angle))
        )
        way = flow.geodesic(start, 3.7)
        (point, *_) = GeodesicSpread(flow, start, 3.7).conjugate_points()
        times.append(point.time)
        meetings.append(
            (math.degrees(float(point.point[1])) - 180.0, math.degrees(point.point[0]))
        )
        for first, last, colour in (
            (0.72 * point.time, point.time, blue),
            (point.time, 3.7, grey),
        ):
            path = [way.at(first + (last - first) * i / 60) for i in range(61)]
            x = [math.degrees(float(p[1])) - 180.0 for p in path]
            y = [math.degrees(float(p[0])) for p in path]
            for sign_x, sign_y in itertools.product((1, -1), repeat=2):
                axes.plot(
                    [sign_x * v for v in x],
                    [sign_y * v for v in y],
                    color=colour,
                    linewidth=0.9,
                    alpha=0.8 if colour == blue else 0.35,
                )
    for sign_x, sign_y in itertools.product((1, -1), repeat=2):
        axes.scatter(
            [sign_x * x for x, _ in meetings],
            [sign_y * y for _, y in meetings],
            s=16,
            color=dark,
            zorder=5,
        )
    axes.set_xlim(-45.0, 45.0)
    axes.set_ylim(-24.0, 24.0)
    theme.axis_labels(
        axes, "Longitude from the opposite point in degrees", "Latitude in degrees"
    )
    theme.title_block(
        axes,
        "Behind a star of meeting points straight on is a detour",
        "48 ways on a ball flattened by 10 %; dots: neighbours meet, pale: behind",
    )
    return axes.figure, {
        "ways": f"{4 * count}",
        "wide": f"{max(abs(x) for x, _ in meetings):.0f}",
        "high": f"{max(abs(y) for _, y in meetings):.0f}",
        "first": f"{min(times):.2f}",
        "last": f"{max(times):.2f}",
    }


@_equation("EQ-LM-BAND-001")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _bands() -> tuple[Any, dict[str, str]]:
    """Draw a fitted curve with the intervals for one place and for the whole curve.

    References:
        [EQ-LM-BAND-001], [REF-UNCERTIS-REPORTING].

    """
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    thrust = [10.3, 14.1, 17.2, 18.6, 19.6, 18.9, 17.5, 14.9]
    fit = fit_linear_model([[1.0, t, t * t] for t in times], thrust)
    band = regression_band(
        lambda t: (1, t, t * t),
        fit.coefficients,
        fit.covariance,
        (0.0, 3.5),
        degrees=fit.df_residual,
    )
    grid = [3.5 * k / 140 for k in range(141)]
    share = band.pointwise / band.factor
    half = [high - value for _, value, high in map(band.at, grid)]
    # How often do the intervals for single places contain the whole true curve?
    rng, hits, count = random.Random(11), 0, 2000
    rows = [(1.0, t, t * t) for t in grid[::4]]
    design = [(1.0, t, t * t) for t in times]
    sizes = [h / band.factor / fit.residual_standard_error for h in half[::4]]
    solve = [
        [
            math.fsum(fit.unscaled_covariance[i][j] * r[j] for j in range(3))
            for r in design
        ]
        for i in range(3)
    ]
    for _ in range(count):
        noise = [rng.gauss(0.0, 1.0) for _ in times]
        error = [math.fsum(a * b for a, b in zip(r, noise, strict=True)) for r in solve]
        left = math.fsum(
            (e - math.fsum(a * b for a, b in zip(r, error, strict=True))) ** 2
            for r, e in zip(design, noise, strict=True)
        )
        limit = band.pointwise * math.sqrt(left / fit.df_residual)
        hits += all(
            abs(math.fsum(a * b for a, b in zip(r, error, strict=True))) <= limit * s
            for r, s in zip(rows, sizes, strict=True)
        )
    axes = theme.new_axes(figsize=SIZE)
    blue, dark, grey = (
        theme.role_colour(r) for r in ("observed", "model", "reference")
    )
    axes.fill_between(
        grid, [-h for h in half], half, color=blue, alpha=0.18, linewidth=0.0
    )
    for sign in (1.0, -1.0):
        axes.plot(grid, [sign * h for h in half], color=blue, linewidth=1.8)
        axes.plot(
            grid,
            [sign * share * h for h in half],
            color=grey,
            linewidth=1.4,
            linestyle="--",
        )
    axes.axhline(0.0, color=grey, linewidth=0.8)
    axes.scatter(times, fit.residuals, s=26, color=dark, zorder=5)
    axes.set_xlim(-0.05, 3.55)
    axes.set_ylim(-0.6, 0.6)
    theme.direct_labels(
        axes,
        [
            (1.3, 0.37, "band for the whole curve", blue),
            (1.3, 0.09, "intervals for single places", grey),
            (2.56, -0.125, "readings", dark),
        ],
    )
    theme.axis_labels(axes, "Time in s", "Distance from the fitted parabola in N")
    theme.title_block(
        axes,
        "A band for the whole curve is wider than intervals for places",
        "Parabola through eight readings of a thrust, 95 %",
    )
    return axes.figure, {
        "single": f"{100.0 * hits / count:.0f}",
        "factor": f"{band.factor:.2f}",
        "pointwise": f"{band.pointwise:.2f}",
    }


@_equation("EQ-GEO-TURN-002")
@_equation("EQ-GEO-TURN-003")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _swing() -> tuple[Any, dict[str, str]]:
    """Draw the turn per area for two booms and the loop of a plan.

    References:
        [EQ-GEO-TURN-002], [EQ-GEO-TURN-003], [REF-UNCERTIS-REPORTING].

    """

    @_equation("EQ-GEO-TURN-001")
    def boom(side: int, joint: int) -> BodyPart:
        """Return a boom on one side of the box.

        References:
            [EQ-GEO-TURN-001].

        """
        return BodyPart(
            5.0,
            ((0.01, 0, 0), (0, 0.42, 0), (0, 0, 0.42)),
            lambda q: (
                side * (0.5 + 0.5 * admath.cos(q[joint])),
                side * 0.5 * admath.sin(q[joint]),
                0 * q[joint],
            ),
            lambda q: (
                (admath.cos(q[joint]), -admath.sin(q[joint]), 0 * q[joint]),
                (admath.sin(q[joint]), admath.cos(q[joint]), 0 * q[joint]),
                (0 * q[joint], 0 * q[joint], 1 + 0 * q[joint]),
            ),
        )

    box = BodyPart(20.0, ((2, 0, 0), (0, 2, 0), (0, 0, 3)), (0, 0, 0))
    body = JointedBody([box, boom(1, 0), boom(-1, 1)], 2)
    rest = (-0.6, 1.0)
    plan = body.plan_turn(rest, (0.0, 0.0, math.radians(30.0)), loops=6)
    grid = [math.radians(-150.0 + 7.5 * i) for i in range(41)]
    table = [[body.turn_per_area((a, b))[0, 1][2] for a in grid] for b in grid]
    axes = theme.new_axes(figsize=SIZE)
    blue, grey = (theme.role_colour(r) for r in ("observed", "reference"))
    degrees = [math.degrees(v) for v in grid]
    lines = axes.contour(
        degrees,
        degrees,
        table,
        levels=[-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06],
        colors=grey,
        linewidths=1.0,
    )
    axes.clabel(lines, fmt="%.2f", fontsize=8)
    path = [plan.path(0.02 * math.pi * k) for k in range(101)]
    x, y = ([math.degrees(float(p[i])) for p in path] for i in (0, 1))
    axes.plot(x, y, color=blue, linewidth=2.2)
    axes.fill(x, y, color=blue, alpha=0.12, linewidth=0.0)
    axes.scatter([x[0]], [y[0]], s=36, color=blue, zorder=5)
    theme.direct_labels(
        axes,
        [
            (math.degrees(rest[0]) - 24.0, math.degrees(rest[1]) + 3.0, "rest", blue),
        ],
    )
    theme.axis_labels(
        axes, "Angle of the first boom in degrees", "Angle of the second one in degrees"
    )
    theme.title_block(
        axes,
        "The loop goes where the booms turn the body most",
        "Lines: turn per area of a loop; ellipse: loop for 30 degrees in six rounds",
    )
    return axes.figure, {
        "reach": f"{math.degrees(max(plan.reach)):.0f}",
        "most": f"{max(map(max, table)):.3f}",
        "rounds": f"{plan.loops}",
    }


@_equation("EQ-INFO-NORMAL-001")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _between() -> tuple[Any, dict[str, str]]:
    """Draw ellipses of the laws on the straight way between two normal laws.

    References:
        [EQ-INFO-NORMAL-001], [REF-UNCERTIS-REPORTING].

    """
    before = ([0.0, 0.0], [[4.0, 0.0], [0.0, 0.04]])
    after = ([3.0, 1.0], [[0.04, 0.0], [0.0, 4.0]])
    way = normal_geodesic(*before, *after)
    axes = theme.new_axes(figsize=SIZE)
    blue, dark, grey = (
        theme.role_colour(r) for r in ("observed", "model", "reference")
    )

    @_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
    def ellipse(mean: Any, spread: Any, colour: str, **options: Any) -> None:
        """Draw the ellipse of one standard deviation.

        References:
            [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

        """
        lower = cholesky(tuple(tuple(row) for row in spread))
        turns = [math.tau * k / 180 for k in range(181)]
        axes.plot(
            [mean[0] + lower[0][0] * math.cos(t) for t in turns],
            [
                mean[1] + lower[1][0] * math.cos(t) + lower[1][1] * math.sin(t)
                for t in turns
            ],
            color=colour,
            **options,
        )

    ellipse([1.5, 0.5], [[2.02, 0.0], [0.0, 2.02]], grey, linewidth=1.4, linestyle="--")
    for k in range(1, 8):
        mean, spread = way.at(k / 8)
        ellipse(mean, spread, blue, linewidth=1.0, alpha=0.7)
    for mean, spread in (before, after):
        ellipse(mean, spread, dark, linewidth=2.2)
    path = [way.at(k / 60)[0] for k in range(61)]
    axes.plot([x for x, _ in path], [y for _, y in path], color=blue, linewidth=1.8)
    axes.set_aspect("equal")
    axes.set_xlim(-2.4, 5.2)
    axes.set_ylim(-1.5, 3.4)
    theme.direct_labels(
        axes,
        [
            (-2.2, 0.35, "before", dark),
            (3.35, 2.4, "after", dark),
            (3.5, -0.45, "straight way", blue),
            (-0.6, 1.75, "mean of both", grey),
        ],
    )
    theme.axis_labels(axes, "First coordinate", "Second coordinate")
    theme.title_block(
        axes,
        "In the middle of the straight way the law is small and round",
        "Ellipses of one standard deviation at every eighth of the way",
    )
    _, ((a, _), (_, d)) = way.at(0.5)
    return axes.figure, {
        "distance": f"{way.distance:.2f}",
        "one": f"{math.sqrt(a):.2f}",
        "two": f"{math.sqrt(d):.2f}",
        "mixed": f"{math.sqrt(2.02):.2f}",
    }


@_equation("EQ-LM-LIMIT-001")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _valley() -> tuple[Any, dict[str, str]]:
    """Draw the way from a fit to the simpler model.

    References:
        [EQ-LM-LIMIT-001], [REF-UNCERTIS-REPORTING].

    """
    places, noise = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30], 0.8
    start = [math.log(120.0), math.log(1.5)]

    @_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
    def model(z: Any) -> list[Any]:
        """Return the predictions in standard deviations.

        References:
            [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

        """
        speed, half = admath.exp(z[0]), admath.exp(z[1])
        return [speed * x / (half + x) / noise for x in places]

    given = model(start)
    flow = GeodesicFlow(
        Metric.induced(CoordinateMap(cartesian(2), cartesian(len(places)), model))
    )
    rows = flow.metric.tensor.at(start).nested()
    values, vectors = symmetric_eigen(tuple(tuple(map(float, r)) for r in rows))
    weakest = [row[0] / math.sqrt(values[0]) for row in vectors]
    if weakest[0] < 0.0:
        weakest = [-v for v in weakest]
    way = flow.geodesic(tensor(flow.metric.chart, start, "u", weakest), 1.48)
    axes = theme.new_axes(figsize=SIZE)
    blue, dark, grey = (
        theme.role_colour(r) for r in ("observed", "model", "reference")
    )
    first = [math.log(30.0) + 0.06 * i for i in range(101)]
    second = [45.0 + 0.5 * i for i in range(121)]
    misses = [
        [math.dist(model([a, a - math.log(r)]), given) for a in first] for r in second
    ]
    lines = axes.contour(
        [math.exp(a) for a in first],
        second,
        misses,
        levels=[1.0, 2.0, 4.0, 8.0, 16.0],
        colors=grey,
        linewidths=1.0,
    )
    axes.clabel(lines, fmt="%g", fontsize=8)

    @_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
    def seen(point: Any) -> tuple[float, float]:
        """Return the highest speed and its ratio to the half concentration.

        References:
            [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

        """
        speed, half = (math.exp(float(v)) for v in point)
        return speed, speed / half

    points = [seen(way.at(1.48 * k / 200)) for k in range(201)]
    axes.plot([x for x, _ in points], [y for _, y in points], color=blue, linewidth=2.2)
    for length in (0.0, 0.5, 1.0, 1.4):
        x, y = seen(way.at(max(length, 1e-9)))
        axes.scatter([x], [y], s=34, color=dark if length == 0.0 else blue, zorder=5)
        if length > 0.0:
            axes.annotate(
                f"{length:g}",
                (x, y),
                xytext=(0, 9),
                textcoords="offset points",
                color=blue,
                fontsize=10,
            )
    axes.set_xscale("log")
    axes.set_xlim(30.0, 12000.0)
    axes.set_ylim(45.0, 105.0)
    axes.xaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    axes.xaxis.set_minor_formatter(ticker.NullFormatter())
    theme.direct_labels(
        axes, [(95.0, 78.6, "fit", dark), (1700.0, 77.6, "way to the edge", blue)]
    )
    theme.axis_labels(axes, "Highest speed", "Highest speed over half concentration")
    theme.title_block(
        axes,
        "The valley leads to a model with one parameter",
        "Lines: distance of the predictions from the fit in standard deviations",
    )
    near = model_limits(
        lambda t: [t[0] * x / (t[1] + x) for x in places], [120.0, 1.5], noise
    )[0]
    return axes.figure, {
        "width": f"{near.width:.2f}",
        "ratio": f"{near.parameters[0] / near.parameters[1]:.1f}",
    }


# -- surfaces made of triangles --------------------------------------------------


@_equation("EQ-PROC-SURFFIELD-002")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _elbow() -> tuple[Any, dict[str, str]]:
    """Draw the thickness of a pipe elbow from sixteen readings, unrolled.

    References:
        [EQ-PROC-SURFFIELD-002], [REF-UNCERTIS-REPORTING].

    """
    readings = {
        (5, 0): 5.81,
        (5, 120): 5.91,
        (5, -120): 5.89,
        (20, 60): 5.79,
        (25, -60): 5.79,
        (30, 0): 5.04,
        (35, 180): 5.89,
        (45, -30): 4.84,
        (50, 30): 4.69,
        (55, 90): 5.94,
        (60, -90): 5.93,
        (70, 0): 5.01,
        (85, 150): 6.03,
        (85, -150): 6.04,
        (85, 60): 5.94,
        (80, -45): 5.79,
    }

    @_equation("EQ-NUM-SURFACE-001")
    def place(bend: float, turn: float) -> tuple[float, float, float]:
        """Return a point of the pipe from two angles.

        References:
            [EQ-NUM-SURFACE-001]. No equation is evaluated.

        """
        away = 100.0 + 40.0 * math.cos(turn)
        return away * math.cos(bend), away * math.sin(bend), 40.0 * math.sin(turn)

    along = [4.5 * k for k in range(21)]
    around = [11.25 * k for k in range(32)]
    pipe = TriangleSurface.grid(
        place,
        [math.radians(v) for v in along],
        [math.radians(v) for v in around],
        closed=(False, True),
    )
    spots = []
    for bend, turn in readings:
        spot = place(math.radians(bend), math.radians(turn))
        gaps = [math.dist(p, spot) for p in pipe.points]
        spots.append(gaps.index(min(gaps)))
    field = SurfaceField(pipe, 120.0, 0.6)
    wall = field.predict(spots, list(readings.values()), 0.05, mean=None)
    spread = wall.deviations()
    # The rows run along the bend; the pipe is cut open on its inside.
    order = [(k + 16) % 32 for k in range(33)]
    height = [-180.0 + 11.25 * k for k in range(33)]

    @_equation("EQ-PROC-SURFFIELD-002")
    def table(values: Any) -> list[list[float]]:
        """Return numbers of points as rows of the unrolled pipe.

        References:
            [EQ-PROC-SURFFIELD-002]. No equation is evaluated.

        """
        return [[values[32 * i + j] for i in range(21)] for j in order]

    axes = theme.new_axes(figsize=SIZE)
    palette = theme.active_palette()
    dark, grey = theme.role_colour("model"), theme.role_colour("reference")
    levels = [4.5, 4.8, 5.1, 5.4, 5.7, 6.0, 6.3]
    ramp = theme.sequential_colormap().reversed()
    axes.contourf(
        along, height, table(wall.values), levels=levels, cmap=ramp, alpha=0.75
    )
    lines = axes.contour(
        along,
        height,
        table(wall.values),
        levels=levels[1:-1],
        colors=palette.ink,
        linewidths=0.7,
    )
    axes.clabel(lines, fmt="%.1f", fontsize=8)
    axes.contour(
        along,
        height,
        table(spread),
        levels=[0.4],
        colors=grey,
        linewidths=1.4,
        linestyles="--",
    )
    seen = [(math.floor(k / 32), k % 32) for k in spots]
    x = [along[i] for i, _ in seen]
    y = [around[j] if around[j] < 180.0 else around[j] - 360.0 for _, j in seen]
    axes.scatter(x, y, s=30, color=dark, edgecolor=palette.canvas, zorder=5)
    thin = min(range(len(spread)), key=wall.values.__getitem__)
    axes.annotate(
        f"{wall.values[thin]:.2f} mm",
        (along[thin // 32], around[thin % 32]),
        xytext=(11, -4),
        textcoords="offset points",
        color=palette.canvas,
        fontsize=10,
        fontweight="bold",
    )
    axes.scatter(
        [along[thin // 32]],
        [around[thin % 32]],
        s=90,
        marker="x",
        linewidth=2.0,
        color=palette.canvas,
        zorder=6,
    )
    axes.set_xlim(0.0, 90.0)
    axes.set_ylim(-180.0, 180.0)
    axes.set_yticks([-180, -90, 0, 90, 180])
    theme.axis_labels(
        axes, "Along the bend in degrees", "Around the pipe in degrees, 0 is outside"
    )
    theme.title_block(
        axes,
        "The wall is thin on the outside of the bend",
        "Thickness in mm from 16 readings (dots), unrolled; dashed: least known parts",
    )
    return axes.figure, {
        "readings": f"{len(readings)}",
        "thin": f"{wall.values[thin]:.2f}",
        "spread": f"{spread[thin]:.2f}",
        "worst": f"{max(spread):.2f}",
    }


# -- stiff equations ------------------------------------------------------------


@_equation("EQ-ODE-RADAU-002")
@_equation("EQ-ODE-RADAU-003")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _thermostat() -> tuple[Any, dict[str, str]]:
    """Draw the lengths of the steps for a battery that a thermostat keeps warm.

    References:
        [EQ-ODE-RADAU-002], [EQ-ODE-RADAU-003], [REF-UNCERTIS-REPORTING].

    """

    @_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
    def battery(t: Any, y: Any) -> list[Any]:
        """Return the slopes of the temperatures of foil and battery.

        References:
            [REF-UNCERTIS-REPORTING]. No registered equation is evaluated.

        """
        foil, cell, on = y
        flow = 5.0 * (foil - cell)
        lost = 0.05 * 5.67e-8 * 0.8 * cell**4
        return [(40.0 * on - flow) / 0.5, (flow + 2.0 - lost) / 2000.0, 0.0]

    events = [
        StiffEvent(
            lambda t, y, level=level: y[1] - level,
            direction,
            change=lambda t, y, on=on: (y[0], y[1], on),
        )
        for level, direction, on in ((278.0, -1, 1.0), (283.0, 1, 0.0))
    ]
    hour = integrate_stiff(
        battery,
        (283.0, 283.0, 0.0),
        (0.0, 3600.0),
        events=events,
        relative=1e-6,
        absolute=1e-4,
    )
    pairs = [(a, b) for a, b in itertools.pairwise(hour.times) if b > a]
    axes = theme.new_axes(figsize=SIZE)
    blue, dark, grey = (
        theme.role_colour(r) for r in ("observed", "model", "reference")
    )
    for event in hour.events:
        axes.axvline(event.time / 60.0, color=dark, linewidth=0.9, alpha=0.5)
    lengths = [b - a for a, b in pairs]
    axes.step(
        [a / 60.0 for a, _ in pairs] + [60.0],
        [*lengths, lengths[-1]],
        where="post",
        color=blue,
        linewidth=0.8,
        alpha=0.6,
    )
    axes.hlines(
        lengths,
        [a / 60.0 for a, _ in pairs],
        [b / 60.0 for _, b in pairs],
        color=blue,
        linewidth=3.0,
    )
    axes.axhline(0.28, color=grey, linewidth=1.4, linestyle="--")
    axes.set_yscale("log")
    axes.set_xlim(0.0, 60.0)
    axes.set_ylim(1e-2, 3e3)
    axes.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    theme.direct_labels(
        axes,
        [
            (21.0, 0.36, "explicit limit: 0.28 s", grey),
            (1.0, 1150.0, "steps of the implicit method", blue),
        ],
    )
    theme.axis_labels(axes, "Time in minutes", "Length of the step in s")
    theme.title_block(
        axes,
        "Steps follow the slow part soon after each switching",
        "Battery with a heater foil; vertical lines: the thermostat switches",
    )
    return axes.figure, {
        "steps": f"{len(pairs)}",
        "switchings": f"{len(hour.events)}",
        "longest": f"{max(b - a for a, b in pairs):.0f}",
        "explicit": f"{3600 / 0.28:.0f}",
    }


# -- fatigue ---------------------------------------------------------------------


@_equation("EQ-FATIGUE-INSPECT-001")
@_source("REF-UNCERTIS-REPORTING", where=None, relation="background")
def _looking() -> tuple[Any, dict[str, str]]:
    """Draw the risk of a failure against the number of inspections.

    References:
        [EQ-FATIGUE-INSPECT-001], [REF-UNCERTIS-REPORTING].

    """
    flight = [0, -20, -5, -25, 60, 95, 70, 110, 55, 90, 80, 150, 60, 85, 65, 100]
    flight += [-30, 10, -20, 0]
    block = count_cycles(flight, rest="repeat").cycles
    law = GrowthLaw.with_closure(2e-11, 2.9, threshold=2.0, toughness=36.0)
    edge = Crack(law, lambda size: 1.12)
    limit = edge.critical(150.0, 36.0, 0.05)
    begin = LogNormal(math.log(0.0002), 0.5)
    end, counts = 400_000.0, range(6)
    axes = theme.new_axes(figsize=SIZE)
    facts = {}
    for name, label, median, role, place in (
        ("device", "with a device: 2 mm", 0.002, "observed", (3.1, 2.4)),
        ("eye", "with the eye: 6 mm", 0.006, "model", (3.1, 13.0)),
    ):
        finder = DetectionCurve(median, 0.4, 0.98)
        risks = []
        for count in counts:
            # The looks are spread over the second half of the service.
            plan = [end * (0.4 + 0.6 * k / (count + 1)) for k in range(1, count + 1)]
            found = inspection_risk(
                edge, block, begin.quantile, limit, finder, plan, end, scatter=0.25
            )
            risks.append(100.0 * found.total)
        colour = theme.role_colour(role)
        axes.plot(counts, risks, color=colour, linewidth=2.0, marker="o", markersize=6)
        theme.direct_labels(axes, [(*place, label, colour)])
        facts["none"] = f"{risks[0]:.0f}"
        facts[name] = f"{risks[-1]:.2g}"
    axes.set_yscale("log")
    axes.set_xlim(-0.15, 5.15)
    axes.set_ylim(0.1, 30.0)
    axes.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    theme.axis_labels(axes, "Number of inspections", "Failures in % of the parts")
    theme.title_block(
        axes,
        "Finding small cracks saves more than looking more often",
        "400 000 flights; labels: size that is found in half of all looks",
    )
    return axes.figure, facts


def _instruments() -> tuple[Any, dict[str, str]]:
    """Draw the worth of all packages of instruments against their mass.

    References:
        [EQ-OPT-GOALS-001], [REF-UNCERTIS-REPORTING].

    """
    mass = (12.0, 8.5, 21.0, 6.0, 2.5, 3.0, 16.0, 4.5)
    power = (18, 22, 65, 10, 3, 8, 50, 6)
    worth = (9, 7, 13, 5, 2, 4, 10, 3)
    packages = [
        (sum(map(mul, mass, p)), -float(sum(map(mul, worth, p))))
        for p in itertools.product((0, 1), repeat=8)
        if p[1] <= p[0] and sum(map(mul, power, p)) <= 110
    ]
    sensible = sorted({packages[i] for i in front(packages)})
    prices = [k / 1000 for k in range(1, 3000)]
    priced = sorted({min(packages, key=lambda g: q * g[0] + g[1]) for q in prices})
    axes = theme.new_axes(figsize=SIZE)
    grey, blue = theme.role_colour("context"), theme.role_colour("observed")
    red = theme.role_colour("model")
    dots = {"linestyle": "none", "marker": "o"}
    for group, colour, size in (
        (packages, grey, 4),
        (sensible, blue, 6),
        (priced, red, 9),
    ):
        masses, worths = [g[0] for g in group], [-g[1] for g in group]
        axes.plot(masses, worths, color=colour, markersize=size, **dots)
        if group is sensible:
            axes.step(masses, worths, where="post", color=colour, linewidth=1.4)
    theme.direct_labels(
        axes,
        [
            (1.0, 30.5, "best for some price per kilogram", red),
            (10.0, 22.5, "sensible", blue),
            (35.0, 14.5, "beaten by another package", grey),
        ],
    )
    axes.set_xlim(-1.5, 57.0)
    axes.set_ylim(-1.0, 39.0)
    theme.axis_labels(axes, "Mass of the package in kg", "Worth of the package")
    theme.title_block(
        axes,
        "A price per kilogram misses most of the sensible choices",
        "Every dot is a package of instruments within the power of the satellite",
    )
    return axes.figure, {
        "packages": str(len(packages)),
        "sensible": str(len(sensible)),
        "priced": str(len(priced)),
    }


def _pump() -> tuple[Any, dict[str, str]]:
    """Draw what is known about a hidden change on each day and afterwards.

    References:
        [EQ-PROC-HMM-001], [REF-UNCERTIS-REPORTING].

    """
    pump = HiddenMarkovModel(
        start=(1.0, 0.0, 0.0),
        transitions=((0.97, 0.03, 0.0), (0.0, 0.95, 0.05), (0.0, 0.0, 1.0)),
        readings=NormalReadings(means=(1.0, 1.6, 2.8), deviations=(0.4, 0.5, 0.8)),
    )
    states, readings = pump.sample(60, seed=1)
    change = next(k for k, state in enumerate(states) if state) + 1
    days = range(1, len(readings) + 1)
    then = [
        100.0 * (1.0 - pump.probabilities(readings[:d]).states[-1][0]) for d in days
    ]
    now = [100.0 * (1.0 - p[0]) for p in pump.probabilities(readings).states]
    alarm = next(d for d, p in zip(days, then, strict=True) if p > 90.0)
    dated = next(d for d, p in zip(days, now, strict=True) if p > 50.0)
    axes = theme.new_axes(figsize=SIZE)
    grey = theme.role_colour("reference")
    axes.axvline(change, color=grey, linewidth=1.2, linestyle=(0, (4, 3)))
    for values, role, place, label in (
        (then, "model", (31.0, 60.0), "with the readings until this day"),
        (now, "observed", (31.0, 82.0), "with all readings"),
    ):
        colour = theme.role_colour(role)
        axes.plot(days, values, color=colour, linewidth=2.0)
        theme.direct_labels(axes, [(*place, label, colour)])
    theme.direct_labels(axes, [(change - 11.5, 91.0, "true change", grey)])
    axes.set_xlim(0, 60)
    axes.set_ylim(-2, 104)
    theme.axis_labels(axes, "Day", "Probability of a change in %")
    theme.title_block(
        axes,
        "An alarm comes late, and the date is found afterwards",
        "One simulated pump; the state is seen only through its vibration",
    )
    return axes.figure, {
        "change": f"day {change}",
        "alarm": f"day {alarm}",
        "dated": f"day {dated}",
    }


@_equation("EQ-SUR-NEAR-004")
def _landscape(x: float, y: float) -> float:
    """Return the height of a made-up landscape with three craters.

    References:
        [EQ-SUR-NEAR-004]. No equation is evaluated.

    """
    total = 3 * (x - 50) + 60 * math.sin(x / 9) * math.cos(y / 11)
    craters = ((45, 55, 22, 900), (78, 25, 11, 500), (20, 18, 8, 350))
    for a, b, size, depth in craters:
        r = math.dist((x, y), (a, b)) / size
        total -= depth * math.exp(-((r / 0.75) ** 4))
        total += 0.45 * depth * math.exp(-(((r - 1) / 0.22) ** 2))
    return total


def _craters() -> tuple[Any, dict[str, str]]:
    """Draw a map from readings along tracks, with the places where it is uncertain.

    References:
        [EQ-SUR-NEAR-003], [EQ-SUR-NEAR-004], [REF-UNCERTIS-REPORTING].

    """
    rng, places = random.Random(1), []
    for _ in range(24):
        start, end = rng.uniform(-10, 110), rng.uniform(-10, 110)
        points = [(start + (end - start) * k / 49, 100 * k / 49) for k in range(50)]
        places += [p for p in points if 0 <= p[0] <= 100]
    readings = [_landscape(*p) + rng.gauss(0, 20) for p in places]
    terrain = replace(fit_neighbour_process(places, readings), close=60)
    grid = [2.5 * k for k in range(41)]
    laws = [[terrain.predict_with_variance((x, y)) for x in grid] for y in grid]
    axes = theme.new_axes(figsize=(6.4, 5.6))
    palette, grey = theme.active_palette(), theme.role_colour("reference")
    levels = [-900 + 150 * k for k in range(10)]
    axes.contourf(
        grid,
        grid,
        [[m for m, _ in row] for row in laws],
        levels=levels,
        cmap=theme.sequential_colormap().reversed(),
        alpha=0.75,
        extend="both",
    )
    axes.contour(
        grid,
        grid,
        [[math.sqrt(v) for _, v in row] for row in laws],
        levels=[60.0],
        colors=grey,
        linewidths=1.3,
        linestyles=[(0, (4, 3))],
    )
    axes.plot(
        *zip(*places, strict=True),
        linestyle="none",
        marker=".",
        markersize=2.2,
        color=palette.ink,
        alpha=0.6,
    )
    axes.set_xlim(0, 100)
    axes.set_ylim(0, 100)
    axes.set_aspect("equal")
    theme.axis_labels(axes, "Distance east in km", "Distance north in km")
    theme.title_block(
        axes,
        "A map knows where nobody has measured",
        "Heights in steps of 150 m, dark is low; dashed: error above 60 m",
    )
    return axes.figure, {"readings": str(len(places)), "limit": "60 m"}


def _faults() -> tuple[Any, dict[str, str]]:
    """Draw the rate of faults over a part of a log.

    References:
        [EQ-PROC-TRIGGER-001], [EQ-PROC-TRIGGER-005], [REF-UNCERTIS-REPORTING].

    """
    truth = TriggeredEvents(rates=(0.05,), followers=((0.45,),), decays=(1 / 3,))
    days, _ = truth.sample(1500, seed=4)
    model = fit_triggered_events(days, end=1500).model
    first, last = 600.0, 800.0
    # Two values at every fault, before and after it, make the jumps upright.
    marks = [first + 0.25 * k for k in range(801)]
    inside = [t for t in days if first <= t <= last]
    points = sorted(
        [(t, len([d for d in days if d < t])) for t in marks + inside]
        + [(t, len([d for d in days if d <= t])) for t in inside]
    )
    rates = [model.intensities(days[:n], at=t)[0] for t, n in points]
    axes = theme.new_axes(figsize=SIZE)
    blue, red = theme.role_colour("observed"), theme.role_colour("model")
    grey = theme.role_colour("reference")
    axes.axhline(model.rates[0], color=grey, linewidth=1.2, linestyle=(0, (4, 3)))
    axes.plot([t for t, _ in points], rates, color=blue, linewidth=1.5)
    axes.plot(
        inside,
        [-0.02] * len(inside),
        linestyle="none",
        marker="o",
        markersize=4,
        color=red,
    )
    theme.direct_labels(
        axes,
        [
            (684.0, 0.024 + model.rates[0], "base rate", grey),
            (684.0, -0.02, "faults", red),
        ],
    )
    axes.set_xlim(first, last)
    axes.set_ylim(-0.045, 1.06 * max(rates))
    axes.set_yticks([0.0, 0.1, 0.2, 0.3])
    theme.axis_labels(axes, "Day", "Faults per day")
    theme.title_block(
        axes,
        "Every fault makes the next days more dangerous",
        "Rate from a fit to 1500 days; each fault raises it for some days",
    )
    rise = model.followers[0][0] * model.decays[0]
    return axes.figure, {
        "days": f"{last - first:.0f} days",
        "rise": f"{rise:.2f} per day",
        "base": f"{model.rates[0]:.3f} per day",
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
    GuideFigure(
        name="where-straight-ways-meet",
        guide="curves-and-surfaces",
        alt=(
            "Straight ways on a flattened ball come together near the opposite point; "
            "the points where neighbouring ways meet form a star with four tips"
        ),
        draw=_meeting,
    ),
    GuideFigure(
        name="band-for-a-curve",
        guide="curves-and-surfaces",
        alt=(
            "Thrust over time with a fitted parabola: the band for the whole curve is "
            "wider than the intervals for single places"
        ),
        draw=_bands,
    ),
    GuideFigure(
        name="turn-per-area",
        guide="round-trips",
        alt=(
            "Lines of equal turn per area over the angles of two booms, with an "
            "ellipse that starts at rest and lies where the values are largest"
        ),
        draw=_swing,
    ),
    GuideFigure(
        name="way-between-laws",
        guide="spaces-of-laws",
        alt=(
            "Two long ellipses that lie across each other, with smaller ones between "
            "them along a bent line; the ellipse of the mean covariance is much larger"
        ),
        draw=_between,
    ),
    GuideFigure(
        name="valley-to-a-limit",
        guide="model-geometry",
        alt=(
            "Lines of equal misfit form a long valley that is open to the right; a way "
            "runs from the fit along the valley to large values of the highest speed"
        ),
        draw=_valley,
    ),
    GuideFigure(
        name="wall-of-an-elbow",
        guide="triangle-surfaces",
        alt=(
            "Unrolled wall of a pipe elbow as a map: the thickness falls towards the "
            "middle of the outside, sixteen readings are spread over the surface"
        ),
        draw=_elbow,
    ),
    GuideFigure(
        name="steps-of-a-thermostat",
        guide="stiff-equations",
        alt=(
            "Lengths of the steps over an hour on a logarithmic scale: after every "
            "switching they fall below a tenth of a second and grow back to minutes, "
            "far above the limit of an explicit method"
        ),
        draw=_thermostat,
    ),
    GuideFigure(
        name="looking-for-cracks",
        guide="fatigue-and-cracks",
        alt=(
            "Probability of a failure against the number of inspections on a "
            "logarithmic scale: with a method that finds small cracks it falls much "
            "faster than with the naked eye"
        ),
        draw=_looking,
    ),
    GuideFigure(
        name="packages-of-instruments",
        guide="whole-numbers-and-several-goals",
        alt=(
            "Worth of all packages of instruments against their mass: the sensible "
            "ones form a staircase, and only a few of its steps can be found with a "
            "price per kilogram"
        ),
        draw=_instruments,
    ),
    GuideFigure(
        name="a-pump-that-wears",
        guide="hidden-states",
        alt=(
            "Probability that a simulated pump is no longer healthy over sixty days: "
            "what was known on each day rises late, and what is known afterwards rises "
            "closer to the true day of the change"
        ),
        draw=_pump,
    ),
    GuideFigure(
        name="three-craters",
        guide="thousands-of-readings",
        alt=(
            "Map of three craters from readings along straight tracks: heights as "
            "filled contours, and dashed lines around the gaps between the tracks "
            "where the error is large"
        ),
        draw=_craters,
    ),
    GuideFigure(
        name="faults-and-their-rate",
        guide="faults-that-cause-faults",
        alt=(
            "Rate of faults over two hundred days: it jumps with every fault and falls "
            "back to the base rate, and faults that come close together push it far "
            "above"
        ),
        draw=_faults,
    ),
]
