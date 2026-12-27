"""Random curves, surfaces, geodesics, round trips and jointed bodies.

References:
    [EQ-GEO-CURVE-001], [EQ-GEO-CURVE-002], [EQ-GEO-SHAPE-003], [EQ-GEO-JACOBI-002],
    [EQ-GEO-CONNECT-003], [EQ-GEO-TURN-001].

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Sequence
from typing import Any

import mpmath
import numpy as np
from scipy import integrate, optimize

from tools.groups_campaign._tally import Tally
from uncertis.dynamics.geometric import BodyPart, JointedBody
from uncertis.numerics import admath
from uncertis.numerics.geometry import (
    Chart,
    Curve,
    GeodesicFlow,
    GeodesicSpread,
    Metric,
    Submanifold,
    cartesian,
    curve_from_curvatures,
    holonomy_angles,
    tensor,
)
from uncertis.numerics.geometry.tensors import UP

Wave = tuple[float, float, float]


def _waves(rng: random.Random) -> list[Wave]:
    """Return amplitudes, frequencies and phases of a smooth function.

    References:
        [EQ-GEO-CURVE-001]. No equation is evaluated.

    """
    return [(rng.gauss(0, 1), rng.uniform(0.3, 1.6), rng.uniform(0, 6)) for _ in "123"]


def _sum(waves: Sequence[Wave], t: Any) -> Any:
    """Return a sum of waves.

    References:
        [EQ-GEO-CURVE-001]. No equation is evaluated.

    """
    return admath.fsum([a * admath.sin(w * t + p) for a, w, p in waves])


def curves(rng: random.Random, count: int) -> Tally:
    """Compare curvatures with determinants in 50 digits, and find curves again.

    References:
        [EQ-GEO-CURVE-001], [EQ-GEO-CURVE-002].

    """
    tally = Tally()
    with mpmath.workdps(50):
        for k in range(count):
            n = rng.randint(3, 5)
            rows, t = [_waves(rng) for _ in range(n)], rng.uniform(-3, 3)
            frame = Curve(lambda s, rows=rows: [_sum(row, s) for row in rows], n).frame(
                t
            )
            slopes = [
                [
                    mpmath.fsum(
                        mpmath.mpf(a)
                        * mpmath.mpf(w) ** m
                        * mpmath.sin(mpmath.mpf(w) * t + p + m * mpmath.pi / 2)
                        for a, w, p in row
                    )
                    for row in rows
                ]
                for m in range(1, n + 1)
            ]
            # Volumes of the first derivatives give all curvatures.
            sizes = [mpmath.mpf(1)]
            for m in range(1, n + 1):
                part = mpmath.matrix(slopes[:m])
                sizes.append(mpmath.sqrt(mpmath.det(part * part.T)))
            exact = [
                sizes[m - 1] * sizes[m + 1] / sizes[m] ** 2 / sizes[1]
                for m in range(1, n)
            ]
            exact[-1] *= mpmath.sign(mpmath.det(mpmath.matrix(slopes)))
            for found, value in zip(frame.curvatures, exact, strict=True):
                off = float(abs(found / value - 1))
                tally.note("curvature, relative error", off)
                tally.expect(off <= 1e-11, f"{k}: curvature off by {off:.1e}")
    for k in range(count // 2):
        # Circles in different planes at once, with a slope for odd dimensions.
        n = rng.randint(3, 5)
        pairs = [
            (rng.uniform(0.3, 2), (i + 1) * rng.uniform(0.7, 1.2))
            for i in range(n // 2)
        ]
        rise = rng.uniform(0.2, 1.0)

        def circles(t: Any, pairs: Any = pairs, rise: float = rise, n: int = n) -> Any:
            """Return a curve whose curvatures are constant.

            References:
                [EQ-GEO-CURVE-001]. No equation is evaluated.

            """
            found = [
                v
                for a, w in pairs
                for v in (a * admath.cos(w * t), a * admath.sin(w * t))
            ]
            return [*found, rise * t] if n % 2 else found

        curve = Curve(circles, n)
        start = curve.frame(0.3)
        again = curve_from_curvatures(
            start.curvatures, 6 * start.speed, point=start.point, frame=start.vectors
        )
        off = max(
            math.dist(again.at(s * start.speed)[0], curve(0.3 + s)) for s in range(1, 7)
        )
        tally.note("curve found again", off)
        tally.expect(off <= 1e-9, f"{k}: curve off by {off:.1e}")
    for k in range(count // 10):
        n = rng.randint(2, 5)
        rows = [_waves(rng) for _ in range(n - 1)]
        found = curve_from_curvatures(
            [lambda s, row=row: _sum(row, s) for row in rows], 5.0
        )

        def bent(s: float, y: Any, rows: Any = rows, n: int = n) -> Any:
            """Return the equations of the frame.

            References:
                [EQ-GEO-CURVE-002].

            """
            values = [sum(a * math.sin(w * s + p) for a, w, p in row) for row in rows]
            skew = np.diag(values, 1) - np.diag(values, -1)
            frame = y[n:].reshape(n, n)
            return np.concatenate([frame[0], (skew @ frame).ravel()])

        reference = integrate.solve_ivp(
            bent,
            (0, 5),
            np.concatenate([np.zeros(n), np.eye(n).ravel()]),
            method="DOP853",
            rtol=1e-13,
            atol=1e-13,
        ).y[:, -1]
        off = math.dist(found.at(5.0)[0], reference[:n])
        tally.note("changing curvatures", off)
        tally.expect(off <= 1e-9, f"{k}: curve off by {off:.1e}")
    return tally


def surfaces(rng: random.Random, count: int) -> Tally:
    """Compare the bending of surfaces with the curvature of their inner metric.

    The reference knows only the lengths inside of the surface: it takes the metric and
    its derivatives in 40 digits.

    References:
        [EQ-GEO-SHAPE-001], [EQ-GEO-SHAPE-003].

    """
    tally = Tally()
    for k in range(count):
        space = rng.randint(3, 5)
        inner = rng.randint(2, space - 1)
        waves = [
            [
                (
                    rng.gauss(0, 1),
                    [rng.gauss(0, 0.8) for _ in range(inner)],
                    rng.uniform(0, 6),
                )
                for _ in range(4)
            ]
            for _ in range(space)
        ]
        u = [rng.uniform(-1, 1) for _ in range(inner)]
        shape = Submanifold(
            lambda x, waves=waves: [
                admath.fsum(
                    [
                        a
                        * admath.sin(
                            admath.fsum([v * w for v, w in zip(x, f, strict=True)]) + p
                        )
                        for a, f, p in row
                    ]
                )
                for row in waves
            ],
            inner,
            space,
        ).shape(u)
        with mpmath.workdps(40):
            exact, size = _inner_curvature(waves, u)
        values = shape.second
        bend = max(abs(v) for h in values for row in h for v in row) ** 2
        off = abs(shape.scalar_curvature - float(exact)) / max(bend, abs(float(exact)))
        tally.note("equation of Gauss, relative error", off)
        tally.note("condition of the tangents", size)
        tally.expect(off <= 1e-10, f"{k}: curvature off by {off:.1e}")
    return tally


def _inner_curvature(waves: Any, u: Sequence[float]) -> tuple[Any, float]:
    """Return the scalar curvature from derivatives of the metric only.

    References:
        [EQ-GEO-SHAPE-003]; the components are those of [EQ-GEO-CURV-001].

    """
    n, every = len(u), range(len(u))
    phases = [
        [
            mpmath.fsum(mpmath.mpf(v) * w for v, w in zip(u, f, strict=True)) + p
            for _, f, p in row
        ]
        for row in waves
    ]

    def part(row: int, *places: int) -> Any:
        """Return a derivative of a coordinate.

        References:
            [EQ-GEO-SHAPE-001].

        """
        order = len(places)
        return mpmath.fsum(
            mpmath.mpf(a)
            * mpmath.fprod(mpmath.mpf(f[i]) for i in places)
            * mpmath.sin(phase + order * mpmath.pi / 2)
            for (a, f, _), phase in zip(waves[row], phases[row], strict=True)
        )

    rows = range(len(waves))
    d1 = {i: [part(r, i) for r in rows] for i in every}
    d2 = {(i, j): [part(r, i, j) for r in rows] for i in every for j in every}
    d3 = {c: [part(r, *c) for r in rows] for c in itertools.product(every, repeat=3)}

    def dot(a: Any, b: Any) -> Any:
        """Return a scalar product.

        References:
            [EQ-GEO-SHAPE-001].

        """
        return mpmath.fsum(p * q for p, q in zip(a, b, strict=True))

    g = mpmath.matrix(n, n)
    for i, j in itertools.product(every, repeat=2):
        g[i, j] = dot(d1[i], d1[j])
    up = g**-1
    # Derivatives of the metric of the first and second order.
    first = {
        (i, j, k): dot(d2[i, k], d1[j]) + dot(d1[i], d2[j, k])
        for i, j, k in itertools.product(every, repeat=3)
    }
    second = {
        (i, j, k, m): dot(d3[i, k, m], d1[j])
        + dot(d2[i, k], d2[j, m])
        + dot(d2[i, m], d2[j, k])
        + dot(d1[i], d3[j, k, m])
        for i, j, k, m in itertools.product(every, repeat=4)
    }
    low = {
        (i, j, k): (first[k, i, j] + first[k, j, i] - first[i, j, k]) / 2
        for i, j, k in itertools.product(every, repeat=3)
    }
    total = mpmath.mpf(0)
    for i, j, k, m in itertools.product(every, repeat=4):
        value = (
            second[i, m, j, k]
            + second[j, k, i, m]
            - second[i, k, j, m]
            - second[j, m, i, k]
        ) / 2
        value += mpmath.fsum(
            up[a, b] * (low[j, k, a] * low[i, m, b] - low[j, m, a] * low[i, k, b])
            for a in every
            for b in every
        )
        # R_ijkm contracted over i with k, and j with m.
        total += up[i, k] * up[j, m] * value
    return total, float(mpmath.cond(g))


def _ball(radius: float) -> Callable[[Sequence[Any]], Any]:
    """Return the size of a sphere in coordinates that are projected from a pole.

    References:
        [EQ-GEO-JACOBI-002]. No equation is evaluated.

    """

    def size(x: Sequence[Any]) -> Any:
        """Return the common factor of all components.

        References:
            [EQ-GEO-JACOBI-002]. No equation is evaluated.

        """
        square = radius * radius + admath.fsum([v * v for v in x])
        return 4 * radius**4 / square**2

    return size


def spreading(rng: random.Random, count: int) -> Tally:
    """Find the conjugate points of random products of spheres.

    A geodesic of a product runs through both factors at once. In a sphere with the
    dimension ``d`` it has conjugate points of the multiplicity ``d - 1`` after every
    half circle.

    References:
        [EQ-GEO-JACOBI-002], [EQ-GEO-JACOBI-003].

    """
    tally = Tally()
    for k in range(count):
        dims = [rng.randint(2, 3) for _ in range(rng.randint(1, 2))]
        radii = [rng.uniform(0.5, 2.0) for _ in dims]
        places = list(itertools.accumulate([0, *dims]))
        factors = [_ball(r) for r in radii]
        n = places[-1]

        def table(
            x: Any, places: Any = places, factors: Any = factors, n: int = n
        ) -> Any:
            """Return the metric of the product.

            References:
                [EQ-GEO-JACOBI-002]. No equation is evaluated.

            """
            sizes = [
                size
                for a, b, factor in zip(places, places[1:], factors, strict=False)
                for size in [factor(x[a:b])] * (b - a)
            ]
            return [
                [sizes[i] if i == j else 0.0 * x[0] for j in range(n)] for i in range(n)
            ]

        metric = Metric(cartesian(n), table)
        x = [rng.gauss(0, 0.4) for _ in range(n)]
        v = [rng.gauss(0, 1) for _ in range(n)]
        speeds = []
        for a, b, factor, r in zip(places, places[1:], factors, radii, strict=False):
            size = math.sqrt(float(factor(x[a:b])))
            speeds.append(size * math.hypot(*v[a:b]) / r)
        duration = rng.uniform(1.2, 2.6) * math.pi / max(speeds)
        exact: list[tuple[float, int]] = []
        for speed, d in zip(speeds, dims, strict=True):
            turn = 1
            while turn * math.pi / speed < duration:
                exact.append((turn * math.pi / speed, d - 1))
                turn += 1
        exact.sort()
        try:
            spread = GeodesicSpread(
                GeodesicFlow(metric), tensor(metric.chart, x, UP, v), duration
            )
        except ArithmeticError:
            # The way leads close to the pole, where the coordinates end.
            tally.outcomes["way through the pole of the coordinates"] += 1
            continue
        found = [(p.time, p.multiplicity) for p in spread.conjugate_points()]
        same = [m for _, m in found] == [m for _, m in exact]
        tally.expect(same, f"{k}: {found} instead of {exact}")
        tally.outcomes[f"{len(exact)} conjugate points"] += 1
        if same:
            for (a, _), (b, _) in zip(found, exact, strict=True):
                off = abs(a - b) / duration
                tally.note("conjugate point, relative error", off)
                tally.expect(off <= 1e-10, f"{k}: conjugate point off by {off:.1e}")
    return tally


def shortest(rng: random.Random, count: int) -> Tally:
    """Look for shorter ways between the ends of geodesics on ellipsoids.

    The reference starts geodesics in 720 directions with its own integrator and keeps
    the shortest one that reaches the end.

    References:
        [EQ-GEO-JACOBI-002].

    """
    tally = Tally()
    for k in range(count):
        axes = [rng.uniform(0.6, 1.6) for _ in range(3)]
        x = (rng.uniform(0.7, 2.4), rng.uniform(-3, 3))
        angle = rng.uniform(0, math.tau)
        metric = Metric.induced(_ellipsoid(axes).map)
        flow = GeodesicFlow(metric)
        start = tensor(metric.chart, x, UP, (math.cos(angle), math.sin(angle)))
        speed = float(metric.size(start))
        duration = rng.uniform(1.5, 5.0) / speed
        try:
            spread = GeodesicSpread(flow, start, duration)
        except ArithmeticError:
            tally.outcomes["way through the pole of the coordinates"] += 1
            continue
        points = spread.conjugate_points()
        way = _Ellipsoid(axes)
        first, side = way.frame(x, (math.cos(angle), math.sin(angle)))
        length = duration * speed
        # The same points from the equation y'' + K y = 0.
        zeros = way.zeros(first, side, length)
        same = len(zeros) == len(points)
        tally.expect(
            same, f"{k}: {len(points)} conjugate points instead of {len(zeros)}"
        )
        if same:
            for a, b in zip(points, zeros, strict=True):
                off = abs(a.time * speed - b) / length
                tally.note("conjugate point, relative error", off)
                tally.expect(off <= 1e-9, f"{k}: conjugate point off by {off:.1e}")
        least = way.least(first, side, length)
        if points:
            before = points[0].time / duration
            tally.outcomes["called not the shortest"] += 1
            tally.note("shortest way against the geodesic", least / length)
            holds = least < length or before > 0.99
            tally.expect(holds, f"{k}: called not the shortest, but it is")
        elif least < length * (1.0 - 1e-9):
            # Two ways of another kind: no statement was made about them.
            tally.outcomes["no conjugate point, still not the shortest"] += 1
        else:
            tally.outcomes["shortest"] += 1
    return tally


def _ellipsoid(axes: Sequence[float]) -> Submanifold:
    """Return an ellipsoid with two angles as parameters.

    References:
        [EQ-GEO-JACOBI-002]. No equation is evaluated.

    """
    a, b, c = axes
    return Submanifold(
        lambda u: (
            a * admath.sin(u[0]) * admath.cos(u[1]),
            b * admath.sin(u[0]) * admath.sin(u[1]),
            c * admath.cos(u[0]),
        ),
        2,
        3,
    )


class _Ellipsoid:
    """Geodesics of an ellipsoid as motions of a point in space.

    References:
        [EQ-GEO-JACOBI-001].

    """

    def __init__(self, axes: Sequence[float]) -> None:
        """Store the inverse squares of the axes.

        References:
            [EQ-GEO-JACOBI-001]. No equation is evaluated.

        """
        self.axes = np.array(axes)
        self.w = 1.0 / self.axes**2

    def frame(self, x: Sequence[float], v: Sequence[float]) -> tuple[Any, Any]:
        """Return a point in space and the unit vector along a direction.

        References:
            [EQ-GEO-JACOBI-001]. No equation is evaluated.

        """
        (s, c), (p, q) = (
            (math.sin(x[0]), math.cos(x[0])),
            (math.sin(x[1]), math.cos(x[1])),
        )
        point = self.axes * np.array([s * q, s * p, c])
        one = self.axes * np.array([c * q, c * p, -s])
        two = self.axes * np.array([-s * p, s * q, 0.0])
        way = v[0] * one + v[1] * two
        return point, way / np.linalg.norm(way)

    def rates(self, y: Any) -> Any:
        """Return the motion of a point that stays on the surface, for many at once.

        References:
            [EQ-GEO-JACOBI-001].

        """
        p, v = y[..., :3], y[..., 3:]
        normal = self.w * p
        push = np.sum(self.w * v * v, axis=-1, keepdims=True)
        push = push / np.sum(normal * normal, axis=-1, keepdims=True)
        return np.concatenate([v, -push * normal], axis=-1)

    def curvature(self, p: Any) -> Any:
        """Return the curvature of the surface at a point.

        References:
            [EQ-GEO-JACOBI-001].

        """
        size = float(np.sum((self.w * p) ** 2))
        return float(np.prod(self.w)) / size**2

    def zeros(self, point: Any, way: Any, length: float) -> list[float]:
        """Return the zeros of the distance to a neighbour.

        References:
            [EQ-GEO-JACOBI-001].

        """

        def rhs(_: float, y: Any) -> Any:
            """Return the motion with the distance and its rate.

            References:
                [EQ-GEO-JACOBI-001].

            """
            return np.concatenate(
                [self.rates(y[:6]), [y[7], -self.curvature(y[:3]) * y[6]]]
            )

        found = integrate.solve_ivp(
            rhs,
            (0, length),
            np.concatenate([point, way, [0.0, 1.0]]),
            method="DOP853",
            rtol=1e-13,
            atol=1e-13,
            dense_output=True,
        )
        grid = np.linspace(1e-3 * length, length, 400)
        values = found.sol(grid)[6]
        return [
            float(
                optimize.brentq(
                    lambda s: found.sol(s)[6], grid[i], grid[i + 1], xtol=1e-13
                )
            )
            for i in range(399)
            if values[i] * values[i + 1] < 0
        ]

    def least(self, point: Any, way: Any, length: float) -> float:
        """Return the length of the shortest geodesic between the ends of a given one.

        Between two directions whose geodesics pass the end on different sides there is
        one that hits it.

        References:
            [EQ-GEO-JACOBI-002].

        """
        normal = self.w * point
        other = np.cross(normal / np.linalg.norm(normal), way)
        steps, many = 400, 720
        h = length / steps
        angles = np.arange(many) * math.tau / many
        states = np.empty((many, 6))
        states[:, :3] = point
        states[:, 3:] = np.outer(np.cos(angles), way) + np.outer(np.sin(angles), other)
        course = [states]
        for _ in range(steps + 4):
            y = course[-1]
            k1 = self.rates(y)
            k2 = self.rates(y + h / 2 * k1)
            k3 = self.rates(y + h / 2 * k2)
            k4 = self.rates(y + h * k3)
            course.append(y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        states = np.array(course)
        end = self._miss((0.0, length), point, way, other, np.zeros(3))
        gap = end - states[:, :, :3]
        away = np.linalg.norm(gap, axis=-1)
        across = np.cross(self.w * states[:, :, :3], states[:, :, 3:])
        side = np.sign(np.sum(gap * across, axis=-1))
        inner = away[1:-1]
        near = (inner <= away[:-2]) & (inner <= away[2:]) & (inner < 0.3)
        passes: list[list[int]] = [[] for _ in range(many)]
        for s, d in np.argwhere(near):
            passes[d].append(int(s) + 1)
        best = length
        for d in range(many):
            after = (d + 1) % many
            for s, r in itertools.product(passes[d], passes[after]):
                if abs(s - r) <= 6 and side[s, d] != side[r, after]:
                    start = [(d + 0.5) * math.tau / many, 0.5 * (s + r) * h]
                    found = optimize.least_squares(
                        self._miss, start, args=(point, way, other, end), xtol=1e-13
                    )
                    if np.linalg.norm(found.fun) < 1e-8 and found.x[1] > 0.0:
                        best = min(best, float(found.x[1]))
        return best

    def _miss(self, z: Any, point: Any, way: Any, other: Any, end: Any) -> Any:
        """Return the distance vector to the end for a direction and a length.

        References:
            [EQ-GEO-JACOBI-002].

        """
        begin = np.concatenate([point, math.cos(z[0]) * way + math.sin(z[0]) * other])
        last = integrate.solve_ivp(
            lambda _, y: self.rates(y),
            (0, z[1]),
            begin,
            method="DOP853",
            rtol=1e-12,
            atol=1e-12,
        )
        return last.y[:3, -1] - end


def round_trips(rng: random.Random, count: int) -> Tally:
    """Compare the turn of a round trip with the enclosed curvature.

    References:
        [EQ-GEO-CONNECT-003].

    """
    tally = Tally()
    zero = 0.0

    def hill(x: Any) -> Any:
        """Return the metric of the graph of ``exp(-x^2 - 2 y^2)``.

        References:
            [EQ-GEO-CONNECT-003]. No equation is evaluated.

        """
        z = admath.exp(-x[0] * x[0] - 2 * x[1] * x[1])
        p, q = -2 * x[0] * z, -4 * x[1] * z
        return [[1 + p * p, p * q], [p * q, 1 + q * q]]

    def hill_density(x: Any, y: Any) -> Any:
        """Return curvature times area for the hill.

        References:
            [EQ-GEO-CONNECT-003].

        """
        z = np.exp(-x * x - 2 * y * y)
        p, q = -2 * x * z, -4 * y * z
        r, s, t = (4 * x * x - 2) * z, 8 * x * y * z, (16 * y * y - 4) * z
        return (r * t - s * s) / (1 + p * p + q * q) ** 1.5

    # Metric, curvature times area, and a range for the center.
    cases = {
        "sphere": (
            lambda x: [
                [1.0 + zero * x[0], zero * x[0]],
                [zero * x[0], admath.sin(x[0]) ** 2],
            ],
            lambda x, y: np.sin(x),
            ((0.9, 2.2), (-1, 1)),
        ),
        "saddle plane": (
            lambda x: [[1 / x[1] ** 2, zero * x[0]], [zero * x[0], 1 / x[1] ** 2]],
            lambda x, y: -1 / y**2,
            ((-1, 1), (1.0, 3.0)),
        ),
        "ring": (
            lambda x: [
                [1.0 + zero * x[0], zero * x[0]],
                [zero * x[0], (2 + admath.cos(x[0])) ** 2],
            ],
            lambda x, y: np.cos(x),
            ((-3, 3), (-1, 1)),
        ),
        "soap film": (
            lambda x: [
                [admath.cosh(x[0]) ** 2, zero * x[0]],
                [zero * x[0], admath.cosh(x[0]) ** 2],
            ],
            lambda x, y: -1 / np.cosh(x) ** 2,
            ((-1, 1), (-1, 1)),
        ),
        "hill": (hill, hill_density, ((-0.8, 0.8), (-0.8, 0.8))),
    }
    nodes, weights = np.polynomial.legendre.leggauss(60)
    nodes, weights = 0.5 * (nodes + 1), 0.5 * weights
    for k in range(count):
        name = list(cases)[k % len(cases)]
        table, density, ranges = cases[name]
        metric = Metric(Chart("surface", ("x", "y")), table)
        center = [rng.uniform(*r) for r in ranges]
        size = rng.uniform(0.05, 0.6)
        waves = [
            (m, rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12)) for m in (1, 2, 3)
        ]
        way = rng.choice([-1, 1])

        def radius(
            t: Any, sine: Any, cosine: Any, size: float = size, waves: Any = waves
        ) -> Any:
            """Return the distance of the loop from its center.

            References:
                [EQ-GEO-CONNECT-003]. No equation is evaluated.

            """
            return size * (
                1 + sum(a * cosine(m * t) + b * sine(m * t) for m, a, b in waves)
            )

        def loop(
            t: Any, center: Any = center, way: int = way, radius: Any = radius
        ) -> Any:
            """Return the closed curve.

            References:
                [EQ-GEO-CONNECT-003]. No equation is evaluated.

            """
            t = way * t
            r = radius(t, admath.sin, admath.cos)
            return (center[0] + r * admath.cos(t), center[1] + r * admath.sin(t))

        (found,) = holonomy_angles(metric, loop, math.tau)
        t = np.arange(400) * math.tau / 400
        r = radius(t, np.sin, np.cos)
        x = center[0] + np.outer(nodes, r * np.cos(t))
        y = center[1] + np.outer(nodes, r * np.sin(t))
        inside = density(x, y) * np.outer(nodes * weights, r * r)
        exact = way * float(np.sum(inside)) * math.tau / 400
        off = abs(math.remainder(found - exact, math.tau))
        tally.outcomes[name] += 1
        tally.note("angle, error", off)
        tally.expect(off <= 1e-9, f"{k}: {name}: angle off by {off:.1e}")
    return tally


def _rotation(
    axis: Sequence[float], angle: Any, sine: Any, cosine: Any
) -> list[list[Any]]:
    """Return the rotation about an axis.

    References:
        [EQ-GEO-TURN-001].

    """
    x, y, z = axis
    s, c = sine(angle), cosine(angle)
    d = 1 - c
    return [
        [c + x * x * d, x * y * d - z * s, x * z * d + y * s],
        [y * x * d + z * s, c + y * y * d, y * z * d - x * s],
        [z * x * d - y * s, z * y * d + x * s, c + z * z * d],
    ]


def _random_body(rng: random.Random, joints: int) -> tuple[JointedBody, list[Any]]:
    """Return a body with arms on random axes, and points that stand for it.

    References:
        [EQ-GEO-TURN-001].

    """
    arms = []
    for j in range(joints):
        axis = np.array([rng.gauss(0, 1) for _ in range(3)])
        at, out, *cloud = (
            np.array([rng.uniform(-size, size) for _ in range(3)])
            for size in (0.5, 0.7, 0.3, 0.3, 0.3, 0.3)
        )
        arm = (axis / np.linalg.norm(axis), at, out, j)
        arms.append(_cloud(np.array(cloud), rng.uniform(0.5, 5.0), arm))
    base = np.array([[rng.uniform(-0.6, 0.6) for _ in range(3)] for _ in range(4)])
    parts = [_cloud(base, rng.uniform(2, 20), None), *arms]
    return JointedBody([p[0] for p in parts], joints), parts


def _cloud(points: Any, mass: float, arm: Any) -> tuple[BodyPart, float, Any, Any]:
    """Return a part and points that have the same mass, center and inertia.

    References:
        [EQ-GEO-TURN-001].

    """
    # Every point has a partner on the other side, so that the center is at zero.
    points = np.concatenate([points, -points])
    inertia = np.einsum("ij,ij", points, points) * np.eye(3) - points.T @ points
    inertia *= mass / len(points)
    if arm is None:
        return BodyPart(mass, inertia.tolist(), (0, 0, 0)), mass, points, None
    axis, at, out, joint = arm

    def position(q: Any) -> list[Any]:
        """Return the center of the part.

        References:
            [EQ-GEO-TURN-001].

        """
        rows = _rotation(axis.tolist(), q[joint], admath.sin, admath.cos)
        return [
            float(at[i]) + admath.fsum([rows[i][j] * float(out[j]) for j in range(3)])
            for i in range(3)
        ]

    part = BodyPart(
        mass,
        inertia.tolist(),
        position,
        lambda q: _rotation(axis.tolist(), q[joint], admath.sin, admath.cos),
    )
    return part, mass, points, arm


class _Points:
    """Points with a mass that move with the joints of a body.

    References:
        [EQ-GEO-TURN-001].

    """

    def __init__(self, parts: Sequence[Any], course: Callable[[Any], Any]) -> None:
        """Store the parts and the joints as functions of a complex time.

        References:
            [EQ-GEO-TURN-001]. No equation is evaluated.

        """
        self.parts, self.course = parts, course
        self.masses = np.concatenate(
            [np.full(len(points), mass / len(points)) for _, mass, points, _ in parts]
        )

    def motion(self, t: float) -> tuple[Any, Any]:
        """Return places about the center of mass and speeds, in the axes of the base.

        References:
            [EQ-GEO-TURN-001].

        """
        # A step along the imaginary axis gives the speed without a difference.
        q = self.course(t + 1e-20j)
        found = []
        for _, _, points, arm in self.parts:
            if arm is None:
                found += list(points.astype(complex))
            else:
                axis, at, out, joint = arm
                turn = np.array(_rotation(axis, q[joint], np.sin, np.cos))
                found += [at + turn @ (out + p) for p in points]
        spots = np.array(found)
        spots = spots - self.masses @ spots / self.masses.sum()
        return spots.real, spots.imag * 1e20

    def rate(self, t: float) -> Any:
        """Return the rate of the base for which nothing turns as a whole.

        References:
            [EQ-GEO-TURN-001].

        """
        s, v = self.motion(t)
        inertia = np.einsum("i,ij,ij", self.masses, s, s) * np.eye(3)
        inertia -= np.einsum("i,ij,ik->jk", self.masses, s, s)
        return np.linalg.solve(inertia, -self.masses @ np.cross(s, v))

    def attitude(self, duration: float) -> Any:
        """Return the attitude after some time.

        References:
            [EQ-GEO-TURN-001].

        """

        def rhs(t: float, y: Any) -> Any:
            """Return the rate of the attitude.

            References:
                [EQ-GEO-TURN-001].

            """
            a, b, c = self.rate(t)
            skew = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
            return (y.reshape(3, 3) @ skew).ravel()

        found = integrate.solve_ivp(
            rhs,
            (0, duration),
            np.eye(3).ravel(),
            method="DOP853",
            rtol=1e-12,
            atol=1e-12,
        )
        return found.y[:, -1].reshape(3, 3)


def turning(rng: random.Random, count: int) -> Tally:
    """Compare the turn of random bodies with a simulation of points with a mass.

    Every part is replaced by eight points with the same mass, center and inertia. The
    reference moves the points and keeps their angular momentum at zero.

    References:
        [EQ-GEO-TURN-001].

    """
    tally = Tally()
    for k in range(count):
        joints = rng.randint(1, 4)
        body, parts = _random_body(rng, joints)
        waves = [[(0.5 * a, w, p) for a, w, p in _waves(rng)] for _ in range(joints)]
        points = _Points(
            parts,
            lambda t, waves=waves: [
                sum(a * np.sin(w * t + p) for a, w, p in row) for row in waves
            ],
        )
        t = rng.uniform(0, 3)
        speeds = [sum(a * w * math.cos(w * t + p) for a, w, p in row) for row in waves]
        rate = (
            np.array(body.base_rates([float(_sum(row, t)) for row in waves])) @ speeds
        )
        s, v = points.motion(t)
        moved = np.cross(rate, s) + v
        sizes = np.linalg.norm(s, axis=1) * np.linalg.norm(moved, axis=1)
        off = float(np.linalg.norm(points.masses @ np.cross(s, moved)))
        off /= float(points.masses @ sizes)
        tally.note("angular momentum, relative", off)
        tally.expect(off <= 1e-12, f"{k}: angular momentum {off:.1e}")
        found = np.array(
            body.attitude_after(
                lambda t, waves=waves: [_sum(row, t) for row in waves], 3.0
            )
        )
        off = float(np.max(np.abs(found - points.attitude(3.0))))
        tally.note("attitude, error", off)
        tally.expect(off <= 1e-8, f"{k}: attitude off by {off:.1e}")
    return tally


def plans(rng: random.Random, count: int) -> Tally:
    """Plan random turns with three arms and follow the plans with the points.

    References:
        [EQ-GEO-TURN-003].

    """
    tally = Tally()
    for k in range(count):
        body, parts = _random_body(rng, 3)
        q = [rng.uniform(-1, 1) for _ in range(3)]
        axis = np.array([rng.gauss(0, 1) for _ in range(3)])
        turn = axis / np.linalg.norm(axis) * rng.uniform(0.01, 0.2)
        try:
            plan = body.plan_turn(q, turn.tolist(), loops=6)
        except ArithmeticError:
            tally.outcomes["refused: too large for six loops"] += 1
            continue
        tally.outcomes["planned"] += 1
        # The path is an ellipse; two of its points give both of its vectors.
        half = np.array(plan.path(math.pi), float)
        two = 0.5 * (half - q)
        one = np.array(plan.path(0.5 * math.pi), float) - q - two
        points = _Points(
            parts, lambda t, q=q, a=one, b=two: q + a * np.sin(t) + b * (1 - np.cos(t))
        )
        for t in (0.0, 1.0, plan.duration):
            off = math.dist(map(float, plan.path(t)), np.real(points.course(t)))
            tally.expect(off <= 1e-12, f"{k}: the path is no ellipse")
        found = points.attitude(plan.duration)
        angle = float(np.linalg.norm(turn))
        a, b, c = turn / angle
        skew = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
        exact = np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * skew @ skew
        off = float(np.max(np.abs(found - exact)))
        tally.note("attitude after the plan, error", off)
        tally.note("largest motion of a joint", max(plan.reach))
        tally.expect(off <= 1e-8, f"{k}: attitude off by {off:.1e}")
    return tally
