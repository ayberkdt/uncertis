"""Surfaces made of triangles: topology, tones, shortest ways, flows and fields.

References:
    [EQ-NUM-SURFACE-002], [EQ-NUM-SURFLAP-002], [EQ-NUM-SURFDIST-001],
    [EQ-NUM-SURFHODGE-001], [EQ-PROC-SURFFIELD-001], [EQ-PROC-SURFFIELD-002].

"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

import numpy as np
from scipy import linalg
from scipy.special import eval_legendre

from tools.groups_campaign._tally import Tally
from uncertis.numerics.surfaces import (
    TriangleSurface,
    circulations,
    edge_flow,
    flow_parts,
    surface_distances,
    surface_spectrum,
)
from uncertis.stats.processes import SurfaceField


def _note(tally: Tally, name: str, value: float, limit: float = math.inf) -> None:
    """Store a number and compare it with its limit.

    References:
        [EQ-NUM-SURFACE-002]. No equation is evaluated.

    """
    tally.note(name, value)
    if limit < math.inf:
        tally.expect(value <= limit, f"{name}: {value:.2e}")


def _rough(rng: random.Random, kind: int, size: float) -> tuple[TriangleSurface, Any]:
    """Return a random surface with its numbers of handles and borders.

    References:
        [EQ-NUM-SURFACE-001]. The points of a regular surface are moved.

    """
    small = rng.randint(3, 4), rng.randint(3, 5)
    if kind == 0:
        base, shape = TriangleSurface.sphere(0), (0, 0)
    elif kind == 1:
        base, shape = TriangleSurface.torus(1.0, 0.6, *small), (1, 0)
    elif kind == 2:
        base = TriangleSurface.grid(
            lambda u, v: (u, v, 0.0), range(small[0]), range(small[1])
        )
        shape = (0, 1)
    else:
        base = TriangleSurface.grid(
            lambda u, v: ((1 + 0.4 * u) * math.cos(v), (1 + 0.4 * u) * math.sin(v), u),
            range(small[0] - 1),
            [math.tau * k / small[1] for k in range(small[1])],
            closed=(False, True),
        )
        shape = (0, 2)
    points = [tuple(v + rng.gauss(0, size) for v in p) for p in base.points]
    return TriangleSurface(points, base.triangles), shape


def topology(rng: random.Random, count: int) -> Tally:
    """Check the theorem of Gauss and Bonnet on rough surfaces.

    References:
        [EQ-NUM-SURFACE-002].

    """
    tally = Tally()
    for k in range(count):
        surface, (handles, borders) = _rough(rng, k % 4, 0.25)
        euler = 2 - 2 * handles - borders
        total = math.fsum(surface.missing_angles)
        _note(tally, "missing angles", abs(total - math.tau * euler), 1e-10)
        tally.expect(surface.handles == handles, "handles")
        tally.expect(len(surface.borders) == borders, "borders")
        corners = np.array(surface.points)[np.array(surface.triangles)]
        sides = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        area = 0.5 * np.linalg.norm(sides, axis=1).sum()
        _note(tally, "areas of the points", abs(sum(surface.point_areas) / area - 1))
    return tally


def _matrices(surface: TriangleSurface) -> tuple[Any, Any, Any]:
    """Return the matrices of the gradients, the exact and the joined masses.

    References:
        [EQ-NUM-SURFLAP-001]; from the gradients of the hat functions.

    """
    size = len(surface.points)
    places = np.array(surface.points)
    slopes, exact, joined = (np.zeros((size, size)) for _ in range(3))
    for triangle in surface.triangles:
        index = np.ix_(triangle, triangle)
        p = places[list(triangle)]
        frame = np.linalg.qr(np.stack([p[1] - p[0], p[2] - p[0]], axis=1))[0]
        flat = np.column_stack([(p - p[0]) @ frame, np.ones(3)])
        # Each hat function is one at a corner and zero at the others.
        gradients = np.linalg.inv(flat)[:2].T
        area = 0.5 * abs(np.linalg.det(flat))
        slopes[index] += area * gradients @ gradients.T
        exact[index] += area / 12.0 * (np.ones((3, 3)) + np.eye(3))
        joined[index] += area / 3.0 * np.eye(3)
    return slopes, exact, joined


def tones(rng: random.Random, count: int) -> Tally:
    """Compare tones with a dense solver, and measure the order on the sphere.

    References:
        [EQ-NUM-SURFLAP-002].

    """
    tally = Tally()
    for k in range(count):
        surface, _ = _rough(rng, k % 4, 0.15)
        slopes, exact, joined = _matrices(surface)
        values = linalg.eigh(slopes, 0.5 * (exact + joined), eigvals_only=True)
        found = surface_spectrum(surface, 5)
        gaps = np.abs(np.array(found.values) - values[:5]) / values[4]
        _note(tally, "dense solver", float(gaps.max()), 1e-7)
        outside = np.abs(np.array(found.values) - values[:5]) - np.array(found.errors)
        _note(tally, "outside of the bound", float(outside.max()) / values[4], 1e-12)
    errors = []
    for level in (2, 3, 4):
        values = np.array(surface_spectrum(TriangleSurface.sphere(level), 16).values)
        errors.append(
            [values[n * n : (n + 1) ** 2].max() - n * (n + 1.0) for n in (1, 2, 3)]
        )
    for tone, column in enumerate(zip(*errors, strict=True), 1):
        orders = [math.log2(a / b) for a, b in itertools.pairwise(column)]
        _note(tally, f"order from 162 to 642 points, l = {tone}", orders[0])
        _note(tally, f"order from 642 to 2,562 points, l = {tone}", orders[1])
        _note(tally, f"error with 2,562 points, l = {tone}", float(column[-1]))
        # The third tone is too fine for 162 points.
        for order in orders if tone < 3 else orders[1:]:
            tally.expect(1.8 <= order <= 2.2, f"order on the sphere: {order:.2f}")
    return tally


def _unfolded(surface: TriangleSurface) -> Any:
    """Return all distances by following every sequence of triangles.

    A shortest way meets every triangle at most once. The cone of straight lines from a
    point is split at every corner that it meets; nothing else is left out. Ways over
    several points are joined at the end.

    References:
        [EQ-NUM-SURFDIST-001]; the reference knows no rule for dropping rays.

    """
    size = len(surface.points)
    places = [np.array(p) for p in surface.points]
    length = {}
    for i, j in surface.edges:
        length[i, j] = length[j, i] = float(np.linalg.norm(places[i] - places[j]))
    beyond = {}
    for number, (a, b, c) in enumerate(surface.triangles):
        beyond.update({(a, b): (c, number), (b, c): (a, number), (c, a): (b, number)})
    table = np.full((size, size), math.inf)
    np.fill_diagonal(table, 0.0)
    for (i, j), value in length.items():
        table[i, j] = value

    def cross(p: Any, q: Any) -> float:
        """Return the turn from one direction to another.

        References:
            [EQ-NUM-SURFDIST-001].

        """
        return p[0] * q[1] - p[1] * q[0]

    def follow(
        start: int, a: int, b: int, one: Any, two: Any, low: Any, high: Any, used: Any
    ) -> None:
        """Unfold the triangle beyond the side from ``a`` to ``b``.

        References:
            [EQ-NUM-SURFDIST-001].

        """
        # The triangle beyond has the side in the other direction.
        found = beyond.get((b, a))
        if found is None or found[1] in used:
            return
        c, number = found
        side = (two[0] - one[0], two[1] - one[1])
        whole = length[a, b]
        along = (whole**2 + length[a, c] ** 2 - length[b, c] ** 2) / (2 * whole)
        up = math.sqrt(max(length[a, c] ** 2 - along**2, 0.0))
        ex = side[0] / whole, side[1] / whole
        # The new corner lies on the other side than the start.
        third = one[0] + along * ex[0] + up * ex[1], one[1] + along * ex[1] - up * ex[0]
        if cross(low, third) >= 0.0 and cross(third, high) >= 0.0:
            table[start, c] = min(table[start, c], math.hypot(*third))
        more = used | {number}
        for p, q, s, t in ((a, c, one, third), (c, b, third, two)):
            left = s if cross(low, s) > 0.0 else low
            right = t if cross(t, high) > 0.0 else high
            if cross(left, right) > 0.0:
                follow(start, p, q, s, t, left, right, more)

    for number, triangle in enumerate(surface.triangles):
        for k in range(3):
            start, a, b = (triangle[(k + s) % 3] for s in range(3))
            one = length[start, a], 0.0
            first = (one[0] ** 2 + length[start, b] ** 2 - length[a, b] ** 2) / (
                2 * one[0]
            )
            two = first, math.sqrt(max(length[start, b] ** 2 - first**2, 0.0))
            follow(start, a, b, one, two, one, two, frozenset({number}))
    for middle in range(size):
        table = np.minimum(table, table[:, middle : middle + 1] + table[middle])
    return table


def distances(rng: random.Random, count: int) -> Tally:
    """Compare distances with those by all sequences of triangles.

    References:
        [EQ-NUM-SURFDIST-001].

    """
    tally = Tally()
    for k in range(count):
        surface, _ = _rough(rng, k % 4, rng.choice((0.1, 0.3)))
        exact = _unfolded(surface)
        size = len(surface.points)
        for start in range(size):
            found = surface_distances(surface, start)
            gaps = np.abs(np.array(found.distances) - exact[start])
            _note(tally, "distances", float(gaps.max() / exact[start].max()), 1e-9)
            for point in range(size):
                line = found.path(point)
                way = math.fsum(math.dist(a, b) for a, b in itertools.pairwise(line))
                _note(tally, "lengths of the ways", abs(way - found.distances[point]))
        sums = 2 * math.pi - np.array(surface.missing_angles)
        tally.outcomes["points with more than a full angle"] += int(
            (sums > math.tau).sum()
        )
        tally.outcomes["pairs of points"] += size * (size - 1)
    return tally


def flows(rng: random.Random, count: int) -> Tally:
    """Check the three parts of random flows.

    References:
        [EQ-NUM-SURFHODGE-001], [EQ-NUM-SURFHODGE-002].

    """
    tally = Tally()
    for k in range(count):
        surface, (handles, borders) = _rough(rng, k % 4, 0.2)
        size = 2 * handles + max(borders - 1, 0)
        tally.expect(len(circulations(surface)) == size, "dimension")
        flow = np.array([rng.gauss(0, 1) for _ in surface.edges])
        found = flow_parts(surface, flow.tolist())
        parts = [np.array(p) for p in (found.slope, found.whirl, found.circulation)]
        _note(tally, "sum of the parts", float(np.abs(sum(parts) - flow).max()))
        # Products of the fields at the middles of the sides, exact for squares.
        place = {edge: n for n, edge in enumerate(surface.edges)}
        points = np.array(surface.points)
        table = np.zeros((3, 3))
        for triangle in surface.triangles:
            p = points[list(triangle)]
            frame = np.linalg.qr(np.stack([p[1] - p[0], p[2] - p[0]], axis=1))[0]
            flat = np.column_stack([(p - p[0]) @ frame, np.ones(3)])
            gradients, area = np.linalg.inv(flat)[:2].T, 0.5 * abs(np.linalg.det(flat))
            fields = np.zeros((3, 3, 2))
            for one, two in ((0, 1), (1, 2), (2, 0)):
                i, j = triangle[one], triangle[two]
                sign = 1.0 if i < j else -1.0
                for m, weights in enumerate(0.5 * (1.0 - np.eye(3))):
                    field = (
                        weights[one] * gradients[two] - weights[two] * gradients[one]
                    )
                    for n, part in enumerate(parts):
                        value = sign * part[place[min(i, j), max(i, j)]]
                        fields[n, m] += value * field
            table += area / 3.0 * np.einsum("nmx,kmx->nk", fields, fields)
        shares = np.diag(table) / table.sum()
        _note(tally, "shares", float(np.abs(shares - np.array(found.shares)).max()))
        off = np.abs(table - np.diag(np.diag(table))).max() / np.trace(table)
        _note(tally, "products of two parts", float(off), 1e-10)
        u = np.array([rng.gauss(0, 1) for _ in surface.points])
        slope = [u[b] - u[a] for a, b in surface.edges]
        again = flow_parts(surface, slope)
        # A slope has neither whirls nor circulation.
        _note(tally, "share of the slope of a potential", abs(again.shares[0] - 1.0))
        gap = np.array(again.potential) - u
        _note(tally, "potential", float(np.ptp(gap)))
    wind = TriangleSurface.torus(3.0, 1.0, 36, 18)
    around = [
        (-y / (x * x + y * y), x / (x * x + y * y), 0.0) for x, y, _ in wind.points
    ]
    share = flow_parts(wind, edge_flow(wind, around)).shares[2]
    _note(tally, "circulation of a wind around a ring", share)
    return tally


def fields(rng: random.Random, count: int) -> Tally:
    """Compare fields with the series on a sphere and with dense formulas.

    References:
        [EQ-PROC-SURFFIELD-001], [EQ-PROC-SURFFIELD-002].

    """
    tally = Tally()
    ball = TriangleSurface.sphere(4)
    points = np.array(ball.points)
    for length in (1.2, 0.8, 0.6):
        for smooth in (1, 2, 3):
            k2 = 8.0 * smooth / length**2
            orders = np.arange(600)
            weights = (2 * orders + 1) * (k2 + orders * (orders + 1.0)) ** -(smooth + 1)
            weights *= smooth * k2**smooth
            field = SurfaceField(ball, length, smoothness=smooth)
            for name, source in (("five", 0), ("six", len(points) - 1)):
                turns = np.clip(points @ points[source], -1.0, 1.0)
                exact = eval_legendre(orders[:, None], turns).T @ weights
                gap = np.abs(np.array(field.covariances(source)) - exact).max()
                _note(
                    tally,
                    f"length {length}, {name} neighbours",
                    float(gap / exact.max()),
                )
    for k in range(count):
        surface, _ = _rough(rng, k % 4, 0.15)
        smooth, length = rng.randint(1, 3), rng.uniform(0.5, 3.0)
        slopes, exact_masses, joined = _matrices(surface)
        k2 = 8.0 * smooth / length**2
        solve = np.linalg.inv(slopes + 0.5 * k2 * (exact_masses + joined))
        share = (smooth + 1) / (2 * smooth)
        between = share * exact_masses + (1 - share) * joined
        whole = solve
        for _ in range(smooth):
            whole = whole @ between @ solve
        whole = whole * 4 * math.pi * smooth * k2**smooth
        size, number = len(surface.points), rng.randint(2, 6)
        places, rows = [], np.zeros((number, size))
        for i in range(number):
            triangle = rng.randrange(len(surface.triangles))
            cut = sorted((rng.random(), rng.random()))
            shares = (cut[0], cut[1] - cut[0], 1.0 - cut[1])
            places.append((triangle, shares))
            rows[i, list(surface.triangles[triangle])] = shares
        readings = np.array([rng.gauss(0, 1) for _ in range(number)])
        noise = [rng.uniform(0.05, 0.5) for _ in range(number)]
        inner = rows @ whole @ rows.T + np.diag(np.square(noise))
        cross = whole @ rows.T @ np.linalg.inv(inner)
        field = SurfaceField(surface, length, smoothness=smooth)
        found = field.predict(places, readings.tolist(), noise)
        gap = np.abs(np.array(found.values) - cross @ readings).max()
        _note(tally, "map against dense formulas", float(gap), 1e-8)
        rest = np.sqrt(np.diag(whole - cross @ rows @ whole))
        gap = np.abs(np.array(found.deviations()) - rest).max()
        _note(tally, "deviations against dense formulas", float(gap), 1e-8)
        sign, logs = np.linalg.slogdet(math.tau * inner)
        evidence = -0.5 * (readings @ np.linalg.solve(inner, readings) + logs)
        _note(tally, "evidence", float(abs(found.log_evidence - evidence)), 1e-8)
        tally.expect(sign > 0, "positive")
    return tally
