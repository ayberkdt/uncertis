"""Exact shortest ways on a surface made of triangles.

Unfold the triangles that a way crosses into a plane: the shortest way is a straight
line. It bends only at points with too much angle, like the bottom of a saddle, and at
borders. So all distances from a point follow from bundles of straight rays that are
carried from triangle to triangle ([EQ-NUM-SURFDIST-001]). The result is exact for the
surface that is given, up to rounding. A way along the edges is another thing: it is
wrong by several percent however fine the mesh is.

Main entry points:
    ``surface_distances``: distances from one or several points to all points.
    ``SurfaceDistances.path``: the shortest way as a line in space.

Assumptions:
    A checked :class:`~uncertis.numerics.surfaces.TriangleSurface`.

Common pitfalls:
    - The distance on the triangles is not that on the smooth surface behind them. The
      difference falls with the square of the size of the triangles.
    - Between two parts that are not connected the distance is infinite.

Guide: docs/foundations/triangle-surfaces.md

References:
    [EQ-NUM-SURFDIST-001], [REF-MITCHELL-MOUNT-PAPADIMITRIOU-1987], [REF-XIN-WANG-2009].

"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.surfaces.mesh import Point3, TriangleSurface

__all__ = ["SurfaceDistances", "surface_distances"]


@dataclass(frozen=True, slots=True, eq=False)
class _Window:
    """A bundle of straight rays that enters a triangle through a side.

    The side lies on the first axis with its start at zero, the triangle above it and
    the unfolded source below it.

    Attributes:
        side: Number of the side, three for every triangle.
        low: First ray, measured along the side.
        high: Last ray.
        x: First coordinate of the unfolded source.
        depth: Distance of the unfolded source from the side.
        before: Distance from the true source to the unfolded one.
        root: The point at which the straight part begins.
        parent: The bundle in the triangle before, or none.
        right: Whether the bundle left that triangle through its second upper side.

    References:
        [EQ-NUM-SURFDIST-001].

    """

    side: int
    low: float
    high: float
    x: float
    depth: float
    before: float
    root: int
    parent: _Window | None
    right: bool


@dataclass(frozen=True, slots=True)
class SurfaceDistances:
    """Distances from some points of a surface to all others.

    Attributes:
        sources: The points from which is measured.
        distances: Distance to every point, infinite if there is no way.
        windows: Number of bundles of rays that were followed.

    References:
        [EQ-NUM-SURFDIST-001].

    """

    sources: tuple[int, ...]
    distances: tuple[float, ...]
    windows: int
    _surface: TriangleSurface = field(repr=False)
    _found: tuple[int | tuple[_Window, float] | None, ...] = field(repr=False)

    @_equation("EQ-NUM-SURFDIST-001")
    def path(self, point: int) -> tuple[Point3, ...]:
        """Return the shortest way from a source to a point.

        The corners of the line lie on edges and points of the surface.

        Raises:
            ValueError: If there is no way to the point.

        References:
            [EQ-NUM-SURFDIST-001]. The straight line is followed back through the
            triangles.

        """
        if math.isinf(self.distances[point]):
            raise ValueError("there is no way to this point")
        places = self._surface.points
        line, here = [places[point]], point
        while True:
            found = self._found[here]
            if found is None:
                break
            if isinstance(found, int):
                here = found
            else:
                window: _Window | None = found[0]
                at = found[1]
                while window is not None:
                    a, b, _ = _corners(self._surface, window.side)
                    length = math.dist(places[a], places[b])
                    share = min(max(at / length, 0.0), 1.0)
                    p, q = places[a], places[b]
                    line.append(
                        (
                            p[0] + share * (q[0] - p[0]),
                            p[1] + share * (q[1] - p[1]),
                            p[2] + share * (q[2] - p[2]),
                        )
                    )
                    here, at = window.root, _entry(self._surface, window, at)
                    window = window.parent
            line.append(places[here])
        clean = [line[0]]
        for place in line[1:]:
            if math.dist(place, clean[-1]) > 1e-12 * self.distances[point]:
                clean.append(place)
        return tuple(reversed(clean))


@_equation("EQ-NUM-SURFDIST-001")
def _corners(surface: TriangleSurface, side: int) -> tuple[int, int, int]:
    """Return start, end and opposite point of a side.

    References:
        [EQ-NUM-SURFDIST-001]. No equation is evaluated.

    """
    triangle, k = surface.triangles[side // 3], side % 3
    return triangle[k], triangle[(k + 1) % 3], triangle[(k + 2) % 3]


@_equation("EQ-NUM-SURFDIST-001")
def _apex(surface: TriangleSurface, side: int) -> tuple[float, float, float]:
    """Return the length of a side and the place of the opposite point above it.

    References:
        [EQ-NUM-SURFDIST-001].

    """
    a, b, c = (surface.points[p] for p in _corners(surface, side))
    length, one, two = math.dist(a, b), math.dist(a, c), math.dist(b, c)
    x = 0.5 * (length + (one - two) * (one + two) / length)
    return length, x, 2.0 * surface.areas[side // 3] / length


@_equation("EQ-NUM-SURFDIST-001")
def _entry(surface: TriangleSurface, window: _Window, at: float) -> float:
    """Return where a ray entered the triangle before.

    References:
        [EQ-NUM-SURFDIST-001].

    """
    parent = window.parent
    if parent is None:
        return 0.0
    length, x, y = _apex(surface, parent.side)
    if window.right:
        # The side runs from the upper corner to the end of the base.
        share = at / math.hypot(length - x, y)
        place = x + share * (length - x), y * (1.0 - share)
    else:
        share = at / math.hypot(x, y)
        place = share * x, share * y
    down = parent.depth / (parent.depth + place[1])
    return parent.x + (place[0] - parent.x) * down


@_equation("EQ-NUM-SURFDIST-001")
@_source("REF-MITCHELL-MOUNT-PAPADIMITRIOU-1987", where=None, relation="background")
@_source("REF-XIN-WANG-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.surface_distances", operation="numerics.surfaces.distances"
)
def surface_distances(
    surface: TriangleSurface, sources: int | Sequence[int]
) -> SurfaceDistances:
    """Return the exact distances on a surface from one or several points.

    Bundles of rays are followed in the order of their distance. A bundle is dropped if
    a corner of its side is known to be nearer to the source on another way, and cut
    where it would cross a shorter way.

    Args:
        surface: The surface.
        sources: Number of a point, or several; then the nearest one counts.

    Raises:
        ValueError: If a number is wrong.

    Equation:
        [EQ-NUM-SURFDIST-001].

    References:
        [EQ-NUM-SURFDIST-001], [REF-MITCHELL-MOUNT-PAPADIMITRIOU-1987],
        [REF-XIN-WANG-2009].

    """
    starts = (sources,) if isinstance(sources, int) else tuple(sources)
    size = len(surface.points)
    if not starts or any(
        isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < size
        for s in starts
    ):
        raise ValueError("the sources must be numbers of points")
    count = 3 * len(surface.triangles)
    corners = [_corners(surface, side) for side in range(count)]
    apexes = [_apex(surface, side) for side in range(count)]
    number = {(a, b): side for side, (a, b, _) in enumerate(corners)}
    twins = [number.get((b, a), -1) for a, b, _ in corners]
    around: list[list[int]] = [[] for _ in range(size)]
    for side, (_, _, c) in enumerate(corners):
        around[c].append(side)
    # Shortest ways bend only where the angle is larger than a full turn, or than a half
    # turn at a border.
    bending = [angle < -1e-12 for angle in surface.missing_angles]
    scale = 1e-12 * max(length for length, _, _ in apexes)
    known = [math.inf] * size
    found: list[int | tuple[_Window, float] | None] = [None] * size
    # The shortest way to the upper corner through every side, and where it enters.
    through = [(math.inf, 0.0)] * count
    queue: list[tuple[float, int, _Window | int]] = []
    order = 0

    @_equation("EQ-NUM-SURFDIST-001")
    def reached(point: int, value: float, origin: int | tuple[_Window, float]) -> None:
        """Note a way to a point.

        References:
            [EQ-NUM-SURFDIST-001]. No equation is evaluated.

        """
        nonlocal order
        if value < known[point] - (scale if known[point] < math.inf else 0.0):
            known[point], found[point] = value, origin
            if bending[point]:
                order += 1
                heapq.heappush(queue, (value, order, point))

    @_equation("EQ-NUM-SURFDIST-001")
    def followed(window: _Window) -> None:
        """Put a bundle into the queue unless another way is shorter for all of it.

        References:
            [EQ-NUM-SURFDIST-001].

        """
        nonlocal order
        if window.high - window.low <= 1e-14 * apexes[window.side][0]:
            return
        a, b, _ = corners[window.side]
        length = apexes[window.side][0]
        ends = [
            window.before + math.hypot(p - window.x, window.depth)
            for p in (window.low, window.high)
        ]
        if (
            known[a] + window.high < ends[1] - scale
            or known[b] + length - window.low < ends[0] - scale
        ):
            return
        inside = min(max(window.x, window.low), window.high)
        nearest = window.before + math.hypot(inside - window.x, window.depth)
        order += 1
        heapq.heappush(queue, (nearest, order, window))

    @_equation("EQ-NUM-SURFDIST-001")
    def opened(point: int) -> None:
        """Send rays from a point into all triangles around it.

        References:
            [EQ-NUM-SURFDIST-001].

        """
        before = known[point]
        for side in around[point]:
            a, b, _ = corners[side]
            length, x, y = apexes[side]
            for other, far in ((a, math.hypot(x, y)), (b, math.hypot(length - x, y))):
                reached(other, before + far, point)
            if twins[side] >= 0:
                followed(
                    _Window(
                        twins[side],
                        0.0,
                        length,
                        length - x,
                        y,
                        before,
                        point,
                        None,
                        False,
                    )
                )

    for start in starts:
        known[start] = 0.0
    for start in starts:
        opened(start)
    windows = 0
    while queue:
        value, _, item = heapq.heappop(queue)
        if isinstance(item, int):
            if value <= known[item]:
                opened(item)
            continue
        windows += 1
        window = item
        side = window.side
        a, b, c = corners[side]
        length, x, y = apexes[side]
        ends = [
            window.before + math.hypot(p - window.x, window.depth)
            for p in (window.low, window.high)
        ]
        if (
            known[a] + window.high < ends[1] - scale
            or known[b] + length - window.low < ends[0] - scale
        ):
            continue
        # The ray to the upper corner splits the bundle.
        split = window.x + (x - window.x) * window.depth / (window.depth + y)
        left_end, right_start = min(window.high, split), max(window.low, split)
        if window.low - scale <= split <= window.high + scale:
            total = window.before + math.hypot(x - window.x, window.depth + y)
            reached(c, total, (window, split))
            best, entry = through[side]
            if total < best:
                through[side] = total, split
            elif total > best + scale:
                # Rays that would cross the shorter way to the corner are not needed.
                if split < entry:
                    right_start = max(right_start, entry)
                else:
                    left_end = min(left_end, entry)
        k = side % 3
        base = side - k
        one, two = math.hypot(x, y), math.hypot(length - x, y)
        if left_end > window.low:
            beyond = twins[base + (k + 2) % 3]
            if beyond >= 0:
                ux, uy = x / one, y / one
                away = ux * window.depth + uy * window.x
                cut = [
                    _crossing(p, window.x, window.depth, ux, uy, away, one)
                    for p in (window.low, left_end)
                ]
                followed(
                    _Window(
                        beyond,
                        cut[0],
                        cut[1],
                        ux * window.x - uy * window.depth,
                        away,
                        window.before,
                        window.root,
                        window,
                        False,
                    )
                )
        if window.high > right_start:
            beyond = twins[base + (k + 1) % 3]
            if beyond >= 0:
                # The same after a reflection: the base runs from its end to its start.
                ux, uy = (length - x) / two, y / two
                mirrored = length - window.x
                away = ux * window.depth + uy * mirrored
                cut = [
                    two
                    - _crossing(length - p, mirrored, window.depth, ux, uy, away, two)
                    for p in (right_start, window.high)
                ]
                followed(
                    _Window(
                        beyond,
                        cut[0],
                        cut[1],
                        two - (ux * mirrored - uy * window.depth),
                        away,
                        window.before,
                        window.root,
                        window,
                        True,
                    )
                )
    return SurfaceDistances(starts, tuple(known), windows, surface, tuple(found))


@_equation("EQ-NUM-SURFDIST-001")
def _crossing(
    at: float,
    x: float,
    depth: float,
    ux: float,
    uy: float,
    away: float,
    length: float,
) -> float:
    """Return where a ray through the base leaves through the side at its start.

    Args:
        at: Place on the base.
        x: First coordinate of the source.
        depth: Its distance from the base.
        ux: First component of the direction of the side.
        uy: Second component of the direction of the side.
        away: Distance of the source from the side.
        length: Length of the side.

    References:
        [EQ-NUM-SURFDIST-001].

    """
    # Direction of the ray, and how fast it comes nearer to the side.
    dx = at - x
    pace = uy * -dx + ux * depth
    if pace <= 0.0:
        return length
    share = away / pace
    place = ux * (x + share * dx) + uy * (share * depth - depth)
    return min(max(place, 0.0), length)
