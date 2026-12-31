"""Surfaces made of triangles: checks, topology, areas and curvatures.

A mesh from a file is a list of points and triangles, and nothing says that it is a
surface. Here it is checked before anything is computed: every edge belongs to at most
two triangles, all triangles have the same orientation, and the triangles at a point
form one fan ([EQ-NUM-SURFACE-001]).

On such a surface the curvature sits in the points: it is the angle that is missing to a
full turn. The sum over all points is the number of Euler times a full turn, exactly and
for every mesh ([EQ-NUM-SURFACE-002]).

Main entry points:
    ``TriangleSurface``: a checked surface with its topology and geometry.
    ``TriangleSurface.sphere``, ``TriangleSurface.torus``, ``TriangleSurface.grid``.

Assumptions:
    Points in space with three coordinates. The surface may have borders and several
    parts, and it may cross itself; this is not checked.

Common pitfalls:
    - The curvature at a point is the missing angle divided by an area. It converges for
      good meshes only; the sum is always exact.
    - The orientation decides the sign of the volume and the direction of the normals.

Guide: docs/foundations/triangle-surfaces.md

References:
    [EQ-NUM-SURFACE-001], [EQ-NUM-SURFACE-002], [EQ-NUM-SURFACE-003],
    [REF-MEYER-ETAL-2003].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Sequence
from functools import cached_property
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.core._keeping import kept

__all__ = ["TriangleSurface"]

Point3 = tuple[float, float, float]
Triangle = tuple[int, int, int]

#: Two lengths with a smaller quotient count as equal.
_EQUAL: Final = 1.0 + 1e-9


@_equation("EQ-NUM-SURFACE-001")
def _minus(a: Point3, b: Point3) -> Point3:
    """Return a difference of points.

    References:
        [EQ-NUM-SURFACE-001].

    """
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


@_equation("EQ-NUM-SURFACE-001")
def _dot(a: Point3, b: Point3) -> float:
    """Return a scalar product.

    References:
        [EQ-NUM-SURFACE-001].

    """
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@_equation("EQ-NUM-SURFACE-001")
def _cross(a: Point3, b: Point3) -> Point3:
    """Return a vector product.

    References:
        [EQ-NUM-SURFACE-001].

    """
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


class TriangleSurface:
    """A surface made of triangles.

    Args:
        points: Coordinates of the points.
        triangles: Three point numbers for every triangle, counterclockwise when seen
            from outside.

    Attributes:
        points: Coordinates of the points.
        triangles: Point numbers of the triangles.
        edges: Pairs of point numbers, the smaller one first, in ascending order.
        borders: Closed loops of point numbers along the borders.

    Raises:
        ValueError: If the triangles do not form an oriented surface; the message names
            the place.

    References:
        [EQ-NUM-SURFACE-001].

    """

    @_equation("EQ-NUM-SURFACE-001")
    def __init__(
        self,
        points: Iterable[Sequence[float]],
        triangles: Iterable[Sequence[int]],
    ) -> None:
        """Check the triangles and find edges and borders.

        References:
            [EQ-NUM-SURFACE-001].

        """
        places: list[Point3] = []
        for k, point in enumerate(points):
            if len(point) != 3 or not all(map(math.isfinite, point)):
                raise ValueError(f"point {k} needs three finite coordinates")
            places.append((float(point[0]), float(point[1]), float(point[2])))
        faces: list[Triangle] = []
        sides: dict[tuple[int, int], int] = {}
        for t, triangle in enumerate(triangles):
            if len(triangle) != 3 or any(
                isinstance(v, bool) or not isinstance(v, int) for v in triangle
            ):
                raise ValueError(f"triangle {t} needs three point numbers")
            a, b, c = triangle
            if min(a, b, c) < 0 or max(a, b, c) >= len(places) or len({a, b, c}) < 3:
                raise ValueError(f"triangle {t} has wrong point numbers {(a, b, c)}")
            for side in ((a, b), (b, c), (c, a)):
                if side in sides:
                    raise ValueError(
                        f"the edge {side} runs in the same direction in the triangles "
                        f"{sides[side]} and {t}: the orientation is not consistent or "
                        "more than two triangles meet"
                    )
                sides[side] = t
            faces.append((a, b, c))
        if not faces:
            raise ValueError("a surface needs at least one triangle")
        self.points = tuple(places)
        self.triangles = tuple(faces)
        self._sides = sides
        self.edges = tuple(sorted({(min(e), max(e)) for e in sides}))
        self._check_fans()
        self.borders = self._loops()
        sizes = self._double_areas
        longest = max(
            _dot(d, d) for i, j in self.edges for d in [_minus(places[i], places[j])]
        )
        for t, size in enumerate(sizes):
            if size <= 1e-14 * longest * 1e-6:
                raise ValueError(f"triangle {t} has no area")

    @_equation("EQ-NUM-SURFACE-001")
    def _check_fans(self) -> None:
        """Check that the triangles at every point form one fan.

        Raises:
            ValueError: If a point is not used or joins separate fans.

        References:
            [EQ-NUM-SURFACE-001].

        """
        ahead: dict[int, dict[int, int]] = {}
        for a, b, c in self.triangles:
            for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
                ahead.setdefault(i, {})[j] = k
        for point in range(len(self.points)):
            if point not in ahead:
                raise ValueError(f"point {point} belongs to no triangle")
            links = ahead[point]
            starts = set(links) - set(links.values())
            first = min(starts) if starts else min(links)
            here, count = first, 0
            while here in links and count < len(links):
                here, count = links[here], count + 1
            if count < len(links) or len(starts) > 1:
                raise ValueError(f"the triangles at point {point} form separate fans")

    @_equation("EQ-NUM-SURFACE-001")
    def _loops(self) -> tuple[tuple[int, ...], ...]:
        """Return the borders as closed loops.

        References:
            [EQ-NUM-SURFACE-001].

        """
        ahead = {a: b for a, b in self._sides if (b, a) not in self._sides}
        loops = []
        while ahead:
            first = min(ahead)
            loop, here = [], first
            while here in ahead:
                loop.append(here)
                here = ahead.pop(here)
            loops.append(tuple(loop))
        return tuple(loops)

    @property
    @_equation("EQ-NUM-SURFACE-002")
    def euler(self) -> int:
        """Return the number of points minus edges plus triangles.

        References:
            [EQ-NUM-SURFACE-002].

        """
        return len(self.points) - len(self.edges) + len(self.triangles)

    @cached_property
    @_equation("EQ-NUM-SURFACE-001")
    def parts(self) -> tuple[tuple[int, ...], ...]:
        """Return the points of the connected parts.

        References:
            [EQ-NUM-SURFACE-001].

        """
        beside: list[list[int]] = [[] for _ in self.points]
        for a, b in self.edges:
            beside[a].append(b)
            beside[b].append(a)
        seen, found = [False] * len(self.points), []
        for start in range(len(self.points)):
            if seen[start]:
                continue
            seen[start], waiting, part = True, [start], []
            while waiting:
                here = waiting.pop()
                part.append(here)
                for other in beside[here]:
                    if not seen[other]:
                        seen[other] = True
                        waiting.append(other)
            found.append(tuple(sorted(part)))
        return tuple(found)

    @property
    @_equation("EQ-NUM-SURFACE-002")
    def handles(self) -> int:
        """Return the number of handles: none for a ball, one for a ring.

        References:
            [EQ-NUM-SURFACE-002].

        """
        return (2 * len(self.parts) - len(self.borders) - self.euler) // 2

    @cached_property
    @_equation("EQ-NUM-SURFACE-003")
    def _double_areas(self) -> tuple[float, ...]:
        """Return twice the area of every triangle.

        References:
            [EQ-NUM-SURFACE-003].

        """
        found = []
        for a, b, c in self.triangles:
            p = self.points[a]
            normal = _cross(_minus(self.points[b], p), _minus(self.points[c], p))
            found.append(math.hypot(*normal))
        return tuple(found)

    @cached_property
    @_equation("EQ-NUM-SURFACE-003")
    def areas(self) -> tuple[float, ...]:
        """Return the areas of the triangles.

        References:
            [EQ-NUM-SURFACE-003].

        """
        return tuple(0.5 * v for v in self._double_areas)

    @property
    @_equation("EQ-NUM-SURFACE-003")
    def area(self) -> float:
        """Return the area of the surface.

        References:
            [EQ-NUM-SURFACE-003].

        """
        return 0.5 * math.fsum(self._double_areas)

    @property
    @_equation("EQ-NUM-SURFACE-003")
    def volume(self) -> float:
        """Return the volume inside of a closed surface, positive for normals outwards.

        Raises:
            ValueError: If the surface has a border.

        References:
            [EQ-NUM-SURFACE-003].

        """
        if self.borders:
            raise ValueError("a surface with a border encloses no volume")
        return (
            math.fsum(
                _dot(self.points[a], _cross(self.points[b], self.points[c]))
                for a, b, c in self.triangles
            )
            / 6.0
        )

    @cached_property
    @_equation("EQ-NUM-SURFACE-003")
    def normals(self) -> tuple[Point3, ...]:
        """Return the unit normals of the triangles.

        References:
            [EQ-NUM-SURFACE-003].

        """
        found = []
        for (a, b, c), size in zip(self.triangles, self._double_areas, strict=True):
            p = self.points[a]
            x, y, z = _cross(_minus(self.points[b], p), _minus(self.points[c], p))
            found.append((x / size, y / size, z / size))
        return tuple(found)

    @cached_property
    @_equation("EQ-NUM-SURFACE-003")
    def cotangents(self) -> tuple[Point3, ...]:
        """Return the cotangents of the angles at the three corners of every triangle.

        References:
            [EQ-NUM-SURFACE-003].

        """
        found = []
        for (a, b, c), size in zip(self.triangles, self._double_areas, strict=True):
            p, q, r = self.points[a], self.points[b], self.points[c]
            found.append(
                (
                    _dot(_minus(q, p), _minus(r, p)) / size,
                    _dot(_minus(r, q), _minus(p, q)) / size,
                    _dot(_minus(p, r), _minus(q, r)) / size,
                )
            )
        return tuple(found)

    @cached_property
    @_equation("EQ-NUM-SURFACE-002")
    def missing_angles(self) -> tuple[float, ...]:
        """Return the angle that is missing at every point to a full turn.

        At a border it is the angle that is missing to a half turn. The sum over all
        points is ``2 pi`` times the number of Euler.

        References:
            [EQ-NUM-SURFACE-002].

        """
        angles: list[list[float]] = [[] for _ in self.points]
        for triangle, corners in zip(self.triangles, self.cotangents, strict=True):
            for point, cotangent in zip(triangle, corners, strict=True):
                angles[point].append(math.atan2(1.0, cotangent))
        full = [math.tau] * len(self.points)
        for loop in self.borders:
            for point in loop:
                full[point] = math.pi
        return tuple(
            math.fsum((whole, *(-v for v in parts)))
            for whole, parts in zip(full, angles, strict=True)
        )

    @cached_property
    @_equation("EQ-NUM-SURFACE-003")
    @_source("REF-MEYER-ETAL-2003", where=None, relation="background")
    def point_areas(self) -> tuple[float, ...]:
        """Return the area that belongs to every point.

        In a triangle without an obtuse angle these are the places that are nearer to
        the point than to the other corners. The sum is the area of the surface.

        References:
            [EQ-NUM-SURFACE-003], [REF-MEYER-ETAL-2003].

        """
        shares: list[list[float]] = [[] for _ in self.points]
        for t, triangle in enumerate(self.triangles):
            corners, area = self.cotangents[t], self.areas[t]
            obtuse = min(corners) < 0.0
            for k in range(3):
                i, j, m = (triangle[(k + s) % 3] for s in range(3))
                if obtuse:
                    share = area * (0.5 if corners[k] < 0.0 else 0.25)
                else:
                    p = self.points[i]
                    one, two = _minus(self.points[j], p), _minus(self.points[m], p)
                    share = 0.125 * (
                        _dot(one, one) * corners[(k + 2) % 3]
                        + _dot(two, two) * corners[(k + 1) % 3]
                    )
                shares[i].append(share)
        return tuple(map(math.fsum, shares))

    @property
    @_equation("EQ-NUM-SURFACE-003")
    @_source("REF-MEYER-ETAL-2003", where=None, relation="background")
    def curvatures(self) -> tuple[float, ...]:
        """Return the curvature at every point, the product of both principal ones.

        References:
            [EQ-NUM-SURFACE-003], [REF-MEYER-ETAL-2003].

        """
        return tuple(
            v / a for v, a in zip(self.missing_angles, self.point_areas, strict=True)
        )

    @property
    @_equation("EQ-NUM-SURFACE-003")
    @_source("REF-MEYER-ETAL-2003", where=None, relation="background")
    def mean_curvatures(self) -> tuple[Point3, ...]:
        """Return the mean curvature at every point as a vector.

        It points in the direction in which the area falls fastest, like
        ``geometry.Shape.mean_curvature``. On a border it has no meaning.

        References:
            [EQ-NUM-SURFACE-003], [REF-MEYER-ETAL-2003].

        """
        pulls: list[list[Point3]] = [[] for _ in self.points]
        for triangle, corners in zip(self.triangles, self.cotangents, strict=True):
            for k in range(3):
                i, j = triangle[(k + 1) % 3], triangle[(k + 2) % 3]
                x, y, z = _minus(self.points[j], self.points[i])
                w = 0.25 * corners[k]
                pulls[i].append((w * x, w * y, w * z))
                pulls[j].append((-w * x, -w * y, -w * z))
        found = []
        for rows, area in zip(pulls, self.point_areas, strict=True):
            x, y, z = (math.fsum(column) / area for column in zip(*rows, strict=True))
            found.append((x, y, z))
        return tuple(found)

    @_equation("EQ-NUM-SURFACE-001")
    def refined(
        self, project: Callable[[Point3], Sequence[float]] | None = None
    ) -> TriangleSurface:
        """Return the surface with every triangle cut into four.

        Args:
            project: Moves the new points, for example to a curved surface.

        References:
            [EQ-NUM-SURFACE-001].

        """
        points: list[Sequence[float]] = list(self.points)
        middles = {}
        for a, b in self.edges:
            middle = tuple(
                0.5 * (p + q)
                for p, q in zip(self.points[a], self.points[b], strict=True)
            )
            middles[a, b] = len(points)
            points.append(
                kept(project((middle[0], middle[1], middle[2]))) if project else middle
            )
        triangles = []
        for a, b, c in self.triangles:
            x, y, z = (middles[min(e), max(e)] for e in ((a, b), (b, c), (c, a)))
            triangles += [(a, x, z), (x, b, y), (z, y, c), (x, y, z)]
        return TriangleSurface(points, triangles)

    @classmethod
    @_equation("EQ-NUM-SURFACE-001")
    def sphere(cls, level: int = 3, radius: float = 1.0) -> TriangleSurface:
        """Return a sphere from an icosahedron whose triangles are cut into four.

        The number of points is ``10 * 4^level + 2``.

        References:
            [EQ-NUM-SURFACE-001].

        """
        count = integer_at_least(level, "level", 0)
        size = positive_real(radius, "the radius")
        golden = 0.5 * (1.0 + math.sqrt(5.0))

        @_equation("EQ-NUM-SURFACE-001")
        def outward(p: Point3) -> Point3:
            """Return the point on the sphere in the direction of a point.

            References:
                [EQ-NUM-SURFACE-001].

            """
            scale = size / math.hypot(*p)
            return p[0] * scale, p[1] * scale, p[2] * scale

        corners = []
        for a, b in itertools.product((-1.0, 1.0), (-golden, golden)):
            corners += [(0.0, a, b), (a, b, 0.0), (b, 0.0, a)]
        near = [
            (i, j, k)
            for i, j, k in itertools.combinations(range(12), 3)
            if all(
                math.dist(corners[p], corners[q]) < 2.1
                for p, q in ((i, j), (j, k), (k, i))
            )
        ]
        triangles = [
            (i, j, k)
            if _dot(corners[i], _cross(corners[j], corners[k])) > 0.0
            else (i, k, j)
            for i, j, k in near
        ]
        surface = cls([outward(p) for p in corners], triangles)
        for _ in range(count):
            surface = surface.refined(outward)
        return surface

    @classmethod
    @_equation("EQ-NUM-SURFACE-001")
    def grid(
        cls,
        function: Callable[[float, float], Sequence[float]],
        first: Sequence[float],
        second: Sequence[float],
        *,
        closed: tuple[bool, bool] = (False, False),
    ) -> TriangleSurface:
        """Return the surface of a function of two parameters over a grid.

        Args:
            function: Coordinates of a point as a function of both parameters.
            first: Values of the first parameter.
            second: Values of the second parameter.
            closed: Whether the last value of a parameter is followed by the first one.

        References:
            [EQ-NUM-SURFACE-001].

        """
        m, n = len(first), len(second)
        points = [kept(function(float(u), float(v))) for u in first for v in second]
        triangles = []
        for i in range(m if closed[0] else m - 1):
            for j in range(n if closed[1] else n - 1):
                a, b = i * n + j, (i + 1) % m * n + j
                c, d = (i + 1) % m * n + (j + 1) % n, i * n + (j + 1) % n
                # The shorter diagonal gives the better triangles. Where both are equal
                # their last digits must not decide.
                one = math.dist(points[a], points[c])
                if one <= _EQUAL * math.dist(points[b], points[d]):
                    triangles += [(a, b, c), (a, c, d)]
                else:
                    triangles += [(a, b, d), (b, c, d)]
        return cls(points, triangles)

    @classmethod
    @_equation("EQ-NUM-SURFACE-001")
    def torus(
        cls, large: float, small: float, around: int, across: int
    ) -> TriangleSurface:
        """Return a ring with a circular cross-section.

        Args:
            large: Radius of the center line.
            small: Radius of the cross-section, smaller than ``large``.
            around: Number of points along the center line.
            across: Number of points around the cross-section.

        Raises:
            ValueError: If the ring would cross itself.

        References:
            [EQ-NUM-SURFACE-001].

        """
        a, b = positive_real(large, "large"), positive_real(small, "small")
        if b >= a:
            raise ValueError("the cross-section must be smaller than the ring")
        m = integer_at_least(around, "around", 3)
        n = integer_at_least(across, "across", 3)
        return cls.grid(
            lambda u, v: (
                (a + b * math.cos(v)) * math.cos(u),
                (a + b * math.cos(v)) * math.sin(u),
                b * math.sin(v),
            ),
            [math.tau * i / m for i in range(m)],
            [math.tau * j / n for j in range(n)],
            closed=(True, True),
        )
