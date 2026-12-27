"""Search for near points, and an order that spreads points from coarse to fine.

Space is halved again and again. A search visits only the boxes that can contain a
nearer point than those found so far. Every box also knows the smallest number of its
points, so a search among the points before a given one skips all others.

References:
    [EQ-SUR-NEAR-002].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from heapq import heapify, heappop, heappush, heapreplace
from math import dist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

Vector = tuple[float, ...]
_LEAF = 10


class PointTree:
    """Points in nested boxes.

    References:
        [EQ-SUR-NEAR-002].

    """

    __slots__ = ("_axes", "_children", "_first", "_members", "_splits", "points")

    @_equation("EQ-SUR-NEAR-002")
    def __init__(self, points: Sequence[Vector]) -> None:
        """Halve the points at the median of their widest direction.

        References:
            [EQ-SUR-NEAR-002]. No equation is evaluated.

        """
        self.points = points
        self._axes: list[int] = []
        self._splits: list[float] = []
        self._first: list[int] = []
        self._members: list[list[int]] = []
        self._children: list[tuple[int, int]] = []
        waiting = [(list(range(len(points))), -1, 0)]
        while waiting:
            chosen, parent, side = waiting.pop()
            node = len(self._axes)
            if parent >= 0:
                pair = list(self._children[parent])
                pair[side] = node
                self._children[parent] = (pair[0], pair[1])
            self._first.append(chosen[0] if chosen else 0)
            self._children.append((-1, -1))
            axis, split = -1, 0.0
            if len(chosen) > _LEAF:
                widths = [
                    max(points[i][k] for i in chosen)
                    - min(points[i][k] for i in chosen)
                    for k in range(len(points[0]))
                ]
                axis = max(range(len(widths)), key=widths.__getitem__)
                split = sorted(points[i][axis] for i in chosen)[len(chosen) // 2]
                low = [i for i in chosen if points[i][axis] < split]
                if low:
                    high = [i for i in chosen if points[i][axis] >= split]
                    waiting += [(low, node, 0), (high, node, 1)]
                    chosen = []
                else:
                    axis = -1
            self._axes.append(axis)
            self._splits.append(split)
            self._members.append(chosen)

    @_equation("EQ-SUR-NEAR-001")
    def nearest(self, point: Vector, count: int, before: int) -> list[int]:
        """Return the nearest points with a number below ``before``, nearest first.

        References:
            [EQ-SUR-NEAR-001].

        """
        points, axes, first = self.points, self._axes, self._first
        found: list[tuple[float, int]] = []
        waiting = [(0.0, 0)]
        while waiting:
            gap, node = waiting.pop()
            if first[node] >= before or (len(found) == count and gap >= -found[0][0]):
                continue
            axis = axes[node]
            if axis >= 0:
                step = point[axis] - self._splits[node]
                side = int(step >= 0.0)
                pair = self._children[node]
                waiting += [(max(gap, abs(step)), pair[1 - side]), (gap, pair[side])]
                continue
            for i in self._members[node]:
                if i >= before:
                    break
                length = dist(point, points[i])
                if len(found) < count:
                    heappush(found, (-length, i))
                elif length < -found[0][0]:
                    heapreplace(found, (-length, i))
        return [i for _, i in sorted((-length, i) for length, i in found)]

    @_equation("EQ-SUR-NEAR-002")
    def within(self, point: Vector, radius: float) -> list[tuple[float, int]]:
        """Return all points nearer than a radius with their distances.

        References:
            [EQ-SUR-NEAR-002].

        """
        found, waiting = [], [0]
        while waiting:
            node = waiting.pop()
            axis = self._axes[node]
            if axis < 0:
                for i in self._members[node]:
                    length = dist(point, self.points[i])
                    if length < radius:
                        found.append((length, i))
                continue
            step = point[axis] - self._splits[node]
            side = int(step >= 0.0)
            pair = self._children[node]
            waiting.append(pair[side])
            if abs(step) < radius:
                waiting.append(pair[1 - side])
        return found


@_equation("EQ-SUR-NEAR-002")
@_source("REF-GUINNESS-2018", where=None, relation="background")
def spread_order(points: Sequence[Vector]) -> list[int]:
    """Return an order in which every point is the farthest from all before it.

    References:
        [EQ-SUR-NEAR-002], [REF-GUINNESS-2018]. After a point with the distance ``r``
        only points nearer than ``r`` to it can get a smaller distance.

    """
    size = len(points)
    centre = [math.fsum(column) / size for column in zip(*points, strict=True)]
    start = min(range(size), key=lambda i: dist(points[i], centre))
    near = [dist(p, points[start]) for p in points]
    near[start] = -1.0
    heap = [(-length, i) for i, length in enumerate(near) if i != start]
    heapify(heap)
    tree, order = PointTree(points), [start]
    while len(order) < size:
        negative, i = heappop(heap)
        if -negative != near[i]:
            continue
        order.append(i)
        near[i] = -1.0
        for length, j in tree.within(points[i], -negative):
            if length < near[j]:
                near[j] = length
                heappush(heap, (-length, j))
    return order
