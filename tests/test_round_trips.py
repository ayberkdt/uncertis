"""Rules for carrying vectors, round trips, and bodies that turn without a torque."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.dynamics.geometric import (
    BodyPart,
    JointedBody,
    rotation_logarithm,
)
from uncertis.numerics import admath
from uncertis.numerics.geometry import (
    Chart,
    Connection,
    Metric,
    cartesian,
    holonomy_angles,
)
from uncertis.numerics.linalg import lu_solve


def globe() -> Metric:
    """Return the unit sphere with the angle from the pole and the longitude."""
    return Metric(
        Chart("sphere", ("angle", "longitude")),
        lambda x: [[1.0 + 0 * x[0], 0 * x[0]], [0 * x[0], admath.sin(x[0]) ** 2]],
    )


def largest(values: Any) -> float:
    """Return the largest size in a nested table."""
    if isinstance(values, (list, tuple)):
        return max(map(largest, values))
    return abs(float(values))


class ConnectionTests(unittest.TestCase):
    """Rules, their pairs, torsion and curvature."""

    def test_rule_of_a_metric(self) -> None:
        """Symbols and curvature are those of the metric, with no torsion."""
        metric, x = globe(), (0.7, 0.1)
        rule = Connection.of_metric(metric)
        given = metric.christoffel(x).symbols
        for k, i, j in itertools.product(range(2), repeat=3):
            self.assertAlmostEqual(
                float(rule.symbols(x)[k][i][j]), float(given[k][i][j]), places=15
            )
        one = rule.curvature.at(x).nested()
        two = metric.riemann.at(x).nested()
        for i, j, k, m in itertools.product(range(2), repeat=4):
            self.assertAlmostEqual(
                float(one[i][j][k][m]), float(two[i][j][k][m]), places=14
            )
        self.assertEqual(largest(rule.torsion.at(x).nested()), 0.0)

    def test_compass(self) -> None:
        """Who keeps the angle to the north has no curvature but a torsion."""
        zero = [[0.0, 0.0], [0.0, 0.0]]
        chart = globe().chart
        rule = Connection(
            chart,
            lambda x: [zero, [[0.0, admath.cos(x[0]) / admath.sin(x[0])], [0, 0]]],
        )
        x = (0.7, 0.1)
        self.assertLess(largest(rule.curvature.at(x).nested()), 1e-15)
        torsion = rule.torsion.at(x).nested()
        self.assertAlmostEqual(float(torsion[1][0][1]), 1 / math.tan(0.7), places=14)
        self.assertAlmostEqual(float(torsion[1][1][0]), -1 / math.tan(0.7), places=14)
        matrix = rule.holonomy(
            lambda t: (0.7 + 0.3 * admath.sin(t), 0.1 + 0.4 * admath.cos(t)), math.tau
        )
        for i, j in itertools.product(range(2), repeat=2):
            self.assertAlmostEqual(matrix[i][j], float(i == j), places=13)

    def test_pairs(self) -> None:
        """Two dual rules keep the products of vectors."""
        metric = globe()
        rng = random.Random(6)
        values = [rng.uniform(-1, 1) for _ in range(8)]
        rule = Connection(
            metric.chart,
            lambda x: [
                [
                    [
                        values[4 * k + 2 * i + j] * admath.sin(x[0] + k * x[1])
                        for j in (0, 1)
                    ]
                    for i in (0, 1)
                ]
                for k in (0, 1)
            ],
        )
        pair = rule.dual(metric)

        def curve(t: Any) -> list[Any]:
            """Return some way over the sphere."""
            return [0.8 + 0.3 * admath.sin(t), 0.5 * t]

        one, two = rule.transport(curve, 1.5), pair.transport(curve, 1.5)
        start = [[1.0, 0.0], [0.0, math.sin(0.8) ** 2]]
        end = [[1.0, 0.0], [0.0, math.sin(0.8 + 0.3 * math.sin(1.5)) ** 2]]
        for a, b in itertools.product(range(2), repeat=2):
            product = math.fsum(
                one[i][a] * end[i][j] * two[j][b] for i in (0, 1) for j in (0, 1)
            )
            self.assertAlmostEqual(product, start[a][b], places=13)
        # The change of the metric is shared by both rules.
        x = (0.9, 0.3)
        first, second = rule.symbols(x), pair.symbols(x)
        sizes = (1.0, math.sin(0.9) ** 2)
        for i, j, k in itertools.product(range(2), repeat=3):
            slope = math.sin(1.8) if (i, j, k) == (0, 1, 1) else 0.0
            shared = sizes[k] * float(first[k][i][j]) + sizes[j] * float(
                second[j][i][k]
            )
            self.assertAlmostEqual(shared, slope, places=14)
        # The pair of the pair is the first rule again.
        again = pair.dual(metric).symbols((0.9, 0.3))
        given = rule.symbols((0.9, 0.3))
        for k, i, j in itertools.product(range(2), repeat=3):
            self.assertAlmostEqual(
                float(again[k][i][j]), float(given[k][i][j]), places=13
            )

    def test_family(self) -> None:
        """The members for ``a`` and ``-a`` are dual, zero is the metric."""
        metric = globe()

        def cubic(x: Sequence[Any]) -> list[list[list[Any]]]:
            """Return a symmetric tensor with three indices."""
            values = [admath.cos(x[0]), 0.3 * x[1], 0.2 * x[0] * x[1], 1.0 + 0 * x[0]]
            return [
                [[values[i + j + k] for k in (0, 1)] for j in (0, 1)] for i in (0, 1)
            ]

        x = (0.9, 0.4)
        rule = Connection.of_statistics(metric, cubic, 0.6)
        other = Connection.of_statistics(metric, cubic, -0.6).symbols(x)
        middle = Connection.of_statistics(metric, cubic, 0.0).symbols(x)
        dual, own = rule.dual(metric).symbols(x), metric.christoffel(x).symbols
        for k, i, j in itertools.product(range(2), repeat=3):
            self.assertAlmostEqual(
                float(dual[k][i][j]), float(other[k][i][j]), places=14
            )
            self.assertAlmostEqual(
                float(middle[k][i][j]), float(own[k][i][j]), places=15
            )
        # The two evaluations, by series and by numbers, belong together.
        step = 1e-5
        way = rule.transport(
            lambda t: [x[0] + 0.6 * t, x[1] - 0.8 * t], step, start=0.0
        )
        given = rule.symbols(x)
        for k, j in itertools.product(range(2), repeat=2):
            rate = (way[k][j] - (k == j)) / step
            exact = -0.6 * float(given[k][0][j]) + 0.8 * float(given[k][1][j])
            self.assertAlmostEqual(rate, exact, places=4)

    def test_wrong_arguments(self) -> None:
        """Open curves and wrong sizes are refused."""
        rule = Connection.of_metric(globe())
        with self.assertRaises(ValueError):
            rule.holonomy(lambda t: (0.7 + t, t), 1.0)
        with self.assertRaises(ValueError):
            rule.transport(lambda t: (t, t, t), 1.0)
        with self.assertRaises(ValueError):
            rule.dual(Metric(cartesian(2), lambda x: [[1.0, 0.0], [0.0, 1.0]]))
        with self.assertRaises(TypeError):
            Connection(cartesian(2), [[1.0]])  # type: ignore[arg-type]


class HolonomyTests(unittest.TestCase):
    """The angle of a round trip."""

    def test_pendulum(self) -> None:
        """The plane of a pendulum turns by the sine of the latitude."""
        for latitude in (10.0, 48.85, 80.0):
            angle = math.radians(90.0 - latitude)
            (found,) = holonomy_angles(
                globe(), lambda t, angle=angle: (angle + 0 * t, t), math.tau
            )
            exact = math.remainder(math.tau * (1 - math.cos(angle)), math.tau)
            self.assertAlmostEqual(found, exact, places=13)

    def test_area_times_curvature(self) -> None:
        """A small loop on a saddle turns by its area, the other way."""
        half_plane = Metric(
            cartesian(2),
            lambda x: [[1 / x[1] ** 2, 0 * x[0]], [0 * x[0], 1 / x[1] ** 2]],
        )
        (found,) = holonomy_angles(
            half_plane,
            lambda t: (0.1 * admath.cos(t), 1.0 + 0.1 * admath.sin(t)),
            math.tau,
        )
        # A circle around the height 1 with the radius r has the area of a disc.
        exact = -math.tau * (1 / math.sqrt(1 - 0.01) - 1)
        self.assertAlmostEqual(found, exact, places=13)
        (back,) = holonomy_angles(
            half_plane,
            lambda t: (0.1 * admath.cos(t), 1.0 - 0.1 * admath.sin(t)),
            math.tau,
        )
        self.assertAlmostEqual(back, -exact, places=13)

    def test_more_dimensions(self) -> None:
        """Flat space turns nothing; a product of spheres turns two planes."""
        flat = Metric(
            cartesian(3),
            lambda x: [[2.0 if i == j else 0.5 for j in range(3)] for i in range(3)],
        )
        angles = holonomy_angles(
            flat, lambda t: (admath.cos(t), admath.sin(t), admath.sin(2 * t)), math.tau
        )
        self.assertLess(max(map(abs, angles)), 1e-7)

        def spheres(x: Sequence[Any]) -> list[list[Any]]:
            """Return two spheres with the radii one and two."""
            sizes = (
                1.0 + 0 * x[0],
                admath.sin(x[0]) ** 2,
                4.0 + 0 * x[0],
                4 * admath.sin(x[2]) ** 2,
            )
            return [
                [sizes[i] if i == j else 0.0 * x[0] for j in range(4)] for i in range(4)
            ]

        found = holonomy_angles(
            Metric(Chart("spheres", ("a", "b", "c", "d")), spheres),
            lambda t: (0.5 + 0 * t, t, 0.9 + 0 * t, t),
            math.tau,
        )
        exact = sorted(
            (
                abs(math.remainder(math.tau * (1 - math.cos(a)), math.tau))
                for a in (0.5, 0.9)
            ),
            reverse=True,
        )
        for a, b in zip(found, exact, strict=True):
            self.assertAlmostEqual(a, b, places=12)


def diagonal(a: float, b: float, c: float) -> tuple[tuple[float, ...], ...]:
    """Return a diagonal matrix."""
    return ((a, 0, 0), (0, b, 0), (0, 0, c))


def turned(axis: int, angle: Any) -> list[list[Any]]:
    """Return the rotation about one of the axes."""
    c, s, one = admath.cos(angle), admath.sin(angle), 1.0 + 0 * angle
    found: list[list[Any]] = [[0 * angle] * 3 for _ in range(3)]
    i, j = (axis + 1) % 3, (axis + 2) % 3
    found[axis][axis] = one
    found[i][i], found[i][j], found[j][i], found[j][j] = c, -s, s, c
    return found


def boom(axis: int, joint: int, at: Sequence[float], along: int) -> BodyPart:
    """Return a rod with the length one that turns about an axis."""

    def position(q: Sequence[Any]) -> list[Any]:
        """Return the middle of the rod."""
        rows = turned(axis, q[joint])
        return [at[i] + 0.5 * rows[i][along] for i in range(3)]

    size = [4 / 12] * 3
    size[along] = 0.01
    return BodyPart(4.0, diagonal(*size), position, lambda q: turned(axis, q[joint]))


def cat(parts: int) -> JointedBody:
    """Return a box with some booms that turn about different axes."""
    booms = (
        boom(0, 0, (0, 0.5, 0), 1),
        boom(1, 1, (0, 0, 0.5), 2),
        boom(2, 2, (0.5, 0, 0), 0),
    )
    box = BodyPart(20.0, diagonal(2, 2.5, 3), (0, 0, 0))
    return JointedBody([box, *booms[:parts]], parts)


class TurningTests(unittest.TestCase):
    """Turns without a torque."""

    def test_two_wheels(self) -> None:
        """A wheel on its axis turns the base by the ratio of the inertias."""
        wheel = BodyPart(
            1.0, diagonal(0.1, 0.1, 0.5), (0, 0, 0), lambda q: turned(2, q[0])
        )
        base = BodyPart(3.0, diagonal(1, 1, 1.5), (0, 0, 0))
        body = JointedBody([base, wheel], 1)
        self.assertAlmostEqual(body.base_rates([0.3])[2][0], -0.25, places=15)
        attitude = body.attitude_after(lambda t: [t], 2.0)
        self.assertAlmostEqual(rotation_logarithm(attitude)[2], -0.5, places=14)
        self.assertEqual(body.turn_per_area([0.3]), {})
        # There and back: nothing happens.
        back = body.attitude_after(lambda t: [admath.sin(t)], math.pi)
        self.assertLess(max(map(abs, rotation_logarithm(back))), 1e-14)

    def test_momentum(self) -> None:
        """The motion has no angular momentum: differences of the positions."""
        body, h = cat(3), 1e-4

        def joints(t: float) -> list[float]:
            """Return some motion of the joints."""
            return [0.4 * math.sin(t), 0.3 * t, -0.5 * math.cos(2 * t)]

        def path(t: Any) -> list[Any]:
            """Return the same motion for the solver."""
            return [0.4 * admath.sin(t), 0.3 * t, -0.5 * admath.cos(2 * t)]

        def pieces(t: float) -> list[tuple[float, list[float]]]:
            """Return masses and places of points that stand for all parts."""
            q, whole = joints(t), body.attitude_after(path, t) if t else None
            found = []
            for part in body.parts:
                at = part.position(q) if callable(part.position) else part.position
                rows = part.attitude(q) if part.attitude else turned(0, 0.0)
                size = [part.inertia[i][i] for i in range(3)]
                # Two points on every axis of the part have the same inertia.
                for i in range(3):
                    square = (sum(size) / 2 - size[i]) / part.mass
                    reach = math.copysign(math.sqrt(3 * abs(square)), square)
                    self.assertGreaterEqual(square, 0.0)
                    for sign in (-1, 1):
                        place = [
                            float(at[k]) + sign * reach * float(rows[k][i])
                            for k in range(3)
                        ]
                        if whole:
                            place = [
                                math.fsum(whole[k][m] * place[m] for m in range(3))
                                for k in range(3)
                            ]
                        found.append((part.mass / 6, place))
            total = math.fsum(m for m, _ in found)
            center = [math.fsum(m * p[k] for m, p in found) / total for k in range(3)]
            return [
                (m, [a - b for a, b in zip(p, center, strict=True)]) for m, p in found
            ]

        for t in (0.3, 1.1):
            sides = [pieces(t + s * h) for s in (-2, -1, 1, 2)]
            momentum = [0.0] * 3
            for index, (mass, place) in enumerate(pieces(t)):
                p = [side[index][1] for side in sides]
                speed = [
                    (p[0][k] - 8 * p[1][k] + 8 * p[2][k] - p[3][k]) / (12 * h)
                    for k in range(3)
                ]
                for k in range(3):
                    i, j = (k + 1) % 3, (k + 2) % 3
                    momentum[k] += mass * (place[i] * speed[j] - place[j] * speed[i])
            self.assertLess(max(map(abs, momentum)), 1e-9)

    def test_small_loops(self) -> None:
        """A small loop turns by its area times the curvature."""
        body, q = cat(3), (0.2, -0.1, 0.3)
        fields = body.turn_per_area(q)
        self.assertEqual(set(fields), {(0, 1), (0, 2), (1, 2)})
        for (i, j), field in fields.items():
            size = 1e-3

            def path(t: Any, i: int = i, j: int = j, size: float = size) -> list[Any]:
                """Return a circle through the start in the plane of two joints."""
                found = [v + 0 * t for v in q]
                found[i] = found[i] + size * admath.sin(t)
                found[j] = found[j] + size * (1 - admath.cos(t))
                return found

            turn = rotation_logarithm(body.attitude_after(path, math.tau))
            for a, b in zip(turn, field, strict=True):
                self.assertAlmostEqual(a / (math.pi * size**2), b, delta=3e-3)

    def test_speed_does_not_matter(self) -> None:
        """Only the path of the joints counts."""
        body = cat(3)

        def path(t: Any) -> list[Any]:
            """Return a loop of the joints."""
            return [0.2 + admath.sin(t), -0.1 + 0.5 * (1 - admath.cos(t)), 0.3 + 0 * t]

        one = body.attitude_after(path, math.tau)
        two = body.attitude_after(lambda t: path(t + 0.5 * admath.sin(t)), math.tau)
        for a, b in zip(one, two, strict=True):
            for x, y in zip(a, b, strict=True):
                self.assertAlmostEqual(x, y, places=13)

    def test_plan(self) -> None:
        """The joints return, the body has the wanted turn."""
        body, q, goal = cat(3), (0.2, -0.1, 0.3), (0.05, -0.07, 0.04)
        plan = body.plan_turn(q, goal, loops=5)
        for a, b in zip(rotation_logarithm(plan.attitude), goal, strict=True):
            self.assertAlmostEqual(a, b, places=9)
        for time in (0.0, plan.duration):
            for a, b in zip(plan.path(time), q, strict=True):
                self.assertAlmostEqual(float(a), b, places=12)
        self.assertEqual(plan.loops, 5)
        self.assertLess(max(plan.reach), 1.0)
        still = body.plan_turn(q, (0, 0, 0))
        self.assertEqual(still.reach, (0.0, 0.0, 0.0))

    def test_smallest_loop(self) -> None:
        """No loop nearby with the same turn has smaller motions."""
        body, q, goal = cat(3), (0.2, -0.1, 0.3), (0.03, 0.02, -0.02)
        plan = body.plan_turn(q, goal)
        # The path q + a sin t + b (1 - cos t) at two times gives both vectors.
        half = [float(v) for v in plan.path(math.pi)]
        two = [0.5 * (v - w) for v, w in zip(half, q, strict=True)]
        side = [float(v) for v in plan.path(0.5 * math.pi)]
        one = [v - w - b for v, w, b in zip(side, q, two, strict=True)]
        start, h = [*one, *two], 1e-4

        def turn(vector: Sequence[float]) -> list[float]:
            """Return the turn of one loop."""

            def path(t: Any) -> list[Any]:
                """Return the joints."""
                s, c = admath.sin(t), admath.cos(t)
                return [
                    v + a * s + b * (1 - c)
                    for v, a, b in zip(q, vector[:3], vector[3:], strict=True)
                ]

            return list(rotation_logarithm(body.attitude_after(path, math.tau)))

        rows = []
        for i in range(6):
            ends = []
            for sign in (1, -1):
                moved = list(start)
                moved[i] += sign * h
                ends.append(turn(moved))
            rows.append([(a - b) / (2 * h) for a, b in zip(*ends, strict=True)])
        # The size can only fall if the change of the turn is not zero: the ellipse is
        # a combination of the three gradients.
        square = tuple(
            tuple(math.fsum(r[i] * r[j] for r in rows) for j in range(3))
            for i in range(3)
        )
        right = tuple(
            math.fsum(r[i] * v for r, v in zip(rows, start, strict=True))
            for i in range(3)
        )
        weights = lu_solve(square, right)
        rest = [
            v - math.fsum(a * w for a, w in zip(r, weights, strict=True))
            for r, v in zip(rows, start, strict=True)
        ]
        self.assertLess(math.hypot(*rest), 5e-3 * math.hypot(*start))

    def test_plan_with_two_joints(self) -> None:
        """One ellipse of two joints turns mainly about one axis, others are refused."""
        body, q = cat(2), (0.2, -0.1)
        (field,) = body.turn_per_area(q).values()
        size = math.hypot(*field)
        goal = [0.05 * v / size for v in field]
        with self.assertRaises(ArithmeticError):
            body.plan_turn(q, [goal[1], -goal[0], 0.0], loops=2)

    def test_plan_in_the_plane(self) -> None:
        """Arms that move in a plane turn the body in this plane only."""

        def arm(side: int, joint: int) -> BodyPart:
            """Return a rod on one side of the box."""
            size = (0.01, 5 / 12, 5 / 12)

            def position(q: Sequence[Any]) -> list[Any]:
                """Return the middle of the rod."""
                rows = turned(2, q[joint])
                return [
                    side * (0.5 + 0.5 * rows[0][0]),
                    side * 0.5 * rows[1][0],
                    0 * rows[0][0],
                ]

            return BodyPart(
                5.0, diagonal(*size), position, lambda q: turned(2, q[joint])
            )

        box = BodyPart(20.0, diagonal(2, 2, 3), (0, 0, 0))
        body = JointedBody([box, arm(1, 0), arm(-1, 1)], 2)
        plan = body.plan_turn((-0.6, 1.0), (0, 0, math.radians(30)), loops=6)
        self.assertAlmostEqual(
            rotation_logarithm(plan.attitude)[2], math.radians(30), places=9
        )
        with self.assertRaises(ArithmeticError):
            body.plan_turn((-0.6, 1.0), (0.1, 0, 0), loops=6)

    def test_wrong_arguments(self) -> None:
        """Impossible bodies and paths are refused."""
        unit = diagonal(1, 1, 1)
        with self.assertRaises(ValueError):
            JointedBody([], 1)
        with self.assertRaises(ValueError):
            JointedBody([BodyPart(-1.0, unit, (0, 0, 0))], 1)
        with self.assertRaises(ValueError):
            JointedBody([BodyPart(1.0, diagonal(1, 1, -1), (0, 0, 0))], 1)
        with self.assertRaises(ValueError):
            JointedBody([BodyPart(1.0, unit, (0, 0))], 1)
        body = JointedBody([BodyPart(1.0, unit, (0, 0, 0))], 1)
        with self.assertRaises(ValueError):
            body.plan_turn([0.0], (0, 0, 1))
        with self.assertRaises(ValueError):
            body.attitude_after(lambda t: [t, t], 1.0)
        with self.assertRaises(ValueError):
            body.base_rates([0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
