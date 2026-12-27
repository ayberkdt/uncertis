"""Curves, submanifolds, level sets and neighbouring geodesics."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.numerics import admath
from uncertis.numerics.geometry import (
    Curve,
    GeodesicFlow,
    GeodesicSpread,
    Metric,
    Submanifold,
    cartesian,
    curve_from_curvatures,
    level_set_shape,
    tensor,
)
from uncertis.numerics.geometry.tensors import UP


def random_curve(rng: random.Random, dimension: int) -> Curve:
    """Return a smooth curve that fills all dimensions."""
    waves = [
        [(rng.gauss(0, 1), rng.uniform(0.3, 1.5), rng.uniform(0, 6)) for _ in range(3)]
        for _ in range(dimension)
    ]

    def function(t: Any) -> list[Any]:
        """Return a sum of waves for every coordinate."""
        return [
            admath.fsum([a * admath.sin(w * t + p) for a, w, p in row]) for row in waves
        ]

    return Curve(function, dimension)


def gram(rows: Sequence[Sequence[float]]) -> float:
    """Return the determinant of the products of some vectors."""
    m = [
        [math.fsum(a * b for a, b in zip(p, q, strict=True)) for q in rows]
        for p in rows
    ]
    value = 1.0
    for i in range(len(m)):
        value *= m[i][i]
        for r in range(i + 1, len(m)):
            share = m[r][i] / m[i][i]
            m[r] = [a - share * b for a, b in zip(m[r], m[i], strict=True)]
    return value


class CurveTests(unittest.TestCase):
    """Curvatures, frames and lengths."""

    def test_screw(self) -> None:
        """A screw has a constant curvature and torsion."""
        r, h = 2.0, 0.5
        screw = Curve(lambda t: (r * admath.cos(t), r * admath.sin(t), h * t), 3)
        frame = screw.frame(0.7)
        self.assertAlmostEqual(frame.curvatures[0], r / (r * r + h * h), places=14)
        self.assertAlmostEqual(frame.curvatures[1], h / (r * r + h * h), places=14)
        self.assertAlmostEqual(screw.length(0, 2), 2 * math.hypot(r, h), places=12)
        self.assertAlmostEqual(screw.length(2, 0), -2 * math.hypot(r, h), places=12)
        other = Curve(lambda t: (r * admath.cos(t), r * admath.sin(t), -h * t), 3)
        self.assertLess(other.frame(0.7).curvatures[1], 0.0)

    def test_sign_in_the_plane(self) -> None:
        """A turn to the left is positive."""
        left = Curve(lambda t: (3 * admath.cos(t), 3 * admath.sin(t)), 2)
        right = Curve(lambda t: (3 * admath.sin(t), 3 * admath.cos(t)), 2)
        self.assertAlmostEqual(left.frame(1.0).curvatures[0], 1 / 3, places=14)
        self.assertAlmostEqual(right.frame(1.0).curvatures[0], -1 / 3, places=14)

    def test_determinants(self) -> None:
        """The curvatures agree with their formula from determinants."""
        rng = random.Random(3)
        for _ in range(20):
            n = rng.randint(3, 5)
            curve, t = random_curve(rng, n), rng.uniform(-2, 2)
            frame, rows = curve.frame(t), curve.derivatives(t, n)[1:]
            size = [1.0, *(gram(rows[:k]) for k in range(1, n + 1))]
            for k in range(1, n):
                exact = math.sqrt(size[k - 1] * size[k + 1]) / size[k] / frame.speed
                self.assertAlmostEqual(
                    abs(frame.curvatures[k - 1]) / exact, 1.0, delta=1e-7
                )
            for u, v in itertools.combinations_with_replacement(frame.vectors, 2):
                product = math.fsum(a * b for a, b in zip(u, v, strict=True))
                self.assertAlmostEqual(product, float(u is v), places=13)

    def test_way_back(self) -> None:
        """The curvatures as functions of the length give the curve again."""
        r, h = 2.0, 0.5
        screw = Curve(lambda t: (r * admath.cos(t), r * admath.sin(t), h * t), 3)
        frame, size = screw.frame(0.0), math.hypot(r, h)
        found = curve_from_curvatures(
            [r / size**2, h / size**2], 5.0, point=frame.point, frame=frame.vectors
        )
        for a, b in zip(found.at(5.0)[0], screw(5.0 / size), strict=True):
            self.assertAlmostEqual(a, b, places=13)
        self.assertLess(found.drift, 1e-13)
        # The clothoid: a curvature that grows with the length.
        road = curve_from_curvatures([lambda s: 0.5 * s], 2.0)
        point, vectors = road.at(2.0)
        self.assertAlmostEqual(math.atan2(vectors[0][1], vectors[0][0]), 1.0, places=13)
        steps = 2000
        exact = math.fsum(
            math.cos(0.25 * (2.0 * (k + 0.5) / steps) ** 2) * 2.0 / steps
            for k in range(steps)
        )
        self.assertAlmostEqual(point[0], exact, places=6)

    def test_quiet_frame(self) -> None:
        """Against the frame of the curvatures it turns by the torsion."""
        r, h = 2.0, 0.5
        screw = Curve(lambda t: (r * admath.cos(t), r * admath.sin(t), h * t), 3)
        start, end = screw.frame(0.0), screw.frame(3.0)
        moved = screw.quiet_frame(0.0, 3.0, frame=start.vectors)
        products = [
            math.fsum(a * b for a, b in zip(moved[1], v, strict=True))
            for v in end.vectors
        ]
        angle = math.atan2(products[2], products[1])
        exact = -3.0 * h / math.hypot(r, h)
        self.assertAlmostEqual(angle, exact, places=9)
        self.assertAlmostEqual(products[0], 0.0, places=12)

    def test_straight_places(self) -> None:
        """Where a curve is straight only the quiet frame exists."""
        curve = Curve(lambda t: (t, t**3, 0 * t), 3)
        with self.assertRaises(ArithmeticError):
            curve.frame(0.0)
        vectors = curve.quiet_frame(-1.0, 1.0)
        self.assertAlmostEqual(vectors[0][1] / vectors[0][0], 3.0, places=9)

    def test_wrong_arguments(self) -> None:
        """Frames that do not belong to the curve are refused."""
        curve = Curve(lambda t: (t, t * t, t**3), 3)
        with self.assertRaises(ValueError):
            curve.quiet_frame(0.0, 1.0, frame=[[0, 1, 0], [1, 0, 0], [0, 0, 1]])
        with self.assertRaises(ValueError):
            curve_from_curvatures([1.0], 1.0, frame=[[1, 0], [1, 0]])
        with self.assertRaises(ValueError):
            curve_from_curvatures([], 1.0)
        with self.assertRaises(TypeError):
            Curve(3.0, 2)  # type: ignore[arg-type]


def random_surface(rng: random.Random, inner: int, space: int) -> Submanifold:
    """Return a bent submanifold."""
    rows = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(space)]

    def function(u: Sequence[Any]) -> list[Any]:
        """Return waves and squares of the parameters."""
        found = []
        for c in rows:
            value = c[2] * admath.sin(u[0] * c[3] + u[-1]) + c[4] * u[0] * u[-1]
            for i in range(inner):
                value = value + c[(i + 5) % 6] * u[i] + 0.3 * c[i] * u[i] ** 2
            found.append(value)
        return found

    return Submanifold(function, inner, space)


class SubmanifoldTests(unittest.TestCase):
    """Second form, principal curvatures and the equation of Gauss."""

    def test_ball(self) -> None:
        """A sphere bends alike in all directions."""
        ball = Submanifold(
            lambda u: (
                2 * admath.sin(u[0]) * admath.cos(u[1]),
                2 * admath.sin(u[0]) * admath.sin(u[1]),
                2 * admath.cos(u[0]),
            ),
            2,
            3,
        )
        shape = ball.shape((1.0, 0.5))
        for value in shape.principal()[0]:
            self.assertAlmostEqual(abs(value), 0.5, places=14)
        for a, b in zip(shape.mean_curvature, shape.point, strict=True):
            self.assertAlmostEqual(a, -b / 4, places=13)
        self.assertAlmostEqual(shape.scalar_curvature, 0.5, places=13)
        with self.assertRaises(ArithmeticError):
            ball.shape((0.0, 0.0))

    def test_inner_curvature(self) -> None:
        """Bending and inner measurements give the same curvature."""
        rng = random.Random(5)
        for _ in range(12):
            space = rng.randint(3, 5)
            inner = rng.randint(2, space - 1)
            surface = random_surface(rng, inner, space)
            u = tuple(rng.uniform(-1, 1) for _ in range(inner))
            shape = surface.shape(u)
            metric = Metric.induced(surface.map)
            exact = float(metric.scalar_curvature.at(u).nested())
            size = sum(v * v for h in shape.second for row in h for v in row)
            self.assertLess(abs(shape.scalar_curvature - exact), 1e-11 * size)

    def test_rolled_sheet(self) -> None:
        """A sheet can be rolled without an inner curvature."""
        roll = Submanifold(
            lambda u: (admath.cos(u[0]) * 3, admath.sin(u[0]) * 3, u[1]), 2, 3
        )
        shape = roll.shape((0.4, 2.0))
        values, directions = shape.principal()
        sizes = sorted(map(abs, values))
        self.assertAlmostEqual(sizes[0], 0.0, places=15)
        self.assertAlmostEqual(sizes[1], 1 / 3, places=14)
        flat = min(range(2), key=lambda i: abs(values[i]))
        self.assertAlmostEqual(abs(directions[flat][2]), 1.0, places=14)
        self.assertAlmostEqual(shape.scalar_curvature, 0.0, places=15)

    def test_level_sets(self) -> None:
        """Equation and parameters give the same bending."""
        shape = level_set_shape(
            lambda x: x[0] ** 2 + x[1] ** 2 + x[2] ** 2, (0, 0, 2.0)
        )
        self.assertEqual(shape.principal()[0], (-0.5, -0.5))
        self.assertEqual(shape.normals, ((0.0, 0.0, 1.0),))
        a, b = 0.7, -0.4
        graph = Submanifold(
            lambda u: (u[0], u[1], a * u[0] ** 2 + b * u[0] * u[1]), 2, 3
        )
        point = graph((0.3, 0.8))
        one = graph.shape((0.3, 0.8))
        two = level_set_shape(lambda x: a * x[0] ** 2 + b * x[0] * x[1] - x[2], point)
        sign = -1.0 if one.normals[0][2] * two.normals[0][2] < 0 else 1.0
        values = sorted(sign * v for v in two.principal()[0])
        for u, v in zip(one.principal()[0], values, strict=True):
            self.assertAlmostEqual(u, v, places=13)
        with self.assertRaises(ArithmeticError):
            level_set_shape(lambda x: x[0] ** 2 + x[1] ** 2, (0.0, 0.0))


def ball_metric(dimension: int, radius: float) -> Metric:
    """Return a sphere in coordinates that are projected from a pole."""

    def function(x: Sequence[Any]) -> list[list[Any]]:
        """Return the metric."""
        size = radius * radius + admath.fsum([v * v for v in x])
        value = 4 * radius**4 / size**2
        return [
            [value if i == j else 0.0 * x[0] for j in range(dimension)]
            for i in range(dimension)
        ]

    return Metric(cartesian(dimension), function)


class SpreadTests(unittest.TestCase):
    """Neighbouring geodesics and conjugate points."""

    def test_opposite_points(self) -> None:
        """Geodesics of a sphere meet at the opposite point and at the start."""
        for dimension, radius in ((2, 2.0), (3, 0.7)):
            metric = ball_metric(dimension, radius)
            x = (0.3, -0.2, 0.1)[:dimension]
            v = tensor(metric.chart, x, UP, (0.5, 0.4, -0.3)[:dimension])
            unit = math.pi * radius / float(metric.size(v))
            spread = GeodesicSpread(GeodesicFlow(metric), v, 2.3 * unit)
            points = spread.conjugate_points()
            self.assertEqual([p.multiplicity for p in points], [dimension - 1] * 2)
            for k, point in enumerate(points, 1):
                self.assertAlmostEqual(point.time / unit, k, places=12)
            for a, b in zip(points[1].point, x, strict=True):
                self.assertAlmostEqual(a, b, places=11)
            angle = 0.4 * math.pi
            factors = spread.spread(0.4 * unit)
            self.assertAlmostEqual(factors[-1], 1.0, places=12)
            self.assertAlmostEqual(factors[0], math.sin(angle) / angle, places=12)

    def test_two_spheres(self) -> None:
        """In a product both factors have their own conjugate points."""

        def function(x: Sequence[Any]) -> list[list[Any]]:
            """Return spheres with the radii one and one half."""
            a = 4 / (1 + x[0] ** 2 + x[1] ** 2) ** 2
            b = 4 * 0.5**4 / (0.25 + x[2] ** 2 + x[3] ** 2) ** 2
            sizes = (a, a, b, b)
            return [
                [sizes[i] if i == j else 0.0 * x[0] for j in range(4)] for i in range(4)
            ]

        metric = Metric(cartesian(4), function)
        # Both circles are run through with the speed one, away from the pole.
        one, two = 1.13 / 2, 0.2625 / 0.5
        start = (0.3, -0.2, 0.1, 0.05)
        rates = (0.6 * one, 0.8 * one, 0.8 * two, -0.6 * two)
        v = tensor(metric.chart, start, UP, rates)
        spread = GeodesicSpread(GeodesicFlow(metric), v, 4.0)
        found = [(p.time, p.multiplicity) for p in spread.conjugate_points()]
        self.assertEqual([m for _, m in found], [1, 2])
        self.assertAlmostEqual(found[0][0], math.pi / 2, places=11)
        self.assertAlmostEqual(found[1][0], math.pi, places=11)

    def test_saddle(self) -> None:
        """With a negative curvature neighbours never meet again."""
        metric = Metric(
            cartesian(2),
            lambda x: [[1 / x[1] ** 2, 0 * x[0]], [0 * x[0], 1 / x[1] ** 2]],
        )
        v = tensor(metric.chart, (0.0, 1.0), UP, (0.6, 0.8))
        spread = GeodesicSpread(GeodesicFlow(metric), v, 3.0)
        self.assertEqual(spread.conjugate_points(), ())
        self.assertAlmostEqual(spread.spread(3.0)[1], math.sinh(3.0) / 3.0, places=10)

    def test_change_of_the_start(self) -> None:
        """The change to first order is that of two geodesics."""
        metric = ball_metric(2, 1.0)
        flow = GeodesicFlow(metric)
        x, v = (0.2, 0.1), (0.7, -0.3)
        start = tensor(metric.chart, x, UP, v)
        spread = GeodesicSpread(flow, start, 1.0)
        step = 1e-5
        rate = (0.3, 0.8)

        def end(sign: float) -> Sequence[Any]:
            """Return the end of a geodesic with another velocity."""
            moved = [a + sign * step * b for a, b in zip(v, rate, strict=True)]
            return flow.exponential(tensor(metric.chart, x, UP, moved))

        change = spread.change(1.0, rate=rate)[0].components
        for a, p, q in zip(change, end(1.0), end(-1.0), strict=True):
            self.assertAlmostEqual(float(a), (float(p) - float(q)) / 2 / step, places=8)
        # Along the geodesic the field is the velocity itself.
        along = spread.change(0.6, start=v)[0].components
        speed = flow.geodesic(start).velocity(0.6).components
        for a, b in zip(along, speed, strict=True):
            self.assertAlmostEqual(float(a), float(b), places=12)

    def test_wrong_arguments(self) -> None:
        """Light rays, standing still and times outside are refused."""
        metric = ball_metric(2, 1.0)
        flow = GeodesicFlow(metric)
        with self.assertRaises(ValueError):
            GeodesicSpread(flow, tensor(metric.chart, (0.0, 0.0), UP, (0.0, 0.0)))
        spread = GeodesicSpread(flow, tensor(metric.chart, (0.0, 0.0), UP, (1.0, 0.0)))
        with self.assertRaises(ValueError):
            spread.change(2.0)
        light = Metric(
            cartesian(2), lambda x: [[-1.0 + 0 * x[0], 0 * x[0]], [0 * x[0], 1.0]]
        )
        with self.assertRaises(ValueError):
            GeodesicSpread(
                GeodesicFlow(light), tensor(light.chart, (0.0, 0.0), UP, (0.5, 1.0))
            )


if __name__ == "__main__":
    unittest.main()
