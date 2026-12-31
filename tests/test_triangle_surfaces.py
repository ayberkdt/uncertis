"""Triangle surfaces: checks, curvature, operators, distances, flows and files."""

from __future__ import annotations

import itertools
import math
import random
import tempfile
import unittest
from collections.abc import Sequence
from operator import mul
from pathlib import Path

from uncertis.numerics.surfaces import (
    TriangleSurface,
    balanced,
    circulations,
    edge_flow,
    flow_parts,
    mass_matrix,
    masses,
    read_surface,
    stiffness,
    surface_distances,
    surface_gradient,
    surface_spectrum,
    write_surface,
)
from uncertis.numerics.surfaces.flows import _products


def cube() -> TriangleSurface:
    """Return the unit cube with twelve triangles."""
    points = list(itertools.product((0.0, 1.0), repeat=3))
    sides = ((0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6), (0, 1, 3, 2))
    faces = [*sides, (4, 6, 7, 5)]
    return TriangleSurface(
        points, [t for a, b, c, d in faces for t in ((a, b, c), (a, c, d))]
    )


def strip() -> TriangleSurface:
    """Return a bent ring with two borders."""
    return TriangleSurface.grid(
        lambda u, v: (u * math.cos(v), u * math.sin(v), 0.2 * u * u),
        [1.0, 1.5, 2.0],
        [math.tau * k / 12 for k in range(12)],
        closed=(False, True),
    )


class MeshTests(unittest.TestCase):
    """Checks, topology and curvature."""

    def test_last_digits_do_not_choose_the_triangles(self) -> None:
        """The cells of a pipe have two diagonals of the same length."""
        found = set()
        for seed in range(4):
            noise = random.Random(seed)

            def pipe(u: float, v: float, noise: random.Random = noise) -> list[float]:
                """Return a point whose last digits differ from run to run."""
                away = 5.0 + 2.0 * math.cos(v)
                point = (away * math.cos(u), away * math.sin(u), 2.0 * math.sin(v))
                return [x * (1.0 + noise.uniform(-1e-15, 1e-15)) for x in point]

            surface = TriangleSurface.grid(
                pipe,
                [0.1 * k for k in range(8)],
                [math.tau * k / 9 for k in range(9)],
                closed=(False, True),
            )
            found.add(surface.triangles)
        self.assertEqual(len(found), 1)

    def test_shapes(self) -> None:
        """Numbers of Euler, handles, areas and volumes."""
        for surface, euler, handles, borders in (
            (cube(), 2, 0, 0),
            (TriangleSurface.sphere(1), 2, 0, 0),
            (TriangleSurface.torus(2.0, 0.7, 12, 7), 0, 1, 0),
            (strip(), 0, 0, 2),
        ):
            self.assertEqual(surface.euler, euler)
            self.assertEqual(surface.handles, handles)
            self.assertEqual(len(surface.borders), borders)
            self.assertAlmostEqual(
                math.fsum(surface.missing_angles), math.tau * euler, places=11
            )
            self.assertAlmostEqual(
                math.fsum(surface.point_areas), surface.area, places=12
            )
            self.assertAlmostEqual(math.fsum(masses(surface)), surface.area, places=12)
        self.assertAlmostEqual(cube().area, 6.0, places=14)
        self.assertAlmostEqual(cube().volume, 1.0, places=14)
        for angle in cube().missing_angles:
            self.assertAlmostEqual(angle, math.pi / 2, places=14)
        with self.assertRaises(ValueError):
            _ = strip().volume

    def test_two_parts(self) -> None:
        """Two balls are one surface with two parts."""
        ball = TriangleSurface.sphere(0)
        shifted = [(x + 5.0, y, z) for x, y, z in ball.points]
        both = TriangleSurface(
            [*ball.points, *shifted],
            [
                *ball.triangles,
                *((a + 12, b + 12, c + 12) for a, b, c in ball.triangles),
            ],
        )
        self.assertEqual((len(both.parts), both.euler, both.handles), (2, 4, 0))

    def test_curvature_of_a_ball(self) -> None:
        """Curvatures approach those of the ball."""
        surface = TriangleSurface.sphere(3, 2.0)
        for value in surface.curvatures:
            self.assertAlmostEqual(value, 0.25, delta=0.01)
        for bend, point in zip(surface.mean_curvatures, surface.points, strict=True):
            for a, b in zip(bend, point, strict=True):
                self.assertAlmostEqual(a, -b / 4.0, delta=0.01)
        self.assertAlmostEqual(surface.area, 16 * math.pi, delta=0.3)

    def test_areas_of_the_corners(self) -> None:
        """The corners of a triangle share its area by distance."""
        flat = TriangleSurface([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
        for found, exact in zip(flat.point_areas, (0.25, 0.125, 0.125), strict=True):
            self.assertAlmostEqual(found, exact, places=15)
        # With an obtuse angle the corner there gets one half.
        flat = TriangleSurface([(0, 0, 0), (1, 0, 0), (-1, 1, 0)], [(0, 1, 2)])
        for found, exact in zip(flat.point_areas, (0.25, 0.125, 0.125), strict=True):
            self.assertAlmostEqual(found, exact, places=15)
        # Nearest corner, counted on a fine net of an acute triangle.
        corners = [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (1.0, 2.5, 0.0)]
        flat = TriangleSurface(corners, [(0, 1, 2)])
        counts, fine = [0, 0, 0], 300
        for i in range(fine):
            for j in range(fine - i):
                u, v = (i + 1 / 3) / fine, (j + 1 / 3) / fine
                place = (3.0 * u + v, 2.5 * v, 0.0)
                gaps = [math.dist(place, c) for c in corners]
                counts[gaps.index(min(gaps))] += 1
        for found, count in zip(flat.point_areas, counts, strict=True):
            self.assertAlmostEqual(found / flat.area, count / sum(counts), delta=0.01)

    def test_what_is_no_surface(self) -> None:
        """Damaged lists are refused with the place."""
        square = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)]
        for triangles, words in (
            ([(0, 1, 2), (0, 1, 4)], "same direction"),
            ([(0, 1, 2), (0, 3, 4)], "separate fans"),
            ([(0, 1, 2), (0, 2, 3)], "belongs to no triangle"),
            ([(0, 1, 1)], "wrong point numbers"),
            ([(0, 1, 9)], "wrong point numbers"),
            ([], "at least one"),
        ):
            with self.assertRaisesRegex(ValueError, words):
                TriangleSurface(square, triangles)
        with self.assertRaisesRegex(ValueError, "no area"):
            TriangleSurface([(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(0, 1, 2)])
        with self.assertRaisesRegex(ValueError, "finite"):
            TriangleSurface([(0, 0, math.nan), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])


class OperatorTests(unittest.TestCase):
    """Functions on a surface."""

    def test_linear_functions(self) -> None:
        """In a plane a linear function has its gradient and no Laplace term."""
        rng = random.Random(1)
        plane = TriangleSurface.grid(
            lambda u, v: (u + 0.1 * math.sin(7 * v), v + 0.1 * math.sin(5 * u), 0.0),
            [0.25 * i for i in range(5)],
            [0.25 * i for i in range(5)],
        )
        slope = (rng.gauss(0, 1), rng.gauss(0, 1))
        values = [slope[0] * x + slope[1] * y for x, y, _ in plane.points]
        for found in surface_gradient(plane, values):
            self.assertAlmostEqual(found[0], slope[0], places=12)
            self.assertAlmostEqual(found[1], slope[1], places=12)
        image = stiffness(plane).matvec(values)
        border = {p for loop in plane.borders for p in loop}
        for p, value in enumerate(image):
            if p not in border:
                self.assertAlmostEqual(value, 0.0, places=13)
        energy = math.fsum(map(mul, values, image))
        self.assertAlmostEqual(
            energy, (slope[0] ** 2 + slope[1] ** 2) * plane.area, places=12
        )

    def test_tones_of_a_ball(self) -> None:
        """Eigenvalues approach ``l (l + 1)`` with the second order."""
        errors = []
        for level in (2, 3):
            found = surface_spectrum(TriangleSurface.sphere(level), 9)
            self.assertAlmostEqual(found.values[0], 0.0, places=8)
            self.assertLess(max(found.errors), 1e-6)
            errors.append((max(found.values[1:4]) - 2.0, max(found.values[4:9]) - 6.0))
        for coarse, fine in zip(*errors, strict=True):
            self.assertGreater(math.log2(coarse / fine), 1.8)
            self.assertLess(math.log2(coarse / fine), 2.2)
        self.assertLess(errors[1][1], 0.02)

    def test_masses(self) -> None:
        """The masses are integrals, and their mean cancels the largest error."""
        surface = TriangleSurface.torus(2.0, 0.8, 9, 6)
        x = [p[0] for p in surface.points]
        exact = []
        for (a, b, c), area in zip(surface.triangles, surface.areas, strict=True):
            # The rule of the middles of the sides is exact for squares.
            middles = ((x[a] + x[b]) / 2, (x[b] + x[c]) / 2, (x[c] + x[a]) / 2)
            exact.extend(area / 3 * m * m for m in middles)
        product = math.fsum(map(mul, mass_matrix(surface, 1.0).matvec(x), x))
        self.assertAlmostEqual(product / math.fsum(exact), 1.0, places=13)
        lumped = mass_matrix(surface, 0.0)
        for i, j, value in lumped.to_triplets():
            self.assertEqual(i, j)
            self.assertAlmostEqual(value, masses(surface)[i], places=14)
        for spread in (0.0, 0.3, 1.0):
            sums = mass_matrix(surface, spread).matvec([1.0] * len(x))
            for one, two in zip(sums, masses(surface), strict=True):
                self.assertAlmostEqual(one, two, places=14)
        with self.assertRaises(ValueError):
            mass_matrix(surface, 1.1)
        # Waves on a flat sheet of equal triangles: the error has the fourth order.
        rates = []
        for count in (12, 24):
            step = 1.0 / count
            sheet = TriangleSurface.grid(
                lambda u, v: (u + 0.5 * v, math.sqrt(0.75) * v, 0.0),
                [step * i for i in range(count + 1)],
                [step * i for i in range(count + 1)],
            )
            k = (4.0, 2.5)
            wave = [math.cos(k[0] * p[0] + k[1] * p[1]) for p in sheet.points]
            middle = (count // 2) * (count + 2)
            ratio = stiffness(sheet).matvec(wave)[middle]
            ratio /= mass_matrix(sheet).matvec(wave)[middle]
            rates.append(abs(ratio - k[0] ** 2 - k[1] ** 2))
        self.assertGreater(math.log2(rates[0] / rates[1]), 3.9)

    def test_functions_are_orthonormal(self) -> None:
        """The tones are orthonormal and solve the equation."""
        surface = TriangleSurface.torus(2.0, 1.0, 14, 9)
        found, weights = surface_spectrum(surface, 6), mass_matrix(surface)
        matrix = stiffness(surface)
        for i, one in enumerate(found.functions):
            image, load = matrix.matvec(one), weights.matvec(one)
            for j, two in enumerate(found.functions):
                product = math.fsum(map(mul, load, two))
                self.assertAlmostEqual(product, float(i == j), places=10)
            for a, b in zip(image, load, strict=True):
                self.assertAlmostEqual(a, found.values[i] * b, places=6)

    def test_balance(self) -> None:
        """Heat from one pole of a ball to the other one."""
        surface = TriangleSurface.sphere(3)
        weights = masses(surface)
        height = [z for _, _, z in surface.points]
        heat = [2.0 * m * z for m, z in zip(weights, height, strict=True)]
        found = balanced(surface, heat)
        for a, b in zip(found, height, strict=True):
            self.assertAlmostEqual(a, b, delta=0.003)
        with self.assertRaises(ValueError):
            balanced(surface, weights)


class DistanceTests(unittest.TestCase):
    """Exact shortest ways."""

    def test_cube(self) -> None:
        """Opposite corners of a cube have the distance ``sqrt(5)``."""
        surface = cube()
        found = surface_distances(surface, 0)
        for point, value in zip(surface.points, found.distances, strict=True):
            exact = {0: 0.0, 1: 1.0, 2: math.sqrt(2.0), 3: math.sqrt(5.0)}[
                round(sum(point))
            ]
            self.assertAlmostEqual(value, exact, places=14)
        way = found.path(7)
        self.assertEqual((way[0], way[-1]), (surface.points[0], surface.points[7]))
        self.assertEqual(len(way), 3)
        self.assertAlmostEqual(way[1][0] % 1.0 + way[1][1] % 1.0 + way[1][2] % 1.0, 0.5)

    def test_around_a_corner(self) -> None:
        """A way around a hole bends at its corners."""
        square = TriangleSurface.grid(
            lambda u, v: (u, v, 0.0), list(range(6)), list(range(6))
        )
        # Take out the four squares in the middle.
        kept = [
            t
            for t in square.triangles
            if not all(1 <= square.points[p][k] <= 4 for p in t for k in (0, 1))
        ]
        used = sorted({p for t in kept for p in t})
        number = {p: k for k, p in enumerate(used)}
        surface = TriangleSurface(
            [square.points[p] for p in used],
            [(number[a], number[b], number[c]) for a, b, c in kept],
        )
        places = {p[:2]: k for k, p in enumerate(surface.points)}
        found = surface_distances(surface, places[0.0, 2.0])
        exact = math.hypot(1, 1) + 3.0 + math.hypot(1, 1)
        self.assertAlmostEqual(found.distances[places[5.0, 2.0]], exact, places=13)
        way = found.path(places[5.0, 2.0])
        length = math.fsum(math.dist(a, b) for a, b in itertools.pairwise(way))
        self.assertAlmostEqual(length, exact, places=13)
        self.assertIn((1.0, 1.0, 0.0), way)
        self.assertIn((4.0, 1.0, 0.0), way)

    def test_rules_of_a_distance(self) -> None:
        """Symmetry, triangles, and ways that have the length of the distance."""
        rng = random.Random(6)
        surface = TriangleSurface.torus(2.0, 0.9, 11, 7)
        rough = TriangleSurface(
            [tuple(v + rng.uniform(-0.1, 0.1) for v in p) for p in surface.points],
            surface.triangles,
        )
        tables = [surface_distances(rough, k) for k in range(12)]
        for i, j in itertools.combinations(range(12), 2):
            one, two = tables[i].distances[j], tables[j].distances[i]
            self.assertAlmostEqual(one, two, places=12)
            for k in range(12):
                self.assertLessEqual(
                    one, tables[i].distances[k] + tables[k].distances[j] + 1e-12
                )
        for point in range(len(rough.points)):
            way = tables[3].path(point)
            length = math.fsum(math.dist(a, b) for a, b in itertools.pairwise(way))
            self.assertAlmostEqual(length, tables[3].distances[point], places=12)

    def test_work(self) -> None:
        """Bundles are cut where they would cross a shorter way."""
        found = surface_distances(TriangleSurface.sphere(2), 0)
        self.assertLess(found.windows, 3300)

    def test_several_sources(self) -> None:
        """With several sources the nearest one counts."""
        surface = TriangleSurface.sphere(2)
        both = surface_distances(surface, (0, 5)).distances
        one, two = (surface_distances(surface, k).distances for k in (0, 5))
        for value, a, b in zip(both, one, two, strict=True):
            self.assertAlmostEqual(value, min(a, b), places=13)

    def test_no_way(self) -> None:
        """Between two parts there is no way."""
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (5, 0, 0), (6, 0, 0), (5, 1, 0)]
        surface = TriangleSurface(points, [(0, 1, 2), (3, 4, 5)])
        found = surface_distances(surface, 0)
        self.assertEqual(found.distances[4], math.inf)
        with self.assertRaises(ValueError):
            found.path(4)
        with self.assertRaises(ValueError):
            surface_distances(surface, 6)


def whirls(surface: TriangleSurface, flow: Sequence[float]) -> list[float]:
    """Return the work around every triangle."""
    place = {edge: k for k, edge in enumerate(surface.edges)}
    return [
        math.fsum(
            flow[place[min(i, j), max(i, j)]] * (1 if i < j else -1)
            for i, j in ((a, b), (b, c), (c, a))
        )
        for a, b, c in surface.triangles
    ]


def sources(surface: TriangleSurface, flow: Sequence[float]) -> list[float]:
    """Return what leaves every point."""
    found = [0.0] * len(surface.points)
    for (a, b), value in zip(surface.edges, _products(surface, flow), strict=True):
        found[a] -= value
        found[b] += value
    return found


class FlowTests(unittest.TestCase):
    """The three parts of a flow."""

    def test_parts(self) -> None:
        """The parts add up, are orthogonal, and have their properties."""
        rng = random.Random(2)
        for surface, count in (
            (TriangleSurface.sphere(1), 0),
            (TriangleSurface.torus(2.0, 0.8, 9, 6), 2),
            (strip(), 1),
            (TriangleSurface.grid(lambda u, v: (u, v, u * v), [0, 1, 2], [0, 1, 2]), 0),
        ):
            flow = [rng.gauss(0, 1) for _ in surface.edges]
            found = flow_parts(surface, flow)
            parts = found.slope, found.whirl, found.circulation
            for value, *shares in zip(flow, *parts, strict=True):
                self.assertAlmostEqual(math.fsum(shares), value, places=13)
            for one, two in itertools.combinations(parts, 2):
                product = math.fsum(map(mul, _products(surface, one), two))
                self.assertAlmostEqual(product, 0.0, places=12)
            self.assertAlmostEqual(math.fsum(found.shares), 1.0, places=13)
            self.assertLess(max(map(abs, whirls(surface, found.slope))), 1e-13)
            self.assertLess(max(map(abs, sources(surface, found.whirl))), 1e-12)
            around = circulations(surface)
            self.assertEqual(len(around), count)
            for basis in around:
                self.assertLess(max(map(abs, whirls(surface, basis))), 1e-13)
                self.assertLess(max(map(abs, sources(surface, basis))), 1e-13)

    def test_energy_of_a_slope(self) -> None:
        """The product of a slope with itself is that of the Laplace operator."""
        rng = random.Random(4)
        surface = TriangleSurface.torus(2.0, 0.8, 9, 6)
        u = [rng.gauss(0, 1) for _ in surface.points]
        slope = [u[b] - u[a] for a, b in surface.edges]
        one = math.fsum(map(mul, _products(surface, slope), slope))
        two = math.fsum(map(mul, stiffness(surface).matvec(u), u))
        self.assertAlmostEqual(one / two, 1.0, places=12)
        found = flow_parts(surface, slope)
        self.assertAlmostEqual(found.shares[0], 1.0, places=12)
        mean = math.fsum(u) / len(u)
        for a, b in zip(found.potential, u, strict=True):
            self.assertAlmostEqual(a, b - mean, places=11)

    def test_wind_around_a_ring(self) -> None:
        """A wind around a ring is circulation, a turning ball has whirls only."""
        ring = TriangleSurface.torus(3.0, 0.5, 40, 10)
        wind = [
            (-y / (x * x + y * y), x / (x * x + y * y), 0.0) for x, y, _ in ring.points
        ]
        found = flow_parts(ring, edge_flow(ring, wind))
        self.assertGreater(found.shares[2], 0.999)
        ball = TriangleSurface.sphere(2)
        turning = flow_parts(
            ball, edge_flow(ball, [(-y, x, 0) for x, y, _ in ball.points])
        )
        self.assertGreater(turning.shares[1], 0.999)


class FileTests(unittest.TestCase):
    """STL and OBJ files."""

    def test_round_trips(self) -> None:
        """Surfaces come back from files."""
        surface = strip()
        with tempfile.TemporaryDirectory() as folder:
            for name, text in (("a.stl", False), ("b.stl", True), ("c.obj", False)):
                path = Path(folder) / name
                write_surface(path, surface, text=text)
                found = read_surface(path)
                self.assertEqual(
                    (len(found.points), len(found.triangles), len(found.borders)),
                    (len(surface.points), len(surface.triangles), 2),
                )
                self.assertAlmostEqual(found.area, surface.area, places=6)
                if name != "a.stl":
                    self.assertEqual(set(found.points), set(surface.points))

    def test_faces_and_counting_back(self) -> None:
        """Squares are cut, and negative numbers count from the end."""
        text = "# a square\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4/1 -3/2 -2/3 -1/4\n"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "square.obj"
            path.write_text(text, encoding="utf-8")
            found = read_surface(path)
        self.assertEqual(found.triangles, ((0, 1, 2), (0, 2, 3)))

    def test_damaged_files(self) -> None:
        """Damaged files are refused with the line."""
        with tempfile.TemporaryDirectory() as folder:
            for name, content, words in (
                ("a.stl", b"not a surface", "neither|no complete"),
                ("b.stl", b"solid x\nvertex 1 2\n", "line 2"),
                ("c.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 x\n", "line 4"),
                ("d.obj", b"v 0 0 zero\n", "line 1"),
                ("e.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n", "line 4"),
                ("g.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 -4\n", "line 4"),
                ("h.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n", "three corners"),
                ("f.ply", b"", "end with"),
            ):
                path = Path(folder) / name
                path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, words):
                    read_surface(path)


if __name__ == "__main__":
    unittest.main()
