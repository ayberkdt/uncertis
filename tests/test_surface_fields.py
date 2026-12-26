"""Random fields on surfaces made of triangles."""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.linalg import Matrix, cholesky, cholesky_solve
from uncertis.numerics.surfaces import TriangleSurface
from uncertis.stats.processes import SurfaceField


def on_a_sphere(angle: float, length: float, smoothness: int) -> float:
    """Return the covariance of the field on the unit sphere by its series."""
    k = math.sqrt(8.0 * smoothness) / length
    size = 4.0 * math.pi * smoothness * k ** (2 * smoothness)
    x, before, here, total = math.cos(angle), 0.0, 1.0, []
    for n in range(400):
        weight = (2 * n + 1) / (4 * math.pi)
        total.append(weight * here * (k * k + n * (n + 1)) ** -(smoothness + 1))
        before, here = here, ((2 * n + 1) * x * here - n * before) / (n + 1)
    return size * math.fsum(total)


class FieldTests(unittest.TestCase):
    """Covariances, samples and maps."""

    def test_sphere(self) -> None:
        """The covariance on a ball approaches its series."""
        surface = TriangleSurface.sphere(3)
        # Point 0 is one of twelve with five neighbours, the last one has six.
        for source, allowed in ((0, 0.02), (641, 0.005)):
            for smoothness in (1, 2, 3):
                field = SurfaceField(surface, 1.2, smoothness=smoothness)
                start = surface.points[source]
                pairs = zip(field.covariances(source), surface.points, strict=True)
                for value, point in pairs:
                    angle = 2 * math.asin(min(1.0, 0.5 * math.dist(start, point)))
                    exact = on_a_sphere(angle, 1.2, smoothness)
                    self.assertAlmostEqual(value, exact, delta=allowed)

    def test_plane(self) -> None:
        """In a large flat piece the deviation approaches the given one."""
        errors = []
        for count in (16, 32):
            places = [8.0 * i / count for i in range(count + 1)]
            surface = TriangleSurface.grid(lambda u, v: (u, v, 0.0), places, places)
            field = SurfaceField(surface, 2.0, 3.0, smoothness=2)
            middle = (count // 2) * (count + 2)
            errors.append(math.sqrt(field.covariances(middle)[middle]) - 3.0)
            # At a border the field has nothing to lean on.
            self.assertGreater(math.sqrt(field.covariances(0)[0]), 4.0)
        self.assertGreater(errors[0] / errors[1], 2.0)
        self.assertLess(abs(errors[1]), 0.02)

    def test_deviations_and_even_fields(self) -> None:
        """Deviations agree with the covariances, and even fields have one."""
        surface = TriangleSurface.torus(2.0, 0.8, 11, 7)
        for smoothness in (1, 2, 3):
            field = SurfaceField(surface, 1.5, 2.0, smoothness=smoothness)
            for point in (0, 3, 40):
                self.assertAlmostEqual(
                    field.deviations[point] ** 2,
                    field.covariances(point)[point],
                    places=11,
                )
            one, two = field.covariances(3)[40], field.covariances(40)[3]
            self.assertAlmostEqual(one, two, places=13)
            even = SurfaceField(surface, 1.5, 2.0, smoothness=smoothness, even=True)
            self.assertAlmostEqual(even.covariances(3)[3], 4.0, places=11)
            self.assertEqual(even.deviations[0], 2.0)

    def test_samples(self) -> None:
        """Samples have the covariance of the field."""
        surface = TriangleSurface.torus(2.0, 0.8, 9, 6)
        for smoothness in (1, 2):
            field = SurfaceField(surface, 1.5, smoothness=smoothness)
            count = 3000
            rows = [field.sample(seed) for seed in range(count)]
            for i, j in ((0, 0), (0, 1), (5, 30)):
                exact = field.covariances(i)[j]
                found = math.fsum(r[i] * r[j] for r in rows) / count
                scatter = math.sqrt(
                    (field.deviations[i] * field.deviations[j]) ** 2 + exact**2
                )
                self.assertAlmostEqual(
                    found, exact, delta=4.0 * scatter / math.sqrt(count)
                )
        self.assertEqual(field.sample(7), field.sample(7))
        self.assertNotEqual(field.sample(7), field.sample(8))

    def test_map(self) -> None:
        """The map agrees with the dense formulas."""
        surface = TriangleSurface.torus(2.0, 0.8, 9, 6)
        size = len(surface.points)
        field = SurfaceField(surface, 1.5, 1.3)
        whole = [field.covariances(k) for k in range(size)]
        places = (3, (17, (0.2, 0.3, 0.5)), 44)
        rows = []
        for place in places:
            row = [0.0] * size
            if isinstance(place, int):
                row[place] = 1.0
            else:
                for p, w in zip(surface.triangles[place[0]], place[1], strict=True):
                    row[p] = w
            rows.append(row)
        readings, noise = (1.0, -0.4, 2.0), (0.1, 0.2, 0.3)
        cross = [
            [
                math.fsum(a * b for a, b in zip(row, column, strict=True))
                for column in whole
            ]
            for row in rows
        ]
        inner: Matrix = tuple(
            tuple(
                math.fsum(a * b for a, b in zip(row, line, strict=True))
                + (noise[i] ** 2 if i == j else 0.0)
                for j, line in enumerate(rows)
            )
            for i, row in enumerate(cross)
        )
        lower = cholesky(inner, symmetry_tolerance=1e-12)
        for mean in (0.5, None):
            found = field.predict(places, readings, noise, mean=mean)
            level, extra = mean, 0.0
            if level is None:
                ones = cholesky_solve(lower, (1.0, 1.0, 1.0))
                extra = 1.0 / math.fsum(ones)
                level = extra * math.fsum(
                    a * b for a, b in zip(ones, readings, strict=True)
                )
            weights = cholesky_solve(lower, tuple(r - level for r in readings))
            self.assertAlmostEqual(found.mean, level, places=12)
            spreads = found.deviations()
            for p in range(size):
                column = tuple(row[p] for row in cross)
                value = level + math.fsum(
                    a * b for a, b in zip(weights, column, strict=True)
                )
                self.assertAlmostEqual(found.values[p], value, places=11)
                solved = cholesky_solve(lower, column)
                variance = whole[p][p] - math.fsum(
                    a * b for a, b in zip(solved, column, strict=True)
                )
                variance += (1.0 - math.fsum(solved)) ** 2 * extra
                self.assertAlmostEqual(spreads[p], math.sqrt(variance), places=10)
        logs = math.fsum(math.log(lower[i][i]) for i in range(3))
        given = field.predict(places, readings, noise)
        solved = cholesky_solve(lower, readings)
        exact = (
            -0.5 * math.fsum(a * b for a, b in zip(solved, readings, strict=True))
            - logs
        )
        exact -= 1.5 * math.log(math.tau)
        self.assertAlmostEqual(given.log_evidence, exact, places=11)

    def test_fields_that_agree_with_readings(self) -> None:
        """Samples given the readings have the mean and the deviation of the map."""
        surface = TriangleSurface.torus(2.0, 0.8, 9, 6)
        field = SurfaceField(surface, 1.5, 1.3)
        places, readings = (3, (17, (0.2, 0.3, 0.5)), 44), (1.0, -0.4, 2.0)
        count = 4000
        for mean in (0.5, None):
            found = field.predict(places, readings, (0.1, 0.8, 0.0), mean=mean)
            rows = [found.sample(seed) for seed in range(count)]
            spreads = found.deviations()
            for p in (3, 10, 27, 50):
                values = [row[p] for row in rows]
                error = spreads[p] / math.sqrt(count)
                average = math.fsum(values) / count
                self.assertAlmostEqual(average, found.values[p], delta=4 * error)
                square = math.fsum((v - average) ** 2 for v in values) / count
                self.assertAlmostEqual(
                    math.sqrt(square) / spreads[p], 1.0, delta=4 / math.sqrt(2 * count)
                )
            # The third reading has no error, so every sample meets it.
            for row in rows[:20]:
                self.assertAlmostEqual(row[44], 2.0, places=10)

    def test_exact_readings(self) -> None:
        """Exact readings are met, and far away the mean returns."""
        surface = TriangleSurface.sphere(2, 10.0)
        field = SurfaceField(surface, 4.0, 2.0)
        found = field.predict((0, 9), (3.0, -1.0), 0.0, mean=1.0)
        self.assertAlmostEqual(found.values[0], 3.0, places=11)
        self.assertAlmostEqual(found.values[9], -1.0, places=11)
        self.assertAlmostEqual(found.deviations()[0], 0.0, places=6)
        with self.assertRaises(ValueError):
            field.predict((0, 0), (3.0, 2.0), 0.0)

    def test_wrong_arguments(self) -> None:
        """Wrong places and sizes are refused."""
        surface = TriangleSurface.sphere(0)
        with self.assertRaises(ValueError):
            SurfaceField(surface, 0.0)
        with self.assertRaises(ValueError):
            SurfaceField(surface, 1.0, smoothness=0)
        field = SurfaceField(surface, 1.0)
        for place in (99, (0, (0.5, 0.6, 0.2)), (50, (1.0, 0.0, 0.0))):
            with self.assertRaises(ValueError):
                field.covariances(place)
        with self.assertRaises(ValueError):
            field.predict((0, 1), (1.0,), 0.1)


if __name__ == "__main__":
    unittest.main()
