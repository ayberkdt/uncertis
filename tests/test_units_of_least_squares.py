"""Nonlinear least-squares solvers for data and unknowns in every unit.

A curve is fitted with its data and its parameters in units that differ by up to
twenty-four orders. A solver may fail, but it may not return a point as converged that
is no solution. Before ADR-0697 five of the six solvers returned their start as
converged for data of ``1e-6``.

References:
    [EQ-INV-UNIT-001], [EQ-INV-UNIT-002], [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from typing import Any

from uncertis import inverse
from uncertis.inverse.nonlinear._fitting_units import (
    Measure,
    fits_the_step,
    measured_sizes,
    typical_objective,
)
from uncertis.numerics import optimize
from uncertis.numerics.linalg import DiagonalCovariance, DiagonalOperator
from uncertis.numerics.optimize._variable_unit import RunSlopes, VariableUnits

Vector = tuple[float, ...]
TIMES = [0.2 * i for i in range(12)]
CURVE = [1.7 * math.exp(-0.9 * t) + 0.02 * math.sin(7 * i) for i, t in enumerate(TIMES)]
LINE = [1.7 + 0.4 * t + 0.02 * math.sin(7 * i) for i, t in enumerate(TIMES)]


def exponential(z: Sequence[float], t: float) -> tuple[float, Vector]:
    """Return a decay and its derivatives.

    References:
        [EQ-INV-GN-001]. An invented model.

    """
    share = math.exp(min(-z[1] * t, 700.0))
    return z[0] * share, (share, -t * z[0] * share)


def bent_line(z: Sequence[float], t: float) -> tuple[float, Vector]:
    """Return a line whose intercept enters with a square, and its derivatives.

    References:
        [EQ-INV-GN-001]. An invented model.

    """
    return z[0] * (1.0 + 0.01 * z[0]) + z[1] * t, (1.0 + 0.02 * z[0], t)


def squared_line(z: Sequence[float], t: float) -> tuple[float, Vector]:
    """Return a line with its square, and the derivatives.

    References:
        [EQ-INV-GN-001]. An invented model.

    """
    line = z[0] + z[1] * t
    return 0.25 * line * line + z[0], (0.5 * line + 1.0, 0.5 * line * t)


Curve = Callable[[Sequence[float], float], tuple[float, Vector]]


def model(
    curve: Curve, units: Sequence[float], w: float, differences: bool = False
) -> Any:
    """Return a forward model with its unknowns and its data in other units.

    References:
        [EQ-INV-GN-001], [EQ-INV-GN-002].

    """

    def rows(x: Sequence[float]) -> list[tuple[float, Vector]]:
        """Return values and derivatives at every time."""
        z = [v / u for v, u in zip(x, units, strict=True)]
        return [curve(z, t) for t in TIMES]

    def value(x: Sequence[float]) -> list[float]:
        """Return the curve."""
        return [w * v for v, _ in rows(x)]

    n = len(units)
    if differences:
        return inverse.CallbackForward(
            n,
            len(TIMES),
            value,
            derivative="central_difference",
            allow_dense_fd_vjp=True,
        )

    def jvp(x: Sequence[float], v: Sequence[float]) -> list[float]:
        """Return the derivative along a direction."""
        way = [a / u for a, u in zip(v, units, strict=True)]
        return [
            w * math.fsum(a * b for a, b in zip(row, way, strict=True))
            for _, row in rows(x)
        ]

    def vjp(x: Sequence[float], e: Sequence[float]) -> list[float]:
        """Return the transposed derivative times a residual."""
        table = [row for _, row in rows(x)]
        return [
            w
            * math.fsum(a * row[k] for a, row in zip(e, table, strict=True))
            / units[k]
            for k in range(n)
        ]

    return inverse.CallbackForward(n, len(TIMES), value, jvp=jvp, vjp=vjp)


def bounded(
    forward: Any, data: Sequence[float], u: Vector, w: float, x0: Vector
) -> Any:
    """Fit inside of bounds."""
    return inverse.bounded_gauss_newton(
        forward, data, [-20.0 * v for v in u], [20.0 * v for v in u], x0
    )


def robust(forward: Any, data: Sequence[float], u: Vector, w: float, x0: Vector) -> Any:
    """Fit with a robust loss."""
    return inverse.robust_gauss_newton(forward, data, threshold=0.05 * w, initial=x0)


def krylov(forward: Any, data: Sequence[float], u: Vector, w: float, x0: Vector) -> Any:
    """Fit by the matrix-free method of Gauss and Newton."""
    return inverse.gauss_newton_krylov(forward, data, initial=x0)


def newton(forward: Any, data: Sequence[float], u: Vector, w: float, x0: Vector) -> Any:
    """Fit by the trust-region method."""
    return inverse.newton_trust_region_inversion(forward, data, initial=x0)


SOLVERS = {"bounded": bounded, "robust": robust, "Krylov": krylov, "Newton": newton}
UNITS = (
    (1.0, 1.0),
    (2.0**-30, 2.0**-30),
    (2.0**30, 2.0**30),
    (2.0**-20, 2.0**20),
    (1.0, 2.0**-30),
)


class UnitsOfFitsTests(unittest.TestCase):
    """The same fit in many units."""

    def test_every_solver_in_every_unit(self) -> None:
        """All of them converge to the same parameters from a start of their size."""
        for name, solve in SOLVERS.items():
            for differences in (False, True):
                wanted = None
                for u in UNITS:
                    for w in (1.0, 2.0**-20, 2.0**20):
                        with self.subTest(name, d=differences, u=u, w=w):
                            found = solve(
                                model(exponential, u, w, differences),
                                [w * y for y in CURVE],
                                u,
                                w,
                                (1.0 * u[0], 0.3 * u[1]),
                            )
                            z = [a / b for a, b in zip(found.estimate, u, strict=True)]
                            wanted = wanted or z
                            self.assertTrue(found.converged, found.stop_reason)
                            for a, b in zip(z, wanted, strict=True):
                                self.assertAlmostEqual(a, b, delta=1e-5)

    def test_a_separable_fit(self) -> None:
        """The decay rate alone, with the amplitude projected out."""
        for unit in (1.0, 2.0**-30, 2.0**30):
            for w in (1.0, 2.0**-20, 2.0**20):
                for start in (0.3 * unit, 0.0):
                    with self.subTest(unit=unit, w=w, start=start):
                        found = inverse.variable_projection(
                            lambda a, unit=unit: [
                                (math.exp(-a[0] / unit * t),) for t in TIMES
                            ],
                            [w * y for y in CURVE],
                            [start],
                            derivative="central_difference",
                        )
                        self.assertTrue(found.converged, found.stop_reason)
                        self.assertAlmostEqual(
                            found.alpha[0] / unit, 0.9042812, delta=1e-6
                        )
                        self.assertAlmostEqual(
                            found.coefficients[0] / w, 1.7109746, delta=1e-6
                        )

    def test_a_start_at_zero(self) -> None:
        """No solver calls a point converged that is no solution, and most find it."""
        found_it = 0
        for name, solve in SOLVERS.items():
            for u in UNITS:
                for w in (1.0, 2.0**-20, 2.0**20):
                    with self.subTest(name, u=u, w=w):
                        found = solve(
                            model(bent_line, u, w),
                            [w * y for y in LINE],
                            u,
                            w,
                            (0.0, 0.0),
                        )
                        found_it += found.converged
                        if found.converged:
                            z = [a / b for a, b in zip(found.estimate, u, strict=True)]
                            self.assertAlmostEqual(z[0], 1.6768, delta=2e-3)
                            self.assertAlmostEqual(z[1], 0.39845, delta=2e-3)

        self.assertGreaterEqual(found_it, 45)

    def test_random_units(self) -> None:
        """Random units, starts at the size of the solution, at zero, and at 1e-9."""
        rng = random.Random(21)
        answers = 0
        for case in range(240):
            name = rng.choice(tuple(SOLVERS))
            span = rng.choice((10, 30, 40))
            u = (2.0 ** rng.randint(-span, span), 2.0 ** rng.randint(-span, span))
            w = 2.0 ** rng.randint(-span, span)
            start = rng.choice(((0.5 * u[0], 0.1 * u[1]), (0.0, 0.0), (1e-9, 1e-9)))
            if name == "bounded":
                start = tuple(min(v, 10.0 * s) for v, s in zip(start, u, strict=True))
            with self.subTest(case=case, solver=name, u=u, w=w, start=start):
                found = SOLVERS[name](
                    model(bent_line, u, w), [w * y for y in LINE], u, w, start
                )
                z = [a / b for a, b in zip(found.estimate, u, strict=True)]
                near = abs(z[0] - 1.677) < 0.01 and abs(z[1] - 0.3985) < 0.01
                other = z[0] < -50.0  # the parabola has a second root
                self.assertTrue(near or other or not found.converged, (z, found))
                answers += near
        self.assertGreater(answers, 200)

    def test_a_start_of_one(self) -> None:
        """A start of one says nothing about an unknown of ``1e9`` or ``1e-9``."""
        answers = 0
        for name, solve in SOLVERS.items():
            for u in itertools.product((2.0**-30, 1.0, 2.0**20, 2.0**40), repeat=2):
                for w in (1.0, 2.0**-20):
                    with self.subTest(name, u=u, w=w):
                        start = (1.0, 1.0)
                        if name == "bounded":
                            start = (min(1.0, 10.0 * u[0]), min(1.0, 10.0 * u[1]))
                        found = solve(
                            model(bent_line, u, w), [w * y for y in LINE], u, w, start
                        )
                        z = [a / b for a, b in zip(found.estimate, u, strict=True)]
                        near = abs(z[0] - 1.677) < 0.01 and abs(z[1] - 0.3985) < 0.01
                        other = z[0] < -50.0  # the parabola has a second root
                        self.assertTrue(near or other or not found.converged, z)
                        answers += near
        self.assertGreaterEqual(answers, 127)

    def test_a_start_far_away(self) -> None:
        """A gradient far below that of a start far away is no end.

        The trust region compares its gradient with the one at the start. That of a
        fourth power is ``1e14`` times as large at ``2^15`` sizes, and the end was 180
        sizes from the next minimum.
        """
        data = [squared_line((1.2, 0.8), t)[0] for t in TIMES]
        energy = 0.5 * math.fsum(y * y for y in data)
        answers = 0
        for name in ("robust", "Krylov", "Newton"):
            for power in (5, 10, 15, 20):
                for u, w in ((1.0, 1.0), (2.0**-15, 2.0**-34), (2.0**20, 1.0)):
                    with self.subTest(name, power=power, u=u, w=w):
                        found = SOLVERS[name](
                            model(squared_line, (u, u), w),
                            [w * y for y in data],
                            (u, u),
                            w,
                            (2.0**power * u, 2.0**power * u),
                        )
                        z = [v / u for v in found.estimate]
                        rows = [squared_line(z, t) for t in TIMES]
                        r = [v - y for (v, _), y in zip(rows, data, strict=True)]
                        r = (
                            [min(max(v, -0.05), 0.05) for v in r]
                            if name[0] == "r"
                            else r
                        )
                        g = [
                            math.fsum(
                                a * row[k] for a, (_, row) in zip(r, rows, strict=True)
                            )
                            for k in range(2)
                        ]
                        change = max(
                            abs(a) * max(abs(b), 1.0) for a, b in zip(g, z, strict=True)
                        )
                        cost = 0.5 * math.fsum(v * v for v in r)
                        ends = change <= 1e-4 * max(cost, 1e-3 * energy)
                        self.assertTrue(ends or not found.converged, (z, change, cost))
                        answers += ends and found.converged
        self.assertGreaterEqual(answers, 34)

    def test_what_a_result_reports_is_in_the_units_of_the_caller(self) -> None:
        """Objective, gradient, multipliers, history and counts after other runs."""
        u, w = (2.0**-30, 2.0**20), 2.0**-20
        data = [w * y for y in CURVE]
        forward = model(exponential, u, w)
        found = inverse.bounded_gauss_newton(
            forward,
            data,
            [0.0, 0.0],
            [10.0 * u[0], 0.8 * u[1]],
            (1.0 * u[0], 0.3 * u[1]),
        )
        self.assertTrue(found.converged)
        self.assertEqual(found.active_upper, (1,))
        r = [a - b for a, b in zip(forward.value(found.estimate), data, strict=True)]
        g = forward.vjp(found.estimate, r)
        self.assertAlmostEqual(
            found.objective / (0.5 * math.fsum(v * v for v in r)), 1.0
        )
        for a, b in zip(found.gradient, g, strict=True):
            self.assertEqual(a, b)
        self.assertEqual(found.multipliers[1], -g[1])
        plain = inverse.bounded_gauss_newton(
            model(exponential, (1.0, 1.0), 1.0), CURVE, [0, 0], [10, 0.8], (1.0, 0.3)
        )
        self.assertAlmostEqual(
            found.multipliers[1] * u[1] / w / w, plain.multipliers[1], delta=1e-7
        )
        numbers = [record.iteration for record in found.history]
        self.assertEqual(numbers, sorted(numbers))
        self.assertEqual(found.iterations, numbers[-1])

    def test_noise_penalty_and_discrepancy(self) -> None:
        """A noise model, a penalty and a level of misfit change with the units."""
        for u in UNITS:
            for w in (1.0, 2.0**-20):
                with self.subTest(u=u, w=w):
                    found = inverse.gauss_newton_krylov(
                        model(exponential, u, w),
                        [w * y for y in CURVE],
                        noise=DiagonalCovariance([(0.05 * w) ** 2] * len(TIMES)),
                        regularization=2.0,
                        penalty=DiagonalOperator([1.0 / v for v in u]),
                        reference=(1.0 * u[0], 0.5 * u[1]),
                        initial=(1.0 * u[0], 0.3 * u[1]),
                    )
                    self.assertTrue(found.converged)
                    z = [a / b for a, b in zip(found.estimate, u, strict=True)]
                    self.assertAlmostEqual(z[0], 1.7056860, delta=1e-5)
                    self.assertAlmostEqual(z[1], 0.9000151, delta=1e-5)
        short = inverse.gauss_newton_krylov(
            model(exponential, (1.0, 2.0**-30), 1.0),
            CURVE,
            initial=(1.0, 0.3 * 2.0**-30),
            discrepancy=0.2,
        )
        self.assertEqual(short.stop_reason, "discrepancy")
        self.assertLessEqual(short.whitened_residual_norm, 0.2)

    def test_a_budget_holds_over_all_runs(self) -> None:
        """A change of units does not give a new budget."""
        u = (1.0, 2.0**-30)
        for solve in (inverse.gauss_newton_krylov, inverse.robust_gauss_newton):
            found = solve(
                model(exponential, u, 1.0),
                CURVE,
                initial=(1.0, 0.3 * u[1]),
                max_iterations=2,
            )
            self.assertFalse(found.converged)
            self.assertEqual(found.stop_reason, "max_iterations")
            self.assertLessEqual(found.iterations, 2)

    def test_a_field(self) -> None:
        """Eighty unknowns share one unit, and a start at zero finds it."""
        n = 80
        truth = [math.sin(0.2 * i) for i in range(n)]
        for u in (2.0**-30, 1.0, 2.0**30):
            for w in (1.0, 2.0**-20):
                with self.subTest(u=u, w=w):

                    def value(x: Sequence[float], u: float = u, w: float = w) -> Vector:
                        """Return a function of every unknown and its neighbour."""
                        z = [v / u for v in x]
                        return tuple(
                            w * (a + 0.1 * a * a + 0.3 * z[i - 1])
                            for i, a in enumerate(z)
                        )

                    def jvp(
                        x: Sequence[float],
                        v: Sequence[float],
                        u: float = u,
                        w: float = w,
                    ) -> Vector:
                        """Return the derivative along a direction."""
                        return tuple(
                            w * ((1.0 + 0.2 * a / u) * v[i] + 0.3 * v[i - 1]) / u
                            for i, a in enumerate(x)
                        )

                    def vjp(
                        x: Sequence[float],
                        e: Sequence[float],
                        u: float = u,
                        w: float = w,
                    ) -> Vector:
                        """Return the transposed derivative times a residual."""
                        return tuple(
                            w * ((1.0 + 0.2 * a / u) * e[i] + 0.3 * e[(i + 1) % n]) / u
                            for i, a in enumerate(x)
                        )

                    forward = inverse.CallbackForward(n, n, value, jvp=jvp, vjp=vjp)
                    found = inverse.gauss_newton_krylov(
                        forward, value([u * v for v in truth])
                    )
                    self.assertTrue(found.converged, found.stop_reason)
                    for a, b in zip(found.estimate, truth, strict=True):
                        self.assertAlmostEqual(a / u, b, delta=1e-6)


class MatrixFreeFitTests(unittest.TestCase):
    """The method of Levenberg and Marquardt with products of the Jacobian only."""

    def fit(self, u: Vector, w: float, start: Vector, sparse: bool, **more: Any) -> Any:
        """Fit the bent line."""
        forward = model(bent_line, u, w)

        def residual(x: Sequence[Any]) -> list[Any]:
            """Return the curve without the data."""
            z = [v / s for v, s in zip(x, u, strict=True)]
            return [
                w * (bent_line(z, t)[0] - y) for t, y in zip(TIMES, LINE, strict=True)
            ]

        if sparse:
            return optimize.sparse_least_squares(residual, start, **more)
        return optimize.operator_least_squares(
            residual, forward.jvp, forward.vjp, start, **more
        )

    def test_every_unit_and_start(self) -> None:
        """A start of one was the answer for unknowns of ``1e9``, or for small data."""
        answers = 0
        for u in itertools.product((2.0**-30, 1.0, 2.0**20, 2.0**40), repeat=2):
            for w in (1.0, 2.0**-20, 2.0**20):
                for start in ((0.5 * u[0], 0.1 * u[1]), (1.0, 1.0), (0.0, 0.0)):
                    with self.subTest(u=u, w=w, start=start):
                        found = self.fit(u, w, start, sparse=False)
                        z = [a / b for a, b in zip(found.x, u, strict=True)]
                        near = abs(z[0] - 1.677) < 0.01 and abs(z[1] - 0.3985) < 0.01
                        other = z[0] < -50.0  # the parabola has a second root
                        self.assertTrue(near or other or not found.converged, z)
                        answers += near and found.converged
        self.assertGreaterEqual(answers, 140)

    def test_differences_and_a_given_scaling(self) -> None:
        """The sparse solver has the same end, and a scaling is kept."""
        u, w = (2.0**30, 1.0), 2.0**-20
        given = {
            "scaling": (1.0 / u[0], 1.0 / u[1]),
            "initial_damping": 1e-15,
            "min_damping": 1e-20,
        }
        for sparse, more in (
            (True, {}),
            (False, given),
        ):
            with self.subTest(sparse=sparse):
                found = self.fit(u, w, (1.0, 1.0), sparse, **more)
                self.assertTrue(found.converged, found)
                self.assertAlmostEqual(found.x[0] / u[0], 1.6768, delta=1e-3)
                self.assertAlmostEqual(found.x[1], 0.39837, delta=1e-3)

    def test_an_exact_fit_and_an_ordinary_one(self) -> None:
        """A residual of zero needs no confirmation, and any other a few products."""
        line = [2.0 + 3.0 * t for t in TIMES]
        products = [0]

        def jvp(x: Sequence[float], v: Sequence[float]) -> list[float]:
            """Return the derivative along a direction."""
            products[0] += 1
            return [v[0] + v[1] * t for t in TIMES]

        found = optimize.operator_least_squares(
            lambda x: [x[0] + x[1] * t - y for t, y in zip(TIMES, line, strict=True)],
            jvp,
            lambda x, e: [
                math.fsum(e),
                math.fsum(a * t for a, t in zip(e, TIMES, strict=True)),
            ],
            (2.0, 3.0),
        )
        self.assertTrue(found.converged)
        self.assertEqual(found.jvp_products, products[0])
        self.assertEqual(found.jvp_products, 1)

    def test_a_model_with_errors(self) -> None:
        """An exact fit ends at the errors of the model, here of ``1e-9``."""
        line = [2.0 + 3.0 * t for t in TIMES]

        def rough(x: Sequence[float]) -> list[float]:
            """Return the residual of a line with errors that change at every point."""
            return [
                x[0] + x[1] * t - y + 1e-9 * math.sin(1e12 * x[0] + 50.0 * t)
                for t, y in zip(TIMES, line, strict=True)
            ]

        found = optimize.operator_least_squares(
            rough,
            lambda x, v: [v[0] + v[1] * t for t in TIMES],
            lambda x, e: [
                math.fsum(e),
                math.fsum(a * t for a, t in zip(e, TIMES, strict=True)),
            ],
            (2.0, 3.0),
        )
        self.assertTrue(found.converged)
        self.assertGreater(found.cost, 1e-19)

    def test_a_start_far_away(self) -> None:
        """The second unknown starts at ``1e9`` times its size, the first at one.

        The cost at the start is ``1e18``. Next to it the misfit of the first unknown
        would be an error of the model.
        """
        u, w = (2.0**30, 2.0**-30), 1.0
        found = self.fit(u, w, (1.0, 1.0), sparse=False)
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.x[0] / u[0], 1.6768, delta=1e-3)

    def test_a_field(self) -> None:
        """Eighty unknowns share one length."""
        n = 80
        truth = [math.sin(0.2 * i) for i in range(n)]
        for u, w in itertools.product((2.0**-30, 1.0, 2.0**30), (1.0, 2.0**-20)):
            with self.subTest(u=u, w=w):

                def curve(x: Sequence[float], u: float = u) -> list[float]:
                    """Return a function of every unknown and its neighbour."""
                    z = [v / u for v in x]
                    return [a + 0.1 * a * a + 0.3 * z[i - 1] for i, a in enumerate(z)]

                data = curve([u * v for v in truth])
                found = optimize.operator_least_squares(
                    lambda x, w=w, data=data: [
                        w * (a - b) for a, b in zip(curve(x), data, strict=True)
                    ],
                    lambda x, v, u=u, w=w: [
                        w * ((1.0 + 0.2 * a / u) * v[i] + 0.3 * v[i - 1]) / u
                        for i, a in enumerate(x)
                    ],
                    lambda x, e, u=u, w=w: [
                        w * ((1.0 + 0.2 * a / u) * e[i] + 0.3 * e[(i + 1) % n]) / u
                        for i, a in enumerate(x)
                    ],
                    (0.0,) * n,
                )
                self.assertTrue(found.converged, found.stop_reason)
                for a, b in zip(found.x, truth, strict=True):
                    self.assertAlmostEqual(a / u, b, delta=1e-4)


class DenseFitTests(unittest.TestCase):
    """The dense fit without derivatives takes its steps from the residual."""

    def test_every_unit_and_start(self) -> None:
        """The usual step is ``6e-6``, whatever the unit of an unknown is."""
        want = inverse.gauss_newton_krylov(
            model(exponential, (1.0, 1.0), 1.0), CURVE, initial=(1.0, 0.3)
        ).estimate
        for u in itertools.product((1e-9, 1e-3, 1.0, 1e6, 1e9), repeat=2):
            for w in (1.0, 1e-8, 1e8):
                for first in ((1.0, 0.3), (40.0, 0.1), (1e-6, 1e-6)):

                    def residual(
                        x: Sequence[float], u: Vector = u, w: float = w
                    ) -> list[float]:
                        """Return the fit in these units."""
                        z = [v / s for v, s in zip(x, u, strict=True)]
                        rows = zip(TIMES, CURVE, strict=True)
                        return [w * (exponential(z, t)[0] - y) for t, y in rows]

                    with self.subTest(u=u, w=w, first=first):
                        start = [a * b for a, b in zip(first, u, strict=True)]
                        found = optimize.least_squares(residual, start)
                        self.assertTrue(found.converged, found.message)
                        for a, b, c in zip(found.x, u, want, strict=True):
                            self.assertAlmostEqual(a / b, c, delta=1e-5)

    def test_a_wrong_jacobian_explains_nothing(self) -> None:
        """A column of ``1e302`` made the rounding errors look large enough.

        With steps of 6000 times the unknown the exponential leaves the range. The noise
        was measured as what this Jacobian does not explain, and the start was accepted.
        """
        for w in (1.0, 1e-8):

            def residual(x: Sequence[float], w: float = w) -> list[float]:
                """Return a decay whose rate has the unit ``1e-9``."""
                z = (x[0] / 1e-9, x[1] / 1e-9)
                rows = zip(TIMES, CURVE, strict=True)
                return [w * (exponential(z, t)[0] - y) for t, y in rows]

            for first in ((1e-9, 3e-10), (4e-8, 1e-10), (1e-15, 1e-15)):
                with self.subTest(w=w, first=first):
                    found = optimize.least_squares(residual, first, typical_scale=1.0)
                    self.assertFalse(found.converged)

    def test_what_stays_refused(self) -> None:
        """A minimum without a slope is refused, with the message of the first part.

        A stated size is used as it is, also a wrong one.
        """
        flat = optimize.least_squares(lambda x: (x[0] ** 2, 0.0), [1.0])
        self.assertFalse(flat.converged)
        self.assertIn("no effect on the residual", flat.message)
        self.assertLessEqual(flat.iterations, 130)
        steep = optimize.least_squares(lambda x: (x[0] ** 3, 0.0), [1.0])
        self.assertFalse(steep.converged)
        self.assertIn("degenerate minimum", steep.message)
        self.assertGreater(steep.x[0], 1e-7)

        def small(x: Sequence[float]) -> tuple[float, float]:
            """Return a residual with an unknown of ``1e-9``."""
            return math.expm1(x[0] / 1e-9 - 1.0), 0.1

        stated = optimize.least_squares(small, [1.5e-9], typical_scale=1.0)
        self.assertFalse(stated.converged)
        found = optimize.least_squares(small, [1.5e-9])
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.x[0] / 1e-9, 1.0, delta=1e-6)

    def test_numbers_at_the_end_of_the_range(self) -> None:
        """The product of two small norms is zero, and the cosine is not."""
        found = optimize.least_squares(
            lambda x: (x[0] ** 2, 0.0),
            [1e-100],
            jacobian=lambda x: ((2.0 * x[0],), (0.0,)),
        )
        self.assertLess(abs(found.x[0]), 1e-150)


class MeasureTests(unittest.TestCase):
    """The parts of the rule."""

    def test_units_of_one_change_nothing(self) -> None:
        """A run in the caller's units computes with the caller's numbers."""
        plain = Measure(VariableUnits((0, 0)), 3.0)
        g = (0.1, -7.0)
        self.assertIs(plain.gradient(g), g)
        self.assertIs(plain.descent(g), g)
        small = Measure(VariableUnits((-3, 5)), 5.0 * 2.0**-20)
        self.assertEqual(small.unit, 2.0**-18)
        self.assertEqual(small.gradient(g), (0.1 * 2.0**15, -7.0 * 2.0**23))
        self.assertEqual(small.descent(g), (0.1 * 2.0**12, -7.0 * 2.0**28))
        self.assertEqual(small.length((2.0**-3 * 3.0, 2.0**5 * 4.0)), 5.0)

    def test_sizes_from_the_data(self) -> None:
        """A small start is measured, a larger one is taken as it is."""

        def change(v: Sequence[float]) -> float:
            """Return the length of a diagonal matrix times a vector."""
            return math.hypot(1e6 * v[0], 0.0 * v[1], 1e-3 * v[2])

        begin = RunSlopes((0.0, 1e-9, 3.0), 9.0, (1.0, 1.0, 1.0))
        end = RunSlopes((5.0, 5.0, 5.0), 7.0, (1e-6, 1e-6, 1e-6))
        sizes = measured_sizes((0.0, 1e-9, 3.0), begin, end, 2.0, change)
        self.assertEqual(sizes, (2e-6, 1.0, 3.0))
        sizes = measured_sizes((0.0, 1e-9, 3.0), begin, end, 0.0, change)
        self.assertEqual(sizes, (1.0, 1e-9, 3.0))

    def test_an_unknown_that_has_not_settled(self) -> None:
        """Its slope has not fallen, or it has no share in the decrease."""

        def change(v: Sequence[float]) -> float:
            """Return the length of a vector over ``1e9``."""
            return math.hypot(*v) * 1e-9

        begin = RunSlopes((1.0, 1.0), 9.0, (1.0, 1.0))
        for slope, move, size in ((1e-6, 4.0, 1.0), (0.1, 4.0, 2e9), (1e-6, 1e-9, 2e9)):
            with self.subTest(slope=slope, move=move):
                end = RunSlopes((5.0, 1.0 + move), 5.0, (1e-6, slope))
                found = measured_sizes((1.0, 1.0), begin, end, 2.0, change)
                self.assertEqual(found[0], 1.0)
                self.assertAlmostEqual(found[1], size, delta=1e-6 * size)

    def test_the_value_of_the_data_alone(self) -> None:
        """Data of zero have no size; the start has one, if it has a value."""
        self.assertEqual(typical_objective(1e-20, lambda: 5.0), 1e-20)
        self.assertEqual(typical_objective(0.0, lambda: 5.0), 5.0)
        self.assertEqual(typical_objective(0.0, lambda: math.inf), 0.0)
        self.assertEqual(Measure(VariableUnits((0,)), 0.0).unit, 1.0)

    def test_a_short_step(self) -> None:
        """A step is short next to the unknown or to its size."""
        self.assertTrue(fits_the_step((1e-12,), (1.0,), (1.0,), 1e-12))
        self.assertFalse(fits_the_step((1e-12,), (1e-9,), (1e-9,), 1e-12))
        self.assertTrue(fits_the_step((1e-12,), (1e-9,), (1.0,), 1e-12))


if __name__ == "__main__":
    unittest.main()
