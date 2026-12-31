"""Optimizers give the same answer for unknowns in every unit, or say that they fail."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence
from typing import Any

from uncertis.numerics import optimize
from uncertis.numerics.linalg import (
    FirstDifferenceOperator,
    ScaledOperator,
    sparse_from_diagonal,
)
from uncertis.numerics.optimize._variable_unit import (
    RunSlopes,
    VariableUnits,
    felt_size,
    lower_place,
    usual_length,
)

Vector = tuple[float, ...]
EXPONENTS = (0, -40, -20, -11, 11, 20, 30, 40)


def loss(x: Sequence[float], s: float) -> float:
    """Return a function with its minimum at ``(1, 1/2)`` units.

    References:
        [EQ-OPT-UNIT-002]. An invented function.

    """
    a, b = x[0] / s, x[1] / s
    return (a - 1.0) ** 4 + (a - 2.0 * b) ** 2 + 0.5 * (a - 1.0) ** 2


def slope(x: Sequence[float], s: float) -> Vector:
    """Return the gradient of :func:`loss`.

    References:
        [EQ-OPT-UNIT-002]. Derived by hand.

    """
    a, b = x[0] / s, x[1] / s
    first = 4.0 * (a - 1.0) ** 3 + 2.0 * (a - 2.0 * b) + (a - 1.0)
    return first / s, -4.0 * (a - 2.0 * b) / s


def curvature(x: Sequence[float], s: float) -> tuple[Vector, ...]:
    """Return the second derivatives of :func:`loss`.

    References:
        [EQ-OPT-UNIT-002]. Derived by hand.

    """
    a = x[0] / s
    return (
        ((12.0 * (a - 1.0) ** 2 + 3.0) / s / s, -4.0 / s / s),
        (-4.0 / s / s, 8.0 / s / s),
    )


def turned(x: Sequence[float], v: Sequence[float], s: float) -> Vector:
    """Return the second derivatives times a vector.

    References:
        [EQ-OPT-UNIT-002]. Derived by hand.

    """
    return tuple(
        math.fsum(a * b for a, b in zip(row, v, strict=True)) for row in curvature(x, s)
    )


def problem(s: float, **parts: Any) -> optimize.NonlinearProblem:
    """Return the problem with its derivatives, in units ``s``.

    References:
        [EQ-OPT-UNIT-002]. No equation is evaluated.

    """
    return optimize.NonlinearProblem(
        2,
        lambda x: loss(x, s),
        lambda x: slope(x, s),
        lambda x: curvature(x, s),
        **parts,
    )


def line(s: float) -> optimize.ConstraintBlock:
    """Return the limit ``x + y >= 2`` units, which moves the minimum.

    References:
        [EQ-OPT-UNIT-002]. No equation is evaluated.

    """
    return optimize.ConstraintBlock(
        "inequality",
        1,
        lambda x: (2.0 - x[0] / s - x[1] / s,),
        lambda x: ((-1.0 / s, -1.0 / s),),
        hessian=lambda x, w: ((0.0, 0.0), (0.0, 0.0)),
        linear=True,
    )


def start(s: float) -> Vector:
    """Return a start that is not close to the minimum.

    References:
        [EQ-OPT-UNIT-002]. No equation is evaluated.

    """
    return 3.0 * s, -1.0 * s


SOLVERS: dict[str, Callable[[float], Any]] = {
    "BFGS": lambda s: optimize.minimize_bfgs(
        lambda x: loss(x, s), start(s), gradient=lambda x: slope(x, s)
    ),
    "BFGS with differences": lambda s: optimize.minimize_bfgs(
        lambda x: loss(x, s), start(s)
    ),
    "BFGS with two bounds": lambda s: optimize.minimize_bfgs(
        lambda x: loss(x, s),
        start(s),
        gradient=lambda x: slope(x, s),
        bounds=[(-5.0 * s, 5.0 * s)] * 2,
    ),
    "BFGS with one bound": lambda s: optimize.minimize_bfgs(
        lambda x: loss(x, s),
        (3.0 * s, 1.0 * s),
        gradient=lambda x: slope(x, s),
        bounds=[(0.0, None)] * 2,
    ),
    "L-BFGS": lambda s: optimize.minimize_lbfgs(
        lambda x: loss(x, s), lambda x: slope(x, s), start(s)
    ),
    "projected": lambda s: optimize.minimize_box_projected(
        lambda x: loss(x, s), lambda x: slope(x, s), start(s), -5.0 * s, 5.0 * s
    ),
    "trust region": lambda s: optimize.trust_region_newton_cg(
        lambda x: loss(x, s),
        lambda x: slope(x, s),
        lambda x, v: turned(x, v, s),
        start(s),
    ),
    "SQP": lambda s: optimize.minimize_sqp(problem(s), start(s), hessian="exact"),
    "interior point": lambda s: optimize.minimize_interior_point(problem(s), start(s)),
    "interior point with bounds": lambda s: optimize.minimize_interior_point(
        problem(s, lower=(-5.0 * s,) * 2, upper=(5.0 * s,) * 2), start(s)
    ),
    "Nelder-Mead": lambda s: optimize.minimize_nelder_mead(
        lambda x: loss(x, s), start(s)
    ),
}


class UnitsOfTheUnknownsTests(unittest.TestCase):
    """The same problem in units of ``2^k``."""

    def test_the_same_minimum(self) -> None:
        """A run that says it converged is at the minimum, in every unit."""
        refused = 0
        for name, solve in SOLVERS.items():
            for k in EXPONENTS:
                with self.subTest(name, k=k):
                    s = 2.0**k
                    found = solve(s)
                    refused += not found.converged
                    self.assertAlmostEqual(found.x[0] / s, 1.0, delta=2e-5)
                    self.assertAlmostEqual(found.x[1] / s, 0.5, delta=2e-5)
        self.assertLessEqual(refused, 1)

    def test_a_limit_and_its_multiplier(self) -> None:
        """A multiplier has the unit of the objective, and not that of the unknowns."""
        for solve in (optimize.minimize_sqp, optimize.minimize_interior_point):
            wanted: Vector = ()
            for k in EXPONENTS:
                s = 2.0**k
                found = solve(problem(s, inequality=line(s)), start(s))
                point = tuple(v / s for v in found.x)
                here = (*point, *found.inequality_multipliers)
                wanted = wanted or here
                if not found.converged:
                    self.assertIn(k, (-40, -20, -11))
                    continue
                with self.subTest(solve.__name__, k=k):
                    self.assertAlmostEqual(math.fsum(point), 2.0, delta=1e-7)
                    for a, b in zip(here, wanted, strict=True):
                        self.assertAlmostEqual(a, b, delta=2e-6)

    def test_a_bound_and_its_multiplier(self) -> None:
        """The multiplier of a bound is a slope, given for the unit of the caller."""
        for solve in (optimize.minimize_sqp, optimize.minimize_interior_point):
            for k in (0, 20, 40):
                s = 2.0**k
                case = problem(s, lower=(-5.0 * s,) * 2, upper=(0.75 * s, 5.0 * s))
                found = solve(case, (0.5 * s, -1.0 * s))
                with self.subTest(solve.__name__, k=k):
                    self.assertTrue(found.converged)
                    self.assertAlmostEqual(found.x[0] / s, 0.75, delta=1e-6)
                    self.assertAlmostEqual(found.x[1] / s, 0.375, delta=1e-6)
                    push = found.upper_multipliers[0] * s
                    self.assertAlmostEqual(push, 4.0 / 64.0 + 0.25, delta=1e-5)

    def test_a_penalty(self) -> None:
        """The proximal methods scale their step with the square of the unit."""

        def lasso(s: float, method: Callable[..., Any]) -> Any:
            """Return the minimum of the loss and a sum of absolute values."""
            weight = 0.3 / s

            def shrink(v: Sequence[float], t: float) -> Vector:
                """Move every number towards zero."""
                return tuple(math.copysign(max(abs(a) - weight * t, 0.0), a) for a in v)

            return method(
                lambda x: loss(x, s),
                lambda x: slope(x, s),
                lambda x: weight * math.fsum(map(abs, x)),
                shrink,
                start(s),
                max_iterations=20000,
            )

        for method in (optimize.ista, optimize.fista):
            wanted = lasso(1.0, method).solution
            for k in EXPONENTS:
                with self.subTest(method.__name__, k=k):
                    s = 2.0**k
                    found = lasso(s, method)
                    self.assertTrue(found.converged)
                    for a, b in zip(found.solution, wanted, strict=True):
                        self.assertAlmostEqual(a / s, b, delta=1e-5)

    def test_methods_without_units_say_so(self) -> None:
        """On manifolds and for sparse problems a false end is refused."""
        space = optimize.EuclideanSpace(2)
        for k, begin in itertools.product(
            (0, 20, 30, 40), (start, lambda s: (0.0, 0.0))
        ):
            s = 2.0**k
            runs = {
                method.__name__: method(
                    space,
                    lambda x, s=s: loss(x, s),
                    lambda x, s=s: slope(x, s),
                    begin(s),
                )
                for method in (
                    optimize.riemannian_steepest_descent,
                    optimize.riemannian_conjugate_gradient,
                    optimize.riemannian_lbfgs,
                )
            }
            runs["trust region"] = optimize.riemannian_trust_region(
                space,
                lambda x, s=s: loss(x, s),
                lambda x, s=s: slope(x, s),
                lambda x, v, s=s: turned(x, v, s),
                begin(s),
            )
            runs["sparse"] = optimize.minimize_interior_point_sparse(
                optimize.SparseNonlinearProblem(
                    2,
                    lambda x, s=s: 0.5 * ((x[0] / s - 1.0) ** 2 + (x[1] / s) ** 2),
                    lambda x, s=s: ((x[0] / s - 1.0) / s, x[1] / s / s),
                    hessian=lambda x, s=s: sparse_from_diagonal((1.0 / s / s,) * 2),
                ),
                begin(s),
            )
            for name, found in runs.items():
                with self.subTest(name, k=k, start=begin(s)):
                    if k == 0:
                        self.assertTrue(found.converged, found.message)
                    if found.converged:
                        self.assertAlmostEqual(found.x[0] / s, 1.0, delta=1e-6)

    def test_a_large_solution_far_from_the_start(self) -> None:
        """The size of the start does not decide; that of the end does."""
        size = 3e8
        for found in (
            optimize.minimize_bfgs(lambda x: (x[0] / size - 1.0) ** 2, (50.0,)),
            optimize.minimize_lbfgs(
                lambda x: (x[0] / size - 1.0) ** 2,
                lambda x: (2.0 * (x[0] / size - 1.0) / size,),
                (50.0,),
            ),
        ):
            with self.subTest(type(found).__name__):
                if found.converged:
                    self.assertAlmostEqual(found.x[0] / size, 1.0, delta=1e-6)

    def test_a_typical_size_for_a_start_at_zero(self) -> None:
        """Zero has no size, and the caller can give one."""
        found = optimize.minimize_bfgs(
            lambda x: (x[0] / 1e12 - 1.0) ** 2, (0.0,), typical_scale=1e12
        )
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.x[0] / 1e12, 1.0, delta=1e-6)

    def test_unknowns_of_different_sizes(self) -> None:
        """A position in metres next to an angle and a mass flow."""
        sizes = (7e6, 1e-3, 2e-9)

        def misfit(x: Sequence[float]) -> float:
            """Return a sum of squares with a product of the unknowns."""
            a, b, c = (v / s for v, s in zip(x, sizes, strict=True))
            return (a * b - 2.0) ** 2 + (b - 1.5) ** 2 + (c - a) ** 2

        begin = tuple(0.7 * s for s in sizes)
        found = optimize.minimize_bfgs(misfit, begin)
        self.assertTrue(found.converged, found.message)
        for v, s, wanted in zip(found.x, sizes, (4 / 3, 1.5, 4 / 3), strict=True):
            self.assertAlmostEqual(v / s, wanted, delta=1e-6)

    def test_budgets_hold_over_all_runs(self) -> None:
        """A change of units does not give a new budget."""
        s = 2.0**40
        found = optimize.minimize_bfgs(
            lambda x: loss(x, s),
            start(s),
            gradient=lambda x: slope(x, s),
            max_iterations=2,
        )
        self.assertFalse(found.converged)
        self.assertLessEqual(found.iterations, 2)
        short = optimize.minimize_lbfgs(
            lambda x: loss(x, s),
            lambda x: slope(x, s),
            start(s),
            max_function_evaluations=4,
        )
        self.assertFalse(short.converged)
        self.assertLessEqual(short.function_evaluations, 4)

    def test_usual_sizes_change_nothing(self) -> None:
        """Up to 1024 a run is the run in the caller's units."""
        self.assertEqual(usual_length((1024.0, -3.0)), 1.0)
        self.assertEqual(usual_length((1025.0,)), 1024.0)
        units = VariableUnits.of((0.75, 6e6, 1.0))
        self.assertEqual(units.exponents, (-1, 22, 0))
        self.assertEqual(units.inner(units.outer((0.1, 0.2, 0.3))), (0.1, 0.2, 0.3))
        found = optimize.minimize_bfgs(
            lambda x: loss(x, 300.0), start(300.0), gradient=lambda x: slope(x, 300.0)
        )
        self.assertNotIn("units of their size", found.message)


def valley(x: Sequence[float], u: float) -> float:
    """Return a parabola with its minimum at ``(u, 2)``.

    References:
        [EQ-OPT-UNIT-002]. An invented function.

    """
    return (x[0] / u - 1.0) ** 2 + 0.3 * (x[1] - 2.0) ** 2


def valley_slope(x: Sequence[float], u: float) -> Vector:
    """Return the gradient of :func:`valley`.

    References:
        [EQ-OPT-UNIT-002]. Derived by hand.

    """
    return 2.0 * (x[0] / u - 1.0) / u, 0.6 * (x[1] - 2.0)


FROM_A_POINT: dict[str, Callable[[Vector, float, Callable[..., float]], Any]] = {
    "BFGS, differences": lambda x, u, f: optimize.minimize_bfgs(f, x),
    "BFGS": lambda x, u, f: optimize.minimize_bfgs(
        f, x, gradient=lambda v: valley_slope(v, u)
    ),
    "L-BFGS": lambda x, u, f: optimize.minimize_lbfgs(
        f, lambda v: valley_slope(v, u), x
    ),
    "projected": lambda x, u, f: optimize.minimize_box_projected(
        f, lambda v: valley_slope(v, u), x, -1e14, 1e14
    ),
    "trust region": lambda x, u, f: optimize.trust_region_newton_cg(
        f,
        lambda v: valley_slope(v, u),
        lambda v, p: (2.0 * p[0] / u / u, 0.6 * p[1]),
        x,
    ),
}


class StartsWithoutASizeTests(unittest.TestCase):
    """A start at zero, or next to it, does not say in which unit an unknown is."""

    def test_a_start_at_zero(self) -> None:
        """A run converges at the minimum, or it says that it did not."""
        found_it = 0
        for name, solve in FROM_A_POINT.items():
            for u in (1.0, 1e6, 1e9, 1e12, 1e-9):
                with self.subTest(name, u=u):
                    found = solve((0.0, 0.0), u, lambda x, u=u: valley(x, u))
                    if found.converged:
                        self.assertAlmostEqual(found.x[0] / u, 1.0, delta=1e-4)
                        self.assertAlmostEqual(found.x[1], 2.0, delta=1e-4)
                        found_it += 1
        self.assertEqual(found_it, 25)

    def test_a_proximal_step_from_zero(self) -> None:
        """The same for the proximal methods, with one common unit, and from one."""
        methods = (optimize.ista, optimize.fista)
        units = (1.0, 1e6, 1e9, 1e12, 1e-9)
        for method, u, begin in itertools.product(methods, units, (0.0, 1.0)):
            with self.subTest(method.__name__, u=u, begin=begin):
                found = method(
                    lambda x, u=u: 0.5 * (x[0] / u - 1.0) ** 2,
                    lambda x, u=u: ((x[0] / u - 1.0) / u,),
                    lambda x: 0.0,
                    lambda v, t: tuple(v),
                    (begin,),
                    max_iterations=300,
                )
                self.assertTrue(
                    abs(found.solution[0] / u - 1.0) < 1e-4 or not found.converged
                )
                self.assertTrue(found.converged or u in (1e6, 1e12))

    def test_a_proximal_step_that_rounds_to_nothing(self) -> None:
        """With units of 1 and ``1e9`` the step of the second unknown is no step.

        The curvature of the first one makes all steps short. The gradient mapping, a
        difference of two points, was zero next to a large unknown.
        """
        units, best, costs = (1.0, 1e9), (0.9, -0.9), (0.1, 0.05)

        def shrink(v: Sequence[float], t: float) -> Vector:
            """Move every number towards zero."""
            return tuple(
                math.copysign(max(abs(a) - t * c / u, 0.0), a)
                for a, c, u in zip(v, costs, units, strict=True)
            )

        for method in (optimize.ista, optimize.fista):
            found = method(
                lambda x: math.fsum(
                    0.5 * (v / u - b) ** 2
                    for v, u, b in zip(x, units, best, strict=True)
                ),
                lambda x: tuple(
                    (v / u - b) / u for v, u, b in zip(x, units, best, strict=True)
                ),
                lambda x: math.fsum(
                    c * abs(v / u) for c, v, u in zip(costs, x, units, strict=True)
                ),
                shrink,
                (1.0, 1.0),
                max_iterations=300,
            )
            far = abs(found.solution[1] / 1e9 + 0.85)
            self.assertTrue(far < 1e-4 or not found.converged, found)

    def test_a_start_next_to_zero(self) -> None:
        """``1e-9`` can also be a way to avoid zero; the function has errors too."""
        for name, solve in FROM_A_POINT.items():
            for start in (1e-9, -1e-9, 1e-12, 1e-6):
                for error in (0.0, 1e-9, 1e-6):

                    def noisy(x: Sequence[float], error: float = error) -> float:
                        """Return the parabola with a small ripple."""
                        ripple = math.sin(1e7 * math.fsum(x) + 0.3)
                        return valley(x, 1.0) + error * ripple

                    with self.subTest(name, start=start, error=error):
                        found = solve((start, start), 1.0, noisy)
                        near = max(abs(found.x[0] - 1.0), abs(found.x[1] - 2.0)) < 0.03
                        self.assertTrue(near or not found.converged, found)

    def test_another_minimum_far_away_changes_nothing(self) -> None:
        """A function with a shape at the distance of ten units has this unit."""

        def two(x: Sequence[float]) -> float:
            """Return a function with minima next to 0 and, lower, next to 10."""
            return 1.0 - math.exp(-(x[0] ** 2)) - 2.0 * math.exp(-((x[0] - 10.0) ** 2))

        found = optimize.minimize_bfgs(two, (0.0,))
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.x[0], 0.0, delta=1e-6)
        found = optimize.minimize_lbfgs(
            two,
            lambda x: [
                2.0 * x[0] * math.exp(-(x[0] ** 2))
                + 4.0 * (x[0] - 10.0) * math.exp(-((x[0] - 10.0) ** 2))
            ],
            (0.0,),
        )
        self.assertAlmostEqual(found.x[0], 0.0, delta=1e-6)

    def test_an_unknown_without_a_size_costs_little(self) -> None:
        """An ordinary problem needs five values more for two unknowns."""
        calls = [0]

        def counted(x: Sequence[float]) -> float:
            """Return a parabola with its minimum at zero."""
            calls[0] += 1
            return x[0] ** 2 + (x[1] - 1.0) ** 2

        found = optimize.minimize_lbfgs(
            counted, lambda x: (2.0 * x[0], 2.0 * (x[1] - 1.0)), (0.0, 0.0)
        )
        self.assertTrue(found.converged)
        self.assertEqual(found.function_evaluations, calls[0])
        self.assertLessEqual(calls[0], 10)

    def test_given_sizes_for_a_trust_region(self) -> None:
        """With a typical size a start at zero is no problem, in any unit."""
        for u in (1e6, 1e12, 1e-9):
            found = optimize.trust_region_newton_cg(
                lambda x, u=u: valley(x, u),
                lambda x, u=u: valley_slope(x, u),
                lambda x, p, u=u: (2.0 * p[0] / u / u, 0.6 * p[1]),
                (0.0, 0.0),
                typical_scale=(u, 1.0),
            )
            self.assertTrue(found.converged)
            self.assertAlmostEqual(found.x[0] / u, 1.0, delta=1e-7)
            self.assertAlmostEqual(found.x[1], 2.0, delta=1e-7)
            for record in found.history:
                g = record.gradient_norm
                self.assertTrue(math.isfinite(g) and g >= 0.0)
            self.assertAlmostEqual(
                found.history[0].gradient_norm,
                math.hypot(*valley_slope((0.0, 0.0), u)),
                delta=1e-12 / min(u, 1.0),
            )

    def test_a_minimum_at_infinity(self) -> None:
        """What is left of a function next to its value at the start does not count.

        A line separates the two groups, so that the likelihood has no largest value.
        The run ends where the gradient is small, at a slope of 40, and not at ``1e5``.
        """
        readings = ((-2.0, -1.0), (-1.0, -1.0), (-0.5, -1.0), (0.5, 1.0), (1.0, 1.0))

        def misfit(b: Sequence[float]) -> float:
            """Return minus the logarithm of the likelihood."""
            return math.fsum(
                math.log1p(math.exp(min(700.0, -side * (b[0] * a + b[1]))))
                for a, side in readings
            )

        def steepness(b: Sequence[float]) -> Vector:
            """Return its gradient."""
            shares = [
                (-side / (1.0 + math.exp(min(700.0, side * (b[0] * a + b[1])))), a)
                for a, side in readings
            ]
            return math.fsum(p * a for p, a in shares), math.fsum(p for p, _ in shares)

        for found in (
            optimize.minimize_bfgs(misfit, (0.0, 0.0), gradient=steepness),
            optimize.minimize_bfgs(misfit, (0.0, 0.0)),
            optimize.minimize_lbfgs(misfit, steepness, (0.0, 0.0)),
        ):
            self.assertTrue(found.converged)
            self.assertLess(abs(found.x[0]), 100.0)
            self.assertLess(found.value, 1e-6)

    def test_a_typical_size_that_is_much_too_small(self) -> None:
        """In units of ``1e-12`` every gradient is small, and the start is no end."""
        for x0 in (1e-12, -1e-12, 0.0):
            for size in (1e-12, 1e-30):
                with self.subTest(x0=x0, size=size):
                    found = optimize.trust_region_newton_cg(
                        lambda x: (x[0] - 1.0) ** 2,
                        lambda x: (2.0 * (x[0] - 1.0),),
                        lambda x, v: (2.0 * v[0],),
                        (x0,),
                        typical_scale=size,
                    )
                    self.assertTrue(found.converged)
                    self.assertAlmostEqual(found.x[0], 1.0, delta=1e-8)

    def test_differences_next_to_zero(self) -> None:
        """Steps of ``6e-6`` are too long for unknowns of about that size."""
        for unit in (1e-4, 1e-5, 3e-6):
            for case in range(150):
                bowl = Bowl.drawn(random.Random(case))
                bowl.units = [unit] * len(bowl.units)
                with self.subTest(unit=unit, case=case):
                    found = optimize.minimize_bfgs(bowl.value, (0.0,) * len(bowl.units))
                    if found.converged:
                        for a, b in zip(bowl.inner(found.x), bowl.best, strict=True):
                            self.assertAlmostEqual(a, b, delta=2e-3)

    def test_a_simplex(self) -> None:
        """The simplex method in units of the unknowns and of the function."""
        for u in (1e-12, 1e-9, 1e-6, 1.0, 1e6, 1e12):
            for c in (1e-12, 1.0, 1e12):
                with self.subTest(u=u, c=c):
                    found = optimize.minimize_nelder_mead(
                        lambda x, u=u, c=c: c * loss(x, u), (0.8 * u, 0.7 * u)
                    )
                    self.assertTrue(found.converged, found.message)
                    self.assertAlmostEqual(found.x[0] / u, 1.0, delta=1e-4)
                    self.assertAlmostEqual(found.x[1] / u, 0.5, delta=1e-4)


class Bowl:
    """A strictly convex function of unknowns that each have a unit of their own.

    References:
        [EQ-OPT-UNIT-002]. An invented function ``w (c + z' Q z / 2 - b' z +
        sum q_i z_i^4)`` with ``z_i = x_i / s_i``.

    """

    def __init__(
        self,
        matrix: Sequence[Sequence[float]],
        best: Sequence[float],
        units: Sequence[float],
        start: Sequence[float],
        fourth: Sequence[float] | None = None,
        constant: float = 0.0,
        weight: float = 1.0,
    ) -> None:
        """Keep the function with its minimum, the units and the start.

        References:
            [EQ-OPT-UNIT-002]. Derived by hand.

        """
        self.matrix, self.best, self.units = matrix, best, units
        self.start, self.constant, self.weight = tuple(start), constant, weight
        self.fourth = fourth or [0.0] * len(best)
        self.push = [
            math.fsum(a * z for a, z in zip(row, best, strict=True)) + 4.0 * q * z0**3
            for row, q, z0 in zip(matrix, self.fourth, best, strict=True)
        ]

    @classmethod
    def drawn(cls, rng: random.Random, near: bool = False) -> Bowl:
        """Draw the function, the units and its minimum.

        Args:
            rng: The generator.
            near: Start at ``1e-3`` to ``1e-12`` of the sizes, and not at zero or at
                about the sizes.

        References:
            [EQ-OPT-UNIT-002]. No equation is evaluated.

        """
        n = rng.choice((1, 2, 2, 3))
        rows = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
        matrix = [
            [
                math.fsum(r[i] * r[j] for r in rows) + (1.0 if i == j else 0.0)
                for j in range(n)
            ]
            for i in range(n)
        ]
        fourth = [abs(rng.gauss(0.0, 1.0)) for _ in range(n)]
        best = [rng.choice((-1.0, 1.0)) * rng.uniform(0.2, 2.0) for _ in range(n)]
        constant = rng.choice((0.0, 1.0, 50.0))
        units = [10.0 ** rng.randint(-9, 9) for _ in range(n)]
        begin = [rng.choice((0.0, 0.0, rng.uniform(-4.0, 4.0))) * s for s in units]
        if near:
            begin = [
                rng.uniform(1.0, 9.0) * 10.0 ** -rng.randint(3, 12) * s for s in units
            ]
        return cls(matrix, best, units, begin, fourth, constant)

    def inner(self, x: Sequence[float]) -> list[float]:
        """Return the unknowns in their own units.

        References:
            [EQ-OPT-UNIT-002]. No equation is evaluated.

        """
        return [v / s for v, s in zip(x, self.units, strict=True)]

    def value(self, x: Sequence[float]) -> float:
        """Return the function.

        References:
            [EQ-OPT-UNIT-002]. No equation is evaluated.

        """
        z = self.inner(x)
        rows = zip(self.matrix, z, self.push, self.fourth, strict=True)
        return self.weight * (
            self.constant
            + math.fsum(
                v * (0.5 * math.fsum(a * w for a, w in zip(row, z, strict=True)) - b)
                + q * v**4
                for row, v, b, q in rows
            )
        )

    def slope(self, x: Sequence[float]) -> Vector:
        """Return the gradient.

        References:
            [EQ-OPT-UNIT-002]. Derived by hand.

        """
        z = self.inner(x)
        rows = zip(self.matrix, z, self.push, self.fourth, self.units, strict=True)
        return tuple(
            (math.fsum(a * w for a, w in zip(row, z, strict=True)) - b + 4.0 * q * v**3)
            * self.weight
            / s
            for row, v, b, q, s in rows
        )

    def turned(self, x: Sequence[float], p: Sequence[float]) -> Vector:
        """Return the second derivative along a direction.

        References:
            [EQ-OPT-UNIT-002]. Derived by hand.

        """
        z, way = self.inner(x), self.inner(p)
        rows = zip(self.matrix, z, way, self.fourth, self.units, strict=True)
        return tuple(
            (
                math.fsum(a * w for a, w in zip(row, way, strict=True))
                + 12.0 * q * v * v * w
            )
            * self.weight
            / s
            for row, v, w, q, s in rows
        )

    def problem(self) -> optimize.NonlinearProblem:
        """Return the problem for the constrained solvers.

        References:
            [EQ-OPT-UNIT-002]. No equation is evaluated.

        """
        n = len(self.units)
        axes = [tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(n)]
        return optimize.NonlinearProblem(
            n,
            self.value,
            self.slope,
            lambda x: tuple(self.turned(x, axis) for axis in axes),
        )


def program(
    costs: Sequence[float],
    rows: Sequence[Sequence[float]],
    limits: Sequence[float],
    bend: float,
    units: Sequence[float],
) -> optimize.NonlinearProblem:
    """Return ``min c . z + bend z . z / 2`` for ``A z <= b``, ``z >= 0``, ``x = s z``.

    References:
        [EQ-OPT-UNIT-004]. Derived by hand.

    """
    n = len(costs)

    def inner(x: Sequence[float]) -> list[float]:
        """Return the unknowns in their own units.

        References:
            [EQ-OPT-UNIT-004]. No equation is evaluated.

        """
        return [v / s for v, s in zip(x, units, strict=True)]

    return optimize.NonlinearProblem(
        n,
        lambda x: math.fsum(
            c * z + 0.5 * bend * z * z for c, z in zip(costs, inner(x), strict=True)
        ),
        lambda x: tuple(
            (c + bend * z) / s for c, z, s in zip(costs, inner(x), units, strict=True)
        ),
        lambda x: tuple(
            tuple(bend / units[i] ** 2 if i == j else 0.0 for j in range(n))
            for i in range(n)
        ),
        inequality=optimize.ConstraintBlock(
            "inequality",
            len(limits),
            lambda x: tuple(
                math.fsum(a * z for a, z in zip(row, inner(x), strict=True)) - b
                for row, b in zip(rows, limits, strict=True)
            ),
            jacobian=lambda x: tuple(
                tuple(a / s for a, s in zip(row, units, strict=True)) for row in rows
            ),
            hessian=lambda x, w: ((0.0,) * n,) * n,
            linear=True,
        ),
        lower=(0.0,) * n,
        upper=(math.inf,) * n,
    )


METHODS: dict[str, Callable[[Bowl], Any]] = {
    "BFGS": lambda b: optimize.minimize_bfgs(b.value, b.start, gradient=b.slope),
    "BFGS, differences": lambda b: optimize.minimize_bfgs(b.value, b.start),
    "L-BFGS": lambda b: optimize.minimize_lbfgs(b.value, b.slope, b.start),
    "projected": lambda b: optimize.minimize_box_projected(
        b.value,
        b.slope,
        b.start,
        [min(-20.0 * s, v) for s, v in zip(b.units, b.start, strict=True)],
        [max(20.0 * s, v) for s, v in zip(b.units, b.start, strict=True)],
    ),
    "trust region": lambda b: optimize.trust_region_newton_cg(
        b.value, b.slope, b.turned, b.start
    ),
    "SQP": lambda b: optimize.minimize_sqp(b.problem(), b.start),
    "SQP, second derivatives": lambda b: optimize.minimize_sqp(
        b.problem(), b.start, hessian="exact"
    ),
    "interior point": lambda b: optimize.minimize_interior_point(b.problem(), b.start),
}
# These have no units of their own, and end without convergence.
REFUSING: dict[str, Callable[[Bowl], Any]] = {
    "steepest descent": lambda b: optimize.riemannian_steepest_descent(
        optimize.EuclideanSpace(len(b.units)), b.value, b.slope, b.start
    ),
    "conjugate gradients": lambda b: optimize.riemannian_conjugate_gradient(
        optimize.EuclideanSpace(len(b.units)), b.value, b.slope, b.start
    ),
    "L-BFGS on a manifold": lambda b: optimize.riemannian_lbfgs(
        optimize.EuclideanSpace(len(b.units)), b.value, b.slope, b.start
    ),
    "trust region on a manifold": lambda b: optimize.riemannian_trust_region(
        optimize.EuclideanSpace(len(b.units)), b.value, b.slope, b.turned, b.start
    ),
    "sparse interior point": lambda b: optimize.minimize_interior_point_sparse(
        optimize.SparseNonlinearProblem(
            len(b.units),
            b.value,
            b.slope,
            hessian=lambda x: sparse_from_diagonal(b.turned(x, (1.0,) * len(x))),
        ),
        b.start,
    ),
}


class StartsThatSayNothingTests(unittest.TestCase):
    """Starts that are not zero, and say as little about the unit of an unknown."""

    def check(self, bowl: Bowl, solvers: dict[str, Any], converged: bool) -> None:
        """Solve a problem. A run that converged has to be at the minimum."""
        for name, solve in solvers.items():
            with self.subTest(name):
                found = solve(bowl)
                if converged:
                    self.assertTrue(found.converged)
                if found.converged:
                    for a, b in zip(bowl.inner(found.x), bowl.best, strict=True):
                        self.assertAlmostEqual(a, b, delta=1e-3)

    def test_a_start_of_one(self) -> None:
        """The third unknown is about ``1e9``, and its slope is ``1e-9`` everywhere."""
        matrix = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]
        bowl = Bowl(matrix, (0.5, -0.3, -0.6), (1.0, 1.0, 1e9), (1.0, -1.0, 1.0))
        self.check(bowl, METHODS, True)
        self.check(bowl, REFUSING, False)

    def test_a_start_far_away(self) -> None:
        """From ``1e5`` sizes away the objective falls by twenty orders.

        Neither the start nor this change says how large the unknowns are. The right
        end was refused, and the next run had units that were far too large.
        """
        cases = (
            ((1.0, 1.0), (1e5, -1e6)),
            ((1.0, 1.0), (1e3, -1e4)),
            ((1e4, 1e4), (1e9, 1e8)),
            ((1e-3, 1e3), (1e2, -1e9)),
        )
        for units, first in cases:
            bowl = Bowl(
                [[2.0, 0.5], [0.5, 3.0]], (0.7, -0.4), units, first, fourth=(0.3, 0.2)
            )
            ends = "SQP, second derivatives"
            sure = {name: solve for name, solve in METHODS.items() if name != ends}
            with self.subTest(units=units, first=first):
                self.check(bowl, sure, True)
                self.check(bowl, {ends: METHODS[ends], **REFUSING}, False)
            if units == (1.0, 1.0):
                sparse = "sparse interior point"
                self.check(bowl, {sparse: REFUSING[sparse]}, True)

    def test_a_slope_that_falls_because_of_another_unknown(self) -> None:
        """The second unknown starts far away, and takes the slope of the first along.

        ``((u + v - 1)^2 + (u - 1)^2) / 2`` has the slope ``1e6`` by ``u`` at first.
        When ``v`` has moved it is one, although ``u`` has not moved at all.
        """
        bowl = Bowl([[2.0, 1.0], [1.0, 1.0]], (1.0, 0.0), (1e9, 1.0), (1.0, 1e6))
        self.check(bowl, METHODS, True)
        self.check(bowl, REFUSING, False)

    def test_a_minimum_within_ten_units(self) -> None:
        """The minimum is at three units, and the objective rises after ten.

        The unit of the first unknown makes the first slope large, so that an objective
        of ``1e-6`` is not seen to be small.
        """
        bowl = Bowl(
            [[2.0, 0.0], [0.0, 2.0]],
            (0.9, 0.3),
            (1e-6, 10.0),
            (0.0, 0.0),
            constant=51.0,
            weight=1e-6,
        )
        ends = "SQP, second derivatives"
        sure = {name: solve for name, solve in METHODS.items() if name != ends}
        self.check(bowl, sure, True)
        self.check(bowl, {ends: METHODS[ends], **REFUSING}, False)

    def test_a_minimum_far_before_the_rise(self) -> None:
        """The first unknown is about 0.01, and starts at a thousandth of this.

        Its steps are lost next to those of the second one. After ten units of the
        caller the fourth power is ``1e12``, and says nothing about the minimum.
        """
        bowl = Bowl(
            [[4.0, 0.0], [0.0, 2.0]],
            (-0.034, -0.719),
            (0.01, 1e-9),
            (1.75e-5, -2.3e-18),
            fourth=(1.0, 0.0),
            constant=50.0,
            weight=1e-3,
        )
        methods = ("BFGS", "BFGS, differences", "trust region")
        for name in methods:
            with self.subTest(name):
                found = METHODS[name](bowl)
                if found.converged:
                    self.assertAlmostEqual(bowl.inner(found.x)[0], -0.034, delta=0.005)

    def test_one_unknown_starts_at_its_minimum(self) -> None:
        """Moved together with the other one it rises before that one falls."""
        start = (0.5 + 1e-9, 1.0)
        bowl = Bowl([[2.0, 0.0], [0.0, 2.0]], (0.5, -0.6), (1.0, 1e9), start)
        self.check(bowl, METHODS, True)
        self.check(bowl, REFUSING, False)

    def test_a_constant_in_the_objective(self) -> None:
        """Next to 50 every slope of this small bowl looks small."""
        bowl = Bowl(
            [[3.0, 0.5], [0.5, 2.0]],
            (0.05, -0.05),
            (1e3, 1e9),
            (0.0, 0.0),
            constant=50.0,
        )
        ends = "SQP, second derivatives"
        sure = {name: solve for name, solve in METHODS.items() if name != ends}
        self.check(bowl, sure, True)
        self.check(bowl, {ends: METHODS[ends], **REFUSING}, False)

    def test_a_small_way_next_to_a_constant(self) -> None:
        """The objective is 5, and falls by ``6e-5`` on the whole way to the minimum.

        The steps of a trust region grow by two. A tenth of the way is left when the
        slope has fallen below ``1e-8``, and the decrease on it is a hundredth of that
        of the run, but only ``1e-7`` of the objective.
        """
        for curvature in (0.6, 1.2, 1.8, 2.4, 4.8):
            bowl = Bowl(
                [[curvature]], (-0.045,), (1e5,), (0.0,), constant=50.0, weight=0.1
            )
            with self.subTest(curvature=curvature):
                self.check(bowl, METHODS, True)
                self.check(bowl, REFUSING, False)

    def test_an_end_at_rounding(self) -> None:
        """A model of a few steps predicts no decrease, and the slopes are large.

        The curve is a ratio of two cubic polynomials with seven parameters between
        ``1e-7`` and one, fitted without derivatives. The sum of squares was 18,000
        times the least one where a run ended "at the rounding resolution".
        """
        true = (1.08, -0.123, 4.09e-3, -1.43e-6, -5.76e-3, 2.41e-4, -1.23e-7)
        first = (1.0, -0.1, 5e-3, -1e-6, -5e-3, 1e-4, -1e-7)

        def curve(b: Sequence[float], x: float) -> float:
            """Return the ratio."""
            above = b[0] + b[1] * x + b[2] * x * x + b[3] * x**3
            return above / (1.0 + b[4] * x + b[5] * x * x + b[6] * x**3)

        for count in (12, 16, 20):
            for size in (0.1, 0.02, 0.01):
                places = [20.0 + 840.0 * k / (count - 1) for k in range(count)]
                data = [
                    curve(true, x) + size * math.sin(7 * k)
                    for k, x in enumerate(places)
                ]

                def cost(
                    b: Sequence[float],
                    places: list[float] = places,
                    data: list[float] = data,
                ) -> float:
                    """Return half the sum of squares."""
                    rows = zip(places, data, strict=True)
                    return 0.5 * math.fsum((curve(b, x) - y) ** 2 for x, y in rows)

                with self.subTest(count=count, size=size):
                    found = optimize.minimize_bfgs(cost, first)
                    if not found.converged:
                        continue
                    for i, value in enumerate(found.x):
                        ends = [list(found.x) for _ in range(2)]
                        ends[0][i] += 1e-6 * value
                        ends[1][i] -= 1e-6 * value
                        change = (cost(ends[0]) - cost(ends[1])) / 2e-6
                        self.assertLess(abs(change), 1e-3 * found.value)

    def test_multipliers_without_a_meaning(self) -> None:
        """At an infeasible end they are ``1e18``, and no size follows from them."""
        found = optimize.minimize_interior_point(
            optimize.NonlinearProblem(
                3,
                lambda x: x[0],
                lambda x: (1.0, 0.0, 0.0),
                hessian=lambda x: ((0.0,) * 3,) * 3,
                equality=optimize.ConstraintBlock(
                    "equality",
                    2,
                    lambda x: (x[0] ** 2 - x[1] - 1.0, x[0] - x[2] - 0.5),
                    jacobian=lambda x: ((2.0 * x[0], -1.0, 0.0), (1.0, 0.0, -1.0)),
                    hessian=lambda x, w: (
                        (2.0 * w[0], 0.0, 0.0),
                        (0.0,) * 3,
                        (0.0,) * 3,
                    ),
                ),
                lower=(-math.inf, 0.0, 0.0),
            ),
            (-2.0, 3.0, 1.0),
            max_iterations=300,
        )
        self.assertFalse(found.converged)
        self.assertGreater(max(map(abs, found.equality_multipliers)), 1e12)
        self.assertNotIn("units", found.message)

    def test_differences_that_see_nothing(self) -> None:
        """Next to zero the first steps of the differences are far too short."""
        bowl = Bowl([[2.0]], (-0.5,), (1e4,), (2.6e-7,), constant=50.0)
        self.check(bowl, {**METHODS, **REFUSING}, True)

    def test_a_start_at_the_minimum(self) -> None:
        """Three values for each unknown confirm a gradient of zero."""
        calls = [0, 0]

        def counted(x: Sequence[float]) -> float:
            """Return a parabola with its minimum at the start."""
            calls[0] += 1
            return (x[0] - 3.0) ** 2 + (x[1] - 1.0) ** 2

        def slopes(x: Sequence[float]) -> Vector:
            """Return its gradient."""
            calls[1] += 1
            return 2.0 * x[0] - 6.0, 2.0 * x[1] - 2.0

        found = optimize.minimize_bfgs(counted, (3.0, 1.0), gradient=slopes)
        self.assertTrue(found.converged)
        self.assertEqual((found.iterations, found.evaluations), (0, sum(calls)))
        self.assertLessEqual(calls[0], 2 + 2 * 3)


class BoundsFarApartTests(unittest.TestCase):
    """The width of a box is no size of an unknown."""

    @staticmethod
    def solve(
        best: Sequence[float],
        start: Sequence[float],
        box: Sequence[tuple[float, float]],
        slopes: bool,
    ) -> tuple[Any, list[Vector]]:
        """Minimize a sum of fourth powers in a box, and note every point."""
        seen: list[Vector] = []

        def value(x: Sequence[float]) -> float:
            """Return the objective."""
            seen.append(tuple(x))
            a, b = x[0] - best[0], x[1] - best[1]
            return 1.0 + a * a + b * b + 0.1 * (a**4 + b**4) + 0.3 * a * b

        def slope(x: Sequence[float]) -> Vector:
            """Return its gradient."""
            a, b = x[0] - best[0], x[1] - best[1]
            return (2.0 * a + 0.4 * a**3 + 0.3 * b, 2.0 * b + 0.4 * b**3 + 0.3 * a)

        gradient = slope if slopes else None
        found = optimize.minimize_bfgs(value, start, gradient=gradient, bounds=box)
        return found, seen

    def test_any_width(self) -> None:
        """Bounds of ``1e12`` around unknowns of about one change nothing."""
        for power in range(1, 13):
            width = 10.0**power
            for low in (-width, 0.0):
                for start in ((1.0, 1.0), (8.0, 9.0)):
                    for slopes in (True, False):
                        with self.subTest(width=width, low=low, start=start, g=slopes):
                            box = [(low, width)] * 2
                            found, seen = self.solve((3.0, 0.5), start, box, slopes)
                            self.assertTrue(found.converged, found.message)
                            for a, b in zip(found.x, (3.0, 0.5), strict=True):
                                self.assertAlmostEqual(a, b, delta=1e-4)
                            for point in seen:
                                self.assertTrue(all(low <= v <= width for v in point))

    def test_a_minimum_at_the_far_bound(self) -> None:
        """The far bound is not forgotten."""
        for width in (1e4, 1e6, 1e8):
            with self.subTest(width=width):
                box = [(0.0, width), (-width, width)]
                found, seen = self.solve((3.0 * width, 0.5), (1.0, 1.0), box, True)
                self.assertTrue(all(0.0 <= x[0] <= width for x in seen))
                if found.converged:
                    self.assertAlmostEqual(found.x[0] / width, 1.0, delta=1e-6)
                self.assertGreater(found.x[0] / width, 0.99)

    def test_mixed_units(self) -> None:
        """Unknowns between ``1e-6`` and ``1e6`` in boxes of up to ``1e9`` sizes."""
        rng = random.Random(1)
        converged = 0
        for case in range(100):
            width = 10.0 ** rng.uniform(3.5, 9.0)
            units = [10.0 ** rng.randint(-6, 6) for _ in range(2)]
            best = [rng.uniform(-2.0, 2.0) for _ in range(2)]
            matrix = [[2.0, 0.3], [0.3, 2.0]]
            first = [rng.uniform(-3.0, 3.0) * 10.0 ** rng.randint(0, 2) for _ in units]
            bowl = Bowl(
                matrix,
                (best[0], best[1]),
                (units[0], units[1]),
                (first[0] * units[0], first[1] * units[1]),
                fourth=(0.4, 0.4),
                constant=rng.choice([0.0, 1.0, 50.0]),
            )
            box = [(-width * rng.uniform(0.3, 1.0) * u, width * u) for u in units]
            with self.subTest(case=case):
                found = optimize.minimize_bfgs(
                    bowl.value, bowl.start, gradient=bowl.slope, bounds=box
                )
                converged += found.converged
                if found.converged:
                    for a, b in zip(bowl.inner(found.x), best, strict=True):
                        self.assertAlmostEqual(a, b, delta=1e-3)
        self.assertGreaterEqual(converged, 97)

    def test_a_rough_objective_stays_in_the_box(self) -> None:
        """Differences of rounding errors led to a point beyond the bound."""
        cases = (
            (2639.386776386074, 7.937656803240789e-05, 769146.0161081519, 0.0471, 0.87),
            (51721.34638867941, 3.257148768650556e-4, 1193369.393767605, 0.0194, 0.6),
            (10472.789015396587, 5.182265555561799e-4, 64484980.40922593, 0.11, 1.95),
        )
        for width, size, rate, slope, start in cases:
            for shift in range(40):
                seen: list[float] = []

                def value(
                    x: Sequence[float],
                    seen: list[float] = seen,
                    known: tuple[float, ...] = (width, size, rate, slope),
                ) -> float:
                    """Return a line with a fast wave, and note the place."""
                    seen.append(x[0])
                    width, size, rate, slope = known
                    return 1.0 + size * math.cos(rate * x[0]) + slope * x[0] / width

                with self.subTest(width=width, shift=shift):
                    begin = start + 1e-3 * shift
                    optimize.minimize_bfgs(value, [begin], bounds=[(-width, width)])
                    self.assertLessEqual(max(map(abs, seen)), width)

    def test_the_sides_that_stay(self) -> None:
        """One bound alone, near bounds and a box of ordinary width stay."""
        box = optimize.BoxTransform.from_bounds(
            [(0.0, None), (0.0, 1e6), (-1e6, 1e6), (-1.0, 1000.0)], 4
        )
        near = box.near_sides((5e8, 3.0, 3.0, 3.0), (1.0,) * 4)
        self.assertEqual(near.lower, (0.0, 0.0, -math.inf, -1.0))
        self.assertEqual(near.upper, (math.inf, math.inf, math.inf, 1000.0))


class SplittingMethodsTests(unittest.TestCase):
    """``w (|x / u - b|^2 / 2 + |x_2 - x_1| / (2 u))`` for ``b = (1, 4)``.

    The two numbers move towards each other by one half, to ``(1.5, 3.5)``.
    """

    def solve(
        self,
        u: float,
        w: float,
        first: float,
        rho: float | None = None,
        k: float | None = None,
        dual: float = 0.0,
    ) -> Any:
        """Solve it by the primal-dual method, or with a penalty ``rho``.

        The operator is the difference over ``k``, by default over ``u``. The dual
        number starts at a share of its limit.
        """
        k = k or u
        difference = ScaledOperator(FirstDifferenceOperator(2), 1.0 / k)
        a, edge = w / u / u, 0.5 * w * k / u

        def near(v: Sequence[float], t: float) -> Vector:
            """Return the proximal map of the distance to the data."""
            return tuple(
                (p + t * a * u * b) / (1.0 + t * a)
                for p, b in zip(v, (1.0, 4.0), strict=True)
            )

        if rho is None:
            return optimize.primal_dual_hybrid_gradient(
                difference,
                near,
                lambda y, s: tuple(max(-edge, min(edge, v)) for v in y),
                (first, first),
                operator_norm_bound=2.0 / k,
                initial_dual=(dual * edge,),
                max_iterations=2000,
            )

        def update(v: Sequence[float], r: float, _x: Sequence[float]) -> Vector:
            """Minimize over ``x`` by a rotation to the sum and the difference."""
            total = u * 5.0
            gap = (a * u * 3.0 + 2.0 * r / k * v[0]) / (a + 2.0 * r / k / k)
            return 0.5 * (total - gap), 0.5 * (total + gap)

        return optimize.admm(
            difference,
            update,
            lambda y, t: tuple(
                math.copysign(max(abs(v) - edge * t, 0.0), v) for v in y
            ),
            (first, first),
            rho=rho,
            max_iterations=2000,
        )

    def test_units_of_the_problem(self) -> None:
        """A start was a solution for ``1e-8`` times the objective."""
        converged = 0
        for u, w in itertools.product((1.0, 1e-6, 1e6, 1e9), (1.0, 1e-8, 1e8)):
            for first, rho in itertools.product((0.0, 1.0, 0.5 * u), (None, 1.0, w)):
                with self.subTest(u=u, w=w, first=first, rho=rho):
                    found = self.solve(u, w, first, rho)
                    converged += found.converged
                    if found.converged:
                        low, high = found.solution
                        self.assertAlmostEqual(low / u, 1.5, delta=1e-3)
                        self.assertAlmostEqual(high / u, 3.5, delta=1e-3)
                    else:
                        self.assertNotEqual((u, w), (1.0, 1.0))
        self.assertGreaterEqual(converged, 55)

    def test_small_values_of_the_operator(self) -> None:
        """The operator is not scaled, and its values are ``1e-9``."""
        cases = ((1.0, None, 0.0), (1e-6, None, 0.5), (1.0, 1.0, 0.0), (1.0, 1e18, 0.0))
        for w, rho, dual in cases:
            for first in (0.0, 0.5e-9):
                with self.subTest(w=w, rho=rho, dual=dual, first=first):
                    found = self.solve(1e-9, w, first, rho, 1.0, dual)
                    if found.converged:
                        low, high = found.solution
                        self.assertAlmostEqual(low / 1e-9, 1.5, delta=1e-3)
                        self.assertAlmostEqual(high / 1e-9, 3.5, delta=1e-3)

    def test_a_start_at_the_solution(self) -> None:
        """Nothing moves there, also in longer steps."""
        found = optimize.primal_dual_hybrid_gradient(
            FirstDifferenceOperator(2),
            lambda v, t: tuple((p + t * 2.0) / (1.0 + t) for p in v),
            lambda y, s: tuple(max(-0.5, min(0.5, v)) for v in y),
            (2.0, 2.0),
            operator_norm_bound=2.0,
        )
        self.assertTrue(found.converged)
        self.assertEqual(found.iterations, 1)
        self.assertEqual(found.solution, (2.0, 2.0))


class FeltSizeTests(unittest.TestCase):
    """The length over which a function changes by its own size."""

    def test_a_parabola(self) -> None:
        """At any place, in any unit, and on the side that rises."""
        for size in (1e-9, 1.0, 1e9):
            for start in (0.0, 1.0):
                found = felt_size(
                    lambda x, size=size: abs((x[0] / size) ** 2), (0.0,), 0, 1.0, start
                )
                self.assertAlmostEqual(found / size, 1.0, delta=1e-9)

    def test_a_small_step_from_zero(self) -> None:
        """``1e-37`` is no size, and twelve steps of ``1e3`` do not leave it behind."""
        found = felt_size(lambda x: (x[0] / 1e9) ** 2, (-2e-37,), 0, 1.0, 0.0)
        self.assertAlmostEqual(found / 1e9, 1.0, delta=1e-6)

    def test_a_line(self) -> None:
        """A parabola is wrong there, by a factor of ten at most."""
        for start in (1e-12, 1.0, 1e12):
            found = felt_size(lambda x: abs(x[0]) / 7.0, (0.0,), 0, 1.0, start)
            self.assertTrue(0.7 <= found <= 70.0, found)

    def test_no_change(self) -> None:
        """An unknown that changes nothing keeps its size."""
        self.assertEqual(felt_size(lambda x: 0.0, (0.0,), 0, 1.0, 3.0), 3.0)


class LowerPlaceTests(unittest.TestCase):
    """Places far down a slope, or before the objective rises."""

    def test_errors_next_to_zero(self) -> None:
        """A value of ``1e-18`` with errors of ``1e-19`` is zero next to the start."""

        def value(x: Sequence[float]) -> float:
            """Return a parabola with errors."""
            return (x[0] - 1.0) ** 2 + 1e-19 * math.cos(1e9 * x[0])

        end, plain = (1.0 + 1e-9,), VariableUnits((0,))
        self.assertIsNone(
            lower_place(value, (2e-9,), end, plain, (0,), start=(3.0,)),
        )

    def test_a_place_before_the_rise(self) -> None:
        """The slope of ``1e-9`` is that of an unknown of 5 units, with an end at 8."""

        def value(x: Sequence[float]) -> float:
            """Return a parabola that has no value beyond 8."""
            return 1e-8 * (x[0] / 5.0 - 1.0) ** 2 if x[0] < 8.0 else math.inf

        for x in (0.0, 1e-3):
            slope = 2e-8 * (x / 5.0 - 1.0) / 5.0
            found = lower_place(
                value, (slope,), (x,), VariableUnits((0,)), (0,), start=(x,)
            )
            assert found is not None
            self.assertLess(value(found), 0.99e-8)


class RunSlopesTests(unittest.TestCase):
    """When the slope of an unknown at the end of a run has settled."""

    def test_each_reason(self) -> None:
        """It has fallen, the unknown has moved, or its terms cancel."""
        begin = RunSlopes((0.0,), 5.0, (2.0,))
        for terms, x, settled in (
            ((1e-6,), 1.0, True),
            ((0.1,), 1.0, False),
            ((1e-6,), 1e-6, False),
            ((1.0, -1.0 + 1e-9), 1e-6, True),
            ((1.0, -1.0), 1e-6, True),
            ((0.0,), 1.0, True),
            ((0.0,), 1e-6, False),
        ):
            with self.subTest(terms=terms, x=x):
                found = begin.unsettled((x,), 4.0, [terms])
                self.assertEqual(found, set() if settled else {0})

    def test_a_start_without_a_slope(self) -> None:
        """A slope of zero at the start says nothing."""
        begin = RunSlopes((1.0, 1.0), 5.0, (0.0, 1.0))
        self.assertEqual(begin.unsettled((2.0, 9.0), 4.0, [(0.0,), (0.0,)]), {0})


class MixedUnitsTests(unittest.TestCase):
    """Problems in which every unknown has a unit of its own, between 1e-9 and 1e9."""

    def check(
        self, name: str, solve: Callable[[Bowl], Any], runs: int, near: bool = False
    ) -> int:
        """Solve random problems, and return how many runs converged."""
        converged = 0
        for case in range(runs):
            bowl = Bowl.drawn(random.Random(case), near)
            with self.subTest(name, case=case, units=bowl.units, start=bowl.start):
                found = solve(bowl)
                converged += found.converged
                if found.converged:
                    for a, b in zip(bowl.inner(found.x), bowl.best, strict=True):
                        self.assertAlmostEqual(a, b, delta=2e-3)
        return converged

    def test_converged_runs_are_at_the_minimum(self) -> None:
        """No run says that it converged at a wrong place."""
        for name, least in (
            ("BFGS", 119),
            ("BFGS, differences", 117),
            ("L-BFGS", 90),
            ("projected", 90),
            ("trust region", 118),
        ):
            with self.subTest(name):
                converged = self.check(name, METHODS[name], 120)
                self.assertGreaterEqual(converged, least)

    def test_constrained_solvers(self) -> None:
        """The sizes of unknowns that start at zero come from the Lagrangian."""
        for name, least in (
            ("SQP", 25),
            ("SQP, second derivatives", 27),
            ("interior point", 30),
        ):
            with self.subTest(name):
                converged = self.check(name, METHODS[name], 40)
                self.assertGreaterEqual(converged, least)

    def test_starts_far_below_the_size(self) -> None:
        """A start of ``1e-3`` to ``1e-12`` of its size says nothing about a unit."""
        for name, least in (
            ("BFGS", 58),
            ("BFGS, differences", 58),
            ("L-BFGS", 50),
            ("projected", 45),
            ("trust region", 57),
            ("SQP", 38),
            ("SQP, second derivatives", 42),
            ("interior point", 40),
        ):
            with self.subTest(name):
                converged = self.check(name, METHODS[name], 60, near=True)
                self.assertGreaterEqual(converged, least)

    def test_slopes_that_are_rounding_errors(self) -> None:
        """A difference over a step that is too short has a sign by chance.

        The first five ended at a wrong place before. In the others the objective rises
        on both sides of the first long difference.
        """
        cases = (145, 3007, 7807, 9552, 9750, 1867, 1930, 1968, 2949, 3721, 4081, 5648)
        for case in cases:
            bowl = Bowl.drawn(random.Random(case), near=True)
            with self.subTest(case=case):
                found = METHODS["BFGS, differences"](bowl)
                self.assertTrue(found.converged, found.message)
                for a, b in zip(bowl.inner(found.x), bowl.best, strict=True):
                    self.assertAlmostEqual(a, b, delta=2e-3)

    def test_differences_from_a_start_far_away(self) -> None:
        """Their steps belong to the start, and are longer than the unknown is large."""
        for unit in (1e-3, 1.0, 1e3):
            for start in (-3e6, -1e5, 1e4, 1e6):
                with self.subTest(unit=unit, start=start):
                    found = optimize.minimize_bfgs(
                        lambda x, u=unit: (x[0] / u - 0.75) ** 2 + (x[0] / u) ** 4,
                        (start * unit,),
                    )
                    self.assertTrue(found.converged, found.message)
                    self.assertAlmostEqual(found.x[0] / unit, 0.5, delta=1e-4)

    def test_a_box_that_is_narrow_next_to_the_start(self) -> None:
        """A slope is small only if its decrease up to the bound is small."""
        for unit in (1.0, 1e7, 1e8, 1e9):
            for start in (-4e6, -1e6, 1e6, 4e6):
                ends = sorted((start * unit, -math.copysign(20.0, start) * unit))
                with self.subTest(unit=unit, start=start):
                    found = optimize.minimize_box_projected(
                        lambda x, u=unit: (
                            (x[0] / u - 2.175) ** 2 + 0.1 * (x[0] / u) ** 4
                        ),
                        lambda x, u=unit: (
                            (2.0 * (x[0] / u - 2.175) + 0.4 * (x[0] / u) ** 3) / u,
                        ),
                        (start * unit,),
                        *ends,
                    )
                    self.assertTrue(found.converged, found.message)
                    self.assertAlmostEqual(found.x[0] / unit, 1.5, delta=1e-4)

    def test_linear_and_quadratic_programs(self) -> None:
        """The Lagrangian of a linear program is flat, and its slope is rounding."""
        solvers = {
            "SQP": lambda p, x: optimize.minimize_sqp(p, x),
            "SQP, second derivatives": lambda p, x: optimize.minimize_sqp(
                p, x, hessian="exact"
            ),
            "interior point": optimize.minimize_interior_point,
        }
        for case in range(30):
            rng = random.Random(case)
            n, m = rng.randint(2, 4), rng.randint(2, 4)
            costs = [-rng.uniform(0.1, 3.0) for _ in range(n)]
            rows = [[rng.uniform(0.1, 2.0) for _ in range(n)] for _ in range(m)]
            limits = [rng.uniform(1.0, 5.0) for _ in range(m)]
            bend = rng.choice((0.0, 0.5))
            ordinary = program(costs, rows, limits, bend, [1.0] * n)
            wanted = optimize.minimize_interior_point(ordinary, (0.1,) * n)
            self.assertTrue(wanted.converged)
            units = [10.0 ** rng.randint(-6, 6) for _ in range(n)]
            mixed = program(costs, rows, limits, bend, units)
            for name, solve in solvers.items():
                with self.subTest(name, case=case):
                    found = solve(ordinary, (0.0,) * n)
                    self.assertTrue(found.converged, found.message)
                    self.assertAlmostEqual(found.value, wanted.value, delta=1e-5)
                    found = solve(mixed, (0.0,) * n)
                    if found.converged:
                        self.assertAlmostEqual(found.value, wanted.value, delta=1e-4)

    def test_an_unknown_that_rests_at_its_bound(self) -> None:
        """The slope points out of the box, so it promises nothing."""
        for unit in (1e-9, 1.0, 1e9):
            for side in (1.0, -1.0):
                with self.subTest(unit=unit, side=side):
                    found = optimize.minimize_box_projected(
                        lambda x, u=side * unit: (x[0] / u - 2.0) ** 2,
                        lambda x, u=side * unit: (2.0 * (x[0] / u - 2.0) / u,),
                        (0.5 * side * unit,),
                        -unit,
                        unit,
                    )
                    self.assertTrue(found.converged, found.message)
                    self.assertEqual(found.x, (side * unit,))

    def test_a_bound_on_one_side(self) -> None:
        """The minimum of ``(x - u)^2`` for ``x >= 2 u`` is the bound."""
        for u in (1e-9, 1.0, 1e9):
            for side in (1.0, -1.0):
                with self.subTest(u=u, side=side):
                    bound = side * 2.0 * u
                    limits = (bound, None) if side > 0.0 else (None, bound)
                    found = optimize.minimize_bfgs(
                        lambda x, u=u, s=side: (s * x[0] / u - 1.0) ** 2,
                        (side * 5.0 * u,),
                        gradient=lambda x, u=u, s=side: (
                            2.0 * s * (s * x[0] / u - 1.0) / u,
                        ),
                        bounds=(limits,),
                    )
                    self.assertAlmostEqual(found.x[0] / u, 2.0 * side, delta=1e-3)
                    self.assertGreaterEqual(side * found.x[0], 2.0 * u)


if __name__ == "__main__":
    unittest.main()
