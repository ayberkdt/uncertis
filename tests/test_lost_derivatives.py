"""Automatic derivatives that are not those of the function (ADR-0766, ADR-0767).

A search that is steered by comparisons has the right value and no derivative. A cache
returns the derivatives of an earlier call. Methods that choose automatic derivatives
for a function of the user have to say so, or to take differences.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from functools import cache, lru_cache
from types import MappingProxyType
from typing import Any

from uncertis.dynamics.control.safety_filter import SafetyFilter
from uncertis.dynamics.control.structure import ControlAffineSystem
from uncertis.inverse.adjoint.adaptive import (
    TrajectoryObjective,
    adaptive_adjoint_gradient,
)
from uncertis.inverse.assimilation import four_dimensional_variational
from uncertis.inverse.filtering import dual_vector_derivatives
from uncertis.inverse.filtering.extended_score import ExtendedKalmanObjective
from uncertis.numerics import (
    AutodiffUnsupportedError,
    Dual,
    LostDerivativeError,
    admath,
    gradient,
    integrate_stiff,
    jacobian,
    recorded,
    reverse_gradient,
    reverse_value_and_gradient,
    rk4_adjoint_gradient,
    value_and_gradient,
    with_admath,
)
from uncertis.numerics.autodiff.differentiated import Differentiated
from uncertis.numerics.differential_algebra import taylor_expand
from uncertis.numerics.ode.stiff import StiffEvent
from uncertis.stats.distributions import Normal
from uncertis.stats.processes import BrownianMotion
from uncertis.stats.processes.first_passage import first_passage
from uncertis.uq import QuantityOfInterest
from uncertis.uq.gum.propagation import (
    implicit_propagation,
    linearization_table,
    propagate_gum,
)
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.sensitivity.derivative_based import dgsm


def root_of_cubic(z: Any, tolerance: float = 1e-13) -> Any:
    """Return ``y`` with ``y + y^3 = z``, found by halving an interval."""
    low, high = -50.0, 50.0
    while high - low > tolerance:
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        if middle + middle * middle * middle < z:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def slope_of_root(z: float) -> float:
    """Return its derivative."""
    y = root_of_cubic(z)
    return 1.0 / (1.0 + 3.0 * y * y)


def newton_root(z: Any) -> Any:
    """Return the same root by the method of Newton, whose steps have derivatives."""
    y = 0.5 * z
    for _ in range(60):
        step = (y + y * y * y - z) / (1.0 + 3.0 * y * y)
        y = y - step
        if abs(step) < 1e-14:
            break
    return y


def table(x: Any) -> Any:
    """Interpolate a table of 200 sines in a loop."""
    for k in range(200):
        if x < 0.02 * (k + 1):
            left, right = math.sin(0.02 * k), math.sin(0.02 * (k + 1))
            return left + (x - 0.02 * k) * (right - left) / 0.02
    return math.sin(4.0) + 0.0 * x


class OneDoor(unittest.TestCase):
    """The class that stands for a function which is differentiated."""

    def ask(self, function: Callable[..., Any], x: Sequence[float]) -> Any:
        """Return value and gradient; both modes have to agree."""
        one = value_and_gradient(Differentiated(function), x)
        two = reverse_value_and_gradient(Differentiated(function), x)
        self.assertEqual(one[0], two[0])
        for a, b in zip(one[1], two[1], strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12 * (1.0 + abs(a)))
        return one

    def test_a_search_is_refused(self) -> None:
        """The error names the input and tells the right slope."""

        def function(x: Sequence[Any]) -> Any:
            return x[0] * x[1] + root_of_cubic(x[2]) + admath.sin(x[1])

        for point in ((0.3, 1.2, 2.5), (-1e3, 1.0, 0.7), (0.0, 1e-3, -4e-3)):
            for differentiate in (value_and_gradient, reverse_value_and_gradient):
                with self.subTest(point=point, mode=differentiate.__name__):
                    with self.assertRaises(LostDerivativeError) as caught:
                        differentiate(Differentiated(function), point)
                    text = str(caught.exception)
                    self.assertIn("along input 2 is 0,", text)
                    told = float(text.split("function give ")[1].split(". The")[0])
                    right = slope_of_root(point[2])
                    self.assertAlmostEqual(told / right, 1.0, delta=1e-3)

    def test_searches_with_a_coarse_tolerance(self) -> None:
        """Their result does not move over short distances."""
        for tolerance in (1e-15, 1e-11, 1e-8, 1e-6, 1e-5):
            for unit in (1e-9, 1.0, 1e9):
                with self.subTest(tolerance=tolerance, unit=unit):

                    def function(
                        x: Sequence[Any], unit: float = unit, limit: float = tolerance
                    ) -> Any:
                        return 0.05 * x[0] / unit + root_of_cubic(x[0] / unit, limit)

                    with self.assertRaises(LostDerivativeError):
                        value_and_gradient(Differentiated(function), (1.3 * unit,))

    def test_one_of_many_inputs_and_results(self) -> None:
        """More than 64 inputs move in groups; every result is looked at."""

        def function(x: Sequence[Any]) -> Any:
            return [sum(v * v for v in x), x[0] + root_of_cubic(x[70])]

        point = [0.01 * k for k in range(1, 101)]
        with self.assertRaisesRegex(LostDerivativeError, "result 1 along input 6, 70"):
            jacobian(Differentiated(function), point)

    def test_exact_derivatives_are_accepted(self) -> None:
        """Kinks, tables, sorted numbers and iterations with derivatives."""

        def peaks(x: Sequence[Any]) -> Any:
            return sum(abs(v - 0.1 * k) for k, v in enumerate([x[0]] * 12))

        cases: dict[str, tuple[Callable[..., Any], tuple[float, ...]]] = {
            "newton": (lambda x: newton_root(x[0]) * x[1], (2.5, 0.3)),
            "table": (lambda x: table(x[0]) + x[1] * x[1], (1.234, 1.0)),
            "kinks at the point": (peaks, (0.5,)),
            "largest of many": (lambda x: max(x) * min(x), (3.0, 1.0, *[2.0] * 9)),
            "median": (lambda x: sorted(x)[5] ** 2, tuple(map(float, range(11)))),
            "far from zero": (lambda x: table(x[0]) + 1e8, (1.0,)),
            "at a minimum": (
                lambda x: sum((v - 1.0) ** 2 for v in sorted(x)),
                (1.0,) * 9,
            ),
            "beside a wall": (
                lambda x: admath.sqrt(max(x[0], *[0.0] * 9)) + table(x[1]),
                (1e-9, 1.0),
            ),
            "between two kinks": (
                lambda x: max(x[0] - 1e-6, 0.0) - max(-x[0] - 1e-6, 0.0) + table(x[1]),
                (0.0, 1.0),
            ),
            "tiny unit": (
                lambda x: sum(max(v / 1e-9 - k, 0.0) for k, v in enumerate([x[0]] * 9)),
                (3.3e-9,),
            ),
        }
        for name, (function, point) in cases.items():
            with self.subTest(function=name):
                self.assertEqual(
                    self.ask(function, point)[1], value_and_gradient(function, point)[1]
                )

    def test_random_functions(self) -> None:
        """Few exact derivatives are refused, and few searches are missed."""
        refused = missed = 0
        for seed in range(150):
            r = random.Random(seed)
            n = r.choice((1, 2, 5))
            unit = [10.0 ** r.uniform(-6, 6) for _ in range(n)]
            point = [u * r.gauss(0.0, 2.0) for u in unit]
            rows = [
                ([r.gauss(0.0, 1.0) for _ in range(n)], r.randrange(5))
                for _ in range(3)
            ]
            lost = r.randrange(n)

            def smooth(x: Sequence[Any], rows: Any = rows, unit: Any = unit) -> Any:
                total = 0.0
                for weights, kind in rows:
                    u = sum(w * v / s for w, v, s in zip(weights, x, unit, strict=True))
                    for _ in range(3):  # Decisions without a consequence
                        u = max(u, -1e9)
                    forms = (admath.sin, admath.tanh, abs, newton_root, table)
                    total = total + forms[kind](u)
                return total

            def with_search(
                x: Sequence[Any], smooth: Any = smooth, lost: int = lost, s: Any = unit
            ) -> Any:
                return smooth(x) + 0.5 * root_of_cubic(x[lost] / s[lost])

            for function, bad in ((smooth, False), (with_search, True)):
                try:
                    value_and_gradient(Differentiated(function), point)
                    missed += bad
                except LostDerivativeError:
                    refused += not bad
        self.assertLessEqual(refused, 1)
        self.assertLessEqual(missed, 12)

    def test_few_decisions_cost_nothing(self) -> None:
        """The function is called once for a gradient, as without the class."""
        calls = []

        def counted(x: Sequence[Any]) -> Any:
            calls.append(type(x[0]))
            return x[0] * x[0] if x[0] > 0.0 else -x[0]

        known = Differentiated(counted)
        for point in (1.0, 2.0, -3.0):
            reverse_value_and_gradient(known, (point,))
        self.assertEqual(len(calls), 3)
        self.assertEqual(known((2.0,)), 4.0)
        self.assertFalse(known.copied)

    def test_compared_once(self) -> None:
        """Later calls cost nothing, and a search that begins later is found."""
        calls = []

        def function(x: Sequence[Any]) -> Any:
            calls.append(isinstance(x[0], float))
            return table(x[0]) if x[0] < 2.0 else root_of_cubic(x[0])

        known = Differentiated(lambda x: x[0] if x[0] < 1.0 else function(x))
        value_and_gradient(known, (0.5,))
        self.assertEqual(calls, [])
        value_and_gradient(known, (1.5,))
        first = len(calls)
        self.assertGreater(first, 7)
        value_and_gradient(known, (1.6,))
        self.assertEqual(len(calls), first + 1)
        late = Differentiated(function)
        late((0.0,))
        with self.assertRaises(LostDerivativeError):
            value_and_gradient(late, (2.5,))
        with self.assertRaises(LostDerivativeError):  # And at every later use
            value_and_gradient(late, (2.6,))

    def test_a_random_function(self) -> None:
        """Nothing can be compared, and nothing is said."""
        r = random.Random(1)

        def noisy(x: Sequence[Any]) -> Any:
            return table(x[0]) + r.gauss(0.0, 0.1)

        self.assertEqual(len(value_and_gradient(Differentiated(noisy), (1.0,))[1]), 1)

    def test_nested_arguments(self) -> None:
        """Numbers in lists and mappings are found, also in results."""

        def model(t: float, values: Any, names: Any) -> Any:
            return {"y": [values["a"] * math.exp(-t * values["b"])], "n": names}

        known = Differentiated(model)
        seeds = Dual(2.0, (1.0, 0.0)), Dual(0.5, (0.0, 1.0))
        found = known(3.0, MappingProxyType({"a": seeds[0], "b": seeds[1]}), ("u", 7))
        self.assertTrue(known.copied)
        self.assertEqual(found["n"], ("u", 7))
        self.assertAlmostEqual(found["y"][0].tangent[1], -6.0 * math.exp(-1.5))
        plain = known(3.0, {"a": 2.0, "b": 0.5}, ())
        self.assertEqual(plain["y"], [2.0 * math.exp(-1.5)])

        def other(values: Any) -> Any:
            return {"y": values["a"] + root_of_cubic(values["b"])}

        with self.assertRaisesRegex(LostDerivativeError, "along input 1"):
            Differentiated(other)({"a": seeds[0], "b": seeds[1]})

    def test_without_copies(self) -> None:
        """A method may prefer differences to a copy."""
        with self.assertRaises(AutodiffUnsupportedError):
            gradient(Differentiated(lambda x: math.exp(x[0]), copies=False), (1.0,))


class Caches(unittest.TestCase):
    """Equal values may have other derivatives."""

    def test_numbers_with_derivatives_are_no_keys(self) -> None:
        """The cache of a function would return the derivatives of before."""

        @lru_cache
        def area(width: Any) -> Any:
            return 0.25 * math.pi * width * width

        def total(x: Sequence[Any]) -> Any:
            return area(x[0]) + x[1]

        for differentiate in (gradient, reverse_gradient):
            with self.assertRaisesRegex(AutodiffUnsupportedError, "__wrapped__"):
                differentiate(total, (2.0, 1.0))
        with self.assertRaisesRegex(AutodiffUnsupportedError, "cache"):
            taylor_expand(lambda x: [area(x[0])], (2.0,), 3)
        self.assertEqual(area.cache_info().currsize, 0)
        for y in (1.0, 5.0):
            for differentiate in (gradient, reverse_gradient):
                found = differentiate(with_admath(total), (2.0, y))
                self.assertEqual(found, (math.pi, 1.0))
        self.assertEqual(total((2.0, 1.0)), math.pi + 1.0)

    def test_a_copy_has_a_cache_of_its_own(self) -> None:
        """A recursion that is only possible with a cache stays fast."""
        calls = []

        @cache
        def spline(i: int, degree: int, x: Any) -> Any:
            """Return a basis spline; without a cache this takes 2^40 calls."""
            calls.append(i)
            if degree == 0:
                return 1.0 if i <= x < i + 1 else 0.0
            left = (x - i) / degree * spline(i, degree - 1, x)
            right = (i + degree + 1 - x) / degree * spline(i + 1, degree - 1, x)
            return left + right

        def function(x: Sequence[Any]) -> Any:
            return 1e3 * spline(0, 40, x[0])

        point = (18.3,)
        slope = gradient(with_admath(function), point)[0]
        self.assertEqual(len(calls), 41 * 42 // 2)
        h = 1e-5
        change = function((point[0] + h,)) - function((point[0] - h,))
        self.assertAlmostEqual(slope, change / (2.0 * h), delta=1e-6)
        other = reverse_gradient(with_admath(function), point)[0]
        self.assertAlmostEqual(other, slope, delta=1e-10)
        followed = recorded(function, 1)
        self.assertEqual(followed.value_and_gradient(point)[0], function(point))
        self.assertEqual(followed.report().refusals, {})

    def test_arguments_of_a_cached_function(self) -> None:
        """Vectors, names and plain numbers; the cache may also be emptied."""

        @cache
        def power(x: Any, *, scale: float = 1.0) -> Any:
            return scale * math.exp(x[0] * x[1])

        def function(x: Any) -> Any:
            power.cache_clear()
            pair = (x[0], x[1])
            return power(pair, scale=2.0) + power(pair) + power(pair, scale=2.0)

        value, slopes = value_and_gradient(with_admath(function), (0.5, 0.25))
        self.assertAlmostEqual(value, 5.0 * math.exp(0.125), delta=1e-14)
        self.assertAlmostEqual(slopes[0], 0.25 * value, delta=1e-14)
        self.assertEqual(function((0.5, 0.25)), value)


class Methods(unittest.TestCase):
    """Methods that differentiate a function of the user without being asked how."""

    def test_uncertainty_of_a_measurement(self) -> None:
        """A sensitivity of zero would leave out the largest contribution."""

        def model(x: Sequence[Any]) -> Any:
            return 0.1 * x[0] + root_of_cubic(x[1])

        variances = ((1e-4, 0.0), (0.0, 1e-2))
        with self.assertRaisesRegex(LostDerivativeError, "along input 1"):
            propagate_gum(model, (1.0, 2.0), variances)
        with self.assertRaisesRegex(LostDerivativeError, "along input 1"):
            linearization_table(model, (1.0, 2.0), (0.01, 0.1), 1)
        steps = propagate_gum(model, (1.0, 2.0), variances, derivatives="symmetric")
        exact = math.hypot(1e-3, 0.1 * slope_of_root(2.0))
        self.assertAlmostEqual(
            math.sqrt(steps.covariance[0][0]) / exact, 1.0, delta=1e-2
        )

        def residual(y: Sequence[Any], x: Sequence[Any]) -> Any:
            return [y[0] - root_of_cubic(x[0])]

        with self.assertRaisesRegex(LostDerivativeError, "along input 0"):
            implicit_propagation(residual, (0.5,), (2.0,), ((1e-4,),))

    def test_measurement_models_with_math(self) -> None:
        """They have the uncertainty of their twins with ``admath``, to all orders."""

        def with_math(x: Sequence[Any]) -> Any:
            return x[0] * math.exp(-0.3 * x[1]) / math.sqrt(1.0 + x[1])

        def twin(x: Sequence[Any]) -> Any:
            return x[0] * admath.exp(-0.3 * x[1]) / admath.sqrt(1.0 + x[1])

        variances = ((1e-2, 0.0), (0.0, 4e-2))
        for order in (1, 2):
            one, two = (
                propagate_gum(f, (2.0, 1.0), variances, order=order)
                for f in (with_math, twin)
            )
            self.assertEqual(one.covariance, two.covariance)
            self.assertEqual(one.estimate, two.estimate)
        one_table, two_table = (
            linearization_table(f, (2.0, 1.0), (0.1, 0.2), 1) for f in (with_math, twin)
        )
        self.assertEqual(one_table, two_table)
        solved = implicit_propagation(
            lambda y, x: [math.exp(y[0]) - x[0]], (0.5,), (2.0,), ((1e-4,),)
        )
        self.assertAlmostEqual(solved.standard_uncertainties[0], 5e-3, delta=1e-12)

    def test_adjoint_gradients(self) -> None:
        """The right-hand side and the costs are compared, or copied."""

        def searched(t: float, x: Sequence[Any], p: Sequence[Any]) -> Any:
            return [-p[0] * x[0] + 0.1 * root_of_cubic(x[0])]

        def with_math(t: float, x: Sequence[Any], p: Sequence[Any]) -> Any:
            return [-p[0] * math.tanh(x[0]) + math.exp(-t)]

        def twin(t: float, x: Sequence[Any], p: Sequence[Any]) -> Any:
            return [-p[0] * admath.tanh(x[0]) + math.exp(-t)]

        def cost(x: Sequence[Any], p: Sequence[Any]) -> Any:
            return 0.5 * x[0] * x[0]

        def fixed(rhs: Any, cost: Any = cost) -> Any:
            return rk4_adjoint_gradient(
                rhs, (0.7,), (1.5,), step=0.1, steps=8, terminal_cost=cost
            )

        def adaptive(rhs: Any, cost: Any = cost) -> Any:
            aim = TrajectoryObjective(terminal_cost=cost)
            return adaptive_adjoint_gradient(rhs, (0.7,), (1.5,), 0.8, aim)

        for solve in (fixed, adaptive):
            with self.subTest(method=solve.__name__):
                with self.assertRaisesRegex(AutodiffUnsupportedError, "bisection"):
                    solve(searched)
                with self.assertRaisesRegex(AutodiffUnsupportedError, "bisection"):
                    solve(twin, lambda x, p: root_of_cubic(x[0]))
                self.assertEqual(solve(with_math).gradient, solve(twin).gradient)
                self.assertEqual(
                    solve(twin, lambda x, p: math.exp(x[0])).gradient,
                    solve(twin, lambda x, p: admath.exp(x[0])).gradient,
                )

    def test_stiff_equations(self) -> None:
        """Derivatives by the parameters, also of the times of events."""

        def solve(source: Callable[[Any], Any], limit: Callable[[Any], Any]) -> Any:
            return integrate_stiff(
                lambda t, y, p: [-p[0] * y[0] + 0.1 * source(p[1])],
                (1.0,),
                (0.0, 1.0),
                parameters=(2.0, 0.5),
                events=[StiffEvent(lambda t, y, p: y[0] - 0.4 * limit(p[0]))],
            )

        one, two = (solve(f.exp, f.tanh) for f in (math, admath))
        self.assertEqual(one.derivatives, two.derivatives)
        self.assertEqual(one.events, two.events)
        with self.assertRaisesRegex(LostDerivativeError, "along input 2"):
            solve(root_of_cubic, admath.tanh)
        with self.assertRaisesRegex(LostDerivativeError, "along input 2"):
            solve(admath.exp, root_of_cubic)

    def test_steps_of_a_stiff_equation(self) -> None:
        """Differences take the place of a wrong derivative by the unknowns.

        With it the solver needed 34,065 evaluations.
        """
        found = integrate_stiff(
            lambda t, y: [-1e3 * root_of_cubic(y[0]) + math.sin(t)], (0.8,), (0.0, 3.0)
        )
        self.assertFalse(found.exact_jacobian)
        self.assertLess(found.evaluations, 2000)

    def test_other_methods(self) -> None:
        """A moving boundary, matrices of a filter, limits of safety, sensitivities."""
        motion = BrownianMotion(0.0, 1.0)
        with self.assertRaisesRegex(LostDerivativeError, "bisection"):
            first_passage(motion, lambda t: 1.0 + root_of_cubic(t), 0.0, 1.0)
        with self.assertRaisesRegex(LostDerivativeError, "bisection"):
            dual_vector_derivatives(lambda p: [root_of_cubic(p[0])], 1)((1.0,))
        system = ControlAffineSystem(2, (lambda x: (0.0, 1.0),), lambda x: (x[1], 0.0))
        limit = SafetyFilter(
            system, [lambda x: 1.0 - root_of_cubic(x[0])], rate=1.0, delay=2
        )
        with self.assertRaisesRegex(LostDerivativeError, "bisection"):
            limit((0.5, 0.1), (0.2,))

        def model(p: Any) -> dict[str, Any]:
            return {"y": 0.1 * p["a"] + root_of_cubic(p["b"])}

        inputs = JointInput(
            (RandomInput("a", Normal(1.0, 0.1)), RandomInput("b", Normal(2.0, 0.1)))
        )
        study = ProbabilisticModel(inputs, model, (QuantityOfInterest("y", "output"),))
        found = dgsm(study, "y", size=16, seed=1)
        self.assertEqual(found.gradient_method, "finite-difference")
        self.assertGreater(found.nu[1], found.nu[0])
        with self.assertRaisesRegex(LostDerivativeError, "bisection"):
            dgsm(study, "y", size=16, seed=1, gradient="autodiff")

    def test_assimilation(self) -> None:
        """The minimum of the cost would be another one."""

        def step(x: Sequence[Any]) -> Any:
            return (0.5 * x[0] + root_of_cubic(x[0]),)

        with self.assertRaisesRegex(AutodiffUnsupportedError, "bisection"):
            four_dimensional_variational(
                (1.0,), ((1.0,),), [(1.5,), (1.7,)], step, lambda x: x, ((0.01,),)
            )

    def test_score_of_the_extended_filter(self) -> None:
        """Functions with ``math`` are copied, and a search is refused."""

        def model(transition: Any, slope: Any) -> ExtendedKalmanObjective:
            return ExtendedKalmanObjective(
                transition,
                lambda x, p: (x[0],),
                slope,
                lambda x, p: ((1.0,),),
                lambda p: ((0.1 * p[0] * p[0],),),
                ((0.05,),),
                (0.4,),
                ((1.0,),),
                n_parameters=1,
                state_dimension=1,
                observation_dimension=1,
            )

        data = [(0.3,), (0.5,), (0.6,)]
        one, two = (
            model(
                lambda x, p, f=f: (p[0] * f.sin(x[0]),),
                lambda x, p, f=f: ((p[0] * f.cos(x[0]),),),
            ).score((0.9,), data)
            for f in (math, admath)
        )
        self.assertEqual(one, two)
        lost = model(lambda x, p: (root_of_cubic(p[0] * x[0]),), lambda x, p: ((0.5,),))
        with self.assertRaisesRegex(LostDerivativeError, "bisection"):
            lost.score((0.9,), data)


if __name__ == "__main__":
    unittest.main()
