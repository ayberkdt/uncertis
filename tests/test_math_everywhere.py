"""Methods of all packages that differentiate a function of the user (ADR-0766).

Each case gets the same function twice: once it is written with ``math`` and once with
``admath``. The results have to be the same in every bit. Then a number in the function
comes from a search, and the method has to notice that its derivative is missing.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence
from typing import Any

from uncertis.dynamics.control.direct import solve_by_collocation
from uncertis.dynamics.control.indirect import solve_extremal
from uncertis.dynamics.control.problem import OptimalControlProblem
from uncertis.dynamics.control.steering import steer
from uncertis.dynamics.control.structure import ControlAffineSystem, accessibility
from uncertis.dynamics.exponents import lyapunov_spectrum
from uncertis.dynamics.operators.carleman import CarlemanSystem
from uncertis.dynamics.operators.compression import generator_operator
from uncertis.engineering.reliability import ModelLimitState, form_hlrf
from uncertis.inverse.filtering.on_groups import (
    GroupModel,
    GroupSensor,
    group_kalman_filter,
)
from uncertis.numerics import (
    GradientEvaluator,
    LostDerivativeError,
    admath,
    integrate_stiff,
    recorded,
)
from uncertis.numerics.differential_algebra import flow_expansion
from uncertis.numerics.geometry import (
    Chart,
    Connection,
    CoordinateMap,
    DifferentialForm,
    Metric,
    TensorField,
    cartesian,
)
from uncertis.numerics.implicit.tangent_adjoint import (
    residual_implicit_adjoint,
    residual_implicit_tangent,
)
from uncertis.numerics.lie import Translations
from uncertis.numerics.ode.stiff import StiffEvent
from uncertis.numerics.ode.taylor_series import TaylorFlow
from uncertis.numerics.optimize.sparse_derivatives import (
    SparseHessianProvider,
    SparseJacobianProvider,
)
from uncertis.numerics.pde import WeakForm, interval_mesh, solve_weak_form
from uncertis.numerics.spectral import matrix_function
from uncertis.numerics.spectral.actions import exponential_rosenbrock
from uncertis.stats.directional.group_normal import GroupNormal
from uncertis.stats.distributions import Normal
from uncertis.stats.generative.flow_matching import flow_log_density
from uncertis.stats.processes import BrownianMotion
from uncertis.stats.processes.first_passage import first_passage
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.sensitivity.derivative_based import dgsm
from uncertis.uq.surrogates.physics_informed import (
    PINNCondition,
    fit_hybrid_ode,
    fit_pinn_1d,
)

Kind = Any
Case = Callable[[Kind], Any]


def limit_state(output: Callable[[Any, Any], Any]) -> ModelLimitState:
    """Return the event that a strength is too small for a load."""
    inputs = JointInput(
        (
            RandomInput("load", Normal(2.0, 0.5)),
            RandomInput("strength", Normal(3.0, 0.2)),
        )
    )
    model = ProbabilisticModel(
        inputs,
        lambda p: {"rest": output(p["load"], p["strength"])},
        (QuantityOfInterest("rest", "what is left"),),
    )
    return ModelLimitState(model, "rest", 1.5, failure="below")


def reliability(m: Kind) -> Any:
    """Return the point that is most likely to fail."""
    state = limit_state(lambda a, b: b - 0.2 * m.exp(0.6 * a))
    found = form_hlrf(state, gradient="autodiff")
    return found.beta, found.design_point_u, found.gradient_method


def sensitivity(m: Kind) -> Any:
    """Return mean squares of derivatives."""
    state = limit_state(lambda a, b: b * m.log(a))
    found = dgsm(state.model, "rest", size=8, seed=1, gradient="autodiff")
    return found.nu


def implicit(m: Kind) -> Any:
    """Return derivatives of the root of an equation."""

    def residual(u: Any, theta: Any) -> list[Any]:
        """Return ``u + exp(u) - theta``."""
        return [u[0] + m.exp(u[0]) - theta[0]]

    root = 0.6
    for _ in range(40):
        root -= (root + math.exp(root) - 2.5) / (1.0 + math.exp(root))
    along = residual_implicit_tangent(residual, (2.5,), (1.0,), u=(root,))
    back = residual_implicit_adjoint(
        residual, (2.5,), lambda u, theta: m.sin(u[0]) * theta[0], u=(root,)
    )
    return along.tangent, back.adjoint, back.gradient


def vehicle(m: Kind) -> ControlAffineSystem:
    """Return a car with a speed and a rate of turn."""
    return ControlAffineSystem(
        3, (lambda x: (m.cos(x[2]), m.sin(x[2]), 0.0), lambda x: (0.0, 0.0, 1.0))
    )


def brackets(m: Kind) -> Any:
    """Return the directions that a vehicle can go to."""
    found = accessibility(vehicle(m), (0.1, 0.2, 0.3), depth=3)
    return found.rank, found.growth, found.brackets


def path(m: Kind) -> Any:
    """Return the inputs that move a vehicle sideways."""
    plan = steer(vehicle(m), [0.0] * 3, [0.0, 0.3, 0.0], waves=1, effort_steps=1)
    return plan.waves


def generator(m: Kind) -> Any:
    """Return the generator of a flow on three functions."""
    found = generator_operator(
        lambda x: [1.0, m.sin(x[0]), m.cos(x[0])],
        lambda x: (0.3,),
        [(0.4 * k,) for k in range(9)],
    )
    return found.matrix


def moments(m: Kind) -> Any:
    """Return a cubic flow in the coordinates for its moments."""
    flow = CarlemanSystem(
        lambda x: [x[1], -m.fsum([x[0], 0.2 * x[1], m.exp(-1.0) * x[0] ** 3])],
        (0.1, 0.0),
        degree=3,
        order=3,
    )
    return [frame.terms for frame in flow._frames]


def geometry(m: Kind) -> Any:
    """Return the curvature of a sphere, its rule for vectors and a derivative."""
    chart = Chart("sphere", ("a", "b"))
    metric = Metric(chart, lambda x: [[1.0, 0.0], [0.0, m.sin(x[0]) ** 2]])
    to_space = CoordinateMap(
        chart,
        cartesian(3),
        lambda x: [m.sin(x[0]) * m.cos(x[1]), m.sin(x[0]) * m.sin(x[1]), m.cos(x[0])],
    )
    twice = CoordinateMap(chart, chart, lambda x: [2.0 * x[0], m.exp(x[1])])
    form = DifferentialForm(chart, 1, lambda x: [m.cos(x[1]), m.tan(x[0])])
    field = TensorField(chart, "u", lambda x: [m.log(x[0]), m.sinh(x[1])])
    rule = Connection(
        chart, lambda x: [[[0.0, 0.0], [0.0, -m.sin(x[0])]], [[0.0, 0.1], [0.1, 0.0]]]
    )
    place = (0.7, 0.4)
    return (
        metric.scalar_curvature(place),
        Metric.induced(to_space).scalar_curvature(place),
        twice.then(to_space).jacobian(place),
        form.derivative().components(place),
        field.expand(place, 2)[0].coefficients(),
        rule.curvature(place),
    )


def estimation(m: Kind) -> Any:
    """Return laws of a filter on a group."""
    space = Translations(2)
    model = GroupModel(
        GroupNormal(space.exp((1.0, 0.5)), ((0.2, 0.0), (0.0, 0.1))),
        lambda x, u: space.exp((x.data[0] + u * m.sin(x.data[1]), 0.9 * x.data[1])),
        ((0.01, 0.0), (0.0, 0.01)),
        {
            "range": GroupSensor(
                lambda x: [m.hypot(x.data[0], x.data[1])], ((0.05,),), "body"
            )
        },
    )
    found = group_kalman_filter(
        model, [{"range": (1.2,)}, {"range": (1.3,)}], [0.1, 0.2], iterations=3
    )
    return [(law.mean.data, law.covariance) for law in found.filtered]


def transport(m: Kind) -> Any:
    """Return the density of a law that a velocity carries."""
    return flow_log_density(
        lambda t, x: (m.tanh(x[0]) * t, m.cos(x[0]) - x[1]), (0.3, 0.2), steps=4
    )


def learned(m: Kind) -> Any:
    """Return networks that are fitted to equations."""
    one = fit_pinn_1d(
        lambda t, u, du, d2u, p: du + m.exp(-t) * u,
        (0.0, 1.0),
        conditions=[PINNCondition(0.0, 1.0)],
        hidden=(3,),
        collocation_points=5,
        max_iterations=3,
    )
    two = fit_hybrid_ode(
        lambda t, y, p: [-p[0] * m.sin(y[0])],
        [0.0, 0.1, 0.2, 0.3],
        [[[1.0], [0.93], [0.87], [0.81]]],
        correction_components=[0],
        hidden=(2,),
        physical_initial=[0.8],
        max_iterations=3,
    )
    return one.loss, one.parameters, two.parameters, two.physical


def series(m: Kind) -> Any:
    """Return the flow of a pendulum as a power series in its start."""
    found = flow_expansion(
        lambda t, y, p: (y[1], -p[0] * m.sin(y[0])),
        (0.5, 0.0),
        order=2,
        step=0.1,
        steps=3,
        parameters=(1.2,),
    )
    return [part.coefficients() for part in found.map.components]


def matrices(m: Kind) -> Any:
    """Return functions of matrices, one of them without a basis of eigenvectors."""
    chain = ((0.5, 1.0, 0.0), (0.0, 0.5, 2.0), (0.0, 0.0, 0.5))
    return (
        matrix_function(lambda z: 1.0 / (1.0 + m.exp(z)), chain),
        matrix_function(m.cos, ((1.0, 2.0), (-0.5, 0.3))),
    )


def exponentials(m: Kind) -> Any:
    """Return the end of an integration with exponentials."""
    found = exponential_rosenbrock(
        lambda y: [-50.0 * y[0] + m.cos(y[1]), 1.0 / (1.0 + y[0] * y[0])],
        (1.0, 0.0),
        (0.0, 0.5),
    )
    return found.states


def control(m: Kind) -> Any:
    """Return the best way to stop a pendulum, by two methods."""
    problem = OptimalControlProblem(
        lambda t, x, u: [x[1], -m.sin(x[0]) + u[0]],
        [0.4, 0.0],
        1,
        1.0,
        running_cost=lambda t, x, u: 0.5 * u[0] * u[0] + 0.1 * (1.0 - m.cos(x[0])),
        terminal_constraint=lambda t, x: [m.sin(x[0]), x[1]],
    )
    direct = solve_by_collocation(
        problem, lambda s: ([0.4 * (1.0 - s), 0.0], [0.0]), intervals=3, refinements=0
    )
    exact = solve_extremal(problem, direct)
    return direct.cost, direct.states, exact.cost


def elements(m: Kind) -> Any:
    """Return the solution of an equation with a source and a flux at one end."""
    form = WeakForm(
        lambda x, u, g: [m.exp(0.2 * u) * g[0]],
        lambda x, u, g: m.sin(x[0]),
        fixed={"left": lambda x: m.cos(x[0])},
        boundary={"right": lambda x, u: 0.1 * m.tanh(u)},
    )
    return solve_weak_form(form, interval_mesh(0.0, 1.0, 4)).values


def chaos(m: Kind) -> Any:
    """Return the exponents of a driven pendulum."""
    flow = TaylorFlow(lambda t, x: [x[1], -m.sin(x[0]) - 0.1 * x[1]], 2, order=8)
    return lyapunov_spectrum(flow, (0.5, 0.1), 2.0).exponents


def sparse(m: Kind) -> Any:
    """Return derivatives of functions of neighbours."""
    rows = SparseJacobianProvider(
        lambda x: [m.exp(a - b) for a, b in zip(x, x[1:], strict=False)]
    )
    bends = SparseHessianProvider(
        lambda x: m.fsum([m.cos(a * b) for a, b in zip(x, x[1:], strict=False)])
    )
    point = (0.1, 0.4, -0.3, 0.2)
    return rows.dense(point), bends.matrix(point).to_dense(max_entries=16)


def stiff(m: Kind) -> Any:
    """Return a solution with derivatives by the parameters and a jump."""
    found = integrate_stiff(
        lambda t, y, p: [-p[0] * y[0] + m.sin(p[1] * t)],
        (1.0,),
        (0.0, 1.0),
        parameters=(3.0, 0.5),
        events=[
            StiffEvent(
                lambda t, y, p: y[0] - 0.5 * m.exp(-0.1 * p[1]),
                change=lambda t, y, p: [y[0] + m.sqrt(p[0])],
                direction=-1,
            )
        ],
    )
    return found.derivatives, found.events


CASES: dict[str, Case] = {
    case.__name__: case
    for case in (
        *(reliability, sensitivity, implicit, brackets, path, generator, moments),
        *(geometry, estimation, transport, learned, series, matrices, exponentials),
        *(control, elements, chaos, sparse, stiff),
    )
}


class SameResults(unittest.TestCase):
    """A function with ``math`` gives what its twin with ``admath`` does."""

    def test_every_method(self) -> None:
        """The results are equal in every bit."""
        for name, case in CASES.items():
            with self.subTest(case=name):
                self.assertEqual(repr(case(math)), repr(case(admath)))

    def test_a_recorded_model_makes_its_own_copy(self) -> None:
        """So derivatives are exact also where differences would be taken."""
        state = limit_state(lambda a, b: b * math.log(a))
        plain = dgsm(state.model, "rest", size=8, seed=1)
        self.assertEqual(plain.gradient_method, "finite-difference")
        found = dgsm(state.model.recorded(), "rest", size=8, seed=1)
        self.assertEqual(found.gradient_method, "autodiff")
        self.assertEqual(found.nu, sensitivity(math))


def by_halving(z: Any) -> Any:
    """Return the root of ``x + x^3 = z`` from a bisection; its slope is lost."""
    low, high = -50.0, 50.0
    while high - low > 1e-13:
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        if middle + middle * middle * middle < z:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def by_formula(z: Any) -> Any:
    """Return the same number by the formula of Cardano."""
    part = admath.sqrt(z * z / 4.0 + 1.0 / 27.0)
    one, two = part + z / 2.0, part - z / 2.0
    return one ** (1.0 / 3.0) - two ** (1.0 / 3.0)


class LostSlopes(unittest.TestCase):
    """No method uses a slope that the values contradict."""

    def test_the_wrong_point_of_failure(self) -> None:
        """Before, the index was 1.27 with ``converged=True`` instead of 1.15."""
        results = [
            form_hlrf(
                limit_state(lambda a, b, f=f: b - f(a) - 0.1 * a), gradient="auto"
            )
            for f in (by_halving, by_formula)
        ]
        searched, exact = results
        self.assertAlmostEqual(exact.beta, 1.1506320, delta=1e-7)
        self.assertAlmostEqual(searched.beta, exact.beta, delta=1e-6)
        self.assertEqual(searched.gradient_method, "finite-difference")
        self.assertIn("LostDerivativeError", str(searched.gradient_fallback_reason))
        with self.assertRaises(LostDerivativeError):
            form_hlrf(
                limit_state(lambda a, b: b - by_halving(a) - 0.1 * a),
                gradient="autodiff",
            )

    def test_methods_without_a_fallback(self) -> None:
        """They raise an error that names the search."""
        root = by_halving(0.7)
        chart = Chart("line", ("a",))
        space = Translations(1)
        prior = GroupNormal(space.exp((0.5,)), ((0.2,),))
        sensor = GroupSensor(lambda x: [by_halving(x.data[0])], ((0.1,),))
        slow = GroupModel(prior, lambda x, _: x, ((0.1,),), {"root": sensor})
        moving = GroupModel(
            prior, lambda x, _: space.exp((by_halving(x.data[0]),)), ((0.1,),), {}
        )
        point = (0.5,)
        cases: dict[str, Callable[[], Any]] = {
            "implicit": lambda: residual_implicit_tangent(
                lambda u, t: [u[0] - by_halving(t[0])], (0.7,), (1.0,), u=(root,)
            ),
            "goal": lambda: residual_implicit_adjoint(
                lambda u, t: [u[0] - t[0]],
                (0.7,),
                lambda u, t: by_halving(u[0]),
                u=(0.7,),
            ),
            "brackets": lambda: accessibility(
                ControlAffineSystem(1, (lambda x: (by_halving(x[0]),),)), (0.5,)
            ),
            "generator": lambda: generator_operator(
                lambda x: [by_halving(x[0])], lambda x: (1.0,), [point]
            ),
            "moments": lambda: CarlemanSystem(
                lambda x: [-by_halving(x[0])], point, degree=2, order=2
            ),
            "metric": lambda: (
                Metric(chart, lambda x: [[1.0 + by_halving(x[0]) ** 2]])
                .christoffel(point)
                .symbols
            ),
            "form": lambda: (
                DifferentialForm(chart, 0, lambda x: by_halving(x[0]))
                .derivative()
                .components(point)
            ),
            "map": lambda: CoordinateMap(
                chart, chart, lambda x: [by_halving(x[0])]
            ).jacobian(point),
            "reading": lambda: group_kalman_filter(slow, [{"root": (0.4,)}]),
            "transition": lambda: group_kalman_filter(moving, [{}]),
            "divergence": lambda: flow_log_density(
                lambda t, x: (by_halving(x[0]),), point, steps=1
            ),
            "series": lambda: flow_expansion(
                lambda t, y: (by_halving(y[0]),), point, order=1, step=0.1, steps=1
            ),
            "exponentials": lambda: exponential_rosenbrock(
                lambda y: [-by_halving(y[0])], point, (0.0, 0.1)
            ),
            "passage": lambda: first_passage(
                BrownianMotion(0.0, 1.0), lambda t: 1.0 + by_halving(t), 0.0, 1.0
            ),
        }
        for name, case in cases.items():
            with (
                self.subTest(case=name),
                self.assertRaisesRegex(LostDerivativeError, "bisection"),
            ):
                case()

    def test_calls_are_compared_once(self) -> None:
        """A recorded function compares itself, and nobody does it again."""
        calls = 0

        def counted(x: Sequence[Any]) -> Any:
            """Return a number from a table and count the calls with floats."""
            nonlocal calls
            calls += type(x[0]) is float
            table = [0.1 * k for k in range(20)]
            place = max(k for k, v in enumerate(table) if x[0] >= v)
            return x[0] * x[0] + place

        first = form_hlrf(
            limit_state(lambda a, b: b - 0.1 * counted((a,))), gradient="auto"
        )
        self.assertEqual(first.gradient_method, "autodiff")
        self.assertLess(calls, 60)
        plain = GradientEvaluator(counted, "reverse")
        written = GradientEvaluator(recorded(counted, 1), "reverse")
        for evaluator in (plain, written):
            for x in (0.55, 0.65, 0.75):
                evaluator.value_and_gradient((x,))
        self.assertEqual(plain.comparisons, 1 + 1 + 6)
        self.assertEqual(written.comparisons, 0)


if __name__ == "__main__":
    unittest.main()
