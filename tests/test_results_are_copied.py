"""Functions of the user that write into the same list at every call (ADR-0709).

Every case calls the library twice: with a function that returns a new list, and with
the same function behind :class:`Shared`, which returns one list for all its results.
Both answers have to be equal in every bit.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from typing import Any

from uncertis.core._keeping import kept

Function = Callable[..., Any]
Wrapper = Callable[[Function], Function]


class Shared:
    """A function whose results are one and the same list, with the same rows."""

    def __init__(self, function: Function) -> None:
        """Keep the function; the list is made at the first call."""
        self.function = function
        self.list: list[Any] = []

    def __call__(self, *arguments: Any) -> list[Any]:
        """Overwrite the list and return it."""
        found = self.function(*arguments)
        if self.list and isinstance(found[0], list):
            for row, new in zip(self.list, found, strict=True):
                row[:] = new
        else:
            self.list[:] = found
        return self.list


def trajectory(wrap: Wrapper) -> Any:
    """Swing a pendulum up."""
    from uncertis.dynamics.control import runge_kutta_step

    step = runge_kutta_step(
        wrap(lambda t, x, u: [x[1], -9.81 * math.sin(x[0]) + u[0]]), 0.05
    )
    x: Sequence[float] = [0.1, 0.0]
    for k in range(20):
        x = step(k, x, [0.3])
    return x


def scenarios(wrap: Wrapper) -> Any:
    """Choose a design that holds for sampled coefficients."""
    from uncertis.engineering.reliability import solve_chance_constrained

    found = solve_chance_constrained(
        lambda x: x[0] + x[1],
        lambda x, a: 1.0 - (a[0] * x[0] + a[1] * x[1]),
        wrap(lambda rng: [rng.gauss(1.0, 0.3), rng.gauss(1.0, 0.3)]),
        (1.0, 1.0),
        violation_level=0.0,
        samples=12,
        validation_samples=50,
        seed=7,
    )
    return found.design, found.objective


def fixed_batch(wrap: Wrapper) -> Any:
    """Draw the scenarios of a sample average."""
    from uncertis.numerics.optimize.stochastic.sample_average import ScenarioProvider

    provider = ScenarioProvider(wrap(lambda s: [s.generator().random()]), root_seed=3)
    return provider.draw(9)


def noisy_gradient(wrap: Wrapper) -> Any:
    """Average the gradients of one batch."""
    from uncertis.core.random_streams import resolve_stream
    from uncertis.numerics.optimize.stochastic.sample_average import (
        streaming_objective,
    )

    draw = streaming_objective(
        wrap(lambda s: [s.generator().random()]),
        lambda x, xi: (x[0] - xi[0]) ** 2,
        lambda x, xi: [2.0 * (x[0] - xi[0])],
        batch_size=5,
    )
    return draw((0.2,), resolve_stream(4))


def blocks(wrap: Wrapper) -> Any:
    """Run six blocks and reduce their results."""
    from uncertis.core import run_blocks

    run = run_blocks(
        wrap(lambda k, stream: [float(k), stream.generator().random()]),
        6,
        root_seed=5,
        combine=wrap(lambda a, b: [v + w for v, w in zip(a, b, strict=True)]),
    )
    return run.results, run.reduced


def batches(wrap: Wrapper) -> Any:
    """Carry a mixture through a function that is asked in batches."""
    from uncertis.core.batch import batch_from_pointwise, run_procedure
    from uncertis.inverse.filtering.gaussian_mixture import (
        propagate_gaussian_mixture_procedure,
    )

    model = wrap(lambda x: [math.sin(x[0]), x[0] * x[1]])
    procedure = propagate_gaussian_mixture_procedure(
        (0.3, 0.1), ((0.2, 0.0), (0.0, 0.1)), components=3
    )
    return run_procedure(procedure, batch_from_pointwise(model), max_batch_size=4)


def tasks(wrap: Wrapper) -> Any:
    """Run three named tasks, one after the other."""
    from uncertis.core.seed_lineage import SeedLineage, run_named_tasks

    call = wrap(lambda name, seed: [len(name), seed])
    return run_named_tasks(SeedLineage(4), ("a", "bb", "ccc"), call)


def rotation(wrap: Wrapper) -> Any:
    """Solve a linear equation whose matrix changes with the time."""
    from uncertis.dynamics.geometric import magnus_propagator

    matrix = wrap(lambda t: [[0.0, 1.0], [-1.0 - 0.3 * math.cos(t), 0.0]])
    return [
        magnus_propagator(matrix, 0.0, 1.0, steps=4, order=order) for order in (4, 6)
    ]


def spectrum(wrap: Wrapper) -> Any:
    """Compress the operator of a map on two functions."""
    from uncertis.dynamics.operators import koopman_operator

    points = [(0.1 * k, 0.3 - 0.05 * k) for k in range(12)]
    step = wrap(lambda x: [0.9 * x[0] + 0.2 * x[1], 0.5 * x[1]])
    found = koopman_operator(lambda x: [x[0], x[1]], points, step)
    return [(mode.value, mode.residual) for mode in found.modes()]


def informed_directions(wrap: Wrapper) -> Any:
    """Average the information of a model over three points."""
    from uncertis.inverse.function_space.subspaces import nonlinear_lis
    from uncertis.numerics.linalg import ScaledIdentityCovariance

    found = nonlinear_lis(
        wrap(lambda x: [[1.0 + x[0], 0.5], [0.0, x[1]]]),
        [(0.1, 0.2), (0.4, -0.3), (-0.2, 0.9)],
        noise=ScaledIdentityCovariance(2, 0.1),
        prior_factor=((1.0, 0.0), (0.0, 1.0)),
        threshold=0.1,
    )
    return found.eigenvalues


def surface(wrap: Wrapper) -> Any:
    """Map a grid of parameters on a surface and refine it."""
    from uncertis.numerics.surfaces import TriangleSurface

    values = [0.2 * k for k in range(4)]
    found = TriangleSurface.grid(
        wrap(lambda u, v: [u, v, math.sin(u) * v]), values, values
    )
    return found.refined(wrap(lambda p: [p[0], p[1], math.sin(p[0]) * p[1]])).points


def mesh(wrap: Wrapper) -> Any:
    """Bend a rectangle."""
    from uncertis.numerics.pde import rectangle_mesh

    plate = rectangle_mesh((0.0, 0.0), (1.0, 1.0), (2, 2))
    return plate.mapped(wrap(lambda x: [x[0] + 0.1 * x[1] ** 2, x[1]])).points


CASES: dict[str, Callable[[Wrapper], Any]] = {
    "a step of an optimal control": trajectory,
    "scenarios of a design": scenarios,
    "scenarios of a sample average": fixed_batch,
    "the gradient of a batch": noisy_gradient,
    "blocks of a run": blocks,
    "outputs of a batch": batches,
    "named tasks": tasks,
    "matrices at several times": rotation,
    "images of a map": spectrum,
    "Jacobians at several points": informed_directions,
    "points of a surface": surface,
    "points of a mesh": mesh,
}


class OneListForAllResults(unittest.TestCase):
    """The answer does not depend on where a function keeps its results."""

    def test_same_answers(self) -> None:
        """Every place of the library that keeps several results."""
        for name, case in CASES.items():
            with self.subTest(case=name):
                self.assertEqual(repr(case(Shared)), repr(case(lambda f: f)))


class ArgumentsBelongToTheUser(unittest.TestCase):
    """A list that was handed over is not changed later."""

    def test_states_and_points(self) -> None:
        """Both places of the library that change a list in place."""
        from uncertis.dynamics.geometric import integrate_gauss
        from uncertis.uq.pbox.intervals import monotonicity_violations

        seen: list[tuple[Any, tuple[float, ...]]] = []

        def rates(t: float, y: Any) -> list[float]:
            seen.append((y, tuple(y)))
            return [y[1], -y[0]]

        def height(x: Any) -> float:
            seen.append((x, tuple(x)))
            return x[0] - x[1]

        integrate_gauss(rates, (1.0, 0.0), step=0.1, count=5)
        monotonicity_violations(height, ((0.0, 1.0), (0.0, 2.0)), (1, -1))
        self.assertGreater(len(seen), 20)
        for given, then in seen:
            self.assertEqual(tuple(given), then)


class Kept(unittest.TestCase):
    """The copy that the library makes."""

    def test_lists_at_every_depth(self) -> None:
        """Nothing that can change is shared with the copy."""
        inner = [1.0, 2.0]
        value = ([inner, "a"], {"b": inner}, 3)
        copy = kept(value)
        self.assertEqual(copy, value)
        inner[0] = 9.0
        self.assertEqual(copy, ([[1.0, 2.0], "a"], {"b": [1.0, 2.0]}, 3))

    def test_values_that_cannot_change_stay(self) -> None:
        """No copy is made of numbers, texts and tuples of them."""
        for value in (1.5, 2, "text", None, (1.0, (2.0, "a")), frozenset((1,))):
            self.assertIs(kept(value), value)

    def test_types_stay(self) -> None:
        """A list stays a list, whole numbers stay whole."""
        stream = random.Random(1)
        value = [stream.random(), 3, True, [], (), [None]]
        copy = kept(value)
        self.assertEqual([type(v) for v in copy], [type(v) for v in value])
        self.assertIsNot(copy, value)

    def test_arrays(self) -> None:
        """Arrays of NumPy are copied, objects of the user are not."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is not installed")
        array, own = np.zeros(3), object()
        copy = kept((array, own))
        array[0] = 1.0
        self.assertEqual(copy[0][0], 0.0)
        self.assertIs(copy[1], own)


if __name__ == "__main__":
    unittest.main()
