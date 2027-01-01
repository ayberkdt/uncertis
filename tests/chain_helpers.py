"""Random arguments for the kernels of Markov chains."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from functools import partial
from itertools import repeat
from types import SimpleNamespace
from typing import Any

from loop_helpers import gaussian

from uncertis.numerics import admath
from uncertis.numerics.autodiff.recording import RecordedFunction
from uncertis.numerics.linalg import cholesky, matvec
from uncertis.stats.inference.mcmc import core, hamiltonian, langevin


def law(stream: random.Random) -> Callable[[Any], Any]:
    """Return a log-density: with and without branches, bounds and errors."""
    kind = stream.randrange(5)
    centre, width = stream.gauss(0.0, 1.0), stream.choice((0.3, 1.0, 4.0))

    def normal(point: Any) -> Any:
        total = 0.0
        for k, value in enumerate(point):
            z = (value - centre * k) / width
            total = total - 0.5 * z * z
        return total

    def bounded(point: Any) -> Any:
        return normal(point) if point[0] < 0.8 else -math.inf

    def broken(point: Any) -> Any:
        if abs(point[0]) > 1.4:
            return math.nan
        return normal(point)

    def failing(point: Any) -> Any:
        return normal(point) + admath.log(3.0 - point[0])

    def bent(point: Any) -> Any:
        first = point[0]
        return normal(point) - (abs(first) if first > 0.0 else 0.2 * first * first)

    return (normal, bounded, broken, failing, bent)[kind]


def density(stream: random.Random, size: int) -> tuple[Any, Any, float]:
    """Return a checked density, plain or recorded, a point and the value there."""
    function = law(stream)
    if stream.random() < 0.6:
        function = RecordedFunction(function, size, warn=False)
    checked = core._CheckedDensity(function)
    point = tuple([0.3 * v for v in gaussian(stream, size)])
    try:
        return checked, point, checked(point)
    except ValueError:
        return checked, point, -1.0


def state(stream: random.Random) -> Any:
    """Return the state of a generator; every second one has a number left over."""
    generator = random.Random(stream.random())
    if stream.random() < 0.5:
        generator.gauss(0.0, 1.0)
    return generator.getstate()


def plan(stream: random.Random) -> tuple[int, int, int]:
    """Return numbers of draws and warm-up iterations and the thinning."""
    return stream.randint(1, 9), stream.choice((0, 5, 12)), stream.choice((1, 1, 3))


def covariance(stream: random.Random, size: int) -> tuple[Any, ...]:
    """Return a positive definite matrix."""
    rows = [gaussian(stream, size) for _ in range(size)]
    scale = stream.choice((0.1, 1.0, 1e-9))
    return tuple(
        tuple(
            scale * (math.fsum(a * b for a, b in zip(p, q, strict=True)) + (i == j))
            for j, q in enumerate(rows)
        )
        for i, p in enumerate(rows)
    )


def metropolis(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of a random walk, with and without adaptation."""
    size = stream.randint(1, 4)
    matrix = covariance(stream, size)
    adaptation = None
    if stream.random() < 0.6:
        scale = stream.choice((1.0, 0.7, 1e-300, 1e200))
        more = stream.choice((1e-6, 0.0, -0.3))
        adaptation = (scale, more, stream.choice((2, 5)), stream.randint(1, 3))
    return (
        *(state(stream), *density(stream, size), matrix, cholesky(matrix)),
        *(adaptation, cholesky, plan(stream)),
    )


def target(stream: random.Random, size: int) -> tuple[Any, Any]:
    """Return a target with one of the kinds of gradients, and a start."""
    function = law(stream)
    way = stream.choice(("auto", "auto-recorded", "auto-recorded", "auto-reverse"))
    while True:
        found = hamiltonian._Target(function, way, 1e-6)
        point = tuple([0.3 * v for v in gaussian(stream, size)])
        try:
            value, slope = found.start(point)
        except ValueError:
            continue
        for _ in range(stream.choice((0, 3))):
            found.evaluate(point)
        return found, (point, value, slope)


def drift(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of a Langevin walk."""
    found, start = target(stream, stream.randint(1, 4))
    step = stream.choice((0.05, 0.4, 3.0, 1e-160))
    ratio = langevin._log_ratio
    return state(stream), found, *start, step, ratio, plan(stream)


def trajectory(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of some iterations of HMC or NUTS."""
    size = stream.randint(1, 4)
    found, start = target(stream, size)
    metric = hamiltonian._Metric(covariance(stream, size), stream.random() < 0.5)
    step = stream.choice((0.02, 0.3, 1.0, 30.0))
    manner = (
        *(stream.choice(("hmc", "slice", "multinomial")), stream.randint(1, 5)),
        *(stream.randint(1, 5), stream.choice((0.0, 0.2))),
        stream.choice((1000.0, 0.5)),
    )
    numbers = None
    if stream.random() < 0.5:
        averaging = hamiltonian._DualAveraging(step, 0.8)
        for _ in range(stream.randrange(3)):
            averaging.update(stream.random())
        numbers = averaging.numbers()
    length = (stream.randint(1, 8), stream.randint(1, 3))
    return state(stream), found, metric, start, step, numbers, manner, length


def slices(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of sweeps with slices along the axes."""
    size = stream.randint(1, 3)
    widths = tuple([stream.choice((0.5, 2.0, 0.03)) for _ in range(size)])
    most = stream.choice((None, 1, 4))
    guards = (stream.choice((40, 200)), stream.choice((3, 100)))
    return state(stream), *density(stream, size), widths, most, guards, plan(stream)


def ellipses(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of slices along ellipses."""
    size = stream.randint(1, 4)
    factor = cholesky(covariance(stream, size))
    guard = stream.choice((3, 100))
    return (
        *(state(stream), *density(stream, size), gaussian(stream, size), factor),
        *(matvec, guard, plan(stream)),
    )


def walkers(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of stretch moves."""
    size, count = stream.randint(1, 4), stream.choice((2, 5, 8, 20, 150))
    checked, _, _ = density(stream, size)
    states = [tuple([0.3 * v for v in gaussian(stream, size)]) for _ in range(count)]
    values = []
    for point in states:
        try:
            values.append(checked(point))
        except ValueError:
            values.append(-1.0)
    draws, warmup, thin = plan(stream)
    lengths = (min(draws, 3), min(warmup, 5), thin)
    return state(stream), checked, states, values, stream.choice((2.0, 1.1)), lengths


def constant(value: Any) -> Any:
    """Return a callable in compiled code that gives one value for every argument."""
    return partial({None: value}.get, None)


def records(owner: Any) -> Any:
    """Return a callable in compiled code that gives the records of a density.

    They are not compared with the function any more.
    """
    paths = owner.record()
    if paths is not None:
        paths.check_at = 1 << 62
    return repeat(paths).__next__


def without_python(arguments: tuple[Any, ...]) -> tuple[Any, ...]:
    """Return the arguments of a chain with other functions, none of them of Python.

    Where there is no record, the density and its slope are the same everywhere. Every
    other argument stays as it is, and so do the arguments of other kernels.
    """
    found = list(arguments)
    for at, value in enumerate(arguments):
        if isinstance(value, hamiltonian._Target):
            point = arguments[2]
            if isinstance(point, hamiltonian._Metric):
                point = arguments[3][0]
            evaluate = constant((-1.5, (0.25,) * len(point)))
            names = (
                "density_calls",
                "gradient_calls",
                "counts_records",
                "counts_calls",
            )
            found[at] = SimpleNamespace(
                **{name: getattr(value, name) for name in names},
                **{"record": records(value), "evaluate": evaluate},
                proposed=evaluate,
            )
        elif isinstance(value, core._CheckedDensity):
            found[at] = constant(-1.5)
            found[at].record = records(value)
        elif value is cholesky:  # It adapts the steps of a random walk.
            found[at] = constant(arguments[5])
        elif value is matvec:
            found[at] = {}.get  # The vector, for a matrix and a vector.
        elif value is langevin._log_ratio:
            found[at] = partial(max, key=constant(0))  # The first argument.
    return tuple(found)


#: The last arguments say how much is to be done. With 2**60 the function would not end.
UNTOUCHED = {
    "ellipse_sweeps": 2,
    "hamiltonian_stretch": 2,
    "langevin_walk": 1,
    "metropolis_walk": 1,
    "slice_sweeps": 3,
    "stretch_moves": 1,
}

MAKERS = {
    "ellipse_sweeps": ellipses,
    "hamiltonian_stretch": trajectory,
    "langevin_walk": drift,
    "metropolis_walk": metropolis,
    "slice_sweeps": slices,
    "stretch_moves": walkers,
}
