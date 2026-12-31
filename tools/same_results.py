"""Compare the results of two versions of the library bit by bit (ADR-0699).

Usage (from the repository root)::

    git worktree add /tmp/older <commit>
    python tools/same_results.py --old /tmp/older/src
    python tools/same_results.py --old /tmp/older/src --kernels on --calls 5000
    python tools/same_results.py --old /tmp/older/src --only linalg/ --seed 7

Both versions get the same random arguments, each in a process of its own. Every third
call has a spoiled argument: a zero, a number near the ends of the range, an infinite
or missing number, a number of another type, a row that is too short or something that
is no number. The results are compared with all digits and types, errors with their
type and their message. The first difference of every kind of call is printed. The exit
code is 1 if a result differs, or if only one of the versions returns a result. Another
error for the same wrong argument is counted but does not change the exit code.

``benchmarks/computing_core.py`` compares digests as well. Its cases are larger, but
every one of them is a single point.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import subprocess
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
from fractions import Fraction
from operator import mul
from pathlib import Path
from typing import Any

#: Calls per printed line
BLOCK = 50
#: The start of the text of an error
FAILED = "failed with "
Stream = random.Random
#: From a stream of random numbers to a function and its arguments
Maker = Callable[[Stream], tuple[Callable[..., Any], list[Any]]]


@dataclass(frozen=True)
class Kind:
    """Calls of one function: how they are made, and which share of ``--calls``."""

    make: Maker
    share: float
    spoil: bool


KINDS: dict[str, Kind] = {}


def kind(name: str, share: float = 1.0, *, spoil: bool = True) -> Any:
    """Register a way to make a call."""

    def register(make: Maker) -> Maker:
        KINDS[name] = Kind(make, share, spoil)
        return make

    return register


# -- Results as text -------------------------------------------------------------


def written(value: Any) -> Iterator[str]:
    """Return a result with all digits, types and lengths."""
    if type(value) is float:
        yield value.hex()
    elif isinstance(value, bool | int | str | Fraction | Decimal) or value is None:
        yield f"{type(value).__name__} {value!r}"
    elif isinstance(value, complex):
        yield f"complex {value.real.hex()} {value.imag.hex()}"
    elif isinstance(value, Mapping):
        yield f"{type(value).__name__} {len(value)}"
        for key in value:
            yield repr(key)
            yield from written(value[key])
    elif is_dataclass(value) and not isinstance(value, type):
        yield type(value).__name__
        for entry in fields(value):
            if not callable(getattr(value, entry.name)):
                yield from written(getattr(value, entry.name))
    elif isinstance(value, tuple | list):
        yield f"{type(value).__name__} {len(value)}"
        for item in value:
            yield from written(item)
    elif isinstance(value, Iterable):
        yield type(value).__name__
        for item in value:
            yield from written(item)
    else:
        yield type(value).__name__


def outcome(name: str, call: int, seed: int) -> str:
    """Make one call and return its result or its error as text."""
    made = KINDS[name]
    stream = random.Random(f"{name} {call} {seed}")
    function, arguments = made.make(stream)
    changed = made.spoil and call % 3 == 0
    if changed:
        place = stream.randrange(len(arguments))
        arguments[place] = spoiled(stream, arguments[place])
    try:
        return "\n".join(written(function(*arguments)))
    except Exception as error:
        mistakes = (NameError, ImportError, AttributeError, TypeError)
        if not changed and isinstance(error, mistakes):
            raise  # this program uses the library in a wrong way
        text = str(error)
        if any(part in text for part in _LENGTHS):
            text = "other lengths"
        return f"{FAILED}{type(error).__name__}: {text}"


#: Errors of Python about vectors of another length. Newer versions of the library may
#: have a message of their own there.
_LENGTHS = ("zip() argument", "values to unpack", "must have the same length")


class Marked(float):
    """A float with operations of its own."""

    __slots__ = ()


def spoiled(stream: Stream, value: Any) -> Any:
    """Return the argument with one entry changed, however deep it lies."""
    if isinstance(value, tuple | list) and value and stream.random() < 0.95:
        entries = list(value)
        place = stream.randrange(len(entries))
        if stream.random() < 0.05:
            del entries[place]
        else:
            entries[place] = spoiled(stream, entries[place])
        return type(value)(entries) if stream.random() < 0.9 else entries
    if not isinstance(value, float | int | tuple | list):
        return value
    return stream.choice(
        [
            *(0.0, -0.0, 5e-324, -1e-310, 1e-160, 1e160, -1e200, 1.7e308),
            *(math.inf, -math.inf, math.nan, 0, 3, -(2**70), True, None, "x"),
            *(Fraction(1, 3), Decimal(2), Marked(0.5), 1.0 + 2.0**-52, [], (1.0,)),
        ]
    )


# -- Data ------------------------------------------------------------------------


def number(stream: Stream) -> float:
    """Return a number that may be round, small or large."""
    choice = stream.random()
    if choice < 0.1:
        return float(stream.randint(-3, 3))
    if choice < 0.2:
        return stream.gauss(0.0, 1.0) * 10.0 ** stream.randint(-12, 12)
    return stream.gauss(0.0, 1.0)


def vector(stream: Stream, size: int) -> tuple[float, ...]:
    """Return ``size`` numbers."""
    return tuple(number(stream) for _ in range(size))


def matrix(stream: Stream, rows: int, columns: int) -> tuple[tuple[float, ...], ...]:
    """Return a table of numbers."""
    return tuple(vector(stream, columns) for _ in range(rows))


def normal(stream: Stream, rows: int, columns: int) -> tuple[tuple[float, ...], ...]:
    """Return a table of standard normal numbers."""
    return tuple(
        tuple(stream.gauss(0.0, 1.0) for _ in range(columns)) for _ in range(rows)
    )


def positive(stream: Stream, size: int) -> tuple[tuple[float, ...], ...]:
    """Return a symmetric positive definite matrix."""
    b = normal(stream, size, size)
    return tuple(
        tuple(
            math.fsum(p * q for p, q in zip(b[i], b[j], strict=True))
            + (0.5 if i == j else 0.0)
            for j in range(size)
        )
        for i in range(size)
    )


def triangle(
    stream: Stream, size: int, *, lower: bool
) -> tuple[tuple[float, ...], ...]:
    """Return a triangular matrix without zeros on its diagonal."""
    rows = normal(stream, size, size)
    return tuple(
        tuple(
            abs(v) + 0.1 if i == j else v if (j < i) == lower else 0.0
            for j, v in enumerate(row)
        )
        for i, row in enumerate(rows)
    )


# -- Linear algebra --------------------------------------------------------------


def _dense(name: str, shape: Callable[[Stream, int], list[Any]]) -> None:
    """Register calls of one function for dense matrices."""

    def make(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
        from uncertis.numerics import linalg

        return getattr(linalg, name), shape(stream, stream.randint(1, 7))

    KINDS[f"linalg/{name}"] = Kind(make, 1.0, True)


def _many(name: str, shape: Callable[[Stream, int], Any]) -> None:
    """Register solves with one matrix and many right-hand sides.

    Versions before ADR-0710 solve one after the other.
    """

    def make(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
        from uncertis.numerics import linalg

        one, every = getattr(linalg, name), getattr(linalg, f"{name}_many", None)
        size, count = stream.randint(1, 9), stream.choice((0, 1, 3, 5, 9, 30))

        def run(square: Any, sides: Any) -> Any:
            if every is not None:
                return every(square, sides)
            return tuple(one(square, side) for side in sides)

        return run, [shape(stream, size), matrix(stream, count, size)]

    KINDS[f"linalg/{name}_many"] = Kind(make, 1.0, True)


_dense("add", lambda s, n: [matrix(s, 3, n), matrix(s, 3, n)])
_dense("dot", lambda s, n: [vector(s, n), vector(s, n)])
_dense("matvec", lambda s, n: [matrix(s, s.randint(1, 6), n), vector(s, n)])
_dense("matmul", lambda s, n: [matrix(s, 3, n), matrix(s, n, s.randint(1, 6))])
_dense("cholesky", lambda s, n: [positive(s, n)])
_dense("solve_lower", lambda s, n: [triangle(s, n, lower=True), vector(s, n)])
_dense("solve_upper", lambda s, n: [triangle(s, n, lower=False), vector(s, n)])
_dense("cholesky_solve", lambda s, n: [triangle(s, n, lower=True), vector(s, n)])
_dense("inverse_spd", lambda s, n: [positive(s, n)])
_dense("lu_solve", lambda s, n: [matrix(s, n, n), vector(s, n)])
_many("solve_lower", lambda s, n: triangle(s, n, lower=True))
_many("solve_upper", lambda s, n: triangle(s, n, lower=False))
_many("cholesky_solve", lambda s, n: triangle(s, n, lower=True))
_many("lu_solve", lambda s, n: matrix(s, n, n))
_dense("determinant", lambda s, n: [matrix(s, n, n)])
_dense("sandwich", lambda s, n: [matrix(s, s.randint(1, 6), n), positive(s, n)])
_dense("symmetric_eigen", lambda s, n: [positive(s, n)])
_dense("householder_qr", lambda s, n: [normal(s, n + s.randint(0, 3), n)])
_dense("singular_value_decomposition", lambda s, n: [normal(s, s.randint(1, 7), n)])


def _sparse(stream: Stream, *, kind_of: str) -> tuple[Any, tuple[float, ...]]:
    """Return a sparse matrix and a vector of its length."""
    from uncertis.numerics.linalg.sparse import from_triplets

    size = stream.randint(1, 25)
    entries: list[tuple[int, int, float]] = []
    for row in range(size):
        for column in stream.sample(range(size), min(size, stream.randint(0, 4))):
            value = number(stream)
            if kind_of == "any":
                entries.append((row, column, value))
            elif row != column:
                entries += [(row, column, value), (column, row, value)]
    if kind_of != "any":
        total = [0.5] * size
        for row, _, value in entries:
            total[row] += abs(value)
        half = size // 2 if kind_of == "both signs" else size
        entries += [(i, i, total[i] if i < half else -total[i]) for i in range(size)]
    return from_triplets((size, size), entries), vector(stream, size)


@kind("sparse/products")
def _products(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Multiply a sparse matrix and its transpose with a vector."""
    a, x = _sparse(stream, kind_of="any")
    return (lambda x: (a.matvec(x), a.rmatvec(x), a.to_csc().matvec(x))), [x]


@kind("sparse/factor", 0.3)
def _factor(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Order, factor and solve."""
    from uncertis.numerics.linalg import sparse_factorization as f

    a, x = _sparse(stream, kind_of="positive")
    return (
        lambda x: (f.reverse_cuthill_mckee(a), (c := f.sparse_cholesky(a)), c.solve(x))
    ), [x]


@kind("sparse/two_signs", 0.3)
def _two_signs(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Factor a matrix with a positive and a negative block."""
    from uncertis.numerics.linalg import sparse_factorization as f

    a, x = _sparse(stream, kind_of="both signs")
    half = a.shape[0] // 2
    return (lambda x: ((c := f.sparse_ldl_quasidefinite(a, half)), c.solve(x))), [x]


# -- Transforms ------------------------------------------------------------------


@kind("transforms/complex", 0.5)
def _transform(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Transform complex numbers there and back."""
    from uncertis.numerics.transforms import fft, ifft

    size = stream.randint(1, 80)
    signal = [complex(number(stream), number(stream)) for _ in range(size)]
    return (lambda x: (fft(x), ifft(x))), [signal]


@kind("transforms/real", 0.5)
def _real(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Transform real numbers there and back, and convolve them."""
    from uncertis.numerics.transforms import convolve, irfft, rfft

    size = stream.randint(1, 80)
    way = stream.choice(("fft", "direct", "auto"))

    def call(x: Any, y: Any) -> Any:
        return irfft(rfft(x), len(x)), convolve(x, y, method=way)

    return call, [vector(stream, size), vector(stream, stream.randint(1, 30))]


# -- Formulas and their derivatives ----------------------------------------------


def _formula(stream: Stream, variables: int) -> Callable[[Any], Any]:
    """Return a random function that all kinds of numbers can go through."""
    from uncertis.numerics import admath

    names = ("exp", "log", "sin", "cos", "sqrt", "tanh", "log1p", "expm1", "atan")
    steps = [
        (
            stream.randrange(9),
            stream.randrange(100),
            stream.randrange(100),
            stream.choice(names),
            round(stream.gauss(0.0, 2.0), 2),
        )
        for _ in range(stream.randint(3, 25))
    ]

    def function(x: Any) -> Any:
        found = [x[k] for k in range(variables)]
        for what, first, second, name, factor in steps:
            a, b = found[first % len(found)], found[second % len(found)]
            if what == 0:
                new = a + b
            elif what == 1:
                new = a - factor * b
            elif what in (2, 3):
                new = a * b
            elif what == 4:
                new = a / (1.0 + b * b)
            elif what == 5:
                new = factor - a**2
            elif what == 6:
                new = a / b
            else:
                new = getattr(admath, name)(a * 0.3)
            found.append(new)
        return found[-1] + found[len(found) // 2]

    return function


@kind("autodiff/recorded", 0.2)
def _recorded(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Evaluate a recorded function often enough to be translated."""
    from uncertis.numerics.autodiff.graph import trace_program

    size = stream.randint(1, 4)
    formula = _formula(stream, size)

    def answer(one: Any, point: Any) -> Any:
        try:
            return one.evaluate(point)
        except (ArithmeticError, ValueError, TypeError) as error:
            return f"{type(error).__name__}: {error}"

    def run(points: Any) -> Any:
        program = trace_program(formula, size)
        slope = program.jacobian()
        return [(answer(program, x), answer(slope, x)) for x in points]

    return run, [[vector(stream, size) for _ in range(40)]]


@kind("autodiff/forward", 0.5)
def _forward(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Form a gradient and a Hessian by numbers with derivatives."""
    from uncertis.numerics.autodiff import forward

    size = stream.randint(1, 4)
    f = _formula(stream, size)
    return (lambda x: (forward.gradient(f, x), forward.hessian(f, x))), [
        vector(stream, size)
    ]


@kind("autodiff/taylor", 0.02)
def _taylor(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Follow a system of three equations by the method of Taylor."""
    from uncertis.numerics import admath
    from uncertis.numerics.ode.taylor_series import TaylorFlow

    a, b, c = (round(stream.uniform(-1.0, 1.0), 3) for _ in range(3))

    def rates(t: Any, y: Any) -> tuple[Any, ...]:
        return (
            y[1] + a * admath.sin(t),
            -y[0] + b * y[2] / (1 + y[0] * y[0]),
            c - 0.1 * y[2] * admath.exp(-y[1] * y[1]),
        )

    flow = TaylorFlow(rates, 3)
    return (lambda y: flow.integrate(y, 1.5)), [normal(stream, 1, 3)[0]]


# -- Proofs ----------------------------------------------------------------------


@kind("verified/system", 0.1)
def _enclosure(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Enclose the solution of a linear system."""
    from uncertis.numerics.verified.matrix import verified_solve

    size = stream.randint(1, 5)
    return (lambda a, b: [(v.lo, v.hi) for v in verified_solve(a, b)]), [
        matrix(stream, size, size),
        vector(stream, size),
    ]


@kind("verified/boxes", 0.2)
def _boxes(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Evaluate a recorded function on boxes."""
    from uncertis.numerics.autodiff.graph import trace_program
    from uncertis.numerics.verified.interval import Interval

    size = stream.randint(1, 3)
    formula = _formula(stream, size)

    def call(ends: Any) -> Any:
        program, found = trace_program(formula, size), []
        for lo, width in ends:
            box = [Interval(lo, lo + abs(width))] * size
            try:
                found.append([(v.lo, v.hi) for v in program.evaluate(box)])
            except (ArithmeticError, ValueError) as error:
                found.append(f"{type(error).__name__}: {error}")
        return found

    return call, [normal(stream, 20, 2)]


# -- Equations, filters, statistics ----------------------------------------------


@kind("ode/event", 0.5)
def _event(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Follow a linear system until a combination of its states is zero."""
    from uncertis.numerics.ode.fixed_step import integrate_to_event

    size = stream.choice((1, 2, 2, 3, 4, 6, 17))
    rates = normal(stream, size, size)
    drift = normal(stream, 1, size)[0]
    form = stream.choice((tuple, list))
    options = {
        "method": stream.choice(("euler", "heun", "rk4")),
        "location": stream.choice(("step", "linear", "hermite")),
        "event_samples": stream.choice((0, 1, 3, 3, 9)),
        "record": stream.random() < 0.3,
        "max_steps": 200,
    }

    def slope(t: float, y: Any) -> Any:
        sums = (sum(map(mul, row, y)) for row in rates)
        return form(a * 0.2 + b + 0.1 * t for a, b in zip(sums, drift, strict=True))

    def run(start: Any, step: Any, weights: Any, level: Any, begin: Any) -> Any:
        def height(t: float, y: Any) -> Any:
            triples = zip(weights, start, y, strict=False)
            value = level + sum(w * (b - a) for w, a, b in triples)
            # Before ADR-0699 squares of larger values raised an OverflowError.
            return max(-1e150, min(value, 1e150)) if value == value else value

        return integrate_to_event(
            slope, start, height, step=step, start=begin, **options
        )

    return run, [
        normal(stream, 1, size)[0],
        stream.choice((0.01, 0.05, 0.3)),
        normal(stream, 1, size)[0],
        abs(stream.gauss(0.0, 0.5)) + 0.02,
        stream.choice((0.0, 0, 2.5)),
    ]


@kind("filters/ensemble", 0.1)
def _ensemble(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Update an ensemble in two ways."""
    from uncertis.inverse.assimilation.enkf import Ensemble, ensemble_analysis
    from uncertis.inverse.assimilation.square_root import etkf_analysis

    states, seen = stream.randint(2, 5), stream.randint(1, 2)

    def run(members: Any, readings: Any, noise: Any) -> Any:
        ensemble = Ensemble(members)

        def look(x: Any) -> tuple[float, ...]:
            return tuple(x[:seen])

        found = (
            ensemble_analysis(ensemble, readings, look, noise, seed=1),
            etkf_analysis(ensemble, readings, look, noise, transforms=True),
        )
        for update in found:  # refused by the library itself since ADR-0699
            for member in update.ensemble.members:
                if not all(map(math.isfinite, member)):
                    raise OverflowError("an infinite member")
        return found

    return run, [
        normal(stream, stream.randint(3, 9), states),
        vector(stream, seen),
        positive(stream, seen),
    ]


@kind("filters/state_space", 0.05)
def _state_space(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Filter the same readings in two ways."""
    from uncertis.inverse.filtering.kalman import kalman_filter
    from uncertis.inverse.filtering.particle import bootstrap_particle_filter
    from uncertis.inverse.filtering.state_space import LinearGaussianStateSpace

    size = stream.randint(1, 3)

    def run(transition: Any, noise: Any, gain: Any, readings: Any) -> Any:
        model = LinearGaussianStateSpace(
            transition, noise, (gain,), ((0.3,),), (0.0,) * size, noise
        )
        return (
            kalman_filter(model, readings),
            bootstrap_particle_filter(model, readings, particles=30, seed=2),
        )

    return run, [
        normal(stream, size, size),
        positive(stream, size),
        normal(stream, 1, size)[0],
        normal(stream, 6, 1),
    ]


@kind("stats/laws")
def _laws(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Ask a law for densities and probabilities."""
    from uncertis.stats import distributions as d

    name = stream.choice(
        ("Normal", "GeneralizedExtremeValue", "Exponential", "Gamma", "LogNormal")
    )
    many = {"Exponential": 1, "GeneralizedExtremeValue": 3}.get(name, 2)

    def run(parameters: Any, points: Any) -> Any:
        law = getattr(d, name)(*parameters)
        return [(law.log_pdf(x), law.cdf(x)) for x in points]

    parameters = tuple(abs(stream.gauss(0.0, 1.0)) + 0.05 for _ in range(many))
    return run, [parameters, vector(stream, 5)]


@kind("stats/samples")
def _samples(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Check a sample as every function does."""
    from uncertis.core.validation import coerce_finite_sample
    from uncertis.numerics.linalg import as_vector

    def run(x: Any) -> Any:
        return coerce_finite_sample(x), as_vector(x, name="x")

    return run, [stream.choice((tuple, list))(vector(stream, stream.randint(1, 12)))]


@kind("stats/gaps", 0.05, spoil=False)
def _gaps(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Fit a normal model to a table with gaps."""
    from uncertis.stats.inference.multivariate.missing import (
        fit_incomplete_multivariate_normal,
    )

    rows = [
        [v if stream.random() > 0.2 else math.nan for v in row]
        for row in normal(stream, stream.randint(8, 30), stream.randint(1, 3))
    ]
    rows = [row for row in rows if any(v == v for v in row)]
    return (lambda x: fit_incomplete_multivariate_normal(x, tolerance=1e-7)), [rows]


@kind("stats/maxima", 0.03)
def _maxima(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Fit an extreme-value law."""
    from uncertis.engineering.risk.hazard.extremes import fit_gev
    from uncertis.stats.distributions import GeneralizedExtremeValue

    law = GeneralizedExtremeValue(1.0, 2.0, stream.uniform(-0.3, 0.3))
    data = law.sample(stream.randint(15, 50), seed=stream.randrange(10**6))
    return fit_gev, [tuple(data)]


@kind("processes/chain", 0.1)
def _chain(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Follow a Markov chain, and draw a random field."""
    from uncertis.stats.processes.ctmc import ContinuousTimeMarkovChain
    from uncertis.stats.processes.random_fields import CovarianceKernel, karhunen_loeve

    size = stream.randint(2, 5)
    rates = [[abs(v) for v in row] for row in normal(stream, size, size)]
    for i, row in enumerate(rates):
        row[i] = 0.0
        row[i] = -math.fsum(row)

    def run(q: Any, times: Any, places: Any) -> Any:
        chain = ContinuousTimeMarkovChain(tuple(range(size)), q)
        start = (1.0,) + (0.0,) * (size - 1)
        field = karhunen_loeve(CovarianceKernel("matern32", 1.0, 0.3), places)
        return [chain.transient(start, t) for t in times], field.sample(3, seed=1)

    return run, [rates, (0.5, 30.0), tuple(k / 7 for k in range(8))]


@kind("models/surrogate", 0.03)
def _surrogate(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Fit a Gaussian process and ask it."""
    from uncertis.uq.surrogates.gaussian_process import fit_gaussian_process

    many, inputs = stream.randint(3, 10), stream.randint(1, 2)

    def run(points: Any, values: Any, places: Any) -> Any:
        found = fit_gaussian_process(points, values, restarts=1, seed=1)
        return found.log_parameters, [found.predict(p) for p in places]

    return run, [
        normal(stream, many, inputs),
        normal(stream, 1, many)[0],
        normal(stream, 3, inputs),
    ]


@kind("models/population", 0.1)
def _population(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Follow the predictions at many points while readings are added."""
    from uncertis.engineering.reliability.population_posterior import (
        GaussianProcessPopulationPosterior,
    )
    from uncertis.uq.surrogates.gaussian_process import KERNELS, fit_gaussian_process

    many, inputs = stream.randint(3, 8), stream.randint(1, 3)
    points = normal(stream, many, inputs)
    process = fit_gaussian_process(
        points,
        normal(stream, 1, many)[0],
        kernel=stream.choice(KERNELS),
        optimize=False,
        initial_log_parameters=(0.0,) * (inputs + 1),
    )

    def run(population: Any, place: Any, value: Any, more: Any) -> Any:
        found = GaussianProcessPopulationPosterior(process, population)
        found.add_training(place, value)
        found.replace_population(more, reuse=True)
        return found.v, found.mu, found.var, found.lower, found.z

    population = normal(stream, 6, inputs)
    return run, [
        population,
        normal(stream, 1, inputs)[0],
        stream.gauss(0.0, 1.0),
        (*population[:3], *normal(stream, 3, inputs)),
    ]


@kind("models/processes", 0.1)
def _processes(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Condition other models that rest on the covariances of a Gaussian process."""
    from uncertis.uq.surrogates import gp_bayes, stochastic_kriging
    from uncertis.uq.surrogates.gaussian_process import KERNELS, fit_gaussian_process
    from uncertis.uq.validation.koh_emulator import KOHEmulatorCalibration

    many, kernel = stream.randint(4, 9), stream.choice(KERNELS)
    which = stream.randrange(4)
    scales = tuple(math.exp(stream.gauss(0.0, 0.7)) for _ in range(3))

    def run(runs: Any, values: Any, field: Any, places: Any, phi: Any) -> Any:
        if which == 0:
            triples = [tuple(v + 0.1 * k * k for k in range(3)) for v in values]
            model = stochastic_kriging.fit_stochastic_kriging(
                runs, triples, kernel=kernel, signal_variance=1.3, length_scales=scales
            )
            return [model.predict_with_variance((*p, 0.5)) for p in places]
        if which == 1:
            sampled = gp_bayes.fit_bayesian_gp(
                runs, values, kernel=kernel, draws=2, warmup=1, seed=1
            )
            classes = [int(v > 0.0) for v in values]
            sorted_out = gp_bayes.fit_laplace_gp_classifier(
                runs, classes, kernel=kernel, signal_variance=2.0, length_scales=scales
            )
            asked = [(*p, 0.5) for p in places]
            return [(sampled.predict(p), sorted_out.predict_proba(p)) for p in asked]
        emulator = fit_gaussian_process(
            runs, values, optimize=False, initial_log_parameters=(0.1, 0.2, -0.3, 0.4)
        )
        if which == 3:
            return gp_bayes.gp_predictive_moments(emulator, [(*p, 0.5) for p in places])
        problem = KOHEmulatorCalibration(
            [r[:2] for r in runs],
            [r[2:] for r in runs],
            values,
            places,
            field,
            theta_bounds=((-9.0, 9.0),),
            noise_sd=0.1,
            emulator=emulator,
            discrepancy_kernel=kernel,
        )
        return problem.log_posterior(phi), problem.joint_covariance(phi)

    return run, [
        normal(stream, many, 3),
        normal(stream, 1, many)[0],
        normal(stream, 1, 4)[0],
        normal(stream, 4, 2),
        normal(stream, 1, 4)[0],
    ]


@kind("optimize/fits", 0.5)
def _fits(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Fit a curve, also one with a parameter that has no effect or no value."""
    from uncertis.numerics import admath
    from uncertis.numerics.optimize import least_squares

    places = [stream.uniform(-2.0, 2.0) for _ in range(stream.randint(1, 12))]
    form, scale = stream.randrange(8), 10.0 ** stream.uniform(-6.0, 6.0)
    repeated = stream.random() < 0.5

    def value(p: Any, t: float) -> Any:
        curves: tuple[Callable[[], Any], ...] = (
            lambda: admath.exp(p[0] * t) * p[1],
            lambda: p[0] + p[1] * t,
            lambda: p[0] * p[1] * t,  # Only the product has an effect.
            lambda: admath.sqrt(p[0]) + p[1] * t,  # The domain ends at zero.
            lambda: p[0] / (1.0 + p[1] * t),
            lambda: abs(p[0] - 0.3) + p[1],
            lambda: admath.sin(p[0] * t + p[1]),
            lambda: p[1] - t if p[1] > 0.2 else p[1] * t,
        )
        return curves[form]()

    def run(begin: Any, seen: Any, limit: Any) -> Any:
        def residual(p: Any) -> Any:
            pairs = zip(places, seen, strict=True)
            return [scale * (value(p, t) - y) for t, y in pairs]

        function = _repeated(residual, 2) if repeated else residual
        return least_squares(function, begin, max_iterations=limit)

    start = tuple(stream.gauss(0.5, 1.0) for _ in range(2))
    return run, [start, vector(stream, len(places)), stream.choice((1, 3, 1000))]


def _repeated(function: Callable[[Any], Any], size: int) -> Callable[[Any], Any]:
    """Return a record of a function, or the function in a version without records."""
    try:
        from uncertis.numerics import recorded
    except ImportError:  # before ADR-0715
        return function
    return recorded(function, size)


@kind("stats/resamples", 0.1)
def _resamples(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Draw samples again, or give them other labels."""
    from uncertis.stats.descriptive import distance_correlation, mean, median
    from uncertis.stats.inference import bootstrap_confidence_interval, permutation_test
    from uncertis.uq.validation import energy_distance_test, mmd_test

    seed, method = stream.randrange(10**6), stream.choice(("percentile", "bca"))
    statistic = stream.choice((mean, median, max))
    many: dict[str, Any] = {"permutations": 40, "seed": seed}
    which = stream.randrange(5)

    def run(first: Any, second: Any) -> Any:
        if which == 0:
            return bootstrap_confidence_interval(
                statistic, first, method=method, replicates=60, seed=seed
            )
        tests = (permutation_test, distance_correlation, energy_distance_test, mmd_test)
        return tests[which - 1](first, second, **many)

    size = stream.randint(3, 40)
    other = size if which == 2 else stream.randint(3, 40)
    return run, [vector(stream, size), vector(stream, other)]


@kind("studies/points", 0.1, spoil=False)
def _points(stream: Stream) -> tuple[Callable[..., Any], list[Any]]:
    """Run a model at random points, and ask which input matters."""
    from uncertis.stats.distributions import Exponential, LogNormal, Normal, Uniform
    from uncertis.uq import QuantityOfInterest
    from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
    from uncertis.uq.propagation import propagate
    from uncertis.uq.sensitivity import sobol_analysis_all

    laws = (Normal(1.0, 2.0), Uniform(-1.0, 3.0), LogNormal(0.2, 0.5), Exponential(2.0))
    size, seed = stream.randint(1, 4), stream.randrange(10**6)
    names = tuple("abcd"[:size])
    inputs = JointInput(tuple(RandomInput(n, stream.choice(laws)) for n in names))
    function, repeated = _formula(stream, size), stream.random() < 0.5
    design = stream.choice(("mc", "lhs", "sobol"))

    def run(count: Any) -> Any:
        model = ProbabilisticModel(
            inputs,
            lambda p: {"y": function([p[n] for n in names])},
            (QuantityOfInterest("y", "y"),),
        )
        if repeated and hasattr(model, "recorded"):  # since ADR-0721
            model = model.recorded()
        found = propagate(model, count, seed=seed, design=design)
        return found.outputs, sobol_analysis_all(model, 16, seed=seed).results

    return run, [stream.randint(2, 80)]


# -- The two processes -----------------------------------------------------------


def counts(only: str, calls: int) -> Iterator[tuple[str, int]]:
    """Return the kinds of calls with the number of calls of each."""
    for name, made in KINDS.items():
        if only in name:
            yield name, max(1, round(calls * made.share))


def work(only: str, calls: int, seed: int) -> None:
    """Make all calls and print a mark for each: a sign for errors and a digest."""
    warnings.simplefilter("ignore")
    for name, many in counts(only, calls):
        for first in range(0, many, BLOCK):
            marks = []
            for call in range(first, min(first + BLOCK, many)):
                text = outcome(name, call, seed)
                sign = "!" if text.startswith(FAILED) else "="
                marks.append(sign + hashlib.sha256(text.encode()).hexdigest()[:16])
            print(name, *marks, flush=True)


def start(source: Path, mode: str, arguments: list[str]) -> list[str]:
    """Run this program for one version of the library and return what it prints."""
    environment = {
        **os.environ,
        "PYTHONPATH": str(source.resolve()),
        "PYTHONHASHSEED": "0",
        "UNCERTIS_KERNELS": mode,
    }
    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *arguments],
        env=environment,
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    return done.stdout.splitlines() if done.returncode == 0 else []


def both(options: argparse.Namespace, *arguments: str) -> list[list[str]]:
    """Run both versions side by side."""
    versions = ((options.old, "off"), (options.new, options.kernels))
    given = [*arguments, "--seed", str(options.seed)]
    with ThreadPoolExecutor(2) as pool:
        return list(pool.map(lambda version: start(*version, given), versions))


def difference(options: argparse.Namespace, name: str, call: int) -> str:
    """Make one call again and describe the first place at which the results differ."""
    old, new = both(options, "--show", name, str(call))
    size = min(len(old), len(new))
    place = next((k for k in range(size) if old[k] != new[k]), size)
    texts = (" ".join(lines[place : place + 2])[:300] for lines in (old, new))
    return "{}, call {}, line {}:\n  old {}\n  new {}".format(name, call, place, *texts)


def compare(options: argparse.Namespace) -> int:
    """Make all calls with both versions and print what differs."""
    printed = both(
        options, "--work", "--only", options.only, "--calls", str(options.calls)
    )
    marks: list[dict[str, list[str]]] = [{}, {}]
    for lines, found in zip(printed, marks, strict=True):
        for line in lines:
            name, *more = line.split()
            found.setdefault(name, []).extend(more)
    expected = dict(counts(options.only, options.calls))
    if any({k: len(v) for k, v in found.items()} != expected for found in marks):
        print("one of the versions did not finish")
        return 2
    total = [0, 0, 0, 0]
    line = "{:34}{:>9}{:>9}{:>14}{:>15}"
    print(line.format("", "calls", "errors", "other errors", "other results"))
    examples = []
    for name, old in marks[0].items():
        pairs = list(zip(old, marks[1][name], strict=True))
        errors = [k for k, (a, b) in enumerate(pairs) if a[0] == b[0] == "!"]
        other_errors = [k for k in errors if pairs[k][0] != pairs[k][1]]
        others = [k for k, (a, b) in enumerate(pairs) if a != b and "=" in a[0] + b[0]]
        row = [len(pairs), len(errors), len(other_errors), len(others)]
        total = [a + b for a, b in zip(total, row, strict=True)]
        print(line.format(name, *row))
        examples += [(name, calls[0]) for calls in (other_errors, others) if calls]
    print(line.format("all", *total))
    for name, call in examples:
        print(difference(options, name, call))
    return int(total[3] > 0)


def main(arguments: list[str] | None = None) -> int:
    """Read the options and do what they ask for."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    here = Path(__file__).resolve().parents[1] / "src"
    parser.add_argument("--old", type=Path, help="folder src of the older version")
    parser.add_argument(
        "--new", type=Path, default=here, help="folder src of the newer"
    )
    parser.add_argument("--kernels", choices=("off", "on"), default="off")
    parser.add_argument("--only", default="", help="kinds of calls with this text")
    parser.add_argument(
        "--calls", type=int, default=1000, help="calls of the fast kinds"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--work", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--show", nargs=2, help=argparse.SUPPRESS)
    options = parser.parse_args(arguments)
    if options.show:
        warnings.simplefilter("ignore")
        print(outcome(options.show[0], int(options.show[1]), options.seed))
        return 0
    if options.work:
        work(options.only, options.calls, options.seed)
        return 0
    if options.old is None:
        parser.error("--old is needed")
    return compare(options)


if __name__ == "__main__":
    raise SystemExit(main())
