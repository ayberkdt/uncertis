"""Times and bit-for-bit digests of the computing core (ADR-0699).

Usage (from the repository root)::

    python benchmarks/computing_core.py --out new.json
    python benchmarks/computing_core.py --against old.json
    python benchmarks/computing_core.py --only dense/ --repeats 9
    PYTHONPATH=/path/to/older/src python benchmarks/computing_core.py --out old.json

Every case prepares its data once and then repeats one call. The time is the
smallest of ``--repeats`` rounds, divided by the calls of a round; the median is
stored next to it. The smallest time is the least disturbed one, but it hides
work that happens now and then only, such as garbage collection.

The digest is the SHA-256 of all numbers of the result, written in hexadecimal
notation. Two versions with the same digest returned the same bits. A digest
belongs to one Python version and one mathematical library: ``sum`` of floats
is compensated from Python 3.12 on, and ``exp`` or ``log`` may differ in the
last place between libraries. ``--against`` therefore says which cases agree and
compares only files of the same Python version.

Nothing here is part of ``benchmarks/run.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

SCHEMA = "computing_core/1"
Case = Callable[[], Callable[[], Any]]
CASES: dict[str, Case] = {}


def case(name: str) -> Callable[[Case], Case]:
    """Register a function that prepares data and returns the call to time."""

    def register(prepare: Case) -> Case:
        CASES[name] = prepare
        return prepare

    return register


def numbers(value: Any) -> Iterator[str]:
    """Return all numbers of a nested result in a fixed order."""
    if isinstance(value, float):
        yield value.hex()
    elif isinstance(value, bool | int | str) or value is None:
        yield repr(value)
    elif isinstance(value, complex):
        yield value.real.hex()
        yield value.imag.hex()
    elif isinstance(value, Mapping):
        for key in value:
            yield repr(key)
            yield from numbers(value[key])
    elif is_dataclass(value) and not isinstance(value, type):
        for entry in fields(value):
            if not callable(getattr(value, entry.name)):
                yield from numbers(getattr(value, entry.name))
    elif isinstance(value, Iterable):
        for item in value:
            yield from numbers(item)
    else:
        raise TypeError(f"a result holds a {type(value).__name__}, which has no digits")


def digest(value: Any) -> str:
    """Return the first 16 digits of the SHA-256 of a result."""
    text = "\n".join(numbers(value)).encode()
    return hashlib.sha256(text).hexdigest()[:16]


# -- Data -------------------------------------------------------------------------


def vector(n: int, seed: int = 1) -> tuple[float, ...]:
    """Return ``n`` standard normal numbers."""
    stream = random.Random(seed)
    return tuple(stream.gauss(0.0, 1.0) for _ in range(n))


def matrix(rows: int, columns: int, seed: int = 2) -> tuple[tuple[float, ...], ...]:
    """Return a matrix of standard normal numbers."""
    stream = random.Random(seed)
    return tuple(
        tuple(stream.gauss(0.0, 1.0) for _ in range(columns)) for _ in range(rows)
    )


def positive(n: int, seed: int = 3) -> tuple[tuple[float, ...], ...]:
    """Return a symmetric positive definite matrix."""
    b = matrix(n, n, seed)
    return tuple(
        tuple(
            math.fsum(p * q for p, q in zip(b[i], b[j], strict=True))
            + (1.0 if i == j else 0.0)
            for j in range(n)
        )
        for i in range(n)
    )


# -- Dense linear algebra ----------------------------------------------------------


def _dense_case(size: int, function: str, *data: Callable[[int], Any]) -> Case:
    """Return the preparation of one kernel on data of one size."""
    from uncertis.numerics.linalg import dense, qr, svd

    def prepare() -> Callable[[], Any]:
        for module in (dense, qr, svd):
            if hasattr(module, function):
                kernel = getattr(module, function)
                break
        arguments = [make(size) for make in data]
        return lambda: kernel(*arguments)

    return prepare


def _dense_cases() -> None:
    """Register the dense kernels at the sizes at which the library uses them."""
    from uncertis.numerics.linalg import dense

    def rows(size: int) -> Any:
        return matrix(size, size)

    def other(size: int) -> Any:
        return vector(size, 9)

    def factor(size: int) -> Any:
        return dense.cholesky(positive(size))

    def flipped(size: int) -> Any:
        return dense.transpose(factor(size))

    kernels: dict[str, tuple[int, tuple[Callable[[int], Any], ...]]] = {
        "dot": (60, (vector, other)),
        "matvec": (60, (rows, vector)),
        "matmul": (60, (rows, rows)),
        "cholesky": (60, (positive,)),
        "solve_lower": (60, (factor, vector)),
        "solve_upper": (60, (flipped, vector)),
        "cholesky_solve": (60, (factor, vector)),
        "inverse_spd": (60, (positive,)),
        "lu_solve": (60, (rows, vector)),
        "determinant": (60, (rows,)),
        "sandwich": (60, (rows, positive)),
        "symmetric_eigen": (30, (positive,)),
        "householder_qr": (30, (rows,)),
        "singular_value_decomposition": (30, (rows,)),
    }
    for name, (largest, data) in kernels.items():
        for size in (3, 6, 12, 30, 60):
            if size <= largest:
                short = "svd" if name.startswith("singular") else name
                CASES[f"dense/{short}/{size}"] = _dense_case(size, name, *data)


# -- Differential equations --------------------------------------------------------


@case("ode/event")
def _event() -> Callable[[], Any]:
    """Prepare a fall with quadratic drag until the ground."""
    from uncertis.numerics.ode.fixed_step import integrate_to_event

    def rhs(t: float, y: Any) -> tuple[float, ...]:
        speed = math.hypot(y[2], y[3])
        return (y[2], y[3], -0.01 * speed * y[2], -9.81 - 0.01 * speed * y[3])

    start = (0.0, 100.0, 30.0, 20.0)
    return lambda: integrate_to_event(rhs, start, lambda t, y: y[1], step=0.01)


def _three_bodies(t: Any, y: Any) -> tuple[Any, ...]:
    """Return the rates of the circular restricted three-body problem."""
    from uncertis.numerics import admath

    mu = 0.01215
    x, z, vx, vz = y
    first = 1 / admath.sqrt((x + mu) ** 2 + z**2) ** 3
    second = 1 / admath.sqrt((x - 1 + mu) ** 2 + z**2) ** 3
    return (
        vx,
        vz,
        2 * vz + x - (1 - mu) * (x + mu) * first - mu * (x - 1 + mu) * second,
        -2 * vx + z - (1 - mu) * z * first - mu * z * second,
    )


@case("ode/taylor")
def _taylor() -> Callable[[], Any]:
    """Prepare a transfer orbit near the Moon by the Taylor method."""
    from uncertis.numerics.ode.taylor_series import TaylorFlow

    flow = TaylorFlow(_three_bodies, 4)
    start = (0.8369, 0.0, 0.0, -0.0559)
    return lambda: flow.integrate(start, 2.7)


@case("ode/stiff")
def _stiff() -> Callable[[], Any]:
    """Prepare the chemical reaction of Robertson."""
    from uncertis.numerics.ode.stiff import integrate_stiff

    def rhs(t: Any, y: Any) -> tuple[Any, ...]:
        slow, fast, square = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
        return (fast - slow, slow - fast - square, square)

    return lambda: integrate_stiff(rhs, (1.0, 0.0, 0.0), (0.0, 1e4)).states


# -- Derivatives -------------------------------------------------------------------


def _valley(x: Any) -> Any:
    """Return a coupled function of several variables."""
    from uncertis.numerics import admath

    total = 0.0
    for a, b in zip(x[:-1], x[1:], strict=True):
        total = total + 100 * (b - a * a) ** 2 + (1 - a) ** 2
        total = total + admath.log(1 + admath.exp(a * b)) * admath.sin(a)
    return total


@case("autodiff/reverse_gradient")
def _reverse() -> Callable[[], Any]:
    """Prepare a gradient on the tape."""
    from uncertis.numerics.autodiff.reverse import reverse_gradient

    point = vector(12)
    return lambda: reverse_gradient(_valley, point)


@case("autodiff/forward_hessian")
def _forward() -> Callable[[], Any]:
    """Prepare a Hessian by dual numbers."""
    from uncertis.numerics.autodiff.forward import hessian

    point = vector(5)
    return lambda: hessian(_valley, point)


@case("autodiff/recorded_value")
def _recorded() -> Callable[[], Any]:
    """Prepare the evaluation of a recorded program."""
    from uncertis.numerics.autodiff.graph import trace_program

    program, point = trace_program(_valley, 12), vector(12)
    return lambda: [program.evaluate(point) for _ in range(20)]


@case("autodiff/recorded_hessian")
def _recorded_hessian() -> Callable[[], Any]:
    """Prepare the evaluation of a recorded Hessian."""
    from uncertis.numerics.autodiff.graph import trace_program

    program, point = trace_program(_valley, 8).hessian(), vector(8)
    return lambda: [program.evaluate(point) for _ in range(20)]


# -- Verified results --------------------------------------------------------------


@case("verified/solve")
def _verified_solve() -> Callable[[], Any]:
    """Prepare an enclosure of the solution of a linear system."""
    from uncertis.numerics.verified.matrix import verified_solve

    a, b = matrix(12, 12), vector(12)
    return lambda: [(v.lo, v.hi) for v in verified_solve(a, b)]


@case("verified/flow")
def _verified_flow() -> Callable[[], Any]:
    """Prepare an enclosure of a pendulum."""
    from uncertis.numerics import admath
    from uncertis.numerics.verified.ode import verified_flow

    def rhs(t: Any, y: Any) -> tuple[Any, ...]:
        return (y[1], -admath.sin(y[0]))

    def run() -> Any:
        final = verified_flow(rhs, (1.0, 0.0), 1.0).final
        return [(v.lo, v.hi) for v in final.errors]

    return run


# -- Statistics --------------------------------------------------------------------


@case("stats/gev_log_pdf")
def _gev() -> Callable[[], Any]:
    """Prepare log densities of an extreme-value law."""
    from uncertis.stats.distributions import GeneralizedExtremeValue

    law = GeneralizedExtremeValue(1.0, 2.0, 0.1)
    points = [0.1 * k for k in range(200)]
    return lambda: [law.log_pdf(x) for x in points]


@case("stats/normal_log_pdf")
def _normal() -> Callable[[], Any]:
    """Prepare log densities of a normal law."""
    from uncertis.stats.distributions import Normal

    law, points = Normal(1.0, 2.0), [0.1 * k for k in range(200)]
    return lambda: [law.log_pdf(x) for x in points]


@case("stats/logistic_regression")
def _glm() -> Callable[[], Any]:
    """Prepare a logistic regression with 200 records."""
    from uncertis.stats.inference.regression.glm import fit_glm

    rows = [(1.0, *row) for row in matrix(200, 3)]
    stream = random.Random(5)
    response = [
        float(stream.random() < 1 / (1 + math.exp(-0.3 - row[1] + 0.5 * row[2])))
        for row in rows
    ]
    return lambda: fit_glm(rows, response, family="binomial").coefficients


@case("stats/missing_values")
def _missing() -> Callable[[], Any]:
    """Prepare a normal model for a table with gaps."""
    from uncertis.stats.inference.multivariate.missing import (
        fit_incomplete_multivariate_normal,
    )

    stream = random.Random(6)
    rows = [
        [v if stream.random() > 0.15 else math.nan for v in row]
        for row in matrix(80, 3)
    ]
    rows = [row for row in rows if any(v == v for v in row)]

    def run() -> Any:
        fit = fit_incomplete_multivariate_normal(rows, tolerance=1e-8)
        return fit.mean, fit.covariance

    return run


@case("stats/program_sampling")
def _program() -> Callable[[], Any]:
    """Prepare draws from a hierarchical model."""
    from uncertis.stats.distributions import Exponential, Normal
    from uncertis.stats.inference import ppl

    data = (2.8, 0.8, -0.3, 0.7, -0.1, 0.1, 1.8, 1.2)

    def model(m: Any) -> None:
        mu = m.sample("mu", Normal(0.0, 5.0))
        tau = m.sample("tau", Exponential(0.5))
        theta = m.sample("theta", Normal(mu, tau), shape=8, reparam="noncentered")
        m.observe("y", ppl.elementwise(Normal, theta, (1.0,) * 8), data)

    return lambda: ppl.sample(model, draws=20, warmup=30, chains=1, seed=4).draws()


# -- Filters and processes ---------------------------------------------------------


@case("filters/ensemble_update")
def _ensemble() -> Callable[[], Any]:
    """Prepare an update of 30 members with eight states and four readings."""
    from uncertis.inverse.assimilation.enkf import Ensemble, ensemble_analysis

    members, noise = Ensemble(matrix(30, 8)), positive(4)

    def run() -> Any:
        found = ensemble_analysis(
            members, vector(4), lambda x: tuple(x[:4]), noise, seed=1
        )
        return found.ensemble.members

    return run


@case("filters/ensemble_transform")
def _transform_update() -> Callable[[], Any]:
    """Prepare a square-root update of the same ensemble."""
    from uncertis.inverse.assimilation.enkf import Ensemble
    from uncertis.inverse.assimilation.square_root import etkf_analysis

    members, noise = Ensemble(matrix(30, 8)), positive(4)

    def run() -> Any:
        found = etkf_analysis(
            members, vector(4), lambda x: tuple(x[:4]), noise, transforms=True
        )
        return found.ensemble.members, found.transforms

    return run


@case("filters/particles")
def _particles() -> Callable[[], Any]:
    """Prepare a particle filter with 100 particles and 10 steps."""
    from uncertis.inverse.filtering.particle import bootstrap_particle_filter
    from uncertis.inverse.filtering.state_space import (
        LinearGaussianStateSpace,
        simulate,
    )

    model = LinearGaussianStateSpace(
        ((1.0, 0.1), (0.0, 1.0)),
        ((0.01, 0.0), (0.0, 0.01)),
        ((1.0, 0.0),),
        ((0.1,),),
        (0.0, 0.0),
        ((0.1, 0.0), (0.0, 0.1)),
    )
    data = simulate(model, 10, seed=1).observations
    return lambda: bootstrap_particle_filter(model, data, particles=100, seed=2)


@case("processes/random_field")
def _field() -> Callable[[], Any]:
    """Prepare 20 draws of a random field at 30 points."""
    from uncertis.stats.processes.random_fields import CovarianceKernel, karhunen_loeve

    points = [k / 29 for k in range(30)]
    field = karhunen_loeve(CovarianceKernel("matern32", 1.0, 0.3), points)
    return lambda: field.sample(20, seed=3)


@case("processes/markov_chain")
def _chain() -> Callable[[], Any]:
    """Prepare the state of a chain with fast and slow rates."""
    from uncertis.stats.processes.ctmc import ContinuousTimeMarkovChain

    rates = [[abs(v) for v in row] for row in matrix(8, 8)]
    for i, row in enumerate(rates):
        row[i] = 0.0
        row[i] = -math.fsum(row)
    chain = ContinuousTimeMarkovChain(tuple(range(8)), rates)
    start = (1.0,) + (0.0,) * 7
    return lambda: [chain.transient(start, t) for t in (1.0, 1e5)]


@case("stats/kolmogorov")
def _kolmogorov() -> Callable[[], Any]:
    """Prepare exact probabilities of the Kolmogorov statistic."""
    from uncertis.stats.inference.testing.edf import kolmogorov_exact_sf

    return lambda: [kolmogorov_exact_sf(60, d) for d in (0.1, 0.15, 0.2)]


@case("stats/gev_fit")
def _gev_fit() -> Callable[[], Any]:
    """Prepare a fit of the extreme-value law to 60 maxima."""
    from uncertis.engineering.risk.hazard.extremes import fit_gev
    from uncertis.stats.distributions import GeneralizedExtremeValue

    data = GeneralizedExtremeValue(10.0, 2.0, 0.1).sample(60, seed=3)

    def run() -> Any:
        fit = fit_gev(data)
        return fit.mu, fit.sigma, fit.xi

    return run


# -- Models of data and systems ----------------------------------------------------


@case("models/gaussian_process_fit")
def _process() -> Callable[[], Any]:
    """Prepare a Gaussian process on 30 points."""
    from uncertis.uq.surrogates.gaussian_process import fit_gaussian_process

    points = matrix(30, 2, 7)
    values = [math.sin(a) + 0.5 * b * b for a, b in points]
    return lambda: (
        fit_gaussian_process(points, values, restarts=1, seed=1).log_parameters
    )


@case("models/gaussian_process_predict")
def _prediction() -> Callable[[], Any]:
    """Prepare predictions of a Gaussian process at 50 places."""
    from uncertis.uq.surrogates.gaussian_process import fit_gaussian_process

    points = matrix(40, 2, 7)
    values = [math.sin(a) + 0.5 * b * b for a, b in points]
    surrogate = fit_gaussian_process(
        points, values, optimize=False, initial_log_parameters=(0.0, 0.0, 0.0)
    )
    places = matrix(50, 2, 8)
    return lambda: [surrogate.predict(p) for p in places]


@case("models/kalman_filter")
def _kalman() -> Callable[[], Any]:
    """Prepare 100 steps of a Kalman filter with six states."""
    from uncertis.inverse.filtering import kalman
    from uncertis.inverse.filtering.state_space import (
        LinearGaussianStateSpace,
        simulate,
    )

    n, h = 6, 0.1
    transition = tuple(
        tuple(1.0 if i == j else h if j == i + 3 else 0.0 for j in range(n))
        for i in range(n)
    )
    noise = tuple(tuple(0.01 if i == j else 0.0 for j in range(n)) for i in range(n))
    model = LinearGaussianStateSpace(
        transition,
        noise,
        tuple(tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(3)),
        tuple(tuple(0.1 if i == j else 0.0 for j in range(3)) for i in range(3)),
        (0.0,) * n,
        noise,
    )
    observations = simulate(model, 100, seed=3).observations
    return lambda: kalman.kalman_filter(model, observations).filtered


@case("models/position_fix")
def _position() -> Callable[[], Any]:
    """Prepare a nonlinear least-squares problem with four unknowns."""
    from uncertis.numerics.optimize.least_squares.nonlinear_least_squares import (
        least_squares,
    )

    senders = [(math.cos(k), math.sin(k), 1.0 + 0.3 * k) for k in range(6)]
    ranges = [math.dist(s, (0.1, 0.2, 0.05)) + 0.03 for s in senders]

    def residual(x: Any) -> list[float]:
        return [
            math.dist(s, x[:3]) + x[3] - r for s, r in zip(senders, ranges, strict=True)
        ]

    return lambda: least_squares(residual, (0.0, 0.0, 0.0, 0.0)).x


@case("models/sparse_cholesky")
def _sparse() -> Callable[[], Any]:
    """Prepare the factorization of a grid with 400 points."""
    from uncertis.numerics.linalg.sparse import sparse_poisson_2d
    from uncertis.numerics.linalg.sparse_factorization import sparse_cholesky

    grid, load = sparse_poisson_2d(20), vector(400)
    return lambda: sparse_cholesky(grid).solve(load)


@case("models/tensor_rounding")
def _tensor() -> Callable[[], Any]:
    """Prepare the rounding of a sum of tensor trains."""
    from uncertis.numerics.tensor.train import TensorTrain

    parts = [TensorTrain.from_vectors(matrix(5, 6, s)) for s in range(6)]
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return lambda: total.round(1e-10).cores


@case("transforms/fft_1000")
def _transform() -> Callable[[], Any]:
    """Prepare a Fourier transform whose length is not a power of two."""
    from uncertis.numerics.transforms import fft

    signal = [complex(v) for v in vector(1000)]
    return lambda: fft(signal)


# -- Second part: transforms, sparse matrices, exact sums -------------------------


@case("transforms/fft_prime_1009")
def _prime_transform() -> Callable[[], Any]:
    """Prepare a Fourier transform whose length is a prime number."""
    from uncertis.numerics.transforms import fft

    signal = [complex(a, b) for a, b in zip(vector(1009), vector(1009, 3), strict=True)]
    return lambda: fft(signal)


@case("transforms/rfft_1024")
def _real_transform() -> Callable[[], Any]:
    """Prepare the transform of a real signal and its inverse."""
    from uncertis.numerics.transforms import irfft, rfft

    signal = vector(1024)
    return lambda: irfft(rfft(signal), 1024)


@case("sparse/matvec_3600")
def _sparse_product() -> Callable[[], Any]:
    """Prepare products of a sparse matrix and of its transpose with a vector."""
    from uncertis.numerics.linalg.sparse import sparse_poisson_2d

    grid, load = sparse_poisson_2d(60), vector(3600)
    return lambda: (grid.matvec(load), grid.rmatvec(load))


@case("sparse/cholesky_1600")
def _larger_factorization() -> Callable[[], Any]:
    """Prepare the factorization of a grid with 1,600 points."""
    from uncertis.numerics.linalg.sparse import sparse_poisson_2d
    from uncertis.numerics.linalg.sparse_factorization import sparse_cholesky

    grid, load = sparse_poisson_2d(40), vector(1600)
    return lambda: sparse_cholesky(grid).solve(load)


@case("sparse/ldl_300")
def _saddle_point() -> Callable[[], Any]:
    """Prepare the factorization of a matrix with pivots of both signs."""
    from uncertis.numerics.linalg.sparse import from_triplets
    from uncertis.numerics.linalg.sparse_factorization import sparse_ldl_quasidefinite

    stream = random.Random(4)
    entries = [(i, i, 2.0 + stream.random()) for i in range(200)]
    entries += [(200 + i, 200 + i, -1.0 - stream.random()) for i in range(100)]
    for row in range(200, 300):
        for column in stream.sample(range(200), 4):
            value = stream.gauss(0.0, 1.0)
            entries += [(row, column, value), (column, row, value)]
    system, load = from_triplets((300, 300), entries), vector(300)
    return lambda: sparse_ldl_quasidefinite(system, 200).solve(load)


@case("stats/exact_moments_10000")
def _exact_moments() -> Callable[[], Any]:
    """Prepare moments that do not depend on the order of the data."""
    from uncertis.stats.descriptive import ExactMoments

    sample = vector(10_000)

    def moments() -> Any:
        total = ExactMoments()
        total.extend(sample)
        return total.mean, total.variance()

    return moments


# -- One matrix and many right-hand sides -------------------------------------------


def _solutions(name: str, equations: int, many: int = 0) -> Case:
    """Return a case that solves with one matrix; ``many`` 0 asks for the inverse.

    A version without a function for all right-hand sides solves one after the other.
    """

    def prepare() -> Callable[[], Any]:
        from uncertis.numerics import linalg

        one, every = getattr(linalg, name), getattr(linalg, f"{name}_many", None)
        square = matrix(equations, equations)
        if name != "lu_solve":
            square = linalg.cholesky(positive(equations))
        sides = matrix(many, equations) if many else linalg.identity(equations)
        if every is None:
            return lambda: tuple(one(square, side) for side in sides)
        return lambda: every(square, sides)

    return prepare


CASES["many/points_4_500"] = _solutions("solve_lower", 4, 500)
for _size in (6, 30):
    CASES[f"many/positive_{_size}"] = _solutions("cholesky_solve", _size, _size)
    CASES[f"many/inverse_{_size}"] = _solutions("lu_solve", _size)


# -- Start of a process ------------------------------------------------------------


def _start(statement: str) -> Case:
    """Return a case that starts Python and runs one import statement."""

    def prepare() -> Callable[[], Any]:
        command = [sys.executable, "-c", statement]
        return lambda: subprocess.run(command, check=True).returncode

    return prepare


CASES["start/python"] = _start("pass")
CASES["start/matmul"] = _start("from uncertis.numerics.linalg import matmul")
CASES["start/normal"] = _start("from uncertis.stats.distributions import Normal")
CASES["start/sampler"] = _start("from uncertis.stats.inference import ppl")
# The line above loads the package only; its modules follow with the first name.
CASES["start/sampling"] = _start("from uncertis.stats.inference.ppl import sample")
CASES["start/model"] = _start("from uncertis.uq.modeling import ProbabilisticModel")
CASES["start/filter"] = _start("from uncertis.inverse.filtering import kalman_filter")


# -- Functions of the user ---------------------------------------------------------


def _gradients() -> str:
    """Return the fastest way to a gradient that this version of the library has."""
    from uncertis.numerics.autodiff.oracle import GRADIENT_OPTIONS

    return "recorded" if "recorded" in GRADIENT_OPTIONS else "reverse"


def _regression() -> Callable[[Any], Any]:
    """Return a log density: a logistic regression with 200 observations."""
    from uncertis.numerics import admath

    try:
        from uncertis.numerics.autodiff.recording import recorded
    except ImportError:  # an older version, for the comparison
        pass

    stream = random.Random(5)
    rows = [
        (1.0, stream.gauss(0, 1), stream.gauss(0, 1), stream.gauss(0, 1))
        for _ in range(200)
    ]
    found = [
        float(stream.random() < 1 / (1 + math.exp(-0.3 + a - 0.5 * b - 0.8 * c)))
        for _, a, b, c in rows
    ]

    def terms(eta: Any, seen: Any) -> Any:
        if eta > 0.0:
            return (seen - 1.0) * eta, admath.log1p(admath.exp(-eta))
        return seen * eta, admath.log1p(admath.exp(eta))

    # The comparison comes out in another way for some datum at almost every point. As a
    # recorded function of its own the term has two paths.
    if _gradients() == "recorded":
        terms = recorded(terms, (None, None))

    def log_density(slopes: Any) -> Any:
        total = 0.0
        for slope in slopes:
            total = total - 0.02 * slope * slope
        for row, seen in zip(rows, found, strict=True):
            eta = 0.0
            for slope, entry in zip(slopes, row, strict=True):
                eta = eta + slope * entry
            gain, loss = terms(eta, seen)
            total = total + gain - loss
        return total

    return log_density


@case("recorded/regression_gradient")
def _regression_gradient() -> Callable[[], Any]:
    """Prepare the value and the gradient of a log density with a branch."""
    from uncertis.numerics.autodiff.oracle import GradientEvaluator

    evaluator = GradientEvaluator(_regression(), _gradients())
    points = [vector(4, seed) for seed in range(40)]
    for point in points:
        evaluator.value_and_gradient(point)
    return lambda: [evaluator.value_and_gradient(point) for point in points]


def _schools(m: Any) -> None:
    """Declare the model of the eight schools."""
    from uncertis.stats.distributions import Gamma, Normal
    from uncertis.stats.inference import ppl

    effects = (28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0)
    errors = (15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0)
    mean = m.sample("mean", Normal(0.0, 5.0))
    spread = m.sample("spread", Gamma(2.0, 0.2))
    school = m.sample("school", Normal(mean, spread), shape=8, reparam="noncentered")
    m.observe("effect", ppl.elementwise(Normal, school, errors), effects)


@case("recorded/schools_gradient")
def _schools_gradient() -> Callable[[], Any]:
    """Prepare the gradient of a probabilistic program."""
    from uncertis.stats.inference import ppl

    program = ppl.trace(_schools)
    evaluator = program.gradient_evaluator(_gradients())
    points = [vector(program.dimension, seed) for seed in range(40)]
    for point in points:
        evaluator.value_and_gradient(point)
    return lambda: [evaluator.value_and_gradient(point) for point in points]


@case("recorded/schools_sampling")
def _schools_sampling() -> Callable[[], Any]:
    """Prepare 200 transitions of a sampler that uses the gradient."""
    from uncertis.stats.inference import ppl

    options = {"draws": 100, "warmup": 100, "chains": 2, "seed": 4}
    return lambda: ppl.sample(_schools, gradient=_gradients(), **options).draws()


def _repeated(function: Callable[..., Any], size: int) -> Callable[..., Any]:
    """Record a function of the time and a state, if this version can do it."""
    try:
        from uncertis.numerics.autodiff.recording import recorded
    except ImportError:
        return function
    return recorded(function, (None, size))


@case("recorded/orbit_fixed_steps")
def _fixed_steps() -> Callable[[], Any]:
    """Prepare 500 steps of the classical method for three bodies."""
    from uncertis.numerics.ode import fixed_step

    rates = _repeated(_three_bodies, 4)
    start, steps = (0.8369, 0.0, 0.0, -0.0559), {"step": 0.0054, "steps": 500}
    return lambda: fixed_step.integrate_fixed_step(rates, 0.0, start, **steps).states


@case("recorded/fall")
def _recorded_fall() -> Callable[[], Any]:
    """Prepare a fall with drag in air that thins out, until the ground."""
    from uncertis.numerics import admath
    from uncertis.numerics.ode import fixed_step

    def rates(t: Any, y: Any) -> tuple[Any, ...]:
        drag = 0.01 * admath.exp(-y[1] / 8500.0) * admath.hypot(y[2], y[3])
        return (y[2], y[3], -drag * y[2], -9.81 - drag * y[3])

    def height(t: Any, y: Any) -> Any:
        return y[1]

    fall, ground = _repeated(rates, 4), _repeated(height, 4)
    start = (0.0, 100.0, 30.0, 20.0)
    return lambda: fixed_step.integrate_to_event(fall, start, ground, step=0.01)


@case("recorded/many_orbits")
def _many_orbits() -> Callable[[], Any]:
    """Prepare 50 neighbouring orbits by the Taylor method."""
    from uncertis.numerics.ode.taylor_series import TaylorFlow

    flow = TaylorFlow(_three_bodies, 4)
    starts = [
        tuple(a + 1e-5 * b for a, b in zip((0.8369, 0.0, 0.0, -0.0559), v, strict=True))
        for v in matrix(50, 4)
    ]
    if hasattr(flow, "final_states"):
        return lambda: flow.final_states(starts, 2.7)
    return lambda: [flow.integrate(s, 2.7, dense=False).final for s in starts]


# -- Loops that were left ----------------------------------------------------------


@case("loops/effective_sample_size")
def _sample_size() -> Callable[[], Any]:
    """Prepare the effective size of four chains of 500 draws."""
    from uncertis.stats.inference.mcmc.core import bulk_effective_sample_size

    chains = []
    for seed in range(4):
        stream, state, chain = random.Random(seed), 0.0, []
        for _ in range(500):
            state = 0.95 * state + stream.gauss(0.0, 1.0)
            chain.append(state)
        chains.append(chain)
    return lambda: bulk_effective_sample_size(chains)


@case("loops/curve_fit")
def _curve_fit() -> Callable[[], Any]:
    """Prepare a fit with 60 residuals and four unknowns."""
    from uncertis.numerics.optimize.least_squares.nonlinear_least_squares import (
        least_squares,
    )

    times = [0.1 * k for k in range(60)]
    noise = vector(60, 9)
    seen = [
        2.0 * math.exp(-0.7 * t) + 0.5 * math.cos(1.3 * t) + 0.01 * e
        for t, e in zip(times, noise, strict=True)
    ]

    def residual(p: Any) -> list[float]:
        return [
            p[0] * math.exp(-p[1] * t) + p[2] * math.cos(p[3] * t) - y
            for t, y in zip(times, seen, strict=True)
        ]

    return lambda: least_squares(residual, (1.0, 1.0, 1.0, 1.0)).x


@case("loops/optimal_particles")
def _optimal_particles() -> Callable[[], Any]:
    """Prepare a particle filter whose proposal looks at the observation."""
    from uncertis.inverse.filtering.particle_proposals import (
        optimal_proposal_particle_filter,
    )
    from uncertis.inverse.filtering.state_space import (
        LinearGaussianStateSpace,
        simulate,
    )

    model = LinearGaussianStateSpace(
        ((1.0, 0.1), (0.0, 1.0)),
        ((0.01, 0.0), (0.0, 0.01)),
        ((1.0, 0.0),),
        ((0.1,),),
        (0.0, 0.0),
        ((0.1, 0.0), (0.0, 0.1)),
    )
    data = simulate(model, 10, seed=1).observations
    return lambda: optimal_proposal_particle_filter(model, data, particles=100, seed=2)


@case("loops/bandwidth")
def _bandwidth() -> Callable[[], Any]:
    """Prepare the choice of a bandwidth for 100 values."""
    from uncertis.stats.descriptive.bandwidth_selection import select_kde_bandwidth

    values = vector(100)
    return lambda: select_kde_bandwidth(values, method="likelihood").bandwidth


@case("loops/dependence")
def _dependence() -> Callable[[], Any]:
    """Prepare a dependence index of two inputs from 80 runs."""
    from uncertis.uq.sensitivity.hsic import hsic_indices

    runs = matrix(80, 2)
    output = [a + b * b for a, b in runs]
    return lambda: hsic_indices(runs, output, test="gamma")


@case("loops/chaos_predict")
def _chaos() -> Callable[[], Any]:
    """Prepare 100 predictions of a polynomial surrogate of three inputs."""
    from uncertis.stats.distributions import Normal
    from uncertis.uq import QuantityOfInterest
    from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
    from uncertis.uq.surrogates.polynomial_chaos import fit_polynomial_chaos

    inputs = JointInput.independent(
        *(RandomInput(name, Normal(0.0, 1.0)) for name in "abc")
    )

    def product(x: Any) -> dict[str, float]:
        return {"y": x["a"] + x["b"] * x["c"]}

    model = ProbabilisticModel(inputs, product, (QuantityOfInterest("y", "output"),))
    expansion = fit_polynomial_chaos(model, "y", degree=4, seed=1)
    points = matrix(100, 3)
    return lambda: [expansion.predict(point) for point in points]


# -- Laws, samples and studies -----------------------------------------------------


def _quantiles(count: int, name: str, *parameters: float) -> Case:
    """Return a case that asks a law for ``count`` quantiles."""

    def prepare() -> Callable[[], Any]:
        from uncertis.stats import distributions

        law = getattr(distributions, name)(*parameters)
        stream = random.Random(11)
        targets = [stream.random() for _ in range(count)]
        return lambda: [law.quantile(p) for p in targets]

    return prepare


CASES["laws/normal_quantiles"] = _quantiles(1000, "Normal", 1.0, 2.0)
CASES["laws/gamma_quantiles"] = _quantiles(50, "Gamma", 2.7, 1.3)
CASES["laws/large_gamma_quantiles"] = _quantiles(50, "Gamma", 64.0, 0.032)
CASES["laws/beta_quantiles"] = _quantiles(50, "Beta", 2.0, 5.0)
CASES["laws/student_quantiles"] = _quantiles(50, "StudentT", 5.0)
CASES["laws/fisher_quantiles"] = _quantiles(50, "FisherF", 4.0, 9.0)
CASES["laws/truncated_quantiles"] = _quantiles(50, "TruncatedNormal", 0.0, 1.0, -1.0)
CASES["laws/poisson_quantiles"] = _quantiles(50, "Poisson", 4.0)


@case("laws/probabilities")
def _probabilities() -> Callable[[], Any]:
    """Prepare both tails of laws that rest on incomplete functions."""
    from uncertis.stats.distributions import Beta, Binomial, Gamma, StudentT

    laws = (Gamma(2.7, 1.3), Gamma(64.0, 0.5), Beta(2.0, 5.0), StudentT(5.0))
    stream = random.Random(12)
    pairs = [(law, stream.betavariate(2, 2)) for law in laws for _ in range(20)]
    points = [(law, (150.0 if law == laws[1] else 1.0) * x) for law, x in pairs]
    counts = Binomial(200, 0.3)
    return lambda: (
        [(law.cdf(x), law.sf(x)) for law, x in points],
        [counts.cdf(k) for k in range(40, 80)],
    )


@case("laws/normal_draws")
def _normal_draws() -> Callable[[], Any]:
    """Prepare 5,000 draws from a normal law and as many from a gamma law."""
    from uncertis.stats.distributions import Gamma, Normal

    normal, gamma = Normal(1.0, 2.0), Gamma(2.7, 1.3)
    return lambda: (normal.sample(5000, seed=3), gamma.sample(5000, seed=3))


def _beam(x: Any) -> dict[str, Any]:
    """Return stress, deflection and margin of a loaded beam."""
    stress = x["load"] * x["length"] / x["section"]
    bending = 3.0 * x["modulus"] * x["inertia"]
    return {
        "stress": stress,
        "tip": x["load"] * x["length"] ** 3 / bending,
        "margin": x["strength"] - stress,
    }


def _beam_model(*, laws: str = "simple", repeated: bool = False) -> Any:
    """Return a model with six inputs and three results.

    ``repeated`` asks for a record of the function, if this version can do it.
    """
    from uncertis.stats import distributions as d
    from uncertis.uq import QuantityOfInterest
    from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput

    marginals = {
        "load": d.Normal(2000.0, 250.0),
        "length": d.Uniform(1.9, 2.1),
        "section": d.Normal(4e-5, 1e-6),
        "modulus": d.LogNormal(26.02, 0.05),
        "inertia": d.Normal(2e-6, 5e-8),
        "strength": d.Weibull(12.0, 1.6e8),
    }
    if laws == "iterative":
        marginals["load"] = d.Gamma(64.0, 0.032)
        marginals["length"] = d.PERT(1.9, 2.0, 2.1)
        marginals["strength"] = d.StudentT(6.0, 1.5e8, 1e7)
    correlation = None
    if laws == "correlated":
        correlation = tuple(
            tuple(1.0 if i == j else 0.3 for j in range(6)) for i in range(6)
        )
    inputs = JointInput(
        tuple(RandomInput(name, law) for name, law in marginals.items()), correlation
    )
    results = tuple(QuantityOfInterest(n, n) for n in ("stress", "tip", "margin"))
    model = ProbabilisticModel(inputs, _beam, results)
    return model.recorded() if repeated and hasattr(model, "recorded") else model


def _propagation(size: int, *, design: str = "mc", **options: Any) -> Case:
    """Return a case that runs the model of the beam at ``size`` points."""

    def prepare() -> Callable[[], Any]:
        from uncertis.uq.propagation import propagate

        model = _beam_model(**options)

        def study() -> Any:
            found = propagate(model, size, design=design, seed=5)
            return found.inputs, found.outputs

        return study

    return prepare


CASES["studies/propagate"] = _propagation(4000)
CASES["studies/propagate_recorded"] = _propagation(4000, repeated=True)
CASES["studies/propagate_correlated"] = _propagation(4000, laws="correlated")
CASES["studies/propagate_iterative_laws"] = _propagation(100, laws="iterative")
CASES["studies/propagate_latin"] = _propagation(4000, design="lhs")
CASES["studies/propagate_sobol"] = _propagation(4096, design="sobol")


@case("studies/streaming")
def _streaming() -> Callable[[], Any]:
    """Prepare 20,000 points of the beam that nobody keeps."""
    from uncertis.uq.propagation import propagate_streaming

    model = _beam_model(repeated=True)
    propagate_streaming(model, 1000, seed=5)

    def study() -> Any:
        found = propagate_streaming(model, 20_000, seed=5).outputs.values()
        return [(y.mean, y.variance, *y.quantile(0.999)) for y in found]

    return study


@case("studies/sobol_indices")
def _sobol_indices() -> Callable[[], Any]:
    """Prepare sensitivity indices of three results with 8 x 512 runs."""
    from uncertis.uq.sensitivity import sobol_analysis_all

    model = _beam_model(repeated=True)
    return lambda: sobol_analysis_all(model, 512, seed=5).results


def _limit_state() -> Any:
    """Return failure of the beam."""
    from uncertis.engineering.reliability import ModelLimitState

    return ModelLimitState(_beam_model(repeated=True), "margin", 0.0, "below")


@case("studies/subset_simulation")
def _subset() -> Callable[[], Any]:
    """Prepare a small probability by subset simulation with 500 runs per level."""
    from uncertis.engineering.reliability import subset_simulation

    state = _limit_state()
    return lambda: subset_simulation(state, samples_per_level=500, seed=5)


@case("studies/importance_sampling")
def _importance() -> Callable[[], Any]:
    """Prepare a small probability by 2,000 runs around the design point."""
    from uncertis.engineering.reliability import design_point_importance_sampling

    state, center = _limit_state(), (2.0, 0.5, -0.5, 0.0, 0.0, -2.5)
    return lambda: design_point_importance_sampling(state, 2000, center=center, seed=5)


@case("studies/design_point")
def _design_point() -> Callable[[], Any]:
    """Prepare the search for the design point."""
    from uncertis.engineering.reliability import form_hlrf

    state = _limit_state()
    return lambda: form_hlrf(state)


@case("studies/bootstrap_variance")
def _bootstrap() -> Callable[[], Any]:
    """Prepare an interval for a variance from 200 resamples of 500 values."""
    from uncertis.uq.monte_carlo import estimate_mean
    from uncertis.uq.propagation import OutputDistribution

    values = vector(500)
    output = OutputDistribution("y", values, estimate_mean(values))
    options = {"method": "bootstrap", "resamples": 200, "seed": 5}
    return lambda: output.variance_interval(**options)


@case("studies/bootstrap_mean")
def _bootstrap_mean() -> Callable[[], Any]:
    """Prepare an interval for a mean from 500 resamples of 200 values."""
    from uncertis.stats.descriptive import mean
    from uncertis.stats.inference import bootstrap_confidence_interval

    values = vector(200)
    return lambda: bootstrap_confidence_interval(mean, values, replicates=500, seed=5)


@case("studies/permutations")
def _permutations() -> Callable[[], Any]:
    """Prepare a comparison of two samples by 999 permutations."""
    from uncertis.stats.inference import permutation_test

    first, second = vector(60, 1), vector(50, 2)
    return lambda: permutation_test(first, second, permutations=999, seed=5)


@case("studies/permuted_dependence")
def _permuted_dependence() -> Callable[[], Any]:
    """Prepare two tests of independence with 199 permutations of 100 points."""
    from uncertis.stats.descriptive import distance_correlation
    from uncertis.uq.sensitivity import hsic_indices

    points = matrix(100, 3, 1)
    outputs = [math.sin(a) + 0.3 * b * b + 0.1 * c for a, b, c in points]
    first = [row[0] for row in points]
    return lambda: (
        distance_correlation(first, outputs, permutations=199, seed=5),
        hsic_indices(points, outputs, test="permutation", permutations=199, seed=5),
    )


@case("studies/two_samples")
def _two_samples() -> Callable[[], Any]:
    """Prepare two tests for equal laws with 499 permutations of 80 vectors."""
    from uncertis.uq.validation import energy_distance_test, mmd_test

    first, second = matrix(40, 3, 1), matrix(40, 3, 2)
    return lambda: (
        energy_distance_test(first, second, permutations=499, seed=5),
        mmd_test(first, second, permutations=499, seed=5),
    )


@case("studies/designs")
def _designs() -> Callable[[], Any]:
    """Prepare four kinds of designs with 1,024 points in six dimensions."""
    from uncertis.uq.sampling import halton, latin_hypercube, monte_carlo_design, sobol

    kinds = (monte_carlo_design, latin_hypercube, sobol, halton)
    return lambda: [kind(1024, 6, seed=5).points for kind in kinds]


@case("loops/plain_fall")
def _plain_fall() -> Callable[[], Any]:
    """Prepare the same fall with functions that are not recorded."""
    from uncertis.numerics.ode import fixed_step

    def rates(t: float, y: Any) -> tuple[float, ...]:
        drag = 0.01 * math.exp(-y[1] / 8500.0) * math.hypot(y[2], y[3])
        return (y[2], y[3], -drag * y[2], -9.81 - drag * y[3])

    def height(t: float, y: Any) -> float:
        return float(y[1])

    start = (0.0, 100.0, 30.0, 20.0)
    return lambda: fixed_step.integrate_to_event(rates, start, height, step=0.01)


@case("loops/recorded_fit")
def _recorded_fit() -> Callable[[], Any]:
    """Prepare a fit whose residuals are recorded."""
    from uncertis.numerics import admath
    from uncertis.numerics.optimize.least_squares.nonlinear_least_squares import (
        least_squares,
    )

    times = [0.1 * k for k in range(60)]
    noise = vector(60, 9)
    seen = [
        2.0 * math.exp(-0.7 * t) + 0.5 * math.cos(1.3 * t) + 0.01 * e
        for t, e in zip(times, noise, strict=True)
    ]

    def residual(p: Any) -> list[Any]:
        return [
            p[0] * admath.exp(-p[1] * t) + p[2] * admath.cos(p[3] * t) - y
            for t, y in zip(times, seen, strict=True)
        ]

    try:
        from uncertis.numerics.autodiff.recording import recorded
    except ImportError:
        return lambda: least_squares(residual, (1.0, 1.0, 1.0, 1.0)).x
    repeated = recorded(residual, 4)
    return lambda: least_squares(repeated, (1.0, 1.0, 1.0, 1.0)).x


@case("models/calibration")
def _calibration() -> Callable[[], Any]:
    """Prepare a posterior density with an emulator, for four parameter vectors."""
    from uncertis.uq.surrogates.gaussian_process import fit_gaussian_process
    from uncertis.uq.validation.koh_emulator import KOHEmulatorCalibration

    runs, places = matrix(40, 3, 21), matrix(15, 2, 22)
    outputs = [math.sin(a) + 0.4 * b * t for a, b, t in runs]
    emulator = fit_gaussian_process(
        runs, outputs, optimize=False, initial_log_parameters=(0.0, 0.3, 0.2, 0.1)
    )
    problem = KOHEmulatorCalibration(
        [r[:2] for r in runs],
        [r[2:] for r in runs],
        outputs,
        places,
        [math.sin(a) + 0.2 * b + 0.05 for a, b in places],
        theta_bounds=((-3.0, 3.0),),
        noise_sd=0.05,
        emulator=emulator,
    )
    asked = [(0.2 * k, -1.0, 0.1 * k, 0.3) for k in range(4)]
    return lambda: [problem.log_posterior(phi) for phi in asked]


@case("models/stochastic_kriging")
def _kriging() -> Callable[[], Any]:
    """Prepare a metamodel of a random simulation, and its predictions."""
    from uncertis.uq.surrogates.stochastic_kriging import fit_stochastic_kriging

    points, noise, places = matrix(30, 2, 23), matrix(30, 5, 24), matrix(40, 2, 25)
    replicates = [
        [math.sin(a) + 0.5 * b + 0.1 * e for e in row]
        for (a, b), row in zip(points, noise, strict=True)
    ]

    def run() -> Any:
        model = fit_stochastic_kriging(
            points, replicates, signal_variance=1.0, length_scales=(1.2, 0.9)
        )
        return [model.predict_with_variance(p) for p in places]

    return run


@case("models/sampled_process")
def _sampled_process() -> Callable[[], Any]:
    """Prepare the posterior of the parameters of a Gaussian process."""
    from uncertis.uq.surrogates.gp_bayes import fit_bayesian_gp

    points = matrix(20, 2, 26)
    values = [math.sin(a) + 0.5 * b * b for a, b in points]
    places = matrix(5, 2, 27)

    def run() -> Any:
        model = fit_bayesian_gp(points, values, draws=4, warmup=4, seed=1)
        return [model.predict(p) for p in places]

    return run


# -- Data as users have them ------------------------------------------------------


def _array(numbers: Any) -> Any:
    """Return numbers as an array of NumPy; without NumPy the case is left out."""
    import numpy as np

    return np.array(numbers, dtype=float)


@case("input/array_solve_30")
def _array_solve() -> Callable[[], Any]:
    """Prepare a product, a factor and a solution for matrices in an array."""
    from uncertis.numerics.linalg import dense

    a, s, b = _array(matrix(30, 30)), _array(positive(30)), _array(vector(30, 9))
    return lambda: (dense.matmul(a, a), dense.cholesky(s), dense.lu_solve(a, b))


@case("input/array_eigen_20")
def _array_eigen() -> Callable[[], Any]:
    """Prepare the eigenvalues and vectors of a symmetric matrix in an array."""
    from uncertis.numerics.linalg import dense

    s = _array(positive(20))
    return lambda: dense.symmetric_eigen(s)


@case("input/array_sample_5000")
def _array_sample() -> Callable[[], Any]:
    """Prepare mean, spread and quantiles of measurements in an array."""
    from uncertis.stats import descriptive

    data = _array(vector(5000))

    def run() -> Any:
        return (
            descriptive.mean(data),
            descriptive.standard_deviation(data),
            descriptive.quantiles(data, (0.025, 0.5, 0.975)),
        )

    return run


@case("input/array_transform_4096")
def _array_transform() -> Callable[[], Any]:
    """Prepare the Fourier transform of a signal in an array."""
    from uncertis.numerics.transforms import rfft

    data = _array(vector(4096))
    return lambda: rfft(data)


@case("input/whole_numbers")
def _whole_numbers() -> Callable[[], Any]:
    """Prepare probabilities and matrices that are written with whole numbers."""
    from uncertis.numerics.linalg import dense
    from uncertis.stats.distributions import _special

    stream = random.Random(12)
    a = [[stream.randrange(-9, 10) for _ in range(20)] for _ in range(20)]

    def run() -> Any:
        return (
            [_special.regularized_gamma_p(n, 0.9 * n) for n in range(1, 60)],
            [_special.regularized_beta(0.3, n, 5) for n in range(1, 60)],
            dense.matmul(a, a),
        )

    return run


@case("input/smooth_process_fit")
def _smooth_process() -> Callable[[], Any]:
    """Prepare a Gaussian process for a smooth surface: some matrices have no factor."""
    from uncertis.uq.surrogates import fit_gaussian_process

    stream = random.Random(2)
    points = [(stream.random(), stream.random()) for _ in range(60)]
    values = [1.0 + a * b + b * b for a, b in points]
    return lambda: fit_gaussian_process(points, values, restarts=1, seed=1)


# -- Samplers ---------------------------------------------------------------------


@case("inference/program")
def _program_regression() -> Callable[[], Any]:
    """Prepare a regression as a probabilistic program, with the usual options."""
    from uncertis.stats.distributions import Exponential, Normal
    from uncertis.stats.inference import ppl

    rows, noise = matrix(60, 3), vector(60, 7)
    truth = (0.5, -1.0, 0.8)
    data = tuple(
        0.3 + math.fsum(a * b for a, b in zip(row, truth, strict=True)) + 0.5 * e
        for row, e in zip(rows, noise, strict=True)
    )

    def model(m: Any) -> None:
        level = m.sample("level", Normal(0.0, 10.0))
        slopes = m.sample("slopes", Normal(0.0, 1.0), shape=3)
        spread = m.sample("spread", Exponential(1.0))
        means = tuple(
            level + a * slopes[0] + b * slopes[1] + c * slopes[2] for a, b, c in rows
        )
        m.observe("y", ppl.elementwise(Normal, means, spread), data)

    options = {"draws": 100, "warmup": 100, "chains": 2, "seed": 4}
    return lambda: ppl.sample(model, **options).draws()


def _decay() -> Callable[[Any], Any]:
    """Return a log density: a damped oscillation with 40 measurements."""
    from uncertis.numerics import admath

    times = [0.12 * k for k in range(40)]
    data = [
        2.0 * math.exp(-0.3 * t) * math.cos(2.1 * t + 0.4) + 0.1 * e
        for t, e in zip(times, vector(40, 8), strict=True)
    ]

    def density(x: Any) -> Any:
        size, rate, speed, angle = x
        total = -0.5 * (size**2 / 25 + rate**2 + speed**2 / 9 + angle**2)
        for t, y in zip(times, data, strict=True):
            wave = admath.exp(-rate * t) * admath.cos(speed * t + angle)
            error = (y - size * wave) / 0.1
            total = total - 0.5 * error * error
        return total

    try:
        from uncertis.numerics.autodiff.recording import recorded
    except ImportError:
        return density
    return recorded(density, 4)


_START = (2.0, 0.3, 2.1, 0.4)


def _draws(chains: Any) -> Any:
    """Return draws and rates of chains, but not how often the function was called."""
    return [
        (c.samples, c.log_density, c.acceptance_rate, c.proposal_covariance)
        for c in chains
    ]


@case("inference/no_u_turn")
def _no_u_turn() -> Callable[[], Any]:
    """Prepare the sampler without U-turns for a recorded density."""
    from uncertis.stats.inference import no_u_turn_sampler

    options = {"draws": 100, "warmup": 100, "chains": 2, "seed": 1}
    density, way = _decay(), _gradients()
    return lambda: _draws(
        no_u_turn_sampler(density, _START, gradient=way, **options).mcmc.chains
    )


@case("inference/langevin")
def _langevin() -> Callable[[], Any]:
    """Prepare the Langevin sampler for the same density."""
    from uncertis.stats.inference import metropolis_adjusted_langevin

    options = {"draws": 500, "step_size": 0.02, "seed": 1}
    density, way = _decay(), _gradients()
    return lambda: _draws(
        metropolis_adjusted_langevin(density, _START, gradient=way, **options).chains
    )


@case("inference/metropolis")
def _metropolis() -> Callable[[], Any]:
    """Prepare the adaptive sampler of Metropolis for the same density."""
    from uncertis.stats.inference import adaptive_metropolis

    options = {"draws": 500, "warmup": 300, "chains": 2, "seed": 1}
    density = _decay()
    return lambda: adaptive_metropolis(density, _START, **options).chains


@case("inference/slices")
def _slices() -> Callable[[], Any]:
    """Prepare the slice sampler for the same density."""
    from uncertis.stats.inference import slice_sampler

    options = {"draws": 100, "widths": 0.1, "seed": 1}
    density = _decay()
    return lambda: slice_sampler(density, _START, **options).chains


@case("inference/walkers")
def _walkers() -> Callable[[], Any]:
    """Prepare 20 walkers with stretch moves for the same density."""
    from uncertis.stats.inference import stretch_move_sampler

    start = [
        [v + 0.01 * e for v, e in zip(_START, row, strict=True)]
        for row in matrix(20, 4, 5)
    ]
    density = _decay()
    return lambda: stretch_move_sampler(density, start, draws=60, seed=1).walkers


# -- General matrices -------------------------------------------------------------


def _stable(n: int, seed: int = 4) -> tuple[tuple[float, ...], ...]:
    """Return a matrix whose eigenvalues have negative real parts."""
    return tuple(
        tuple(0.5 * v - (2.0 * n**0.5 if i == j else 0.0) for j, v in enumerate(row))
        for i, row in enumerate(matrix(n, n, seed))
    )


@case("matrices/eigen_24")
def _eigen() -> Callable[[], Any]:
    """Prepare the eigenvalues and vectors of a general matrix."""
    from uncertis.numerics.linalg import eigen_nonsymmetric

    a = matrix(24, 24)
    return lambda: eigen_nonsymmetric(a)


@case("matrices/schur_24")
def _schur() -> Callable[[], Any]:
    """Prepare the triangular form of a real matrix."""
    from uncertis.numerics.spectral import schur_form

    a = matrix(24, 24)
    return lambda: schur_form(a)


@case("matrices/exponential_24")
def _exponential() -> Callable[[], Any]:
    """Prepare the exponential of a matrix."""
    from uncertis.numerics.linalg import matrix_exponential

    a = matrix(24, 24)
    return lambda: matrix_exponential(a)


@case("matrices/roots_and_logarithms_16")
def _matrix_functions() -> Callable[[], Any]:
    """Prepare the square root and the logarithm of a matrix."""
    from uncertis.numerics.spectral import matrix_logarithm, matrix_square_root

    a = tuple(tuple(-v for v in row) for row in _stable(16))
    return lambda: (matrix_square_root(a), matrix_logarithm(a))


@case("matrices/lyapunov_16")
def _lyapunov() -> Callable[[], Any]:
    """Prepare the stationary covariance of a linear system."""
    from uncertis.numerics.linalg import solve_continuous_lyapunov

    a, q = _stable(16), positive(16)
    return lambda: solve_continuous_lyapunov(a, q)


@case("matrices/riccati_6")
def _riccati() -> Callable[[], Any]:
    """Prepare the feedback of a linear system with six states and two inputs."""
    from uncertis.dynamics.control import solve_continuous_riccati

    a, b, q, r = matrix(6, 6), matrix(6, 2, 5), positive(6), positive(2)
    return lambda: solve_continuous_riccati(a, b, q, r)


# -- Large sparse systems ---------------------------------------------------------


@case("sparse/conjugate_gradient_1600")
def _conjugate_gradient() -> Callable[[], Any]:
    """Prepare the method of conjugate gradients on a square grid."""
    from uncertis.numerics.linalg import conjugate_gradient, sparse_poisson_2d

    a, b = sparse_poisson_2d(40, 40), vector(1600)
    return lambda: conjugate_gradient(a, b)


@case("sparse/minimal_residual_900")
def _minimal_residual() -> Callable[[], Any]:
    """Prepare the method GMRES for convection and diffusion."""
    from uncertis.numerics.linalg import gmres, sparse_convection_diffusion_2d

    a, b = sparse_convection_diffusion_2d(30, 30), vector(900)
    return lambda: gmres(a, b)


@case("sparse/lu_900")
def _sparse_lu() -> Callable[[], Any]:
    """Prepare the factors of a sparse matrix without symmetry."""
    from uncertis.numerics.linalg import (
        sparse_convection_diffusion_2d,
        sparse_lu_factor,
    )

    a, b = sparse_convection_diffusion_2d(30, 30), vector(900)
    return lambda: sparse_lu_factor(a).solve(b)


# -- Stiff equations with a record ------------------------------------------------


@case("ode/stiff_recorded")
def _stiff_recorded() -> Callable[[], Any]:
    """Prepare the reaction of Robertson with recorded rates."""
    from uncertis.numerics.ode.stiff import integrate_stiff

    def rates(t: Any, y: Any) -> tuple[Any, ...]:
        slow, fast, square = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
        return (fast - slow, slow - fast - square, square)

    rhs = _repeated(rates, 3)
    return lambda: integrate_stiff(rhs, (1.0, 0.0, 0.0), (0.0, 1e4)).states


@case("ode/stiff_reactions")
def _stiff_reactions() -> Callable[[], Any]:
    """Prepare two substances that react and spread on a line of ten points."""
    from uncertis.numerics.ode.stiff import integrate_stiff

    n, spread = 10, 0.02 * 11**2

    def rates(t: Any, y: Any) -> tuple[Any, ...]:
        u, v = (1.0, *y[:n], 1.0), (3.0, *y[n:], 3.0)
        first, second = [], []
        for k in range(1, n + 1):
            turn = u[k] * u[k] * v[k]
            move = spread * (u[k - 1] - 2.0 * u[k] + u[k + 1])
            first.append(1.0 + turn - 4.0 * u[k] + move)
            move = spread * (v[k - 1] - 2.0 * v[k] + v[k + 1])
            second.append(3.0 * u[k] - turn + move)
        return (*first, *second)

    start = [1.0 + math.sin(2.0 * math.pi * k / 11) for k in range(1, n + 1)]
    rhs = _repeated(rates, 2 * n)
    return lambda: integrate_stiff(rhs, (*start, *([3.0] * n)), (0.0, 5.0)).states


# -- Taylor models ----------------------------------------------------------------


@case("verified/taylor_products")
def _taylor_products() -> Callable[[], Any]:
    """Prepare products of polynomials of degree six in three variables with errors."""
    from uncertis.numerics.verified import Interval, taylor_model_variables

    box = [Interval(-0.1, 0.1), Interval(0.9, 1.1), Interval(-0.2, 0.3)]

    def run() -> Any:
        x, y, z = taylor_model_variables(box, 6)
        value = 1.0 + x * y + z
        for _ in range(4):
            value = value * (x - 0.5 * z * y) + y
        bound = value.bound()
        return bound.lo, bound.hi

    return run


# -- Measurement -------------------------------------------------------------------


@dataclass(frozen=True)
class Timing:
    """Seconds per call and the digest of the result of one case."""

    best: float
    median: float
    calls: int
    digest: str


def measure(prepare: Case, repeats: int, budget: float) -> Timing:
    """Time one case; a round lasts about ``budget`` seconds or one call."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call = prepare()
        result = digest(call())
        started = time.perf_counter()
        call()
        once = time.perf_counter() - started
        calls = max(1, int(budget / max(once, 1e-9)))
        rounds = []
        for _ in range(repeats):
            started = time.perf_counter()
            for _ in range(calls):
                call()
            rounds.append((time.perf_counter() - started) / calls)
    return Timing(min(rounds), statistics.median(rounds), calls, result)


def environment() -> dict[str, str]:
    """Return what the times and digests depend on."""
    kernels = "absent"
    with contextlib.suppress(ImportError):
        from uncertis.core import kernels as layer

        kernels = layer.kernel_report().state
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "system": platform.system(),
        "kernels": kernels,
    }


def comparison(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Return one line per case that both files hold."""
    lines = []
    same_python = (
        old["environment"]["python"].rsplit(".", 1)[0]
        == new["environment"]["python"].rsplit(".", 1)[0]
    )
    for name, after in new["cases"].items():
        before = old["cases"].get(name)
        if before is None:
            continue
        verdict = "not compared"
        if same_python:
            verdict = (
                "same bits" if before["digest"] == after["digest"] else "DIFFERENT"
            )
        lines.append(
            f"{name:34s} {1e6 * before['best']:12.2f} {1e6 * after['best']:12.2f} us"
            f" {before['best'] / after['best']:8.2f}x  {verdict}"
        )
    return lines


def main(arguments: list[str] | None = None) -> int:
    """Run the cases; return 1 if a digest differs from the older file."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, help="write the results to this file")
    parser.add_argument("--against", type=Path, help="compare with this file")
    parser.add_argument(
        "--only", nargs="*", default=[""], help="cases whose name contains one of these"
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--budget", type=float, default=0.02, help="seconds per round")
    options = parser.parse_args(arguments)
    _dense_cases()
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "environment": environment(),
        "repeats": options.repeats,
        "cases": {},
    }
    for name in sorted(CASES):
        if not any(part in name for part in options.only):
            continue
        try:
            found = measure(CASES[name], options.repeats, options.budget)
        except ImportError as error:  # An older library does not have everything.
            print(f"{name:34s} left out: {error}", file=sys.stderr)
            continue
        report["cases"][name] = {
            "best": found.best,
            "median": found.median,
            "calls": found.calls,
            "digest": found.digest,
        }
        if options.against is None:
            print(f"{name:34s} {1e6 * found.best:12.2f} us  {found.digest}")
    if options.out:
        options.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if options.against is None:
        return 0
    lines = comparison(json.loads(options.against.read_text("utf-8")), report)
    print("\n".join(lines))
    return int(any("DIFFERENT" in line for line in lines))


if __name__ == "__main__":
    sys.exit(main())
