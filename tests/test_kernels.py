"""Compiled kernels return the bits of the functions they stand in for (ADR-0701).

Most tests need the compiled module and are skipped without it. To build it in place:
``UNCERTIS_COMPILED=1 python -m pip install -e .``.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import importlib
import importlib.util
import inspect
import math
import os
import pickle
import platform
import random
import re
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import weakref
from collections.abc import Callable, Sequence
from decimal import Decimal
from fractions import Fraction
from functools import partial
from operator import mul
from pathlib import Path
from typing import Any
from unittest import mock

import chain_helpers
import law_helpers
import loop_helpers
import matrix_helpers
import series_helpers
import solver_helpers
import sparse_helpers
from native_calls import Calls

from uncertis.core import kernels
from uncertis.core.kernels import (
    KernelMismatchError,
    compiled,
    kernel_report,
    use_kernels,
)
from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.linalg import dense
from uncertis.numerics.linalg.svd import (
    _rotated_columns,
    singular_value_decomposition,
)
from uncertis.numerics.verified import Interval, compiled_enclosure
from uncertis.stats.descriptive.descriptive import (
    _scaled_moments,
    _squared_spread,
    standard_deviation,
)
from uncertis.uq.surrogates import gaussian_process

ROOT = Path(__file__).resolve().parents[1]
MODULE: Any = kernels.compiled_module("wrap")
needs_kernels = unittest.skipIf(MODULE is None, "the compiled kernels are not built")

Make = Callable[[random.Random], tuple[Any, ...]]


def load_users() -> None:
    """Import all modules with a compiled function.

    A package loads its modules when they are used (ADR-0712), and a kernel is known
    only after its function is.
    """
    source = ROOT / "src"
    for path in sorted(source.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "core.kernels import" in text or "core._draws import" in text:
            names = path.relative_to(source).with_suffix("").parts
            importlib.import_module(".".join(names).removesuffix(".__init__"))


class Heavy(float):
    """A float of another type; its operations could be redefined."""


def bits(value: Any) -> Any:
    """Return a nested result with types and with floats in hexadecimal notation."""
    if isinstance(value, float):
        return type(value).__name__, "nan" if value != value else value.hex()
    if isinstance(value, Interval):
        return "interval", value.lo.hex(), value.hi.hex()
    if isinstance(value, list | tuple):
        return type(value).__name__, *map(bits, value)
    # An iterator that is passed through has an address, not a value.
    return type(value).__name__, "" if hasattr(value, "__next__") else repr(value)


def outcome(call: Callable[[], Any]) -> Any:
    """Return the bits of a result, or the error with its text."""
    try:
        return bits(call())
    except (KernelMismatchError, NameError):
        raise
    except Exception as error:
        if isinstance(error, AttributeError) and str(error).startswith("module "):
            raise  # A misspelled function would fail in the same way in all modes.
        return "raised", type(error).__name__, str(error)


def number(stream: random.Random) -> float:
    """Return a number; one in five is far from one, one in twenty is zero."""
    if stream.random() < 0.05:
        return stream.choice((0.0, -0.0))
    spread = 40 if stream.random() < 0.2 else 0
    return stream.gauss(0.0, 1.0) * 10.0 ** stream.randint(-spread, spread)


def vector(stream: random.Random, size: int) -> tuple[float, ...]:
    """Return a random vector."""
    return tuple(number(stream) for _ in range(size))


def matrix(stream: random.Random, rows: int, columns: int) -> Any:
    """Return a random matrix; its rows are tuples or lists."""
    found = [vector(stream, columns) for _ in range(rows)]
    return tuple(found) if stream.random() < 0.7 else [list(row) for row in found]


def positive(stream: random.Random, size: int) -> Any:
    """Return a symmetric matrix; one in five is not positive definite."""
    root = [[stream.gauss(0.0, 1.0) for _ in range(size)] for _ in range(size)]
    shift = stream.choice((0.1, 1.0, 1e-6, 1e3, -0.5))
    return tuple(
        tuple(
            math.fsum(map(mul, a, b)) + (shift if i == j else 0.0)
            for j, b in enumerate(root)
        )
        for i, a in enumerate(root)
    )


def triangle(stream: random.Random, size: int, *, upper: bool = False) -> Any:
    """Return a triangular matrix with a diagonal that is not zero."""
    return tuple(
        tuple(
            stream.uniform(0.5, 2.0)
            if i == j
            else stream.gauss(0.0, 1.0)
            if (j > i) == upper
            else 0.0
            for j in range(size)
        )
        for i in range(size)
    )


def interval(stream: random.Random) -> Interval:
    """Return an interval, sometimes a point, a half line or one that touches zero."""
    a, b = sorted((number(stream), number(stream)))
    kind = stream.randrange(12)
    if kind == 0:
        return Interval(a, math.inf)
    if kind == 1:
        return Interval(-math.inf, b)
    if kind == 2:
        return Interval(a, a)
    if kind == 3:
        return Interval(0.0, abs(b))
    return Interval(a, b)


def factor(stream: random.Random) -> Any:
    """Return an interval, a float or an integer."""
    return stream.choice((interval, number, lambda s: s.randint(-9, 9)))(stream)


def size(stream: random.Random) -> int:
    """Return a size that needs the scalar path, the lanes, or both."""
    return stream.choice((1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23))


def length(stream: random.Random) -> int:
    """Return the length of a vector, sometimes one that needs memory from the heap."""
    return stream.choice((size(stream), size(stream), 32, 33, 70))


def pair(stream: random.Random) -> tuple[Any, ...]:
    """Return two vectors of the same length."""
    n = length(stream)
    return vector(stream, n), vector(stream, n)


def extreme(stream: random.Random) -> float:
    """Return a number of any size; a third of them lie at one of the two ends."""
    kind = stream.randrange(6)
    if kind == 0:
        return stream.randrange(-9, 10) * 5e-324
    if kind == 1:
        return stream.uniform(-1.0, 1.0) * sys.float_info.max
    return number(stream)


def one_vector(stream: random.Random) -> tuple[Any, ...]:
    """Return a vector."""
    return (vector(stream, length(stream)),)


def square_and_vector(make: Callable[..., Any], **known: Any) -> Make:
    """Return a maker of a square matrix and a vector."""

    def made(stream: random.Random) -> tuple[Any, ...]:
        n = size(stream)
        return make(stream, n, **known), vector(stream, n)

    return made


def of_size(make: Callable[..., Any], *rest: Any) -> Make:
    """Return a maker of one argument with a random size, and constant ones."""
    return lambda stream: (make(stream, size(stream)), *rest)


def rectangle(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix."""
    return (matrix(stream, size(stream), size(stream)),)


def tall(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix with at least as many rows as columns."""
    n = size(stream)
    return (matrix(stream, n + stream.randrange(4), n),)


def chain(stream: random.Random) -> tuple[Any, ...]:
    """Return two matrices that can be multiplied."""
    m, n = size(stream), size(stream)
    return matrix(stream, m, n), matrix(stream, n, size(stream))


def framed(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix and a square matrix between it and its transpose."""
    n = size(stream)
    return matrix(stream, size(stream), n), matrix(stream, n, n)


def columns(stream: random.Random) -> tuple[Any, ...]:
    """Return columns for the rotations of the singular value decomposition."""
    n = size(stream) % 9 + 1
    found = [list(vector(stream, n + stream.randrange(3))) for _ in range(n)]
    length = len(found[0])
    found = [(row * 4)[:length] for row in found]
    return found, 1e-14, stream.choice((60, 1)), stream.choice((0, 3, 40))


def solve(stream: random.Random) -> tuple[Any, ...]:
    """Return a linear system, sometimes singular, and a floor for the pivots."""
    n = size(stream)
    # Entries of very different sizes make most large matrices singular.
    entry = number if stream.random() < 0.3 else lambda s: s.gauss(0.0, 1.0)
    left = [[entry(stream) for _ in range(n)] for _ in range(n)]
    if n > 1 and stream.random() < 0.1:
        left[-1] = [2.0 * v for v in left[0]]
    return tuple(map(tuple, left)), vector(stream, n), stream.choice((0.0, 1e-300))


def with_many(make: Make) -> Make:
    """Return a maker with several right-hand sides, or none, instead of one."""

    def made(stream: random.Random) -> tuple[Any, ...]:
        first, side, *rest = make(stream)
        many = stream.choice((0, 1, 2, 4, 5, 8, 9, 16, 21))
        sides = tuple(vector(stream, len(side)) for _ in range(many))
        return first, sides if stream.random() < 0.5 else list(sides), *rest

    return made


def interval_rows(stream: random.Random) -> tuple[Any, ...]:
    """Return the factors of an inner product of intervals."""
    n = size(stream)
    return [factor(stream) for _ in range(n)], [interval(stream) for _ in range(n)]


def interval_matrices(stream: random.Random) -> tuple[Any, ...]:
    """Return two matrices whose product is made of intervals."""
    m, n, k = (stream.randint(1, 4) for _ in range(3))
    left = [[factor(stream) for _ in range(n)] for _ in range(m)]
    return left, [[interval(stream) for _ in range(k)] for _ in range(n)]


def training(stream: random.Random) -> tuple[Any, Any, float, float, str]:
    """Return points, length scales, two variances and the name of a kernel function."""
    n, d = size(stream), stream.randint(1, 4)
    points = tuple(tuple(stream.uniform(-2.0, 2.0) for _ in range(d)) for _ in range(n))
    scales = tuple(stream.uniform(0.2, 3.0) for _ in range(d))
    noise = stream.choice((1e-10, 1e-6, 0.1))
    return (
        points,
        scales,
        stream.uniform(0.1, 5.0),
        noise,
        stream.choice(gaussian_process.KERNELS),
    )


def likelihood(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of the likelihood of a Gaussian process."""
    points, *rest = training(stream)
    return points, tuple(stream.gauss(0.0, 1.0) for _ in points), *rest


def covariances(stream: random.Random) -> tuple[Any, ...]:
    """Return a point and the training points."""
    points, scales, signal, _, family = training(stream)
    point = tuple(stream.uniform(-3.0, 3.0) for _ in scales)
    return family, point, points, scales, signal


def growing(rows: Any) -> list[list[float]]:
    """Return the lower triangle as rows of growing length."""
    return [list(row[: i + 1]) for i, row in enumerate(rows)]


def conditioned(stream: random.Random) -> tuple[Any, ...]:
    """Return the rows of a positive matrix and a factor."""
    n = size(stream)
    return growing(positive(stream, n)), triangle(stream, n)


ONE_INTERVAL: Make = lambda stream: (interval(stream),)  # noqa: E731
WITH_FACTOR: Make = lambda stream: (interval(stream), factor(stream))  # noqa: E731

#: A maker of arguments for every kernel.
ARGUMENTS: dict[str, Make] = {
    "finite_sample": one_vector,
    "as_vector": one_vector,
    "vector_of_size": lambda s: (v := vector(s, length(s)), len(v), "x"),
    "exact_sums": lambda s: ([extreme(s) for _ in range(length(s))],),
    "as_matrix": rectangle,
    "symmetrize": of_size(positive),
    "dot": pair,
    "dot_unchecked": pair,
    "rounded_sum": one_vector,
    "plain_dot": pair,
    "euclidean_norm": one_vector,
    "norm": lambda s: (vector(s, s.choice((0, 1, 2, 3, 15, 16, 17, 40))),),
    "matvec": lambda s: (matrix(s, size(s), n := size(s)), vector(s, n)),
    "matmul": chain,
    "sandwich": framed,
    "quadratic_form": square_and_vector(positive),
    "cholesky": of_size(positive),
    "solve_lower": square_and_vector(triangle),
    "solve_upper": square_and_vector(triangle, upper=True),
    "cholesky_solve": square_and_vector(triangle),
    "solve_lower_many": with_many(square_and_vector(triangle)),
    "solve_upper_many": with_many(square_and_vector(triangle, upper=True)),
    "cholesky_solve_many": with_many(square_and_vector(triangle)),
    "lu_solve_many": with_many(solve),
    "inverse_spd": of_size(positive),
    "inverse_from_cholesky": of_size(triangle),
    "lu_solve": solve,
    "lu_diagonal": lambda s: solve(s)[:1],
    "symmetric_eigen": of_size(positive),
    "reflected_columns": tall,
    "rotated_columns": columns,
    "gp_likelihood": likelihood,
    "gp_covariances": covariances,
    "gp_matrix": training,
    "gp_factor": lambda s: (growing(positive(s, size(s))),),
    "gp_inverse_columns": lambda s: (growing(triangle(s, size(s))),),
    "gp_condition": conditioned,
    "interval_neg": ONE_INTERVAL,
    "interval_square": ONE_INTERVAL,
    "interval_abs": ONE_INTERVAL,
    "interval_dot": interval_rows,
    "interval_product": interval_matrices,
    **{f"interval_{k}": WITH_FACTOR for k in "add sub rsub mul div rdiv".split()},
    **sparse_helpers.MAKERS,
    **loop_helpers.MAKERS,
    **law_helpers.MAKERS,
    **chain_helpers.MAKERS,
    **matrix_helpers.MAKERS,
    **solver_helpers.MAKERS,
    **series_helpers.MAKERS,
}
#: Number of the last arguments that are not spoiled. The largest degree of a polynomial
#: is one: with 2**60 the Python function would not end.
UNTOUCHED = {
    "basis_row": 1,
    **law_helpers.UNTOUCHED,
    **chain_helpers.UNTOUCHED,
    **matrix_helpers.UNTOUCHED,
    **solver_helpers.UNTOUCHED,
    **series_helpers.UNTOUCHED,
}
#: Values that a kernel leaves to the Python function, or that end near its limits.
SPECIAL: tuple[Any, ...] = (
    *(0.0, -0.0, math.inf, -math.inf, math.nan, 5e-324, 1e-310, 2.0**-537, 1e200),
    *(-1e308, 1.7976931348623157e308, 2.0**500, 2.0**499),
    *(1, -7, 2**60, 10**400, True, Heavy(1.5), Fraction(1, 3), Decimal("0.1")),
    *(None, "1.0", 1j),
)


def spoiled(stream: random.Random, value: Any) -> Any:
    """Return a nested argument with one change of a value, a length or a type."""
    if type(value) is int and stream.random() < 0.7:
        return stream.randrange(-1, 24)  # Another place, often one that is there.
    if not isinstance(value, list | tuple) or (not value and stream.random() < 0.5):
        return stream.choice(SPECIAL)
    kind = stream.randrange(8)
    if kind == 0:
        return value[:-1]
    if kind == 1:
        return iter(value)
    if kind == 2:
        return tuple(value) if isinstance(value, list) else list(value)
    if not value:
        return value
    at = stream.randrange(len(value))
    changed = [spoiled(stream, v) if k == at else v for k, v in enumerate(value)]
    return type(value)(changed)


#: Exponents of two that carry numbers of ordinary size to the ends of the range.
SHIFTS = (-1074, -1060, -1040, -1022, -1000, -700, -540, -500, 0, 500, 540, 900, 1000)


def shifted(
    stream: random.Random, value: Any, shifts: Sequence[int], share: float
) -> Any:
    """Return a nested argument, some of its floats multiplied by powers of two."""
    if type(value) is float:
        shift = stream.choice(shifts) if stream.random() < share else 0
        found = value * 2.0 ** (shift // 2) * 2.0 ** (shift - shift // 2)
        return found if math.isfinite(found) else value
    if type(value) in (list, tuple):
        return type(value)([shifted(stream, v, shifts, share) for v in value])
    return value


def far(make: Make, seed: int, untouched: int = 0) -> tuple[Any, ...]:
    """Return arguments near the ends of the range of floats, but not the last ones.

    All numbers of an argument have the same size, or some of them another one.
    """
    stream = random.Random(seed)
    found = list(make(stream))
    kind, common = stream.randrange(3), (stream.choice(SHIFTS),)
    for at in range(len(found) - untouched):
        if kind == 2:
            share = stream.choice((0.0, 0.05, 0.3, 1.0))
            found[at] = shifted(stream, found[at], SHIFTS, share)
        else:
            own = (stream.choice(SHIFTS),)
            found[at] = shifted(stream, found[at], own if kind else common, 1.0)
    return tuple(found)


def made(make: Make, seed: int) -> tuple[Any, ...]:
    """Return the arguments that belong to a seed, new ones at every call."""
    return make(random.Random(seed))


def wrong(make: Make, seed: int, untouched: int = 0) -> tuple[Any, ...]:
    """Return arguments of which one is spoiled, but none of the last ones."""
    stream = random.Random(seed)
    found = list(make(stream))
    at = stream.randrange(len(found) - untouched)
    # The first operand of a method is an interval by definition.
    if at or not isinstance(found[0], Interval):
        found[at] = spoiled(stream, found[at])
    return tuple(found)


@needs_kernels
class SameResults(unittest.TestCase):
    """Every wrapped function with its kernel, without it, and checked."""

    @classmethod
    def setUpClass(cls) -> None:
        """Import the functions first."""
        load_users()

    def compare(self, wrapper: Any, make: Callable[[], tuple[Any, ...]]) -> Any:
        """Call a function in all three modes with arguments of their own."""
        with use_kernels("off"):
            expected = outcome(lambda: wrapper(*make()))
        for mode in ("on", "check"):
            with use_kernels(mode):
                self.assertEqual(outcome(lambda: wrapper(*make())), expected)
        return expected

    def test_every_kernel_has_a_user_and_arguments(self) -> None:
        """No kernel is there without a function and without a test."""
        names = set(MODULE.kernel_names())
        excluded = kernels._layer.excluded
        used = names - excluded
        self.assertEqual({w.kernel for w in MODULE.wrappers}, used)
        usual = platform.machine() == "x86_64" and "GCC" in sys.version
        if usual and MODULE.SOURCES is not None:  # None: it was changed on purpose.
            self.assertEqual(excluded, set())  # Nothing differs from Python here.
        if not kernels._layer.different:  # The functions behind them are the same.
            self.assertFalse(excluded & kernels._WITH_DRAWS)
            self.assertFalse(excluded & kernels._WITH_NORMAL_QUANTILES)
        self.assertEqual(set(ARGUMENTS), names - {"finite_real"})

    def test_every_kernel_on_ordinary_arguments(self) -> None:
        """The kernel answers and returns the same bits."""
        for wrapper in MODULE.wrappers:
            if wrapper.kernel not in ARGUMENTS:
                continue
            make = ARGUMENTS[wrapper.kernel]
            taken = wrapper.taken
            with self.subTest(kernel=wrapper.kernel, module=wrapper.__module__):
                for seed in range(150):
                    self.compare(wrapper, partial(made, make, seed))
                # Some arguments are errors, which the function has to report.
                self.assertGreater(wrapper.taken - taken, 60)

    def test_every_kernel_on_spoiled_arguments(self) -> None:
        """Wrong types, lengths and values give the same result or the same error."""
        for wrapper in MODULE.wrappers:
            if wrapper.kernel not in ARGUMENTS:
                continue
            make = ARGUMENTS[wrapper.kernel]
            # Integers are places in arrays, and there are many ways to get them wrong.
            seeds = 2_000 if wrapper.kernel.startswith("sparse") else 300
            with self.subTest(kernel=wrapper.kernel, module=wrapper.__module__):
                kept = UNTOUCHED.get(wrapper.kernel, 0)
                for seed in range(seeds):
                    self.compare(wrapper, partial(wrong, make, seed, kept))

    def test_every_kernel_near_the_ends_of_the_range(self) -> None:
        """Very small and very large numbers give the same bits or the same error."""
        for wrapper in MODULE.wrappers:
            if wrapper.kernel not in ARGUMENTS:
                continue
            make = ARGUMENTS[wrapper.kernel]
            with self.subTest(kernel=wrapper.kernel, module=wrapper.__module__):
                kept = UNTOUCHED.get(wrapper.kernel, 0)
                for seed in range(150):
                    self.compare(wrapper, partial(far, make, seed, kept))

    def test_the_check_of_one_number(self) -> None:
        """A float comes back as it is; everything else is decided in Python."""
        for value in (0.5, -0.0, 5e-324, *SPECIAL):
            with self.subTest(value=repr(value)[:20]):
                self.compare(
                    lambda v: dense.require_finite_real(v, name="x"),
                    lambda v=value: (v,),
                )

    def test_keyword_arguments(self) -> None:
        """Kernels know some keywords; the others go to the function."""
        stream = random.Random(5)
        a = positive(stream, 6)
        skew = tuple(
            tuple(v * (1.0 + 1e-13 * (i > j)) for j, v in enumerate(row))
            for i, row in enumerate(a)
        )
        calls: list[Callable[[], Any]] = [
            lambda: dense.cholesky(matrix=a),
            lambda: dense.cholesky(a, symmetry_tolerance=None),
            lambda: dense.cholesky(skew, symmetry_tolerance=1e-9),
            lambda: dense.cholesky(skew, symmetry_tolerance=1e-15),
            lambda: dense.symmetric_eigen(a, tolerance=1e-6),
            lambda: dense.symmetric_eigen(a, tolerance=math.inf),
            lambda: dense.symmetric_eigen(a, tolerance=-1.0),
            lambda: dense.symmetric_eigen(a, max_sweeps=1),
            lambda: dense.symmetric_eigen(a, max_sweeps=0, tolerance=1e-14),
            lambda: dense.symmetrize(skew, relative_tolerance=1e-9),
            lambda: dense.symmetrize(skew, relative_tolerance=1e-15),
            lambda: dense.symmetrize(a, name="covariance"),
            lambda: dense.as_matrix(a, square=True),
            lambda: dense.as_matrix(a[:3], square=True, name="design"),
            lambda: dense.as_vector((1.0, math.nan), name="weights"),
            lambda: dense.dot((1.0,), right=(2.0,)),
            lambda: dense.dot((1.0,), (2.0,), (3.0,)),  # type: ignore[call-arg]
            lambda: dense.dot(),  # type: ignore[call-arg]
        ]
        for k, call in enumerate(calls):
            with self.subTest(call=k):
                with use_kernels("off"):
                    expected = outcome(call)
                for mode in ("on", "check"):
                    with use_kernels(mode):
                        self.assertEqual(outcome(call), expected)

    def test_an_iterator_is_not_used_up(self) -> None:
        """A kernel that steps aside has not touched the argument."""
        with use_kernels("on"):
            self.assertEqual(dense.as_vector(iter([1.0, 2.0])), (1.0, 2.0))
            self.assertEqual(
                dense.as_matrix(iter([iter([1.0]), iter([2.0])])), ((1.0,), (2.0,))
            )

    def test_large_products_in_several_threads(self) -> None:
        """Large work runs without the lock of the interpreter."""
        stream = random.Random(7)
        jobs = [
            (matrix(stream, 70, 60), matrix(stream, 60, 50), positive(stream, 40))
            for _ in range(4)
        ]
        with use_kernels("off"):
            expected = [
                outcome(lambda j=j: (dense.matmul(j[0], j[1]), dense.cholesky(j[2])))
                for j in jobs
            ]
        found: list[Any] = [None] * len(jobs)

        def work(k: int) -> None:
            a, b, c = jobs[k]
            for _ in range(5):
                found[k] = outcome(lambda: (dense.matmul(a, b), dense.cholesky(c)))

        with use_kernels("on"):
            threads = [
                threading.Thread(target=work, args=(k,)) for k in range(len(jobs))
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(found, expected)


@needs_kernels
class Edges(unittest.TestCase):
    """Arguments that random numbers do not hit."""

    def same(self, call: Callable[[], Any]) -> None:
        """Compare all modes; there has to be a result."""
        with use_kernels("off"):
            expected = outcome(call)
        self.assertNotEqual(expected[0], "raised", expected)
        for mode in ("on", "check"):
            with self.subTest(mode=mode), use_kernels(mode):
                self.assertEqual(outcome(call), expected)

    def test_pivots_of_the_same_size(self) -> None:
        """The first one is taken; the signs decide what follows."""
        for a in (
            ((1.0, 2.0, 0.1), (-1.0, 3.0, 0.7), (1.0, -5.0, 0.3)),
            ((0.5, 1.0, 0.3), (0.3, 0.1, 0.9), (-0.5, 0.7, 0.2)),
        ):
            with self.subTest(matrix=a):
                self.same(lambda a=a: dense._lu_diagonal(a))
                self.same(lambda a=a: dense.lu_solve(a, (0.1, 0.2, 0.3)))

    def test_matrices_without_anything_to_do(self) -> None:
        """Zeros, one entry, and columns that are orthogonal already."""
        zero = ((0.0, 0.0), (0.0, 0.0))
        diagonal = ((2.0, 0.0), (0.0, 2.0))
        for a in (zero, diagonal, ((3.0,),), ((-0.0, 0.0), (0.0, 1.0))):
            with self.subTest(matrix=a):
                self.same(lambda a=a: dense.symmetric_eigen(a))
                self.same(lambda a=a: singular_value_decomposition(a))
                self.same(lambda a=a: dense.determinant(a))
                self.same(lambda a=a: dense.matmul(a, a))

    def test_eigenvalues_below_the_normal_range(self) -> None:
        """Some libraries do not round these products as Python does."""
        ordinary = ((1.0, 0.5), (0.5, 2.0))
        small = ((1e-310, 2e-311), (2e-311, 3e-310))
        for a in (ordinary, ((1e300, 1e-12), (1e-12, 3e-12)), small):
            with self.subTest(matrix=a):
                self.same(lambda a=a: dense.symmetric_eigen(a))
                answer = MODULE.attempt("symmetric_eigen", a)
                self.assertEqual(answer is NotImplemented, a is not ordinary)

    def test_deviations_below_the_normal_range(self) -> None:
        """The power of two that makes them ordinary numbers is no float itself."""
        for exponent in (-969, -970, -971, -972, -973, -1000, -1021, -1022):
            sample = [math.ldexp(1.0 + k * 2.0**-52, exponent) for k in (0, 0, 0, 1)]
            with self.subTest(exponent=exponent):
                self.same(lambda x=sample: _squared_spread(tuple(x)))
                self.same(lambda x=sample: _scaled_moments(tuple(x)))
                expected = math.ldexp(1.0, exponent - 53)  # exactly half a last place
                for mode in ("off", "on"):
                    with use_kernels(mode):
                        self.assertEqual(standard_deviation(sample, ddof=1), expected)

    def test_columns_that_are_rounding_errors(self) -> None:
        """Their rotations would go on for ever; from a certain sweep they are zero."""
        stream = random.Random(3)
        for size in (6, 12):
            u = [stream.gauss(0.0, 1.0) for _ in range(size)]
            v = [stream.gauss(0.0, 1.0) for _ in range(size)]
            a = tuple(tuple(x * y / 3.0 for y in v) for x in u)
            columns = [list(row) for row in zip(*a, strict=True)]
            with self.subTest(size=size):
                self.same(lambda a=a: singular_value_decomposition(a))
                for late in (1, 2, 3):
                    self.same(
                        lambda c=columns, n=late: _rotated_columns(c, 1e-15, 60, n)
                    )


@needs_kernels
class RoundedOnce(unittest.TestCase):
    """The sum of products and the test that decides its last bit."""

    def hard(self, stream: random.Random) -> tuple[list[float], list[float]]:
        """Return products whose sum cancels, or lies on or beside a tie."""
        n = stream.randint(1, 60)
        x = [stream.gauss(0.0, 1.0) * 2.0 ** stream.randint(-60, 60) for _ in range(n)]
        y = [stream.gauss(0.0, 1.0) * 2.0 ** stream.randint(-60, 60) for _ in range(n)]
        kind = stream.randrange(6)
        if kind == 0:  # everything cancels except one small product
            x, y = [*x, *x, 1.0], [*y, *(-v for v in y), 2.0 ** -stream.randint(1, 900)]
        elif kind == 1:  # a tie, broken by a number far below
            e = stream.randint(-200, 200)
            x = [1.0, 1.0, stream.choice((0.0, 1.0, -1.0))]
            y = [2.0**e, 2.0 ** (e - 53), 2.0 ** (e - stream.randint(100, 160))]
        elif kind == 2:  # near the smallest numbers
            x = [v * 2.0**-480 for v in x]
            y = [v * 2.0**-480 for v in y]
        elif kind == 3:  # ties in the last addition
            x = [float(stream.randint(-3, 3)) for _ in range(n)]
            y = [2.0 ** -stream.randint(50, 56) for _ in range(n)]
            x, y = [*x, 1.0], [*y, 1.0]
        elif kind == 4:  # the errors of the additions are left
            total = 0.0
            for v, w in zip(x, y, strict=True):
                total += v * w
            x, y = [*x, -total], [*y, 1.0]
        order = list(range(len(x)))
        stream.shuffle(order)
        return [x[k] for k in order], [y[k] for k in order]

    def test_against_fsum(self) -> None:
        """All ways return the sum of the rounded products, rounded once."""
        stream, decided, later = random.Random(11), 0, 0
        for _ in range(20_000):
            x, y = self.hard(stream)
            expected = math.fsum(map(mul, x, y))
            for way in (0, 1, 5):
                self.assertEqual(MODULE.sum_products(x, y, way)[0], expected)
            self.assertTrue(MODULE.sum_products(x, y, 5)[1])
            value, sure = MODULE.sum_products(x, y, 2)
            if sure:
                decided += 1
                self.assertEqual(value, expected)
            value, still = MODULE.sum_products(x, y, 4)
            if still:
                later += not sure
                self.assertEqual(value, expected)
        self.assertGreater(decided, 5_000)
        self.assertLess(decided, 15_000)
        self.assertGreater(later, 2_500)  # Twice the digits decide what cancels.

    def test_comparison_with_a_limit(self) -> None:
        """A sum is called small only if it is; otherwise it has every digit."""
        stream, called = random.Random(13), 0
        for _ in range(20_000):
            x, y = self.hard(stream)
            expected = math.fsum(map(mul, x, y))
            size = abs(expected)
            limit = stream.choice(
                (0.0, math.nextafter(size, 0.0), size, 1.99 * size, 2.01 * size, -1.0)
            )
            value, small = MODULE.sum_products(x, y, 3, limit)
            if small:
                called += 1
                self.assertLessEqual(size, limit)
            else:
                self.assertEqual(value, expected)
            # Terms that cancel are no reason to look at more digits than needed.
            noise = 2.0**-48 * sum(abs(v * w) for v, w in zip(x, y, strict=True))
            self.assertTrue(MODULE.sum_products(x, y, 3, 2.01 * size + noise)[1])
        self.assertGreater(called, 2_000)

    def test_one_and_two_products(self) -> None:
        """A single addition needs no test, whatever its last digit is."""
        stream = random.Random(14)
        for _ in range(5_000):
            y = [stream.randint(-9, 9) * 2.0 ** -stream.randint(49, 55), 1.0]
            y = y[: stream.randint(1, 2)]
            expected = math.fsum(y)
            self.assertEqual(MODULE.sum_products([1.0] * len(y), y, 0)[0], expected)
        for y in ([-0.0], [-0.0, -0.0], [1.0, -1.0]):
            value = MODULE.sum_products([1.0] * len(y), y, 0)[0]
            self.assertEqual(math.copysign(1.0, value), 1.0)
            self.assertEqual(math.copysign(1.0, math.fsum(y)), 1.0)

    def test_the_order_does_not_matter(self) -> None:
        """The same products in another order."""
        stream = random.Random(12)
        for _ in range(500):
            x, y = self.hard(stream)
            first = MODULE.sum_products(x, y, 0)[0]
            self.assertEqual(MODULE.sum_products(x[::-1], y[::-1], 0)[0], first)

    def test_a_tie_is_not_decided_by_the_quick_test(self) -> None:
        """Half a unit in the last place needs the exact sum."""
        half = 2.0**-53
        self.assertEqual(MODULE.sum_products([1.0, half], [1.0, 1.0], 2)[1], False)
        self.assertEqual(MODULE.sum_products([1.0, half], [1.0, 1.0], 0)[0], 1.0)
        above = [1.0, half, 2.0**-120]
        self.assertEqual(MODULE.sum_products(above, [1.0] * 3, 0)[0], 1.0 + 2.0**-52)

    def test_sums_inside_of_products_and_solves(self) -> None:
        """Eight sums side by side have a bound for the errors of their own."""
        stream = random.Random(15)
        for _ in range(1_500):
            x, y = self.hard(stream)
            n = len(x)
            sides = tuple(
                tuple(v * 2.0 ** stream.randint(-9, 9) for v in y) for _ in range(9)
            )
            expected = [math.fsum(map(mul, x, side)) for side in sides]
            found = dense.matmul((x,), dense.transpose(sides))
            self.assertEqual(list(found[0]), expected)
            # The first n unknowns are the numbers of a side, the last one is the sum.
            unit = [[float(i == j) for j in range(n)] + [0.0] for i in range(n)]
            lower = [*unit, [*x, 1.0]]
            solved = dense.solve_lower_many(lower, [[*side, 0.0] for side in sides])
            self.assertEqual([-found[-1] for found in solved], expected)
            upper = [row[::-1] for row in lower[::-1]]
            solved = dense.solve_upper_many(upper, [[0.0, *side] for side in sides])
            again = [math.fsum(map(mul, reversed(x), side)) for side in sides]
            self.assertEqual([-found[0] for found in solved], again)

    def test_tiny_weights_and_large_numbers(self) -> None:
        """The bound for eight sums side by side does not vanish with the weights.

        The four terms are a number, half a unit in its last place, and a rest far
        below, beside a pair that cancels. Only the exact sum sees the rest.
        """
        terms = (2.0**490, 2.0**430, 2.0**377, 2.0**324, -(2.0**490))
        for weight in (1.0, 2.0**-1000, 2.0**-1040):
            above = 2.0**430 * weight * (1.0 + 2.0**-52)
            with self.subTest(weight=weight):
                sides = tuple((v,) * 9 for v in terms)
                found = dense.matmul(((weight,) * 5,), sides)
                self.assertEqual(found, ((above,) * 9,))
                unit = [[float(i == j) for j in range(6)] for i in range(5)]
                lower = [*unit, [*(weight,) * 5, 1.0]]
                solved = dense.solve_lower_many(lower, [[*terms, 0.0]] * 9)
                self.assertEqual([x[-1] for x in solved], [-above] * 9)
                upper = [row[::-1] for row in lower[::-1]]
                solved = dense.solve_upper_many(upper, [[0.0, *terms[::-1]]] * 9)
                self.assertEqual([x[0] for x in solved], [-above] * 9)

    def test_moderate_numbers_only(self) -> None:
        """The error analysis needs products that stay finite."""
        with self.assertRaisesRegex(ValueError, "moderate"):
            MODULE.sum_products([2.0**500], [1.0], 0)
        with self.assertRaisesRegex(ValueError, "moderate"):
            MODULE.sum_products([1.0], [1.0, 1.0], 0)


def beside_a_tie(stream: random.Random) -> list[float]:
    """Return numbers whose length nearly is the middle between two doubles.

    They are whole numbers, so the sum of their squares is known.
    """
    while True:
        spread = 2 ** stream.randint(1, 50)
        x = [stream.randrange(spread) for _ in range(stream.randint(8, 60))]
        middle = 2 * stream.randrange(2**52, 2**53) + 1
        beside = stream.randrange(2 ** stream.randint(1, 62))
        left = middle * middle - sum(v * v for v in x)
        left += stream.choice((0, beside, -beside))
        while left > 0 and len(x) < 90:
            x.append(min(math.isqrt(left), 2**53 - 1))
            left -= x[-1] ** 2
        if left == 0:
            stream.shuffle(x)
            unit = 2.0 ** stream.randint(-300, 300)
            return [v * unit for v in x]


@needs_kernels
class LengthsOfPython(unittest.TestCase):
    """The length of a vector in lanes, and the test of its last digit."""

    def setUp(self) -> None:
        """Without an exact ``fma`` no kernel forms a length."""
        if not kernels.kernel_answers("norm"):
            self.skipTest("lengths are left to Python here")

    def test_against_hypot(self) -> None:
        """All numbers of terms and all sizes of the terms."""
        stream, sure = random.Random(31), 0
        for k in range(6_000):
            size = stream.choice((k % 40, stream.randint(16, 300)))
            spread = stream.choice((0, 3, 40, 300))
            x = [
                stream.gauss(0.0, 1.0) * 2.0 ** stream.randint(-spread, spread)
                for _ in range(size)
            ]
            self.assertEqual(MODULE.attempt("norm", x), math.hypot(*x))
            if size and any(x):
                value, certain = MODULE.length_in_lanes(x)
                sure += certain
                if certain:
                    self.assertEqual(value, math.hypot(*x))
        self.assertGreater(sure, 5_500)

    def test_beside_a_tie(self) -> None:
        """What is not certain is left to the loop of Python, and it is not much."""
        stream, sure = random.Random(32), 0
        for _ in range(4_000):
            x = beside_a_tie(stream)
            expected = math.hypot(*x)
            self.assertEqual(MODULE.attempt("norm", x), expected)
            value, certain = MODULE.length_in_lanes(x)
            sure += certain
            if certain:
                self.assertEqual(value, expected)
        self.assertGreater(sure, 1_500)
        self.assertLess(sure, 3_500)

    def test_the_ends_of_the_range(self) -> None:
        """The largest and the smallest numbers, zeros and no numbers."""
        largest = 1.7976931348623157e308
        cases = [[largest] * 20, [largest, 1.0], [0.0] * 30, [], [-3.0]]
        cases += [
            [2.0**exponent] * size
            for size in (2, 20)
            for exponent in (1023, 1021, 1020, -999, -1000, -1022, -1074)
        ]
        for x in cases:
            with use_kernels("check"):
                self.assertEqual(dense.norm(tuple(x)), math.hypot(*x))
        for x in ([0.0] * 30, [], [-3.0], [1.0] + [2.0**-1000 * k for k in range(40)]):
            self.assertEqual(MODULE.attempt("norm", x), math.hypot(*x))

    def test_moderate_numbers_only(self) -> None:
        """The way in lanes is asked for vectors that it is made for."""
        for x in ([], [0.0], [2.0**-1010] * 20, [math.inf] * 20, "text"):
            with self.assertRaisesRegex(ValueError, "moderate"):
                MODULE.length_in_lanes(x)


@needs_kernels
class Wrapper(unittest.TestCase):
    """A function with a kernel is still a function to everybody else."""

    def test_name_signature_and_documentation(self) -> None:
        """Tools that read the function find it."""
        self.assertEqual(dense.matmul.__name__, "matmul")
        self.assertEqual(dense.matmul.__module__, "uncertis.numerics.linalg.dense")
        self.assertIn("Multiply two compatible", dense.matmul.__doc__ or "")
        self.assertEqual(
            list(inspect.signature(dense.matmul).parameters), ["left", "right"]
        )
        self.assertIn("matmul", repr(dense.matmul))
        inner = inspect.unwrap(dense.matmul)
        self.assertIsInstance(inner, types.FunctionType)
        self.assertIn("def matmul", inspect.getsource(dense.matmul))

    def test_pickle_copy_and_weak_reference(self) -> None:
        """Process pools send a function by its name."""
        self.assertIs(pickle.loads(pickle.dumps(dense.cholesky)), dense.cholesky)
        self.assertIs(copy.deepcopy(dense.cholesky), dense.cholesky)
        self.assertIs(weakref.ref(dense.cholesky)(), dense.cholesky)
        method = Interval(1.0, 2.0).square
        self.assertEqual(
            pickle.loads(pickle.dumps(method))(), Interval(1.0, 2.0).square()
        )

    def test_a_method_belongs_to_its_object(self) -> None:
        """The class stays the owner, in every way of calling."""
        x = Interval(-1.0, 2.0)
        self.assertIsInstance(x.square, types.MethodType)
        self.assertEqual(x.square(), Interval.square(x))
        self.assertEqual(list(map(Interval.square, [x])), [x.square()])

        class Own(Interval):
            """An interval with an addition of its own."""

            __slots__ = ()

            def __add__(self, other: object) -> Interval:
                return Interval(0.0, 0.0)

        self.assertEqual(Own(1.0, 1.0) + 1.0, Interval(0.0, 0.0))
        self.assertEqual((Own(1.0, 1.0) * 2.0).hi, (Interval(1.0, 1.0) * 2.0).hi)

    def test_a_wrong_kernel_is_found(self) -> None:
        """The checked mode compares with the function that it stands in for."""

        def other(left: Sequence[float], right: Sequence[float]) -> float:
            """Return an inner product with an error in the last bit."""
            return math.nextafter(math.fsum(map(mul, left, right)), math.inf)

        wrapped = MODULE.wrap("dot", other)
        MODULE.wrappers.remove(wrapped)
        x = (0.1, 0.2, 0.3)
        with use_kernels("on"):
            right = wrapped(x, x)
        with use_kernels("off"):
            self.assertEqual(wrapped(x, x), other(x, x))
        self.assertNotEqual(right, other(x, x))
        with use_kernels("check"), self.assertRaisesRegex(KernelMismatchError, "dot"):
            wrapped(x, x)

    def test_a_kernel_that_answers_where_the_function_fails_is_found(self) -> None:
        """An error of the function is also a difference."""

        def refuses(left: Sequence[float], right: Sequence[float]) -> float:
            """Refuse everything."""
            raise ValueError("never")

        wrapped = MODULE.wrap("dot", refuses)
        MODULE.wrappers.remove(wrapped)
        with use_kernels("check"), self.assertRaises(KernelMismatchError):
            wrapped((1.0,), (1.0,))

    def test_a_comparison_does_not_switch_off_other_threads(self) -> None:
        """While one thread compares, another one still compares, too."""
        entered, leave = threading.Event(), threading.Event()

        def waits(left: Any, right: Any) -> float:
            """Compute the product, but only after another thread has finished."""
            entered.set()
            self.assertTrue(leave.wait(20.0))
            return math.fsum(map(mul, left, right))

        slow, bad = MODULE.wrap("dot", waits), MODULE.wrap("dot", lambda a, b: 0.0)
        del MODULE.wrappers[-2:]
        found: list[Any] = []
        with use_kernels("check"):
            other = threading.Thread(target=lambda: found.append(slow((1.0,), (2.0,))))
            other.start()
            self.assertTrue(entered.wait(20.0))
            try:
                with self.assertRaises(KernelMismatchError):
                    bad((1.0,), (2.0,))
                with use_kernels("on"):
                    self.assertEqual(bad((1.0,), (2.0,)), 2.0)
            finally:
                leave.set()
                other.join()
            with self.assertRaises(KernelMismatchError):
                bad((1.0,), (2.0,))
        self.assertEqual(found, [2.0])

    def test_the_error_names_the_place(self) -> None:
        """The first difference is shown, not the whole result."""
        a, b = ((1.0, 2.0), (3.0, 4.0)), ((1.0, 0.0), (0.0, 1.0))
        cases: list[tuple[Any, str]] = [
            (((1.0, 2.0), (3.0, math.nextafter(4.0, 5.0))), r"4\.0 at \[1\]\[1\]"),
            (((1.0, 2), (3.0, 4.0)), r"type float at \[0\]\[1\].* type int"),
            (((1.0, 2.0), [3.0, 4.0]), r"type tuple at \[1\].* type list"),
            (((1.0, 2.0),), r"returned \(\(1\.0.*\(\(1\.0, 2\.0\),\)"),
        ]
        for value, message in cases:
            wrapped = MODULE.wrap("matmul", lambda left, right, v=value: v)
            MODULE.wrappers.remove(wrapped)
            with (
                self.subTest(message=message),
                use_kernels("check"),
                self.assertRaisesRegex(KernelMismatchError, message),
            ):
                wrapped(a, b)

    def test_an_interrupt_is_not_a_difference(self) -> None:
        """What stops the Python function from outside is passed on."""
        for error in (KeyboardInterrupt, MemoryError, RecursionError):

            def stops(left: Any, right: Any, error: Any = error) -> float:
                """Be stopped from outside."""
                raise error

            wrapped = MODULE.wrap("dot", stops)
            MODULE.wrappers.remove(wrapped)
            with use_kernels("check"), self.assertRaises(error):
                wrapped((1.0,), (1.0,))
            # The same thread compares again afterwards.
            wrapped = MODULE.wrap("dot", lambda left, right: 0.0)
            MODULE.wrappers.remove(wrapped)
            with use_kernels("check"), self.assertRaises(KernelMismatchError):
                wrapped((1.0,), (1.0,))

    def test_signs_of_zero_and_types_count(self) -> None:
        """Equal is not enough for the checked mode."""
        for value in (-0.0, 0, Heavy(0.0)):
            wrapped = MODULE.wrap("dot", lambda left, right, v=value: v)
            MODULE.wrappers.remove(wrapped)
            with use_kernels("check"), self.assertRaises(KernelMismatchError):
                wrapped((0.0,), (0.0,))

    def test_unknown_kernels_and_modes(self) -> None:
        """Misspelled names are errors."""
        with self.assertRaisesRegex(ValueError, "no kernel named"):
            compiled("matmull")(lambda: None)
        with self.assertRaisesRegex(ValueError, "no kernel named"):
            MODULE.attempt("matmull")
        with self.assertRaises(ValueError):
            MODULE.set_mode(3)
        with self.assertRaises(TypeError):
            MODULE.set_error(int)


@needs_kernels
class Loops(unittest.TestCase):
    """Objects that run recorded programs."""

    def test_objects_are_freed(self) -> None:
        """A program and its reference to Python functions go away together."""
        with use_kernels("on"):
            for _ in range(3):
                gc.collect()
            before = len(gc.get_objects())
            for _ in range(50):
                program = trace_program(lambda x: x[0] * admath.erf(x[1]) + 0.1, 2)
                enclosure = compiled_enclosure(program)
                for _ in range(12):
                    program.evaluate([0.5, 1.25])
                    enclosure([Interval(0.5, 0.6), Interval(1.0, 1.25)])
            del program, enclosure
            for _ in range(3):
                gc.collect()
            self.assertLess(len(gc.get_objects()) - before, 100)

    def test_arguments_of_the_constructors_are_checked(self) -> None:
        """A place that is not there would read foreign memory."""
        self.enterContext(use_kernels("on"))
        code = MODULE.OPERATIONS["add"]

        def program(**changed: Any) -> Any:
            known: dict[str, Any] = {
                "numbers": [0.0, 0.0, 0.0],
                "steps": [(code, 2, 0, 1, 0, 0, 0, 0.0)],
                "inputs": [0, 1],
                "outputs": [2],
                "constants": (None,),
                "called": (),
                "reference": lambda p: (p[0] + p[1],),
            }
            return MODULE.Program(**{**known, **changed})

        self.assertEqual(program()((1.0, 2.0)), (3.0,))
        wrong: list[dict[str, Any]] = [
            {"steps": [(code, 3, 0, 1, 0, 0, 0, 0.0)]},
            {"steps": [(code, 2, -1, 1, 0, 0, 0, 0.0)]},
            {"steps": [(code, 2, 0, 9, 0, 0, 0, 0.0)]},
            {"steps": [(999, 2, 0, 1, 0, 0, 0, 0.0)]},
            {"steps": [(code, 2, 0, 1)]},
            {"steps": [(MODULE.OPERATIONS["called"], 2, 0, 0, 0, 0, 0, 0.0)]},
            {"steps": [(MODULE.OPERATIONS["function"], 2, 0, 0, 99, 0, 0, 0.0)]},
            {"inputs": [0, 3]},
            {"outputs": [3]},
            {"numbers": ["a", 0.0, 0.0]},
        ]
        for changed in wrong:
            with (
                self.subTest(changed=changed),
                self.assertRaises((TypeError, ValueError)),
            ):
                program(**changed)

        def boxes(**changed: Any) -> Any:
            known: dict[str, Any] = {
                "constants": ((0.0, 0.0),) * 3,
                "steps": ((MODULE.BOX_OPERATIONS["add"], 2, 0, 1, 0),),
                "inputs": (0, 1),
                "outputs": (2,),
                "called": (),
                "reference": lambda b: None,
            }
            return MODULE.Boxes(**{**known, **changed})

        with use_kernels("on"):
            self.assertEqual(boxes()([(1.0, 2.0), (3.0, 4.0)]), [(4.0, 6.0)])
        wrong = [
            {"steps": ((0, 3, 0, 1, 0),)},
            {"steps": ((0, 2, 0, -1, 0),)},
            {"steps": ((99, 2, 0, 1, 0),)},
            {"steps": ((MODULE.BOX_OPERATIONS["called"], 2, 0, 2, 0),)},
            {"steps": ((0, 2, 0),)},
            {"inputs": (0, 5)},
            {"outputs": (-1,)},
            {"constants": ((0.0,),) * 3},
        ]
        for changed in wrong:
            with (
                self.subTest(changed=changed),
                self.assertRaises((TypeError, ValueError)),
            ):
                boxes(**changed)


class Sources(unittest.TestCase):
    """Rules for the text of the C files that no result shows on this machine."""

    def test_functions_of_the_library_have_no_name(self) -> None:
        """A compiler that sees the name may call another function in a loop."""
        functions = "exp expm1 log log1p log2 log10 sin cos tan asin acos atan atan2"
        functions += " sinh cosh tanh erf erfc pow hypot cbrt lgamma tgamma"
        calls = re.compile(rf"\b({'|'.join(functions.split())})\s*\(")
        found = []
        for path in sorted((ROOT / "native").glob("*.[ch]")):
            text = path.read_text(encoding="utf-8")
            text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
            text = re.sub(r'"(\\.|[^"\\\n])*"', '""', text)
            found += [f"{path.name}: {call[0]}" for call in calls.finditer(text)]
        # In the table of functions, and where every turn of a loop does something else
        allowed = {"powers.c: atan2(", "programs.c: log1p(", "programs.c: atan2("}
        self.assertEqual({*found}, {*allowed, "replay.c: atan2("})

    def test_names_of_attributes_stay(self) -> None:
        """No attribute is looked up by a string that is made anew for every call.

        The cache of Python for the attributes of types would keep all these strings.
        """
        made_anew = re.compile(r"\bPyObject_(?:\w*AttrString|CallMethod)\s*\(")
        for path in sorted((ROOT / "native").glob("*.[ch]")):
            with self.subTest(file=path.name):
                self.assertIsNone(made_anew.search(path.read_text(encoding="utf-8")))

    @needs_kernels
    def test_the_tables_name_every_user(self) -> None:
        """A kernel is left out if something that it uses differs on a machine.

        The tables of the layer say what a kernel uses. Recorded functions are no
        kernels of this kind: they ask for every function when they are recorded.
        """
        calls = Calls(set(MODULE.kernel_names()))
        self.assertEqual(set(calls.entries), set(MODULE.kernel_names()))
        records = frozenset({"one_by_one", "run_listed", "summed_in_turn"})
        groups = [
            (r"\b(length_as_python|python_length)\(", kernels._WITH_LENGTHS),
            (r"\b(PLUS_TERM|WITH_REST)\(", kernels._WITH_SUMS),
            (r"\bADD_PRODUCT\(", kernels._WITH_PRODUCTS),
            (r"\bfma\([^;]*, -p_?\)", kernels._WITH_RESTS),
            (r"\bfused_products\b", kernels._WITH_COMPLEX),
            (r"\bsquare\(", kernels._WITH_SQUARES),
            (r"\bnext_word\(", kernels._WITH_DRAWS),
        ]
        functions = set().union(*kernels._WITH_FUNCTIONS.values())
        self.assertGreater(len(functions), 8)
        for name in functions:
            users = {k for k, used in kernels._WITH_FUNCTIONS.items() if name in used}
            groups.append((rf"\blibrary_{name}\b", users))
        for pattern, table in groups:
            with self.subTest(pattern):
                found = calls.users(pattern, without=records)
                self.assertGreater(len(found), 0)
                self.assertEqual(found - table, set())


class PlantedErrors(unittest.TestCase):
    """The errors that ``tools/kernel_checks.py`` plants into the C files."""

    def test_every_text_occurs_once(self) -> None:
        """A text that has changed or occurs twice cannot be replaced."""
        path = ROOT / "tools" / "kernel_checks.py"
        spec = importlib.util.spec_from_file_location("kernel_checks", path)
        assert spec is not None and spec.loader is not None
        checks: Any = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"kernel_checks": checks}):
            spec.loader.exec_module(checks)
        errors = (*checks.ERRORS, *checks.ERRORS_WITHOUT_LOCK, checks.UNWRITTEN)
        self.assertEqual(len({error.name for error in errors}), len(errors))
        for error in errors:
            with self.subTest(error=error.name):
                text = (checks.NATIVE / error.file).read_text(encoding="utf-8")
                self.assertEqual(text.count(error.old), 1)
                self.assertNotEqual(error.old, error.new)


class Layer(unittest.TestCase):
    """The layer that loads the module, also when there is none."""

    def layer(self, module: Any) -> Any:
        """Return a layer that finds the given module, or none."""

        def find(name: str) -> Any:
            if module is None:
                raise ImportError(f"No module named {name!r}")
            return module

        with mock.patch.object(kernels.importlib, "import_module", find):
            return kernels._Layer()

    def test_without_the_module_nothing_changes(self) -> None:
        """The decorator returns the function itself."""
        with mock.patch.object(kernels, "_layer", self.layer(None)):

            def function() -> int:
                """Return one."""
                return 1

            self.assertIs(compiled("dot")(function), function)
            self.assertIsNone(kernels.compiled_module("program"))
            self.assertIsNone(kernels.compiled_function("exp"))
            report = kernel_report()
            self.assertEqual((report.state, report.calls), ("absent", {}))
            self.assertIn("No module named", report.reason)
            with use_kernels("check"):
                self.assertEqual(dense.dot((1.0,), (2.0,)), 2.0)

    def test_a_machine_that_does_not_fit_is_refused(self) -> None:
        """Every violated assumption is a reason to do without kernels."""
        good = types.SimpleNamespace(
            SOURCES=None,
            arithmetic=lambda: "sums are not rounded to the nearest double",
        )
        with mock.patch.object(kernels, "_layer", self.layer(good)):
            report = kernel_report()
            self.assertEqual(report.state, "refused")
            self.assertIn("nearest", report.reason)
            self.assertIsNone(kernels.compiled_module("program"))
        wrong_sum = types.SimpleNamespace(
            SOURCES=None,
            arithmetic=lambda: None,
            sum_products=lambda x, y, way: (0.0, True),
        )
        with mock.patch.object(kernels, "_layer", self.layer(wrong_sum)):
            self.assertIn("math.fsum", kernel_report().reason)

    def test_a_module_of_other_files_is_not_used(self) -> None:
        """An old module in a checkout that has moved on would return old results."""

        def reason(folder: Path, **attributes: Any) -> str:
            """Return why a module is refused by a library beside a folder."""
            fake = types.SimpleNamespace(arithmetic=lambda: "does not fit")
            vars(fake).update(attributes)
            with mock.patch.object(kernels, "_NATIVE", folder):
                found: str = self.layer(fake).reason
            return found

        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            # An installed package has no C files to compare with.
            self.assertEqual(reason(folder), "does not fit")
            (folder / "kernels.h").write_bytes(b"first ")
            (folder / "dense.c").write_bytes(b"second ")
            (folder / "README.md").write_bytes(b"not C")
            digest = hashlib.sha256(b"second first ").hexdigest()
            present = int(digest[:15], 16)
            self.assertEqual(reason(folder, SOURCES=present), "does not fit")
            # Changed on purpose, by a program that plants errors.
            self.assertEqual(reason(folder, SOURCES=None), "does not fit")
            for other in ({}, {"SOURCES": 0}, {"SOURCES": present + 1}):
                self.assertIn("other files than those", reason(folder, **other))
            (folder / "dense.c").write_bytes(b"changed ")
            self.assertIn("build it again", reason(folder, SOURCES=present))
        if Path(kernels.__file__).is_relative_to(ROOT / "src"):
            self.assertEqual(kernels._NATIVE.resolve(), ROOT / "native")

    def test_loading_does_not_change_the_arithmetic(self) -> None:
        """A module built with -Ofast can switch small numbers off for the process."""
        for states, expected in (
            ((True, True), 0),  # Nothing happened.
            ((True, False), 1),  # The module did it.
            ((False, False), 0),  # It was so before, and stays the user's business.
        ):
            calls: list[int] = []
            fake = types.SimpleNamespace(
                SOURCES=None,
                arithmetic=lambda: "enough",
                keep_small_numbers=partial(calls.append, 1),
            )
            reports = [types.SimpleNamespace(sound=state) for state in states]
            with mock.patch.object(kernels, "check_arithmetic", side_effect=reports):
                self.assertEqual(self.layer(fake).reason, "enough")
            self.assertEqual(len(calls), expected)

    @needs_kernels
    def test_functions_that_differ_are_not_used(self) -> None:
        """Another mathematical library: the function is called through Python."""

        class Other:
            """The module with a cosine, lengths, sums and products that differ."""

            OWN_FUNCTIONS = 0

            def __getattr__(self, name: str) -> Any:
                """Pass everything else on."""
                return getattr(MODULE, name)

            def function_value(self, index: int, x: float) -> float:
                """Return a cosine that is off by one unit."""
                value: float = MODULE.function_value(index, x)
                if MODULE.FUNCTIONS[index] == "cos":
                    return math.nextafter(value, 2.0)
                return value

            def attempt(self, name: str, *args: Any) -> Any:
                """Return a length that is off by one unit."""
                return math.nextafter(MODULE.attempt(name, *args), math.inf)

            def sum_reversed(self, x: Sequence[float], y: Sequence[float]) -> float:
                """Return another sum."""
                return 0.0

            def fuse_products(self, flag: bool) -> bool:
                """There is no choice."""
                return False

            def complex_operations(self, z: complex, w: complex, x: float) -> list[Any]:
                """Return a product with one rounding more or less than in Python."""
                found = list(MODULE.complex_operations(z, w, x))
                product, rest = z * w, z.imag * w.imag
                fused = float(Fraction(z.real) * Fraction(w.real) - Fraction(rest))
                for real in (fused, z.real * w.real - rest):
                    if real != product.real:
                        found[2] = complex(real, product.imag)
                return found

        mode = MODULE.set_mode(1)
        try:
            layer = self.layer(Other())
        finally:
            MODULE.set_mode(mode)
        self.assertIn("cos", layer.different)
        if not kernels._layer.different:  # or else others differ as well
            self.assertEqual(layer.different, {"cos"})
        self.assertLessEqual(
            {"norm", "rotated_columns", "series", "transform"}, layer.excluded
        )
        with mock.patch.object(kernels, "_layer", layer):
            self.assertIsNone(kernels.compiled_function("cos"))
            self.assertIsNotNone(kernels.compiled_function("sqrt"))
            self.assertIsNone(kernels.compiled_module("series"))
            self.assertIn("cos", kernel_report().excluded)

    @needs_kernels
    def test_a_module_with_functions_of_its_own(self) -> None:
        """A sample does not count then; MinGW builds such modules for Windows."""

        class Own:
            """The module with a constant of its own."""

            OWN_FUNCTIONS = 1

            def __getattr__(self, name: str) -> Any:
                """Pass everything else on."""
                return getattr(MODULE, name)

        for version, own in (("3.13 [MSC v.1944]", True), ("3.13 [GCC 14]", False)):
            if not own and kernels._layer.different:
                continue  # The functions of this machine really differ.
            with self.subTest(python=version), mock.patch("sys.version", version):
                mode, quick = MODULE.set_mode(1), MODULE.quick_powers(True)
                try:
                    layer = self.layer(Own())
                finally:
                    MODULE.set_mode(mode)
                    MODULE.quick_powers(quick)
                self.assertEqual("exp" in layer.different, own)
                self.assertEqual("normal_tail" in layer.excluded, own)
                self.assertEqual({"flow", "pow", "steps"} <= layer.excluded, own)
                self.assertNotIn("sqrt", layer.different)

    @needs_kernels
    def test_an_operation_that_rounds_twice(self) -> None:
        """What needs the exact rest of a product is left to Python, and no more."""

        class Twice:
            """The module with the function ``fma`` of MinGW."""

            def __getattr__(self, name: str) -> Any:
                """Pass everything else on."""
                return getattr(MODULE, name)

            def exact_rests(self) -> bool:
                """Return that one of the rests was wrong."""
                return False

        mode = MODULE.set_mode(1)
        try:
            layer = self.layer(Twice())
        finally:
            MODULE.set_mode(mode)
        more = {"fit_system", "gp_likelihood", "norm", "rounded_products"}
        self.assertLessEqual(more, layer.excluded)
        self.assertEqual(
            layer.excluded - kernels._layer.excluded,
            kernels._WITH_RESTS - kernels._layer.excluded,
        )

    def test_modes(self) -> None:
        """The mode of the block ends with the block, also after an error."""
        before = kernel_report().state
        for mode in ("off", "on", "check"):
            with self.assertRaises(KeyError), use_kernels(mode):
                raise KeyError
            self.assertEqual(kernel_report().state, before)
        with self.assertRaisesRegex(ValueError, "on, off, check|off, on, check"):
            with use_kernels("fast"):
                pass

    def test_the_environment_sets_the_mode(self) -> None:
        """``UNCERTIS_KERNELS`` is read once, at the import."""
        code = "from uncertis.core.kernels import kernel_report as r; print(r().state)"
        for value in ("off", "check", "fast"):
            done = subprocess.run(
                [sys.executable, "-c", code],
                env={**os.environ, "UNCERTIS_KERNELS": value},
                capture_output=True,
                text=True,
                check=False,
            )
            if value == "fast":
                self.assertIn("UNCERTIS_KERNELS must be one of", done.stderr)
            else:
                allowed = (value,) if MODULE is not None else ("absent", "refused")
                self.assertIn(done.stdout.strip(), allowed)

    @needs_kernels
    def test_the_report_counts_calls(self) -> None:
        """Answers and refusals are counted for every function."""
        name = "uncertis.numerics.linalg.dense.matvec"
        with use_kernels("on"):
            taken, declined = kernel_report().calls[name]
            dense.matvec(((1.0, 2.0),), (3.0, 4.0))
            dense.matvec(((1.0, 2.0),), (Fraction(3), 4.0))
            self.assertEqual(kernel_report().calls[name], (taken + 1, declined + 1))
            self.assertEqual(kernel_report().state, "on")
        with use_kernels("off"):
            dense.matvec(((1.0, 2.0),), (3.0, 4.0))
            self.assertEqual(kernel_report().calls[name], (taken + 1, declined + 1))
        self.assertLessEqual({"program", "series", "boxes"}, set(kernel_report().calls))


if __name__ == "__main__":
    unittest.main()
