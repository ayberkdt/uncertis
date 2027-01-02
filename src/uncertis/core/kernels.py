"""Compiled kernels behind some functions of the library, with the same bits (ADR-0701).

Uncertis is written in Python and needs nothing else. An installation can add one
compiled module (``uncertis.core._compiled``, sources in ``native/``) that performs
the inner loops of the linear algebra with dense and sparse matrices, of recorded
programs, of Taylor series, of interval arithmetic, of Gaussian processes, of Fourier
transforms and of exact sums. Nothing has to be called differently: a function with a
kernel asks the kernel first.

The Python function stays the definition. A kernel returns exactly what the function
would return, bit for bit, or it steps aside and the function runs with the same
arguments. It steps aside for infinite and missing numbers, numbers near the end of the
range, wrong shapes and most of what raises an error. Arrays of NumPy, their numbers and
whole numbers are read as floats where the function does the same (ADR-0730).

How that is made sure:

- Inner products are rounded once, like :func:`math.fsum`. Such a sum does not depend
  on the order of its terms, so a kernel may add them in several lanes
  [EQ-LINALG-EXACT-001].
- When the module is loaded it tests the arithmetic of the machine and compares its
  mathematical functions with those of :mod:`math`. What differs is not used.
- In a checkout a module that was built from other C files than those of the checkout is
  not used, because the Python functions may have changed as well.
- In the mode ``"check"`` every result of a kernel is compared with the Python
  function. A difference raises :class:`KernelMismatchError`.

Main entry points:
    ``kernel_report``: whether kernels are used, why not, and how often each one was.
    ``use_kernels``: a context in which kernels are on, off or checked.

The environment variable ``UNCERTIS_KERNELS`` sets the mode at the start: ``on`` (the
default), ``off`` or ``check``.

Assumptions:
    One mode holds for the whole process, not for a thread.

Common pitfalls:
    - ``check`` runs every function twice. It is meant for tests.

Experimental (unreleased; ADR-0701).

References:
    [EQ-LINALG-EXACT-001], [REF-OGITA-RUMP-OISHI-2005], [REF-SHEWCHUK-1997].

"""

from __future__ import annotations

import functools
import hashlib
import importlib
import math
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from operator import mul
from pathlib import Path
from typing import Any, Final, TypeVar, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.arithmetic import check_arithmetic

__all__ = [
    "KernelMismatchError",
    "KernelReport",
    "kernel_report",
    "use_kernels",
]

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")

#: Environment variable with the mode at the start.
VARIABLE: Final = "UNCERTIS_KERNELS"
_MODES: Final = {"off": 0, "on": 1, "check": 2}
#: The C files, if this is a checkout.
_NATIVE: Final = Path(__file__).parent / "../../../native"
_OUTDATED: Final = "it was built from other files than those in native/; build it again"
#: Kernels that form lengths as ``math.hypot`` does.
_WITH_LENGTHS: Final = frozenset(
    {
        *("arnoldi_steps", "balanced", "complex_size", "complex_triangle"),
        *("conjugate_steps", "fit_system", "norm", "real_schur"),
        *("reduced_system", "reflected_columns", "rotated_columns", "schur_vectors"),
        "trial_step",
    }
)
#: Kernels that form sums as the built-in ``sum`` does.
_WITH_SUMS: Final = frozenset(
    {
        "affine_cloud",
        "eliminated_solution",
        "geyer_size",
        "model_product",
        "model_scaled",
        "model_sum",
        "permuted_products",
        "positive_sequence",
        "series",
        "stage_round",
        "stiff",
    }
)
#: Kernels that calculate with complex numbers.
_WITH_COMPLEX: Final = frozenset(
    {
        *("complex_combined", "complex_product", "complex_triangle", "eliminated"),
        *("eliminated_solution", "schur_vectors", "stage_round", "stiff", "transform"),
        *("triangular_root", "triangular_sylvester", "upper_solved"),
    }
)
#: Kernels that form powers as ``x ** 3`` does.
_WITH_POWERS: Final = frozenset(
    {
        *("biased_sums", "flow", "hamiltonian_stretch", "law_draws"),
        *("physical_points", "pow", "stiff"),
    }
)
#: Kernels that form squares as ``x ** 2`` does.
_WITH_SQUARES: Final = frozenset(
    {
        "centred_products",
        "distance_table",
        "geyer_size",
        "gp_covariances",
        "gp_likelihood",
        "gp_matrix",
        "langevin_walk",
        "pick_freeze",
        "rotated_columns",
        "scale_reduction",
        "steps",
        "stiff",
        "stretch_moves",
        "symmetric_eigen",
    }
)
#: Kernels that form sums of products as ``math.sumprod`` does.
_WITH_PRODUCTS: Final = frozenset(
    {"gp_condition", "gp_inverse_columns", "gp_likelihood", "permuted_inners"}
)
#: Kernels that take the rest of a rounded product from the function ``fma``.
_WITH_RESTS: Final = _WITH_LENGTHS | _WITH_PRODUCTS | {"rounded_products"}
#: Kernels that draw random numbers as ``random.Random`` does.
_WITH_DRAWS: Final = frozenset(
    {
        "ellipse_sweeps",
        "halton_rows",
        "hamiltonian_stretch",
        "langevin_walk",
        "latin_rows",
        "law_draws",
        "metropolis_walk",
        "normal_rows",
        "owen_rows",
        "paired_rows",
        "resampled_rows",
        "shuffled_rows",
        "slice_sweeps",
        "stretch_moves",
        "uniform_rows",
    }
)
#: Kernels that form quantiles of the normal law as ``statistics.NormalDist`` does.
_WITH_NORMAL_QUANTILES: Final = frozenset({"physical_points"})
_OF_TAILS: Final = {"erf", "erfc", "exp", "expm1", "log", "log1p", "sinh"}
#: Kernels that call a function of the mathematical library themselves.
_WITH_FUNCTIONS: Final = {
    "biased_sums": {"exp"},
    "binomial_sum": {"exp", "log", "log1p"},
    "ellipse_sweeps": {"cos", "log", "sin"},
    "gaussian_gram": {"exp"},
    "gaussian_rows": {"exp", "log"},
    "gp_covariances": {"exp"},
    "gp_likelihood": {"exp", "log"},
    "gp_matrix": {"exp"},
    "hamiltonian_stretch": {"cos", "exp", "log", "log1p", "sin"},
    "langevin_walk": {"cos", "log", "sin"},
    "law_draws": _OF_TAILS | {"cos", "sin", "tan"},
    "law_inverse": _OF_TAILS,
    "metropolis_moves": {"exp"},
    "metropolis_walk": {"cos", "log", "sin"},
    "normal_rows": {"cos", "log", "sin"},
    "normal_tail": {"erfc", "exp"},
    "paired_rows": {"cos", "log", "sin"},
    "physical_points": _OF_TAILS | {"tan"},
    "regularized_beta": {"erfc", "exp", "expm1", "log", "log1p"},
    "regularized_gamma_p": {"erfc", "exp", "expm1", "log", "log1p"},
    "regularized_gamma_q": {"erfc", "exp", "expm1", "log", "log1p"},
    "slice_sweeps": {"log"},
    "stretch_moves": {"log"},
    "unbiased_sums": {"exp"},
}


class KernelMismatchError(RuntimeError):
    """A kernel returned other bits than the Python function it stands in for.

    References:
        [EQ-LINALG-EXACT-001].

    """


class _Layer:
    """The compiled module, if there is one, and what is known about it.

    References:
        [EQ-LINALG-EXACT-001].

    """

    __slots__ = ("compared", "different", "excluded", "mode", "module", "reason")

    @_equation("EQ-LINALG-EXACT-001")
    def __init__(self) -> None:
        """Load and test the module.

        Raises:
            ValueError: If the environment variable names no mode.

        References:
            [EQ-LINALG-EXACT-001]. Its assumptions are tested.

        """
        self.module: Any = None
        self.reason = ""
        #: Kernels that are not used, and functions that the programs do not use.
        self.excluded: frozenset[str] = frozenset()
        self.different: frozenset[str] = frozenset()
        #: Groups of kernels that were compared with ``random`` or ``statistics``. Many
        #: programs never load these modules, so this waits for the first kernel.
        self.compared: set[str] = set()
        self.mode = os.environ.get(VARIABLE, "on")
        if self.mode not in _MODES:
            raise ValueError(
                f"{VARIABLE} must be one of {', '.join(_MODES)}, got {self.mode!r}"
            )
        sound = check_arithmetic().sound
        try:
            module = importlib.import_module("uncertis.core._compiled")
        except ImportError as error:
            self.reason = str(error)
            return
        if sound and not check_arithmetic().sound:
            # The options of its compiler did this, to the whole thread.
            module.keep_small_numbers()
        self.reason = _OUTDATED if _is_outdated(module) else _unfit(module)
        if self.reason:
            return
        module.set_mode(_MODES[self.mode])
        module.set_error(KernelMismatchError)
        own = _brings_functions(module)
        self.different = _other_functions(module, own)
        self.excluded = frozenset(
            name for name, used in _WITH_FUNCTIONS.items() if used & self.different
        )
        if not _same_lengths(module):
            self.excluded |= _WITH_LENGTHS
        if not _same_sums(module):
            self.excluded |= _WITH_SUMS
        if not _same_products(module):
            self.excluded |= _WITH_PRODUCTS
        if not module.exact_rests():  # The library of MinGW rounds fma twice.
            self.excluded |= _WITH_RESTS
        if not _same_complex(module):
            self.excluded |= _WITH_COMPLEX
        if own or not _same_powers(module, (2.0, 3.0)):
            module.quick_powers(False)
        if own or not _same_powers(module, (2.0,)):
            self.excluded |= _WITH_SQUARES
        if own or not _same_powers(module, (2.0, 3.0, 0.5, -1.0, -1.5, 2.7, -7.0)):
            self.excluded |= _WITH_POWERS
        pairs = [(0.173 * k, 0.31 * k - 5.0) for k in range(1, 40)]
        if own or any(module.angle(y, x) != math.atan2(y, x) for x, y in pairs):
            self.excluded |= {"atan2"}
        self.module = module

    @_source("REF-UNCERTIS-API", where=None, relation="background")
    def compare(self, name: str) -> None:
        """Compare random numbers or normal quantiles if a kernel forms them.

        Each comparison takes place once. If it finds a difference, all kernels of the
        group are left out.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        if self.module is None:
            return
        for group, names, same in (
            ("draws", _WITH_DRAWS, _same_draws),
            ("quantiles", _WITH_NORMAL_QUANTILES, _same_normal_quantiles),
        ):
            if name in names and group not in self.compared:
                self.compared.add(group)
                if not same(self.module):
                    self.excluded |= names


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _is_outdated(module: Any) -> bool:
    """Return whether the module was built from other C files than those of a checkout.

    An installed package has no C files beside it, and its module was built together
    with it. ``SOURCES`` is None for modules whose files were changed on purpose.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    built_from = getattr(module, "SOURCES", 0)
    if built_from is None or not (_NATIVE / "kernels.h").is_file():
        return False
    files = sorted(_NATIVE.glob("*.[ch]"))
    contents = b"".join(path.read_bytes() for path in files)
    return bool(built_from != int(hashlib.sha256(contents).hexdigest()[:15], 16))


@_equation("EQ-LINALG-EXACT-001")
def _unfit(module: Any) -> str:
    """Return why the kernels cannot be used on this machine, or an empty text.

    The sums below contain a tie, a cancellation to the last digit and numbers below the
    normal range.

    References:
        [EQ-LINALG-EXACT-001]. Its assumptions are tested.

    """
    broken = module.arithmetic()
    if broken is not None:
        return str(broken)
    vectors = (
        ([1.0, 2.0**-53, 2.0**-106], [1.0, 1.0, 1.0]),
        ([1.0, 2.0**-53, -(2.0**-106)], [1.0, 1.0, 1.0]),
        ([1e16, 1.0, -1e16, 0.1], [1.0, 1.0, 1.0, 3.0]),
        ([2.0**-600, 3.0, -3.0], [2.0**-460, 1.0, 1.0]),
        ([0.1 * k for k in range(40)], [1.0 / (k + 3) for k in range(40)]),
    )
    for x, y in vectors:
        for way in (0, 1):
            if module.sum_products(x, y, way)[0] != math.fsum(map(mul, x, y)):
                return "an inner product differs from math.fsum"
    return ""


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _brings_functions(module: Any) -> bool:
    """Return whether the module has a mathematical library that Python does not use.

    This happens on Windows, if the module was built by MinGW and Python by the compiler
    of Microsoft.

    References:
        [REF-PYTHON-MATH]. No mathematical equation is evaluated.

    """
    return bool(module.OWN_FUNCTIONS) and "MSC" in sys.version


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _other_functions(module: Any, own: bool) -> frozenset[str]:
    """Return the functions whose values may differ from those of ``math``.

    Both come from the mathematical library of the system as a rule. Two good libraries
    can agree at a thousand numbers and differ at the next one, so a sample proves
    nothing. If the module is known to have a library of its own, only the square root
    is used, which every library rounds correctly. Otherwise a sample is compared, in
    case Python was built in an unusual way.

    Args:
        module: The compiled module.
        own: Whether it has a library of its own.

    References:
        [REF-PYTHON-MATH]. No mathematical equation is evaluated.

    """
    if own:
        return frozenset(module.FUNCTIONS) - {"sqrt"}
    found = set()
    for index, name in enumerate(module.FUNCTIONS):
        function = getattr(math, name)
        for k in range(1, 40):
            x = 0.0247 * k if name in ("asin", "acos") else 0.173 * k
            if module.function_value(index, x) != function(x):
                found.add(name)
                break
    return frozenset(found)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _same_powers(module: Any, exponents: tuple[float, ...]) -> bool:
    """Return whether powers of a sample of numbers agree with ``**``.

    References:
        [REF-PYTHON-MATH]. No mathematical equation is evaluated.

    """
    return all(
        module.power(0.173 * k, y) == (0.173 * k) ** y
        for y in exponents
        for k in range(1, 40)
    )


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _same_lengths(module: Any) -> bool:
    """Return whether lengths of vectors agree with ``math.hypot``.

    References:
        [REF-PYTHON-MATH]. No mathematical equation is evaluated.

    """
    for k in range(60):
        size, terms = 10.0 ** (k % 5), 2 + k % 7 + (20 if k % 20 == 0 else 0)
        x = tuple(math.sin(1.0 + 7 * k + 3 * j) * size for j in range(terms))
        if module.attempt("norm", x) != math.hypot(*x):
            return False
    return True


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _same_sums(module: Any) -> bool:
    """Return whether sums of floats agree with the built-in ``sum``.

    References:
        [REF-PYTHON-MATH]. No mathematical equation is evaluated.

    """
    for k in range(40):
        x = [math.sin(1.0 + k + 5 * j) for j in range(1 + k % 23)]
        y = [math.cos(2.0 + k * j) * 10.0 ** (j % 9) for j in range(1 + k % 23)]
        if module.sum_reversed(x, y) != sum(map(mul, x, reversed(y))):
            return False
    return True


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _same_products(module: Any) -> bool:
    """Return whether sums of products agree with ``math.sumprod``.

    In the first sums the largest terms cancel and leave digits that three doubles
    cannot hold, so that another algorithm would show. Before Python 3.12 there is no
    such function, and ``math.fsum`` takes its place.

    References:
        [REF-PYTHON-MATH]. No mathematical equation is evaluated.

    """
    reference = getattr(math, "sumprod", lambda x, y: math.fsum(map(mul, x, y)))
    wide = [2.0 ** (200 - 45 * j) * (1.0 + j / 7) for j in range(9)]
    for k in range(8):
        x = [*wide[k:], *wide[:k], *(-v for v in wide[:6])]
        y = [1.0 / 3.0] * len(x)
        if module.python_sum(x, y) != reference(x, y):
            return False
    for k in range(20):
        x = [math.sin(3.0 + k * j) * 10.0 ** (3 * j % 23) for j in range(1 + k % 17)]
        y = [math.cos(1.0 + k + 2 * j) for j in range(1 + k % 17)]
        if module.python_sum(x, y) != reference(x, y):
            return False
    return True


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _same_complex(module: Any) -> bool:
    """Return whether operations on complex numbers agree with those of Python.

    A product of two complex numbers consists of sums of two products. If Python was
    compiled by Clang for a processor with fused operations, such as the one of a Mac,
    one of the two products enters the sum without being rounded. The module can do
    both, except on x86-64.

    References:
        [REF-PYTHON-MATH]. No mathematical equation is evaluated.

    """
    return _complex_agrees(module) or (
        module.fuse_products(True) and _complex_agrees(module)
    )


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _complex_agrees(module: Any) -> bool:
    """Return whether the bits agree for special numbers and for ordinary ones.

    Python 3.14 changed the product and the quotient of a complex number and a float,
    and the sum of complex numbers. The signs of zeros count for the special numbers.
    In the sum a large part cancels, so that it tells whether the errors are kept.

    References:
        [REF-PYTHON-MATH]. No mathematical equation is evaluated.

    """
    special = [complex(-0.0, 0.7), complex(0.1, -0.0), 0j, complex(-1.0 / 3.0, 1e16)]
    pairs = [(z, w, 7.0) for z in special for w in (*special, complex(1.1, 1.0))]
    for k in range(40):
        z = complex(math.sin(1.0 + 3 * k), math.cos(2.0 + 5 * k) * 10.0 ** (k % 5))
        pairs.append((z, complex(math.cos(4.0 + 7 * k), math.sin(k)), 0.3 * k + 0.1))
    for z, w, x in pairs:
        total: Any = sum([z, w, -z])
        expected = [z + w, z - w, z * w, x * z, z / x, total, z * x, x - w]
        if w:
            expected.append(x / w)
        found = list(module.complex_operations(z, w, x)[: len(expected)])
        if found != expected or (z in special and repr(found) != repr(expected)):
            return False
    return True


@_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
def _same_draws(module: Any) -> bool:
    """Return whether random numbers agree with those of ``random.Random``.

    Two draws from a normal law need two uniform numbers, and one of these two words. So
    400 draws use more words than the generator holds. A permutation is compared as
    well, with the state in which it leaves the generator.

    References:
        [REF-MATSUMOTO-NISHIMURA-1998]. No mathematical equation is evaluated.

    """
    import random

    for seed in (0, 2**32 - 1, 2**32, 2**64 - 1):
        gauss = random.Random(seed).gauss
        expected = tuple([gauss(0.25, 1.5) for _ in range(400)])
        if module.attempt("law_draws", seed, 400, 0, (0.25, 1.5), None) != expected:
            return False
    generator, order = random.Random(7), list(range(300))
    before = generator.getstate()
    generator.shuffle(order)
    strata = tuple([((k + 0.5) / 300,) for k in order])
    found = module.attempt("latin_rows", before, True, 300, 1)
    return bool(found == (strata, generator.getstate()))


@_source("REF-PYTHON-STATISTICS", where=None, relation="background")
def _same_normal_quantiles(module: Any) -> bool:
    """Return whether quantiles agree with those of ``statistics.NormalDist``.

    Python for ARM processors fuses the products and sums in them. The module can do
    both.

    References:
        [REF-PYTHON-STATISTICS]. No mathematical equation is evaluated.

    """
    from statistics import NormalDist

    law = NormalDist(0.3, 1.7)
    targets = [2.0**-k for k in range(1, 60, 3)]
    targets += [k / 41 for k in range(1, 41)] + [1.0 - p for p in targets[1:18]]
    expected = [law.inv_cdf(p) for p in targets]
    for fused in (False, True):
        module.fuse_quantiles(fused)
        if [module.normal_quantile(p, 0.3, 1.7) for p in targets] == expected:
            return True
    return False


_layer: Final = _Layer()


@_source("REF-UNCERTIS-API", where=None, relation="background")
def compiled(name: str, error: Exception | None = None) -> Callable[[F], F]:
    """Return a decorator that puts a kernel in front of a function.

    Without the compiled module, or if the kernel is not used on this machine, the
    function itself is returned.

    Args:
        name: Name of the kernel.
        error: What the function raises for the numbers that the kernel refuses, for
            example a matrix without a factor. Without it the function runs and finds
            out by itself, which takes much longer.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """

    @_source("REF-UNCERTIS-API", where=None, relation="background")
    def put_in_front(function: F) -> F:
        """Return the callable that asks the kernel first.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        _layer.compare(name)
        if _layer.module is None or name in _layer.excluded:
            return function
        wrapped = _layer.module.wrap(name, function, error)
        return cast(F, functools.update_wrapper(wrapped, function))

    return put_in_front


@_source("REF-UNCERTIS-API", where=None, relation="background")
def compiled_module(part: str) -> Any | None:
    """Return the compiled module if one of its parts is used on this machine.

    Args:
        part: ``"program"``, ``"series"``, ``"flow"``, ``"record"``, ``"steps"``,
            ``"stiff"``, ``"intervals"``, ``"boxes"`` or ``"transform"``, or an
            operation that depends on the mathematical library: ``"norm"``, ``"pow"``,
            ``"atan2"``.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    return None if part in _layer.excluded else _layer.module


@_source("REF-UNCERTIS-API", where=None, relation="background")
def kernel_answers(name: str) -> bool:
    """Return whether a kernel is used at the moment.

    This is for functions that save work in another way if they run in Python, with the
    same bits.

    Args:
        name: Name of the kernel.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    known = _layer.module is not None and name not in _layer.excluded
    return known and _layer.mode != "off"


@_source("REF-UNCERTIS-API", where=None, relation="background")
def kernels_are_compared() -> bool:
    """Return whether every result of a kernel is compared with its function.

    This is for loops that would have to prepare the comparison.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    return _layer.module is not None and _layer.mode == "check"


@_equation("EQ-LINALG-EXACT-001")
def confirm(name: str, found: T, function: Callable[..., T], *arguments: Any) -> T:
    """Return the result of a compiled loop; in the checked mode, compare it first.

    Args:
        name: Name for the message.
        found: The result.
        function: The Python function that defines it.
        arguments: Arguments of the function.

    Raises:
        KernelMismatchError: If the mode is ``"check"`` and the function returns other
            bits.

    References:
        [EQ-LINALG-EXACT-001]. No equation is evaluated.

    """
    checked: T = _layer.module.confirm(name, found, function, *arguments)
    return checked


@_source("REF-PYTHON-MATH", where=None, relation="background")
def compiled_function(name: str) -> int | None:
    """Return the number of a mathematical function whose values are those of ``math``.

    References:
        [REF-PYTHON-MATH]. No mathematical equation is evaluated.

    """
    if _layer.module is None or name in _layer.different:
        return None
    names: tuple[str, ...] = _layer.module.FUNCTIONS
    return names.index(name) if name in names else None


@dataclass(frozen=True, slots=True)
class KernelReport:
    """Whether compiled kernels are used, and how often.

    Attributes:
        state: ``"absent"`` (not installed), ``"refused"`` (the machine does not fit, or
            the module is older than its C files), ``"on"``, ``"off"`` or ``"check"``.
        reason: Why the kernels are absent or refused; otherwise empty.
        compiler: Compiler of the module, or an empty text.
        lanes: Numbers that are added at the same time.
        excluded: Kernels and mathematical functions that differ on this machine from
            Python and are therefore not used.
        calls: For every function with a kernel, for recorded programs (``"program"``,
            on intervals ``"boxes"``) and functions (``"record"``), for Taylor series
            (``"series"``), for solutions of differential equations (``"flow"``, with
            recorded functions ``"steps"``) and for Fourier transforms
            (``"transform"``): how many calls the kernel answered and how many it passed
            on.

    References:
        [EQ-LINALG-EXACT-001].

    """

    state: str
    reason: str
    compiler: str
    lanes: int
    excluded: tuple[str, ...]
    calls: Mapping[str, tuple[int, int]]


@_equation("EQ-LINALG-EXACT-001")
@_scientific_method("uncertis.kernel_report", operation="core.kernels.state_report")
def kernel_report() -> KernelReport:
    """Return whether compiled kernels are used, why not, and how often.

    References:
        [EQ-LINALG-EXACT-001]. No equation is evaluated.

    """
    module = _layer.module
    if module is None:
        absent = "No module named" in _layer.reason or "cannot import" in _layer.reason
        return KernelReport(
            "absent" if absent else "refused", _layer.reason, "", 1, (), {}
        )
    calls = {
        f"{w.__module__}.{w.__qualname__}": (w.taken, w.declined)
        for w in module.wrappers
        if hasattr(w, "__qualname__")
    }
    calls.update(module.program_calls())
    return KernelReport(
        state=_layer.mode,
        reason="",
        compiler=module.COMPILER,
        lanes=module.LANES,
        excluded=tuple(sorted(_layer.excluded | _layer.different)),
        calls=calls,
    )


@contextmanager
@_equation("EQ-LINALG-EXACT-001")
@_scientific_method("uncertis.use_kernels", operation="core.kernels.mode_switch")
def use_kernels(mode: str) -> Iterator[None]:
    """Use kernels, do without them, or check them, inside a ``with`` block.

    The mode holds for all threads. Without the compiled module the block has no effect.

    Args:
        mode: ``"on"``, ``"off"`` or ``"check"``.

    Raises:
        ValueError: If the mode is none of these.
        KernelMismatchError: Inside the block, if a kernel in the mode ``"check"``
            returns other bits than the Python function.

    References:
        [EQ-LINALG-EXACT-001]. No equation is evaluated.

    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {', '.join(_MODES)}, got {mode!r}")
    before = _layer.mode
    _set(mode)
    try:
        yield
    finally:
        _set(before)


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _set(mode: str) -> None:
    """Set the mode of the process.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    _layer.mode = mode
    if _layer.module is not None:
        _layer.module.set_mode(_MODES[mode])
