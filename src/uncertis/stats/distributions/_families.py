"""Laws that compiled code knows, and the way to it (ADR-0718).

A family is a number for a class together with the order of its parameters. The numbers
and orders are those of ``enum family`` in ``native/laws.h``. A class is entered with
the decorator :func:`family`. Its methods that solve an equation for a quantile or that
draw samples get the decorators :func:`inverted` and :func:`drawn`. They stay the
definition: the kernel returns their bits, or it steps aside and they run.

A class that is derived from an entered one is not known. It may have changed a method.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from operator import attrgetter
from typing import Any, Concatenate, Final, ParamSpec, TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled as _compiled
from uncertis.core.kernels import kernel_answers
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import require_non_negative_integer

NORMAL: Final = 0  #: mean, standard deviation
LOG_NORMAL: Final = 1  #: mean and standard deviation of the logarithm
UNIFORM: Final = 2  #: lower and upper end
EXPONENTIAL: Final = 3  #: rate
WEIBULL: Final = 4  #: shape, scale
GUMBEL_MAX: Final = 5  #: mu, beta
GUMBEL_MIN: Final = 6  #: mu, beta
TRIANGULAR: Final = 7  #: lower end, mode, upper end
LOGISTIC: Final = 8  #: mu, scale
LAPLACE: Final = 9  #: location, scale
CAUCHY: Final = 10  #: location, scale
PARETO: Final = 11  #: scale, shape
RAYLEIGH: Final = 12  #: scale
EXTREME_VALUE: Final = 13  #: xi, mu, sigma
EXCESS: Final = 14  #: xi, mu, sigma, upper end or infinity
TRUNCATED_NORMAL: Final = 15  #: mu, sigma, ends, standardized ends, log of the mass
GAMMA: Final = 16  #: shape, rate
BETA: Final = 17  #: both shapes
STUDENT: Final = 18  #: degrees of freedom, mu, sigma
FISHER: Final = 19  #: both degrees of freedom
PERT: Final = 20  #: shapes of the beta law, lower end, width

#: The number of a family and the parameters of one of its laws
Known = tuple[int, tuple[Any, ...]]
C = TypeVar("C", bound=type)
L = TypeVar("L")
P = ParamSpec("P")

_known: Final[dict[type, Callable[[Any], Known]]] = {}
#: The law that was asked for last. Laws do not change, and loops ask for the same one.
_last: tuple[object, Known | None] = (None, None)


@_source("REF-UNCERTIS-API", where=None, relation="background")
def family(
    number: int, *names: str, parameters: Callable[[Any], tuple[Any, ...]] | None = None
) -> Callable[[C], C]:
    """Return a decorator that enters a class.

    Args:
        number: One of the numbers above.
        names: Attributes with the parameters, in the order given there.
        parameters: A function of a law that returns them, instead of the names.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    if parameters is None:
        found = attrgetter(*names)
        parameters = found if len(names) > 1 else lambda law: (found(law),)
    return entered(lambda law: (number, parameters(law)))


@_source("REF-UNCERTIS-API", where=None, relation="background")
def entered(known: Callable[[Any], Known]) -> Callable[[C], C]:
    """Return a decorator for a class whose laws belong to one of several families.

    Args:
        known: A function of a law that returns the family and the parameters.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """

    @_source("REF-UNCERTIS-API", where=None, relation="background")
    def enter(law_class: C) -> C:
        """Enter the class and return it.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        _known[law_class] = known
        return law_class

    return enter


@_source("REF-UNCERTIS-API", where=None, relation="background")
def known_law(law: object) -> Known | None:
    """Return the family and the parameters of a law, or ``None``.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    global _last
    last, found = _last
    if last is not law:
        known = _known.get(type(law))
        found = None if known is None else known(law)
        _last = law, found
    return found


@_compiled("law_inverse")
@_equation("EQ-DIST-INV-001")
@_equation("EQ-DIST-ISF-001")
@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
def _law_inverse(
    lower_probability: float,
    upper_probability: float,
    number: int,
    parameters: tuple[Any, ...],
    solve: Callable[[Any, float, float], float],
    law: object,
) -> float:
    """Return the quantile of a law that is found by inversion.

    Args:
        lower_probability: Target ``p = F(x)`` in ``(0, 1)``.
        upper_probability: Target ``q = S(x)`` in ``(0, 1)``.
        number: Family of the law, for the kernel.
        parameters: Its parameters, for the kernel.
        solve: Method of its class.
        law: The law.

    Equation:
        [EQ-DIST-INV-001], [EQ-DIST-ISF-001].

    References:
        [REF-BRENT-1973, Chapter 4].

    """
    return solve(law, lower_probability, upper_probability)


@_equation("EQ-DIST-INV-001")
def inverted(solve: Callable[[L, float, float], float]) -> Callable[..., float]:
    """Let compiled code answer for a method that inverts the tail of a law.

    Args:
        solve: Method ``solve(law, lower_probability, upper_probability)``.

    References:
        [EQ-DIST-INV-001].

    """

    @functools.wraps(solve)
    def invert(law: L, lower: float, upper: float) -> float:
        """Ask the kernel first.

        References:
            [EQ-DIST-INV-001].

        """
        if kernel_answers("law_inverse"):
            known = known_law(law)
            if known is not None:
                return _law_inverse(lower, upper, known[0], known[1], solve, law)
        return solve(law, lower, upper)

    return invert


@_compiled("law_draws")
@_source("REF-DEVROYE-1986", where=None, relation="background")
@_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
def _law_draws(
    seed: int,
    size: int,
    number: int,
    parameters: tuple[Any, ...],
    draw: Callable[..., tuple[float, ...]],
) -> tuple[float, ...]:
    """Return draws from a law with a new generator.

    Args:
        seed: Seed of the generator.
        size: Number of draws.
        number: Family of the law, for the kernel.
        parameters: Its parameters, for the kernel.
        draw: Method of the law.

    References:
        [REF-DEVROYE-1986], [REF-MATSUMOTO-NISHIMURA-1998].

    """
    return draw(size, seed=seed)


@_source("REF-DEVROYE-1986", where=None, relation="background")
def drawn(
    sample: Callable[Concatenate[L, P], tuple[float, ...]],
) -> Callable[Concatenate[L, P], tuple[float, ...]]:
    """Let compiled code answer for the method ``sample`` of a law.

    Args:
        sample: Method ``sample(law, size=1, *, seed=None)``.

    References:
        [REF-DEVROYE-1986].

    """

    @functools.wraps(sample)
    def draw(
        law: Any, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Ask the kernel first.

        References:
            [REF-DEVROYE-1986].

        """
        method: Any = sample
        known = known_law(law) if kernel_answers("law_draws") else None
        if known is None:
            return tuple(method(law, size, seed=seed))
        checked = require_non_negative_integer(size, name="size")
        stream = resolve_stream(seed)
        return _law_draws(
            stream.seed, checked, *known, functools.partial(method, law)
        )

    return draw  # type: ignore[return-value]


@_source("REF-UNCERTIS-API", where=None, relation="background")
def end_or(value: float | None, otherwise: float = math.inf) -> float:
    """Return an end of a support, and an infinite one instead of ``None``.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    return otherwise if value is None else value
