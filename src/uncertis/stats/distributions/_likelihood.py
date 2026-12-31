"""The log likelihood of a sample under a law.

A fit evaluates one log density thousands of times: for every value of the sample, at
every trial of the optimizer. For the laws below the density is recorded once as a
function of the parameters and the point, and the compiled kernels repeat the record
along the sample (ADR-0715, ADR-0716). The sum has the bits of
``math.fsum(map(law.log_pdf, sample))``.

References:
    [EQ-INF-MLE-GEN-001], [EQ-AD-REPLAY-001].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import fields
from functools import cache, lru_cache
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import kernel_answers
from uncertis.numerics.autodiff.recording import RecordedFunction

__all__ = ["RECORDED_LAWS", "log_likelihood"]

#: Laws of this package that are determined by the numbers in their fields and whose log
#: density consists of operations that can be recorded
RECORDED_LAWS: Final = frozenset(
    {
        *("Beta", "Cauchy", "ChiSquare", "Exponential", "FisherF", "Gamma"),
        *("GeneralizedExtremeValue", "GeneralizedPareto", "Gumbel", "Laplace"),
        *("LogNormal", "Logistic", "Normal", "Rayleigh", "StudentT", "Weibull"),
    }
)
#: Shorter samples are not worth the preparations.
_SHORTEST: Final = 4


@cache
@_source("REF-UNCERTIS-API", where=None, relation="background")
def _parameters_of(kind: type[Any]) -> tuple[str, ...]:
    """Return the names of the parameters of a law that is recorded, else nothing.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    own = kind.__module__.startswith(__package__ or "-")
    if not own or kind.__name__ not in RECORDED_LAWS:
        return ()
    return tuple([field.name for field in fields(kind) if field.init])


@lru_cache(maxsize=128)
@_source("REF-UNCERTIS-API", where=None, relation="background")
def _record_of(
    kind: type[Any], names: tuple[str, ...], choices: tuple[tuple[str, str], ...]
) -> RecordedFunction:
    """Return the density of a law as one function of its numbers and the point.

    Args:
        kind: Class of the law.
        names: The parameters that are floats.
        choices: The other ones with their values.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """

    @_equation("EQ-INF-MLE-GEN-001")
    def density(numbers: Any) -> Any:
        """Return the log density for the parameters in front at the last number.

        References:
            [EQ-INF-MLE-GEN-001].

        """
        given = dict(zip(names, numbers, strict=False), **dict(choices))
        return kind(**given).log_pdf(numbers[-1])

    # A few points may need the function itself, which is no concern of the user.
    return RecordedFunction(density, len(names) + 1, warn=False)


@_equation("EQ-INF-MLE-GEN-001")
@_source("REF-CASELLA-BERGER-2002", where="Section 7.2", relation="background")
def log_likelihood(law: Any, sample: Sequence[float]) -> float:
    """Return ``sum_i log f(x_i)`` for a law with a method ``log_pdf``.

    Args:
        law: A continuous law, one of this package or any other.
        sample: Finite values.

    Returns:
        The sum of the log densities, rounded once.

    Raises:
        ValueError: If the law raises it for one of the values.

    References:
        [EQ-INF-MLE-GEN-001], [REF-CASELLA-BERGER-2002, Section 7.2].

    """
    if len(sample) >= _SHORTEST and kernel_answers("record"):
        kind: Any = type(law)
        names = _parameters_of(kind)
        given = [(name, getattr(law, name)) for name in names]
        numbers = [(name, v) for name, v in given if type(v) is float]
        choices = tuple([(name, v) for name, v in given if type(v) is str])
        if given and len(numbers) + len(choices) == len(given):
            record = _record_of(kind, tuple([name for name, _ in numbers]), choices)
            return math.fsum(record.along([v for _, v in numbers], sample))
    return math.fsum(map(law.log_pdf, sample))
