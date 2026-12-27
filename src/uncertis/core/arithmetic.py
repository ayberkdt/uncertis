"""Whether floats behave as the library assumes, in this process and thread (ADR-0705).

The error bounds of the library, above all the proved ones, hold for IEEE 754
arithmetic with 53 digits, rounding to nearest and gradual underflow. Python starts with
that. But the processor has switches for the direction of rounding and for replacing
very small numbers by zero, and a compiled library can change them for the whole thread
when it is loaded. GCC before version 13 did so for every shared library that was linked
with ``-ffast-math``. No error appears; the results are just different.

:func:`check_arithmetic` looks for such a change with a few operations whose results
are known. The functions of :mod:`uncertis.numerics.verified` do so at every call and
refuse to return a proof on wrong ground.

Main entry points:
    ``check_arithmetic``: a report with everything that is not as assumed.
    ``require_arithmetic``: the same as an error.

Assumptions:
    None; this module is about the assumptions of the others.

Common pitfalls:
    - The switches belong to a thread. A check in one thread says nothing about another.
    - A library that is loaded later can change them after the check.

Experimental (unreleased; ADR-0705).

References:
    [EQ-NUM-ARITH-001], [REF-GOLDBERG-1991].

"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

__all__ = [
    "ArithmeticReport",
    "UnsoundArithmeticError",
    "check_arithmetic",
    "require_arithmetic",
]

_FORMAT: Final = "floats are not IEEE 754 numbers with 53 digits"
_NEAREST: Final = "sums and products are not rounded to the nearest float"
_TWICE: Final = "sums are rounded twice, first to a longer format"
_RESULTS: Final = "results below 2**-1022 become zero"
_OPERANDS: Final = "operands below 2**-1022 count as zero"
_QUOTIENTS: Final = "quotients or square roots are not rounded to the nearest float"
#: Is the format right? It cannot change while the process runs.
_KNOWN_FORMAT: Final = (
    sys.float_info.mant_dig,
    sys.float_info.max_exp,
    sys.float_info.min_exp,
) == (53, 1024, -1021)


class UnsoundArithmeticError(RuntimeError):
    """Floats do not behave as a proof needs it.

    References:
        [EQ-NUM-ARITH-001].

    """


@dataclass(frozen=True, slots=True)
class ArithmeticReport:
    """What is not as assumed in the arithmetic of a thread.

    Attributes:
        violations: One sentence for each difference; empty if there is none.

    References:
        [EQ-NUM-ARITH-001].

    """

    violations: tuple[str, ...]

    @property
    @_equation("EQ-NUM-ARITH-001")
    def sound(self) -> bool:
        """Return whether everything is as assumed.

        References:
            [EQ-NUM-ARITH-001].

        """
        return not self.violations


@_source("REF-GOLDBERG-1991", where=None, relation="background")
@_equation("EQ-NUM-ARITH-001")
def check_arithmetic() -> ArithmeticReport:
    """Return what is not as assumed in the arithmetic of the present thread.

    Equation:
        [EQ-NUM-ARITH-001].

    References:
        [EQ-NUM-ARITH-001], [REF-GOLDBERG-1991].

    """
    # The numbers are arguments, because the compiler of Python would do the
    # operations on constants itself.
    return ArithmeticReport(_violations(1.0, 2.0**-53, 2.0**-530, 2.0**-1060, 3.0))


@_equation("EQ-NUM-ARITH-001")
def require_arithmetic() -> None:
    """Refuse to go on if the arithmetic of the thread is not as assumed.

    Raises:
        UnsoundArithmeticError: With everything that differs.

    References:
        [EQ-NUM-ARITH-001].

    """
    violations = _violations(1.0, 2.0**-53, 2.0**-530, 2.0**-1060, 3.0)
    if violations:
        raise UnsoundArithmeticError(
            f"{'; '.join(violations)}. A compiled library may have changed the state "
            "of the processor in this thread"
        )


@_equation("EQ-NUM-ARITH-001")
def _violations(
    one: float, half: float, small: float, least: float, three: float
) -> tuple[str, ...]:
    """Return one sentence for every property that does not hold.

    Args:
        one: The number 1.
        half: ``2**-53``, half of the distance from 1 to the next float.
        small: ``2**-530``, whose square is below the normal range.
        least: ``2**-1060``, a number below the normal range; divided by ``small``
            it is a normal number again.
        three: The number 3.

    Equation:
        [EQ-NUM-ARITH-001].

    References:
        [EQ-NUM-ARITH-001].

    """
    step = half + half
    found = [] if _KNOWN_FORMAT else [_FORMAT]
    # A tie goes to the even neighbour, and what is above it goes up, on both sides.
    if (
        one + half != one
        or -one - half != -one
        or one + 1.5 * half != one + step
        or -one - 1.5 * half != -one - step
        or (one + step) + half != one + 2.0 * step
        or (one + step) * (one + step) != one + 2.0 * step
    ):
        found.append(_NEAREST)
    elif one + (half + half / 2048.0) != one + step:
        found.append(_TWICE)
    if small * small == 0.0:
        found.append(_RESULTS)
    if least / small == 0.0 or not least > 0.0:
        found.append(_OPERANDS)
    if one / three != 0.3333333333333333 or math.sqrt(one + one) != 1.4142135623730951:
        found.append(_QUOTIENTS)
    return tuple(found)
