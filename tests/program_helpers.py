"""Random formulas and exact comparisons for the tests of recorded programs."""

from __future__ import annotations

import math
import random
import struct
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from uncertis.numerics import admath

UNARY = (
    "sqrt exp expm1 log log1p log2 log10 sin cos tan asin acos atan sinh cosh tanh "
    "erf erfc lgamma digamma trigamma"
).split()
CONSTANTS = (0.1, 2, -3, Fraction(1, 3), -0.5, 10**20, 1e300, 5e-324, 0.0, -0.0, 7.25)
SPECIAL = (0.0, -0.0, 1.0, -1.0, 1e308, -1e308, 5e-324, math.inf, -math.inf, math.nan)


def random_function(stream: random.Random, size: int) -> Callable[[Sequence[Any]], Any]:
    """Return a function of random operations; it is the same at every call."""
    seed = stream.getrandbits(32)

    def function(x: Sequence[Any]) -> Any:
        choice = random.Random(seed)
        pool = list(x)
        while len(pool) < size:
            a = choice.choice(pool[-6:])
            b = choice.choice([*pool, *CONSTANTS])
            kind = choice.randrange(12)
            if kind < 6:
                pool.append((a + b, a - b, a * b, b - a, b * a, a + b)[kind])
            elif kind == 6:
                zero = isinstance(b, float | int | Fraction) and b == 0
                pool.append(b / a if choice.random() < 0.5 else a / (3 if zero else b))
            elif kind == 7:
                pool.append(a * a if choice.random() < 0.6 else -a)
            elif kind == 8:
                pool.append(a ** choice.choice((2, 3, -1, -2, 0.5, 1.5)))
            elif kind == 9:
                pool.append(getattr(admath, choice.choice(UNARY))(a))
            elif kind == 10:
                pool.append(abs(a))
            else:
                pool.append(admath.atan2(a, b))
        return pool[-3:]

    return function


def outcome(call: Callable[[], Sequence[Any]]) -> tuple[Any, ...]:
    """Return the types and bits of the results, or the error with its text."""
    try:
        values = call()
    except (ArithmeticError, ValueError, TypeError) as error:
        return type(error).__name__, str(error)
    found: list[Any] = []
    for value in values:
        parts = (value.real, value.imag) if isinstance(value, complex) else (value,)
        for part in parts:
            bits = struct.pack("<d", part) if type(part) is float else repr(part)
            # All missing numbers count as one: the sign of a NaN has no meaning.
            found.append("nan" if part != part else bits)
        found.append(type(value).__name__)
    return tuple(found)
