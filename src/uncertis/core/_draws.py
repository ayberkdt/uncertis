"""Rows of random numbers from a generator of the module ``random``.

Sampling methods need many points at a time: rows of uniform numbers, of standard
normal variables, or of both. The functions here draw them in the order in which a loop
over rows and columns asks for them. So a method can take a whole table where it took
one number after the other, and gets the same numbers.

A kernel cannot draw from an object of Python without a call for every number. It gets
the state of the generator instead, and the generator gets the state behind the last
number. :func:`drawn_by` does this for all functions that draw.

Assumptions:
    A generator serves one thread at a time.

References:
    [REF-MATSUMOTO-NISHIMURA-1998].

"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any, Final, TypeVar, cast

from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled, kernel_answers

__all__ = [
    "drawn_by",
    "normal_and_uniform_rows",
    "normal_rows",
    "open_unit_row",
    "uniform_rows",
]

F = TypeVar("F", bound=Callable[..., Any])
Row = tuple[float, ...]

#: The smallest distance of a uniform number from 0 and from 1.
_LEAST: Final = 2.0**-53


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _named_after(function: Callable[..., Any]) -> Callable[[F], F]:
    """Return a decorator that names a function after another one, for reports.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """

    @_source("REF-UNCERTIS-API", where=None, relation="background")
    def name(other: F) -> F:
        """Give the function its name.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        other.__module__ = function.__module__
        other.__name__ = other.__qualname__ = f"{function.__name__}_from_state"
        return other

    return name


@_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
def drawn_by(name: str, fewest: int, numbers: Callable[..., int]) -> Callable[[F], F]:
    """Return a decorator that lets a kernel draw for a function.

    The function takes a generator and other arguments. The kernel takes the state of
    the generator in its place and returns the result with the next state. Taking the
    state out and putting it back costs as much as some hundred numbers, so the kernel
    is only asked for more than these. An instance of a derived class may draw in
    another way and is left to the function.

    Args:
        name: Name of the kernel.
        fewest: The smallest number of numbers for which it is asked.
        numbers: Returns from the other arguments how many numbers are needed.

    References:
        [REF-MATSUMOTO-NISHIMURA-1998]. No equation is evaluated.

    """

    @_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
    def put_in_front(function: F) -> F:
        """Return the function that asks the kernel first.

        References:
            [REF-MATSUMOTO-NISHIMURA-1998]. No equation is evaluated.

        """

        @_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
        @compiled(name)
        @_named_after(function)
        def from_state(state: Any, *arguments: Any) -> tuple[Any, Any]:
            """Return what the function draws from a state, and the next state.

            References:
                [REF-MATSUMOTO-NISHIMURA-1998]. No equation is evaluated.

            """
            if state is None:
                return function(None, *arguments), None
            generator = random.Random()
            generator.setstate(state)
            return function(generator, *arguments), generator.getstate()

        @wraps(function)
        def draw(generator: random.Random | None, *arguments: Any) -> Any:
            """Call the kernel with the state of the generator, or the function.

            References:
                [REF-MATSUMOTO-NISHIMURA-1998]. No equation is evaluated.

            """
            if not kernel_answers(name) or numbers(*arguments) < fewest:
                return function(generator, *arguments)
            if generator is None:
                return from_state(None, *arguments)[0]
            if type(generator) is not random.Random:
                return function(generator, *arguments)
            found, state = from_state(generator.getstate(), *arguments)
            generator.setstate(state)
            return found

        return cast(F, draw)

    return put_in_front


@_source("REF-OWEN-2013", where="Section 17.1", relation="background")
def open_unit_row(row: Sequence[float]) -> Row:
    """Return coordinates of the unit cube with 0 and 1 moved to the next inner number.

    Quantiles are infinite at 0 and 1. A row that lies inside of ``[2^-53, 1 - 2^-53]``
    already comes back as it is.

    References:
        [REF-OWEN-2013, Section 17.1]. No equation is evaluated.

    """
    if min(row) < _LEAST or max(row) > 1.0 - _LEAST:
        return tuple([min(max(value, _LEAST), 1.0 - _LEAST) for value in row])
    return tuple(row)


@_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
@drawn_by("uniform_rows", 256, lambda size, dimension: size * dimension)
def uniform_rows(
    generator: random.Random, size: int, dimension: int
) -> tuple[Row, ...]:
    """Return ``size`` rows of numbers from ``generator.random()``, none of them 0.

    References:
        [REF-MATSUMOTO-NISHIMURA-1998]. No equation is evaluated.

    """
    draw = generator.random
    return tuple(
        [open_unit_row([draw() for _ in range(dimension)]) for _ in range(size)]
    )


@_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
@drawn_by("normal_rows", 128, lambda _, size, dimension: size * dimension)
def _normal_rows(
    generator: random.Random, centre: Sequence[float] | None, size: int, dimension: int
) -> tuple[Row, ...]:
    """Return rows of ``gauss(0.0, 1.0)``, each with a centre added if there is one.

    References:
        [REF-MATSUMOTO-NISHIMURA-1998]. No equation is evaluated.

    """
    draw = generator.gauss
    rows = [[draw(0.0, 1.0) for _ in range(dimension)] for _ in range(size)]
    if centre is None:
        return tuple(map(tuple, rows))
    return tuple(
        [tuple([z + c for z, c in zip(row, centre, strict=True)]) for row in rows]
    )


@_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
def normal_rows(
    generator: random.Random,
    size: int,
    dimension: int,
    centre: Sequence[float] | None = None,
) -> tuple[Row, ...]:
    """Return ``size`` rows of numbers from ``generator.gauss(0.0, 1.0)``.

    Args:
        generator: Generator of random numbers.
        size: Number of rows.
        dimension: Numbers in a row.
        centre: Vector that is added to each row.

    Returns:
        The rows.

    References:
        [REF-MATSUMOTO-NISHIMURA-1998]. No equation is evaluated.

    """
    return _normal_rows(generator, centre, size, dimension)


@_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
@drawn_by("paired_rows", 100, lambda size, dimension: size * dimension)
def normal_and_uniform_rows(
    generator: random.Random, size: int, dimension: int
) -> tuple[tuple[Row, ...], tuple[Row, ...]]:
    """Return rows of ``gauss(0.0, 1.0)`` and rows of ``random()``, drawn in turns.

    References:
        [REF-MATSUMOTO-NISHIMURA-1998]. No equation is evaluated.

    """
    gauss, uniform = generator.gauss, generator.random
    normal: list[Row] = []
    chances: list[Row] = []
    for _ in range(size):
        pairs = [(gauss(0.0, 1.0), uniform()) for _ in range(dimension)]
        normal.append(tuple([z for z, _ in pairs]))
        chances.append(tuple([chance for _, chance in pairs]))
    return tuple(normal), tuple(chances)
