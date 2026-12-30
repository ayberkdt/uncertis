"""Numbers of other packages as floats of Python.

The methods of the library calculate with floats of Python. Measurements often come
in arrays of NumPy, and a list may hold numbers of NumPy or whole numbers. Used as they
are, such numbers cost time, and some change the result: a product of two numbers with
32 bits is rounded to 32 bits, and a product of whole numbers of NumPy can overflow
without a word. So the methods read them first, with the functions of this module. NumPy
itself is not needed and not loaded.

Main entry points:
    ``plain``: an array as nested lists of floats.
    ``floats_of``: a tuple of numbers of several types as floats.
    ``floats_by_the_first``: a vector or matrix whose first number is no float.

Common pitfalls:
    - Masked arrays, matrices of the class ``numpy.matrix`` and arrays of other packages
      stay as they are. A loop over them gives something else than numbers.

References:
    [REF-UNCERTIS-API]. No mathematical equation is evaluated.

"""

from __future__ import annotations

from numbers import Real
from typing import Any

from uncertis._scimeta import source as _source

__all__ = ["floats_by_the_first", "floats_of", "plain"]

_ROWS = frozenset({tuple, list})


@_source("REF-UNCERTIS-API", where=None, relation="background")
def plain(values: Any) -> Any:
    """Return an array of NumPy as nested lists of floats, everything else as it is.

    Args:
        values: Any object. Arrays of floats with up to 64 bits or of whole numbers are
            read.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    kind = type(values)
    if kind.__name__ != "ndarray" or kind.__module__ != "numpy":
        return values
    entries = values.dtype
    if entries.kind == "f" and entries.itemsize <= 8:
        return values.tolist()
    return values.astype(float).tolist() if entries.kind in "iu" else values


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _is_read(kind: type) -> bool:
    """Return whether numbers of a type are read here; truth values are none.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    if kind is int or issubclass(kind, float):
        return True
    return kind.__module__ == "numpy" and issubclass(kind, Real)


@_source("REF-UNCERTIS-API", where=None, relation="background")
def floats_of(numbers: tuple[Any, ...]) -> tuple[Any, ...]:
    """Return whole numbers and the numbers of NumPy as floats of Python.

    Args:
        numbers: Numbers. If one of them is of another type, or too large for a float,
            all of them are returned as they are.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    if all(map(_is_read, set(map(type, numbers)))):
        try:
            return tuple(map(float, numbers))
        except OverflowError:
            pass
    return numbers


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _read(values: Any) -> Any:
    """Return a vector or a matrix with floats of Python, or the object itself.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    values = plain(values)
    if type(values) is not list and type(values) is not tuple:
        return values
    rows = all(
        kind in _ROWS or kind.__name__ == "ndarray" for kind in set(map(type, values))
    )
    return tuple(map(_read, values)) if rows else floats_of(tuple(values))


@_source("REF-UNCERTIS-API", where=None, relation="background")
def floats_by_the_first(values: Any) -> Any:
    """Return a vector or a matrix with floats of Python if its first number is none.

    One look has to be enough for the functions that use this: they are called often and
    with small matrices. A list that begins with a float of Python stays as it is.

    Args:
        values: Numbers, or rows of numbers.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    first = values
    while type(first) is tuple or type(first) is list:
        if not first:
            return values
        first = first[0]
    return values if type(first) is float else _read(values)
