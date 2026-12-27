"""Copies of what the functions of a user return.

A function may write its result into the same list at every call. That is common where
memory matters, and nothing is wrong with it as long as each result is used before the
next call. The library often keeps several results side by side: the slopes of a step,
the samples of a scenario, the results of the blocks of a run. If it keeps the list
itself, all of them become the last one, and the answer is wrong without any sign.

Decision record: docs/adr/ADR-0709-results-of-users-are-copied.md

"""

from __future__ import annotations

from typing import Any, TypeVar

from uncertis._scimeta import source as _source

__all__ = ["kept"]

_T = TypeVar("_T")


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def kept(value: _T) -> _T:
    """Return a value that the function it came from cannot change later.

    Lists, dictionaries and arrays are copied, with everything in them. A tuple is
    copied if something in it was. All other objects are returned as they are.

    Args:
        value: What a function of the user returned.

    Returns:
        An equal value of the same type.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    kind = type(value)
    if kind is float:
        return value
    found: Any = value
    if kind is list:
        plain = {*map(type, found)} <= {float}
        found = found.copy() if plain else [kept(entry) for entry in found]
    elif kind is tuple:
        if not {*map(type, found)} <= {float}:
            entries = [kept(entry) for entry in found]
            if any(new is not old for new, old in zip(entries, found, strict=True)):
                found = tuple(entries)
    elif kind is dict:
        found = {key: kept(entry) for key, entry in found.items()}
    elif hasattr(kind, "__array_interface__"):
        found = found.copy()
    copied: _T = found
    return copied
