"""Numbers that write down what happens to them, as far as other packages know them.

:mod:`uncertis.numerics.autodiff.recording` runs a function of the user once with such
numbers and repeats it later from the record. The checks of arguments lie below that
module, and some laws compute with functions that take only floats. Both ask here.

Decision record: docs/adr/ADR-0715-recorded-functions.md

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from uncertis._scimeta import source as _source

__all__ = ["Followed", "UnfaithfulFunctionError", "on_floats"]


class UnfaithfulFunctionError(RuntimeError):
    """A function returned other numbers for the same arguments.

    This says something about all results so far and not about one point. So it is no
    failed run of a model, which may be left out.

    References:
        [REF-UNCERTIS-VALIDATION].

    """


class Followed:
    """A number that is followed through a function.

    It stands for a float. A conversion with ``float()`` would lose its track, so it
    raises an error.

    References:
        [REF-UNCERTIS-VALIDATION].

    """

    __slots__ = ()

    @_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
    def is_finite(self) -> bool:
        """Return whether the number is finite, and write down that this was asked.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        raise NotImplementedError

    @_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
    def passed_to(
        self, function: Callable[..., float], numbers: tuple[Any, ...]
    ) -> Any:
        """Call a function with floats and write down the call.

        Args:
            function: Function of floats that returns a float.
            numbers: Its arguments; this number is one of them.

        References:
            [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

        """
        raise NotImplementedError


@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def on_floats(function: Callable[..., float], *numbers: float) -> float:
    """Return ``function(*numbers)`` for a function that takes only floats.

    If one of the numbers is followed, the function gets the values of all of them, and
    the call is one step of the record. The function must depend on its arguments alone.

    Args:
        function: Function of floats that returns a float.
        numbers: Its arguments.

    Returns:
        The result; followed as well if an argument is.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    for number in numbers:
        if isinstance(number, Followed):
            return cast(float, number.passed_to(function, numbers))
    return function(*numbers)
