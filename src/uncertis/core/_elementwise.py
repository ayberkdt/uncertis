"""One formula for all components of short vectors, written out for each length.

A step of an integrator applies a formula such as ``y + h * k`` to every component of
a state. For four components the loop around the formula takes three times as long as
the arithmetic. :class:`Elementwise` writes the loop out: for vectors of length two the
function becomes ``return [y_0 + h * k_0, y_1 + h * k_1]``. The operations and their
order are those of the loop, so the results have the same bits, and components of other
types than ``float`` work as well.

Main entry points:
    ``Elementwise``: a formula; ``of(size)`` returns the function for one length.

Assumptions:
    The formula is a constant of the library. It becomes program text and must never
    come from a user.

Common pitfalls:
    - The function for a length is made once and kept. It is worth it only for lengths
      that occur many times, such as the dimension of a state.

"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any, Final

from uncertis._scimeta import source as _source

__all__ = ["Elementwise"]

#: Longest vector whose components are written out. Longer ones use a loop, whose
#: share of the time is small there.
_LONGEST: Final = 32


class Elementwise:
    """A formula that is applied to the components of equally long vectors.

    Args:
        formula: The text of the formula, for example ``"y + h * k"``.
        vectors: Names that stand for one component of a vector, in the order of the
            arguments.
        scalars: Names that stand for the same number in every component. They come
            first in the list of arguments.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No equation is evaluated.

    """

    __slots__ = ("_formula", "_made", "_scalars", "_vectors")

    @_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
    def __init__(
        self, formula: str, *, vectors: Sequence[str], scalars: Sequence[str] = ()
    ) -> None:
        """Keep the formula; the functions are made when they are needed.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 1.1]. No equation is evaluated.

        """
        self._formula = formula
        self._vectors = tuple(vectors)
        self._scalars = tuple(scalars)
        self._made: dict[int, Callable[..., list[Any]]] = {}

    @_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
    def of(self, size: int) -> Callable[..., list[Any]]:
        """Return the function for vectors with ``size`` components.

        It takes the scalars and then the vectors, and returns a list. Vectors of
        another length raise a ``ValueError``.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 1.1]. No equation is evaluated.

        """
        made = self._made.get(size)
        if made is None:
            made = self._made[size] = self._written(size)
        return made

    @_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
    def _written(self, size: int) -> Callable[..., list[Any]]:
        """Return the function for one length.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 1.1]. No equation is evaluated.

        """
        lines = [f"def run({', '.join([*self._scalars, *self._vectors])}):"]
        if 0 < size <= _LONGEST:
            names = re.compile(rf"\b({'|'.join(self._vectors)})\b")
            for vector in self._vectors:
                parts = "".join(f"{vector}_{i}, " for i in range(size))
                lines.append(f"    {parts}= {vector}")
            terms = [names.sub(rf"\1_{i}", self._formula) for i in range(size)]
            lines.append(f"    return [{', '.join(terms)}]")
        else:
            each = f"for {', '.join(self._vectors)}, in"
            pairs = f"zip({', '.join(self._vectors)}, strict=True)"
            lines.append(f"    return [{self._formula} {each} {pairs}]")
        space: dict[str, Any] = {}
        exec("\n".join(lines), space)  # noqa: S102 - constants of the library
        run: Callable[..., list[Any]] = space["run"]
        return run
