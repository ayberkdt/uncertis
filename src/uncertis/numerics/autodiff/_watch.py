"""What a function did while it ran on numbers with derivatives.

The derivatives of a function are exact if all that happens to these numbers are the
operations of arithmetic and of :class:`~uncertis.numerics.admath`. Two other things are
counted here, because a derivative can be wrong after them:

- A *decision* is a comparison of such a number. The result of a search that is steered
  by comparisons, such as a bisection, is a constant. Its derivative is zero, although
  the result depends on the arguments.
- A *copy* takes the place of a function that is written with ``math``
  (:func:`~uncertis.numerics.with_admath`).

:class:`~uncertis.numerics.autodiff.differentiated.Differentiated` compares such
derivatives with the function. All threads count together: another one can cause a
comparison that is not needed, and none is left out for this reason.

References:
    [REF-GRIEWANK-WALTHER-2008].

"""

from __future__ import annotations

from typing import Final

__all__: list[str] = []

#: Number of comparisons and of copies since the start of the program
DECISIONS: Final = [0]
COPIES: Final = [0]
#: A search with so few decisions finds one of some hundred numbers. Such a function is
#: constant between its steps, so that zero is its derivative.
FEW: Final = 8
