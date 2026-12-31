"""Error-controlled and composite quadrature.

Gauss-Kronrod and double-exponential rules, and Gauss rules for mean values.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
