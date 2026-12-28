"""Local minimizers for smooth or derivative-free objectives with optional box bounds.

BFGS, L-BFGS, Nelder-Mead, multi-start, trust region.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
