"""Laws built from other laws or data.

Affine, mixture, truncation, empirical, maximum entropy.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
