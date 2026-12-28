"""Fisher information of non-standard noise and time models (AR(1).

Quantized, heteroscedastic, transfer function).
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
