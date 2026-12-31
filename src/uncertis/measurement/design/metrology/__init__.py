"""Measurement-aware information-gain designs.

Goal-oriented, tail, changeover and calibration variants.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
