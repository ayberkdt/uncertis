"""Calibration chains.

Certificates, recalibration intervals, drift and out-of-tolerance survival models.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
