"""Dynamic calibration of sensors.

Deconvolution, timing errors and ARX/ARMAX/state-space identification.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
