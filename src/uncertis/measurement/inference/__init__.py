"""Multiple imputation.

Simulation-based calibration, posterior sensitivity, and functional-data and
correlation tools.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
