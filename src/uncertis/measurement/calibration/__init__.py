"""Calibration lines and curves.

Errors-in-variables, matrix-gain multichannel models, polynomial and nonlinear
calibration, held-out checks, detection limits.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
