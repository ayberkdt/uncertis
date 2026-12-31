"""Gauss-Newton.

Trust-region and Bayesian least-squares calibration of nonlinear models; discrepancy
and multifidelity.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
