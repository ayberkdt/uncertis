"""Laws on the positive half-line.

Exponential, gamma, chi-square, lognormal, Weibull, Rayleigh, F, Pareto.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
