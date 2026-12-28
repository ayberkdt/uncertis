"""Classical.

Rank, exact, multiple-comparison and anytime-valid tests, intervals, resampling, EDF
goodness-of-fit and the null distributions they use.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
