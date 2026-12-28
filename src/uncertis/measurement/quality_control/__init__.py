"""Gauge studies (MSA).

Nested variance components, interlaboratory consensus fits and CUSUM/EWMA monitors.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
