"""Engineering decisions under uncertainty.

Structural and system reliability, risk measures and decision
analysis, exact system reliability on binary decision diagrams,
life-cycle cost and schedule risk, and aerospace applications. Import
from a subpackage, for example ``uncertis.engineering.reliability``.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
