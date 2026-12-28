"""Sequential decisions.

Bandits, best-arm identification, MDPs, off-policy evaluation.
"""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)
