"""Fatigue: cycles, life curves, growth of cracks and inspections.

Parts that carry their load once with ease break after a million repetitions. This
package counts the repetitions in an irregular load, sums their damage, lets cracks
grow, and computes the risk that is left between inspections.

Main entry points:
    ``count_cycles``: the cycles of an irregular load.
    ``LifeCurve``, ``fit_life_curve``: cycles until failure, also from tests.
    ``GrowthLaw``, ``Crack``: growth of a crack, life and critical size.
    ``inspection_risk``: probabilities of failure with a plan of inspections.

Assumptions:
    Damage adds up without regard to the order of the loads. One size describes a crack.

Common pitfalls:
    - All numbers have to be in the same units; coefficients of growth laws change with
      them.
    - The scatter of lives is large. A median life is no design life.

Guide: docs/foundations/fatigue-and-cracks.md

References:
    [REF-DOWNING-SOCIE-1982], [REF-MINER-1945], [REF-PARIS-ERDOGAN-1963],
    [REF-FORMAN-KEARNEY-ENGLE-1967], [REF-NEWMAN-1984].

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from uncertis.engineering.fatigue.cracks import Crack, GrowthLaw
    from uncertis.engineering.fatigue.cycles import (
        CycleCount,
        LoadCycle,
        count_cycles,
        turning_points,
    )
    from uncertis.engineering.fatigue.inspections import (
        DetectionCurve,
        InspectionRisk,
        inspection_risk,
    )
    from uncertis.engineering.fatigue.life_curves import (
        LifeCurve,
        LifeCurveFit,
        equivalent_range,
        fit_life_curve,
    )
else:
    from uncertis._on_demand import names_of

    __getattr__, __dir__ = names_of(__name__)

__all__ = [
    "Crack",
    "CycleCount",
    "DetectionCurve",
    "GrowthLaw",
    "InspectionRisk",
    "LifeCurve",
    "LifeCurveFit",
    "LoadCycle",
    "count_cycles",
    "equivalent_range",
    "fit_life_curve",
    "inspection_risk",
    "turning_points",
]
