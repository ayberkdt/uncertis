"""Run the parts of the campaign and report.

References:
    [REF-UNCERTIS-REPORTING].

"""

from __future__ import annotations

import random
from collections.abc import Callable

from tools import information_campaign
from tools.groups_campaign.__main__ import run_parts
from tools.groups_campaign._tally import Tally
from tools.information_campaign import designs, links, variables

PARTS: dict[str, tuple[Callable[[random.Random, int], Tally], int]] = {
    "channels": (links.channels, 500),
    "costs": (links.costs, 200),
    "rates": (links.rates, 300),
    "codes": (links.codes, 60),
    "quantizers": (links.quantizers, 200),
    "descriptions": (links.descriptions, 100),
    "trees": (links.trees, 60),
    "several": (variables.several, 400),
    "parts": (variables.parts, 200),
    "samples": (variables.samples, 500),
    "counted": (variables.counted, 2000),
    "tests": (variables.tests, 300),
    "estimators": (variables.estimators, 20),
    "projections": (variables.projections, 300),
    "programs": (designs.programs, 300),
    "control": (designs.control, 100),
}

if __name__ == "__main__":
    raise SystemExit(run_parts(str(information_campaign.__doc__), PARTS))
