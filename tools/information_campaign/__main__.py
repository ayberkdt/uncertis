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
from tools.information_campaign import (
    bands,
    choices,
    designs,
    geometry,
    laws,
    links,
    meshes,
    processes,
    repeated_loads,
    stiff,
    variables,
)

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
    "curves": (geometry.curves, 200),
    "surfaces": (geometry.surfaces, 200),
    "spreading": (geometry.spreading, 100),
    "shortest": (geometry.shortest, 200),
    "round trips": (geometry.round_trips, 100),
    "turning": (geometry.turning, 50),
    "plans": (geometry.plans, 12),
    "bands": (bands.bands, 100_000),
    "families": (laws.families, 100),
    "normal laws": (laws.normal_laws, 100),
    "curved models": (laws.curved_models, 100),
    "biases": (laws.biases, 20_000),
    "edges": (laws.edges, 5),
    "topology": (meshes.topology, 400),
    "tones": (meshes.tones, 100),
    "distances": (meshes.distances, 100),
    "flows": (meshes.flows, 100),
    "fields": (meshes.fields, 100),
    "stiff": (stiff.stiff, 8),
    "constraints": (stiff.constraints, 4),
    "events": (stiff.happenings, 50),
    "sensitivities": (stiff.sensitivities, 4),
    "cycles": (repeated_loads.cycles, 1000),
    "life curves": (repeated_loads.life_curves, 2000),
    "cracks": (repeated_loads.cracks, 100),
    "inspections": (repeated_loads.inspections, 5),
    "whole numbers": (choices.whole_numbers, 300),
    "goals": (choices.goals, 200),
    "goals with limits": (choices.goals_with_limits, 5),
    "rough functions": (choices.rough_functions, 20),
    "hidden states": (choices.hidden_states, 200),
    "large processes": (processes.large_processes, 100),
    "triggered events": (processes.triggered_events, 200),
}

if __name__ == "__main__":
    raise SystemExit(run_parts(str(information_campaign.__doc__), PARTS))
