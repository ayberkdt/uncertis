"""Random geometric programs with a reference from a conic solver.

References:
    [EQ-OPT-GP-001], [EQ-OPT-GP-002].

"""

from __future__ import annotations

import math
import random

from tools.groups_campaign._tally import Tally
from tools.information_campaign import _cones
from uncertis.numerics.optimize import solve_geometric


def programs(rng: random.Random, count: int) -> Tally:
    """Compare random geometric programs with a conic solver.

    References:
        [EQ-OPT-GP-001], [EQ-OPT-GP-002].

    """
    tally = Tally()
    for k in range(count):
        size = rng.randint(1, 8)
        inside = [rng.gauss(0, 1) for _ in range(size)]
        limits = []
        for _ in range(rng.randint(1, 10)):
            terms = []
            for _ in range(rng.randint(1, 5)):
                chosen = rng.sample(range(size), rng.randint(1, min(size, 4)))
                powers = tuple(
                    (i, rng.choice([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0]))
                    for i in chosen
                )
                terms.append((rng.gauss(0, 2), powers))
            value = math.log(
                math.fsum(
                    math.exp(b + math.fsum(e * inside[i] for i, e in a))
                    for b, a in terms
                )
            )
            room = rng.choice([1e-3, 0.5, 2.0])
            limits.append([(b - value - room, a) for b, a in terms])
        for i in range(size):
            limits += [[(-6.0, ((i, 1.0),))], [(-6.0, ((i, -1.0),))]]
        cost = [rng.gauss(0, 1) for _ in range(size)]
        found = solve_geometric(cost, limits)
        tally.expect(found.status == "optimal", f"{k}: {found.status}")
        tally.note("distance of the bounds", abs(found.gap))
        tally.note("steps", found.iterations)
        tally.expect(abs(found.gap) <= 1e-8, f"{k}: bounds {found.gap:.1e} apart")
        low, _ = _cones.geometric(cost, limits)
        off = abs(low - found.value)
        tally.note("difference from the reference", off)
        tally.expect(off <= 1e-6, f"{k}: reference differs by {off:.1e}")
    for k in range(count // 3):
        size, room = rng.randint(1, 6), rng.choice([1e-3, 1e-2, 1.0])
        powers = tuple((i, rng.choice([-2.0, -1.0, 1.0, 2.0])) for i in range(size))
        limits = [[(room, powers)], [(room, tuple((i, -e) for i, e in powers))]]
        for _ in range(rng.randint(0, 5)):
            limits.append(
                [
                    (rng.gauss(0, 1), ((rng.randrange(size), rng.choice([-1.0, 2.0])),))
                    for _ in range(rng.randint(1, 3))
                ]
            )
        found = solve_geometric([rng.gauss(0, 1) for _ in range(size)], limits)
        tally.outcomes[f"contradictions: {found.status}"] += 1
        tally.expect(found.status == "infeasible", f"contradiction {k}: {found.status}")
    return tally
