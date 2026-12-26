"""Random geometric programs and random control loops.

References:
    [EQ-OPT-GP-001], [EQ-OPT-GP-002], [EQ-CTL-INFO-002], [EQ-CTL-INFO-003].

"""

from __future__ import annotations

import math
import random

import numpy as np
from scipy import linalg

from tools.groups_campaign._tally import Tally
from tools.information_campaign import _cones
from uncertis.dynamics.control import information_for_control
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


def control(rng: random.Random, count: int) -> Tally:
    """Close the loop of random designs and compare cost and information.

    References:
        [EQ-CTL-INFO-001], [EQ-CTL-INFO-002], [EQ-CTL-INFO-003].

    """
    tally = Tally()
    generator = np.random.default_rng(rng.randrange(2**32))
    for k in range(count):
        n = int(generator.integers(1, 6))
        m = int(generator.integers(1, n + 1))
        a = generator.normal(size=(n, n))
        a *= generator.uniform(0.5, 1.5) / max(abs(np.linalg.eigvals(a)))
        b = generator.normal(size=(n, m))
        g = generator.normal(size=(n, n))
        w = g @ g.T + 0.1 * np.eye(n)
        q = np.diag(generator.uniform(0.1, 2.0, n))
        r = np.eye(m) * generator.uniform(0.1, 1.0)
        s = linalg.solve_discrete_are(a, b, q, r)
        least = float(np.trace(s @ w))
        cost = least * (1.0 + float(generator.choice([0.01, 0.1, 1.0, 5.0])))
        found = information_for_control(
            a.tolist(),
            b.tolist(),
            w.tolist(),
            q.tolist(),
            r.tolist(),
            cost,
            unit="nats",
        )
        c, gain = np.array(found.sensor), np.array(found.filter_gain)
        feedback = np.array(found.feedback)
        jump = gain @ c
        # Error e = x - z and estimate z:
        # e+ = (I - G C)(A e + w) - G v and z+ = (A - B K) z + G (C (A e + w) + v).
        keep = np.eye(n) - jump
        both = np.block([[keep @ a, np.zeros((n, n))], [jump @ a, a - b @ feedback]])
        entry = np.block([[keep, -gain], [jump, gain]])
        noise = entry @ linalg.block_diag(w, np.eye(n)) @ entry.T
        x = linalg.solve_discrete_lyapunov(both, noise)
        error, estimate = x[:n, :n], x[n:, n:]
        state = error + estimate + x[:n, n:] + x[n:, :n]
        paid = np.trace(q @ state) + np.trace(feedback.T @ r @ feedback @ estimate)
        ahead = a @ error @ a.T + w
        used = 0.5 * float(np.linalg.slogdet(ahead)[1] - np.linalg.slogdet(error)[1])
        off = abs(paid - found.cost) / cost, abs(used - found.information)
        tally.note("cost, relative difference", off[0])
        tally.note("information, difference", off[1])
        tally.expect(max(off) <= 1e-8, f"{k}: differs by {off}")
        tally.expect(paid <= cost * (1.0 + 1e-8), f"{k}: cost {paid} above {cost}")
        gap = found.information - found.lower
        tally.note("distance from the lower bound", gap)
        tally.expect(gap <= 2e-9, f"{k}: bounds {gap:.1e} apart")
        weight = feedback.T @ (r + b.T @ s @ b) @ feedback
        size = max(float(np.linalg.det(w) * np.linalg.det(weight)), 0.0)
        simple = (n / 2.0) * math.log(
            abs(float(np.linalg.det(a))) ** (2.0 / n)
            + n * size ** (1.0 / n) / (cost - least)
        )
        tally.expect(simple <= found.information + 1e-9, f"{k}: below a known bound")
        rate = math.fsum(math.log(v) for v in abs(np.linalg.eigvals(a)) if v > 1.0)
        tally.expect(rate <= found.information + 1e-9, f"{k}: below the least rate")
        if n == 1:
            exact = 0.5 * math.log(
                a[0, 0] ** 2 + w[0, 0] * weight[0, 0] / (cost - least)
            )
            tally.expect(
                abs(max(exact, 0.0) - found.information) <= 1e-12, f"{k}: formula"
            )
            tally.outcomes["compared with the formula for one state"] += 1
    return tally
