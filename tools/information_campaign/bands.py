"""Coverage of the bands for whole regression curves.

References:
    [EQ-LM-BAND-001].

"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from tools.groups_campaign._tally import Tally
from uncertis.numerics import admath
from uncertis.stats.inference import regression_band

# Basis, places of the readings, and the interval of the band.
DESIGNS: dict[str, tuple[Any, Any, tuple[float, float]]] = {
    "line": (lambda x: [1, x], np.linspace(0, 5, 8), (0, 5)),
    "line, seen far away": (lambda x: [1, x], np.linspace(0, 1, 8), (-3, 6)),
    "parabola": (lambda x: [1, x, x * x], np.linspace(0, 2, 10), (0, 2)),
    "cubic": (lambda x: [1, x, x * x, x**3], np.linspace(-1, 1, 15), (-1, 1)),
    "wave": (
        lambda x: [1, admath.sin(x), admath.cos(x)],
        np.linspace(0, math.tau, 12, endpoint=False),
        (0, math.tau),
    ),
    "growth": (lambda x: [1, x, admath.exp(-x)], np.linspace(0, 4, 9), (0, 4)),
}


def bands(rng: random.Random, count: int) -> Tally:
    """Count how often the band contains the whole true curve.

    The maximum over the curve is taken on 801 places. Limits on one side and on both
    sides are counted with the same samples.

    References:
        [EQ-LM-BAND-001].

    """
    tally = Tally()
    generator = np.random.default_rng(rng.randrange(2**32))
    allowed = 0.95 - 3 * math.sqrt(0.95 * 0.05 / count)
    for name, (basis, places, interval) in DESIGNS.items():
        rows = np.array([[float(v) for v in basis(float(x))] for x in places])
        n, p = rows.shape
        inverse = np.linalg.inv(rows.T @ rows)
        half = np.linalg.cholesky(inverse)
        grid = np.linspace(*interval, 801)
        path = np.array([[float(v) for v in basis(float(x))] for x in grid]) @ half
        path /= np.linalg.norm(path, axis=1)[:, None]
        for degrees in (n - p, None):
            known = "known" if degrees is None else "estimated"
            both, upper = (
                regression_band(
                    basis,
                    [0] * p,
                    inverse.tolist(),
                    interval,
                    degrees=degrees,
                    side=side,
                )
                for side in ("both", "upper")
            )
            hits = np.zeros(3)
            for _ in range(max(1, count // 10_000)):
                size = min(count, 10_000)
                errors = generator.normal(size=(size, p)) @ path.T
                if degrees is not None:
                    scale = np.sqrt(generator.chisquare(degrees, size) / degrees)
                    errors /= scale[:, None]
                largest = np.abs(errors).max(axis=1)
                hits += (
                    np.sum(largest <= both.factor),
                    np.sum(errors.max(axis=1) <= upper.factor),
                    np.sum(largest <= both.scheffe),
                )
            shares = hits / (max(1, count // 10_000) * min(count, 10_000))
            where = f"{name}, variance {known}"
            for side, share in zip(("both", "one"), shares, strict=False):
                tally.note(f"coverage, limits on {side} side(s)", share)
                tally.expect(share >= allowed, f"{where}: coverage {share:.4f}")
            tally.note("coverage of the band of Scheffé", shares[2])
            tally.note("width against the band of Scheffé", both.factor / both.scheffe)
            tally.expect(both.factor < both.scheffe, f"{where}: not narrower")
            tally.expect(both.factor >= both.pointwise, f"{where}: too narrow")
    return tally
