"""Search for the lowest value of a rough function, without derivatives.

A simulation with noise, an ``if`` on the way or many small valleys has no useful
derivative. Here a cloud of random points moves over the landscape. Only the order of
their values counts. The cloud follows the better points, and its shape learns in which
directions the function is flat and in which it is steep ([EQ-OPT-EVO-001],
[EQ-OPT-EVO-002]).

Main entry points:
    ``evolve``: the search, with bounds and with restarts by larger clouds.

Assumptions:
    A function of some two to fifty unknowns that is cheap enough for thousands of
    evaluations.

Common pitfalls:
    - For smooth functions with derivatives the other minimizers of this package need
      a small part of the evaluations.
    - Bring the unknowns to similar sizes. The first cloud has the same width in all.
    - Several valleys: a search ends in one of them. Use ``restarts``.

Guide: docs/foundations/whole-numbers-and-several-goals.md

References:
    [EQ-OPT-EVO-001], [EQ-OPT-EVO-002], [REF-HANSEN-OSTERMEIER-2001].

"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul
from random import Random

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    integer_at_least,
    known_number,
    positive_real,
)
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.linalg import Matrix, cholesky

__all__ = ["EvolutionResult", "evolve"]

Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EvolutionResult:
    """The end of a search.

    Attributes:
        x: The best point that was evaluated.
        value: Its value.
        evaluations: Number of evaluations.
        status: ``"goal"`` if the wanted value was reached, ``"small"`` if the cloud
            became smaller than the tolerance, ``"flat"`` if the values did not change
            any more, ``"limit"`` if the evaluations were used up.

    References:
        [EQ-OPT-EVO-001].

    """

    x: Vector
    value: float
    evaluations: int
    status: str


class _Rates:
    """Weights of the points and rates of learning.

    References:
        [EQ-OPT-EVO-002], [REF-HANSEN-OSTERMEIER-2001].

    """

    @_equation("EQ-OPT-EVO-002")
    @_source("REF-HANSEN-OSTERMEIER-2001", where=None, relation="background")
    def __init__(self, size: int, count: int) -> None:
        """Compute them from the number of unknowns and of points.

        References:
            [EQ-OPT-EVO-002], [REF-HANSEN-OSTERMEIER-2001].

        """
        raw = [math.log(0.5 * (count + 1)) - math.log(i) for i in range(1, count + 1)]
        good = [w for w in raw if w > 0.0]
        bad = [w for w in raw if w <= 0.0]
        self.good = len(good)
        self.mass = math.fsum(good) ** 2 / math.fsum(w * w for w in good)
        mass, n = self.mass, size
        self.path = (4 + mass / n) / (n + 4 + 2 * mass / n)
        self.step = (mass + 2) / (n + mass + 5)
        self.one = 2 / ((n + 1.3) ** 2 + mass)
        self.many = min(
            1 - self.one, 2 * (0.25 + mass + 1 / mass - 2) / ((n + 2) ** 2 + mass)
        )
        self.damping = 1 + 2 * max(0.0, math.sqrt((mass - 1) / (n + 1)) - 1) + self.step
        worst = math.fsum(bad) ** 2 / (math.fsum(w * w for w in bad) or 1.0)
        share = min(
            1 + self.one / self.many,
            1 + 2 * worst / (mass + 2),
            (1 - self.one - self.many) / (n * self.many),
        )
        plus, minus = math.fsum(good), math.fsum(map(abs, bad)) or 1.0
        self.weights = [w / plus if w > 0.0 else share * w / minus for w in raw]
        self.length = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))


@_equation("EQ-OPT-EVO-001")
@_equation("EQ-OPT-EVO-002")
@_source("REF-HANSEN-OSTERMEIER-2001", where=None, relation="background")
@_scientific_method("uncertis.evolve", operation="numerics.optimize.evolution_strategy")
def evolve(
    function: Callable[[Vector], float],
    start: Sequence[float],
    width: float,
    *,
    bounds: Sequence[tuple[float, float]] | None = None,
    goal: float = -math.inf,
    tolerance: float = 1e-11,
    points: int | None = None,
    restarts: int = 0,
    max_evaluations: int = 100_000,
    seed: int | RandomStream | None = None,
) -> EvolutionResult:
    """Return the lowest value of a function that a moving cloud of points finds.

    Args:
        function: The function. A value that is not finite counts as the worst one.
        start: Centre of the first cloud.
        width: Standard deviation of the first cloud, about a third of the distance to
            the answer.
        bounds: Lowest and highest value of every unknown.
        goal: The search ends when this value is reached.
        tolerance: The search ends when the cloud is smaller than this part of its
            first width, or when the values differ by less than this.
        points: Size of the cloud, from the number of unknowns if missing.
        restarts: How often a new search with a cloud of twice the size follows.
        max_evaluations: Limit of the evaluations.
        seed: Seed of the random numbers.

    Raises:
        ValueError: If numbers are wrong or no value is finite.

    Equation:
        [EQ-OPT-EVO-001], [EQ-OPT-EVO-002].

    References:
        [EQ-OPT-EVO-001], [EQ-OPT-EVO-002], [REF-HANSEN-OSTERMEIER-2001].

    """
    centre = tuple(float(v) for v in start)
    finite_entries(centre, "start")
    size = len(centre)
    if size == 0:
        raise ValueError("at least one unknown is needed")
    first = positive_real(width, "width")
    smallest = positive_real(tolerance, "tolerance")
    known_number(goal, "goal")
    limits = None
    if bounds is not None:
        limits = [(float(a), float(b)) for a, b in bounds]
        finite_entries(limits, "bounds")
        if len(limits) != size or any(not a < b for a, b in limits):
            raise ValueError("every unknown needs a lower bound below its upper bound")
        centre = tuple(
            min(max(v, a), b) for v, (a, b) in zip(centre, limits, strict=True)
        )
    count = (
        4 + int(3 * math.log(size))
        if points is None
        else integer_at_least(points, "points", 4)
    )
    limit = integer_at_least(max_evaluations, "max_evaluations", count)
    rng = resolve_stream(seed).generator()
    best: tuple[float, Vector] = (math.inf, centre)
    used, status = 0, "limit"
    for run in range(integer_at_least(restarts, "restarts", 0) + 1):
        begin = centre
        if run and limits is not None:
            begin = tuple(a + (b - a) * rng.random() for a, b in limits)
        elif run:
            begin = tuple(v + first * rng.gauss(0.0, 1.0) for v in centre)
        found, more, status = _search(
            function,
            begin,
            first,
            limits,
            goal,
            smallest,
            count * 2**run,
            limit - used,
            rng,
        )
        used += more
        best = min(best, found, key=lambda pair: pair[0])
        if status == "goal" or limit - used < count * 2 ** (run + 1):
            break
    if best[0] == math.inf:
        raise ValueError("the function has no finite value near the start")
    return EvolutionResult(best[1], best[0], used, status)


@_equation("EQ-OPT-EVO-001")
@_equation("EQ-OPT-EVO-002")
def _search(
    function: Callable[[Vector], float],
    centre: Vector,
    first: float,
    limits: list[tuple[float, float]] | None,
    goal: float,
    smallest: float,
    count: int,
    budget: int,
    rng: Random,
) -> tuple[tuple[float, Vector], int, str]:
    """Return the best pair of value and point of one search.

    References:
        [EQ-OPT-EVO-001], [EQ-OPT-EVO-002]. The root of the covariance is triangular.

    """
    size, rates = len(centre), _Rates(len(centre), count)
    mean, step = list(centre), first
    table = [[float(i == j) for j in range(size)] for i in range(size)]
    root: Matrix = tuple(map(tuple, table))
    path, short = [0.0] * size, [0.0] * size
    best: tuple[float, Vector] = (math.inf, centre)
    used, turn = 0, 0
    pause = max(1, int(1 / (10 * size * (rates.one + rates.many))))
    recent: deque[float] = deque(maxlen=10 + math.ceil(30 * size / count))
    while used + count <= budget:
        turn += 1
        cloud = []
        for _ in range(count):
            z = [rng.gauss(0.0, 1.0) for _ in range(size)]
            y = [sum(map(mul, row[: i + 1], z)) for i, row in enumerate(root)]
            x = tuple(m + step * v for m, v in zip(mean, y, strict=True))
            outside = 0.0
            if limits is not None:
                inside = tuple(
                    min(max(v, a), b) for v, (a, b) in zip(x, limits, strict=True)
                )
                outside = math.fsum(
                    ((v - w) / step) ** 2 / table[i][i]
                    for i, (v, w) in enumerate(zip(x, inside, strict=True))
                )
                x = inside
            value = float(function(x))
            cloud.append(
                (value if math.isfinite(value) else math.inf, outside, x, y, z)
            )
        used += count
        low = min(cloud, key=lambda c: c[0])
        if low[0] < best[0]:
            best = low[0], low[2]
        if best[0] <= goal:
            return best, used, "goal"
        # A point outside of the bounds is judged at the border, with a penalty.
        finite = sorted(c[0] for c in cloud if c[0] < math.inf)
        spread = (
            finite[len(finite) * 3 // 4] - finite[len(finite) // 4] if finite else 0
        )
        cloud.sort(key=lambda c: c[0] + (spread + 1e-300) * c[1])
        moves = [
            sum(
                w * c[3][i]
                for w, c in zip(rates.weights[: rates.good], cloud, strict=False)
            )
            for i in range(size)
        ]
        drift = [
            sum(
                w * c[4][i]
                for w, c in zip(rates.weights[: rates.good], cloud, strict=False)
            )
            for i in range(size)
        ]
        mean = [m + step * v for m, v in zip(mean, moves, strict=True)]
        pull = math.sqrt(rates.step * (2 - rates.step) * rates.mass)
        short = [
            (1 - rates.step) * p + pull * d for p, d in zip(short, drift, strict=True)
        ]
        length = math.sqrt(math.fsum(p * p for p in short))
        calm = (
            length / math.sqrt(1 - (1 - rates.step) ** (2 * turn))
            < (1.4 + 2 / (size + 1)) * rates.length
        )
        pull = math.sqrt(rates.path * (2 - rates.path) * rates.mass) if calm else 0.0
        path = [
            (1 - rates.path) * p + pull * m for p, m in zip(path, moves, strict=True)
        ]
        step *= math.exp(
            min(1.0, rates.step / rates.damping * (length / rates.length - 1))
        )
        shares = [
            w if w >= 0.0 else w * size / math.fsum(v * v for v in c[4])
            for w, c in zip(rates.weights, cloud, strict=True)
        ]
        lost = 0.0 if calm else rates.path * (2 - rates.path)
        keep = 1 + rates.one * lost - rates.one - rates.many * math.fsum(rates.weights)
        columns = [c[3] for c in cloud]
        for i in range(size):
            scaled = [
                rates.many * s * y[i] for s, y in zip(shares, columns, strict=True)
            ]
            for j in range(i + 1):
                table[i][j] = table[j][i] = (
                    keep * table[i][j]
                    + rates.one * path[i] * path[j]
                    + sum(s * y[j] for s, y in zip(scaled, columns, strict=True))
                )
        if turn % pause == 0:
            try:
                root = cholesky(tuple(map(tuple, table)))
            except ValueError:
                return best, used, "small"
        recent.append(low[0])
        widest = step * math.sqrt(max(table[i][i] for i in range(size)))
        if widest < smallest * first:
            return best, used, "small"
        if len(recent) == recent.maxlen and max(recent) - min(recent) <= smallest * max(
            1e-300, abs(best[0]) * 1e-3
        ):
            return best, used, "flat"
    return best, used, "limit"
