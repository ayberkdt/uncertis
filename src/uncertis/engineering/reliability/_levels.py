"""The Markov chains that fill one level of subset simulation.

Every chain of a level starts at a seed of its own, and the random numbers of a chain do
not depend on what the limit state returns. So the numbers are drawn first, one chain
after the other, and then all chains take each step together (ADR-0719). The states are
those of chains that run one after the other. The limit state gets one point of every
chain at a time, which a model can run in parallel.

Main entry points:
    ``metropolis_level``: Component-wise Metropolis chains of Au and Beck.
    ``conditional_level``: Chains with a fixed correlation.
    ``adaptive_level``: Chains whose spread follows the acceptance rate.
    ``hamiltonian_level``: The same with a time of travel in place of a spread.

Assumptions:
    The limit state is a function of the point alone.

Common pitfalls:
    - The adaptive chains change their spread after some chains. Only the chains between
      two changes run together.

References:
    [EQ-REL-SUBSET-002], [EQ-REL-SUBSET-004], [EQ-REL-SUBSET-005], [EQ-REL-HMCSS-001],
    [EQ-REL-HMCSS-002], [REF-AU-BECK-2001],
    [REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015], [REF-WANG-BROCCARDO-SONG-2019].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from itertools import accumulate, compress
from operator import ne
from typing import TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._draws import normal_and_uniform_rows, normal_rows
from uncertis.core.kernels import compiled
from uncertis.core.many_points import values_at
from uncertis.numerics.linalg import Vector

__all__ = [
    "LevelSample",
    "adaptive_level",
    "chain_lengths",
    "conditional_level",
    "hamiltonian_level",
    "metropolis_level",
]

T = TypeVar("T")
LimitState = Callable[[Vector], float]
Seed = tuple[Vector, float]
#: The candidates for some chains, from their numbers and their states.
Proposal = Callable[[list[int], int, list[Vector]], Sequence[Vector]]


class LevelSample:
    """States, chain lengths, and acceptance counts of one conditional level.

    Args:
        points: Chain states, chains stored contiguously, seeds first.
        values: Limit-state values of ``points``.
        lengths: Number of states of each chain in storage order.
        accepted: Accepted candidate states.
        proposed: Proposed candidate states.
        scale: Kernel scale reported for the level (see
            :class:`SubsetSimulationResult`).
        carry: Adapted scale handed to the next level.

    References:
        [REF-AU-BECK-2001], [REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015].
        No equation is evaluated.

    """

    __slots__ = (
        "accepted",
        "carry",
        "lengths",
        "points",
        "proposed",
        "scale",
        "values",
    )

    @_source("REF-AU-BECK-2001", where=None, relation="background")
    def __init__(
        self,
        points: list[Vector],
        values: list[float],
        lengths: list[int],
        accepted: int,
        proposed: int,
        scale: float,
        carry: float,
    ) -> None:
        """Store the level sample.

        References:
            [REF-AU-BECK-2001]. No equation is evaluated.

        """
        self.points = points
        self.values = values
        self.lengths = lengths
        self.accepted = accepted
        self.proposed = proposed
        self.scale = scale
        self.carry = carry


@_source(
    "REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015", where=None, relation="background"
)
def chain_lengths(total: int, chains: int) -> list[int]:
    """Return ``floor(N/N_s)`` states per chain with the remainder on the first chains.

    References:
        [REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015]. No equation is evaluated.

    """
    base, remainder = divmod(total, chains)
    return [base + 1 if chain < remainder else base for chain in range(chains)]


@_equation("EQ-REL-SUBSET-005")
@_source(
    "REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015", where=None, relation="background"
)
def _seed_spreads(seeds: Sequence[tuple[Vector, float]], dimension: int) -> list[float]:
    """Return the per-coordinate sample standard deviation of the seeds.

    Coordinates with fewer than two seeds or zero spread fall back to ``1``.

    References:
        [EQ-REL-SUBSET-005], [REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015].

    """
    count = len(seeds)
    if count < 2:
        return [1.0] * dimension
    spreads: list[float] = []
    for index in range(dimension):
        column = [point[index] for point, _ in seeds]
        mean = math.fsum(column) / count
        variance = math.fsum((item - mean) ** 2 for item in column) / (count - 1)
        spreads.append(math.sqrt(variance) if variance > 0.0 else 1.0)
    return spreads


@_equation("EQ-REL-SUBSET-002")
@_equation("EQ-REL-SUBSET-004")
@_source("REF-AU-BECK-2001", where=None, relation="background")
@_source(
    "REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015", where=None, relation="background"
)
def _run_together(
    evaluate: LimitState,
    seeds: Sequence[Seed],
    lengths: Sequence[int],
    threshold: float,
    propose: Proposal,
    *,
    stays: bool,
) -> tuple[list[Vector], list[float], list[int]]:
    """Let chains take their steps together.

    A candidate replaces the state of its chain when ``G <= b`` there.

    Args:
        evaluate: Limit state ``G``.
        seeds: First state of every chain and its value.
        lengths: Number of states of every chain.
        threshold: Bound ``b`` of the level.
        propose: Returns candidates for a step.
        stays: Whether a candidate can be the state itself. It is not evaluated then.

    Returns:
        States and values, one chain after the other, and the number of accepted
        candidates of every chain.

    References:
        [EQ-REL-SUBSET-002], [EQ-REL-SUBSET-004], [REF-AU-BECK-2001],
        [REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015].

    """
    chains = list(range(len(seeds)))
    states, levels = [start for start, _ in seeds], [value for _, value in seeds]
    points, values, gains = [states], [levels], []
    for step in range(max(lengths) - 1):
        if step >= min(lengths) - 1:  # some chains have ended
            chains = [k for k in range(len(seeds)) if step < lengths[k] - 1]
            states = [points[-1][k] for k in chains]
            levels = [values[-1][k] for k in chains]
        candidates = propose(chains, step, states)
        if stays:
            moved = list(map(ne, candidates, states))
            found = iter(values_at(evaluate, compress(candidates, moved)))
            # A chain that stays keeps its own value, which lies below the threshold.
            there = [
                next(found) if new else old
                for new, old in zip(moved, levels, strict=True)
            ]
            gained = [
                new and value <= threshold
                for new, value in zip(moved, there, strict=True)
            ]
        else:
            there = list(values_at(evaluate, candidates))
            gained = [value <= threshold for value in there]
        states = [
            new if yes else old
            for new, old, yes in zip(candidates, states, gained, strict=True)
        ]
        levels = [
            new if yes else old
            for new, old, yes in zip(there, levels, gained, strict=True)
        ]
        points.append(_at_places(states, chains, points[-1]))
        values.append(_at_places(levels, chains, values[-1]))
        gains.append(_at_places(list(map(int, gained)), chains, [0] * len(seeds)))
    accepted = [sum(row) for row in zip(*gains, strict=True)] or [0] * len(seeds)
    return _joined(points, lengths), _joined(values, lengths), accepted


@_equation("EQ-REL-SUBSET-001")
@_source("REF-AU-BECK-2001", where=None, relation="background")
def _at_places(some: list[T], places: Sequence[int], others: list[T]) -> list[T]:
    """Return entries for all chains from the ones of the chains that go on.

    References:
        [EQ-REL-SUBSET-001]. No equation is evaluated.

    """
    if len(some) == len(others):
        return some
    found = list(others)
    for place, item in zip(places, some, strict=True):
        found[place] = item
    return found


@_equation("EQ-REL-SUBSET-001")
@_source("REF-AU-BECK-2001", where=None, relation="background")
def _joined(steps: Sequence[Sequence[T]], lengths: Sequence[int]) -> list[T]:
    """Return what the chains went through, one chain after the other.

    References:
        [EQ-REL-SUBSET-001]. No equation is evaluated.

    """
    columns = zip(zip(*steps, strict=True), lengths, strict=True)
    return [item for column, length in columns for item in column[:length]]


@_equation("EQ-REL-HMCSS-001")
@_equation("EQ-REL-SUBSET-004")
@_source(
    "REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015", where=None, relation="background"
)
@_source("REF-WANG-BROCCARDO-SONG-2019", where=None, relation="background")
@compiled("conditional_moves")
def _conditional_moves(
    states: Sequence[Vector],
    noise: Sequence[Vector],
    correlations: Sequence[float],
    spreads: Sequence[float],
) -> tuple[Vector, ...]:
    """Return ``rho_i u_i + sigma_i z_i`` for each state ``u`` and its noise ``z``.

    References:
        [EQ-REL-SUBSET-004], [EQ-REL-HMCSS-001],
        [REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015],
        [REF-WANG-BROCCARDO-SONG-2019].

    """
    return tuple(
        [
            tuple(
                [
                    rho * coordinate + sigma * z
                    for coordinate, rho, sigma, z in zip(
                        state, correlations, spreads, row, strict=True
                    )
                ]
            )
            for state, row in zip(states, noise, strict=True)
        ]
    )


@_equation("EQ-REL-SUBSET-002")
@_source("REF-AU-BECK-2001", where=None, relation="background")
@compiled("metropolis_moves")
def _metropolis_moves(
    states: Sequence[Vector],
    noise: Sequence[Vector],
    chances: Sequence[Vector],
    spread: float,
) -> tuple[Vector, ...]:
    """Return the states with ``u_i + s z_i`` where ``phi`` accepts this coordinate.

    References:
        [EQ-REL-SUBSET-002], [REF-AU-BECK-2001].

    """
    exp = math.exp
    candidates: list[Vector] = []
    for state, row, uniform in zip(states, noise, chances, strict=True):
        candidate = []
        for coordinate, z, chance in zip(state, row, uniform, strict=True):
            trial = coordinate + spread * z
            ratio = exp(0.5 * (coordinate * coordinate - trial * trial))
            candidate.append(trial if chance < ratio else coordinate)
        candidates.append(tuple(candidate))
    return tuple(candidates)


@_equation("EQ-REL-SUBSET-001")
@_source("REF-AU-BECK-2001", where=None, relation="background")
def _first_moves(lengths: Sequence[int]) -> list[int]:
    """Return where the noise of each chain begins, and where all of it ends.

    A chain of ``n`` states makes ``n - 1`` moves.

    References:
        [EQ-REL-SUBSET-001], [REF-AU-BECK-2001].

    """
    return list(accumulate([length - 1 for length in lengths], initial=0))


@_equation("EQ-REL-HMCSS-001")
@_equation("EQ-REL-SUBSET-004")
@_source(
    "REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015", where=None, relation="background"
)
@_source("REF-WANG-BROCCARDO-SONG-2019", where=None, relation="background")
def _run_conditional(
    evaluate: LimitState,
    noise: Sequence[Vector],
    seeds: Sequence[Seed],
    lengths: Sequence[int],
    threshold: float,
    correlations: Sequence[float],
    spreads: Sequence[float],
) -> tuple[list[Vector], list[float], list[int]]:
    """Run chains of conditional samples.

    Each step proposes ``v_i = rho_i u_i + sigma_i z_i`` with
    ``rho_i^2 + sigma_i^2 = 1``, which leaves the standard normal law
    invariant, and accepts ``v`` exactly when ``G(v) <= b``. With
    ``rho_i = cos t`` and ``sigma_i = sin t`` this is the exact Hamiltonian
    flow ``u(t) = p sin t + u_0 cos t`` with rejection outside ``F_j``.
    ``noise`` has a row ``z`` for each move, one chain after the other.

    References:
        [EQ-REL-SUBSET-004], [EQ-REL-HMCSS-001],
        [REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015],
        [REF-WANG-BROCCARDO-SONG-2019].

    """
    first = _first_moves(lengths)

    def propose(
        chains: list[int], step: int, states: list[Vector]
    ) -> tuple[Vector, ...]:
        """Return the conditional samples that belong to the states.

        References:
            [EQ-REL-SUBSET-004], [EQ-REL-HMCSS-001].

        """
        rows = [noise[first[k] + step] for k in chains]
        return _conditional_moves(states, rows, correlations, spreads)

    return _run_together(evaluate, seeds, lengths, threshold, propose, stays=False)


@_equation("EQ-REL-SUBSET-002")
@_source("REF-AU-BECK-2001", where=None, relation="background")
def metropolis_level(
    evaluate: LimitState,
    generator: random.Random,
    seeds: Sequence[Seed],
    threshold: float,
    chain_length: int,
    spread: float,
) -> LevelSample:
    """Populate a level with component-wise modified Metropolis chains.

    Chains start from the seeds in ascending order of ``G``. Each step proposes
    ``xi_k = u_k + s z_k`` per coordinate and keeps it with probability
    ``min(1, phi(xi_k)/phi(u_k))``. The limit state is evaluated only when at least
    one coordinate moved.

    References:
        [EQ-REL-SUBSET-002], [REF-AU-BECK-2001].

    """
    lengths = [chain_length] * len(seeds)
    first = _first_moves(lengths)
    noise, chances = normal_and_uniform_rows(generator, first[-1], len(seeds[0][0]))

    def propose(
        chains: list[int], step: int, states: list[Vector]
    ) -> tuple[Vector, ...]:
        """Return the states with the coordinates that move.

        References:
            [EQ-REL-SUBSET-002], [REF-AU-BECK-2001].

        """
        rows = [first[k] + step for k in chains]
        return _metropolis_moves(
            states, [noise[k] for k in rows], [chances[k] for k in rows], spread
        )

    points, values, accepted = _run_together(
        evaluate, seeds, lengths, threshold, propose, stays=True
    )
    proposed = len(seeds) * (chain_length - 1)
    return LevelSample(points, values, lengths, sum(accepted), proposed, spread, spread)


@_equation("EQ-REL-SUBSET-004")
@_source(
    "REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015", where=None, relation="background"
)
def conditional_level(
    evaluate: LimitState,
    generator: random.Random,
    seeds: Sequence[Seed],
    threshold: float,
    lengths: list[int],
    correlation: float,
) -> LevelSample:
    """Populate a level with fixed-correlation conditional-sampling chains.

    References:
        [EQ-REL-SUBSET-004], [REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015].

    """
    dimension = len(seeds[0][0])
    points, values, accepted = _run_conditional(
        evaluate,
        normal_rows(generator, sum(lengths) - len(lengths), dimension),
        seeds,
        lengths,
        threshold,
        [correlation] * dimension,
        [math.sqrt(1.0 - correlation * correlation)] * dimension,
    )
    proposed = sum(lengths) - len(lengths)
    return LevelSample(
        points, values, list(lengths), sum(accepted), proposed, correlation, correlation
    )


@_equation("EQ-REL-SUBSET-004")
@_equation("EQ-REL-SUBSET-005")
@_source(
    "REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015", where=None, relation="background"
)
def adaptive_level(
    evaluate: LimitState,
    generator: random.Random,
    seeds: list[Seed],
    threshold: float,
    lengths: list[int],
    scale: float,
    reference: str,
    adaptation_chains: int,
    target: float,
) -> LevelSample:
    """Populate a level with adaptive conditional-sampling chains.

    The seeds are randomly permuted. With ``sigma_0`` equal to one or to the
    seed standard deviations, each chain uses ``sigma_i = min(lambda
    sigma_0i, 1)`` and ``rho_i = sqrt(1 - sigma_i^2)``. After every
    ``N_a`` chains the mean acceptance ``a_hat`` (each chain's rate capped at
    one) updates ``ln lambda <- ln lambda + (a_hat - a*)/sqrt(i + 1)``,
    ``i = 0, 1, ...`` counting the updates of the level.

    References:
        [EQ-REL-SUBSET-004], [EQ-REL-SUBSET-005],
        [REF-PAPAIOANNOU-BETZ-ZWIRGLMAIER-STRAUB-2015].

    """
    generator.shuffle(seeds)
    dimension = len(seeds[0][0])
    base = (
        _seed_spreads(seeds, dimension) if reference == "seeds" else [1.0] * dimension
    )
    first = _first_moves(lengths)
    noise = normal_rows(generator, first[-1], dimension)
    points: list[Vector] = []
    values: list[float] = []
    accepted = updates = 0
    for start in range(0, len(seeds), adaptation_chains):
        some = lengths[start : start + adaptation_chains]
        spreads = [min(scale * item, 1.0) for item in base]
        correlations = [math.sqrt(1.0 - item * item) for item in spreads]
        states, found, gained = _run_conditional(
            evaluate,
            noise[first[start] : first[start + len(some)]],
            seeds[start : start + adaptation_chains],
            some,
            threshold,
            correlations,
            spreads,
        )
        points += states
        values += found
        accepted += sum(gained)
        if len(some) == adaptation_chains:
            rates = [min(1.0, g / (n - 1)) for g, n in zip(gained, some, strict=True)]
            rate = math.fsum(rates) / len(rates)
            scale = math.exp(math.log(scale) + (rate - target) / math.sqrt(updates + 1))
            updates += 1
    proposed = sum(lengths) - len(lengths)
    return LevelSample(points, values, list(lengths), accepted, proposed, scale, scale)


@_equation("EQ-REL-HMCSS-001")
@_equation("EQ-REL-HMCSS-002")
@_source(
    "REF-WANG-BROCCARDO-SONG-2019",
    where="arXiv:1706.01435, Section 4.3.1, Algorithm 2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def hamiltonian_level(
    evaluate: LimitState,
    generator: random.Random,
    seeds: list[Seed],
    threshold: float,
    lengths: list[int],
    trajectory_time: float,
    adaptation_chains: int,
) -> LevelSample:
    """Populate a level with rejection-sampling Hamiltonian Monte Carlo chains.

    The seeds are randomly permuted. Each step draws a fresh momentum
    ``p ~ N(0, I)``, follows the exact flow ``u(t_f) = p sin t_f +
    u_0 cos t_f`` of the Gaussian Hamiltonian, and accepts the end point
    exactly when ``G <= b``. After every ``N_a`` chains, a mean acceptance
    ``a < 0.3`` sets ``t_f <- arcsin(sin t_f exp((a - 0.3)/2))`` and
    ``a > 0.5`` sets ``t_f <- arcsin(min(1, sin t_f exp((a - 0.5)/2)))``.

    References:
        [EQ-REL-HMCSS-001], [EQ-REL-HMCSS-002],
        [REF-WANG-BROCCARDO-SONG-2019, arXiv:1706.01435, Section 4.3.1, Algorithm 2].

    """
    generator.shuffle(seeds)
    dimension, time = len(seeds[0][0]), trajectory_time
    first = _first_moves(lengths)
    noise = normal_rows(generator, first[-1], dimension)
    points: list[Vector] = []
    values: list[float] = []
    accepted = 0
    for start in range(0, len(seeds), adaptation_chains):
        some = lengths[start : start + adaptation_chains]
        states, found, gained = _run_conditional(
            evaluate,
            noise[first[start] : first[start + len(some)]],
            seeds[start : start + adaptation_chains],
            some,
            threshold,
            [math.cos(time)] * dimension,
            [math.sin(time)] * dimension,
        )
        points += states
        values += found
        accepted += sum(gained)
        if len(some) == adaptation_chains:
            rates = [g / (n - 1) for g, n in zip(gained, some, strict=True)]
            rate = math.fsum(rates) / len(rates)
            if rate < 0.3 or rate > 0.5:
                anchor = 0.3 if rate < 0.3 else 0.5
                time = math.asin(
                    min(1.0, math.sin(time) * math.exp((rate - anchor) / 2.0))
                )
    proposed = sum(lengths) - len(lengths)
    return LevelSample(points, values, list(lengths), accepted, proposed, time, time)
