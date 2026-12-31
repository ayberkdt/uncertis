"""Model-based directional simulation with several roots per ray.

In independent standard-normal space ``U = R A`` with ``R^2 ~ chi-square_d`` independent
of the uniform unit direction ``A``. For one direction ``a`` the failure set along the
ray ``{r a : r >= 0}`` is a union of radial segments, and its probability
``P(R in F_a)`` is a sum of chi-distribution masses. The failure probability is the mean
of that quantity over random directions. Unlike
:func:`~uncertis.engineering.reliability.estimate_directional_failure_probability`,
which needs a caller-supplied boundary radius and a star-shaped failure set,
:func:`directional_simulation` locates every sign change of the limit state
along each ray from a radial grid and refines each one with Brent's method.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._draws import normal_rows
from uncertis.core.many_points import (
    Composition,
    search_together,
    values_at,
    values_of_groups,
)
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import require_finite_real
from uncertis.engineering.reliability.model_based import (
    LimitStateFunction,
    ModelLimitState,
    generalized_reliability_index,
)
from uncertis.numerics.linalg import Vector
from uncertis.numerics.optimize.root_finding import brent_search
from uncertis.stats.distributions import ChiSquare
from uncertis.stats.distributions._special import regularized_gamma_q
from uncertis.uq.monte_carlo import estimate_mean

RADIUS_TAIL_PROBABILITY = 1e-15
"""Default ``radius_max`` leaves at most this chi-square mass beyond it."""

_ROOT_TOLERANCE = 1e-10
"""Absolute bracket-width tolerance of the radial root refinement."""


@dataclass(frozen=True, slots=True)
class DirectionalSimulationResult:
    """Directional-simulation estimate of a failure probability.

    Args:
        limit_state: Label of the analyzed limit state.
        probability: Mean of the per-direction (or per-pair) probabilities.
        standard_error: Sample standard deviation of those values over
            ``sqrt(directions)``.
        confidence_interval: Normal (central-limit) interval at
            ``confidence``.
        confidence: Nominal level of ``confidence_interval``.
        coefficient_of_variation: ``standard_error / probability``; ``inf``
            when the estimate is zero.
        directions: Number of independent sampled directions (pairs when
            ``antithetic`` is true).
        rays: Number of rays scanned, ``directions`` or ``2 directions``.
        antithetic: Whether every direction was paired with its opposite.
        evaluations: Model evaluations, grid scans plus root refinement.
        radius_max: Outer radius of the radial scan.
        grid: Number of radial grid intervals on ``[0, radius_max]``.
        origin_fails: Whether ``G(0) <= 0``.
        roots: Radii of the located sign changes, one tuple per ray in
            sampling order (the opposite ray directly follows its direction
            when ``antithetic`` is true).
        ray_probabilities: Conditional failure probability ``P(R in F_a)`` of
            each ray, in the same order.

    References:
        [REF-BJERAGER-1988], [REF-DITLEVSEN-MADSEN-1996].

    """

    limit_state: str
    probability: float
    standard_error: float
    confidence_interval: tuple[float, float]
    confidence: float
    coefficient_of_variation: float
    directions: int
    rays: int
    antithetic: bool
    evaluations: int
    radius_max: float
    grid: int
    origin_fails: bool
    roots: tuple[Vector, ...]
    ray_probabilities: Vector

    @property
    @_equation("EQ-REL-BETA-001")
    @_source("REF-DITLEVSEN-MADSEN-1996", where=None, relation="background")
    def beta(self) -> float:
        """Return the generalized reliability index of the estimate.

        Equation:
            [EQ-REL-BETA-001].

        References:
            [REF-DITLEVSEN-MADSEN-1996].

        """
        return generalized_reliability_index(self.probability)


@_equation("EQ-REL-DIR-002")
@_source("REF-BJERAGER-1988", where=None, relation="background")
@_scientific_method(
    "uncertis.default_radius_max",
    operation="engineering.reliability.directional_radius_bound",
)
def default_radius_max(dimension: int) -> float:
    """Return the radius beyond which the chi(d) mass is below ``1e-15``.

    Args:
        dimension: Standard-normal dimension ``d``, a positive integer.

    Returns:
        ``sqrt(chi2_d^{-1}(1 - 1e-15))``, about 8.3 for ``d = 2``.

    Raises:
        ValueError: If ``dimension`` is not a positive integer.

    Equation:
        [EQ-REL-DIR-002].

    References:
        [REF-BJERAGER-1988].

    """
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    return math.sqrt(ChiSquare(float(dimension)).isf(RADIUS_TAIL_PROBABILITY))


@_equation("EQ-REL-DIR-001")
@_source("REF-DITLEVSEN-MADSEN-1996", where=None, relation="background")
def _chi_tail(dimension: int, radius: float) -> float:
    """Return ``P(R > r)`` for ``R^2 ~ chi-square_d``.

    Args:
        dimension: Degrees of freedom ``d``.
        radius: Non-negative radius or ``inf``.

    Returns:
        ``Q(d/2, r^2/2)``, one at the origin and zero at infinity.

    Equation:
        [EQ-REL-DIR-001].

    References:
        [REF-DITLEVSEN-MADSEN-1996].

    """
    if radius == math.inf:
        return 0.0
    if radius <= 0.0:
        return 1.0
    return regularized_gamma_q(0.5 * dimension, 0.5 * radius * radius)


@_equation("EQ-OPT-BRENT-001")
@_equation("EQ-REL-DIR-002")
@_source("REF-BJERAGER-1988", where=None, relation="background")
@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
def _boundary_radii(
    evaluate: Callable[[Vector], float],
    rays: Sequence[Vector],
    radii: Sequence[float],
    values: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Return the radii at which every ray crosses the limit state.

    Every grid interval whose end values lie on opposite sides of failure
    (``G <= 0`` against ``G > 0``) holds one boundary radius, refined by Brent's
    method. The searches on all rays take their steps together.

    Args:
        evaluate: Limit state ``G``.
        rays: Unit directions.
        radii: Grid radii, ``radii[0] = 0``.
        values: Limit-state values on the grid, one row for each ray.

    Returns:
        The boundary radii of every ray in ascending order.

    Equation:
        [EQ-REL-DIR-002], [EQ-OPT-BRENT-001].

    References:
        [REF-BJERAGER-1988], [REF-BRENT-1973, Chapter 4].

    """
    brackets = [
        (ray, index)
        for ray, row in enumerate(values)
        for index in range(1, len(radii))
        if (row[index] <= 0.0) != (row[index - 1] <= 0.0)
    ]
    known = [
        {radii[i]: values[ray][i] for i in (index - 1, index)}
        for ray, index in brackets
    ]

    def answer(asked: list[tuple[int, float]]) -> list[float]:
        """Return ``G(r a)``; the values at the ends of a bracket are known.

        References:
            [EQ-REL-MLS-001], [REF-BRENT-1973, Chapter 4].

        """
        found = [known[k].get(radius) for k, radius in asked]
        new = [
            _on_ray(rays[brackets[k][0]], radius)
            for (k, radius), value in zip(asked, found, strict=True)
            if value is None
        ]
        others = iter(values_at(evaluate, new))
        return [next(others) if value is None else value for value in found]

    searches = [
        brent_search(radii[index - 1], radii[index], tolerance=_ROOT_TOLERANCE)
        for _, index in brackets
    ]
    roots: list[list[float]] = [[] for _ in rays]
    for (ray, _), result in zip(
        brackets, search_together(searches, answer), strict=True
    ):
        roots[ray].append(result.root)
    return roots


@_equation("EQ-REL-DIR-002")
@_source("REF-BJERAGER-1988", where=None, relation="background")
def _on_ray(direction: Vector, radius: float) -> Vector:
    """Return the point ``r a``.

    References:
        [EQ-REL-DIR-002], [REF-BJERAGER-1988].

    """
    return tuple([radius * component for component in direction])


@_equation("EQ-REL-DIR-002")
@_source("REF-BJERAGER-1988", where=None, relation="background")
def _ray_probability(fails: bool, roots: Sequence[float], dimension: int) -> float:
    """Return the chi mass of the failure segments along one ray.

    The failure segments between consecutive boundaries are integrated exactly
    with the chi(d) law. A ray still failing behind the last boundary is taken to
    fail out to infinity.

    Args:
        fails: Whether the origin fails.
        roots: Boundary radii in ascending order.
        dimension: Standard-normal dimension ``d``.

    Returns:
        Conditional failure probability of the ray.

    Equation:
        [EQ-REL-DIR-002].

    References:
        [REF-BJERAGER-1988].

    """
    entry, total = 0.0, 0.0
    for root in roots:
        if fails:
            total += _chi_tail(dimension, entry) - _chi_tail(dimension, root)
        else:
            entry = root
        fails = not fails
    if fails:
        total += _chi_tail(dimension, entry)
    return min(1.0, max(0.0, total))


@_equation("EQ-MC-SE-001")
@_equation("EQ-REL-DIR-001")
@_equation("EQ-REL-DIR-002")
@_source("REF-BJERAGER-1988", where=None, relation="background")
@_source("REF-DITLEVSEN-MADSEN-1996", where=None, relation="background")
@_scientific_method(
    "uncertis.directional_simulation",
    operation="engineering.reliability.failure_probability",
)
def directional_simulation(
    limit_state: ModelLimitState,
    directions: int = 100,
    *,
    radius_max: float | None = None,
    grid: int = 20,
    antithetic: bool = False,
    seed: int | RandomStream | None = None,
    confidence: float = 0.95,
) -> DirectionalSimulationResult:
    """Estimate a failure probability by directional simulation.

    Writing ``U = R A`` with ``R^2 ~ chi-square_d`` independent of the
    uniform unit direction ``A``, ``P_f = E_A[P(R in F_A)]`` where
    ``F_a = {r >= 0 : G(r a) <= 0}``. For each sampled direction the limit
    state is evaluated on ``grid + 1`` equally spaced radii in
    ``[0, radius_max]``; every sign change is refined with Brent's method,
    and ``P(R in F_a)`` is the sum over failure segments ``[r_in, r_out]`` of
    ``Q(d/2, r_in^2/2) - Q(d/2, r_out^2/2)``, with ``r_in = 0`` when the
    origin fails and ``r_out = inf`` when the ray still fails at
    ``radius_max``. The value at the origin is computed once and shared. The
    estimate is the mean over directions with a central-limit interval. With
    ``antithetic=True`` each direction ``a`` is paired with ``-a`` and the
    pair average is one sample, which cancels the odd part of the integrand.

    Two boundary crossings inside one grid interval are not detected, so the
    grid must be finer than the narrowest failure (or safe) segment along a
    ray.

    Args:
        limit_state: Model limit state (failure ``G <= 0``).
        directions: Independent directions (pairs when ``antithetic``), at
            least two.
        radius_max: Outer scan radius; ``None`` uses
            :func:`default_radius_max`, beyond which the chi mass is below
            ``1e-15``.
        grid: Number of radial grid intervals, at least one.
        antithetic: Pair each direction with its opposite.
        seed: Integer seed, random stream, or ``None`` for fresh entropy.
        confidence: Level of the normal interval, strictly inside ``(0, 1)``.

    Returns:
        Estimate, standard error, interval, evaluation count, and the roots
        and conditional probability of every ray.

    Raises:
        TypeError: If ``limit_state`` has the wrong type or an option is not
            real.
        ValueError: If an option is outside its domain or the limit state
            returns a non-finite value.

    Equation:
        [EQ-REL-DIR-001], [EQ-REL-DIR-002], [EQ-MC-SE-001].

    References:
        [REF-BJERAGER-1988], [REF-DITLEVSEN-MADSEN-1996].

    """
    if not isinstance(limit_state, ModelLimitState):
        raise TypeError("limit_state must be a ModelLimitState")
    state = limit_state
    if isinstance(directions, bool) or not isinstance(directions, int):
        raise ValueError("directions must be an integer of at least 2")
    if directions < 2:
        raise ValueError("directions must be an integer of at least 2")
    if isinstance(grid, bool) or not isinstance(grid, int) or grid < 1:
        raise ValueError("grid must be a positive integer")
    if not isinstance(antithetic, bool):
        raise TypeError("antithetic must be a bool")
    level = require_finite_real(confidence, name="confidence")
    if not 0.0 < level < 1.0:
        raise ValueError("confidence must lie strictly inside (0, 1)")
    dimension = state.dimension
    outer = (
        default_radius_max(dimension)
        if radius_max is None
        else require_finite_real(radius_max, name="radius_max")
    )
    if outer <= 0.0:
        raise ValueError("radius_max must be positive")
    generator = resolve_stream(seed).child("directional-simulation").generator()
    before = state.model.evaluations

    def finite(value: float) -> float:
        """Reject a non-finite limit-state value.

        References:
            [EQ-REL-MLS-001], [REF-MELCHERS-BECK-2018, Chapter 5].

        """
        if not math.isfinite(value):
            raise ValueError("limit state returned a non-finite value")
        return value

    evaluate = Composition(LimitStateFunction(state), after=finite)
    radii = [outer * index / grid for index in range(grid + 1)]
    radii[-1] = outer
    origin_value = evaluate(tuple(0.0 for _ in range(dimension)))
    rays: list[Vector] = []
    rows = iter(normal_rows(generator, directions, dimension))
    for _ in range(directions):
        norm = 0.0
        while norm == 0.0:
            raw = next(rows, ()) or normal_rows(generator, 1, dimension)[0]
            norm = math.sqrt(math.fsum(value * value for value in raw))
        rays.append(tuple([value / norm for value in raw]))
        if antithetic:
            rays.append(tuple([-value for value in rays[-1]]))
    scans = ([_on_ray(ray, radius) for radius in radii[1:]] for ray in rays)
    values = [[origin_value, *row] for row in values_of_groups(evaluate, scans)]
    roots = _boundary_radii(evaluate, rays, radii, values)
    ray_probabilities = [
        _ray_probability(origin_value <= 0.0, crossed, dimension) for crossed in roots
    ]
    samples = ray_probabilities
    if antithetic:
        pairs = zip(ray_probabilities[::2], ray_probabilities[1::2], strict=True)
        samples = [0.5 * (first + second) for first, second in pairs]
    estimate = estimate_mean(samples, confidence=level)
    mean = estimate.estimate
    return DirectionalSimulationResult(
        limit_state=state.label,
        probability=mean,
        standard_error=estimate.standard_error,
        confidence_interval=(
            estimate.confidence_interval.lower,
            estimate.confidence_interval.upper,
        ),
        confidence=level,
        coefficient_of_variation=(
            estimate.standard_error / mean if mean > 0.0 else math.inf
        ),
        directions=directions,
        rays=len(ray_probabilities),
        antithetic=antithetic,
        evaluations=state.model.evaluations - before,
        radius_max=outer,
        grid=grid,
        origin_fails=origin_value <= 0.0,
        roots=tuple(map(tuple, roots)),
        ray_probabilities=tuple(ray_probabilities),
    )
