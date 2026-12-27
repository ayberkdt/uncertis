"""Constrained problems whose unknowns are measured in units of their size.

The tolerance of a constrained solver has the unit of the objective over that of an
unknown. A problem can state the sizes of its unknowns. If it does not and they are far
above one, a point can meet the test although the objective still changes by a percent.
This module finds such a point, and gives the problem in the units of the unknowns
[EQ-OPT-UNIT-002], [EQ-NUM-SCALE-001].

References:
    [EQ-NUM-SCALE-001], [EQ-OPT-UNIT-002], [REF-DENNIS-SCHNABEL-1996, Section 7.1].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.implicit.scaling import VariableScaling
from uncertis.numerics.linalg import Matrix, Vector
from uncertis.numerics.optimize._variable_unit import (
    FEW,
    RunSlopes,
    felt_size,
    hides_the_gradient,
    local_change,
    size_of,
)
from uncertis.numerics.optimize.constrained.nlp import (
    ConstraintBlock,
    EvaluationCounts,
    NLPEvaluationError,
    NLPKKTResidual,
    NonlinearProblem,
    _constraint_scales,
    _kkt_from_data,
    nlp_kkt_residual,
)

# Sizes between 1/1024 and 1024 are left alone.
_ORDINARY: Final = 1024.0


@_equation("EQ-NUM-SCALE-001")
def _scaled_block(block: ConstraintBlock, scaling: VariableScaling) -> ConstraintBlock:
    """Return ``block`` as a function of ``z`` with ``x = S z``.

    The Jacobian is ``J S``, a product ``J v`` becomes ``J (S v)``, a product
    ``J' w`` becomes ``S J' w`` and the weighted Hessian ``S H S``.

    References:
        [EQ-NUM-SCALE-001]. No equation is evaluated.

    """
    to_x = scaling.to_physical
    jac, jvp, vjp, hess = block.jacobian, block.jvp, block.vjp, block.hessian
    return ConstraintBlock(
        block.kind,
        block.size,
        lambda z: block.value(to_x(z)),
        jacobian=None
        if jac is None
        else lambda z: scaling.jacobian_to_scaled(jac(to_x(z))),
        jvp=None if jvp is None else lambda z, v: jvp(to_x(z), to_x(v)),
        vjp=None
        if vjp is None
        else lambda z, w: scaling.gradient_to_scaled(vjp(to_x(z), w)),
        hessian=None
        if hess is None
        else lambda z, w: scaling.hessian_to_scaled(hess(to_x(z), w)),
        scale=block.scale,
        linear=block.linear,
        name=block.name,
    )


@_equation("EQ-NUM-SCALE-001")
def scaled_problem(
    problem: NonlinearProblem, scaling: VariableScaling
) -> NonlinearProblem:
    """Return the problem in the variables ``z = S^-1 x``.

    The objective is ``f(S z)`` with gradient ``S grad f`` and Hessian
    ``S H S``, the bounds are ``l / S`` and ``u / S``, and every variable scale
    is one: ``S`` takes the place of the ``variable_scale`` of the problem, so
    the scaled stationarity of the new problem is ``omega s_j |r_j|``, that of
    the original problem with ``variable_scale = S``, and a bound row
    ``x_j - u_j`` of scale ``1 / s_j`` becomes ``z_j - u_j / s_j`` of scale one
    [EQ-NUM-SCALE-001].

    References:
        [EQ-NUM-SCALE-001]. No equation is evaluated.

    """
    to_x = scaling.to_physical
    hess = problem.hessian
    assert problem.lower is not None and problem.upper is not None
    s = scaling.scales
    return NonlinearProblem(
        problem.dimension,
        lambda z: problem.objective(to_x(z)),
        lambda z: scaling.gradient_to_scaled(problem.gradient(to_x(z))),
        hessian=None
        if hess is None
        else lambda z: scaling.hessian_to_scaled(hess(to_x(z))),
        equality=None
        if problem.equality is None
        else _scaled_block(problem.equality, scaling),
        inequality=None
        if problem.inequality is None
        else _scaled_block(problem.inequality, scaling),
        lower=tuple(v / a for v, a in zip(problem.lower, s, strict=True)),
        upper=tuple(v / a for v, a in zip(problem.upper, s, strict=True)),
        objective_scale=problem.objective_scale,
        max_evaluations=problem.max_evaluations,
        name=problem.name,
    )


@_equation("EQ-OPT-UNIT-002")
def measured_sizes(
    problem: NonlinearProblem, start: Sequence[float], x: Sequence[float]
) -> VariableScaling | None:
    """Return powers of two near the sizes of the unknowns, or none if they are usual.

    Nothing is measured if the problem states sizes of its own.

    References:
        [EQ-OPT-UNIT-002].

    """
    if _states_sizes(problem) or not all(math.isfinite(v) for v in x):
        return None
    sizes = [max(abs(a), size_of(b)) for a, b in zip(x, start, strict=True)]
    return _unusual(sizes)


@dataclass(frozen=True, slots=True)
class LastValues:
    """Values and derivatives of the last point of a run, with its multipliers.

    The bounds are rows of the inequalities. The unknowns are in the units of the run,
    the objective and the multipliers in those of the caller.

    References:
        [EQ-OPT-NLP-001].

    """

    point: Vector
    value: float
    gradient: Vector
    equality: Vector
    equality_jacobian: Matrix
    equality_multipliers: Vector
    inequality: Vector
    inequality_jacobian: Matrix
    inequality_multipliers: Vector


@dataclass(slots=True)
class KnownRun:
    """What a solver knows about the slopes of a run, without another evaluation.

    Attributes:
        first: The start of the run, with the gradient of the objective.
        last: Everything about the last point.

    References:
        [EQ-OPT-UNIT-002].

    """

    first: RunSlopes | None = None
    last: LastValues | None = None

    @_equation("EQ-OPT-NLP-001")
    def terms(self) -> list[Vector]:
        """Return the terms of the slopes of the Lagrangian at the last point.

        References:
            [EQ-OPT-NLP-001].

        """
        last = self.last
        if last is None:
            return []
        rows = (
            *zip(last.equality_jacobian, last.equality_multipliers, strict=True),
            *zip(last.inequality_jacobian, last.inequality_multipliers, strict=True),
        )
        return [
            (now, *(row[j] * weight for row, weight in rows))
            for j, now in enumerate(last.gradient)
        ]

    @_equation("EQ-OPT-UNIT-002")
    def unsettled(self) -> set[int]:
        """Return the unknowns whose slopes are as small as they are only by their unit.

        At a solution, the terms of a slope of the Lagrangian cancel, or the slope of
        the objective has settled.

        References:
            [EQ-OPT-UNIT-002], [EQ-OPT-NLP-001].

        """
        if self.last is None or self.first is None:
            return set()
        return self.first.unsettled(self.last.point, self.last.value, self.terms())

    @_equation("EQ-OPT-UNIT-004")
    def moves_far(
        self, sizes: VariableScaling, end: EndOfRun, tolerance: float
    ) -> bool:
        """Return whether an unknown of a measured size is far from its lowest place.

        Its slope times its size is compared with the size of the change that has
        measured it. Next to the value itself a constant in the objective would count.

        Args:
            sizes: The sizes in the units of the run.
            end: What is known about them.
            tolerance: Tolerance of the run.

        References:
            [EQ-OPT-UNIT-004].

        """
        slopes = [abs(math.fsum(terms)) for terms in self.terms()]
        far = max((slopes[i] * sizes.scales[i] for i in end.doubt), default=0.0)
        return hides_the_gradient(far / end.energy, tolerance)

    @_equation("EQ-OPT-UNIT-002")
    def residual(
        self, problem: NonlinearProblem, sizes: VariableScaling, scale: float
    ) -> NLPKKTResidual | None:
        """Return the residual of the last point with other scales of the unknowns.

        Args:
            problem: The problem.
            sizes: The scales, in the units of the run.
            scale: Factor of the objective.

        References:
            [EQ-OPT-UNIT-002], [EQ-OPT-NLP-001].

        """
        last = self.last
        if last is None:
            return None
        rows = _constraint_scales(replace(problem, variable_scale=sizes.scales))
        return _kkt_from_data(
            n=len(last.gradient),
            gradient=last.gradient,
            equality=last.equality,
            equality_jacobian=last.equality_jacobian,
            equality_multipliers=last.equality_multipliers,
            inequality=last.inequality,
            inequality_jacobian=last.inequality_jacobian,
            inequality_multipliers=last.inequality_multipliers,
            equality_scale=rows[0],
            inequality_scale=rows[1],
            variable_scale=sizes.scales,
            objective_scale=scale,
        )


@dataclass(frozen=True, slots=True)
class EndOfRun:
    """What is known about the sizes of the unknowns at the end of a run.

    Attributes:
        sizes: Powers of two near the sizes, or none if they are usual.
        counts: All evaluations so far.
        start: Size of the objective at the start, if the size of some unknown was in
            doubt.
        doubt: These unknowns. Their sizes were measured.
        energy: The change of the Lagrangian that belongs to these sizes.

    References:
        [EQ-OPT-UNIT-002].

    """

    sizes: VariableScaling | None
    counts: EvaluationCounts
    start: float | None
    doubt: tuple[int, ...] = ()
    energy: float = 1.0


@dataclass(frozen=True, slots=True)
class Finished:
    """The end of a run of any constrained solver, in the units of the caller.

    Attributes:
        x: The last point.
        value: The objective there.
        converged: Whether the run met its own test.
        scale: Factor of the objective in the run.
        counts: Evaluations so far.
        multipliers: Those of the equalities and of the inequalities.

    References:
        [EQ-OPT-NLP-001].

    """

    x: Vector
    value: float
    converged: bool
    scale: float
    counts: EvaluationCounts
    multipliers: tuple[Vector, Vector]


class NearbyChanges:
    """How much the Lagrangian and the constraints change away from a point.

    The change of the Lagrangian counts next to the size of the objective, and that of a
    constraint next to its own size at the point and at the start. The constraints are
    needed, because the Lagrangian of a linear program does not change at all, and its
    rounding errors do.

    Args:
        objective: The objective.
        blocks: The values of the constraints, each block with its multipliers.
        start: Start of the run.
        x: The point.

    References:
        [EQ-OPT-UNIT-004].

    """

    @_equation("EQ-OPT-UNIT-004")
    def __init__(
        self,
        objective: Callable[[Vector], float],
        blocks: Sequence[tuple[Callable[[Vector], Sequence[float]], Vector]],
        start: Vector,
        x: Vector,
    ) -> None:
        """Evaluate the functions at both points.

        References:
            [EQ-OPT-UNIT-004].

        """
        self.objective, self.blocks = objective, blocks
        self.calls = 0
        self.weights = [w for _, weights in blocks for w in weights]
        self.now, self.limits = self._parts(x)
        self.first, others = self._parts(start)
        self.energy = local_change(self.now, self.first)
        self.widths = [
            max(abs(a), abs(b)) for a, b in zip(self.limits, others, strict=True)
        ]

    @_equation("EQ-OPT-NLP-001")
    def _parts(self, point: Vector) -> tuple[float, list[float]]:
        """Return the objective and all constraints.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        self.calls += 1
        values = [float(v) for block, _ in self.blocks for v in block(point)]
        return float(self.objective(point)), values

    @_equation("EQ-OPT-UNIT-004")
    def __call__(self, point: Vector) -> float:
        """Return the largest relative change, infinite where there is no value.

        References:
            [EQ-OPT-UNIT-004].

        """
        try:
            there, values = self._parts(point)
        except (ValueError, ArithmeticError):
            return math.inf
        moves = [b - a for a, b in zip(self.limits, values, strict=True)]
        pairs = zip(self.weights, moves, strict=True)
        shift = there - self.now + math.fsum(w * v for w, v in pairs)
        rows = zip(moves, self.widths, strict=True)
        felt = max((abs(v) / size for v, size in rows if size > 0.0), default=0.0)
        found = max(felt, abs(shift) / self.energy)
        return found if math.isfinite(found) else math.inf


@_equation("EQ-OPT-UNIT-002")
@_equation("EQ-OPT-UNIT-004")
def sizes_at_the_end(
    problem: NonlinearProblem,
    start: Sequence[float],
    x: Vector,
    multipliers: tuple[Vector, Vector],
    used: EvaluationCounts,
    known: KnownRun,
    far: bool = False,
) -> EndOfRun:
    """Return the sizes of the unknowns at the end of a run, and all evaluations.

    A start at zero says nothing about a size, and neither does any start of an unknown
    whose slope has not settled. There it is the length over which the Lagrangian
    changes by the size of the objective, or a constraint by its own. This needs up to
    24 values for each such unknown. If less is left of a stated budget, their size
    counts as that of the start, or one.

    Args:
        problem: The problem in the units of the caller.
        start: Start of the run.
        x: Its last point.
        multipliers: Those of the equalities and of the inequalities.
        used: Evaluations so far.
        known: The slopes of the run.
        far: Whether an unknown that ended below its start is measured as well. A start
            far away says nothing about a size either.

    References:
        [EQ-OPT-UNIT-002], [EQ-OPT-UNIT-004].

    """
    if _states_sizes(problem) or not all(math.isfinite(v) for v in x):
        return EndOfRun(None, used, None)
    zeros = {i for i, v in enumerate(start) if v == 0.0}
    below = {
        i for i, (a, b) in enumerate(zip(x, start, strict=True)) if abs(a) < abs(b)
    }
    doubt = sorted(zeros.union(known.unsettled(), below if far else ()))
    given = zip((problem.equality, problem.inequality), multipliers, strict=True)
    blocks = [(block.value, weights) for block, weights in given if block is not None]
    sizes = [max(abs(a), size_of(b)) for a, b in zip(x, start, strict=True)]
    limit = math.inf
    if problem.max_evaluations is not None:
        limit = problem.max_evaluations - used.total
    if not doubt or (24.0 * len(doubt) + 2.0) * (1 + len(blocks)) > limit:
        return EndOfRun(_unusual(sizes), used, None)
    change = NearbyChanges(problem.objective, blocks, tuple(start), x)
    for i in doubt:
        sizes[i] = max(abs(x[i]), felt_size(change, x, i, 1.0, start[i]))
    calls = change.calls
    counts = replace(
        used,
        objective=used.objective + calls,
        equality=used.equality + (calls if problem.equality is not None else 0),
        inequality=used.inequality + (calls if problem.inequality is not None else 0),
    )
    return EndOfRun(
        _unusual(sizes), counts, abs(change.first), tuple(doubt), change.energy
    )


@_equation("EQ-OPT-UNIT-002")
@_equation("EQ-OPT-UNIT-004")
def judged_end(
    problem: NonlinearProblem,
    start: Vector,
    last: Finished,
    known: KnownRun,
    units: VariableScaling,
    tolerance: float,
) -> tuple[EndOfRun, bool]:
    """Return what is known about the sizes at the end, and if the run ends here.

    A run that has not converged ends if other units are of no use. If a converged one
    is refused with the sizes of the start, the unknowns that ended below their start
    are measured, and it is judged again.

    Args:
        problem: The problem in the units of the caller.
        start: Start of the run.
        last: Its end in these units.
        known: The slopes of the run.
        units: Units in which it was made.
        tolerance: Its tolerance.

    References:
        [EQ-OPT-UNIT-002], [EQ-OPT-UNIT-004].

    """
    counts, ones = last.counts, VariableScaling((1.0,) * problem.dimension)
    for far in (False, True) if last.converged else (True,):
        end = sizes_at_the_end(
            problem, start, last.x, last.multipliers, counts, known, far
        )
        counts = end.counts
        sizes = end.sizes or ones
        if sizes == units:
            return end, True
        if not last.converged:
            return end, not far_apart(sizes, units)
        ratio = zip(sizes.scales, units.scales, strict=True)
        inner = VariableScaling(tuple(a / b for a, b in ratio))
        residual = known.residual(problem, inner, last.scale)
        if not known.moves_far(inner, end, tolerance) and not hidden_by_sizes(
            residual, last.value, last.scale, tolerance, end.start
        ):
            return end, True
    return end, False


@_equation("EQ-OPT-UNIT-002")
@_equation("EQ-OPT-UNIT-004")
def hidden_by_unknown_sizes(
    change: NearbyChanges,
    slopes: Sequence[float],
    doubt: Sequence[int],
    start: Vector,
    x: Vector,
    tolerance: float,
) -> bool:
    """Return whether slopes look small only because of large unknowns.

    Each of a few unknowns in doubt gets its size. Many are moved together along their
    slopes.

    Args:
        change: The changes around the point.
        slopes: Gradient of the Lagrangian with the bounds.
        doubt: Unknowns whose start says nothing about their size.
        start: This start.
        x: The point.
        tolerance: Tolerance of the run.

    References:
        [EQ-OPT-UNIT-002], [EQ-OPT-UNIT-004].

    """
    steep = [i for i in doubt if slopes[i] != 0.0]
    if not steep:
        return False
    if len(steep) <= FEW:
        relative = max(
            abs(slopes[i]) * max(abs(x[i]), felt_size(change, x, i, 1.0, start[i]))
            for i in steep
        )
    else:
        steepest = max(abs(slopes[i]) for i in steep)
        way = {i: slopes[i] / steepest for i in steep}

        @_equation("EQ-OPT-UNIT-004")
        def along(t: Vector) -> float:
            """Return the change after a common move.

            References:
                [EQ-OPT-UNIT-004].

            """
            return change(tuple(v + t[0] * way.get(i, 0.0) for i, v in enumerate(x)))

        slope = math.fsum(slopes[i] * move for i, move in way.items())
        relative = slope * felt_size(along, (0.0,), 0, 1.0, 0.0)
    return hides_the_gradient(relative / change.energy, tolerance)


@_equation("EQ-OPT-UNIT-002")
def _states_sizes(problem: NonlinearProblem) -> bool:
    """Return whether a problem says how large its unknowns are.

    References:
        [EQ-OPT-UNIT-002]. No equation is evaluated.

    """
    stated = problem.variable_scale
    return stated is not None and any(v != 1.0 for v in stated)


@_equation("EQ-OPT-UNIT-002")
def far_apart(sizes: VariableScaling, units: VariableScaling) -> bool:
    """Return whether a size is at least a thousand times larger or smaller than a unit.

    References:
        [EQ-OPT-UNIT-002].

    """
    pairs = zip(sizes.scales, units.scales, strict=True)
    return any(max(a / b, b / a) >= _ORDINARY for a, b in pairs)


@_equation("EQ-OPT-UNIT-002")
def _unusual(sizes: Sequence[float]) -> VariableScaling | None:
    """Return powers of two near some sizes, or none if they are near one.

    References:
        [EQ-OPT-UNIT-002].

    """
    if max(sizes) <= _ORDINARY and min(sizes) >= 1.0 / _ORDINARY:
        return None
    return VariableScaling(tuple(math.ldexp(1.0, math.frexp(v)[1] - 1) for v in sizes))


@_equation("EQ-OPT-UNIT-002")
@_source("REF-DENNIS-SCHNABEL-1996", where="Section 7.2", relation="background")
def hidden_by_sizes(
    residual: NLPKKTResidual | None,
    value: float,
    scale: float,
    tolerance: float,
    start: float | None = None,
) -> bool:
    """Return whether a residual in units of the unknowns is too large to accept.

    Args:
        residual: Residual with the sizes of the unknowns as their scales, or none.
        value: Objective at the point.
        scale: Factor of the objective in the run.
        tolerance: Tolerance of the run.
        start: Objective at the start, if the size of some unknown was in doubt. The
            factor of the run then rests on a guess of its size, and can be wrong.

    References:
        [EQ-OPT-UNIT-002], [REF-DENNIS-SCHNABEL-1996, Section 7.2].

    """
    if residual is None:
        return False
    here, typical = abs(scale * value), 1.0
    if start is not None:
        typical = min(1.0, max(here, abs(scale * start))) or 1.0
    relative = residual.scaled_stationarity / max(here, typical)
    return hides_the_gradient(relative, tolerance)


@_equation("EQ-OPT-UNIT-002")
def residual_in_sizes(
    problem: NonlinearProblem,
    sizes: VariableScaling,
    scale: float,
    x: Vector,
    equality: Vector,
    inequality: Vector,
    lower: Vector,
    upper: Vector,
) -> NLPKKTResidual | None:
    """Return the residual of a point with the sizes of the unknowns as their scales.

    References:
        [EQ-OPT-UNIT-002], [EQ-OPT-NLP-001].

    """
    try:
        return nlp_kkt_residual(
            replace(problem, variable_scale=sizes.scales, objective_scale=scale),
            x,
            equality,
            inequality,
            lower,
            upper,
        )
    except (NLPEvaluationError, ValueError):
        return None


@_equation("EQ-OPT-UNIT-002")
def added(earlier: EvaluationCounts, later: EvaluationCounts) -> EvaluationCounts:
    """Return the counts of two runs together.

    References:
        [EQ-OPT-UNIT-002]. No equation is evaluated.

    """
    return EvaluationCounts(
        **{
            f.name: getattr(earlier, f.name) + getattr(later, f.name)
            for f in fields(EvaluationCounts)
        }
    )
