"""The units in which the nonlinear least-squares solvers judge their numbers.

A gradient of ``1/2 ||W (G(x) - y)||^2`` has the unit "residual squared over unknown".
Data of ``1e-6`` without a noise model give a gradient of ``1e-12`` everywhere, so that
``||g|| <= 1e-8`` holds at any start. The start was then returned as converged. An
unknown in units of ``1e9`` has the same effect, and next to an unknown of ``1e-9`` the
gradient of an ordinary one cannot be seen.

The tests, the step sizes and the inner solver therefore measure the unknowns in units
``U`` (powers of two near their sizes) and the objective in a unit near its value for
the data alone, if that is small. The iterates themselves stay in the units of the
caller, and with units of one nothing changes [EQ-INV-UNIT-001].

References:
    [EQ-INV-UNIT-001], [EQ-OPT-UNIT-002].

"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, TypeVar

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import Vector, norm
from uncertis.numerics.optimize._variable_unit import (
    Attempt,
    RunSlopes,
    VariableUnits,
    solve_in_fitting_units,
    usual_sizes,
)

# Smaller objectives are judged in their own unit, and smaller unknowns can have any.
_ORDINARY: Final = 2.0**-10
# More unknowns than this are taken as the values of one field, with one unit.
_FEW: Final = 64
# The relative step that Dennis and Schnabel suggest as a stopping test.
_RELATIVE_STEP: Final = (2.0**-52) ** (2.0 / 3.0)

_R = TypeVar("_R")


@dataclass(frozen=True, slots=True)
class Measure:
    """The units of one run.

    Args:
        unknowns: Units ``U`` of the unknowns.
        energy: Typical value ``E`` of the objective.
        given: Unit of the objective, if it is not the one that follows from ``E``.

    References:
        [EQ-INV-UNIT-001].

    """

    unknowns: VariableUnits
    energy: float
    given: float | None = None

    @property
    @_equation("EQ-INV-UNIT-001")
    def unit(self) -> float:
        """Return the unit of the objective, one unless ``E`` is small.

        References:
            [EQ-INV-UNIT-001].

        """
        if self.given is not None:
            return self.given
        if not 0.0 < self.energy < _ORDINARY:
            return 1.0
        return math.ldexp(1.0, math.frexp(self.energy)[1] - 1)

    @_equation("EQ-INV-UNIT-001")
    def confirming(self) -> Measure:
        """Return a measure with ``E`` as the unit of the objective, large or small.

        With it a tolerance on the gradient is one on the relative gradient. A run that
        stopped because no step helped any more is right if its gradient meets it.

        References:
            [EQ-INV-UNIT-001].

        """
        size = self.energy if 0.0 < self.energy < math.inf else 1.0
        whole = math.ldexp(1.0, math.frexp(size)[1] - 1)
        return Measure(self.unknowns, self.energy, whole)

    @_equation("EQ-INV-UNIT-001")
    def gradient(self, g: Vector) -> Vector:
        """Return the gradient in the units of the run.

        References:
            [EQ-INV-UNIT-001].

        """
        scaled = self.unknowns.outer(g)
        unit = self.unit
        return scaled if unit == 1.0 else tuple(v / unit for v in scaled)

    @_equation("EQ-INV-UNIT-001")
    def descent(self, g: Vector) -> Vector:
        """Return a gradient step of length one of the run, in the caller's units.

        References:
            [EQ-INV-UNIT-001].

        """
        return self.unknowns.outer(self.gradient(g))

    @_equation("EQ-INV-UNIT-001")
    def length(self, v: Vector) -> float:
        """Return ``||U^-1 v||``, the length of a step or a point.

        References:
            [EQ-INV-UNIT-001].

        """
        return norm(self.unknowns.inner(v))

    @_equation("EQ-INV-UNIT-001")
    @_equation("EQ-OPT-UNIT-002")
    def relative(self, g: Vector, x: Vector, value: float, sizes: Vector) -> float:
        """Return the relative gradient.

        ``max_i |g_i| max(|x_i|, size_i) / max(Phi, min(1, E))``.

        Args:
            g: Gradient.
            x: The point.
            value: Objective ``Phi``.
            sizes: Typical sizes of the unknowns.

        References:
            [EQ-INV-UNIT-001], [EQ-OPT-UNIT-002].

        """
        change = max(
            (
                abs(gi) * max(abs(xi), size)
                for gi, xi, size in zip(g, x, sizes, strict=True)
            ),
            default=0.0,
        )
        least = min(1.0, self.energy) or 1.0
        return change / max(value, least)


@_equation("EQ-INV-UNIT-001")
def typical_objective(data: float, start: Callable[[], float]) -> float:
    """Return the value of the objective for the data alone.

    Data of zero have none, and the value at the start is taken.

    Args:
        data: The objective for a model output of zero.
        start: Returns the objective at the start; called only for data of zero.

    References:
        [EQ-INV-UNIT-001].

    """
    if data > 0.0:
        return data
    first = start()
    return first if math.isfinite(first) else 0.0


@_equation("EQ-INV-UNIT-002")
def measured_size(
    index: int, n: int, data: float, change: Callable[[Vector], float]
) -> float:
    """Return the change of one unknown that alone would explain the data.

    ``||W y|| / ||W J e_i||``, and one for an unknown without an effect.

    Args:
        index: The unknown ``i``.
        n: Number of unknowns.
        data: Size of the whitened data.
        change: Returns ``||W J v||`` for a direction ``v``.

    References:
        [EQ-INV-UNIT-002].

    """
    found = change(tuple(1.0 if k == index else 0.0 for k in range(n)))
    size = data / found if found > 0.0 else 1.0
    return size if 0.0 < size < math.inf else 1.0


@_equation("EQ-INV-UNIT-002")
def sizes_in_doubt(known: Vector, first: RunSlopes, last: RunSlopes) -> list[int]:
    """Return the unknowns whose start says nothing about their size.

    An unknown that started at zero, or next to it, can have any unit. So can one whose
    slope has not settled, and one that ended a thousand times nearer to zero.

    Args:
        known: Absolute values of the unknowns at the start.
        first: The start of the run with the gradient there.
        last: Its end.

    References:
        [EQ-INV-UNIT-002], [EQ-OPT-UNIT-002].

    """
    slopes = [(v,) for v in last.gradient]
    doubt = first.unsettled(last.point, last.value, slopes)
    return [
        i
        for i, (size, v) in enumerate(zip(known, last.point, strict=True))
        if size < _ORDINARY or abs(v) < _ORDINARY * size or i in doubt
    ]


@_equation("EQ-INV-UNIT-002")
def measured_sizes(
    known: Vector,
    first: RunSlopes,
    last: RunSlopes,
    data: float,
    change: Callable[[Vector], float],
) -> Vector:
    """Return typical sizes of the unknowns, measured where the start says nothing.

    See :func:`sizes_in_doubt` and :func:`measured_size`. Many unknowns are the values
    of one field, whose size is the step to the lowest point along the gradient.

    Args:
        known: Absolute values of the unknowns at the start.
        first: The start of the run with the gradient there.
        last: Its end.
        data: Size of the whitened data.
        change: Returns ``||W J v||`` at the end for a direction ``v``.

    References:
        [EQ-INV-UNIT-002].

    """
    x, g = last.point, last.gradient
    n, small = len(x), sizes_in_doubt(known, first, last)
    sizes = [v or 1.0 for v in known]
    if not small or data == 0.0:
        return tuple(sizes)
    if n > _FEW:
        slope = norm(g)
        if len(small) < n or not 0.0 < slope < math.inf:
            return tuple(sizes)
        way = tuple(v / slope for v in g)
        curvature = change(way)
        step = slope / curvature / curvature if curvature > 0.0 else 0.0
        whole = max(max(map(abs, x)), step * max(map(abs, way)))
        return (whole or 1.0,) * n
    for i in small:
        sizes[i] = measured_size(i, n, data, change)
    return tuple(sizes)


@_equation("EQ-INV-UNIT-001")
@_source("REF-DENNIS-SCHNABEL-1996", where="Section 7.2", relation="background")
def fits_the_step(step: Vector, x: Vector, sizes: Vector, tolerance: float) -> bool:
    """Return whether a last step is short next to the sizes of the unknowns.

    ``max_i |p_i| / max(|x_i|, typ_i)`` is the scale-free step of Dennis and Schnabel.
    They suggest to stop below ``eps^(2/3)``.

    Args:
        step: The step.
        x: The point it led to.
        sizes: Typical sizes of the unknowns.
        tolerance: Relative step tolerance of the solver.

    References:
        [EQ-INV-UNIT-001], [REF-DENNIS-SCHNABEL-1996, Section 7.2].

    """
    longest = max(
        abs(p) / max(abs(v), size) for p, v, size in zip(step, x, sizes, strict=True)
    )
    return longest <= max(_RELATIVE_STEP, 1024.0 * tolerance)


@_equation("EQ-INV-UNIT-001")
@_equation("EQ-OPT-UNIT-002")
def solve_in_units(
    run: Callable[[Measure, Vector, int, Vector], tuple[Attempt[_R], int]],
    start: Vector,
    energy: float,
    iterations: int,
    tolerance: float,
    merge: Callable[[_R, _R | None], _R],
    size_at_start: Callable[[int], float],
) -> _R:
    """Run a solver, and again in other units where the first ones hide a gradient.

    Args:
        run: Runs the solver in given units from a point with at most so many
            iterations, with the absolute values of the unknowns at the start, and
            returns the end of the run and its iterations.
        start: Starting point.
        energy: Typical value of the objective.
        iterations: Iterations of all runs together.
        tolerance: Tolerance on the gradient norm.
        merge: Adds the counts of an earlier run to a later one.
        size_at_start: Returns the measured size of one unknown at the start.

    References:
        [EQ-INV-UNIT-001], [EQ-OPT-UNIT-002].

    """
    spent = 0
    known = tuple(map(abs, start))

    def attempt(units: VariableUnits, point: Vector) -> Attempt[_R] | None:
        """Run with the iterations that are left.

        References:
            [EQ-INV-UNIT-001]. No equation is evaluated.

        """
        nonlocal spent
        if spent >= iterations:
            return None
        end, used = run(Measure(units, energy), point, iterations - spent, known)
        spent += used
        return end

    sizes = usual_sizes(start)
    common = len(start) > _FEW
    if not common:
        # Next to zero can mean a small unit, or that zero itself was to be avoided.
        sizes = tuple(
            max(v, size_at_start(i)) if v < _ORDINARY else v
            for i, v in enumerate(sizes)
        )
    own = VariableUnits.of((max(sizes),) * len(sizes) if common else sizes)
    # An unknown of ordinary size stays in the unit of the caller.
    first = VariableUnits(tuple(k if abs(k) >= 10 else 0 for k in own.exponents))
    return solve_in_fitting_units(
        attempt, start, sizes, tolerance, merge, common=common, first=first
    )
