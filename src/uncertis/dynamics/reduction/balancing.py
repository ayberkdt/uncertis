"""Models with few states that keep what matters between inputs and outputs.

References:
    [REF-MOORE-1981], [REF-GLOVER-1984], [REF-ENNS-1984], [REF-LIU-ANDERSON-1989],
    [REF-ANTOULAS-2005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.dynamics.reduction._followers import Followed, Late, settled
from uncertis.dynamics.reduction.projection import Projection, project
from uncertis.dynamics.reduction.systems import LinearSystem, deviation
from uncertis.numerics.linalg import (
    CSCMatrix,
    CSRMatrix,
    singular_value_decomposition,
)
from uncertis.numerics.linalg._rounded_products import rounded_products
from uncertis.numerics.matrix_equations import (
    ShiftedSystem,
    StableForm,
    low_rank_lyapunov,
)
from uncertis.numerics.matrix_equations._rounding import Motion, shaken
from uncertis.numerics.matrix_equations.columns import (
    UNIT,
    combined,
    corrected_solutions,
    gram,
    inner,
)

Block = Sequence[Sequence[float]]
Rows = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class ReducedModel:
    """A system with few states in place of a large one.

    Args:
        model: The small system.
        singular_values: The singular values of Hankel, by size. Each one tells how much
            of the past inputs passes through one state to future outputs.
        error: Bound of ``|G(i w) - G_r(i w)|`` for all frequencies ``w``. For an input
            ``u`` the difference of the outputs has at most ``error`` times its norm.
            What rounding errors change is included, with an estimate of first order.
        proved: Whether ``error`` is a bound. It is only an estimate for a sparse system
            whose energy can grow, and if rounding errors could make the system or the
            model unstable.
        noise_error: For each output a bound of the standard deviation of the difference
            if the same white noise drives both systems. The difference is also at most
            this number times the norm of the input at every time. Nothing if there is
            a direct part ``D`` in the difference or no bound.
        lift: Columns that give the full state, ``x = T x_r``.
        restriction: Columns that give the small state, ``x_r = S' M x``.

    References:
        [EQ-REDUCE-BT-001], [REF-ANTOULAS-2005]. No other equation is evaluated.

    """

    model: LinearSystem
    singular_values: tuple[float, ...]
    error: float
    proved: bool
    noise_error: tuple[float, ...] | None
    lift: tuple[tuple[float, ...], ...]
    restriction: tuple[tuple[float, ...], ...]

    @property
    @_equation("EQ-REDUCE-BT-001")
    def order(self) -> int:
        """Return the number of states.

        References:
            [EQ-REDUCE-BT-001]. No other equation is evaluated.

        """
        return self.model.size


@_equation("EQ-REDUCE-BT-001")
@_equation("EQ-REDUCE-BT-002")
@_equation("EQ-REDUCE-PROJ-001")
@_source("REF-MOORE-1981", where=None, relation="background")
@_source("REF-GLOVER-1984", where=None, relation="background")
@_source("REF-ENNS-1984", where=None, relation="background")
@_source("REF-LIU-ANDERSON-1989", where=None, relation="background")
@_source("REF-GUGERCIN-ANTOULAS-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.balanced_truncation", operation="dynamics.reduction.reduced_model"
)
def balanced_truncation(
    system: LinearSystem,
    *,
    order: int | None = None,
    tolerance: float | None = None,
    steady: bool = False,
) -> ReducedModel:
    """Return a model with few states and a bound of its error at all frequencies.

    In balanced coordinates every state is as easy to reach as it is to see. The states
    with small singular values of Hankel are left out.

    Args:
        system: A stable system. Sparse matrices are reduced in two steps, first to a
            space that holds both Gramians.
        order: Number of states to keep.
        tolerance: Alternatively the largest error of the transfer function.
        steady: Keep the response to constant inputs exactly, as if the states that are
            left out followed at once. The bound is the same.

    Raises:
        ValueError: If the system is not stable, if none or both of ``order`` and
            ``tolerance`` are given, or if the tolerance cannot be reached.

    References:
        [EQ-REDUCE-BT-001], [EQ-REDUCE-BT-002], [EQ-REDUCE-PROJ-001], [REF-MOORE-1981],
        [REF-GLOVER-1984], [REF-ENNS-1984], [REF-LIU-ANDERSON-1989],
        [REF-GUGERCIN-ANTOULAS-2004]. No other equation is evaluated.

    """
    if (order is None) == (tolerance is None):
        raise ValueError("give either order or tolerance")
    if not system.is_sparse:
        plain = _without_mass(system)
        assert not isinstance(plain.state, CSRMatrix | CSCMatrix)
        assert not isinstance(system.mass, CSRMatrix | CSCMatrix)
        form = StableForm(plain.state)
        small = _truncated(plain, form, order, tolerance, steady, 0.0)
        if system.mass is None:
            return small
        mass = [*zip(*system.mass, strict=True)]
        tests = corrected_solutions(mass, small.restriction)
        return replace(small, restriction=tuple(map(tuple, tests)))
    solver = ShiftedSystem(system.state, system.mass)
    turned = [list(row) for row in zip(*system.outputs, strict=True)]
    # The error of the space is the product of two residuals, far below this one.
    goal = 1e-8
    reached = low_rank_lyapunov(solver, system.inputs, tolerance=goal)
    seen = low_rank_lyapunov(solver, turned, turned=True, tolerance=goal)
    found = project(system, [*reached.factor, *seen.factor], solver=solver)
    return truncated_projection(found, order=order, tolerance=tolerance, steady=steady)


@_equation("EQ-REDUCE-SYS-001")
def _without_mass(system: LinearSystem) -> LinearSystem:
    """Return the system ``x' = M^(-1) A x + M^(-1) B u`` for a full matrix ``M``.

    References:
        [EQ-REDUCE-SYS-001]. No other equation is evaluated.

    """
    if system.mass is None:
        return system
    assert not isinstance(system.state, CSRMatrix | CSCMatrix)
    assert not isinstance(system.mass, CSRMatrix | CSCMatrix)
    n = system.size
    columns = [
        *zip(*system.state, strict=True),
        *zip(*system.inputs, strict=True),
    ]
    rows = [*zip(*corrected_solutions(system.mass, columns), strict=True)]
    return LinearSystem(
        [row[:n] for row in rows],
        [row[n:] for row in rows],
        system.outputs,
        system.feedthrough,
    )


@_equation("EQ-REDUCE-BT-001")
@_equation("EQ-REDUCE-PROJ-001")
@_source("REF-GUGERCIN-ANTOULAS-2004", where=None, relation="background")
def truncated_projection(
    found: Projection,
    *,
    order: int | None = None,
    tolerance: float | None = None,
    steady: bool = False,
    columns: bool = True,
) -> ReducedModel:
    """Return the balanced truncation of a projected system with the sum of both errors.

    Args:
        found: The projection. If it has no bound, the result has none either.
        order: Number of states to keep.
        tolerance: Alternatively the largest error of the transfer function.
        steady: Keep the response to constant inputs exactly.
        columns: Whether to compute ``lift`` and ``restriction`` for the full state.
            Without them the time does not depend on its size.

    References:
        [EQ-REDUCE-BT-001], [EQ-REDUCE-PROJ-001], [REF-GUGERCIN-ANTOULAS-2004]. No other
        equation is evaluated.

    """
    extra = found.gain_error or 0.0
    small = _truncated(found.model, found.form, order, tolerance, steady, extra)
    noise = small.noise_error
    if noise is not None and found.noise_error is not None:
        noise = tuple(v + found.noise_error for v in noise)
    else:
        noise = None
    lift: tuple[tuple[float, ...], ...] = ()
    tests: tuple[tuple[float, ...], ...] = ()
    if columns:
        basis = [list(c) for c in found.basis]
        lift, tests = (
            tuple(map(tuple, combined(None, basis, [*zip(*block, strict=True)])))
            for block in (small.lift, small.restriction)
        )
    return replace(
        small,
        error=small.error + extra,
        proved=small.proved and found.gain_error is not None,
        noise_error=noise,
        lift=lift,
        restriction=tests,
    )


@_equation("EQ-REDUCE-BT-001")
def _truncated(
    small: LinearSystem,
    form: StableForm,
    order: int | None,
    tolerance: float | None,
    steady: bool,
    extra: float,
) -> ReducedModel:
    """Return the balanced truncation of a system with plain matrices.

    ``extra`` is an error that is added later and counts for the tolerance.

    References:
        [EQ-REDUCE-BT-001]. No other equation is evaluated.

    """
    states = _Balanced(small, form)
    if order is not None:
        keep = integer_at_least(order, "order", minimum=1)
        if keep > states.useful:
            raise ValueError(
                f"only {states.useful} states matter for the outputs of this system"
            )
        return states.cut(keep, steady)
    goal = positive_real(tolerance, "tolerance")
    least = math.inf
    for keep in range(1, states.useful + 1):
        bound = states.bound(keep) + extra
        if bound <= goal:
            try:
                found = states.cut(keep, steady)
            except ValueError:
                continue
            bound = found.error + extra
            if found.proved and bound <= goal:
                return found
        least = min(least, bound)
    raise ValueError(
        f"the tolerance cannot be reached; the smallest bound is {least:.1e}"
    )


class _Balanced:
    """The states of a system in the order in which they matter.

    References:
        [EQ-REDUCE-BT-001], [REF-MOORE-1981]. No other equation is evaluated.

    """

    @_equation("EQ-REDUCE-BT-001")
    @_source("REF-MOORE-1981", where=None, relation="background")
    def __init__(self, system: LinearSystem, form: StableForm) -> None:
        """Compute the singular values of Hankel.

        Raises:
            ValueError: If the outputs do not depend on the inputs.

        References:
            [EQ-REDUCE-BT-001], [REF-MOORE-1981]. No other equation is evaluated.

        """
        assert not isinstance(system.state, CSRMatrix | CSCMatrix)
        self.system, self.form = system, form
        self.state = tuple(map(tuple, system.state))
        self._columns = [*zip(*self.state, strict=True)]
        self.first = [list(c) for c in zip(*form.reached(system.inputs), strict=True)]
        self.second = [list(c) for c in zip(*form.seen(system.outputs), strict=True)]
        pairing = gram(self.second, self.first)
        self.space, rest = _leading(pairing)
        self.parts = singular_value_decomposition(
            tuple(
                tuple(inner(q, c) for q in self.space)
                for c in zip(*pairing, strict=True)
            )
        )
        self.values = self.parts.singular_values
        self.slack = 64.0 * system.size * UNIT * self.values[0] + 2.0 * rest
        self.useful = sum(v > self.slack for v in self.values)
        if self.useful == 0:
            raise ValueError("the outputs do not depend on the inputs")
        self.motion = move = Motion(form, system.inputs, system.outputs)
        self.lost, self.safe = move.lost
        self.lost += 2.0 * inner(move.weights, move.turned(move.deviations))

    @_equation("EQ-REDUCE-BT-001")
    @_equation("EQ-MATEQ-LYAP-002")
    def bound(self, keep: int) -> float:
        """Return the bound of the error without the rounding errors of the model.

        References:
            [EQ-REDUCE-BT-001], [EQ-MATEQ-LYAP-002]. No other equation is evaluated.

        """
        return 2.0 * math.fsum(self.values[keep:]) + self.slack + self.lost

    @_equation("EQ-REDUCE-BT-001")
    def cut(self, keep: int, steady: bool) -> ReducedModel:
        """Return the model with a number of states.

        References:
            [EQ-REDUCE-BT-001]. No other equation is evaluated.

        """
        small, parts, n = self.system, self.parts, self.system.size
        count = self.useful if steady else keep
        roots = [math.sqrt(v) for v in self.values[:count]]
        # The matrix is ``(Q V) S U'`` for its projection ``Q U S V'`` on the leading
        # space.
        right = [[parts.u[i][k] / roots[k] for k in range(count)] for i in range(n)]
        left = [
            [
                math.fsum(q[i] * parts.v[m][k] for m, q in enumerate(self.space))
                / roots[k]
                for k in range(count)
            ]
            for i in range(n)
        ]
        lift = combined(None, self.first, right)
        tests = tuple(map(tuple, combined(None, self.second, left)))
        rows: Rows = tuple(zip(*lift, strict=True))
        # The large numbers of fast states cancel in these sums.
        moved = _product(self.state, rows)
        whole = LinearSystem(
            _product(tests, moved),
            _product(tests, tuple(map(tuple, small.inputs))),
            _product(tuple(map(tuple, small.outputs)), rows),
            small.feedthrough,
        )
        found = settled(whole, keep) if steady and count > keep else None
        model = whole if found is None else found.model
        assert not isinstance(model.state, CSRMatrix | CSCMatrix)
        try:
            form = StableForm(model.state)
        except ValueError:
            raise ValueError(
                f"rounding errors make the model with {keep} states unstable; keep "
                "another number of them"
            ) from None
        own = Motion(form, model.inputs, model.outputs)
        lost, safe = self._lost(whole, own, found, moved, tests)
        if found is not None:
            lift = combined(lift[:keep], lift[keep:], found.share)
            tests = tests[:keep]
        return ReducedModel(
            model,
            tuple(self.values),
            self.bound(keep) + lost,
            safe and self.safe,
            self._noise_error(model, own),
            tuple(tuple(v) for v in lift),
            tuple(tuple(v) for v in tests),
        )

    @_equation("EQ-REDUCE-BT-003")
    def _lost(
        self,
        whole: LinearSystem,
        own: Motion,
        found: Followed | None,
        moved: Block,
        tests: Block,
    ) -> tuple[float, bool]:
        """Return what rounding errors in the balanced states change in a model.

        The errors of the columns of ``T`` and ``W`` are ``r/sqrt(s_j)`` and
        ``q/sqrt(s_j)``, where ``r`` and ``q`` are those of the deviations of all states
        for noise at the inputs and at the outputs. The second result tells whether they
        are too small to make the model unstable.

        Args:
            whole: The model before any states follow the others.
            own: The motion of the model.
            found: The states that follow the others, if there are any.
            moved: The rows of ``F T``.
            tests: The rows of ``W'``.

        References:
            [EQ-REDUCE-BT-003]. No other equation is evaluated.

        """
        units, small = self.form.units, self.system
        move = self.motion
        reached = [move.unit * v for v in move.outside(move.deviations)]
        seen = move.outside(move.turned(move.weights))
        parts = [1.0 / math.sqrt(v) for v in self.values[: whole.size]]
        # Rows and columns in units in which the numbers of the states are comparable.
        ahead = [[abs(v) / u for v in row] for row, u in zip(moved, units, strict=True)]
        back = [
            [abs(inner(row, c)) * u for c, u in zip(self._columns, units, strict=True)]
            for row in tests
        ]
        into = [math.hypot(*r) / u for r, u in zip(small.inputs, units, strict=True)]
        columns = zip(*small.outputs, strict=True)
        out = [math.hypot(*c) * u for c, u in zip(columns, units, strict=True)]
        y, z = own.sizes
        answer = own.answer
        if found is not None:
            late = Late(whole, found, own)
            y, z, answer = late.states(y), late.outputs(z), late.answer
        heights = [inner(row, reached) for row in back]
        widths = [inner(c, seen) for c in zip(*ahead, strict=True)]

        def errors(v: Sequence[float]) -> list[float]:
            """Return bounds of what the errors add to the rates of the states.

            References:
                [EQ-REDUCE-BT-003]. No other equation is evaluated.

            """
            first, second = inner(parts, v), inner(widths, v)
            return [h * first + p * second for h, p in zip(heights, parts, strict=True)]

        y, safe = shaken(y, errors, answer)
        first = inner(out, reached) + inner(z, heights)
        second = inner(into, seen) + inner(widths, y)
        return first * inner(parts, y) + second * inner(parts, z), safe

    @_equation("EQ-REDUCE-PROJ-002")
    def _noise_error(
        self, small: LinearSystem, own: Motion
    ) -> tuple[float, ...] | None:
        """Return the deviation of the difference of the outputs for one noise.

        References:
            [EQ-REDUCE-PROJ-002]. No other equation is evaluated.

        """
        full = self.system
        zero = [[0.0] * len(full.inputs[0]) for _ in full.outputs]
        direct = full.feedthrough or zero, small.feedthrough or zero
        if any(
            x != y
            for p, q in zip(*direct, strict=True)
            for x, y in zip(p, q, strict=True)
        ):
            return None
        blurred = self.motion.blurred(full.outputs), own.blurred(small.outputs)
        if not all(safe for _, safe in blurred):
            return None
        root = self.form.joined(own.form).reached([*full.inputs, *small.inputs])
        columns = [*zip(*root, strict=True)]
        found = []
        for k, (p, q) in enumerate(zip(full.outputs, small.outputs, strict=True)):
            value, doubt = deviation([*p, *(-v for v in q)], columns)
            found.append(value + doubt + sum(lost[k] for lost, _ in blurred))
        return tuple(found)


@_equation("EQ-LINALG-EXACT-001")
def _product(a: Rows, b: Rows) -> Rows:
    """Return ``A B`` with entries that are rounded once.

    References:
        [EQ-LINALG-EXACT-001]. No other equation is evaluated.

    """
    empty = tuple((0.0,) * len(b[0]) for _ in a)
    return rounded_products(empty, ((a, b),))


@_equation("EQ-REDUCE-BT-001")
def _leading(rows: Block) -> tuple[list[list[float]], float]:
    """Return orthonormal columns ``Q`` for a matrix whose singular values fall fast.

    The second result bounds the sum of the singular values of the part outside.

    References:
        [EQ-REDUCE-BT-001]. No other equation is evaluated.

    """
    left = [list(c) for c in zip(*rows, strict=True)]
    found: list[list[float]] = []
    top = max(math.hypot(*c) for c in left)
    while len(found) < len(rows):
        length, k = max((math.hypot(*c), k) for k, c in enumerate(left))
        if length <= 1e-16 * top:
            break
        q = [v / length for v in left[k]]
        # The last columns are mostly rounding errors, which point along the others too.
        # Their parts are taken away until a column keeps its length. If it does not,
        # it consists of nothing else, and the space is complete.
        for _ in range(4):
            for other in found:
                share = inner(other, q)
                q = [x - share * y for x, y in zip(q, other, strict=True)]
            length = math.hypot(*q)
            if length >= 0.5 or length <= UNIT:
                break
            q = [v / length for v in q]
        if length < 0.5:
            break
        q = [v / length for v in q]
        found.append(q)
        for m, c in enumerate(left):
            share = inner(q, c)
            left[m] = [x - share * y for x, y in zip(c, q, strict=True)]
    return found, math.sqrt(len(left)) * math.hypot(*(math.hypot(*c) for c in left))
