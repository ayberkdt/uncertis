"""The equation ``M y' = f(t, y)`` with its derivatives and its constraints.

References:
    [EQ-ODE-DAE-001], [EQ-ODE-DAE-002], [REF-HAIRER-WANNER-1996].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries
from uncertis.numerics.autodiff.forward import jacobian as _dense_jacobian
from uncertis.numerics.autodiff.sparse import SparsityPattern, sparse_jacobian
from uncertis.numerics.linalg._subspaces import null_space
from uncertis.numerics.linalg.sparse import COOBuilder
from uncertis.numerics.linalg.sparse_factorization import reverse_cuthill_mckee
from uncertis.numerics.ode._elimination import PivotedFactor, SingularMatrixError

__all__ = ["ImplicitSystem", "OutsideError", "Rows"]

Rows = list[dict[int, float]]


class OutsideError(ArithmeticError):
    """The right-hand side has no value at a point.

    References:
        [EQ-ODE-RADAU-001]. No equation is evaluated.

    """


@_equation("EQ-ODE-DAE-001")
def _mass_rows(mass: Sequence[Any] | None, size: int) -> Rows:
    """Return the rows of the matrix in front of the derivative.

    Raises:
        ValueError: If the shape is wrong or a number is not finite.

    References:
        [EQ-ODE-DAE-001]. No equation is evaluated.

    """
    if mass is None:
        return [{i: 1.0} for i in range(size)]
    if len(mass) != size:
        raise ValueError(f"the mass needs {size} rows or diagonal entries")
    if all(isinstance(v, (int, float)) for v in mass):
        diagonal = [float(v) for v in mass]
        finite_entries(diagonal, "the mass")
        return [{i: v} if v != 0.0 else {} for i, v in enumerate(diagonal)]
    rows = []
    for row in mass:
        entries = [float(v) for v in row]
        finite_entries(entries, "the mass")
        if len(entries) != size:
            raise ValueError(f"every row of the mass needs {size} entries")
        rows.append({j: v for j, v in enumerate(entries) if v != 0.0})
    return rows


class ImplicitSystem:
    """The parts of ``M y' = f(t, y, p)`` that an implicit method needs.

    Attributes:
        mass: Rows of ``M``.
        evaluations: Number of evaluations of ``f``, without those for derivatives.
        jacobians: Number of evaluations of the derivative.
        exact: Whether derivatives come from automatic differentiation or the user.
        order: Order of the unknowns in the elimination.

    References:
        [EQ-ODE-DAE-001], [EQ-ODE-DAE-002], [REF-HAIRER-WANNER-1996].

    """

    @_equation("EQ-ODE-DAE-001")
    def __init__(
        self,
        rhs: Callable[..., Sequence[Any]],
        size: int,
        mass: Sequence[Any] | None,
        parameters: Sequence[float] | None,
        jacobian: Callable[..., Sequence[Sequence[float]]] | None,
        thresholds: Sequence[float],
    ) -> None:
        """Store the functions and find the constraints.

        References:
            [EQ-ODE-DAE-001].

        """
        self.size = size
        self.parameters = None if parameters is None else tuple(map(float, parameters))
        if self.parameters is not None:
            finite_entries(self.parameters, "parameters")
        self._rhs, self._given = rhs, jacobian
        self._thresholds = thresholds
        self.mass = _mass_rows(mass, size)
        self.plain = mass is None
        self.evaluations = self.jacobians = 0
        self.exact = True
        self._pattern: SparsityPattern | None = None
        self._compressed: bool | None = None
        self._changing = False
        self.order = list(range(size))
        # Directions that the matrix does not see: constraints and free unknowns.
        self.left: list[list[float]] = []
        self.right: list[list[float]] = []
        if not self.plain:
            rows = [{j: Fraction(v) for j, v in row.items()} for row in self.mass]
            turned: list[dict[int, Fraction]] = [{} for _ in range(size)]
            for i, row in enumerate(rows):
                for j, value in row.items():
                    turned[j][i] = value
            self.right = [list(map(float, v)) for v in null_space(rows, size)]
            self.left = [list(map(float, v)) for v in null_space(turned, size)]

    @_equation("EQ-ODE-DAE-001")
    def value(self, time: float, state: Sequence[float]) -> list[float]:
        """Return the right-hand side.

        Raises:
            OutsideError: If there is no finite value.
            ValueError: If the number of values is wrong.

        References:
            [EQ-ODE-DAE-001].

        """
        self.evaluations += 1
        try:
            raw = self.called(time, tuple(state), self.parameters)
            found = [float(v) for v in raw]
        except (ArithmeticError, ValueError) as error:
            raise OutsideError(str(error)) from error
        if len(found) != self.size:
            raise TypeError(
                f"the right-hand side returned {len(found)} values for "
                f"{self.size} unknowns"
            )
        if not all(map(math.isfinite, found)):
            raise OutsideError("the right-hand side is not finite")
        return found

    @_equation("EQ-ODE-DAE-001")
    def called(self, time: Any, state: Any, parameters: Any) -> Sequence[Any]:
        """Call the function of the user with or without parameters.

        References:
            [EQ-ODE-DAE-001].

        """
        if self.parameters is None:
            return self._rhs(time, state)
        return self._rhs(time, state, parameters)

    @_equation("EQ-ODE-DAE-001")
    def derivative(self, time: float, state: Sequence[float]) -> Rows:
        """Return the derivative of the right-hand side by the unknowns.

        References:
            [EQ-ODE-DAE-001].

        """
        self.jacobians += 1
        if self._given is not None:
            table = (
                self._given(time, tuple(state))
                if self.parameters is None
                else self._given(time, tuple(state), self.parameters)
            )
            rows = [{j: float(v) for j, v in enumerate(row) if v} for row in table]
        elif self.exact:
            try:
                rows = self._differentiated(
                    lambda v: self.called(time, v, self.parameters), tuple(state)
                )
            except TypeError:
                # The function is not written for dual numbers.
                self.exact = False
                rows = self._differences(time, state)
        else:
            rows = self._differences(time, state)
        if not all(math.isfinite(v) for row in rows for v in row.values()):
            raise OutsideError("the derivative of the right-hand side is not finite")
        return rows

    @_equation("EQ-ODE-RADAU-004")
    def both_derivatives(
        self, time: float, state: Sequence[float]
    ) -> tuple[Rows, list[list[float]]]:
        """Return the derivatives by the unknowns and by the parameters.

        References:
            [EQ-ODE-RADAU-004].

        """
        size, parameters = self.size, self.parameters or ()
        rows = _dense_jacobian(
            lambda v: self.called(time, v[:size], v[size:]),
            (*state, *parameters),
        )
        finite_entries(rows, "the derivative of the right-hand side")
        return (
            [{j: v for j, v in enumerate(row[:size]) if v != 0.0} for row in rows],
            [list(row[size:]) for row in rows],
        )

    @_equation("EQ-ODE-DAE-001")
    def _differentiated(self, function: Any, point: tuple[float, ...]) -> Rows:
        """Return a Jacobian by dual numbers, compressed if it has few entries.

        References:
            [EQ-ODE-DAE-001]. No equation is evaluated.

        """
        if self._compressed is None:
            first = sparse_jacobian(function, point, method="forward")
            self._compressed = 2 * first.forward_directions <= self.size
            self._changing = bool(first.value_dependent)
            self._pattern = first.plan.pattern
            if self.size > 12:
                self._order_unknowns(first.plan.pattern)
        if not self._compressed:
            table = _dense_jacobian(function, point)
            return [{j: v for j, v in enumerate(row) if v != 0.0} for row in table]
        found = sparse_jacobian(
            function,
            point,
            pattern=None if self._changing else self._pattern,
            method="forward",
            check="none",
        )
        rows: Rows = [{} for _ in range(self.size)]
        for i, j, value in found.matrix.to_triplets():
            if value != 0.0:
                rows[i][j] = value
        return rows

    @_equation("EQ-ODE-DAE-001")
    def _order_unknowns(self, pattern: SparsityPattern) -> None:
        """Choose an order in which the matrix has a narrow profile.

        References:
            [EQ-ODE-DAE-001]. No equation is evaluated.

        """
        pairs = {(i, i) for i in range(self.size)}
        for i, row in enumerate(pattern.rows):
            for j in (*row, *self.mass[i]):
                pairs |= {(i, j), (j, i)}
        builder = COOBuilder((self.size, self.size))
        for i, j in pairs:
            builder.add(i, j, 1.0)
        order = list(reverse_cuthill_mckee(builder.to_csr()))
        place = {old: new for new, old in enumerate(order)}
        before = sum(abs(i - j) for i, j in pairs)
        if sum(abs(place[i] - place[j]) for i, j in pairs) < before:
            self.order = order

    @_equation("EQ-ODE-DAE-001")
    def _differences(self, time: float, state: Sequence[float]) -> Rows:
        """Return difference quotients for a function without dual numbers.

        The solution does not depend on their errors, only the number of iterations.

        References:
            [EQ-ODE-DAE-001].

        """
        count = self.evaluations
        base = self.value(time, state)
        rows: Rows = [{} for _ in range(self.size)]
        for j in range(self.size):
            step = 1.5e-8 * max(abs(state[j]), 1e3 * self._thresholds[j])
            moved = list(state)
            moved[j] += step
            step = moved[j] - state[j]
            for i, (a, b) in enumerate(zip(self.value(time, moved), base, strict=True)):
                if a != b:
                    rows[i][j] = (a - b) / step
        self.evaluations = count
        return rows

    @_equation("EQ-ODE-RADAU-001")
    def combined(self, factor: Any, rows: Rows) -> PivotedFactor:
        """Return the factors of ``factor * M - J``.

        References:
            [EQ-ODE-RADAU-001].

        """
        place = {old: new for new, old in enumerate(self.order)}
        table: list[Mapping[int, Any]] = []
        for old in self.order:
            line = {place[j]: factor * v for j, v in self.mass[old].items()}
            for j, value in rows[old].items():
                line[place[j]] = line.get(place[j], 0.0) - value
            table.append(line)
        return PivotedFactor(table)

    @_equation("EQ-ODE-RADAU-001")
    def solved(self, factor: PivotedFactor, right: Sequence[Any]) -> list[Any]:
        """Return the solution for a right-hand side in the usual order.

        References:
            [EQ-ODE-RADAU-001]. No equation is evaluated.

        """
        solution = factor.solve([right[old] for old in self.order])
        found: list[Any] = [0.0] * self.size
        for new, old in enumerate(self.order):
            found[old] = solution[new]
        return found

    @_equation("EQ-ODE-DAE-001")
    def times_mass(self, vector: Sequence[Any]) -> Sequence[Any]:
        """Return the product of ``M`` with a vector.

        References:
            [EQ-ODE-DAE-001].

        """
        if self.plain:
            return vector
        return [
            sum(v * vector[j] for j, v in row.items()) if row else 0.0
            for row in self.mass
        ]

    @_equation("EQ-ODE-DAE-001")
    @_source("REF-HAIRER-WANNER-1996", where="Section VI.1", relation="background")
    def constraint_factor(self, rows: Rows, time: float) -> PivotedFactor:
        """Return the factors of the derivative of the constraints by the free unknowns.

        Raises:
            ValueError: If the constraints do not determine the free unknowns.

        References:
            [EQ-ODE-DAE-001], [REF-HAIRER-WANNER-1996].

        """
        table = []
        for u in self.left:
            slope = [0.0] * self.size
            for i, weight in enumerate(u):
                if weight != 0.0:
                    for j, value in rows[i].items():
                        slope[j] += weight * value
            size = max(map(abs, slope), default=0.0)
            line = {
                k: math.fsum(a * b for a, b in zip(slope, v, strict=True))
                for k, v in enumerate(self.right)
            }
            # Rounding of sums that cancel is no dependence.
            table.append({k: v for k, v in line.items() if abs(v) > 1e-14 * size})
        message = (
            f"at the time {time:.6g} the constraints do not determine the unknowns "
            "without a derivative: the index is higher than one, differentiate the "
            "constraint first"
        )
        try:
            factor = PivotedFactor([row or {0: 0.0} for row in table])
        except SingularMatrixError:
            raise ValueError(message) from None
        if factor.weakest < 1e-13:
            raise ValueError(message)
        return factor

    @_equation("EQ-ODE-DAE-002")
    def correction(
        self, factor: PivotedFactor, left_out: Sequence[float]
    ) -> list[float]:
        """Return the change of the free unknowns that removes a violation.

        References:
            [EQ-ODE-DAE-002].

        """
        violated = [
            -math.fsum(a * b for a, b in zip(u, left_out, strict=True))
            for u in self.left
        ]
        shares = factor.solve(violated)
        return [
            math.fsum(s * v[j] for s, v in zip(shares, self.right, strict=True))
            for j in range(self.size)
        ]
