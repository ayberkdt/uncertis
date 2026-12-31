"""The equation ``M y' = f(t, y)`` with its derivatives and its constraints.

References:
    [EQ-ODE-DAE-001], [EQ-ODE-DAE-002], [REF-HAIRER-WANNER-1996].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from fractions import Fraction
from operator import mul
from typing import Any, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries
from uncertis.numerics.autodiff._kink_policy import strict_kinks_active
from uncertis.numerics.autodiff.differentiated import Differentiated
from uncertis.numerics.autodiff.forward import jacobian as _dense_jacobian
from uncertis.numerics.autodiff.recording import RecordedFunction
from uncertis.numerics.autodiff.sparse import SparsityPattern
from uncertis.numerics.linalg._subspaces import null_space
from uncertis.numerics.linalg.sparse import COOBuilder
from uncertis.numerics.linalg.sparse_factorization import reverse_cuthill_mckee
from uncertis.numerics.ode._elimination import PivotedFactor, SingularMatrixError
from uncertis.numerics.ode._rows_by_duals import Entries, Rows, RowsByDuals

__all__ = ["ConstraintFactor", "ImplicitSystem", "OutsideError", "Rows"]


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
        rhs: The function ``f``.
        slopes: Its derivative by dual numbers.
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
        self.rhs, self._given = rhs, jacobian
        self._known = Differentiated(rhs)
        self._thresholds = thresholds
        self.mass = _mass_rows(mass, size)
        self.plain = mass is None
        self.evaluations = self.jacobians = 0
        self.exact = True
        by_state = rhs if parameters is None else self._with_parameters
        if not isinstance(by_state, RecordedFunction):
            # Differences take the place of a derivative that does not exist.
            by_state = Differentiated(by_state, copies=False)
        self.slopes = RowsByDuals(by_state, size, self._sizes)
        self.order = tuple(range(size))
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
        point, given = tuple(state), self.parameters
        try:
            raw = (
                self.rhs(time, point) if given is None else self.rhs(time, point, given)
            )
            found = list(map(float, raw))
        except (ArithmeticError, ValueError) as error:
            raise OutsideError(str(error)) from error
        if len(found) != self.size:
            raise TypeError(
                f"the right-hand side returned {len(found)} values for "
                f"{self.size} unknowns"
            )
        total = sum(found)  # An infinite or missing value stays one in the sum.
        if total - total != 0.0 and not all(map(math.isfinite, found)):
            raise OutsideError("the right-hand side is not finite")
        return found

    @_equation("EQ-ODE-DAE-001")
    def called(self, time: Any, state: Any, parameters: Any) -> Sequence[Any]:
        """Call the function of the user, or its copy, for numbers with derivatives.

        References:
            [EQ-ODE-DAE-001].

        """
        given = () if self.parameters is None else (parameters,)
        return cast(Sequence[Any], self._known(time, state, *given))

    @_equation("EQ-ODE-DAE-001")
    def _with_parameters(self, time: float, state: Any) -> Sequence[Any]:
        """Return the values of the function for its own parameters.

        References:
            [EQ-ODE-DAE-001].

        """
        return self.rhs(time, state, self.parameters)

    @_equation("EQ-ODE-DAE-001")
    def derivative(self, time: float, state: Sequence[float]) -> Rows:
        """Return the derivative of the right-hand side by the unknowns.

        Raises:
            OutsideError: If there is no finite value.

        References:
            [EQ-ODE-DAE-001].

        """
        self.jacobians += 1
        try:
            rows = self._derived(time, state)
        except (ArithmeticError, ValueError) as error:
            raise OutsideError(str(error)) from error
        if not all(math.isfinite(v) for row in rows for v in row.values()):
            raise OutsideError("the derivative of the right-hand side is not finite")
        return rows

    @_equation("EQ-ODE-DAE-001")
    def _derived(self, time: float, state: Sequence[float]) -> Rows:
        """Return the derivative from the user, from dual numbers or from differences.

        References:
            [EQ-ODE-DAE-001].

        """
        if self._given is not None:
            table = (
                self._given(time, tuple(state))
                if self.parameters is None
                else self._given(time, tuple(state), self.parameters)
            )
            return [{j: float(v) for j, v in enumerate(row) if v} for row in table]
        if self.exact:
            try:
                return self._differentiated(time, tuple(state))
            except TypeError:
                # The function is not written for dual numbers, or a search in it has
                # no derivative.
                self.exact = False
        return self._differences(time, state)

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

    @property
    @_equation("EQ-ODE-DAE-001")
    def recorded(self) -> Entries | None:
        """Return the entries of the derivative if they are taken from a record.

        References:
            [EQ-ODE-DAE-001]. No equation is evaluated.

        """
        if self._given is not None or not self.exact or strict_kinks_active():
            return None
        entries = self.slopes.entries
        return None if entries is None or entries.record is None else entries

    @_equation("EQ-ODE-DAE-001")
    def _differentiated(self, time: float, point: tuple[float, ...]) -> Rows:
        """Return a derivative by dual numbers, and order the unknowns at the first one.

        References:
            [EQ-ODE-DAE-001]. No equation is evaluated.

        """
        slopes = self.slopes
        begins = slopes.first is None
        rows = slopes(time, point)
        if begins and self.size > 12 and slopes.first is not None:
            pattern, mass = slopes.first, tuple(map(tuple, self.mass))
            self.order = slopes.once(("order", mass), lambda: self._ordered(pattern))
        return rows

    @_equation("EQ-ODE-DAE-001")
    def _ordered(self, pattern: SparsityPattern) -> tuple[int, ...]:
        """Return an order in which the matrix has a narrow profile.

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
        order = tuple(reverse_cuthill_mckee(builder.to_csr()))
        place = {old: new for new, old in enumerate(order)}
        before = sum(abs(i - j) for i, j in pairs)
        narrower = sum(abs(place[i] - place[j]) for i, j in pairs) < before
        return order if narrower else tuple(range(self.size))

    @_equation("EQ-ODE-DAE-001")
    def _sizes(self, state: Sequence[float]) -> list[float]:
        """Return a size for every unknown; the unknowns may have different units.

        References:
            [EQ-ODE-DAE-001]. No equation is evaluated.

        """
        # Nothing is known about the size of an unknown that is zero.
        usual = max(map(abs, state)) or 1.0
        return [
            max(abs(y), 1e3 * threshold) or usual
            for y, threshold in zip(state, self._thresholds, strict=True)
        ]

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
        for j, size in enumerate(self._sizes(state)):
            step = 1.5e-8 * size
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
    def constraint_factor(self, rows: Rows, time: float) -> ConstraintFactor:
        """Return the factors of the derivative of the constraints by the free unknowns.

        Raises:
            ValueError: If the constraints do not determine the free unknowns.

        References:
            [EQ-ODE-DAE-001], [REF-HAIRER-WANNER-1996].

        """
        table: Rows = []
        for u in self.left:
            slope, sizes = self._constraint_slope(u, rows)
            line = {}
            for k, v in enumerate(self.right):
                value = math.fsum(map(mul, slope, v))
                # Rounding of sums that cancel is no dependence.
                if abs(value) > 1e-14 * math.fsum(map(mul, sizes, map(abs, v))):
                    line[k] = value
            table.append(line)
        message = (
            f"at the time {time:.6g} the constraints do not determine the unknowns "
            "without a derivative: the index is higher than one, differentiate the "
            "constraint first"
        )
        try:
            factor = ConstraintFactor(table)
        except SingularMatrixError:
            raise ValueError(message) from None
        if factor.weakest < 1e-13:
            raise ValueError(message)
        return factor

    @_equation("EQ-ODE-DAE-001")
    def _constraint_slope(
        self, weights: Sequence[float], rows: Rows
    ) -> tuple[list[float], list[float]]:
        """Return the derivative of a constraint, and the sizes of its terms.

        References:
            [EQ-ODE-DAE-001].

        """
        slope, sizes = [0.0] * self.size, [0.0] * self.size
        for row, weight in zip(rows, weights, strict=True):
            if weight != 0.0:
                for j, value in row.items():
                    slope[j] += weight * value
                    sizes[j] += abs(weight * value)
        return slope, sizes

    @_equation("EQ-ODE-DAE-002")
    def satisfied(
        self, rows: Rows, state: Sequence[float], left_out: Sequence[float]
    ) -> bool:
        """Return whether the constraints hold up to the rounding errors of their terms.

        Args:
            rows: Derivative of the right-hand side.
            state: Where the constraints were evaluated.
            left_out: Value of the right-hand side.

        References:
            [EQ-ODE-DAE-002].

        """
        for u in self.left:
            sizes = self._constraint_slope(u, rows)[1]
            size = math.fsum(map(mul, sizes, map(abs, state)))
            if abs(math.fsum(map(mul, u, left_out))) > 4.5e-16 * size:
                return False
        return True

    @_equation("EQ-ODE-DAE-002")
    def correction(
        self, factor: ConstraintFactor, left_out: Sequence[float]
    ) -> list[float]:
        """Return the change of the free unknowns that removes a violation.

        References:
            [EQ-ODE-DAE-002].

        """
        shares = factor.solve([-math.fsum(map(mul, u, left_out)) for u in self.left])
        return [
            math.fsum(s * v[j] for s, v in zip(shares, self.right, strict=True))
            for j in range(self.size)
        ]


class ConstraintFactor:
    """The factors of a matrix whose rows and columns have units of their own.

    Every row and every column is divided by its largest entry first. So the size of the
    pivots says how near the matrix is to a singular one, whatever the units are.

    Raises:
        SingularMatrixError: If a row or column is empty or has no pivot.

    References:
        [EQ-ODE-DAE-001].

    """

    __slots__ = ("_columns", "_factor", "_rows", "weakest")

    @_equation("EQ-ODE-DAE-001")
    def __init__(self, table: Rows) -> None:
        """Scale and factor the matrix.

        References:
            [EQ-ODE-DAE-001].

        """
        self._rows = [max(map(abs, row.values()), default=0.0) for row in table]
        self._columns = [
            max(
                (abs(row.get(j, 0.0)) / big for row, big in self._pairs(table)),
                default=0.0,
            )
            for j in range(len(table))
        ]
        if not all(self._rows) or not all(self._columns):
            raise SingularMatrixError("the matrix has an empty row or column")
        self._factor = PivotedFactor(
            [
                {j: v / big / self._columns[j] for j, v in row.items()}
                for row, big in self._pairs(table)
            ]
        )
        self.weakest = self._factor.weakest

    @_equation("EQ-ODE-DAE-001")
    def _pairs(self, table: Rows) -> Iterator[tuple[dict[int, float], float]]:
        """Return the rows that are not empty with their largest entries.

        References:
            [EQ-ODE-DAE-001]. No equation is evaluated.

        """
        return ((row, big) for row, big in zip(table, self._rows, strict=True) if big)

    @_equation("EQ-ODE-DAE-001")
    def solve(self, right: Sequence[float]) -> list[float]:
        """Return the solution for a right-hand side.

        References:
            [EQ-ODE-DAE-001].

        """
        found = self._factor.solve(
            [v / big for v, big in zip(right, self._rows, strict=True)]
        )
        return [v / big for v, big in zip(found, self._columns, strict=True)]
