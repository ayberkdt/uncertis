"""The derivative of a right-hand side by the unknowns, from dual numbers.

Most large systems couple every unknown with a few others only. A few directions then
give all entries of the derivative, if it is known which entries there can be. The
operations of the function at the first point show them. At another point the function
may take another branch: a valve that opens at some time couples two tanks that had
nothing to do with each other. Directions that were chosen without the new entries give
a matrix that is wrong, and an implicit method then needs as many steps as an explicit
one, or more. So the entries are compared at every point:

- one more direction is followed. The derivative in this direction has to be the sum of
  the entries with the weights of this direction;
- a record of the derivative gets a new path only if the operations at this point show
  no entry that is missing. Such a path is right wherever it is used.

If an entry is missing, the directions are chosen again.

Decision record: docs/adr/ADR-0742-entries-that-appear-later.md

References:
    [EQ-AD-COMPRESS-001], [EQ-AD-SPARSITY-002], [EQ-ODE-DAE-001],
    [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.autodiff._kink_policy import strict_kinks_active
from uncertis.numerics.autodiff.recording import RecordedFunction
from uncertis.numerics.autodiff.sparse import (
    CompressionPlan,
    SparsityPattern,
    jacobian_sparsity,
    plan_jacobian,
)
from uncertis.numerics.autodiff.sparse.compression import (
    MissingEntryError,
    forward_entries,
)

__all__ = ["Entries", "Rows", "RowsByDuals"]

Rows = list[dict[int, float]]


@dataclass(frozen=True, slots=True)
class Entries:
    """Which entries of a derivative are formed, and in which directions.

    Attributes:
        seen: The entries that the operations have shown until now.
        plan: The directions. They stand for all entries if few are not enough.
        record: The entries as a recorded function of the time and the state, for a
            recorded right-hand side.

    References:
        [EQ-AD-COMPRESS-001]. No equation is evaluated.

    """

    seen: SparsityPattern
    plan: CompressionPlan
    record: RecordedFunction | None

    @property
    @_equation("EQ-AD-COMPRESS-001")
    def columns(self) -> tuple[tuple[int, ...], ...]:
        """Return the columns of the entries that are formed in every row.

        References:
            [EQ-AD-COMPRESS-001]. No equation is evaluated.

        """
        return self.plan.pattern.rows


class RowsByDuals:
    """The derivative of ``f(t, y)`` by ``y``, row by row.

    Attributes:
        first: The entries at the first point; ``None`` before it.

    References:
        [EQ-AD-COMPRESS-001], [EQ-ODE-DAE-001],
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """

    __slots__ = ("_function", "_kept", "_latest", "_shared", "_size", "_sizes", "first")

    @_equation("EQ-ODE-DAE-001")
    def __init__(
        self,
        function: Callable[[Any, Any], Sequence[Any]],
        size: int,
        sizes: Callable[[Sequence[float]], list[float]],
    ) -> None:
        """Store the function; nothing is called yet.

        Args:
            function: Function of the time and the unknowns.
            size: Number of unknowns and of values.
            sizes: Gives a size for every unknown at a state, for sums of entries in
                different units.

        References:
            [EQ-ODE-DAE-001]. No equation is evaluated.

        """
        self._function, self._size, self._sizes = function, size, sizes
        #: What was found out. It holds for all systems with the same recorded function.
        self._kept: dict[Hashable, Any] = {}
        self._shared = False
        if isinstance(function, RecordedFunction) and function.shape == (None, size):
            self._kept, self._shared = function.kept, True
        #: The last entries and the function that gives them
        self._latest: tuple[Entries, Callable[..., tuple[float, ...]]] | None = None
        self.first: SparsityPattern | None = None

    @property
    @_equation("EQ-AD-COMPRESS-001")
    def entries(self) -> Entries | None:
        """Return the entries that are formed at the moment; ``None`` before the first.

        References:
            [EQ-AD-COMPRESS-001]. No equation is evaluated.

        """
        found: Entries | None = None if self.first is None else self._kept["entries"]
        return found

    @_equation("EQ-ODE-DAE-001")
    def __call__(self, time: float, state: tuple[float, ...]) -> Rows:
        """Return the rows at a point without the entries that are zero there.

        Raises:
            TypeError: If the function does not take dual numbers, or if the number of
                its values is wrong.

        References:
            [EQ-ODE-DAE-001], [EQ-AD-COMPRESS-001].

        """
        entries = self.entries
        if entries is None:
            first = self._kept.get("first")
            if first is None:
                first = self._look(time, state)
            entries, self.first = self._grown(first), first
        try:
            values = self._values(entries, time, state)
        except MissingEntryError:
            entries = self._grown(self._look(time, state))
            # Nothing is missing now, also if rounding was the reason.
            values = forward_entries(self._function, entries.plan)(time, state)
        rows, start = [], 0
        for columns in entries.columns:
            part = values[start : (start := start + len(columns))]
            pairs = zip(columns, part, strict=True)
            rows.append({j: v for j, v in pairs if v != 0.0})
        return rows

    @_equation("EQ-AD-COMPRESS-001")
    def _values(
        self, entries: Entries, time: float, state: tuple[float, ...]
    ) -> tuple[float, ...]:
        """Return the entries at a point one after the other.

        Raises:
            MissingEntryError: If there is another one.

        References:
            [EQ-AD-COMPRESS-001].

        """
        if entries.record is not None and not strict_kinks_active():
            found: tuple[float, ...] = entries.record(time, state)
            return found
        if self._latest is None or self._latest[0] is not entries:
            self._latest = entries, forward_entries(self._function, entries.plan)
        values = self._latest[1]
        if entries.plan.pattern.nnz == self._size**2:
            return values(time, state)
        return values(time, state, units=self._sizes(state))

    @_equation("EQ-AD-SPARSITY-002")
    def _look(self, time: float, state: tuple[float, ...]) -> SparsityPattern:
        """Return the entries that the operations at a point show.

        A recorded function also takes other numbers for the time. If it compares
        neither the time nor an unknown, the entries are the same at all points.

        Raises:
            TypeError: If the number of values is wrong, or if the function does not
                take other numbers than floats for the unknowns.

        References:
            [EQ-AD-SPARSITY-002].

        """
        function, size = self._function, self._size
        pattern = None
        if self._shared:
            try:
                found = jacobian_sparsity(
                    lambda v: function(v[0], v[1:]), (time, *state)
                )
            except TypeError:
                pass  # The function needs a float as the time.
            else:
                rows = [[j - 1 for j in row if j] for row in found.pattern.rows]
                pattern = SparsityPattern((len(rows), size), rows)
                if not found.value_dependent:
                    self._kept["first"] = pattern
        if pattern is None:
            pattern = jacobian_sparsity(lambda v: function(time, v), state).pattern
        if pattern.shape != (size, size):
            raise TypeError(f"{pattern.shape[0]} values for {size} unknowns")
        return pattern

    @_equation("EQ-AD-COMPRESS-001")
    def _grown(self, pattern: SparsityPattern) -> Entries:
        """Choose the directions for the known entries and for those of a pattern.

        References:
            [EQ-AD-COMPRESS-001].

        """
        known: Entries | None = self._kept.get("entries")
        if known is not None:
            if not pattern.missing_from(known.seen):
                return known
            pattern = known.seen.union(pattern)
        plan = plan_jacobian(pattern, method="forward")
        if 2 * plan.forward_directions > self._size:
            shape = self._size, self._size
            plan = plan_jacobian(SparsityPattern.dense(shape), method="forward")
        record = None
        if self._shared and plan.pattern.nnz:
            record = RecordedFunction(
                self._compared(plan), (None, self._size), warn=False
            )
        found = self._kept["entries"] = Entries(pattern, plan, record)
        return found

    @_equation("EQ-AD-COMPRESS-001")
    @_equation("EQ-AD-SPARSITY-002")
    def _compared(
        self, plan: CompressionPlan
    ) -> Callable[[Any, Any], tuple[float, ...]]:
        """Return the function that gives the entries, for a record.

        A record is only kept if the function also returns its numbers with floats. So
        this is the place to look at the operations.

        References:
            [EQ-AD-COMPRESS-001], [EQ-AD-SPARSITY-002].

        """
        values = forward_entries(self._function, plan)
        complete = "first" in self._kept or plan.pattern.nnz == self._size**2

        @_equation("EQ-AD-COMPRESS-001")
        @_equation("EQ-AD-SPARSITY-002")
        def entries(time: Any, state: Any) -> tuple[float, ...]:
            """Return the entries.

            Raises:
                MissingEntryError: If the operations show another one.

            References:
                [EQ-AD-COMPRESS-001], [EQ-AD-SPARSITY-002].

            """
            if type(time) is float and not complete:
                missing = self._look(time, state).missing_from(plan.pattern)
                if missing:
                    raise MissingEntryError(f"the entries {missing[:3]} are missing")
            return values(time, state)

        return entries

    @_source("REF-UNCERTIS-API", where=None, relation="background")
    def once(self, name: Hashable, make: Callable[[], Any]) -> Any:
        """Return something that follows from the first entries.

        It is made only once for a recorded function whose entries are the same at all
        points.

        Args:
            name: What it is.
            make: Makes it.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        if "first" not in self._kept:
            return make()
        if name not in self._kept:
            self._kept[name] = make()
        return self._kept[name]
