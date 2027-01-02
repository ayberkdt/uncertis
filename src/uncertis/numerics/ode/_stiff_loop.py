"""Steps of a stiff system without Python, for a recorded right-hand side.

If the right-hand side is recorded
(:func:`uncertis.numerics.autodiff.recording.recorded`), its derivative is recorded as
well, and whole steps can run in compiled code. The loop stops in front of a step that
Python has to look at: a new path of a function, a number that is too large, or a step
that is too short. Python tries that step and hands over again. The bits are those of
the steps in Python.

Decision record: docs/adr/ADR-0743-stiff-equations-from-records.md

"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import accumulate, chain
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.kernels import compiled_module, confirm
from uncertis.numerics.autodiff.recording import RecordedFunction
from uncertis.numerics.ode._implicit_system import ImplicitSystem
from uncertis.numerics.ode._radau import COEFFICIENTS
from uncertis.numerics.ode._rows_by_duals import Entries, Rows

__all__ = ["StiffLoop", "Told"]

#: The steps with begin, length, state and stages; the place behind them; the state of
#: the iteration; and the numbers of tries, refused steps, evaluations, derivatives and
#: factorizations, with a one if the constraints have to be looked at
Told = tuple[list[tuple[Any, ...]], tuple[Any, ...], tuple[Any, ...], tuple[int, ...]]


class StiffLoop:
    """The compiled loop over the steps of one system.

    References:
        [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-002].

    """

    @_equation("EQ-ODE-RADAU-001")
    def __init__(
        self,
        system: ImplicitSystem,
        entries: Entries,
        thresholds: tuple[float, ...],
        relative: float,
        tolerance: float,
    ) -> None:
        """Store what does not change from one step to the next.

        Args:
            system: The system.
            entries: The entries of its derivative, which has a record.
            thresholds: The allowed absolute errors.
            relative: The allowed relative error.
            tolerance: The accuracy of the iteration for the stages.

        References:
            [EQ-ODE-RADAU-001]. No equation is evaluated.

        """
        self.entries_of, self._rates = entries, system.rhs
        self._columns = columns = entries.columns
        mass = None
        if not system.plain:
            rows = [tuple(row.items()) for row in system.mass]
            places, values = [[pair[k] for row in rows for pair in row] for k in (0, 1)]
            mass = _ends(rows), tuple(places), tuple(values)
        self._parts = (
            *(_ends(columns), tuple(chain.from_iterable(columns)), mass),
            *(system.order, thresholds, relative, tolerance, COEFFICIENTS),
        )
        self._pause = bool(system.left)
        self._last: tuple[Rows | None, tuple[float, ...]] = None, ()
        self._in_vain = 0

    @_equation("EQ-ODE-DAE-001")
    def entries(self, rows: Rows) -> tuple[float, ...]:
        """Return the entries of a derivative row by row, also those that are zero.

        References:
            [EQ-ODE-DAE-001]. No equation is evaluated.

        """
        if rows is not self._last[0]:
            pairs = zip(rows, self._columns, strict=True)
            found = [row.get(j, 0.0) for row, places in pairs for j in places]
            self._last = rows, tuple(found)
        return self._last[1]

    @_equation("EQ-ODE-DAE-001")
    def rows(self, entries: tuple[float, ...]) -> Rows:
        """Return the rows of a derivative from its entries.

        References:
            [EQ-ODE-DAE-001]. No equation is evaluated.

        """
        following = iter(entries)
        rows = [
            {j: v for j, v in zip(places, following, strict=False) if v != 0.0}
            for places in self._columns
        ]
        self._last = rows, entries
        return rows

    @_source("REF-UNCERTIS-API", where=None, relation="background")
    def records(self) -> tuple[Any, Any] | None:
        """Return the records of the right-hand side and of its derivative.

        ``None`` without them. They may come later: the steps in Python make them. A
        function that always has to be called is not asked again and again.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        rates, slopes = self._rates, self.entries_of.record
        if slopes is None or not isinstance(rates, RecordedFunction):
            return None
        records = rates.compiled, slopes.compiled
        return None if None in records or self._in_vain > 9 else records

    @_equation("EQ-ODE-RADAU-001")
    @_equation("EQ-ODE-RADAU-002")
    @_source("REF-HAIRER-WANNER-1996", where="Section IV.8", relation="background")
    def run(
        self,
        records: tuple[Any, Any],
        begin: tuple[tuple[Any, ...], tuple[Any, ...]],
        way: tuple[float, float, float],
        tries: int,
        most: int,
        reference: Callable[[int], Told],
    ) -> Told | None:
        """Try steps in compiled code.

        Args:
            records: What :meth:`records` returned.
            begin: The place and the state of the iteration.
            way: The time to reach, the sign of the steps and their largest length.
            tries: The largest number of tries.
            most: The largest number of steps.
            reference: Makes a number of tries in Python, for the checked mode.

        Returns:
            What came out of the tries, or ``None`` if Python has to make the next one.

        References:
            [EQ-ODE-RADAU-001], [EQ-ODE-RADAU-002], [REF-HAIRER-WANNER-1996].

        """
        module = compiled_module("stiff")
        if module is None:
            return None
        found: Told | None = module.stiff_steps(
            (*records, *self._parts), *begin, *way, tries, most, self._pause
        )
        self._in_vain = self._in_vain + 1 if found is None else 0
        if found is not None:
            confirm("stiff", found, reference, found[3][0])
            self._counted(found)
        return found

    @_source("REF-UNCERTIS-API", where=None, relation="background")
    def _counted(self, found: Told) -> None:
        """Count the uses of the records, and compare them with the functions.

        References:
            [REF-UNCERTIS-API]. No mathematical equation is evaluated.

        """
        rates, slopes = self._rates, self.entries_of.record
        time, state, _, _, _, current, *_ = found[1]
        _, _, evaluations, derivatives, *_ = found[3]
        if isinstance(rates, RecordedFunction) and slopes is not None:
            rates.used(evaluations, time, state)
            # The derivative may never have been asked for at the last place.
            slopes.used(derivatives, *((time, state) if current else ()))


@_source("REF-UNCERTIS-API", where=None, relation="background")
def _ends(rows: Sequence[Sequence[Any]]) -> tuple[int, ...]:
    """Return where the entries of every row begin, and where the last one ends.

    References:
        [REF-UNCERTIS-API]. No mathematical equation is evaluated.

    """
    return tuple(accumulate(map(len, rows), initial=0))
