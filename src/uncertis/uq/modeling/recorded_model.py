"""Forward models that are run once and then repeated from their record (ADR-0721).

A model is a Python function from names to names. Around a cheap one, most of the time
goes into the calls of Python: the dictionary of its inputs, the function itself, the
dictionary of its outputs. :func:`~uncertis.numerics.recorded` writes down what such a
function does with its numbers. The compiled module repeats this at many points without
Python.

:meth:`~uncertis.uq.modeling.ProbabilisticModel.recorded` returns a model that works
this way. It gives the same outputs, bit by bit, or it is run as it is.

Main entry points:
    ``RecordedModel``: the forward model of such a model, with a report of its use.

References:
    [EQ-AD-REPLAY-001], [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from operator import eq
from types import MappingProxyType
from typing import Any, ClassVar, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._draws import uniform_rows
from uncertis.core._followed import Followed
from uncertis.core.kernels import (
    compiled_module,
    confirm,
    kernel_answers,
    kernels_are_compared,
)
from uncertis.numerics.autodiff.differentiated import Differentiated
from uncertis.numerics.autodiff.recording import RecordedFunction, RecordingReport
from uncertis.stats.descriptive._kept import Kept, kept_of
from uncertis.uq.modeling._runs import Replayed
from uncertis.uq.modeling.inputs import JointInput

__all__ = ["RecordedModel"]

#: The kernels that a study without Python between its points consists of.
_SURVEY: Final = ("record", "uniform_rows", "physical_points")


class _OtherOutput(Exception):  # noqa: N818
    """What a model returned if that is not a mapping with a number for each output.

    References:
        [REF-SMITH-UQ-2024, Chapter 3].

    """

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def __init__(self, output: Any) -> None:
        """Keep the output.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        super().__init__("an output of the model is missing or not a number")
        self.output = output


@_equation("EQ-UQ-001")
@_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
def _outputs_of(
    function: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    places: tuple[tuple[str, int], ...],
    outputs: tuple[str, ...],
    *others: Any,
) -> tuple[Any, ...]:
    """Run a model of the user and return the wanted outputs.

    Args:
        function: The model.
        places: The names of all parameters in the order in which the model gets them,
            and where the values stand: first in the numbers, then in the others.
        outputs: Names of the wanted outputs.
        others: The fixed parameters that are not floats, and then the numbers.

    Raises:
        _OtherOutput: If an output is missing or not a number.

    References:
        [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

    """
    *constant, numbers = others
    given = (*numbers, *constant)
    parameters = {name: given[place] for name, place in places}
    output = function(MappingProxyType(parameters))
    if isinstance(output, Mapping):
        values = tuple([output.get(name) for name in outputs])
        if all(isinstance(v, float | Followed) or type(v) is int for v in values):
            return values
    raise _OtherOutput(output)


class RecordedModel(Replayed):
    """A forward model with a record.

    It may be called like the model. The random inputs and all fixed parameters that are
    floats are numbers of the record; other fixed parameters are a part of it.

    Attributes:
        function: The model of the user.
        inputs: Names of the random inputs.
        shared: Names of the fixed parameters that are floats.
        others: The other fixed parameters.
        outputs: Names of the recorded outputs.

    References:
        [EQ-AD-REPLAY-001], [EQ-UQ-001].

    """

    __slots__ = (
        *("_differentiated", "_names", "_places", "_record", "function", "inputs"),
        *("others", "outputs", "shared"),
    )
    #: See :class:`~uncertis.numerics.autodiff.differentiated.Differentiated`.
    compares_itself: ClassVar = True

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def __init__(
        self,
        function: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        inputs: Sequence[str],
        fixed: Mapping[str, Any],
        outputs: Sequence[str],
        *,
        warn: bool = True,
    ) -> None:
        """Wrap a model; nothing is run yet.

        Args:
            function: The model.
            inputs: Names of the random inputs.
            fixed: The fixed parameters.
            outputs: Names of the outputs that are wanted.
            warn: Whether to warn, once for every reason, when a point is run without a
                record.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        self.function, self._differentiated = function, Differentiated(function)
        self.inputs = tuple(inputs)
        self.shared = tuple([k for k, v in fixed.items() if type(v) is float])
        self.others = {k: v for k, v in fixed.items() if type(v) is not float}
        self.outputs = tuple(outputs)
        size = len(self.inputs) + len(self.shared)
        self._names = (*self.inputs, *fixed)
        stored = (*self.inputs, *self.shared, *self.others)
        self._places = tuple([(name, stored.index(name)) for name in self._names])
        run = partial(
            _outputs_of, function, self._places, self.outputs, *self.others.values()
        )
        self._record = RecordedFunction(run, size, warn=warn)

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def __reduce__(self) -> tuple[Any, ...]:
        """Leave the record out of a pickle or a copy.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        names = self._names[len(self.inputs) :]
        fixed = {name: self.others.get(name, 0.0) for name in names}
        make = partial(RecordedModel, warn=self._record._values.warn)
        return make, (self.function, self.inputs, fixed, self.outputs)

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def __repr__(self) -> str:
        """Return the model of the user.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        return f"RecordedModel({self.function!r})"

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def fitted(
        self, inputs: Sequence[str], fixed: Mapping[str, Any], outputs: Sequence[str]
    ) -> RecordedModel:
        """Return this model if its record serves these names, or else a new one.

        The floats among the fixed parameters may have any value. A change of another
        parameter needs a new record.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        warn = self._record._values.warn
        other = RecordedModel(self.function, inputs, fixed, outputs, warn=warn)
        same = (
            other._places == self._places
            and other.shared == self.shared
            and other.outputs == self.outputs
            and self._has_others(other.others)
        )
        return self if same else other

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def _fits(self, given: Mapping[str, Any]) -> bool:
        """Return whether parameters have the names of the record, in its order.

        A model may go through all of its parameters, and then the order matters.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        same = len(given) == len(self._names) and all(map(eq, given, self._names))
        return same and self._has_others(given)

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def _has_others(self, given: Mapping[str, Any]) -> bool:
        """Return whether fixed parameters that are not floats are those of the record.

        Equal numbers of different types count as different, because ``1 / 2`` and
        ``True / 2`` are the same and ``str(1)`` and ``str(True)`` are not.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        if not self.others:
            return True
        for name, value in self.others.items():
            found = given.get(name, given)
            if found is value:
                continue
            if type(found) is not type(value) or not isinstance(value, int | str):
                return False
            if found != value:
                return False
        return True

    @_equation("EQ-AD-REPLAY-001")
    @_equation("EQ-UQ-001")
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def __call__(self, parameters: Mapping[str, Any]) -> Any:
        """Return the outputs at one point.

        Args:
            parameters: All parameters by their names.

        Returns:
            The recorded outputs, or what the model of the user returns if it cannot be
            recorded.

        Raises:
            RecordingError: If the model depends on something else than its parameters.

        References:
            [EQ-UQ-001], [EQ-AD-REPLAY-001].

        """
        if compiled_module("record") is None or not self._fits(parameters):
            return self._differentiated(parameters)
        numbers = tuple(map(parameters.__getitem__, (*self.inputs, *self.shared)))
        if not {float}.issuperset(map(type, numbers)):
            return self._differentiated(parameters)
        try:
            values = self._record(numbers)
        except _OtherOutput as error:
            self._record._values._refused(str(error))
            return error.output
        return dict(zip(self.outputs, values, strict=True))

    @_equation("EQ-AD-REPLAY-001")
    @_equation("EQ-UQ-001")
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def enter(
        self,
        points: tuple[tuple[float, ...], ...],
        fixed: Mapping[str, Any],
        start: int,
        stop: int,
        columns: tuple[list[float], ...],
    ) -> int:
        """Append outputs from the record, as long as it holds and they are finite.

        It also ends where the next comparison of the record with the model is due.

        Args:
            points: Values of the random inputs.
            fixed: The fixed parameters.
            start: Position of the first point.
            stop: Position behind the last point.
            columns: One list for each output.

        Returns:
            The position of the first point whose outputs were not entered.

        Raises:
            RecordingError: If the model depends on something else than its parameters.

        References:
            [EQ-AD-REPLAY-001], [EQ-UQ-001].

        """
        paths = self._record._values
        quick = paths.quick
        if quick is None or not kernel_answers("record"):
            return start
        shared = tuple([fixed[name] for name in self.shared]) if self.shared else ()
        stop = min(stop, start + max(quick.check_at - quick.uses, 1))
        before = len(columns[0])
        end: int = quick.enter(points, shared, start, stop, columns)
        if end > start:
            if kernels_are_compared():
                entered = [tuple(column[before:]) for column in columns]
                confirm("record", entered, self._references, points[start:end], shared)
            paths.used(end - start, points[end - 1] + shared)
        return end

    @_equation("EQ-AD-REPLAY-001")
    def _references(
        self, points: Sequence[tuple[float, ...]], shared: tuple[float, ...]
    ) -> list[tuple[float, ...]]:
        """Return what :meth:`enter` has to append, for the mode ``"check"``.

        References:
            [EQ-AD-REPLAY-001].

        """
        rows = self._record._references([point + shared for point in points])
        return list(zip(*rows, strict=True))

    @_equation("EQ-AD-REPLAY-001")
    @_equation("EQ-UQ-001")
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def survey(
        self,
        inputs: JointInput,
        generator: random.Random,
        fixed: Mapping[str, Any],
        size: int,
        limits: Sequence[Sequence[float]],
        digits: int,
    ) -> tuple[int, tuple[Kept, ...]] | None:
        """Run the record at random points without Python between them.

        It ends in front of the first point for which no record holds, or whose outputs
        are not finite, and where the next comparison with the model is due.

        Args:
            inputs: Joint law of the random inputs.
            generator: Source of the random numbers. It is left as after the drawing of
                the points that were run.
            fixed: The fixed parameters.
            size: Number of points that are wanted.
            limits: For each output the limits above which outputs are counted.
            digits: Binary digits that tell two bins apart.

        Returns:
            The number of points and what is kept of each output, or ``None`` if the
            compiled module cannot do it: there is no record yet, the record calls a
            function of Python, a law is not known there, or its random numbers or
            quantiles are others than those of Python.

        Raises:
            RecordingError: If the model depends on something else than its parameters.

        References:
            [EQ-AD-REPLAY-001], [EQ-UQ-001].

        """
        paths = self._record._values
        quick = paths.quick
        if quick is None or inputs._rosenblatt or not all(map(kernel_answers, _SURVEY)):
            return None
        shared = tuple([fixed[name] for name in self.shared])
        size = min(size, max(quick.check_at - quick.uses, 1))
        before, laws = generator.getstate(), inputs._for_points()
        found = quick.survey(before, *laws, shared, size, limits, digits)
        if found is None:
            return None
        done, state, last, kept = found
        if done:
            if kernels_are_compared():
                some = before, inputs, shared, done, limits, digits
                confirm("record", (state, last, kept), self._kept_by_rows, *some)
            generator.setstate(state)
            paths.used(done, last)
        return done, kept

    @_equation("EQ-AD-REPLAY-001")
    def _kept_by_rows(
        self,
        state: tuple[Any, ...],
        inputs: JointInput,
        shared: tuple[float, ...],
        size: int,
        limits: Sequence[Sequence[float]],
        digits: int,
    ) -> tuple[tuple[Any, ...], tuple[float, ...], tuple[Kept, ...]]:
        """Return what the compiled module has to return, for the mode ``"check"``.

        References:
            [EQ-AD-REPLAY-001].

        """
        generator = random.Random()
        generator.setstate(state)
        rows = uniform_rows(generator, size, inputs.dimension)
        points = inputs.from_unit_many(rows)
        columns = self._references(points, shared)
        kept = tuple(
            [
                kept_of(y, limit, digits)
                for y, limit in zip(columns, limits, strict=True)
            ]
        )
        return generator.getstate(), points[-1] + shared, kept

    @_equation("EQ-AD-REPLAY-001")
    def report(self) -> RecordingReport:
        """Return how often the record was used, and why some points have none.

        References:
            [EQ-AD-REPLAY-001]. No equation is evaluated.

        """
        return self._record.report()
