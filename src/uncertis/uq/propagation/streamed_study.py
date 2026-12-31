"""What a study keeps whose points nobody keeps (ADR-0722).

:func:`~uncertis.uq.propagation.propagate_streaming` returns a
:class:`StreamedPropagation` with a :class:`StreamedOutput` for every output of the
model. Everything in them is an integer or follows from integers: exact sums, counts of
bins and counts above thresholds. So two studies can be merged without a rounding error,
and the result does not depend on the order.

Experimental (unreleased; ADR-0722).

References:
    [EQ-MC-MEAN-001], [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001],
    [REF-OWEN-2013, Chapter 2].

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any, Final, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import confidence_probability
from uncertis.stats.descriptive import (
    BinnedCounts,
    ExactMoments,
    ExceedanceCounter,
)
from uncertis.stats.descriptive._kept import Kept
from uncertis.stats.descriptive.accumulator_state import (
    ACCUMULATOR_STATE_VERSION,
    StateReader,
    encode_float,
)
from uncertis.stats.inference import ConfidenceInterval
from uncertis.stats.inference.testing.confidence import _ESTIMATED_SCALE, _around
from uncertis.uq import FailedEvaluation, FrozenMapping

__all__ = ["StreamedOutput", "StreamedPropagation"]

#: So many failed runs are kept with their inputs.
MOST_FAILURES: Final = 10

_OUTPUT_FIELDS: Final = ("name", "moments", "bins", "thresholds", "above")
_STUDY_FIELDS: Final = (
    *("model_name", "seed", "block_size", "points", "outputs"),
    *("failed_evaluations", "failures", "failure_types"),
)


@dataclass(slots=True)
class StreamedOutput:
    """What is kept of one output.

    Attributes:
        name: Name of the quantity.
        moments: Exact sums, for the mean and the variance.
        bins: Counts of the bins, for quantiles.
        thresholds: The thresholds that were asked for.
        above: How many outputs were above each of them.

    References:
        [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001], [EQ-MC-PROB-001].

    """

    name: str
    moments: ExactMoments
    bins: BinnedCounts
    thresholds: tuple[float, ...] = ()
    above: tuple[int, ...] = ()

    @property
    @_equation("EQ-STAT-EXACT-001")
    def count(self) -> int:
        """Return the number of outputs.

        References:
            [EQ-STAT-EXACT-001].

        """
        return self.moments.count

    @property
    @_equation("EQ-MC-MEAN-001")
    @_equation("EQ-STAT-EXACT-001")
    def mean(self) -> float:
        """Return the exact mean of the outputs, rounded once.

        References:
            [EQ-MC-MEAN-001], [EQ-STAT-EXACT-001].

        """
        return self.moments.mean

    @property
    @_equation("EQ-MC-SE-001")
    @_equation("EQ-STAT-EXACT-001")
    def standard_error(self) -> float:
        """Return the standard error of the mean, rounded once.

        References:
            [EQ-MC-SE-001], [EQ-STAT-EXACT-001].

        """
        return self.moments.standard_error()

    @property
    @_equation("EQ-MC-VAR-001")
    @_equation("EQ-STAT-EXACT-001")
    def variance(self) -> float:
        """Return the unbiased variance, rounded once.

        References:
            [EQ-MC-VAR-001], [EQ-STAT-EXACT-001].

        """
        return self.moments.variance(ddof=1)

    @property
    @_equation("EQ-MC-VAR-001")
    @_equation("EQ-STAT-EXACT-001")
    def standard_deviation(self) -> float:
        """Return the root of the variance, rounded once.

        References:
            [EQ-MC-VAR-001], [EQ-STAT-EXACT-001].

        """
        return self.moments.standard_deviation(ddof=1)

    @_equation("EQ-INF-CI-NMEAN-001")
    def mean_interval(self, *, confidence: float = 0.95) -> ConfidenceInterval:
        """Return the normal interval around the mean, as ``propagate`` does.

        Args:
            confidence: Nominal two-sided level strictly between zero and one.

        Raises:
            ValueError: If the level is invalid or there are fewer than two outputs.

        Equation:
            [EQ-INF-CI-NMEAN-001].

        References:
            [EQ-INF-CI-NMEAN-001], [EQ-STAT-EXACT-001].

        """
        level = confidence_probability(confidence)
        mean, scale = self.mean, self.standard_deviation
        if scale == 0.0:
            return ConfidenceInterval(mean, mean, level, "degenerate Monte Carlo mean")
        return _around(mean, scale, self.count, level, _ESTIMATED_SCALE)

    @_equation("EQ-STAT-BINS-001")
    def quantile(self, probability: float) -> tuple[float, float]:
        """Return two floats with a quantile of the outputs between them.

        See :meth:`~uncertis.stats.descriptive.BinnedCounts.quantile`.

        References:
            [EQ-STAT-BINS-001].

        """
        return self.bins.quantile(probability)

    @_equation("EQ-PROP-QCI-001")
    @_equation("EQ-STAT-BINS-001")
    def quantile_interval(
        self, probability: float, *, confidence: float = 0.95
    ) -> tuple[float, float]:
        """Return an interval that holds a quantile of the law of the output.

        See :meth:`~uncertis.stats.descriptive.BinnedCounts.quantile_interval`.

        References:
            [EQ-PROP-QCI-001], [EQ-STAT-BINS-001].

        """
        return self.bins.quantile_interval(probability, confidence=confidence)

    @_equation("EQ-MC-PROB-001")
    def exceedance(self, threshold: float) -> ExceedanceCounter:
        """Return the counter for a threshold that was asked for.

        It gives the proportion of outputs above the threshold, its standard error and
        the interval of Wilson.

        Raises:
            KeyError: If the study did not count this threshold. ``bins.count_above``
                has bounds for every other number.

        References:
            [EQ-MC-PROB-001].

        """
        if threshold not in self.thresholds:
            raise KeyError(
                f"{threshold!r} is not among the thresholds {self.thresholds} of "
                f"{self.name!r}; see bins.count_above"
            )
        counter = ExceedanceCounter(threshold)
        counter._trials = self.count
        counter._events = self.above[self.thresholds.index(threshold)]
        return counter

    @_equation("EQ-STAT-BINS-001")
    @_equation("EQ-STAT-EXACT-001")
    def to_state(self) -> dict[str, object]:
        """Return everything as plain JSON data, without loss.

        References:
            [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        return {
            "schema_version": ACCUMULATOR_STATE_VERSION,
            "type": "StreamedOutput",
            "name": self.name,
            "moments": self.moments.to_state(),
            "bins": self.bins.to_state(),
            "thresholds": [encode_float(limit) for limit in self.thresholds],
            "above": list(self.above),
        }

    @classmethod
    @_equation("EQ-STAT-BINS-001")
    @_equation("EQ-STAT-EXACT-001")
    def from_state(cls, state: Any) -> StreamedOutput:
        """Return the output that :meth:`to_state` wrote.

        Raises:
            AccumulatorStateError: If a field is missing, unknown or malformed, or if
                the counts do not fit to each other.

        References:
            [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        reader = StateReader(state, _OUTPUT_FIELDS, type_name="StreamedOutput")
        name = state["name"]
        if not isinstance(name, str):
            raise reader.refuse("name", "must be a text")
        moments = ExactMoments.from_state(state["moments"])
        bins = BinnedCounts.from_state(state["bins"])
        above = tuple(reader.items("above"))
        limits = tuple(reader.reals("thresholds", len(above)))
        if bins.count != moments.count:
            raise reader.refuse("bins", "do not have the count of the moments")
        for count in above:
            if type(count) is not int or not 0 <= count <= moments.count:
                raise reader.refuse("above", "must be numbers of outputs")
        return cls(name, moments, bins, limits, cast("tuple[int, ...]", above))

    @_equation("EQ-STAT-BINS-001")
    @_equation("EQ-STAT-EXACT-001")
    def _add(self, count: int, kept: Kept) -> None:
        """Add the sums and the counts of some outputs.

        References:
            [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001].

        """
        total, squares, smallest, largest, keys, counts, above = kept
        self.moments._add(count, total, squares)
        self.bins._add(keys, counts, smallest, largest)
        self.above = tuple([a + b for a, b in zip(self.above, above, strict=True)])

    @_equation("EQ-STAT-BINS-001")
    @_equation("EQ-STAT-EXACT-001")
    def _absorb(self, other: StreamedOutput) -> None:
        """Add everything that another one holds.

        References:
            [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001].

        """
        moments, bins = other.moments, other.bins
        kept = (
            *(moments._total, moments._squares, bins._smallest, bins._largest),
            *(bins._bins.keys(), bins._bins.values(), other.above),
        )
        self._add(moments.count, kept)  # type: ignore[arg-type]

    @_equation("EQ-STAT-BINS-001")
    @_equation("EQ-STAT-EXACT-001")
    def _empty(self) -> StreamedOutput:
        """Return one of the same kind without outputs.

        References:
            [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        bins = BinnedCounts(digits=self.bins.digits)
        zeros = (0,) * len(self.thresholds)
        return StreamedOutput(self.name, ExactMoments(), bins, self.thresholds, zeros)


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamedPropagation:
    """The result of :func:`propagate_streaming`.

    Attributes:
        model_name: Label of the model.
        seed: Seed of the stream from which the blocks get their own ones.
        block_size: Points of a block.
        points: The numbers of the points that were run, as pairs (first, behind the
            last), in ascending order.
        outputs: What is kept of each output, by its name.
        failed_evaluations: Number of failed runs.
        failures: The first failed runs, at most ten, with the numbers of their points.
        failure_types: Number of failed runs for each type of error.

    References:
        [REF-OWEN-2013, Chapter 2], [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001].

    """

    model_name: str
    seed: int
    block_size: int
    points: tuple[tuple[int, int], ...]
    outputs: Mapping[str, StreamedOutput]
    failed_evaluations: int = 0
    failures: tuple[FailedEvaluation, ...] = ()
    failure_types: Mapping[str, int] = field(default_factory=dict)

    @_source("REF-OWEN-2013", where="Chapter 2", relation="background")
    def __getitem__(self, name: str) -> StreamedOutput:
        """Return what is kept of one output.

        References:
            [REF-OWEN-2013, Chapter 2]. No equation is evaluated.

        """
        return self.outputs[name]

    @property
    @_source("REF-OWEN-2013", where="Chapter 2", relation="background")
    def samples(self) -> int:
        """Return the number of points, failed runs among them.

        References:
            [REF-OWEN-2013, Chapter 2]. No equation is evaluated.

        """
        return sum(stop - start for start, stop in self.points)

    @property
    @_source("REF-OWEN-2013", where="Chapter 2", relation="background")
    def model_evaluations(self) -> int:
        """Return the number of completed runs.

        References:
            [REF-OWEN-2013, Chapter 2]. No equation is evaluated.

        """
        return self.samples - self.failed_evaluations

    @_equation("EQ-STAT-BINS-001")
    @_equation("EQ-STAT-EXACT-001")
    def merge(self, other: StreamedPropagation) -> StreamedPropagation:
        """Return the study of the points of both.

        It has the same bits as one run of all points, in every order.

        Args:
            other: Study of other points with the same seed, block size, outputs,
                thresholds and digits.

        Raises:
            TypeError: If ``other`` is something else.
            ValueError: If the studies do not fit together or have points in common.

        Equation:
            [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001].

        References:
            [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001].

        """
        if not isinstance(other, StreamedPropagation):
            raise TypeError("other must be a StreamedPropagation")
        for name in ("seed", "block_size"):
            if getattr(self, name) != getattr(other, name):
                raise ValueError(f"the studies have another {name.replace('_', ' ')}")
        if list(self.outputs) != list(other.outputs):
            raise ValueError("the studies have other outputs")
        for one, two in zip(self.outputs.values(), other.outputs.values(), strict=True):
            if one.thresholds != two.thresholds or one.bins.digits != two.bins.digits:
                raise ValueError("the studies have other thresholds or digits")
        outputs = {name: one._empty() for name, one in self.outputs.items()}
        for study in (self, other):
            for name, output in study.outputs.items():
                outputs[name]._absorb(output)
        failures = first_failures((*self.failures, *other.failures))
        types = Counter(self.failure_types) + Counter(other.failure_types)
        return replace(
            self,
            points=_joined((*self.points, *other.points)),
            outputs=FrozenMapping(outputs),
            failed_evaluations=self.failed_evaluations + other.failed_evaluations,
            failures=failures,
            failure_types=FrozenMapping(dict(sorted(types.items()))),
        )

    @_equation("EQ-STAT-BINS-001")
    @_equation("EQ-STAT-EXACT-001")
    def to_state(self) -> dict[str, object]:
        """Return the study as plain JSON data, without loss.

        Of the failed runs only those inputs are kept that are numbers or texts.

        References:
            [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        return {
            "schema_version": ACCUMULATOR_STATE_VERSION,
            "type": "StreamedPropagation",
            "model_name": self.model_name,
            "seed": str(self.seed),
            "block_size": self.block_size,
            "points": [list(pair) for pair in self.points],
            "outputs": [output.to_state() for output in self.outputs.values()],
            "failed_evaluations": self.failed_evaluations,
            "failures": [failure.to_dict() for failure in self.failures],
            "failure_types": dict(self.failure_types),
        }

    @classmethod
    @_equation("EQ-STAT-BINS-001")
    @_equation("EQ-STAT-EXACT-001")
    def from_state(cls, state: Mapping[str, Any]) -> StreamedPropagation:
        """Return the study that :meth:`to_state` wrote.

        Raises:
            AccumulatorStateError: If a field is missing, unknown or malformed, or if
                the counts do not fit to each other.

        References:
            [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001]. No equation is evaluated.

        """
        reader = StateReader(state, _STUDY_FIELDS, type_name="StreamedPropagation")
        label, seed = state["model_name"], state["seed"]
        if not isinstance(label, str):
            raise reader.refuse("model_name", "must be a text")
        if not (isinstance(seed, str) and seed.isdecimal() and len(seed) < 1000):
            raise reader.refuse("seed", "must be the digits of an integer")
        size = reader.integer("block_size", minimum=1)
        pairs = reader.items("points")
        points = tuple([_range_of(reader, pair, size) for pair in pairs])
        if any(one[1] >= two[0] for one, two in pairwise(points)):
            raise reader.refuse("points", "must be separate and ascending")
        found = [StreamedOutput.from_state(item) for item in reader.items("outputs")]
        outputs = {output.name: output for output in found}
        failed = reader.integer("failed_evaluations")
        completed = sum(stop - start for start, stop in points) - failed
        if len(outputs) < len(found) or any(y.count != completed for y in found):
            raise reader.refuse("outputs", "do not fit to each other or to the points")
        types = _types_of(reader, state["failure_types"], failed)
        return cls(
            model_name=label,
            seed=int(seed),
            block_size=size,
            points=points,
            outputs=FrozenMapping(outputs),
            failed_evaluations=failed,
            failures=tuple(
                [_failure_of(reader, item) for item in reader.items("failures")]
            ),
            failure_types=types,
        )


# -- Ranges, failures and states -------------------------------------------------------


@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def _joined(pairs: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Return ranges of points in ascending order, neighbours put together.

    Raises:
        ValueError: If two of them have points in common.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    found: list[tuple[int, int]] = []
    for start, stop in sorted(pairs):
        if found and start < found[-1][1]:
            raise ValueError("the studies have points in common")
        if found and start == found[-1][1]:
            found[-1] = found[-1][0], stop
        else:
            found.append((start, stop))
    return tuple(found)


@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def first_failures(
    failures: Iterable[FailedEvaluation],
) -> tuple[FailedEvaluation, ...]:
    """Return the failed runs with the smallest numbers.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    ordered = sorted(failures, key=lambda failure: failure.index or 0)
    return tuple(ordered[:MOST_FAILURES])


@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def _range_of(reader: StateReader, pair: object, size: int) -> tuple[int, int]:
    """Return a range of points that a state holds.

    Raises:
        AccumulatorStateError: If it is something else, or does not start with a block.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(pair, list | tuple) and len(pair) == 2:
        start, stop = pair
        whole = type(start) is int and type(stop) is int
        if whole and 0 <= start < stop and start % size == 0:
            return start, stop
    raise reader.refuse("points", "must be pairs of numbers, the first one of a block")


@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def _types_of(reader: StateReader, given: object, failed: int) -> Mapping[str, int]:
    """Return the numbers of failed runs for each type of error from a state.

    Raises:
        AccumulatorStateError: If they are something else or have another sum.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(given, Mapping):
        counts = list(given.values())
        right = all(type(k) is str and type(v) is int for k, v in given.items())
        if right and sum(counts) == failed and min(counts, default=1) > 0:
            return FrozenMapping(dict(given))
    raise reader.refuse("failure_types", "must add up to the failed evaluations")


@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def _failure_of(reader: StateReader, item: object) -> FailedEvaluation:
    """Return a failed run that a state holds.

    Raises:
        AccumulatorStateError: If it is something else.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if isinstance(item, Mapping) and set(item) == {
        *("index", "inputs", "error_type", "message"),
    }:
        inputs, texts = item["inputs"], (item["error_type"], item["message"])
        if isinstance(inputs, Mapping) and type(item["index"]) is int:
            if all(isinstance(text, str) for text in texts):
                return FailedEvaluation(item["index"], FrozenMapping(inputs), *texts)
    raise reader.refuse("failures", "must be failed runs with the number of a point")
