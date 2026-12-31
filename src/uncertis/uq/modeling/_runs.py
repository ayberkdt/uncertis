"""Runs of a model at many points (ADR-0719).

:meth:`~uncertis.uq.modeling.ProbabilisticModel.evaluate_many`, ``evaluate_all`` and the
functions of a model all come here. A model that is an ordinary function, without a
cache and an executor, is run in one loop, in compiled code if there is any. Everything
else goes through jobs: chunks of points that an executor or the ``evaluate_batch`` hook
of the model works on.
"""

from __future__ import annotations

import math
import random
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor
from itertools import chain, count, repeat
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._followed import UnfaithfulFunctionError
from uncertis.core.kernels import compiled as _compiled
from uncertis.core.kernels import compiled_module
from uncertis.numerics.linalg import Vector
from uncertis.uq import (
    EvaluationCache,
    FailedEvaluation,
    FailurePolicy,
    ModelEvaluationError,
    select_outputs,
)
from uncertis.uq.modeling.inputs import JointInput

if TYPE_CHECKING:
    from uncertis.stats.descriptive._kept import Kept

Outcome = tuple[str, Any]
#: A ``ProbabilisticModel``. Its module imports this one, so the type stays open here.
Model = Any
Point = Sequence[float] | Mapping[str, float]

#: How long a block of runs takes whose completed runs are counted together.
_BLOCK_SECONDS: Final = 0.01


@_source("REF-UNCERTIS-API", where=None, relation="background")
def counted_run(counter: Any, model: Any, values: Mapping[str, Any]) -> Any:
    """Run a model, or its copy with ``admath``, and count the run.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    counter.add()
    return model(MappingProxyType(dict(values)))


@_source("REF-UNCERTIS-API", where=None, relation="background")
def run_and_count(counter: Any, model: Any, values: Mapping[str, Any]) -> Any:
    """Run a model, or its copy with ``admath``, and count the run if it ends.

    A model that refuses numbers with derivatives has not run.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    outputs = model(MappingProxyType(dict(values)))
    counter.add()
    return outputs


class Replayed:
    """The base of :class:`~uncertis.uq.modeling.RecordedModel`.

    Programs without recorded models can do without the modules for derivatives, which
    the subclass needs.

    References:
        [EQ-AD-REPLAY-001]. No equation is evaluated.

    """

    __slots__ = ()

    @_equation("EQ-AD-REPLAY-001")
    def fitted(
        self, inputs: Sequence[str], fixed: Mapping[str, Any], outputs: Sequence[str]
    ) -> Replayed:
        """Return a forward model with a record for these names.

        References:
            [EQ-AD-REPLAY-001]. No equation is evaluated.

        """
        raise NotImplementedError

    @_equation("EQ-AD-REPLAY-001")
    def enter(
        self,
        points: tuple[Vector, ...],
        fixed: Mapping[str, Any],
        start: int,
        stop: int,
        columns: tuple[list[float], ...],
    ) -> int:
        """Append the outputs at points for which the record holds; return the next one.

        References:
            [EQ-AD-REPLAY-001].

        """
        raise NotImplementedError

    @_equation("EQ-AD-REPLAY-001")
    def survey(
        self,
        inputs: JointInput,
        generator: random.Random,
        fixed: Mapping[str, Any],
        size: int,
        limits: Sequence[Sequence[float]],
        digits: int,
    ) -> tuple[int, tuple[Kept, ...]] | None:
        """Run the record at random points and return what is kept of each output.

        References:
            [EQ-AD-REPLAY-001].

        """
        raise NotImplementedError


class Runs:
    """What came out of the runs at many points.

    If an error ends the runs, the object that was handed to :func:`run_points` holds
    what was completed before.

    Attributes:
        columns: For each quantity of interest the outputs of the kept points, in order.
        kept: Positions of the kept points; ``None`` for all of them.
        failures: Records of the failed runs by position.
        errors: The errors of the failed runs by position.
        size: Number of points.
        completed: Number of completed runs.
        attempts: Number of failed runs that were made.
        hits: Number of points that a cache or an equal point answered.

    References:
        [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

    """

    __slots__ = (
        *("attempts", "columns", "completed", "errors", "failures", "hits", "kept"),
        "size",
    )

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def __init__(self) -> None:
        """Start without points.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        self.size = 0
        self.columns: dict[str, tuple[float, ...]] = {}
        self.kept: tuple[int, ...] | None = None
        self.failures: dict[int, FailedEvaluation] = {}
        self.errors: dict[int, BaseException] = {}
        self.completed = 0
        self.attempts = 0
        self.hits = 0

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def outcomes(self, quantity: str) -> list[Any]:
        """Return the output or the error at every point.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        values = self.columns[quantity]
        if self.kept is None:
            return list(values)
        found: list[Any] = [None] * self.size
        for index, value in zip(self.kept, values, strict=True):
            found[index] = value
        for index, error in self.errors.items():
            found[index] = error
        return found

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def completed_points(self) -> Iterator[tuple[int, dict[str, float]]]:
        """Yield the position and the outputs of every kept point.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        names = tuple(self.columns)
        rows = zip(*self.columns.values(), strict=True)
        kept = count() if self.kept is None else self.kept
        for index, row in zip(kept, rows, strict=False):
            yield index, dict(zip(names, row, strict=True))


@_equation("EQ-UQ-001")
@_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
def run_points(
    model: Model,
    points: Iterable[Point],
    executor: Executor | None,
    batch: int | None,
    cache: EvaluationCache | None,
    policy: FailurePolicy,
    runs: Runs,
    *,
    stop: bool,
    alone: bool,
) -> Runs:
    """Run a model at many points.

    All points are checked before the first run, and so is the limit of the counter.

    Args:
        model: The model.
        points: Physical input vectors or name mappings.
        executor: Executor, or ``None`` for the calling thread.
        batch: Points in each job.
        cache: Cache, or ``None``.
        policy: What a failure record keeps, and which error a failure is.
        runs: Gets the results; a new object.
        stop: Whether the first failure ends the runs with an error.
        alone: Whether the runs are reported as single ones: a record has no position,
            and under a dropping policy the error is a ``ModelEvaluationError``.

    Raises:
        EvaluationBudgetExceeded: If the runs would exceed the limit.

    References:
        [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

    """
    vectorised = callable(getattr(model.model, "evaluate_batch", None))
    task = _Task(model, runs, policy, stop, alone)
    if executor is None and cache is None and not vectorised:
        vectors = _vectors(model, points)
        runs.size = len(vectors)
        _in_one_loop(task, vectors)
    else:
        parameters = [model._parameters(point) for point in points]
        runs.size = len(parameters)
        _in_jobs(task, parameters, executor, batch, cache, vectorised)
    return runs


class _Task:
    """A model, its results, and the way in which its failures are treated.

    References:
        [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

    """

    __slots__ = ("alone", "model", "policy", "runs", "stop")

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def __init__(
        self,
        model: Model,
        runs: Runs,
        policy: FailurePolicy,
        stop: bool,
        alone: bool,
    ) -> None:
        """Keep the settings.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        self.model = model
        self.runs = runs
        self.policy: FailurePolicy = policy
        self.stop = stop
        self.alone = alone

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def note(
        self, index: int, parameters: Mapping[str, Any], error: BaseException
    ) -> None:
        """Record a failed run.

        Raises:
            UnfaithfulFunctionError: If it is one. Other results may be wrong then.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        if isinstance(error, UnfaithfulFunctionError):
            raise error
        failure = self.model._log_failure(
            parameters, error, None if self.alone else index, self.policy
        )
        self.runs.failures[index] = failure
        self.runs.attempts += 1
        if self.alone and self.policy != "raise":
            reported = ModelEvaluationError(failure)
            reported.__cause__ = error
            error = reported
        self.runs.errors[index] = error


# -- One loop --------------------------------------------------------------------------


@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def _vectors(model: Model, points: Iterable[Point]) -> tuple[Vector, ...]:
    """Return points as vectors of finite floats in the order of the inputs.

    Raises:
        TypeError: If a value is not a real number.
        ValueError: If a value is not finite, or if names or lengths do not match.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    asked: Any = tuple(points)
    if _are_vectors(asked, model.dimension):
        return cast("tuple[Vector, ...]", asked)
    names = model.inputs.names
    return tuple(
        [tuple(map(model._parameters(point).__getitem__, names)) for point in asked]
    )


@_compiled("are_vectors")
@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def _are_vectors(points: tuple[Any, ...], dimension: int) -> bool:
    """Return whether all points are tuples of so many finite floats.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if any(type(point) is not tuple or len(point) != dimension for point in points):
        return False
    if any(type(value) is not float for value in chain.from_iterable(points)):
        return False
    return all(map(math.isfinite, chain.from_iterable(points)))


@_equation("EQ-UQ-001")
@_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
def _in_one_loop(task: _Task, points: tuple[Vector, ...]) -> None:
    """Run an ordinary function at vectors of floats, one after the other.

    Completed runs are counted after blocks of about ten milliseconds, so that the
    counter shows the progress of an expensive model after every run.

    References:
        [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

    """
    model, runs = task.model, task.runs
    model.counter.check(runs.size)
    names = model.quantity_names
    columns: tuple[list[float], ...] = tuple([[] for _ in names])
    try:
        _fill(task, points, columns)
    finally:
        runs.completed = len(columns[0])
        runs.columns = dict(zip(names, map(tuple, columns), strict=True))
        if runs.failures:
            places = range(runs.completed + len(runs.failures))
            runs.kept = tuple([k for k in places if k not in runs.failures])


@_equation("EQ-UQ-001")
@_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
def _fill(
    task: _Task, points: tuple[Vector, ...], columns: tuple[list[float], ...]
) -> None:
    """Enter the outputs at all points into the columns.

    References:
        [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

    """
    model, size, settings = task.model, len(points), task.model._settings
    start, block = 0, settings.pace
    while start < size:
        first, stop, before = start, min(start + block, size), len(columns[0])
        began = perf_counter()
        try:
            start, failed, found = _next_runs(model, points, start, stop, columns)
            if start < stop and not failed:
                try:
                    selected = select_outputs(found, model.quantities)
                except Exception as error:
                    failed, found = True, error
                else:
                    for column, value in zip(columns, selected.values(), strict=True):
                        column.append(value)
        finally:
            model.counter.add(len(columns[0]) - before)
        if failed:
            task.note(start, model._parameters(points[start]), found)
            if task.stop:
                raise task.runs.errors[start]
        if start < stop:
            start += 1
        else:
            elapsed = max(perf_counter() - began, 1e-6)
            fitting = int((stop - first) * _BLOCK_SECONDS / elapsed)
            block = settings.pace = max(1, min(2 * block, fitting))


@_equation("EQ-UQ-001")
@_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
def _next_runs(
    model: Model,
    points: tuple[Vector, ...],
    start: int,
    stop: int,
    columns: tuple[list[float], ...],
) -> tuple[int, bool, Any]:
    """Run the function from a point on, as long as it returns finite floats in a dict.

    Args:
        model: The model.
        points: All points.
        start: Position of the first point.
        stop: Position behind the last point.
        columns: One list for each quantity, which gets the outputs.

    Returns:
        The position of the point whose outputs were not entered, whether the function
        failed there, and its error or what it returned. If there is no such point, the
        position is ``stop``.

    References:
        [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

    """
    names, fixed, wanted = model.inputs.names, model._fixed_items, model.quantity_names
    record = model.model if isinstance(model.model, Replayed) else None
    module = compiled_module("model_runs")
    if module is not None and record is None:
        found: tuple[int, bool, Any] = module.model_runs(
            model.model, names, fixed, wanted, points, start, stop, columns
        )
        return found
    forward, isfinite = model.model, math.isfinite
    position = start
    while position < stop:
        if record is not None:
            position = record.enter(points, fixed, position, stop, columns)
            if position == stop:
                break
        parameters: dict[str, Any] = dict(zip(names, points[position], strict=True))
        if fixed:
            parameters.update(fixed)
        try:
            output = forward(MappingProxyType(parameters))
        except Exception as error:
            return position, True, error
        if type(output) is not dict:
            return position, False, output
        values: list[Any] = [output.get(name) for name in wanted]
        for value in values:
            if type(value) is not float or not isfinite(value):
                return position, False, output
        for column, value in zip(columns, values, strict=True):
            column.append(value)
        position += 1
    return stop, False, None


# -- Jobs ------------------------------------------------------------------------------


@_equation("EQ-UQ-001")
@_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
def run_job(
    model: Any, parameters: Sequence[Mapping[str, object]], vectorised: bool
) -> list[Outcome]:
    """Run forward-model calls for one job and tag each outcome.

    The function is module-level so process pools can pickle it. Exceptions
    of the simulator are returned, not raised, so one failed run cannot
    abort the other runs of a parallel batch.

    Args:
        model: Forward model (with ``evaluate_batch`` when ``vectorised``).
        parameters: Complete parameter mappings, one per run.
        vectorised: Call ``model.evaluate_batch`` once for the whole job.

    Returns:
        ``("ok", raw_output)``, ``("error", exception)``, or one
        ``("contract", exception)`` per run when ``evaluate_batch`` breaks
        its contract.

    References:
        [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

    """
    if vectorised:
        frozen = [MappingProxyType(dict(item)) for item in parameters]
        try:
            raw = model.evaluate_batch(frozen)
        except Exception as error:
            return [("error", error) for _ in parameters]
        if isinstance(raw, str | bytes) or not isinstance(raw, Sequence):
            problem: Exception = TypeError(
                "evaluate_batch must return a sequence of outputs"
            )
            return [("contract", problem) for _ in parameters]
        if len(raw) != len(parameters):
            problem = ValueError(
                f"evaluate_batch returned {len(raw)} outputs for "
                f"{len(parameters)} inputs"
            )
            return [("contract", problem) for _ in parameters]
        return [
            ("error", item) if isinstance(item, BaseException) else ("ok", _plain(item))
            for item in raw
        ]
    outcomes: list[Outcome] = []
    for item in parameters:
        try:
            outcomes.append(("ok", _plain(model(MappingProxyType(dict(item))))))
        except Exception as error:
            outcomes.append(("error", error))
    return outcomes


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _plain(output: object) -> object:
    """Return a plain dictionary copy of a mapping output (else the output).

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    return dict(output) if isinstance(output, Mapping) else output


@_equation("EQ-UQ-001")
@_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
def _in_jobs(
    task: _Task,
    parameters: list[dict[str, Any]],
    executor: Executor | None,
    batch: int | None,
    cache: EvaluationCache | None,
    vectorised: bool,
) -> None:
    """Run a model through an executor, its batch hook or a cache.

    References:
        [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

    """
    model, runs, size = task.model, task.runs, len(parameters)
    names = model.quantity_names
    results: list[Mapping[str, float] | None] = [None] * size
    keys: list[Hashable | None] = [None] * size
    pending: list[int] = []
    repeats: list[tuple[int, int]] = []
    if cache is not None:
        first: dict[Hashable, int] = {}
        for index, item in enumerate(parameters):
            key = cache.key(item, model.model)
            keys[index] = key
            hit = cache.get(key, names)
            if hit is not None:
                results[index] = hit
                runs.hits += 1
            elif key is not None and key in first:
                repeats.append((index, first[key]))
            else:
                if key is not None:
                    first[key] = index
                pending.append(index)
    else:
        pending = list(range(size))
    model.counter.check(len(pending))

    width = (batch or len(pending) or 1) if vectorised else (batch or 1)
    jobs = [pending[start : start + width] for start in range(0, len(pending), width)]
    try:
        for index, outcome in _outcomes(model, parameters, jobs, executor, vectorised):
            if isinstance(outcome, BaseException):
                task.note(index, parameters[index], outcome)
                if task.stop and executor is None:
                    break
                continue
            model.counter.add(1)
            runs.completed += 1
            results[index] = outcome
            if cache is not None:
                cache.put(keys[index], outcome)
        if runs.errors and task.stop:
            raise next(iter(runs.errors.values()))
        for index, origin in repeats:
            if results[origin] is not None:
                results[index] = results[origin]
                runs.hits += 1
                if cache is not None:
                    cache._found_after_all()
            else:
                known = runs.failures[origin]
                runs.failures[index] = FailedEvaluation(
                    None if task.alone else index,
                    known.inputs,
                    known.error_type,
                    known.message,
                )
                runs.errors[index] = runs.errors[origin]
        if runs.hits:
            model.counter.add_cache_hits(runs.hits)
    finally:
        kept = [index for index, item in enumerate(results) if item is not None]
        if len(kept) < size:
            runs.kept = tuple(kept)
        found = [item for item in results if item is not None]
        runs.columns = {name: tuple([item[name] for item in found]) for name in names}


@_equation("EQ-UQ-001")
@_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
def _outcomes(
    model: Model,
    parameters: list[dict[str, Any]],
    jobs: list[list[int]],
    executor: Executor | None,
    vectorised: bool,
) -> Iterator[tuple[int, Mapping[str, float] | BaseException]]:
    """Yield the position of every run and its outputs or its error.

    Raises:
        TypeError: If ``evaluate_batch`` returns no sequence.
        ValueError: If it returns another number of outputs.

    References:
        [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

    """
    work = [[parameters[i] for i in job] for job in jobs]
    found: Iterable[list[Outcome]]
    if executor is None:
        found = (run_job(model.model, items, vectorised) for items in work)
    else:
        found = executor.map(run_job, repeat(model.model), work, repeat(vectorised))
    for job, outcomes in zip(jobs, found, strict=True):
        for index, (tag, payload) in zip(job, outcomes, strict=True):
            if tag == "contract":
                raise payload
            if tag == "ok":
                try:
                    payload = select_outputs(payload, model.quantities)
                except Exception as error:
                    payload = error
            yield index, payload
