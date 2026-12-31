"""The probabilistic model: one object shared by every UQ workflow.

A :class:`ProbabilisticModel` binds a joint input law, a named forward model
``Y = g(X)``, and the quantities of interest. Propagation, sensitivity,
reliability, calibration, surrogate fitting, and risk analysis all accept this
object, so a study defines its model exactly once.

The model is also the evaluation engine of the library:

- **Counting.** :class:`EvaluationCounter` counts *completed* simulator runs;
  failed attempts and cache hits are counted separately.
- **Failure policy.** ``on_failure`` is ``"raise"`` (default, the original
  exception propagates), ``"skip"``, or ``"record"`` (see
  :mod:`uncertis.uq.verification.evaluation`). Batch evaluation drops failed runs and
  reports them; a single :meth:`ProbabilisticModel.evaluate` call cannot drop
  its run and raises :class:`~uncertis.uq.ModelEvaluationError` instead.
- **Batch, parallel, cache.** :meth:`ProbabilisticModel.evaluate_many`
  accepts an optional :class:`concurrent.futures.Executor` (results keep
  input order, so outputs do not depend on scheduling), uses a model's
  ``evaluate_batch(list_of_mappings) -> list_of_mappings`` hook when it has
  one, and consults an optional :class:`~uncertis.uq.EvaluationCache`.
- **Budget.** A counter ``limit`` stops evaluation with
  :class:`~uncertis.uq.EvaluationBudgetExceeded` before the simulator is
  called.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._counting import AT_THE_SAME_TIME, COUNTING
from uncertis.core._followed import UnfaithfulFunctionError
from uncertis.core.validation import require_finite_real
from uncertis.numerics.linalg import Vector, as_vector
from uncertis.uq import (
    EvaluationBudgetExceeded,
    EvaluationCache,
    FailedEvaluation,
    FailureLog,
    FailurePolicy,
    ForwardModel,
    FrozenMapping,
    ModelEvaluationError,
    QuantityOfInterest,
    select_outputs,
)
from uncertis.uq.modeling._runs import Replayed, Runs, run_points
from uncertis.uq.modeling.inputs import JointInput
from uncertis.uq.verification.evaluation import describe_error, require_failure_policy


@dataclass
class EvaluationCounter:
    """Mutable count of forward-model runs, failures, and cache hits.

    ``count`` holds *completed* evaluations only; failed attempts go to
    ``failed`` and cache hits to ``cache_hits``. A counter may have a
    ``parent``: every increment is also applied to the parent chain, so a
    model derived with :func:`dataclasses.replace` has its own count starting
    at zero while the source model still accounts for every run of the same
    simulator. ``limit`` caps ``count + failed`` of this counter; the check
    walks the parent chain, so a budget set on a source model also binds
    models derived from it.

    Args:
        count: Completed evaluations recorded so far.
        failed: Failed evaluation attempts recorded so far.
        cache_hits: Requests answered from a cache (not evaluations).
        limit: Optional cap on ``count + failed``.
        parent: Optional counter that also receives every increment.

    References:
        [REF-SMITH-UQ-2024, Chapter 3].

    """

    count: int = 0
    failed: int = 0
    cache_hits: int = 0
    limit: int | None = None
    parent: EvaluationCounter | None = field(default=None, repr=False, compare=False)
    _claimed: bool = field(default=False, init=False, repr=False, compare=False)

    @property
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def spent(self) -> int:
        """Return completed plus failed evaluations (the budgeted cost).

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        return self.count + self.failed

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def remaining(self) -> int | None:
        """Return the evaluations left under the tightest limit, or ``None``.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        left: int | None = None
        node: EvaluationCounter | None = self
        while node is not None:
            if node.limit is not None:
                room = max(0, node.limit - node.spent)
                left = room if left is None else min(left, room)
            node = node.parent
        return left

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def check(self, amount: int = 1) -> None:
        """Raise before running ``amount`` evaluations that break a limit.

        Args:
            amount: Number of evaluations about to run.

        Raises:
            EvaluationBudgetExceeded: If this counter or an ancestor would
                exceed its limit.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        node: EvaluationCounter | None = self
        while node is not None:
            if node.limit is not None and node.spent + amount > node.limit:
                raise EvaluationBudgetExceeded(
                    f"evaluation budget of {node.limit} runs would be exceeded: "
                    f"{node.spent} spent, {amount} more requested"
                )
            node = node.parent

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def add(self, amount: int = 1) -> None:
        """Record completed evaluations here and in every parent counter.

        Args:
            amount: Non-negative number of new evaluations.

        Raises:
            ValueError: If ``amount`` is negative.
            EvaluationBudgetExceeded: If a limit would be exceeded (nothing
                is recorded then).

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        if amount < 0:
            raise ValueError("amount must be non-negative")
        locked = AT_THE_SAME_TIME and COUNTING.acquire()
        try:
            self.check(amount)
            node: EvaluationCounter | None = self
            while node is not None:
                node.count += amount
                node = node.parent
        finally:
            if locked:
                COUNTING.release()

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def add_failed(self, amount: int = 1) -> None:
        """Record failed evaluation attempts here and in every parent.

        Args:
            amount: Non-negative number of failed attempts.

        Raises:
            ValueError: If ``amount`` is negative.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        if amount < 0:
            raise ValueError("amount must be non-negative")
        locked = AT_THE_SAME_TIME and COUNTING.acquire()
        try:
            node: EvaluationCounter | None = self
            while node is not None:
                node.failed += amount
                node = node.parent
        finally:
            if locked:
                COUNTING.release()

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def add_cache_hits(self, amount: int = 1) -> None:
        """Record requests served from a cache here and in every parent.

        Args:
            amount: Non-negative number of cache hits.

        Raises:
            ValueError: If ``amount`` is negative.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        if amount < 0:
            raise ValueError("amount must be non-negative")
        locked = AT_THE_SAME_TIME and COUNTING.acquire()
        try:
            node: EvaluationCounter | None = self
            while node is not None:
                node.cache_hits += amount
                node = node.parent
        finally:
            if locked:
                COUNTING.release()

    @contextmanager
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def limited(self, remaining: int | None) -> Iterator[EvaluationCounter]:
        """Temporarily allow at most ``remaining`` further evaluations.

        Args:
            remaining: Further runs allowed (``None`` leaves the limit as is).

        Yields:
            This counter.

        Raises:
            ValueError: If ``remaining`` is negative.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        previous = self.limit
        if remaining is not None:
            if remaining < 0:
                raise ValueError("remaining must be non-negative")
            proposed = self.spent + remaining
            self.limit = proposed if previous is None else min(previous, proposed)
        try:
            yield self
        finally:
            self.limit = previous


class _EvaluationSettings:
    """Per-model evaluation settings that are not part of the model value.

    Holds the cache, the executor and the size of its jobs, as they were installed by
    :meth:`ProbabilisticModel.evaluation_context`, and how many runs took less than ten
    milliseconds the last time. Pickling yields empty settings, because executors cannot
    cross process boundaries.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """

    __slots__ = ("batch", "cache", "executor", "pace")

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__init__",
        review="locator_checked",
        relation="background",
    )
    def __init__(self) -> None:
        """Start without cache or executor.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        self.batch: int | None = None
        self.cache: EvaluationCache | None = None
        self.executor: Executor | None = None
        self.pace = 1

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __reduce__(self) -> tuple[Any, tuple[()]]:
        """Pickle as empty settings.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return (_EvaluationSettings, ())


@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def _checked_batch(batch: int | None) -> int | None:
    """Return the size of a job if it is a positive integer or ``None``.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if batch is not None and (
        isinstance(batch, bool) or not isinstance(batch, int) or batch < 1
    ):
        raise ValueError("batch must be a positive integer or None")
    return batch


class EvaluationBatch(FrozenMapping[str, tuple[float, ...]]):
    """Outputs of :meth:`ProbabilisticModel.evaluate_many` with bookkeeping.

    The mapping holds, per QoI, the outputs of the *kept* runs in input
    order; ``indices`` gives their positions in the requested points. Under
    the ``"skip"`` and ``"record"`` policies failed runs are absent and
    listed in ``failures``.

    Args:
        outputs: QoI-name mapping to kept outputs.
        indices: Input positions of the kept outputs.
        failures: Failure records ordered by input position.
        size: Number of requested points.
        model_evaluations: Completed simulator runs (cache hits excluded).
        failed_evaluations: Failed simulator attempts.
        cache_hits: Points answered from the cache or by an identical point
            of the same batch.

    References:
        [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

    """

    __slots__ = (
        "indices",
        "failures",
        "size",
        "model_evaluations",
        "failed_evaluations",
        "cache_hits",
    )
    indices: tuple[int, ...]
    failures: tuple[FailedEvaluation, ...]
    size: int
    model_evaluations: int
    failed_evaluations: int
    cache_hits: int

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__init__",
        review="locator_checked",
        relation="background",
    )
    def __init__(
        self,
        outputs: Mapping[str, tuple[float, ...]],
        indices: tuple[int, ...],
        failures: tuple[FailedEvaluation, ...],
        size: int,
        model_evaluations: int,
        failed_evaluations: int,
        cache_hits: int,
    ) -> None:
        """Store outputs and counts.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        super().__init__(outputs)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "failures", failures)
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "model_evaluations", model_evaluations)
        object.__setattr__(self, "failed_evaluations", failed_evaluations)
        object.__setattr__(self, "cache_hits", cache_hits)

    @classmethod
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def _of(cls, runs: Runs) -> EvaluationBatch:
        """Return the outputs and counts of runs.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return cls(
            runs.columns,
            tuple(range(runs.size)) if runs.kept is None else runs.kept,
            tuple([runs.failures[k] for k in sorted(runs.failures)]),
            runs.size,
            runs.completed,
            runs.attempts,
            runs.hits,
        )

    @property
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def failure_fraction(self) -> float:
        """Return the fraction of requested points without an output.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        return len(self.failures) / self.size if self.size else 0.0

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Pickle through the constructor.

        References:
            [REF-PYTHON-DATAMODEL]. No equation is evaluated.

        """
        return (
            type(self),
            (
                dict(self.items()),
                self.indices,
                self.failures,
                self.size,
                self.model_evaluations,
                self.failed_evaluations,
                self.cache_hits,
            ),
        )


@dataclass(frozen=True)
class ProbabilisticModel:
    """Joint input law, forward model, and quantities of interest.

    ``dataclasses.replace(model, ...)`` gives the new model its own counter
    (starting at zero) linked to the source counter, so the source still
    accounts for every run of the shared simulator.

    Args:
        inputs: Joint law of the named model inputs.
        model: Deterministic named-input/named-output forward map. It may
            also define ``evaluate_batch(list_of_mappings) ->
            list_of_mappings`` for vectorised evaluation.
        quantities: Non-empty distinctly named quantities of interest.
        name: Short study label.
        fixed: Optional deterministic parameters passed unchanged to every
            call. Floats must be finite; other values (strings, integers,
            Booleans, tuples of solver options) are passed as given.
        counter: Evaluation counter; a counter already owned by another
            model becomes the parent of a fresh one.
        on_failure: Failure policy ``"raise"``, ``"skip"``, or ``"record"``.

    References:
        [REF-SMITH-UQ-2024, Chapters 1-4], [REF-SUDRET-2007, Chapter 1].

    """

    inputs: JointInput
    model: ForwardModel
    quantities: tuple[QuantityOfInterest, ...]
    name: str = "model"
    fixed: Mapping[str, Any] = field(default_factory=dict)
    counter: EvaluationCounter = field(
        default_factory=EvaluationCounter, compare=False, repr=False
    )
    on_failure: FailurePolicy = field(default="raise", kw_only=True, compare=False)
    failures: FailureLog = field(init=False, compare=False, repr=False)
    _settings: _EvaluationSettings = field(init=False, compare=False, repr=False)
    _fixed_items: dict[str, Any] = field(init=False, compare=False, repr=False)
    _names: tuple[str, ...] = field(init=False, compare=False, repr=False)

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def __post_init__(self) -> None:
        """Validate the model contract once at construction.

        Raises:
            TypeError: If components have invalid types.
            ValueError: If quantities are empty or repeated, a fixed float is
                not finite, a fixed parameter shadows a random input, or the
                failure policy is unknown.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        if not isinstance(self.inputs, JointInput):
            raise TypeError("inputs must be a JointInput")
        if not callable(self.model):
            raise TypeError("model must be callable")
        quantities = tuple(self.quantities)
        if not quantities:
            raise ValueError("at least one quantity of interest is required")
        for index, quantity in enumerate(quantities):
            if not isinstance(quantity, QuantityOfInterest):
                raise TypeError(f"quantities[{index}] must be a QuantityOfInterest")
        names = tuple([quantity.name for quantity in quantities])
        if len(set(names)) != len(names):
            raise ValueError("quantity names must be distinct")
        if not isinstance(self.fixed, Mapping):
            raise TypeError("fixed must be a mapping")
        fixed: dict[str, Any] = {}
        for key, value in self.fixed.items():
            if not isinstance(key, str) or not key.strip():
                raise TypeError("fixed parameter names must be non-empty strings")
            if isinstance(value, float):
                value = require_finite_real(value, name=f"fixed[{key!r}]")
            fixed[key] = value
        overlap = set(fixed) & set(self.inputs.names)
        if overlap:
            raise ValueError(
                f"fixed parameters shadow random inputs: {sorted(overlap)}"
            )
        policy = require_failure_policy(self.on_failure)
        counter = self.counter
        if not isinstance(counter, EvaluationCounter):
            raise TypeError("counter must be an EvaluationCounter")
        if counter._claimed:
            counter = EvaluationCounter(parent=counter)
        counter._claimed = True
        if isinstance(self.model, Replayed):
            forward = self.model.fitted(self.inputs.names, fixed, names)
            object.__setattr__(self, "model", forward)
        object.__setattr__(self, "quantities", quantities)
        object.__setattr__(self, "_names", names)
        object.__setattr__(self, "fixed", FrozenMapping(fixed))
        object.__setattr__(self, "_fixed_items", fixed)
        object.__setattr__(self, "on_failure", policy)
        object.__setattr__(self, "counter", counter)
        object.__setattr__(self, "failures", FailureLog())
        object.__setattr__(self, "_settings", _EvaluationSettings())

    @property
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def dimension(self) -> int:
        """Return the number of random inputs.

        References:
            [REF-SMITH-UQ-2024, Chapter 3].

        """
        return self.inputs.dimension

    @property
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def quantity_names(self) -> tuple[str, ...]:
        """Return QoI names in declaration order.

        References:
            [REF-SMITH-UQ-2024, Chapter 3].

        """
        return self._names

    @property
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def evaluations(self) -> int:
        """Return completed forward-model calls made through this object.

        Failed attempts and cache hits are not included; see
        :attr:`failed_evaluations` and :attr:`cache_hits`.

        References:
            [REF-SMITH-UQ-2024, Chapter 3].

        """
        return self.counter.count

    @property
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def failed_evaluations(self) -> int:
        """Return failed forward-model attempts made through this object.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        return self.counter.failed

    @property
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def cache_hits(self) -> int:
        """Return requests answered from a cache instead of the simulator.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        return self.counter.cache_hits

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def quantity(self, name: str) -> QuantityOfInterest:
        """Return the declared quantity of interest with a given name.

        Args:
            name: QoI name.

        Returns:
            Matching quantity.

        Raises:
            KeyError: If no quantity has that name.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        for quantity in self.quantities:
            if quantity.name == name:
                return quantity
        raise KeyError(f"unknown quantity of interest {name!r}")

    @contextmanager
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def evaluation_context(
        self,
        *,
        cache: EvaluationCache | None = None,
        executor: Executor | None = None,
        batch: int | None = None,
    ) -> Iterator[ProbabilisticModel]:
        """Install a cache and/or executor for every evaluation in a block.

        Code that only receives the model then reuses cached runs. Sensitivity and
        reliability methods, propagation and surrogate fitting ask for all points
        that they know in advance together, through :meth:`evaluate_all` or
        :meth:`evaluate_many`, so these runs are parallel as well. Points that depend
        on earlier outputs, such as the steps of a Markov chain, stay one after the
        other. Settings are restored on exit; ``None`` keeps the current setting.

        Args:
            cache: Cache consulted by all evaluations. An entry is keyed by the
                exact inputs and by the forward callable of the model, so models with
                different callables never serve each other; a callable
                whose captured state changes between calls is not detected
                (call :meth:`EvaluationCache.clear` after such a change).
            executor: Executor used by :meth:`evaluate_all` and
                :meth:`evaluate_many`.
            batch: Points per job of the executor or per call of the
                ``evaluate_batch`` hook, as in :meth:`evaluate_many`. Cheap models need
                larger jobs than expensive ones.

        Yields:
            This model.

        Raises:
            ValueError: If ``batch`` is not a positive integer.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        settings = self._settings
        previous = (settings.cache, settings.executor, settings.batch)
        size = _checked_batch(batch)
        if cache is not None:
            settings.cache = cache
        if executor is not None:
            settings.executor = executor
        if size is not None:
            settings.batch = size
        try:
            yield self
        finally:
            settings.cache, settings.executor, settings.batch = previous

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def _changed(self, **changes: Any) -> ProbabilisticModel:
        """Return a copy with other fields that runs as this model does.

        ``dataclasses.replace`` returns a model without the cache and the executor of
        :meth:`evaluation_context`. An analysis that changes a model on its way uses
        this method, so that they work in all of its parts.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        changed = replace(self, **changes)
        object.__setattr__(changed, "_settings", self._settings)
        return changed

    @_equation("EQ-AD-REPLAY-001")
    @_equation("EQ-UQ-001")
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def recorded(self, *, warn: bool = True) -> ProbabilisticModel:
        """Return the same model, run from a record of what its function does.

        The function is run once with numbers that write down what happens to them, and
        the compiled module repeats this at many points without Python. Every record is
        compared with the function when it is made and at the 1st, 2nd, 4th, 8th, ...
        use, so the outputs are the same, bit by bit. A comparison of an input that
        comes out in another way makes another record.

        The function may use the arithmetic operators, comparisons, ``float``, ``sum``,
        ``abs``, ``min``, ``max`` and the functions of ``math``, also in other functions
        of yours that it calls by their names. It cannot be recorded if it uses a number
        as an index, as text or in an array of NumPy; it is run as it is then, with a
        warning. A model that reads a file or the time, or draws random numbers, raises
        :class:`~uncertis.numerics.RecordingError` in the end.

        Runs from the record count as evaluations. Without the compiled module the
        function is run as it is.

        Args:
            warn: Whether to warn, once for every reason, when points are run without a
                record.

        Returns:
            A model with its own counter that is linked to this one. Its ``model`` is a
            :class:`RecordedModel` with a :meth:`~RecordedModel.report`.

        Raises:
            TypeError: If the model has an ``evaluate_batch`` of its own.

        Equation:
            [EQ-AD-REPLAY-001], [EQ-UQ-001].

        References:
            [EQ-AD-REPLAY-001], [REF-SMITH-UQ-2024, Chapter 3].

        """
        if isinstance(self.model, Replayed):
            return self
        if callable(getattr(self.model, "evaluate_batch", None)):
            raise TypeError("a model with evaluate_batch cannot be recorded")
        # Most programs never ask for a record and do not load what it needs.
        from uncertis.uq.modeling.recorded_model import RecordedModel

        names = self.quantity_names
        forward = RecordedModel(
            self.model, self.inputs.names, self._fixed_items, names, warn=warn
        )
        return self._changed(model=forward)

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def _parameters(self, x: Sequence[float] | Mapping[str, float]) -> dict[str, Any]:
        """Return the complete, validated parameter mapping of one call.

        A mapping must name every random input exactly once and nothing else:
        missing names, unknown names, and fixed-parameter names are rejected.

        Raises:
            TypeError: If a value is not a real number.
            ValueError: If names do not match or a value is not finite.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        if type(x) is tuple:
            # ``as_mapping`` returns a fresh dict on every call, so the copy
            # ``dict(...)`` made is only needed for another mapping type.
            labelled = self.inputs.as_mapping(x)
            values: dict[str, Any] = (
                labelled if type(labelled) is dict else dict(labelled)
            )
            if self._fixed_items:
                values.update(self._fixed_items)
            return values
        names = self.inputs.names
        if isinstance(x, Mapping):
            given = set(x)
            if given != set(names):
                fixed_hits = sorted(str(k) for k in given if k in self.fixed)
                unknown = sorted(
                    str(k) for k in given if k not in names and k not in self.fixed
                )
                missing = [name for name in names if name not in given]
                problems = []
                if fixed_hits:
                    problems.append(
                        f"{fixed_hits} are fixed parameters and cannot be set per "
                        "evaluation (use dataclasses.replace(model, fixed=...))"
                    )
                if unknown:
                    problems.append(f"unknown input names {unknown}")
                if missing:
                    problems.append(f"missing inputs {missing}")
                raise ValueError(
                    f"evaluate() needs exactly the inputs {list(names)}: "
                    + "; ".join(problems)
                )
            values = {name: require_finite_real(x[name], name=name) for name in names}
        else:
            values = dict(self.inputs.as_mapping(x))
        if self._fixed_items:
            values.update(self._fixed_items)
        return values

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def _log_failure(
        self,
        parameters: Mapping[str, Any],
        error: BaseException,
        index: int | None,
        policy: FailurePolicy,
    ) -> FailedEvaluation:
        """Count one failed attempt and add it to the failure log.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        error_type, message = describe_error(error)
        failure = FailedEvaluation(
            index,
            FrozenMapping({} if policy == "skip" else parameters),
            error_type,
            message,
        )
        self.counter.add_failed(1)
        self.failures.add(failure)
        return failure

    @_equation("EQ-UQ-001")
    @_source("REF-SMITH-UQ-2024", where="Chapters 1-3", relation="background")
    def evaluate(
        self,
        x: Sequence[float] | Mapping[str, float],
        *,
        cache: EvaluationCache | None = None,
    ) -> Mapping[str, float]:
        """Evaluate every QoI at one physical input realization.

        A mapping argument must name exactly the random inputs (missing,
        unknown, and fixed-parameter names raise ``ValueError``). On a
        simulator failure the attempt is counted in
        :attr:`failed_evaluations`; under ``"raise"`` the original exception
        propagates, otherwise :class:`~uncertis.uq.ModelEvaluationError` is
        raised (one call cannot drop its own run).

        Args:
            x: Physical input vector in model order or a name mapping.
            cache: Optional cache (defaults to the one installed by
                :meth:`evaluation_context`).

        Returns:
            Read-only QoI-name mapping.

        Raises:
            ModelEvaluationError: If the run fails under a dropping policy.
            EvaluationBudgetExceeded: If the counter limit is reached.

        Equation:
            [EQ-UQ-001].

        References:
            [REF-SMITH-UQ-2024, Chapters 1-3].

        """
        parameters = self._parameters(x)
        store = cache if cache is not None else self._settings.cache
        key: Hashable | None = None
        if store is not None:
            key = store.key(parameters, self.model)
            hit = store.get(key, self.quantity_names)
            if hit is not None:
                self.counter.add_cache_hits(1)
                return hit
        self.counter.check(1)
        try:
            outputs = self.model(MappingProxyType(parameters))
            selected = select_outputs(outputs, self.quantities)
        except UnfaithfulFunctionError:  # This is not about one point.
            raise
        except Exception as error:
            failure = self._log_failure(parameters, error, None, self.on_failure)
            if self.on_failure == "raise":
                raise
            raise ModelEvaluationError(failure) from error
        self.counter.add(1)
        if store is not None:
            store.put(key, selected)
        return selected

    @_equation("EQ-UQ-001")
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def evaluate_many(
        self,
        points: Iterable[Sequence[float] | Mapping[str, float]],
        *,
        executor: Executor | None = None,
        batch: int | None = None,
        cache: EvaluationCache | None = None,
        on_failure: FailurePolicy | None = None,
    ) -> EvaluationBatch:
        """Evaluate every QoI at many physical input points.

        The whole cost is checked against the counter limit before any run.
        Without an executor, runs happen in input order and the ``"raise"``
        policy stops at the first failure. With an executor, jobs are
        submitted through ``executor.map`` and collected in input order, so
        outputs and counts are identical to sequential evaluation; under
        ``"raise"`` every submitted run is still counted before the first
        failure is re-raised. Process pools need a picklable (module-level)
        forward model.

        If the forward model defines ``evaluate_batch``, it receives lists of
        read-only parameter mappings and must return one output mapping (or
        an exception instance for a failed member) per input; an exception
        raised by ``evaluate_batch`` fails every member of that call.

        With a cache, points already stored and repeated points within the
        batch are not run again; they are counted as cache hits, not as model
        evaluations.

        Args:
            points: Physical input vectors or name mappings.
            executor: Optional :class:`concurrent.futures.Executor` (defaults
                to the one installed by :meth:`evaluation_context`).
            batch: Points per ``evaluate_batch`` call (``None``: all pending
                points in one call); without the hook, points per executor
                job (``None``: one).
            cache: Optional exact-match cache (defaults to the installed one).
            on_failure: Policy for this call (defaults to the model's).

        Returns:
            Read-only mapping from QoI name to kept outputs, with indices,
            failure records, and counts.

        Raises:
            ValueError: If ``batch`` is not a positive integer, a point is
                invalid, or ``evaluate_batch`` returns the wrong number of
                outputs.
            EvaluationBudgetExceeded: If the runs would exceed the limit.

        Equation:
            [EQ-UQ-001].

        References:
            [REF-SMITH-UQ-2024, Chapter 3].

        """
        policy = require_failure_policy(
            self.on_failure if on_failure is None else on_failure
        )
        stop = policy == "raise"
        runs = self._run(points, executor, batch, cache, policy, stop=stop)
        return EvaluationBatch._of(runs)

    @_equation("EQ-UQ-001")
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def evaluate_all(
        self, points: Iterable[Sequence[float] | Mapping[str, float]]
    ) -> EvaluationBatch:
        """Evaluate every QoI at many points, and end with an error if one run fails.

        The outputs, the counts and the error are those of one call of
        :meth:`evaluate` for each point, in their order. The runs may be parallel, a
        batch or answers of a cache, as :meth:`evaluation_context` says. With an
        executor all runs are made and counted before the first failure is raised.

        Args:
            points: Physical input vectors or name mappings.

        Returns:
            Read-only mapping from QoI name to the outputs at all points.

        Raises:
            ModelEvaluationError: If a run fails under a dropping policy.
            EvaluationBudgetExceeded: If the runs would exceed the limit. No run is
                made then.

        Equation:
            [EQ-UQ-001].

        References:
            [REF-SMITH-UQ-2024, Chapter 3].

        """
        return EvaluationBatch._of(self._run(points, stop=True, alone=True))

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def _run(
        self,
        points: Iterable[Sequence[float] | Mapping[str, float]],
        executor: Executor | None = None,
        batch: int | None = None,
        cache: EvaluationCache | None = None,
        policy: FailurePolicy | None = None,
        *,
        stop: bool,
        alone: bool = False,
        runs: Runs | None = None,
    ) -> Runs:
        """Run the model at many points with the settings that are installed.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        settings = self._settings
        return run_points(
            self,
            points,
            executor if executor is not None else settings.executor,
            _checked_batch(batch if batch is not None else settings.batch),
            cache if cache is not None else settings.cache,
            self.on_failure if policy is None else policy,
            Runs() if runs is None else runs,
            stop=stop,
            alone=alone,
        )

    @_equation("EQ-UQ-001")
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def scalar_function(self, quantity: str) -> ModelFunction:
        """Return ``x -> g_q(x)`` on physical input vectors.

        Args:
            quantity: QoI name.

        Returns:
            Function of a point that counts evaluations through this model. Its
            method ``many`` takes all points together.

        Raises:
            KeyError: If the quantity is unknown.

        Equation:
            [EQ-UQ-001].

        References:
            [REF-SMITH-UQ-2024, Chapter 3].

        """
        self.quantity(quantity)
        return ModelFunction(self, quantity, "physical")

    @_equation("EQ-MOD-NATAF-001")
    @_equation("EQ-UQ-001")
    @_source("REF-MELCHERS-BECK-2018", where="Chapter 5", relation="background")
    def standard_space_function(self, quantity: str) -> ModelFunction:
        """Return ``u -> g_q(T^-1(u))`` on independent standard normals.

        Args:
            quantity: QoI name.

        Returns:
            Function used by FORM, SORM, and subset simulation. Its method ``many``
            takes all points together.

        Equation:
            [EQ-UQ-001], [EQ-MOD-NATAF-001].

        References:
            [REF-MELCHERS-BECK-2018, Chapter 5].

        """
        self.quantity(quantity)
        return ModelFunction(self, quantity, "standard")

    @_equation("EQ-SAMP-INV-001")
    @_equation("EQ-UQ-001")
    @_source(
        "REF-SALTELLI-2010",
        where="Section 2, Eq. (5)",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def unit_function(self, quantity: str) -> ModelFunction:
        """Return ``p -> g_q(F^-1(p))`` on the unit hypercube.

        Args:
            quantity: QoI name.

        Returns:
            Function on ``(0, 1)^d`` used by pick-freeze Sobol designs. Its method
            ``many`` takes all points together.

        Equation:
            [EQ-UQ-001], [EQ-SAMP-INV-001].

        References:
            [REF-SALTELLI-2010, Section 2, Eq. (5)].

        """
        self.quantity(quantity)
        return ModelFunction(self, quantity, "unit")

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def nominal(self) -> Vector:
        """Return the vector of marginal means.

        References:
            [REF-SMITH-UQ-2024, Chapter 3].

        """
        return self.inputs.means()


Space = Literal["physical", "standard", "unit"]


class ModelFunction:
    """One quantity of interest of a model as a function of a point.

    :meth:`ProbabilisticModel.scalar_function` and its relatives return such functions.
    A method that needs the values at several points calls :meth:`many`, so that they
    can be computed in parallel, as a batch or from a record.

    Attributes:
        model: The model, which counts all runs.
        quantity: Name of the quantity of interest.
        space: Where the points come from: ``"physical"`` inputs, ``"standard"``
            normal coordinates, or the ``"unit"`` hypercube.

    References:
        [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

    """

    __slots__ = ("model", "quantity", "space")

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def __init__(self, model: ProbabilisticModel, quantity: str, space: Space) -> None:
        """Bind a model, one of its quantities and a space.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        self.model = model
        self.quantity = quantity
        self.space: Space = space

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def __repr__(self) -> str:
        """Return the names of the model and the quantity.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        name = self.model.name
        return f"ModelFunction({name!r}, {self.quantity!r}, {self.space!r})"

    @_equation("EQ-MOD-NATAF-001")
    @_equation("EQ-SAMP-INV-001")
    @_equation("EQ-UQ-001")
    @_source("REF-MELCHERS-BECK-2018", where="Chapter 5", relation="background")
    @_source("REF-SALTELLI-2010", where=None, relation="background")
    def __call__(self, point: Sequence[float]) -> float:
        """Return the quantity at one point.

        References:
            [EQ-UQ-001], [EQ-MOD-NATAF-001], [EQ-SAMP-INV-001],
            [REF-MELCHERS-BECK-2018, Chapter 5], [REF-SALTELLI-2010].

        """
        if self.space == "unit":
            x = self.model.inputs.from_unit(point)
        elif self.space == "standard":
            x = self.model.inputs.from_standard_normal(point)
        else:
            x = as_vector(point, name="x")
        return self.model.evaluate(x)[self.quantity]

    @_equation("EQ-MOD-NATAF-001")
    @_equation("EQ-SAMP-INV-001")
    @_equation("EQ-UQ-001")
    @_source("REF-MELCHERS-BECK-2018", where="Chapter 5", relation="background")
    @_source("REF-SALTELLI-2010", where=None, relation="background")
    def many(self, points: Iterable[Sequence[float]]) -> tuple[float, ...]:
        """Return the quantity at many points, in their order.

        Args:
            points: The points.

        Returns:
            What single calls would return. All runs are made together, as
            :meth:`ProbabilisticModel.evaluate_all` does it.

        Equation:
            [EQ-UQ-001], [EQ-MOD-NATAF-001], [EQ-SAMP-INV-001].

        References:
            [REF-MELCHERS-BECK-2018, Chapter 5], [REF-SALTELLI-2010].

        """
        runs = self.model._run(self._rows(points), stop=True, alone=True)
        return runs.columns[self.quantity]

    @_equation("EQ-UQ-001")
    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def outcomes(self, points: Iterable[Sequence[float]]) -> list[float | Exception]:
        """Return the quantity or the error at many points.

        Every point is run once, also behind a failure. The error is the one that a
        single call would raise.

        Args:
            points: The points.

        Returns:
            A float or an exception for each point.

        References:
            [EQ-UQ-001], [REF-SMITH-UQ-2024, Chapter 3].

        """
        asked = tuple(points)
        try:
            rows = self._rows(asked)
        except Exception:
            return [self._outcome(point) for point in asked]
        runs = self.model._run(rows, stop=False, alone=True)
        return runs.outcomes(self.quantity)

    @_source("REF-SMITH-UQ-2024", where="Chapter 3", relation="background")
    def _outcome(self, point: Sequence[float]) -> float | Exception:
        """Return the quantity or the error at one point.

        References:
            [REF-SMITH-UQ-2024, Chapter 3]. No equation is evaluated.

        """
        try:
            return self(point)
        except UnfaithfulFunctionError:
            raise
        except Exception as error:
            return error

    @_equation("EQ-MOD-NATAF-001")
    @_equation("EQ-SAMP-INV-001")
    @_source("REF-MELCHERS-BECK-2018", where="Chapter 5", relation="background")
    def _rows(self, points: Iterable[Sequence[float]]) -> tuple[Vector, ...]:
        """Return the physical inputs that belong to points of the space.

        References:
            [EQ-MOD-NATAF-001], [EQ-SAMP-INV-001], [REF-MELCHERS-BECK-2018, Chapter 5].

        """
        inputs = self.model.inputs
        if self.space == "unit":
            return inputs.from_unit_many(points)
        if self.space == "standard":
            return inputs.from_standard_normal_many(points)
        return tuple([as_vector(point, name="x") for point in points])
