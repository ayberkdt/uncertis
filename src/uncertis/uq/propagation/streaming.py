"""Monte Carlo studies whose points nobody keeps (ADR-0722).

:func:`~uncertis.uq.propagation.propagate` keeps every point and every output, 770 bytes
for a point of a model with six inputs and three outputs. :func:`propagate_streaming`
keeps sums and counts: the exact sum of an output and of its squares, how many outputs
lie in each bin and how many above given thresholds. The memory does not depend on the
number of points.

All of these are integers. So a study can be cut into parts for threads, processes or
several computers, and the parts can be put together in any order. The result has the
same bits as that of one long run.

Main entry points:
    ``propagate_streaming``: run a model at many random points.
    ``StreamedPropagation``: the result; it can be merged, saved and extended.
    ``StreamedOutput``: mean, variance, quantiles and probabilities of one output.

Assumptions:
    Independent draws from the joint law of the inputs; the model is deterministic. Runs
    that fail and are dropped are assumed unrelated to the outputs.

Common pitfalls:
    - A model that is not recorded takes a microsecond and more for every point in
      Python. ``model.recorded()`` lets the compiled module run the whole study.
    - A block of 100,000 points is one job. For a model that takes a second, give the
      executor to ``propagate`` instead, or choose a smaller ``block_size``. The points
      depend on it.
    - Bounds of quantiles are as wide as a bin. Name the thresholds that matter.
    - Sines and exponentials of two computers can differ in the last digit, and then the
      outputs of a model do as well. Only the way in which parts are put together is
      free of this.

Experimental (unreleased; ADR-0722).

References:
    [EQ-MC-MEAN-001], [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001], [EQ-RNG-BLOCK-001],
    [REF-OWEN-2013, Chapter 2].

"""

from __future__ import annotations

import os
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Executor, Future, wait
from dataclasses import dataclass, replace
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, derive_seed, resolve_stream
from uncertis.core._checks import integer_at_least
from uncertis.core._draws import uniform_rows
from uncertis.core.validation import require_finite_real
from uncertis.stats.descriptive import BinnedCounts, ExactMoments
from uncertis.stats.descriptive._kept import kept_of
from uncertis.uq import FailedEvaluation, FailurePolicy, FrozenMapping
from uncertis.uq.modeling import EvaluationCounter, ProbabilisticModel
from uncertis.uq.modeling._runs import Replayed, Runs
from uncertis.uq.propagation.streamed_study import (
    StreamedOutput,
    StreamedPropagation,
    first_failures,
)
from uncertis.uq.verification.evaluation import require_failure_policy

__all__ = ["propagate_streaming"]

#: Points of one job, and of one stream of random numbers.
BLOCK_SIZE: Final = 100_000
#: Points that are drawn and run together in Python.
_TOGETHER: Final = 4096


# -- Blocks ----------------------------------------------------------------------------


class _Part:
    """What came out of one block, or out of several of them.

    Attributes:
        outputs: What is kept of each output.
        completed: Number of completed runs.
        failures: The first failed runs.
        types: Number of failed runs for each type of error.
        error: What ended the block, if failed runs are not left out.

    References:
        [REF-OWEN-2013, Chapter 2]. No equation is evaluated.

    """

    __slots__ = ("completed", "error", "failures", "outputs", "types")

    @_source("REF-OWEN-2013", where="Chapter 2", relation="background")
    def __init__(self, outputs: Sequence[StreamedOutput]) -> None:
        """Start without points.

        References:
            [REF-OWEN-2013, Chapter 2]. No equation is evaluated.

        """
        self.outputs = [output._empty() for output in outputs]
        self.completed = 0
        self.failures: tuple[FailedEvaluation, ...] = ()
        self.types: Counter[str] = Counter()
        self.error: Exception | None = None

    @_equation("EQ-STAT-BINS-001")
    @_equation("EQ-STAT-EXACT-001")
    def absorb(self, other: _Part, counter: EvaluationCounter) -> None:
        """Add everything that another part holds, and count its runs.

        References:
            [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001].

        """
        for one, two in zip(self.outputs, other.outputs, strict=True):
            one._absorb(two)
        self.completed += other.completed
        self.failures = first_failures((*self.failures, *other.failures))
        self.types += other.types
        counter.add(other.completed)
        counter.add_failed(sum(other.types.values()))


@dataclass(frozen=True, slots=True)
class _Blocks:
    """The job that runs one block; it can be sent to another process.

    Attributes:
        model: The model with the policy for failed runs.
        seed: Seed of the stream that all blocks share.
        size: Points of a full block.
        empty: An output of each kind without values.

    References:
        [EQ-RNG-BLOCK-001], [EQ-UQ-001].

    """

    model: ProbabilisticModel
    seed: int
    size: int
    empty: tuple[StreamedOutput, ...]

    @_equation("EQ-MC-MEAN-001")
    @_equation("EQ-RNG-BLOCK-001")
    @_equation("EQ-UQ-001")
    def __call__(self, index: int, count: int) -> _Part:
        """Run the first ``count`` points of a block.

        The compiled module runs the record of the model as long as it can. Where it
        ends, some points are run in Python. The random numbers are the same in both.

        References:
            [EQ-RNG-BLOCK-001], [EQ-UQ-001], [EQ-MC-MEAN-001].

        """
        part = _Part(self.empty)
        model = replace(self.model, counter=EvaluationCounter())
        stream = RandomStream(derive_seed(self.seed, "block", index))
        generator = stream.generator()
        limits = [output.thresholds for output in self.empty]
        digits = self.empty[0].bins.digits
        done, some = 0, 1
        while done < count and part.error is None:
            found = None
            if isinstance(model.model, Replayed):
                found = model.model.survey(
                    *(model.inputs, generator, model._fixed_items),
                    *(count - done, limits, digits),
                )
            if found is None:
                some = _TOGETHER
            else:
                ended, kept = found
                if ended:
                    part.completed += ended
                    for output, item in zip(part.outputs, kept, strict=True):
                        output._add(ended, item)
                done += ended
                # If the record ends often, more points are run in Python each time.
                some = 1 if ended > 500 else min(2 * some, _TOGETHER)
            some = min(some, count - done)
            if some:
                rows = uniform_rows(generator, some, model.dimension)
                self._in_python(model, rows, index * self.size + done, part)
                done += some
        return part

    @_equation("EQ-UQ-001")
    def _in_python(
        self,
        model: ProbabilisticModel,
        rows: tuple[tuple[float, ...], ...],
        first: int,
        part: _Part,
    ) -> None:
        """Run the points that belong to rows of random numbers.

        Args:
            model: The model.
            rows: Random numbers.
            first: Number of the first point in the study.
            part: Gets what is kept, and the error that ends the block.

        References:
            [EQ-UQ-001].

        """
        runs = Runs()
        stop = model.on_failure == "raise"
        try:
            model._run(model.inputs.from_unit_many(rows), stop=stop, runs=runs)
        except Exception as error:
            if not any(error is one for one in runs.errors.values()):
                raise  # Something else than a failed run
            part.error = error
        for output in part.outputs:
            values = runs.columns[output.name]
            if values:
                digits = output.bins.digits
                output._add(len(values), kept_of(values, output.thresholds, digits))
        part.completed += runs.completed
        failures = [
            replace(failure, index=first + place)
            for place, failure in sorted(runs.failures.items())
        ]
        part.types.update([failure.error_type for failure in failures])
        part.failures = first_failures((*part.failures, *failures))


@_equation("EQ-RNG-BLOCK-001")
def _run_all(
    blocks: _Blocks,
    jobs: Iterable[tuple[int, int]],
    executor: Executor | None,
    total: _Part,
    counter: EvaluationCounter,
) -> Exception | None:
    """Run all blocks, and add up what is ready.

    Args:
        blocks: The job.
        jobs: Number and size of every block, in ascending order.
        executor: Executor, or ``None`` for this thread.
        total: Gets the parts of all blocks.
        counter: Counts the runs of every block when it is ready.

    Returns:
        What ended the study if failed runs are not left out: the error of the first
        block that has one, whatever the order in which the blocks were ready.

    References:
        [EQ-RNG-BLOCK-001].

    """
    if executor is None:
        for index, count in jobs:
            part = blocks(index, count)
            total.absorb(part, counter)
            if part.error is not None:
                return part.error
        return None
    waiting = iter(jobs)
    room = 2 * (getattr(executor, "_max_workers", None) or os.cpu_count() or 1)
    running: dict[Future[_Part], int] = {}
    failed: tuple[int, Exception] | None = None
    try:
        while True:
            while failed is None and len(running) < room:
                job = next(waiting, None)
                if job is None:
                    break
                running[executor.submit(blocks, *job)] = job[0]
            if not running:
                return None if failed is None else failed[1]
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                index, part = running.pop(future), future.result()
                total.absorb(part, counter)
                if part.error is not None and (failed is None or index < failed[0]):
                    failed = index, part.error
            if failed is not None:  # Blocks behind the failed one are not needed.
                for future in [f for f, index in running.items() if index > failed[0]]:
                    if future.cancel():
                        del running[future]
    finally:
        for future in running:
            future.cancel()


@_source("REF-UNCERTIS-VALIDATION", where=None, relation="background")
def _checked_thresholds(
    model: ProbabilisticModel, given: Mapping[str, Iterable[float]] | None
) -> dict[str, tuple[float, ...]]:
    """Return the thresholds of every output.

    Raises:
        TypeError: If they are no mapping or a threshold is not a real number.
        ValueError: If an output is unknown, or a threshold is not finite or repeated.

    References:
        [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    names = model.quantity_names
    asked = {} if given is None else given
    if not isinstance(asked, Mapping):
        raise TypeError("thresholds must be a mapping from outputs to numbers")
    if unknown := [name for name in asked if name not in names]:
        raise ValueError(f"unknown outputs {unknown} in thresholds")
    found = {}
    for name in names:
        limits = [
            require_finite_real(v, name=f"thresholds[{name!r}]")
            for v in asked.get(name, ())
        ]
        if len(set(limits)) < len(limits):
            raise ValueError(f"the thresholds of {name!r} must be different")
        found[name] = tuple(limits)
    return found


@_equation("EQ-MC-MEAN-001")
@_equation("EQ-RNG-BLOCK-001")
@_equation("EQ-SAMP-INV-001")
@_equation("EQ-STAT-BINS-001")
@_equation("EQ-STAT-EXACT-001")
@_equation("EQ-UQ-001")
@_source("REF-OWEN-2013", where="Chapter 2", relation="background")
@_source("REF-SMITH-UQ-2024", where="Chapters 3-4", relation="background")
@_scientific_method(
    "uncertis.propagate_streaming", operation="uq.propagation.streamed_study"
)
def propagate_streaming(
    model: ProbabilisticModel,
    samples: int,
    *,
    seed: int | RandomStream,
    thresholds: Mapping[str, Iterable[float]] | None = None,
    digits: int = 10,
    first: int = 0,
    block_size: int = BLOCK_SIZE,
    executor: Executor | None = None,
    on_failure: FailurePolicy | None = None,
) -> StreamedPropagation:
    """Propagate random points through a model without keeping them.

    The points have numbers. They are drawn in blocks, each from its own stream of
    random numbers, which depends on the seed and on the number of the block. So a study
    with ``first=10**8`` goes on where one with ``samples=10**8`` ended, also on another
    computer, and :meth:`StreamedPropagation.merge` puts both together.

    Args:
        model: Probabilistic model. With ``model.recorded()`` and laws of this library
            the compiled module runs whole blocks, without the lock of the interpreter.
        samples: Number of points of this call.
        seed: Integer seed or stream.
        thresholds: For outputs the numbers above which their values are counted, for
            exact counts and the interval of Wilson.
        digits: Binary digits of the bins for quantiles, 1 to 20; see
            :class:`~uncertis.stats.descriptive.BinnedCounts`.
        first: Number of points of the calls before, a multiple of ``block_size``.
        block_size: Points of a block. The points depend on it.
        executor: Optional :class:`concurrent.futures.Executor`. A block is a job of it.
            The result does not depend on the executor or on the number of its workers.
            For processes the model has to be picklable.
        on_failure: Policy for failed runs (defaults to the model's). Under ``"skip"``
            and ``"record"`` they are left out and counted, and the first ten are kept.

    Returns:
        What is kept of every output.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If a number is out of its range, an output is unknown, or no run
            succeeds.
        EvaluationBudgetExceeded: If the runs would exceed the limit of the counter.

    Equation:
        [EQ-UQ-001], [EQ-MC-MEAN-001], [EQ-SAMP-INV-001], [EQ-RNG-BLOCK-001],
        [EQ-STAT-EXACT-001], [EQ-STAT-BINS-001].

    References:
        [REF-OWEN-2013, Chapter 2], [REF-SMITH-UQ-2024, Chapters 3-4].

    """
    count = integer_at_least(samples, "samples")
    size = integer_at_least(block_size, "block_size")
    start = integer_at_least(first, "first", 0)
    if start % size:
        raise ValueError("first must be a multiple of block_size")
    if seed is None:
        raise TypeError("seed must be an integer or a stream")
    policy = require_failure_policy(
        model.on_failure if on_failure is None else on_failure
    )
    limits = _checked_thresholds(model, thresholds)
    root = resolve_stream(seed).child("propagation", "streaming").seed
    bins = BinnedCounts(digits=digits)
    empty = tuple(
        [
            StreamedOutput(name, ExactMoments(), bins, some, (0,) * len(some))
            for name, some in limits.items()
        ]
    )
    model.counter.check(count)
    alone = replace(model, counter=EvaluationCounter(), on_failure=policy)
    total, stop = _Part(empty), start + count
    jobs = (
        (index, min(size, stop - index * size))
        for index in range(start // size, -(-stop // size))
    )
    blocks = _Blocks(alone, root, size, empty)
    error = _run_all(blocks, jobs, executor, total, model.counter)
    for failure in total.failures:
        model.failures.add(failure)
    if error is not None:
        raise error
    failed = count - total.completed
    if not total.completed:
        raise ValueError(f"none of the {count} model runs succeeded")
    if failed:
        warnings.warn(
            f"{failed} of {count} model runs failed ({100.0 * failed / count:.3g}%) "
            "and were dropped; estimates are conditional on success and biased unless "
            "failures are unrelated to the output",
            UserWarning,
            stacklevel=2,
        )
    return StreamedPropagation(
        model_name=model.name,
        seed=root,
        block_size=size,
        points=((start, stop),),
        outputs=FrozenMapping({output.name: output for output in total.outputs}),
        failed_evaluations=failed,
        failures=total.failures,
        failure_types=FrozenMapping(dict(sorted(total.types.items()))),
    )
