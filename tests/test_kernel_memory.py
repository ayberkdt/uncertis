"""Compiled kernels when memory runs out, and what they keep afterwards (ADR-0701).

``_testcapi.set_nomemory`` lets chosen allocations fail. It belongs to the test modules
of CPython, which some distributions leave out; the tests are skipped without it.
"""

from __future__ import annotations

import gc
import importlib
import random
import sys
import sysconfig
import unittest
from collections.abc import Callable, Iterator
from contextlib import suppress
from functools import partial
from typing import Any

import test_kernel_programs
from chain_helpers import without_python
from test_kernels import ARGUMENTS, MODULE, bits, made, needs_kernels, wrong

from uncertis.core import kernels
from uncertis.core.kernels import use_kernels
from uncertis.numerics import admath
from uncertis.numerics.autodiff import _straight, recording, recurrences
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.autodiff.recording import recorded
from uncertis.numerics.ode.taylor_series import TaylorFlow
from uncertis.numerics.transforms import RealTransformPlan, plan_fft, plan_rfft
from uncertis.numerics.verified import Interval, compiled_enclosure
from uncertis.numerics.verified import compiled as boxes
from uncertis.stats.distributions import Gamma, Normal
from uncertis.uq.modeling import JointInput, RandomInput

FAIL: Any = None
# Without the global lock Python 3.14 has an error of its own here. ``PyList_New`` takes
# a list whose numbers got no memory apart with the address that was there before.
if sys.version_info >= (3, 15) or not sysconfig.get_config_var("Py_GIL_DISABLED"):
    with suppress(ImportError):
        FAIL = importlib.import_module("_testcapi")

Call = Callable[[], Any]


def counts(calls: list[tuple[Any, ...]]) -> list[int]:
    """Return the numbers of references to the arguments that belong to one call."""
    own = (list, tuple, float, Interval)
    return [sys.getrefcount(v) for a in calls for v in a if type(v) in own]


def loses_memory(work: Call, times: int) -> bool:
    """Return whether every repetition of some work leaves a block of memory behind.

    Python keeps some memory itself, but not every time: one period without a loss is
    enough. A collection gives back the freed tuples of 20 elements that Python 3.11 and
    3.12 collect and do not use again.
    """
    for _ in range(6):
        gc.collect()
        before = sys.getallocatedblocks()
        for _ in range(times):
            work()
        gc.collect()
        if sys.getallocatedblocks() - before < times:
            return False
    return True


def names() -> list[str]:
    """Return the names of the kernels that have a maker of arguments."""
    return sorted(set(MODULE.kernel_names()) & set(ARGUMENTS))


def failing(call: Call, start: int, stop: int) -> Any:
    """Call while the allocations from ``start`` to ``stop`` fail, or all from there."""
    FAIL.set_nomemory(start, stop)
    try:
        return call()
    except MemoryError as error:
        return type(error)
    finally:
        FAIL.remove_mem_hooks()


def functions_of_python(call: Call) -> list[str]:
    """Return the names of the functions of Python that run within a call."""
    seen: list[str] = []

    def note(frame: Any, event: str, _: Any) -> None:
        """Write down the start of a function."""
        if event == "call":
            seen.append(frame.f_code.co_name)

    sys.setprofile(note)
    try:
        call()
    finally:
        sys.setprofile(None)
    return seen


class Recorder:
    """The compiled module; it writes down how loops are made."""

    def __init__(self) -> None:
        """Start without a loop."""
        self.seen: list[tuple[Any, dict[str, Any]]] = []

    def __getattr__(self, name: str) -> Any:
        """Return an attribute of the module, or a maker that is watched."""
        value = getattr(MODULE, name)
        if name not in ("Program", "Series", "Boxes", "Record", "Paths"):
            return value

        def make(**known: Any) -> Any:
            self.seen.append((value, known))
            return value(**known)

        return make


def entered(paths: Any, arguments: tuple[Any, ...], outputs: int) -> list[Any]:
    """Return the position at which ``enter`` ends, and what it appended."""
    columns: tuple[list[float], ...] = tuple([[] for _ in range(outputs)])
    return [paths.enter(*arguments, columns), *columns]


def steps_of_recorded_functions(ready: Call) -> Iterator[tuple[str, Call, Call]]:
    """Yield records, a function inside of another one, and the loops over steps."""

    def drag(u: Any, v: Any) -> Any:
        return admath.hypot(u, v) * 0.1 + admath.fsum([u, v, 0.5, u * v, 1.0, v])

    recorder = Recorder()
    before = recording.compiled_module
    recording.compiled_module = lambda part: recorder
    try:
        inner = recorded(drag, (None, None))
        fall = recorded(
            lambda t, y: (y[1], -9.81 - inner(y[0], y[1]) * y[1]), (None, 2)
        )
        height = recorded(lambda t, y: y[0] + admath.lgamma(3.0 + t), (None, 2))
        alone = recorded(lambda x: (x[0] % x[1], sum(x, 0.5)) if x[0] < x[1] else (), 3)
        for _ in range(3):
            fall(0.0, (10.0, 1.0))
            height(0.0, (10.0, 1.0))
            alone((0.5, 1.5, 0.25))
    finally:
        recording.compiled_module = before
    for kind, known in recorder.seen:
        make = lambda kind=kind, known=known: type(kind(**known)).__name__  # noqa: E731
        size = known.get("inputs", 0)
        name = f"{kind.__name__}/{size}"
        if kind is MODULE.Record:
            paths = MODULE.Paths(
                shape=(size,),
                outputs=len(known["outputs"]),
                scalar=False,
                reference=None,
            )
            paths.add(kind(**known))
            point = (0.5, 1.5, 0.25)[:size]
            yield name, make, lambda paths=paths, point=point: paths.run(point)
            many = ([point] * 5, (), 0, 5)
            yield f"{name}/many", ready, lambda p=paths, a=many: p.many(*a)
            around = (point, (0.125,) * size)
            yield f"{name}/central", ready, lambda p=paths, a=around: p.central(*a)
            some = ([point[:-1]] * 5, point[-1:], 1, 5)
            into = partial(entered, paths, some, len(known["outputs"]))
            yield f"{name}/enter", ready, into
        else:
            yield name, make, ready
    laws = JointInput(
        (RandomInput("a", Gamma(2.0, 3.0)), RandomInput("b", Normal(1.0, 2.0))),
        ((1.0, 0.5), (0.5, 1.0)),
    )._for_points()
    study = (random.Random(1).getstate(), *laws, (0.25,), 40, ((0.5,), ()), 3)
    paths = alone.compiled
    paths.check_at = 10**9
    yield "survey", ready, lambda: paths.survey(*study)
    rates, event = fall.compiled, height.compiled
    start, places = (10.0, 1.0), [(0.05, 0.5, 0.0125, 0.5, -0.0125)]
    # The arguments are put together before: Python itself loses memory there.
    steps = (rates, 2, 0.0, 0, 0.0, start, 0.1, 9)
    yield "fixed_steps", ready, lambda: MODULE.fixed_steps(*steps)
    event_loop = (rates, event, 2, 0.0, 0, 0.0, start, (1.0, -9.0), 10.0, 0.1)
    event_loop += (90, places, 0.13, True)
    yield "steps_to_event", ready, lambda: MODULE.steps_to_event(*event_loop)


def loops() -> Iterator[tuple[str, Call, Call]]:
    """Yield the constructors and the calls of loops as the library makes them."""
    recorder = Recorder()
    places: tuple[Any, ...] = (_straight, recurrences, boxes)
    programs = [
        trace_program(
            lambda x: (admath.exp(x[0]) * x[1] + 0.5, admath.erf(x[0]) / x[1], x[1]), 3
        ),
        test_kernel_programs.long_program(40),
    ]
    before = [place.compiled_module for place in places]
    try:
        for place in places:
            place.compiled_module = lambda part: recorder
        for program in programs:
            enclosure = compiled_enclosure(program)
            for _ in range(12):
                program.evaluate([0.5, 1.25, 0.75])
                enclosure([Interval(v, v + 1e-9) for v in (0.5, 1.25, 0.75)])
        for field, dimension, states in test_kernel_programs.Series.CASES[:3]:
            recorded = trace_program(field, dimension)
            recurrences.SolutionSeries(recorded, states=states).expand(
                [0.5] * dimension, 3
            )
    finally:
        for place, function in zip(places, before, strict=True):
            place.compiled_module = function
    for kind, known in recorder.seen:
        run = kind(**known)
        size = len(known["inputs"])
        if kind is MODULE.Series:
            arguments = [0.5] * size
            call = lambda run=run, a=arguments: run.expand(a, 9)  # noqa: E731
        elif kind is MODULE.Program:
            call = lambda run=run, a=(0.5,) * size: run(a)  # noqa: E731
        else:
            pairs = [(0.5, 0.5 + 1e-9)] * size
            call = lambda run=run, a=pairs: run(a)  # noqa: E731
        make = lambda kind=kind, known=known: type(kind(**known)).__name__  # noqa: E731
        yield kind.__name__, make, call
    flow = TaylorFlow(lambda t, x: [x[1], -admath.sin(x[0]) + 0.1 * t], 2)
    series, more = flow._plain.compiled, (((),), 0.0, 1.5, 2, 0, 12, 1e-12, 100)
    start, starts = [0.1, 0.2], [[0.1 * k, 0.2] for k in range(6)]
    ready: Call = partial(list, "what was made above")
    yield "flow", ready, lambda: series.flow(start, *more, False)
    yield "flow/dense", ready, lambda: series.flow(start, *more, True)
    if not kernels._layer.different:  # or else a sine can fail for one start alone
        yield "flows", ready, lambda: series.flows(starts, *more)
    yield from steps_of_recorded_functions(ready)
    for n, method in ((60, "mixed_radix"), (11, "bluestein"), (7, "direct")):
        for plan in (plan_fft(n, method=method), plan_rfft(n, method=method)):
            data = [0.1 * k for k in range(n)]
            kernel: Any = plan._kernel
            name = f"{type(kernel).__name__}/{method}"
            make = lambda k=kernel: type(k._compiled(MODULE)).__name__  # noqa: E731
            if isinstance(plan, RealTransformPlan):
                call = lambda p=plan, d=data: p.rfft(d, norm="ortho")  # noqa: E731
                yield name, make, call
                bins = plan.rfft(data)
                call = lambda p=plan, d=bins: p.irfft(d)  # noqa: E731
            else:
                call = lambda p=plan, d=data: p.fft(d)  # noqa: E731
            yield name, make, call


@needs_kernels
@unittest.skipIf(FAIL is None, "this Python has no _testcapi that can be used")
class MemoryRunsOut(unittest.TestCase):
    """Every allocation fails once, and all allocations from every place on."""

    def setUp(self) -> None:
        """Run the kernels alone, and leave the objects of the session in peace.

        In the checked mode the Python functions run as well. Python 3.11 itself loses
        memory in some places when a request fails in a function without any kernel. If
        all later requests fail too, it can stay in such a function for good, and Python
        3.12.3 can end with a fault. So the chains get densities in compiled code.
        """
        self.enterContext(use_kernels("on"))
        gc.collect()
        gc.freeze()
        self.addCleanup(gc.unfreeze)

    def places(self, call: Call) -> list[tuple[int, int]]:
        """Check all outcomes and return the places at which an allocation fails."""
        expected = bits(call())
        found: list[tuple[int, int]] = []
        for start in range(10_000):
            gc.collect()  # This empties the lists of objects for another use.
            value = failing(call, start, 0)
            if value is not MemoryError and bits(value) == expected:
                break
            self.assertIn(value, (MemoryError, None, NotImplemented))
            found.append((start, 0))
            gc.collect()
            value = failing(call, start, start + 1)
            if value not in (MemoryError, None, NotImplemented):
                self.assertEqual(bits(value), expected)
            found.append((start, start + 1))
        self.assertEqual(bits(call()), expected)
        return found

    def nothing_is_lost(self, call: Call, places: list[tuple[int, int]]) -> None:
        """Fail at all places many times; the number of blocks in use may not grow."""

        def everywhere() -> None:
            """Fail at every place once."""
            for start, stop in places:
                failing(call, start, stop)

        self.assertFalse(loses_memory(everywhere, 20))

    def test_every_kernel(self) -> None:
        """The result is right, or the error says that memory is missing."""
        total = 0
        for name in names():
            for seed in range(20):
                arguments = without_python(made(ARGUMENTS[name], seed))
                call = partial(MODULE.attempt, name, *arguments)
                if call() is not NotImplemented:
                    break
            with self.subTest(kernel=name):
                self.assertEqual(functions_of_python(call), [])
                places = self.places(call)  # None for a kernel that says yes or no.
                self.nothing_is_lost(call, places)
                total += len(places)
        self.assertGreater(total, 500)

    def test_loops(self) -> None:
        """The same for recorded programs, enclosures and Taylor series."""
        seen = set()
        for name, make, call in loops():
            seen.add(name)
            for what in (make, call):
                with self.subTest(loop=name, constructor=what is make):
                    places = self.places(what)
                    self.assertGreater(len(places), 0)
                    self.nothing_is_lost(what, places)
        self.assertLess(
            {"Program", "Series", "Boxes", "BluesteinKernel/bluestein"}, seen
        )


@needs_kernels
class NothingIsKept(unittest.TestCase):
    """Calls that end well and calls that step aside."""

    def setUp(self) -> None:
        """Run the kernels, whatever the environment says."""
        self.enterContext(use_kernels("on"))

    def test_blocks_and_references(self) -> None:
        """The numbers of blocks and of references do not grow with every call.

        A density of Python may keep a number of its last call, so a count may differ.
        """
        for name in names():
            for maker in (made, wrong):
                calls = [maker(ARGUMENTS[name], seed) for seed in range(12)]

                def work(
                    name: str = name, calls: list[tuple[Any, ...]] = calls
                ) -> None:
                    """Call the kernel with all arguments."""
                    for arguments in calls:
                        with suppress(ArithmeticError, TypeError, ValueError):
                            MODULE.attempt(name, *arguments)

                work()
                before = counts(calls)
                with self.subTest(kernel=name, arguments=maker.__name__):
                    self.assertFalse(loses_memory(work, 60))
                    pairs = zip(before, counts(calls), strict=True)
                    self.assertLess(max((abs(b - a) for a, b in pairs), default=0), 60)

    def test_loops(self) -> None:
        """The same for the loops and their constructors."""
        for name, make, call in loops():
            for what in (make, call):
                with self.subTest(loop=name, constructor=what is make):
                    self.assertFalse(loses_memory(what, 100))


if __name__ == "__main__":
    unittest.main()
