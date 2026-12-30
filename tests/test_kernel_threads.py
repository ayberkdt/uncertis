"""Compiled kernels while other threads work with the same objects (ADR-0717).

With the global lock of the interpreter a kernel reads its arguments in one go. Without
it (free-threaded Python, 3.13t and later) another thread may empty a list, fill it
again or replace a row while a kernel reads it. Each result has to belong to one state
of a list. The tests also run with the lock, where they are easy to pass.
"""

from __future__ import annotations

import itertools
import math
import random
import sys
import sysconfig
import threading
import time
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from fractions import Fraction
from typing import Any

from test_kernel_programs import same
from test_kernels import (
    ARGUMENTS,
    MODULE,
    bits,
    load_users,
    made,
    needs_kernels,
    outcome,
)

from uncertis.core.kernels import kernel_report, use_kernels
from uncertis.numerics.autodiff._straight import compiled_program
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.autodiff.recording import recorded
from uncertis.numerics.autodiff.recurrences import SolutionSeries
from uncertis.numerics.linalg import dense
from uncertis.numerics.transforms._kernels import MixedRadixKernel
from uncertis.numerics.verified.compiled import _in_a_loop

WITHOUT_LOCK = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
SIZE = 40
#: Seconds that a test waits for threads on a machine with other work.
PATIENCE = 20.0


def numbers(stream: random.Random, size: int = SIZE) -> list[float]:
    """Return a vector of new objects."""
    return [stream.gauss(0.0, 1.0) for _ in range(size)]


@contextmanager
def others(change: Callable[[random.Random], None], count: int = 2) -> Iterator[None]:
    """Let some threads change something again and again."""
    done = threading.Event()
    errors: list[BaseException] = []

    def work(seed: int) -> None:
        stream = random.Random(seed)
        try:
            while not done.is_set():
                change(stream)
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(count)]
    for thread in threads:
        thread.start()
    try:
        yield
    finally:
        done.set()
        for thread in threads:
            thread.join()
    if errors:
        raise errors[0]


def together(work: Callable[[int], Any], count: int = 4) -> list[Any]:
    """Return what some threads find that start at the same time."""
    found: list[Any] = [None] * count
    ready = threading.Barrier(count)

    def run(k: int) -> None:
        ready.wait()
        try:
            found[k] = work(k)
        except Exception as error:
            found[k] = error

    threads = [threading.Thread(target=run, args=(k,)) for k in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return found


def steps(x: Any) -> Any:
    """Return a value from one of 20 paths."""
    for k in range(20):
        if x[0] < k:
            return x[1] * k + x[0]
    return x[1]


@needs_kernels
class ListsThatChange(unittest.TestCase):
    """A vector and the rows of a matrix go to and fro between two states."""

    def setUp(self) -> None:
        """Make both states; nobody keeps their numbers alive but the lists."""
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        sys.setswitchinterval(1e-6)  # for a Python with the lock
        stream = random.Random(3)
        self.pairs = [(numbers(stream), numbers(stream)) for _ in range(SIZE)]
        self.weights = tuple(numbers(stream))
        self.lock = threading.Lock()  # between the threads that change something

    def switch(self, line: list[Any], states: Any, stream: random.Random) -> None:
        """Empty a list, let the memory be used for something else, and fill it."""
        state = [
            (x[0] * 1.0, x[1] * 1.0) if type(x) is tuple else x * 1.0
            for x in states[stream.randrange(2)]
        ]
        with self.lock:
            line.clear()
            numbers(stream, 3)
            line.extend(state)

    def vectors(self, call: Callable[[Any], Any], states: Any, calls: int) -> None:
        """Compare the results for a vector that changes with those of its states."""
        expected = {outcome(lambda s=state: call(s)) for state in states}
        self.assertEqual(len(expected), 2)
        expected.add(empty := outcome(lambda: call([])))
        line = list(states[0])
        answered, end = 0, time.monotonic() + PATIENCE
        with others(lambda stream: self.switch(line, states, stream)):
            while answered < calls and time.monotonic() < end:
                found = outcome(lambda: call(line))
                self.assertIn(found, expected)
                answered += found != empty
                if found == empty:
                    time.sleep(0)  # The other threads may need the lock.
        self.assertGreater(answered, 0)

    def test_vectors(self) -> None:
        """Kernels of one vector that changes."""
        states = self.pairs[0]
        for name, rest in (
            ("as_vector", ()),
            ("finite_sample", ()),
            ("euclidean_norm", ()),
            ("exact_sums", ()),
            ("dot", (self.weights,)),
            ("average_ranks", ()),
        ):
            with self.subTest(name=name):
                self.vectors(
                    lambda v, n=name, r=rest: MODULE.attempt(n, v, *r), states, 1000
                )

    def test_matrices(self) -> None:
        """The rows of a matrix change, and so does the list of the rows."""
        rows = [list(pair[0]) for pair in self.pairs]
        expected = [
            {bits(dense.dot(state, self.weights)) for state in pair}
            for pair in self.pairs
        ]
        states = [{bits(tuple(state)) for state in pair} for pair in self.pairs]

        def change(stream: random.Random) -> None:
            k = stream.randrange(SIZE)
            for line in rows[k : k + 1]:
                self.switch(line, self.pairs[k], stream)
            fresh = [x * 1.0 for x in self.pairs[k][0]]
            with self.lock:
                rows[k] = fresh  # The old row and its numbers may be gone now.
                everything = list(rows)
                rows.clear()
                rows.extend(everything)

        answered, end = 0, time.monotonic() + PATIENCE
        with others(change):
            while answered < 2000 and time.monotonic() < end:
                found = MODULE.attempt("matvec", rows, self.weights)
                if found is NotImplemented:
                    time.sleep(0)  # The other threads may need the lock.
                else:
                    answered += 1
                    for value, allowed in zip(found, expected, strict=True):
                        self.assertIn(bits(value), allowed)
                found = MODULE.attempt("as_matrix", rows)
                if found is not NotImplemented:
                    answered += 1
                    for row, state in zip(found, states, strict=True):
                        self.assertIn(bits(row), state)
        self.assertGreater(answered, 0)

    def test_programs_records_and_transforms(self) -> None:
        """The objects of the module read a point, too."""
        states = self.pairs[0]

        def products(x: Any) -> list[Any]:
            return [x[k] * x[k - 1] + self.weights[k] for k in range(SIZE)]

        program = trace_program(products, SIZE)
        tape, places = program._compiled()
        series: Any = SolutionSeries(program, states=tuple(range(SIZE))).compiled
        boxes = [[(x, x + 1.0) for x in state] for state in states]
        record = recorded(products, SIZE)
        record(states[0])
        transform: Any = MixedRadixKernel(SIZE, (5, 4, 2)).loop()
        signals = [[complex(x, 1.0) for x in state] for state in states]
        calls: list[tuple[str, Any, Any]] = [
            ("program", compiled_program(tape, places, same, SIZE), states),
            ("series", lambda v: series.expand(v, 5), states),
            ("boxes", _in_a_loop(program), boxes),
            ("record", record._values.quick.run, states),
        ]
        if transform is not None:  # Some Pythons multiply in a way no kernel knows.
            calls.append(("transform", transform.run, signals))
        # The moment in which a missing copy does harm is short.
        count = 1500 if WITHOUT_LOCK else 700
        for name, run, points in calls:
            for mode in ("on", "check"):
                with self.subTest(name=name, mode=mode), use_kernels(mode):
                    self.vectors(run, points, count)

    def test_a_list_that_changes_before_the_comparison(self) -> None:
        """What another thread may do is done by the function that confirms a result."""
        line = [1.0, 2.0]

        def product(x: Any, y: Any) -> float:
            line.clear()
            return math.fsum(a * b for a, b in zip(x, y, strict=False))

        def total(x: Any) -> tuple[float]:
            line.clear()
            return (sum(x),)

        add = MODULE.OPERATIONS["add"]
        program = MODULE.Program(
            numbers=[0.0] * 3,
            steps=[(add, 2, 0, 1, 0, 0, 0, 0.0)],
            inputs=[0, 1],
            outputs=[2],
            constants=(None,),
            called=(),
            reference=total,
        )
        with use_kernels("check"):
            self.assertEqual(MODULE.wrap("dot", product)(line, (3.0, 4.0)), 11.0)
            self.assertEqual(line, [])
            line.extend((1.0, 2.0))
            self.assertEqual(program(line), (3.0,))
            self.assertEqual(line, [])
        MODULE.wrappers.pop()  # The function above is not one of the library.

    def test_a_comparison_sees_the_list_of_the_kernel(self) -> None:
        """The Python function that confirms a result gets the same numbers."""
        states = self.pairs[2]
        line = list(states[0])
        wrapper: Any = dense.dot
        taken, end = wrapper.taken, time.monotonic() + PATIENCE
        with others(lambda stream: self.switch(line, states, stream)):
            with use_kernels("check"):
                while wrapper.taken < taken + 1000 and time.monotonic() < end:
                    try:
                        wrapper(line, self.weights)
                    except ValueError as error:
                        self.assertIn("length", str(error))
                        time.sleep(0)  # The list was empty.
        self.assertGreater(wrapper.taken, taken)

    def test_recorded_function(self) -> None:
        """A recorded function takes a list of the user."""
        states = self.pairs[1]

        def function(x: Any) -> Any:
            total = 0.0 * x[0]
            for k in range(SIZE):
                total = total + x[k] * (k if x[k] > 0.0 else 1.5)
            return total

        for mode in ("on", "check", "off"):
            record = recorded(function, SIZE)

            with self.subTest(mode=mode), use_kernels(mode):
                self.vectors(record, states, 500)


@needs_kernels
class AllKernels(unittest.TestCase):
    """Threads that do the same work with the same arguments."""

    def test_four_threads_get_the_bits_of_one(self) -> None:
        """Every kernel, each thread in an order of its own."""
        load_users()
        jobs = [
            (name, made(make, seed))
            for name, make in ARGUMENTS.items()
            for seed in range(6)
        ]
        expected = [
            outcome(lambda n=name, a=given: MODULE.attempt(n, *a))
            for name, given in jobs
        ]

        def work(k: int) -> list[str]:
            order = list(range(len(jobs)))
            random.Random(k).shuffle(order)
            wrong = []
            for at in order:
                name, given = jobs[at]
                if name in COUNTING:
                    given = made(ARGUMENTS[name], at % 6)
                found = outcome(lambda n=name, a=given: MODULE.attempt(n, *a))
                if found != expected[at]:
                    wrong.append(name)
            return wrong

        self.assertEqual(together(work), [[]] * 4)
        answered = {
            name
            for (name, _), found in zip(jobs, expected, strict=True)
            if found != outcome(lambda: NotImplemented)
        }
        self.assertEqual(answered, set(ARGUMENTS))


#: Kernels with an object that counts its calls. Every chain has one of its own.
COUNTING = {"hamiltonian_stretch", "langevin_walk"}


@needs_kernels
class SharedObjects(unittest.TestCase):
    """What threads change at the same time."""

    def setUp(self) -> None:
        """Let a Python with the lock go from thread to thread often."""
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        sys.setswitchinterval(1e-6)

    def test_the_lock_does_not_come_back(self) -> None:
        """The module does not make Python turn its global lock on again."""
        self.assertIn(kernel_report().state, ("on", "check"))
        if WITHOUT_LOCK:
            name = "_is_gil_enabled"
            with_lock = "gil=1" in " ".join(sys.orig_argv).lower()
            self.assertEqual(getattr(sys, name)(), with_lock)

    def test_no_call_is_lost(self) -> None:
        """The counters of a kernel and of the objects count every call."""
        x, y, fractions = (1.0, 2.0), (3.0, 4.0), (Fraction(3), Fraction(4))
        wrapper: Any = dense.dot
        record = recorded(lambda v: v[0] * v[1], 2)
        self.assertEqual(record(x), 2.0)
        calls = 20_000

        def work(k: int) -> None:
            for _ in range(calls):
                wrapper(x, y)
                wrapper(x, fractions)  # They are left to the Python function.

        before = wrapper.taken, wrapper.declined
        with use_kernels("on"):
            together(work)
        self.assertEqual(wrapper.taken - before[0], 4 * calls)
        self.assertEqual(wrapper.declined - before[1], 4 * calls)

        paths = record._values.quick
        paths.check_at = 10**9
        used = paths.uses
        with use_kernels("on"):
            together(lambda k: [paths(x) for _ in range(calls)])
        self.assertEqual(paths.uses - used, 4 * calls)

    def test_records_that_change_places(self) -> None:
        """The record that held last goes to the front, for every thread."""
        record = recorded(steps, 2)
        points = [(k + 0.5, 1.25) for k in range(20)]
        expected = [record(p) for p in points]
        paths: Any = record._values.quick

        def work(k: int) -> set[bool]:
            stream, same = random.Random(k), set()
            for _ in range(3000):
                at = stream.randrange(len(points))
                same.add(paths.run(points[at]) == expected[at])
            return same

        with use_kernels("on"):
            self.assertEqual(together(work), [{True}] * 4)
            self.assertEqual([paths.run(p) for p in points], expected)

    def test_paths_that_are_recorded_at_the_same_time(self) -> None:
        """No path gets lost: at the end every point is answered by a record."""
        points = [(k + 0.5, 1.25) for k in range(20)]
        expected = [steps(p) for p in points]
        for mode in ("on", "off"):
            with self.subTest(mode=mode), use_kernels(mode):
                for _ in range(60):
                    record = recorded(steps, 2)
                    found = together(lambda k, r=record: [r(p) for p in points])
                    self.assertEqual(found, [expected] * 4)
                    paths = record._values
                    self.assertEqual(len(paths.records), len(points))
                    paths._next_check = 10**9
                    called = paths.called
                    again = [paths.run(p)[0] for p in points]
                    self.assertEqual(again, expected)
                    self.assertEqual(paths.called, called)


@needs_kernels
class Levels(unittest.TestCase):
    """How deep the kernels look into their arguments."""

    def replaced(self, value: Any, level: int) -> Any:
        """Return a value whose containers at one level are lists, the others tuples."""
        if type(value) in (list, tuple):
            inside = [self.replaced(item, level - 1) for item in value]
            return inside if level == 0 else tuple(inside)
        return value

    def test_no_kernel_looks_deeper_than_it_says(self) -> None:
        """Below the known levels a kernel does not take a list.

        Without the global lock the lists of these levels are copied, and no others.
        """
        load_users()
        levels = MODULE.kernel_names()
        self.assertEqual(set(ARGUMENTS), set(levels) - {"norm", "finite_real"})
        for name, make in ARGUMENTS.items():
            with self.subTest(kernel=name):
                deepest = 0
                for seed in range(8):
                    arguments = made(make, seed)
                    plain = [self.replaced(v, -1) for v in arguments]
                    for place, level in itertools.product(
                        range(len(plain)), range(levels[name] + 4)
                    ):
                        one = self.replaced(arguments[place], level)
                        if repr(one) == repr(plain[place]):
                            continue  # There is nothing at this level.
                        changed = [*plain[:place], one, *plain[place + 1 :]]
                        try:
                            found = MODULE.attempt(name, *changed)
                        except ValueError:  # from the density of a chain
                            found = None
                        if found is not NotImplemented:
                            deepest = max(deepest, level + 1)
                self.assertLessEqual(deepest, levels[name])
                if levels[name] != 2:  # what counts for most kernels
                    self.assertEqual(deepest, levels[name])


if __name__ == "__main__":
    unittest.main()
