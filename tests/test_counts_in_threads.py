"""Counts that several threads change at the same time (ADR-0717).

A thread switch between the reading and the writing of a number is rare, and on a Python
with the global lock it does not happen inside of ``count += 1``. The first test makes
one: the number that is counted up lets another thread count before it returns the sum.

References:
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import os
import pickle
import sys
import threading
import unittest
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest import mock

from uncertis.core import _counting
from uncertis.numerics.autodiff import recording
from uncertis.uq import EvaluationBudgetExceeded, EvaluationCache
from uncertis.uq.modeling import EvaluationCounter
from uncertis.uq.modeling import model as models
from uncertis.uq.verification import evaluation

THREADS = 4


class Interrupted(int):
    """A number that is read by another thread while something is added to it."""

    meanwhile: Callable[[], Any]
    other: threading.Thread | None = None

    def __add__(self, more: int) -> int:
        """Let the other thread count, and return the sum with the old number."""
        if self.other is None:  # That thread must not start one more.
            self.other = threading.Thread(target=self.meanwhile)
            self.other.start()
            self.other.join(0.2)  # It has to wait if the count is locked.
        return int(self) + int(more)


def together(call: Callable[[], Any], times: int) -> list[Any]:
    """Make a call many times in several threads that start at the same time."""
    start = threading.Barrier(THREADS)

    def work() -> list[Any]:
        """Wait for the others."""
        start.wait()
        return [call() for _ in range(times)]

    with ThreadPoolExecutor(THREADS) as pool:
        runs = [pool.submit(work) for _ in range(THREADS)]
        return [result for run in runs for result in run.result()]


class Counts(unittest.TestCase):
    """No event is forgotten, and no limit is passed."""

    def places(self) -> list[tuple[str, Any, str, Callable[[], Any]]]:
        """Return objects, the names of their counts, and calls that count one event."""
        counter = EvaluationCounter(parent=EvaluationCounter())
        failures, cache = evaluation.FailureLog(), EvaluationCache()
        failure = evaluation.FailedEvaluation(None, {}, "ValueError", "no solution")
        paths = recording._Paths(lambda x: x, (-1,), derivatives=False)
        paths.quick = mock.Mock(uses=0)
        paths._next_check = 10**9
        cache.put("known", {"y": 1.0})
        parent: Any = counter.parent
        return [
            ("runs", counter, "count", counter.add),
            ("runs of a source model", parent, "count", counter.add),
            ("failed runs", counter, "failed", counter.add_failed),
            ("answers of a cache", counter, "cache_hits", counter.add_cache_hits),
            ("failures", failures, "count", lambda: failures.add(failure)),
            ("hits", cache, "hits", lambda: cache.get("known", ("y",))),
            ("misses", cache, "misses", lambda: cache.get("unknown")),
            ("late hits", cache, "hits", cache._found_after_all),
            ("calls of a function", paths, "called", paths._calls),
            ("uses in loops", paths, "_uses", lambda: paths.used(1, (0.5,))),
        ]

    def test_an_event_in_between(self) -> None:
        """The other thread waits until the first one has written its sum."""
        for module in (models, evaluation, recording):
            patch = mock.patch.object(module, "AT_THE_SAME_TIME", True)
            patch.start()
            self.addCleanup(patch.stop)
        for name, owner, count, call in self.places():
            with self.subTest(count=name):
                number = Interrupted(0)
                number.meanwhile = call
                setattr(owner, count, number)
                call()
                assert number.other is not None
                number.other.join(5.0)
                self.assertFalse(number.other.is_alive())
                self.assertEqual(getattr(owner, count), 2)

    def test_many_events(self) -> None:
        """Four threads count as fast as they can."""
        for name, owner, count, call in self.places():
            with self.subTest(count=name):
                setattr(owner, count, 0)
                together(call, 1500)
                self.assertEqual(getattr(owner, count), THREADS * 1500)

    def test_a_limit(self) -> None:
        """Just as many runs are counted as there may be."""
        counter = EvaluationCounter(limit=1000)

        def attempt() -> bool:
            """Count a run if there is room."""
            try:
                counter.add()
            except EvaluationBudgetExceeded:
                return False
            return True

        self.assertEqual(sum(together(attempt, 400)), 1000)
        self.assertEqual(counter.count, 1000)
        counter.limit = None  # The lock was given back after the errors.
        counter.add()
        self.assertEqual(counter.count, 1001)

    def test_copies(self) -> None:
        """The lock belongs to the process and not to the object."""
        counter = EvaluationCounter(count=3, limit=5)
        self.assertEqual(pickle.loads(pickle.dumps(counter)), counter)

    def test_whether_there_is_a_global_lock(self) -> None:
        """Only a Python without it needs the lock for every run."""
        known = getattr(sys, "_is_gil_enabled", lambda: True)()
        self.assertEqual(_counting.AT_THE_SAME_TIME, not known)

    @unittest.skipUnless(
        hasattr(os, "fork") and _counting.AT_THE_SAME_TIME, "needs fork, and no lock"
    )
    def test_a_copy_of_the_process(self) -> None:
        """It can count, although another thread was counting when it was made."""
        counter, ending = EvaluationCounter(), threading.Event()

        def count() -> None:
            """Take and return the lock until the test ends."""
            while not ending.is_set():
                counter.add()

        thread = threading.Thread(target=count)
        thread.start()
        try:
            with warnings.catch_warnings():
                # Python warns of what is tried here.
                warnings.simplefilter("ignore", DeprecationWarning)
                for _ in range(20):
                    child = os.fork()
                    if child == 0:
                        counter.add()
                        os._exit(0)
                    self.assertEqual(os.waitpid(child, 0)[1], 0)
        finally:
            ending.set()
            thread.join()


if __name__ == "__main__":
    unittest.main()
