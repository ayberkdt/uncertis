"""Long loops of the compiled kernels look for Ctrl-C (ADR-0701).

A signal is made pending without Python code between it and the kernel: ``list(map(call,
[...]))`` runs in C, and Python looks at signals only between its own instructions. So a
handler that runs before the call after the kernel was started by the kernel itself.
"""

from __future__ import annotations

import _thread
import random
import signal
import threading
import time
import unittest
from collections.abc import Callable
from contextlib import suppress
from functools import partial
from operator import call
from types import FrameType
from typing import Any

from test_kernel_memory import loses_memory
from test_kernels import ARGUMENTS, MODULE, bits, made, needs_kernels

from uncertis.core.kernels import use_kernels
from uncertis.numerics.linalg.dense import symmetric_eigen

#: Kernels whose time grows with the third power of the size, or with the entries of a
#: sparse factor. The others end within a fraction of a second.
LONG = frozenset(
    {
        *("affine_cloud", "average_ranks", "centred_products", "eliminated"),
        *("biased_sums", "gaussian_gram", "gaussian_rows", "positive_sequence"),
        *("fit_system", "reduced_system", "trial_step", "unbiased_sums"),
        *("cholesky", "cholesky_solve_many", "gp_condition", "gp_factor"),
        *("gp_inverse_columns", "gp_likelihood", "gp_matrix", "inverse_from_cholesky"),
        *("inverse_spd", "lu_diagonal", "lu_solve", "lu_solve_many", "matmul"),
        *("reflected_columns", "rotated_columns", "sandwich", "solve_lower_many"),
        *("solve_upper_many", "sparse_cholesky", "sparse_ldl", "symmetric_eigen"),
        *("law_draws", "physical_points", "sparse_minimum_degree", "pick_freeze"),
        *("uniform_rows", "normal_rows", "paired_rows", "latin_rows", "digital_rows"),
        *("owen_rows", "halton_rows", "conditional_moves", "metropolis_moves"),
        *("resampled_rows", "shuffled_rows", "distance_table", "pair_sums"),
        *("permuted_inners", "permuted_products", "geyer_size", "normal_scores"),
        *("ellipse_sweeps", "hamiltonian_stretch", "langevin_walk"),
        *("metropolis_walk", "slice_sweeps", "stretch_moves", "balanced", "real_schur"),
        *("complex_product", "complex_triangle", "exponential_series", "schur_vectors"),
        *("rounded_products", "triangular_root", "triangular_sylvester"),
        *("upper_solved", "conjugate_steps", "arnoldi_steps", "ilu0_values"),
        *("ic0_values", "lu_columns", "matched_columns", "ordering_pattern"),
        *("series_product", "model_product"),
    }
)


class StopError(BaseException):
    """What the handler raises, as ``KeyboardInterrupt`` by default."""


def stop(number: int, frame: FrameType | None) -> None:
    """Handle a signal."""
    raise StopError


def stopped_inside(case: unittest.TestCase, work: Callable[[], Any]) -> bool:
    """Return whether a pending signal ends some work before it returns."""
    ended: list[int] = []
    steps = [partial(_thread.interrupt_main), work, partial(ended.append, 1)]
    in_turn: Any = call
    with case.assertRaises(StopError):
        list(map(in_turn, steps))
        time.sleep(0.0)
    return not ended


def watch(case: unittest.TestCase, operations: float) -> None:
    """Handle the signal of Ctrl-C with ``stop``, and look for it so often."""
    case.addCleanup(MODULE.look_after, MODULE.look_after(operations))
    case.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
    signal.signal(signal.SIGINT, stop)


def symmetric(size: int) -> tuple[tuple[float, ...], ...]:
    """Return a symmetric matrix of random numbers."""
    stream = random.Random(size)
    root = [[stream.gauss(0.0, 1.0) for _ in range(size)] for _ in range(size)]
    return tuple(
        tuple(root[i][j] + root[j][i] for j in range(size)) for i in range(size)
    )


def is_answered(name: str, arguments: tuple[Any, ...]) -> bool:
    """Return whether a kernel has a result; it passes on what a function raises."""
    try:
        return MODULE.attempt(name, *arguments) is not NotImplemented
    except (ArithmeticError, ValueError):
        return False


def answered(name: str) -> list[tuple[Any, ...]]:
    """Return arguments that the kernel answers."""
    calls = (made(ARGUMENTS[name], seed) for seed in range(60))
    return [arguments for arguments in calls if is_answered(name, arguments)]


@needs_kernels
@unittest.skipUnless(
    threading.current_thread() is threading.main_thread(),
    "signals need the main thread",
)
class Interrupts(unittest.TestCase):
    """A kernel ends when the user wants to stop, and it leaves nothing behind."""

    def setUp(self) -> None:
        """Look for signals after every step, and handle them with ``stop``."""
        watch(self, 1.0)

    def test_the_looks_change_no_result(self) -> None:
        """The same bits with a look after every step."""
        for name in sorted(LONG):
            with self.subTest(kernel=name):
                calls = answered(name)
                self.assertGreater(len(calls), 20)
                often = [bits(MODULE.attempt(name, *a)) for a in calls]
                MODULE.look_after(1e9)
                seldom = [bits(MODULE.attempt(name, *a)) for a in calls]
                MODULE.look_after(1.0)
                self.assertEqual(often, seldom)

    def test_every_long_loop_can_be_stopped(self) -> None:
        """The error of the handler comes out of the kernel."""
        names = set(MODULE.kernel_names()) & set(ARGUMENTS)
        self.assertLessEqual(LONG, names)
        found = {
            name
            for name in names
            if any(
                stopped_inside(self, partial(MODULE.attempt, name, *a))
                for a in answered(name)[:12]
            )
        }
        self.assertEqual(found, LONG)

    def test_nothing_is_left_behind(self) -> None:
        """The number of blocks in use does not grow with the number of interrupts."""
        for name in sorted(LONG):
            for arguments in answered(name)[:2]:
                kernel = partial(MODULE.attempt, name, *arguments)
                work = partial(stopped_inside, self, kernel)
                with self.subTest(kernel=name):
                    self.assertFalse(loses_memory(work, 50))

    def test_the_wrapped_function_passes_the_error_on(self) -> None:
        """The Python function does not start again from the beginning."""
        matrix = symmetric(12)
        for mode in ("on", "check"):
            with use_kernels(mode):
                self.assertTrue(stopped_inside(self, partial(symmetric_eigen, matrix)))

    @unittest.skipUnless(hasattr(signal, "setitimer"), "there is no timer")
    def test_a_large_problem_ends_early(self) -> None:
        """With the usual number of steps between two looks.

        The clock and the timer count the time of the processor, so other programs do
        not matter.
        """
        MODULE.look_after(2e8)
        matrix = symmetric(360)
        previous = signal.signal(signal.SIGPROF, stop)
        try:
            with use_kernels("on"):
                started = time.process_time()
                symmetric_eigen(matrix)
                whole = time.process_time() - started
                started = time.process_time()
                with self.assertRaises(StopError):
                    signal.setitimer(signal.ITIMER_PROF, 0.1 * whole)
                    symmetric_eigen(matrix)
                self.assertLess(time.process_time() - started, 0.75 * whole)
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0.0)
            signal.signal(signal.SIGPROF, previous)


def steps(name: str, *numbers: int) -> tuple[Any, ...]:
    """Return an operation of a program with two places."""
    return (MODULE.OPERATIONS[name], *numbers, 0, 0, 0, 0.0)


def users_of(function: Callable[..., Any]) -> dict[str, Callable[[], Any]]:
    """Return calls of everything compiled that calls a function of Python."""
    program = MODULE.Program(
        numbers=[0.0, 0.0],
        steps=[steps("called", 1, 0, 0)],
        inputs=[0],
        outputs=[1],
        constants=(None,),
        called=(function,),
        reference=lambda x: (function(x[0]),),
    )
    boxes = MODULE.Boxes(
        constants=((0.0, 0.0),) * 2,
        steps=((MODULE.BOX_OPERATIONS["called"], 1, 0, 1, 0),),
        inputs=(0,),
        outputs=(1,),
        called=(function,),
        reference=lambda box: [function(box[0])],
    )
    series = MODULE.Series(
        numbers=[0.0, 0.0],
        starts=[steps("called", 1, 0, 0)],
        steps=[],
        inputs=[-1, 0],
        states=[0],
        slopes=[1],
        clock=-1,
        moving=[],
        called=(function,),
        reference=lambda values, order: [[values[1], function(values[1])]],
    )
    whole = (0.0, 1.0, 1, 0, 8, 1e-9, 100)
    return {
        "program": lambda: program((0.5,)),
        "boxes": lambda: boxes([(0.5, 0.75)]),
        "series": lambda: series.expand((0.0, 0.5), 1),
        "flow": lambda: series.flow((0.5,), ((),), *whole, False),
        "flows": lambda: series.flows(((0.5,),) * 9, ((),), *whole),
    }


@needs_kernels
class FunctionsOfPython(unittest.TestCase):
    """What a function raises that compiled code calls."""

    def setUp(self) -> None:
        """Use the kernels."""
        self.enterContext(use_kernels("on"))

    def test_a_float_goes_into_the_result(self) -> None:
        """So the tests below ask programs that call the function."""
        calls: list[Any] = []

        def twice(x: Any) -> Any:
            calls.append(x)
            return 2.0 * x if isinstance(x, float) else x

        for name, call_it in users_of(twice).items():
            with self.subTest(user=name):
                calls.clear()
                self.assertNotIn(call_it(), (None, (None,) * 9))
                self.assertGreater(len(calls), 0)

    def test_an_error_leaves_the_work_to_python(self) -> None:
        """The Python path meets the same error, or it does without the function."""

        def refuses(x: Any) -> Any:
            raise ValueError("not here")

        for name, call_it in users_of(refuses).items():
            with self.subTest(user=name):
                self.assertIn(call_it(), (None, (None,) * 9))

    def test_the_user_can_stop(self) -> None:
        """An interrupt and a lack of memory are not an error of the numbers."""
        for error in (KeyboardInterrupt, StopError, MemoryError):

            def stops(x: Any, error: Any = error) -> Any:
                raise error

            for name, call_it in users_of(stops).items():
                with self.subTest(user=name, error=error), self.assertRaises(error):
                    call_it()

    def test_no_more_work_after_an_interrupt(self) -> None:
        """Of nine solutions the first one ends the loop."""
        calls: list[float] = []

        def stops(x: float) -> float:
            calls.append(x)
            raise StopError

        with self.assertRaises(StopError):
            users_of(stops)["flows"]()
        self.assertEqual(len(calls), 1)

    def test_nothing_is_left_behind(self) -> None:
        """The number of blocks in use does not grow with the number of errors."""
        for error in (ValueError, StopError):

            def fails(x: Any, error: Any = error) -> Any:
                raise error

            def quietly(work: Callable[[], Any]) -> None:
                with suppress(StopError):
                    work()

            for name, call_it in users_of(fails).items():
                with self.subTest(user=name, error=error):
                    self.assertFalse(loses_memory(partial(quietly, call_it), 50))


if __name__ == "__main__":
    unittest.main()
