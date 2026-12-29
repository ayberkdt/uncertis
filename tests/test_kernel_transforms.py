"""Fourier transforms in compiled loops (ADR-0706).

The reference is always the Python path. The tests are skipped without the compiled
module; ``tests/test_kernels.py`` says how to build it.
"""

from __future__ import annotations

import copy
import math
import pickle
import random
import threading
import unittest
from collections.abc import Callable
from typing import Any

from test_kernels import MODULE, bits, needs_kernels, outcome

from uncertis.core.kernels import (
    KernelMismatchError,
    compiled_module,
    kernel_report,
    use_kernels,
)
from uncertis.numerics.transforms import convolve, plan_fft, plan_rfft
from uncertis.numerics.transforms._kernels import (
    BluesteinKernel,
    DirectKernel,
    MixedRadixKernel,
    RealEvenKernel,
    RealFullKernel,
)

#: Some builds of Python for x86-64 multiply complex numbers with fused operations.
needs_the_loop = unittest.skipIf(
    compiled_module("transform") is None, "the loop is not used with this Python"
)
LENGTHS = (
    *range(1, 41),
    *(49, 60, 64, 77, 97, 100, 121, 125, 128, 131, 135, 210, 225, 243, 256, 262, 343),
)


def number(stream: random.Random) -> float:
    """Return a number; one in ten is a zero with a sign, one in ten is small."""
    kind = stream.randrange(20)
    if kind < 2:
        return (0.0, -0.0)[kind]
    if kind < 4:
        return stream.gauss(0.0, 1.0) * 10.0 ** stream.randint(-260, 250)
    return stream.gauss(0.0, 1.0)


def signal(stream: random.Random, size: int) -> list[complex]:
    """Return complex numbers; sometimes all of them are real, or most are zero."""
    kind = stream.randrange(6)
    if kind == 0:
        return [
            complex(number(stream), stream.choice((0.0, -0.0))) for _ in range(size)
        ]
    if kind == 1:
        return [
            complex(number(stream), number(stream)) if k == size // 2 else 0j
            for k in range(size)
        ]
    return [complex(number(stream), number(stream)) for _ in range(size)]


def half(stream: random.Random, size: int) -> list[complex]:
    """Return the bins of a real signal of this length."""
    found = signal(stream, size // 2 + 1)
    found[0] = complex(found[0].real, stream.choice((0.0, -0.0)))
    if size % 2 == 0:
        found[-1] = complex(found[-1].real, 0.0)
    return found


@needs_kernels
@needs_the_loop
class SameResults(unittest.TestCase):
    """The loop, the Python function, and both compared."""

    def compare(self, call: Callable[[], Any]) -> bool:
        """Compare the modes and return whether the loop has answered."""
        with use_kernels("off"):
            expected = outcome(call)
        before = kernel_report().calls["transform"][0]
        with use_kernels("on"):
            self.assertEqual(outcome(call), expected)
        answered = kernel_report().calls["transform"][0] > before
        with use_kernels("check"):
            self.assertEqual(outcome(call), expected)
        return answered

    def test_all_kernels(self) -> None:
        """The sums themselves, as lists, for every length and every algorithm."""
        stream = random.Random(1)
        for n in LENGTHS:
            made: list[Any] = [
                DirectKernel(n),
                plan_fft(n, method="mixed_radix")._kernel,
            ]
            made.append(plan_fft(n, method="bluestein")._kernel)
            if n & (n - 1) == 0:
                made.append(plan_fft(n, method="radix2")._kernel)
            for kernel in made:
                for _ in range(4):
                    data = signal(stream, n)
                    if isinstance(kernel, DirectKernel):
                        data = [v if abs(v) < 1e150 else 1j for v in data]
                    with self.subTest(n=n, kernel=type(kernel).__name__):
                        self.assertTrue(self.compare(lambda k=kernel, d=data: k.run(d)))
            for inner in (made[1], made[2], made[0]):
                real = (
                    RealEvenKernel(2 * n, inner)
                    if n % 2 == 0 or stream.random() < 0.5
                    else RealFullKernel(inner)
                )
                size = real.length
                for _ in range(3):
                    data = [stream.gauss(0.0, 1.0) for _ in range(size)]
                    data[0] = -0.0
                    spectrum = list(map(complex, data, reversed(data)))
                    spectrum = spectrum[: size // 2 + 1]
                    name = type(real).__name__, type(inner).__name__
                    with self.subTest(n=size, kernel=name):
                        self.assertTrue(
                            self.compare(lambda k=real, d=data: k.forward(d))
                        )
                        self.assertTrue(
                            self.compare(lambda k=real, d=spectrum: k.inverse_sum(d))
                        )

    def test_plans(self) -> None:
        """Whole transforms with every convention, from lists and tuples."""
        stream = random.Random(2)
        for n in (*range(1, 26), 97, 100, 256, 300):
            for method in ("auto", "direct", "mixed_radix", "bluestein"):
                plan, real = plan_fft(n, method=method), plan_rfft(n, method=method)
                for norm in ("backward", "ortho", "forward"):
                    data: Any = tuple(stream.gauss(0.0, 1.0) for _ in range(n))
                    mixed = [v if k % 3 else complex(v, -v) for k, v in enumerate(data)]
                    bins = tuple(
                        complex(v, w if 0 < k < (n + 1) // 2 else 0.0)
                        for k, (v, w) in enumerate(zip(data, mixed, strict=True))
                        if k <= n // 2
                        for w in (v / 3.0,)
                    )
                    bins += (1.5 + 0j,) * (n // 2 + 1 - len(bins))
                    with self.subTest(n=n, method=method, norm=norm):
                        for call in (
                            lambda p=plan, d=data, o=norm: p.fft(d, norm=o),
                            lambda p=plan, d=mixed, o=norm: p.fft(d, norm=o),
                            lambda p=plan, d=mixed, o=norm: p.ifft(d, norm=o),
                            lambda p=real, d=data, o=norm: p.rfft(d, norm=o),
                            lambda p=real, d=bins, o=norm: p.irfft(d, norm=o),
                        ):
                            self.assertTrue(self.compare(call))

    def test_extreme_numbers(self) -> None:
        """Signs of zeros, and numbers that need the scaling by a power of two."""
        stream = random.Random(3)
        answered = 0
        for _ in range(600):
            n = stream.choice((1, 2, 3, 4, 5, 8, 9, 12, 15, 30, 37))
            data = signal(stream, n)
            factor = stream.choice((1.0, 1.0, 1e300, 1e-300, 1e-308, 0.0))
            data = [complex(v.real * factor, v.imag * factor) for v in data]
            plan, real = plan_fft(n), plan_rfft(n)
            bins = half(stream, n)
            answered += self.compare(lambda p=plan, d=data: p.fft(d))
            answered += self.compare(lambda p=plan, d=data: p.ifft(d))
            answered += self.compare(lambda p=real, d=[v.real for v in data]: p.rfft(d))
            answered += self.compare(lambda p=real, d=bins: p.irfft(d))
        self.assertGreater(answered, 800)
        self.assertLess(answered, 2_300)

    def test_what_goes_to_python(self) -> None:
        """Other types, wrong lengths and errors; the messages are those of Python."""
        plan, real = plan_fft(4), plan_rfft(4)
        wrong: list[Any] = [
            [1, 2, 3, 4],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0, math.nan],
            [1.0, 2.0, 3.0, complex(0.0, math.inf)],
            [1.0, 2.0, 3.0, "4"],
            [True, 1.0, 2.0, 3.0],
            iter([1.0, 2.0, 3.0, 4.0]),
            "1234",
            None,
            [],
        ]
        for data in wrong:
            for call in (plan.fft, plan.ifft, real.rfft, real.irfft):
                with self.subTest(data=str(data), method=call.__name__):
                    # Numbers of other types are converted in Python; the sums may
                    # then be those of the loop.
                    self.compare(lambda c=call, d=data: c(copy.copy(d)))
        for bins in ([1.0 + 1j, 1j, 1.0], [1.0, 1j, 1.0 + 1j]):
            self.assertFalse(self.compare(lambda b=bins: real.irfft(b)))

    def test_convolutions(self) -> None:
        """Other functions that use the transforms."""
        stream = random.Random(4)
        for m, n in ((300, 40), (2_000, 150), (129, 129)):
            a = [stream.gauss(0.0, 1.0) for _ in range(m)]
            b = [stream.gauss(0.0, 1.0) for _ in range(n)]
            for method in ("fft", "overlap_add", "overlap_save"):
                with self.subTest(sizes=(m, n), method=method):
                    self.assertTrue(
                        self.compare(
                            lambda a=a, b=b, how=method: convolve(a, b, method=how)
                        )
                    )

    def test_several_threads(self) -> None:
        """One plan is used by several threads at once."""
        stream = random.Random(5)
        plan = plan_fft(6_000)
        data = [signal(stream, 6_000) for _ in range(4)]
        with use_kernels("off"):
            expected = [bits(plan.fft(d)) for d in data]
        found: list[Any] = [None] * 4

        def work(k: int) -> None:
            for _ in range(4):
                found[k] = bits(plan.fft(data[k]))

        with use_kernels("on"):
            threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(found, expected)


@needs_kernels
@needs_the_loop
class Loop(unittest.TestCase):
    """The compiled object."""

    def test_a_wrong_result_is_found(self) -> None:
        """The checked mode compares with the Python function."""
        kernel = MixedRadixKernel(4, (4,))
        kernel._loop = MixedRadixKernel(4, (2, 2)).loop()
        kernel._stages[0].twiddles[0][0] = 1.5 + 0j
        kernel._stages[0].span = 1
        data = [0.1 + 0j, 0.7 + 0j, 0.2 + 1j, 0.9 + 0j]
        with use_kernels("off"):
            expected = kernel.run(data)
        kernel._loop = MODULE.Transform(
            "mixed", 4, stages=[(4, [1j, 1 + 0j, 1 + 0j], [])], order=[0, 1, 3, 2]
        )
        with use_kernels("on"):
            self.assertNotEqual(kernel.run(data), expected)
        with (
            use_kernels("check"),
            self.assertRaisesRegex(KernelMismatchError, r"transform.*at \[\d\]"),
        ):
            kernel.run(data)

    def test_copies_make_their_own(self) -> None:
        """Plans can be copied and pickled, before and after the first call."""
        data = [0.1 * k for k in range(12)]
        for plan in (plan_fft(12), plan_fft(12, method="bluestein"), plan_rfft(12)):
            run = plan.rfft if hasattr(plan, "rfft") else plan.fft
            for _ in range(2):
                expected = bits(run(data))
                for other in (
                    copy.copy(plan),
                    copy.deepcopy(plan),
                    pickle.loads(pickle.dumps(plan)),
                ):
                    again = other.rfft if hasattr(other, "rfft") else other.fft
                    self.assertEqual(bits(again(data)), expected)
                    self.assertIsNotNone(other._kernel.loop())
        self.assertIsNone(copy.copy(plan_fft(4)._kernel.loop()))

    def test_arguments_of_the_constructor_are_checked(self) -> None:
        """A place that is not there would read foreign memory."""
        make = MODULE.Transform
        roots = [1 + 0j, -1 + 0j]
        two = make("mixed", 2, stages=[(2, [1 + 0j], [])], order=[0, 1])
        self.assertEqual(two.run([1 + 0j, 2 + 0j]), [3 + 0j, -1 + 0j])
        self.assertEqual(make("direct", 2, roots).run([1 + 0j, 2j]), [1 + 2j, 1 - 2j])
        fine: dict[str, Any] = {"stages": [(2, [1 + 0j], [])], "order": [0, 1]}
        wrong: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
            (("mixed", 2), {**fine, "order": [0, 2]}),
            (("mixed", 2), {**fine, "order": [0, -1]}),
            (("mixed", 2), {**fine, "order": [0]}),
            (("mixed", 2), {**fine, "order": [0, "1"]}),
            (("mixed", 2), {**fine, "order": 3}),
            (("mixed", 2), {**fine, "stages": [(2, [], [])]}),
            (("mixed", 2), {**fine, "stages": [(2, [1.0], [])]}),
            (("mixed", 2), {**fine, "stages": [(3, [1 + 0j] * 2, [1 + 0j] * 3)]}),
            (("mixed", 2), {**fine, "stages": [(0, [], [])]}),
            (("mixed", 2), {**fine, "stages": [(2, [1 + 0j])]}),
            (("mixed", 2), {**fine, "stages": [None]}),
            (("mixed", 2), {**fine, "stages": []}),
            (("mixed", 2), {**fine, "stages": None}),
            (("mixed", 6), {"stages": [(6, [1 + 0j] * 5, [])], "order": range(6)}),
            (("mixed", 3), {"stages": [(3, [1 + 0j] * 2, [])], "order": [0, 1, 2]}),
            (("direct", 3, roots), {}),
            (("direct", 0), {}),
            (("direct", 2**62, roots), {}),
            (("other", 2, roots), {}),
            (("chirp", 2, roots, roots), {"inner": two}),
            (("chirp", 1, [1 + 0j], roots), {"inner": None}),
            (("real_even", 2, roots, roots), {"inner": two}),
            (("real_even", 4, roots, [1j]), {"inner": two}),
            (("real_full", 2), {"inner": two}),
            (
                ("real_full", 4),
                {"inner": make("real_even", 4, roots, roots, inner=two)},
            ),
        ]
        for arguments, names in wrong:
            with (
                self.subTest(arguments=arguments, names=names),
                self.assertRaises((TypeError, ValueError, OverflowError)),
            ):
                make(*arguments, **names)

    def test_wrong_calls(self) -> None:
        """Methods for real data, and divisors that are not positive."""
        plan = plan_fft(2)
        loop = plan._kernel.loop()
        self.assertIsNotNone(loop)
        for call in (
            lambda: loop.rfft([1.0, 2.0], None),
            lambda: loop.forward([1.0, 2.0]),
            lambda: loop.fft([1.0, 2.0], 0.0, False),
            lambda: loop.fft([1.0, 2.0], -1.0, False),
            lambda: loop.fft([1.0, 2.0], math.nan, False),
            lambda: loop.fft([1.0, 2.0], "2", False),
            lambda: loop.fft([1.0, 2.0]),
            lambda: plan_rfft(2)._kernel.loop().run([1j, 2j]),
        ):
            with self.assertRaises((TypeError, ValueError)):
                call()
        with use_kernels("off"):
            self.assertIsNone(loop.run([1j, 2j]))

    def test_no_loop_without_the_module(self) -> None:
        """A kernel whose inner transform has no loop has none, too."""
        inner = MixedRadixKernel(4, (4,))
        inner._loop = False
        self.assertIsNone(RealEvenKernel(8, inner).loop())
        self.assertIsNone(BluesteinKernel(2, inner).loop())


if __name__ == "__main__":
    unittest.main()
