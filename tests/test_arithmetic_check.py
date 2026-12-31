"""The check of the arithmetic on a processor whose switches were changed (ADR-0705).

The switches belong to a thread. They are changed in other processes, through the
functions that the C library has for that, so that this one keeps its own.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from uncertis.core import (
    ArithmeticReport,
    UnsoundArithmeticError,
    arithmetic,
    check_arithmetic,
    require_arithmetic,
)
from uncertis.numerics.verified import Interval, interval

#: The other processes import the same package as this one.
SRC = Path(arithmetic.__file__).resolve().parents[2]
#: Only here are the numbers of the switches below known.
can_switch = unittest.skipUnless(
    sys.platform == "linux"
    and platform.machine() == "x86_64"
    and platform.libc_ver()[0] == "glibc",
    "needs Linux on x86-64 with the C library of GNU",
)

HEAD = """
import ctypes, sys
libm = ctypes.CDLL("libm.so.6")

def direction(bits):
    assert libm.fesetround(bits) == 0

def register(bits):
    # The last word of the environment is the control register of SSE.
    words = (ctypes.c_uint32 * 8)()
    libm.fegetenv(words)
    words[7] |= bits
    libm.fesetenv(words)

"""
SWITCHES = {
    "up": "direction(0x800)",
    "down": "direction(0x400)",
    "to zero": "direction(0xC00)",
    "small results are zero": "register(0x8000)",
    "small operands are zero": "register(0x0040)",
    "both, as after -ffast-math": "register(0x8040)",
}


def run(switch: str, code: str, **env: str) -> str:
    """Return what a program prints after a switch was changed."""
    done = subprocess.run(
        [sys.executable, "-c", HEAD + switch + "\n" + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(SRC), **env},
    )
    if done.returncode:
        raise AssertionError(done.stderr)
    return done.stdout.strip()


class Check(unittest.TestCase):
    """The check itself."""

    def test_this_process_is_sound(self) -> None:
        """Otherwise no other test would mean anything."""
        self.assertEqual(check_arithmetic(), ArithmeticReport(()))
        self.assertTrue(check_arithmetic().sound)
        require_arithmetic()

    @can_switch
    def test_every_switch_is_found(self) -> None:
        """Three directions of rounding and two kinds of lost small numbers."""
        code = """
            from uncertis.core.arithmetic import check_arithmetic
            print(*check_arithmetic().violations, sep="|")
        """
        nearest, results = arithmetic._NEAREST, arithmetic._RESULTS
        expected = {
            "up": nearest,
            "down": nearest,
            "to zero": nearest,
            "small results are zero": results,
            "small operands are zero": arithmetic._OPERANDS,
            "both, as after -ffast-math": results,
        }
        self.assertEqual(run("", code), "")
        for name, switch in SWITCHES.items():
            with self.subTest(switch=name):
                self.assertIn(expected[name], run(switch, code).split("|"))

    @can_switch
    def test_the_switch_belongs_to_a_thread(self) -> None:
        """Another thread keeps its own arithmetic."""
        code = """
            import threading
            from uncertis.core.arithmetic import check_arithmetic
            found = []
            ready, go = threading.Event(), threading.Event()
            def work():
                ready.set(); go.wait()
                found.append(check_arithmetic().sound)
            thread = threading.Thread(target=work); thread.start(); ready.wait()
            direction(0x800)
            go.set(); thread.join()
            print(found[0], check_arithmetic().sound)
        """
        self.assertEqual(run("", code), "True False")

    def test_a_format_that_is_not_known(self) -> None:
        """Numbers with another length are named first."""
        with mock.patch.object(arithmetic, "_KNOWN_FORMAT", False):
            self.assertIn("53 digits", check_arithmetic().violations[0])
            with self.assertRaisesRegex(UnsoundArithmeticError, "53 digits"):
                require_arithmetic()


class Proofs(unittest.TestCase):
    """No proof starts on wrong ground."""

    @can_switch
    def test_no_interval_and_no_proof(self) -> None:
        """The constructor and the functions that take plain numbers refuse."""
        code = """
            from uncertis.core import UnsoundArithmeticError
            from uncertis.numerics import verified as v
            calls = {
                "interval": lambda: v.Interval(1.0, 2.0),
                "solve": lambda: v.verified_solve([[2.0]], [1.0]),
                "inverse": lambda: v.verified_inverse([[2.0]]),
                "integral": lambda: v.verified_integral(lambda x: x * x, 0.0, 1.0),
                "zero": lambda: v.verify_zero(lambda x: [x[0] * x[0] - 2.0], [1.4]),
            }
            for name, call in calls.items():
                try:
                    call()
                except UnsoundArithmeticError:
                    continue
                print(name)
        """
        for name, switch in SWITCHES.items():
            with self.subTest(switch=name):
                self.assertEqual(run(switch, code), "")
        self.assertEqual(
            run("", code).split(), ["interval", "solve", "inverse", "integral", "zero"]
        )

    @can_switch
    def test_the_library_is_translated_on_wrong_ground(self) -> None:
        """Python reads constants in the state that the processor has at that time."""
        code = """
            from uncertis.core import UnsoundArithmeticError
            from uncertis.numerics.verified import Interval
            direction(0)
            try:
                Interval(1.0, 2.0)
            except UnsoundArithmeticError as error:
                print(error)
        """
        for name in ("down", "up", "to zero", "small results are zero"):
            with self.subTest(switch=name), tempfile.TemporaryDirectory() as folder:
                # No translation of the library is there yet.
                fresh = {"PYTHONPYCACHEPREFIX": folder, "PYTHONDONTWRITEBYTECODE": ""}
                self.assertRegex(run(SWITCHES[name], code, **fresh), "constants were")
                # The next process has a sound processor and the same translation.
                self.assertRegex(run("", code, **fresh), "constants were.*__pycache__")

    @can_switch
    def test_the_library_is_loaded_on_wrong_ground(self) -> None:
        """Constants are formed when a module is loaded. A later repair is too late."""
        code = """
            from uncertis.core import UnsoundArithmeticError, check_arithmetic
            from uncertis.numerics.verified import Interval
            direction(0)
            try:
                Interval(1.0, 2.0)
            except UnsoundArithmeticError as error:
                print(error)
            print(len(check_arithmetic().violations))
        """
        with tempfile.TemporaryDirectory() as folder:
            kept = {"PYTHONPYCACHEPREFIX": folder, "PYTHONDONTWRITEBYTECODE": ""}
            # A sound process translates the library, so that its constants are right.
            self.assertEqual(run("", code, **kept), "0")
            for name in ("down", "up", "to zero"):
                with self.subTest(switch=name):
                    found = run(SWITCHES[name], code, **kept)
                    self.assertRegex(found, "loaded by a thread whose arithmetic")
                    self.assertTrue(found.endswith("\n1"))

    @can_switch
    def test_wrong_ground_would_give_a_wrong_proof(self) -> None:
        """Without the check: a product whose bounds do not contain it."""
        code = """
            from fractions import Fraction
            from uncertis.numerics.verified.interval import _make
            x = _make(1e-160, 1e-160)
            product, exact = x * x, Fraction(1e-160) ** 2
            print(Fraction(product.lo) <= exact <= Fraction(product.hi))
        """
        for kernels in ("off", "on"):
            env = {"UNCERTIS_KERNELS": kernels}
            self.assertEqual(run("", code, **env), "True")
            self.assertEqual(run("register(0x8000)", code, **env), "False")

    @can_switch
    def test_the_kernels_refuse_the_same_machines(self) -> None:
        """The compiled module looks at the thread that loads it."""
        code = """
            from uncertis.core.kernels import kernel_report
            print(kernel_report().state)
        """
        if run("", code) == "absent":
            self.skipTest("the compiled kernels are not built")
        for name, switch in SWITCHES.items():
            with self.subTest(switch=name):
                self.assertEqual(run(switch, code), "refused")

    def test_the_short_test_of_the_constructor(self) -> None:
        """Its numbers are those that differ under every switch."""
        self.assertEqual(interval._ONE + interval._HALF, interval._ONE)
        self.assertEqual(interval._ONE + interval._ABOVE, interval._NEXT)
        self.assertGreater(interval._SMALL * interval._SMALL, 0.0)
        with (
            mock.patch.object(interval, "_NEXT", 1.0),
            mock.patch.object(interval, "require_arithmetic") as asked,
        ):
            Interval(1.0, 2.0)
        asked.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
