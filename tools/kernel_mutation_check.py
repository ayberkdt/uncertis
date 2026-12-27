"""Plant errors into the C files of the kernels and see whether the tests find them.

The compiled kernels promise the bits of the Python functions (ADR-0701). This program
checks the tests of that promise: each entry of ``ERRORS`` changes one text in one file
of ``native/``. The changed file is compiled, the extension module is linked from it and
the unchanged rest, and the named tests run with this module in the place of the
installed one. A test has to fail, the process has to break off, or the module has to
be refused by the test that the library makes when it loads it.

Usage::

    python tools/kernel_mutation_check.py               # all of them, several minutes
    python tools/kernel_mutation_check.py --only sparse # names that contain this
    python tools/kernel_mutation_check.py --list

The exit status is 0 if every error is found. Nothing is written into the repository.

Assumptions:
    A C compiler with the options of GCC, named by ``CC`` or ``cc``, and the headers of
    Python.

Common pitfalls:
    - An error that survives need not be a gap in the tests: a change can leave every
      result as it is. Read it before you call it a gap.

"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"
#: Loads the module from a file, then runs the tests with it.
DRIVER = """
import importlib.util, sys, unittest
spec = importlib.util.spec_from_file_location("uncertis.core._compiled", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.modules["uncertis.core._compiled"] = module
from uncertis.core.kernels import kernel_report
if kernel_report().state == "refused":
    print("REFUSED when it was loaded:", kernel_report().reason)
    sys.exit(3)
suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[2:])
result = unittest.TextTestRunner(verbosity=0, failfast=True).run(suite)
if result.testsRun == len(result.skipped):
    sys.exit("no test was run")
sys.exit(0 if result.wasSuccessful() else 1)
"""


@dataclass(frozen=True)
class PlantedError:
    """One changed text in one C file.

    Attributes:
        name: Short unique name.
        file: File in ``native/``.
        old: Text that occurs exactly once.
        new: What takes its place.
        tests: unittest ids; at least one has to fail.
        meaning: The defect that this stands for.

    """

    name: str
    file: str
    old: str
    new: str
    tests: tuple[str, ...]
    meaning: str


SUMS = ("test_kernels.RoundedOnce",)
ORDINARY = ("test_kernels.SameResults.test_every_kernel_on_ordinary_arguments",)
SPOILED = ("test_kernels.SameResults.test_every_kernel_on_spoiled_arguments",)
PROGRAMS = ("test_kernel_programs",)
TRANSFORMS = ("test_kernel_transforms",)
SPARSE = ("test_kernel_sparse",)

ERRORS: tuple[PlantedError, ...] = (
    PlantedError(
        "sums_without_a_bound",
        "exact.h",
        "const double b = (errors + 8.0) * (2.0 * DBL_EPSILON) * a;",
        "const double b = 0.0 * errors * a;",
        SUMS,
        "the last digit of a sum counts as certain when it is not",
    ),
    PlantedError(
        "sums_that_are_always_settled",
        "exact.h",
        "return (r + (d + b) == r) & (r + (d - b) == r);",
        "return b >= 0.0 || d == 0.0;",
        SUMS,
        "ties are decided by the approximate sum",
    ),
    PlantedError(
        "sums_without_half_of_the_error",
        "exact.h",
        "(e) = ((s) - (t_ - z_)) + ((p) - z_);",
        "(e) = ((p) - z_);",
        SUMS,
        "the error of an addition is wrong if the new term is the larger one",
    ),
    PlantedError(
        "sums_without_the_last_terms",
        "exact.c",
        "for (ptrdiff_t k = blocks * LANES; k < n; k++) {",
        "for (ptrdiff_t k = blocks * LANES + 1; k < n; k++) {",
        SUMS,
        "the first term that fills no lane is lost",
    ),
    PlantedError(
        "exact_sums_that_ignore_a_tie",
        "exact.c",
        "if (twice == up - high)",
        "if (twice == up - high && n < 0)",
        SUMS,
        "a tie is not decided by what is left",
    ),
    PlantedError(
        "products_without_the_errors",
        "dense.c",
        "c[j] += error;",
        "c[j] += 0.0 * error;",
        ORDINARY,
        "a matrix product is a plain sum",
    ),
    PlantedError(
        "elimination_with_the_last_of_equal_pivots",
        "dense.c",
        "if (fabs(line[i][k]) > largest) {",
        "if (fabs(line[i][k]) >= largest) {",
        ("test_kernels.Edges",),
        "another row is exchanged where two pivots have the same size",
    ),
    PlantedError(
        "rotations_by_the_other_angle",
        "dense.c",
        "const double theta = (aq[q] - ap[p]) / (2.0 * ap[q]);",
        "const double theta = (ap[p] - aq[q]) / (2.0 * ap[q]);",
        ORDINARY,
        "a rotation does not remove the entry that it is made for",
    ),
    PlantedError(
        "columns_of_noise_are_kept",
        "dense.c",
        "if (sweep == late) {",
        "if (sweep == late && late < 0) {",
        ("test_kernels.Edges",),
        "columns that consist of rounding errors are rotated on and on",
    ),
    PlantedError(
        "floats_of_other_types",
        "tables.c",
        "if (!PyFloat_CheckExact(item))",
        "if (!PyFloat_Check(item))",
        SPOILED,
        "a subclass of float loses its own operations",
    ),
    PlantedError(
        "infinite_numbers_pass_the_check",
        "checks.c",
        "return value - value == 0.0;",
        "return value == value;",
        SPOILED,
        "an infinite number counts as finite",
    ),
    PlantedError(
        "recorded_quotients_by_zero",
        "programs.c",
        "case DIVIDE: *value = a / b; return b != 0.0;",
        "case DIVIDE: *value = a / b; return 1;",
        PROGRAMS,
        "a division by zero gives a number instead of an error",
    ),
    PlantedError(
        "recorded_angles_turned_round",
        "programs.c",
        "*value = atan2(a, b);",
        "*value = atan2(b, a);",
        PROGRAMS,
        "the operands of atan2 are exchanged",
    ),
    PlantedError(
        "interval_sums_to_nearest",
        "intervals.c",
        "return below(s);",
        "return s;",
        ORDINARY,
        "the lower end of a sum lies above the exact sum",
    ),
    PlantedError(
        "interval_products_to_nearest",
        "intervals.c",
        "return (Pair){below(lo), above(hi)};",
        "return (Pair){lo, hi};",
        ORDINARY,
        "a product of intervals does not contain all products",
    ),
    PlantedError(
        "interval_quotients_that_contain_zero",
        "intervals.c",
        "if (c <= 0.0 && d >= 0.0)",
        "if (c < 0.0 && d > 0.0)",
        ORDINARY,
        "a divisor that ends at zero is accepted",
    ),
    PlantedError(
        "transforms_with_the_factor_one",
        "transforms.c",
        "const Py_ssize_t first = span <= n / block;",
        "const Py_ssize_t first = 0;",
        TRANSFORMS,
        "a zero gets the other sign",
    ),
    PlantedError(
        "transforms_with_another_odd_butterfly",
        "transforms.c",
        "at = at + q < radix ? at + q : at + q - radix;",
        "at = at + q < radix ? at + q : at + q - radix + 1;",
        TRANSFORMS,
        "transforms with odd factors are wrong",
    ),
    PlantedError(
        "transforms_of_unscaled_numbers",
        "transforms.c",
        "return peak == 0.0 || (exponent + 2 * digits + 4 <= 1024 && "
        "exponent >= -900);",
        "return digits > 0;",
        TRANSFORMS,
        "large numbers overflow inside a transform",
    ),
    PlantedError(
        "sparse_ordering_that_leaves_nodes_out",
        "sparse.c",
        "fine = fine && done == size;",
        "fine = fine && done <= size;",
        SPARSE,
        "numbers from uninitialized memory are returned",
    ),
    PlantedError(
        "sparse_patterns_that_trust_the_tree",
        "sparse.c",
        "if (tree->parent[node] <= node || tree->parent[node] > k)",
        "if (tree->parent[node] < -1)",
        SPARSE,
        "a wrong tree leads outside of the arrays",
    ),
    PlantedError(
        "sparse_pivots_without_a_sign",
        "sparse.c",
        "const double part = f->diagonal == NULL ? d : f->sign[k] * d;",
        "const double part = f->diagonal == NULL ? d : fabs(d);",
        SPARSE + ORDINARY,
        "a pivot with the wrong sign is accepted",
    ),
    PlantedError(
        "moments_of_numbers_below_the_range",
        "moments.c",
        "(uint64_t)(exponent > 0) << 52;",
        "(uint64_t)1 << 52;",
        ORDINARY,
        "the smallest numbers get a digit that they do not have",
    ),
    PlantedError(
        "covariances_with_another_length",
        "surrogates.c",
        "#define ROOT3 0x1.bb67ae8584caap+0",
        "#define ROOT3 0x1.bb67ae8584cabp+0",
        ORDINARY,
        "a constant of a covariance is wrong in its last digit",
    ),
    PlantedError(
        "checked_mode_that_does_not_check",
        "kernels.c",
        "if (now == CHECK &&",
        "if (now == CHECK && self->taken < 0 * self->taken &&",
        ("test_kernels.Wrapper",),
        "the comparison with the Python function never happens",
    ),
    PlantedError(
        "comparison_that_ignores_types",
        "kernels.c",
        "    if (Py_TYPE(a) != Py_TYPE(b))\n        return 0;",
        "    if (Py_TYPE(a) != Py_TYPE(b))\n        return PyNumber_Check(b);",
        ("test_kernels.Wrapper",),
        "an integer counts as the same as a float",
    ),
)


class Workshop:
    """Compiles the files of ``native/`` in a temporary folder.

    Attributes:
        folder: Where everything is written.

    """

    def __init__(self, folder: Path) -> None:
        """Copy the sources and compile all of them."""
        self.folder = folder
        self.sources = folder / "native"
        shutil.copytree(NATIVE, self.sources)
        include = sysconfig.get_path("include")
        self._compiler = os.environ.get("CC", "cc")
        self._flags = ["-std=c11", "-O1", "-ffp-contract=off", "-fPIC", f"-I{include}"]
        self._objects = {
            path.name: self._compile(path.name, folder / f"{path.stem}.o")
            for path in sorted(self.sources.glob("*.c"))
        }

    def _run(self, *command: str) -> None:
        """Run the compiler and show what it says if it fails."""
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode:
            raise RuntimeError(f"{' '.join(command)}\n{done.stderr[-2000:]}")

    def _compile(self, name: str, target: Path) -> Path:
        """Compile one file of the folder."""
        source = str(self.sources / name)
        self._run(self._compiler, *self._flags, "-c", source, "-o", str(target))
        return target

    def module(self, name: str) -> Path:
        """Link the present objects."""
        target = self.folder / f"{name}{sysconfig.get_config_var('EXT_SUFFIX')}"
        objects = map(str, self._objects.values())
        self._run(self._compiler, "-shared", *objects, "-o", str(target), "-lm")
        return target

    def changed(self, error: PlantedError) -> Path:
        """Return a module with one planted error; the sources are restored."""
        path = self.sources / error.file
        text = path.read_text(encoding="utf-8")
        if text.count(error.old) != 1:
            raise ValueError(
                f"{error.name}: the text occurs {text.count(error.old)} times"
            )
        before = dict(self._objects)
        try:
            path.write_text(text.replace(error.old, error.new), encoding="utf-8")
            names = [error.file] if error.file.endswith(".c") else list(before)
            for name in names:
                target = self.folder / f"{error.name}_{name}.o"
                self._objects[name] = self._compile(name, target)
            return self.module(error.name)
        finally:
            path.write_text(text, encoding="utf-8")
            self._objects = before


def run_tests(module: Path, tests: tuple[str, ...], timeout: float) -> tuple[int, str]:
    """Run tests with a compiled module; return the exit status and the last line."""
    paths = (str(ROOT / "src"), str(ROOT / "tests"))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    env.pop("UNCERTIS_KERNELS", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        done = subprocess.run(
            [sys.executable, "-c", DRIVER, str(module), *tests],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            cwd=ROOT,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return 1, f"no end after {timeout:.0f} s"
    lines = (done.stderr + done.stdout).strip().splitlines()
    if done.returncode < 0:
        return done.returncode, f"broken off by signal {-done.returncode}"
    found = [x for x in lines if x.startswith(("FAIL:", "ERROR:", "REFUSED"))]
    return done.returncode, (found or lines or [""])[0]


def main(arguments: list[str] | None = None) -> int:
    """Run the planted errors; return 1 if one of them is not found."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--only", default="", help="names that contain this")
    parser.add_argument("--list", action="store_true", help="print the names only")
    parser.add_argument("--timeout", type=float, default=300.0)
    options = parser.parse_args(arguments)
    chosen = [error for error in ERRORS if options.only in error.name]
    if options.list:
        for error in chosen:
            print(f"{error.name:44s} {error.file:14s} {error.meaning}")
        return 0
    survived = 0
    with tempfile.TemporaryDirectory(prefix="kernels_") as folder:
        workshop = Workshop(Path(folder))
        tests = tuple(dict.fromkeys(t for error in chosen for t in error.tests))
        status, line = run_tests(workshop.module("unchanged"), tests, options.timeout)
        if status:
            print(f"the tests fail without a planted error: {line}")
            return 1
        for error in chosen:
            started = time.perf_counter()
            module = workshop.changed(error)
            status, line = run_tests(module, error.tests, options.timeout)
            seconds = time.perf_counter() - started
            survived += status == 0
            verdict = "found   " if status else "SURVIVED"
            text = f"{verdict} {error.name:44s} {seconds:5.1f} s  {line[:90]}"
            print(text, flush=True)
    print(f"{len(chosen) - survived} of {len(chosen)} planted errors were found")
    return int(survived > 0)


if __name__ == "__main__":
    sys.exit(main())
