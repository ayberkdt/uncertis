"""Checks of the C files of the kernels that need a compiler (ADR-0701).

The compiled kernels promise the bits of the Python functions. The tests compare the
two. This program checks the C code itself, and the tests::

    python tools/kernel_checks.py planted    # do the tests find errors in the C files?
    python tools/kernel_checks.py memory     # addresses and undefined behaviour
    python tools/kernel_checks.py unwritten  # memory that is read before it is written
    python tools/kernel_checks.py races      # memory that two threads use at once
    python tools/kernel_checks.py compilers  # GCC and Clang, all levels of optimization
    python tools/kernel_checks.py functions  # a system with other last digits of exp
    python tools/kernel_checks.py sums       # native/tests/verify.c
    python tools/kernel_checks.py powers     # native/tests/powers.c

``planted``: each entry of ``ERRORS`` changes one text in one file of ``native/``. The
changed file is compiled, the extension module is linked from it and the unchanged rest,
and the named tests run with this module in the place of the installed one. A test has
to fail, the process has to break off, or the module has to be refused, as a whole or in
part, by the test that the library makes when it loads it. ``--only TEXT`` chooses
names, ``--list`` prints
them. The last ones need a Python without the global lock (3.13t or later).

``functions``: the kernels call ``exp``, ``log`` and the like from the C library. Where
its last digits are others than those of Python, these kernels are left out. A table in
the library says which ones they are. Here one function after the other returns the next
number, and every kernel whose results change has to be in the table. Then all of them
do it at once, and the tests have to pass.

The exit status is 0 if everything is as it should be. Nothing is written into the
repository.

Assumptions:
    A C compiler with the options of GCC, named by ``CC`` or ``cc``, and the headers of
    Python. ``memory`` needs GCC with its libraries for the checks, ``unwritten`` needs
    Valgrind. ``races`` has to be run by a Python without the global lock that was built
    from its source with ``--disable-gil --with-thread-sanitizer`` by the same compiler.

Common pitfalls:
    - An error that survives need not be a gap in the tests: a change can leave every
      result as it is. Read it before you call it a gap.

"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"
#: Lets the library load a module from a file in the place of the installed one. The C
#: files may have been changed on purpose, so nobody compares them with the checkout.
LOAD = """
import importlib.machinery, importlib.util, sys, unittest
class Loader(importlib.machinery.ExtensionFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        module.SOURCES = None
class Finder:
    def find_spec(self, name, path, target=None):
        if name == "uncertis.core._compiled":
            loader = Loader(name, sys.argv[1])
            return importlib.util.spec_from_file_location(name, loader=loader)
sys.meta_path.insert(0, Finder())
import os
from uncertis.core.kernels import kernel_report
if kernel_report().state == "refused":
    print("REFUSED when it was loaded:", kernel_report().reason)
    sys.exit(3)
left = ",".join(kernel_report().excluded)
if os.environ.get("LEFT_TO_PYTHON", left) != left:
    print("REFUSED in part when it was loaded:", left)
    sys.exit(3)
"""
#: Prints what this machine leaves to Python with the unchanged module.
LEFT = "print(left)"
#: Runs the named tests with it.
TESTS = """
suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[2:])
result = unittest.TextTestRunner(verbosity=0, failfast=True).run(suite)
if result.testsRun == len(result.skipped):
    sys.exit("no test was run")
sys.exit(0 if result.wasSuccessful() else 1)
"""
#: Calls the kernels whose names begin with a text, for a number of samples. Every
#: kernel gets ordinary arguments and spoiled ones.
CALLS = """
import test_kernels as cases
from uncertis.core.kernels import use_kernels
cases.load_users()
calls = answers = 0
for wrapper in cases.MODULE.wrappers:
    make = cases.ARGUMENTS.get(wrapper.kernel)
    if make is None or not wrapper.kernel.startswith(sys.argv[2]):
        continue
    before, kept = wrapper.taken, cases.UNTOUCHED.get(wrapper.kernel, 0)
    for seed in range(int(sys.argv[3])):
        for arguments in (cases.made(make, seed), cases.wrong(make, seed, kept)):
            with use_kernels("on"):
                cases.outcome(lambda: wrapper(*arguments))
            calls += 1
    if wrapper.taken == before:
        sys.exit(f"the kernel {wrapper.kernel} did not answer")
    answers += wrapper.taken - before
print(calls, "calls,", answers, "answers of a kernel")
"""


#: Looks for kernels whose results change with one function of the C library while none
#: is left out, and compares them with those that the library would leave out.
DEPENDENT = """
from uncertis.core import kernels
kernels._layer.excluded, kernels._Layer.compare = frozenset(), lambda self, name: None
import test_kernels as cases
cases.load_users()
changed, name = set(), sys.argv[2]
for wrapper in cases.MODULE.wrappers:
    make = cases.ARGUMENTS.get(wrapper.kernel)
    for seed in range(int(sys.argv[3]) if make else 0):
        results = []
        for mode in ("off", "on"):
            with kernels.use_kernels(mode):
                results.append(cases.outcome(lambda: wrapper(*cases.made(make, seed))))
        if results[0] != results[1]:
            changed.add(wrapper.kernel)
            break
listed = {kernel for kernel, used in kernels._WITH_FUNCTIONS.items() if name in used}
if name == "pow":
    listed = kernels._WITH_POWERS | kernels._WITH_SQUARES
if name == "fma":
    listed = kernels._WITH_RESTS
if changed - listed:
    sys.exit("missing in the table: " + ", ".join(sorted(changed - listed)))
print(len(changed), "kernels use it, and all of them would be left out")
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
LENGTHS = ("test_kernels.LengthsOfPython",)
ORDINARY = ("test_kernels.SameResults.test_every_kernel_on_ordinary_arguments",)
SPOILED = ("test_kernels.SameResults.test_every_kernel_on_spoiled_arguments",)
ENDS = ("test_kernels.SameResults.test_every_kernel_near_the_ends_of_the_range",)
USERS = ("test_kernels.SameResults.test_every_kernel_has_a_user_and_arguments",)
PROGRAMS = ("test_kernel_programs",)
TRANSFORMS = ("test_kernel_transforms",)
SPARSE = ("test_kernel_sparse",)
STIFF = ("test_stiff_records",)
TAYLOR = ("test_taylor_kernels",)
SOLVERS = (
    *("test_compiled_solvers", "test_kernels.SameResults"),
    "test_kernel_interrupts.Interrupts",
)
INTERRUPTS = ("test_kernel_interrupts",)
POWERS = ("test_kernel_powers",)
FLOWS = ("test_kernel_flow",)
RECORDS = ("test_recorded_functions",)
POINTS = ("test_recorded_points",)
STUDIES = ("test_streamed_propagation.SameStudy", "test_streamed_propagation.Failures")
LOOPS = ("test_kernel_loops",)
LAWS = ("test_kernel_laws",)
RUNS = ("test_model_runs",)
RESAMPLES = ("test_resampled_rows",)
CHAINS = ("test_compiled_chains",)
DIAGNOSTICS = (*ORDINARY, "test_convergence_kernels")
MATRICES = (*ORDINARY, "test_general_matrices")
CALLED = ("test_kernel_interrupts.FunctionsOfPython",)
PAIRS = ("test_permutation_statistics",)
#: A module that forms other random numbers than Python is not asked for them.
USED = ("test_kernels.SameResults.test_every_kernel_has_a_user_and_arguments",)
THREADS = ("test_kernel_threads",)
#: Everything that uses several threads. The race detector takes ten times as long, so
#: only the tests that start threads are here.
WITH_THREADS = (
    *THREADS,
    "test_kernels.SameResults.test_large_products_in_several_threads",
    "test_kernels.Wrapper",
    "test_kernel_transforms.SameResults.test_several_threads",
    "test_kernel_sparse.Factorizations.test_large_factors_in_several_threads",
    "test_recorded_functions.Objects.test_threads",
    "test_recorded_points.Many.test_threads",
    "test_recorded_points.Many.test_differences_in_threads",
    "test_recorded_models.Outputs.test_an_old_record_is_no_failed_run",
    "test_recorded_models.Settings.test_threads",
    "test_streamed_propagation.SameStudy.test_threads_and_processes",
    "test_streamed_propagation.Failures",
    "test_stiff_records.StepsInCompiledCode.test_threads",
    "test_taylor_kernels.Tables.test_threads",
    *RUNS,
)
ALL_TESTS = (
    *("test_kernels", "test_kernel_memory", "test_kernel_programs"),
    *("test_kernel_sparse", "test_kernel_transforms", "test_exact_moments"),
    *("test_exact_spread", "test_random_rows", *RESAMPLES, *PAIRS),
    *(*INTERRUPTS, *POWERS, *FLOWS, *RECORDS, *LOOPS, *LAWS, *RUNS, *THREADS),
    *(*POINTS, "test_recorded_models", "test_substitution", *STUDIES),
    *("test_binned_counts", "test_convergence_kernels", "test_general_matrices"),
    *(*CHAINS, *STIFF, *TAYLOR, "test_compiled_solvers", "test_numbers_of_users"),
)
#: Functions that only the programs and records of the user call
OTHER_FUNCTIONS = ("asin", "acos", "atan", "cosh", "tanh", "log2", "log10")
#: Whatever calls functions of the C library
WITH_FUNCTIONS = (
    *("test_kernels", "test_kernel_laws", "test_kernel_programs", "test_kernel_flow"),
    *("test_kernel_loops", "test_recorded_functions", "test_recorded_points"),
    *("test_recorded_models", "test_random_rows", "test_streamed_propagation"),
    *("test_model_runs", "test_computing_core_cases", *CHAINS, *STIFF),
)
SHORT_TESTS = (
    *(*SUMS, *POWERS, *ORDINARY, *PROGRAMS, *FLOWS, *RECORDS, *TRANSFORMS, *SPARSE),
    *(*LOOPS, *LAWS, *RUNS, *POINTS, *STUDIES, *RESAMPLES),
    *(*PAIRS, *CHAINS, *STIFF, *TAYLOR, "test_compiled_solvers"),
    *("test_convergence_kernels", "test_general_matrices"),
)
#: Warnings about the way in which every extension module of Python is written
QUIET = (
    "-Wno-unused-parameter",
    "-Wno-cast-function-type",
    "-Wno-missing-field-initializers",
    "-Wno-psabi",
)

#: Tells whether the module changed the arithmetic of the process.
STATE = """
from uncertis.core.arithmetic import check_arithmetic
print("; ".join(check_arithmetic().violations) or "small numbers are kept")
sys.exit(not check_arithmetic().sound)
"""
#: Results stay the same, because nobody looks at the columns that are not filled.
UNWRITTEN = PlantedError(
    "solves_with_columns_that_nobody_fills",
    "dense.c",
    "block[i * WIDE + j] = j < width ? x[j * size + i] : 0.0;",
    "if (j < width) block[i * WIDE + j] = x[j * size + i];",
    ("cholesky_solve_many", "12"),
    "numbers are read that were never written",
)
ERRORS: tuple[PlantedError, ...] = (
    PlantedError(
        "sums_without_a_bound",
        "exact.h",
        "return (errors + 8.0) * (2.0 * DBL_EPSILON) * a;",
        "return 0.0 * errors * a;",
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
        "sums_that_are_called_small",
        "exact.h",
        "if (2.0 * (fabs(sum.s + sum.c) + error_bound(sum.a, errors)) <= limit)",
        "if (fabs(sum.s) <= limit && errors > 0.0)",
        SUMS,
        "a sum counts as smaller than a limit although its last digits say otherwise",
    ),
    PlantedError(
        "solves_side_by_side_without_a_bound",
        "dense.c",
        "if (fabs(x[j]) > largest[j])\n            largest[j] = fabs(x[j]);",
        "largest[j] = 0.0 * fabs(x[j]);",
        SUMS,
        "the last digits of eight sums in a triangular system count as certain",
    ),
    PlantedError(
        "solves_that_lose_a_right_hand_side",
        "dense.c",
        "block[i * WIDE + j] = j < width ? x[j * size + i] : 0.0;",
        "block[i * WIDE + j] = j + 1 < width ? x[j * size + i] : 0.0;",
        ORDINARY,
        "the last of several right-hand sides counts as zero",
    ),
    PlantedError(
        "right_hand_sides_in_the_old_order",
        "dense.c",
        "x[k * size + i] = line[i][size + k];",
        "x[k * size + i] = work[i * wide + size + k];",
        ORDINARY,
        "the rows of the matrix are exchanged, those of the right-hand sides are not",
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
        "k = blocks * LANES; k < n; k++) {\n        const double p = x[k] * y[k];",
        "k = blocks * LANES + 1; k < n; k++) {\n        const double p = x[k] * y[k];",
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
        "sums_with_more_digits_that_lose_a_rest",
        "exact.c",
        "return (Parts){s[0], d[0] + rest, a[0] + fabs(rest)};",
        "return (Parts){s[0], d[0], a[0] + fabs(rest)};",
        SUMS,
        "the error of adding both sums is lost",
    ),
    PlantedError(
        "sums_with_more_digits_without_a_bound",
        "exact.c",
        "return (Parts){s[0], d[0] + rest, a[0] + fabs(rest)};",
        "return (Parts){s[0], d[0] + rest, 0.0 * a[0]};",
        SUMS,
        "ties and sums of zero are decided by the errors of the errors",
    ),
    PlantedError(
        "lengths_without_a_bound",
        "exact.h",
        "return 0x1p-100 * (size + 8.0) * (size + 8.0);",
        "return 0.0 * size;",
        LENGTHS,
        "a length beside a tie counts as certain",
    ),
    PlantedError(
        "lengths_without_the_errors_of_squares",
        "exact.c",
        "e[l] += fma(v_, v_, -p_);",
        "e[l] += 0.0 * p_;",
        LENGTHS,
        "the length in lanes has the digits of a rounded sum of squares",
    ),
    PlantedError(
        "lengths_without_the_last_numbers",
        "exact.c",
        "for (int l = 0; l < left; l++)",
        "for (int l = 1; l < left; l++)",
        LENGTHS,
        "a number that fills no lane is lost",
    ),
    PlantedError(
        "products_without_the_errors",
        "dense.c",
        "packed[k * WIDE + j];\n                    double error;\n"
        "                    TWO_SUM(s[j], p, error);\n"
        "                    c[j] += error;",
        "packed[k * WIDE + j];\n                    double error;\n"
        "                    TWO_SUM(s[j], p, error);\n"
        "                    c[j] += 0.0 * error;",
        ORDINARY,
        "a matrix product is a plain sum",
    ),
    PlantedError(
        "squares_and_cubes_close_to_a_tie",
        "powers.h",
        "rest <= 0.45 * unit;",
        "rest <= 0.6 * unit;",
        POWERS,
        "the power function may return the other neighbour",
    ),
    PlantedError(
        "cubes_without_the_rest_of_the_square",
        "powers.h",
        "left = rest_of_product(product, near, x) + left * x;",
        "left = rest_of_product(product, near, x);",
        POWERS,
        "a cube is rounded twice",
    ),
    PlantedError(
        "cubes_without_a_sign",
        "powers.c",
        "if (cube && base < 0.0)",
        "if (cube && base < -DBL_MAX)",
        POWERS,
        "the cube of a negative number is positive",
    ),
    PlantedError(
        "series_whose_sums_lose_the_errors",
        "sums.h",
        "CHOOSE(((rest) != 0.0) & ((rest) - (rest) == 0.0), (total) + (rest), (total))",
        "((void)(rest), (total))",
        FLOWS,
        "from Python 3.12 on the built-in sum keeps the errors of its additions",
    ),
    PlantedError(
        "series_in_which_time_stands_still",
        "recurrence.h",
        "zero + (k == 0 ? 1.0 : 0.0);",
        "zero;",
        FLOWS,
        "the time has the coefficients t, 0, 0, ...",
    ),
    PlantedError(
        "flow_without_what_the_last_step_lost",
        "flow.c",
        "lanes, 1, h) * h - lane->carry[j];",
        "lanes, 1, h) * h - 0.0 * lane->carry[j];",
        FLOWS,
        "the sum over the steps is a plain sum",
    ),
    PlantedError(
        "flow_with_another_step_before_the_last",
        "flow.c",
        "else if (length > 0.5 * left)\n        length = 0.5 * left;",
        "else if (length > 0.6 * left)\n        length = 0.5 * left;",
        FLOWS,
        "what is left is not divided into two equal steps",
    ),
    PlantedError(
        "flow_with_the_parameters_of_the_first_start",
        "flow.c",
        "(p->each_its_own ? lane->index * p->extra : 0)",
        "(p->each_its_own ? 0 : 0)",
        FLOWS,
        "all solutions have the same parameters",
    ),
    PlantedError(
        "flow_with_the_sizes_of_other_quantities",
        "flow.c",
        "p->states - n, lane->peaks + n);",
        "p->states - n, lane->peaks);",
        FLOWS,
        "the tangents are measured with the largest values of the states",
    ),
    PlantedError(
        "equal_values_with_the_rank_of_the_first",
        "ranks.c",
        "const double mean = 0.5 * (double)(start + stop) + 1.0;",
        "const double mean = (double)start + 1.0;",
        ORDINARY,
        "equal values share the mean of their ranks",
    ),
    PlantedError(
        "chains_without_their_last_product",
        "convergence.c",
        "i < size - lag; i++",
        "i < size - lag - 1; i++",
        ORDINARY,
        "an autocovariance lacks a term",
    ),
    PlantedError(
        "sequences_that_keep_the_last_pair",
        "convergence.c",
        "const int stored = kept == 0 || even + odd >= 0.0;",
        "const int stored = 1;",
        ORDINARY,
        "a pair of autocorrelations with a negative sum counts",
    ),
    PlantedError(
        "weights_that_vanish_together",
        "statistics.c",
        "-0.5 * (q[j] - nearest) * inverse",
        "-0.5 * q[j] * inverse",
        ORDINARY,
        "the weights are not divided by the largest one",
    ),
    PlantedError(
        "gram_matrices_without_a_mean",
        "statistics.c",
        "(v[j] - q[a] - q[a + 1 + j] + h)",
        "(v[j] - q[a] - q[a + 1 + j])",
        ORDINARY,
        "the second matrix is not centred",
    ),
    PlantedError(
        "tails_without_the_second_part",
        "statistics.c",
        "low = rest - (total - high);",
        "low = 0.0 * rest;",
        ORDINARY,
        "far out the rounding of z changes many digits of the tail",
    ),
    PlantedError(
        "tails_on_the_other_side",
        "statistics.c",
        "if (args[3] == Py_False) {",
        "if (args[3] == Py_True) {",
        ORDINARY,
        "the probability above and below a point are exchanged",
    ),
    PlantedError(
        "clouds_whose_sums_lose_the_errors",
        "statistics.c",
        "const double image = WITH_REST(total, rest);",
        "const double image = total;",
        ORDINARY,
        "from Python 3.12 on the built-in sum keeps the errors of its additions",
    ),
    PlantedError(
        "polynomials_that_are_not_normed",
        "surrogates.c",
        "value[n] = sqrt((double)(2 * n + 1)) * value[n];",
        "value[n] = (double)(2 * n + 1) * value[n];",
        ORDINARY,
        "the polynomials of Legendre have the wrong length",
    ),
    PlantedError(
        "right_hand_sides_that_are_not_turned",
        "dense.c",
        "fine = reduce_columns(work, m, n, n + 1, vectors));",
        "fine = reduce_columns(work, m, n, n, vectors));",
        ORDINARY,
        "the reflections are not applied to the right-hand side",
    ),
    PlantedError(
        "pivots_that_are_not_compared",
        "elimination.c",
        "if (share > top) {",
        "if (share > 0.0 && best < 0) {",
        ORDINARY,
        "the first row is the pivot, however small its entry is",
    ),
    PlantedError(
        "pivots_in_units_of_their_own",
        "elimination.c",
        "size_of(row->at[0]) / row->scale",
        "size_of(row->at[0])",
        ORDINARY,
        "a row with large entries wins",
    ),
    PlantedError(
        "floats_with_an_imaginary_part",
        "complexes.h",
        "return (Complex){a - b.re, 0.0 - b.im};",
        "return (Complex){a - b.re, -b.im};",
        USERS,
        "Python before 3.14 returns 0.0 and not -0.0 there",
    ),
    PlantedError(
        "changes_of_another_unknown",
        "elimination.c",
        "right[round->order[k]] = one[k];",
        "right[k] = one[k];",
        ORDINARY,
        "the solution stays in the order of the elimination",
    ),
    PlantedError(
        "neighbours_that_are_gone_already",
        "sparse.c",
        "count += next != node && next != itself;",
        "count += next != itself;",
        SOLVERS,
        "an eliminated node still counts as a neighbour",
    ),
    PlantedError(
        "samples_that_consist_of_their_first_value",
        "replay.c",
        "room[shared] = PyFloat_AS_DOUBLE(next);",
        "room[shared] = done == 0 ? PyFloat_AS_DOUBLE(next) : room[shared];",
        LOOPS,
        "a record is repeated at the same point",
    ),
    PlantedError(
        "arguments_that_lie_on_each_other",
        "replay.c",
        "into += length < 0 ? 1 : length;",
        "into += 1;",
        RECORDS,
        "the numbers of the next argument take the places of a vector",
    ),
    PlantedError(
        "records_that_do_not_look_at_a_comparison",
        "replay.c",
        "case IF_LESS: ONLY_IF(x < y);",
        "case IF_LESS: ONLY_IF((x < y, 1));",
        RECORDS,
        "the path of another point is followed",
    ),
    PlantedError(
        "records_that_divide_by_zero",
        "replay.c",
        "EACH(if (y == 0.0) return UNSURE; v[o->out] = x / y);",
        "EACH(v[o->out] = x / y);",
        RECORDS,
        "an infinite number instead of an error",
    ),
    PlantedError(
        "records_of_functions_outside_of_their_domain",
        "replay.c",
        "if (!is_finite(x) || !is_finite(value)) return UNSURE;",
        "if (!is_finite(x)) return UNSURE;",
        RECORDS,
        "the logarithm of a negative number is a missing number and no error",
    ),
    PlantedError(
        "sweeps_that_visit_nodes_without_an_adjoint",
        "replay.c",
        "y == 0.0 ? x : x + y * v[o->third]);",
        "x + y * v[o->third]);",
        RECORDS,
        "zero times an infinite slope is a missing number",
    ),
    PlantedError(
        "recorded_sums_with_two_roundings",
        "replay.c",
        "if (count <= 2 || settled(s, c, a, (double)count, &rounded)) {",
        "if (count <= 6 || settled(s, c, a, (double)count, &rounded)) {",
        RECORDS,
        "the errors of the additions are lost",
    ),
    PlantedError(
        "records_that_are_never_compared",
        "replay.c",
        "if (COUNT_OF(self->uses) + 1 >= COUNT_OF(self->check_at) ||",
        "if (COUNT_OF(self->uses) + 1 >= COUNT_OF(self->check_at) + 100 ||",
        RECORDS,
        "a function that depends on something else is not found",
    ),
    PlantedError(
        "steps_whose_times_are_added_up",
        "replay.c",
        "const double after = start + (double)index * h;",
        "const double after = t + h;",
        RECORDS,
        "the rounding errors of the times add up",
    ),
    PlantedError(
        "events_without_a_look_inside_of_a_step",
        "replay.c",
        "dips(seen, (int)samples + 2))",
        "dips(seen, 0))",
        RECORDS,
        "a dip to zero and back is not seen",
    ),
    PlantedError(
        "events_with_slopes_of_the_step_before",
        "replay.c",
        "memcpy(k, l, sizeof(double) * (size_t)n);",
        "memcpy(k, k, sizeof(double) * (size_t)n);",
        RECORDS,
        "the slope at the end of a step is not the one at the start of the next",
    ),
    PlantedError(
        "steps_of_the_method_of_heun_with_one_slope",
        "replay.c",
        "new[i] = y[i] + half * (k[i] + q[i]);",
        "new[i] = y[i] + h * k[i];",
        RECORDS,
        "the method of Euler under another name",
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
        "case DIVIDE:\n        if (b == 0.0)\n            return 0;\n",
        "case DIVIDE:\n",
        PROGRAMS,
        "a division by zero gives a number instead of an error",
    ),
    PlantedError(
        "eigenvalues_below_the_normal_range",
        "kernels.h",
        "return x == 0.0 || fabs(*value) >= DBL_MIN;",
        "return 1;",
        ("test_kernels.Edges",),
        "some libraries of Windows do not round these numbers",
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
        "enclosures.h",
        "return below(s);",
        "return s;",
        ORDINARY,
        "the lower end of a sum lies above the exact sum",
    ),
    PlantedError(
        "interval_products_to_nearest",
        "enclosures.h",
        "return (Pair){below(lo), above(hi)};",
        "return (Pair){lo, hi};",
        ORDINARY,
        "a product of intervals does not contain all products",
    ),
    PlantedError(
        "interval_quotients_that_contain_zero",
        "enclosures.h",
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
        "degrees_without_the_last_nodes",
        "sparse.c",
        "neighbours += bits_in(row[k]);",
        "neighbours += k + 1 < words || words == 1 ? bits_in(row[k]) : 0;",
        SOLVERS,
        "a node has too few neighbours if there are more than 64 nodes",
    ),
    PlantedError(
        "joined_neighbours_that_stay",
        "sparse.c",
        "row[node / WORD] &= ~((uint64_t)1 << (node % WORD));",
        "row[node / WORD] &= ~(uint64_t)0;",
        SOLVERS,
        "an eliminated node still counts as a neighbour in the table of pairs",
    ),
    PlantedError(
        "a_matching_with_old_visits",
        "sparse_lu.c",
        "while (p < end && visited[index[p]] == turn)",
        "while (p < end && visited[index[p]] >= 0)",
        SOLVERS,
        "a search does not enter the rows of an earlier search",
    ),
    PlantedError(
        "patterns_without_the_diagonal",
        "sparse_lu.c",
        "int *at = list.at + list.size, many = joined(at, 0, &j, 1, mark, j);",
        "int *at = list.at + list.size, many = joined(at, 0, &j, 0, mark, j);",
        SOLVERS,
        "a column without entries is missing in the pattern",
    ),
    PlantedError(
        "pivots_with_the_largest_row",
        "sparse_lu.c",
        "if (size > best || (size == best && row < chosen)) {",
        "if (size > best || (size == best && row > chosen)) {",
        SOLVERS,
        "of two equal candidates the other one is taken",
    ),
    PlantedError(
        "pivots_that_ignore_the_threshold",
        "sparse_lu.c",
        "fabs(e->work[k]) >= e->threshold * best)",
        "fabs(e->work[k]) >= best)",
        SOLVERS,
        "a diagonal entry that is large enough is passed over",
    ),
    PlantedError(
        "columns_in_the_wrong_order",
        "sparse_lu.c",
        "for (int m = found - 1; m >= 0; m--) {\n            const int c = "
        "e->place[e->reach[m]];",
        "for (int m = 0; m < found; m++) {\n            const int c = "
        "e->place[e->reach[m]];",
        SOLVERS,
        "a column is used before it is complete",
    ),
    PlantedError(
        "ratios_of_the_candidate",
        "sparse_lu.c",
        "const double scale = candidate != 0.0 ? candidate : of_rows != 0.0 ? "
        "of_rows : column;",
        "const double scale = candidate != 0.0 ? candidate : column;",
        SOLVERS,
        "a pivot that only comes from other rows is compared with another number",
    ),
    PlantedError(
        "transposed_solutions_without_a_diagonal",
        "sparse_lu.c",
        "z[j] = s / diagonal[j];\n        }",
        "z[j] = s;\n        }",
        SOLVERS,
        "the last step of a transposed triangle is missing",
    ),
    PlantedError(
        "products_that_begin_with_old_numbers",
        "krylov.c",
        "for (Py_ssize_t i = 0; i < op->rows; i++)\n            y[i] = 0.0;",
        "for (Py_ssize_t i = 1; i < op->rows; i++)\n            y[i] = 0.0;",
        SOLVERS,
        "the first entry of a product by columns contains the one before",
    ),
    PlantedError(
        "a_loop_that_ignores_the_curvature",
        "krylov.c",
        "if (curvature <= 0.0) {",
        "if (curvature <= -1e300) {",
        SOLVERS,
        "a matrix that is not positive definite goes unnoticed",
    ),
    PlantedError(
        "a_preconditioner_that_may_be_anything",
        "krylov.c",
        "if (fine && !(fresh > 0.0)) {",
        "if (fine && fresh == 0.0) {",
        SOLVERS,
        "a preconditioner that is not positive definite goes unnoticed",
    ),
    PlantedError(
        "one_pass_instead_of_two",
        "krylov.c",
        "for (int again = 0; again <= twice; again++)",
        "for (int again = 0; again < 1 + 0 * twice; again++)",
        SOLVERS,
        "the second orthogonalization is left out",
    ),
    PlantedError(
        "a_small_pivot_that_is_kept",
        "krylov.c",
        "if (radius <= NO_PIVOT * whole) {",
        "if (radius <= 0.0 * whole) {",
        SOLVERS,
        "a singular matrix gives a solution with huge numbers",
    ),
    PlantedError(
        "a_correction_without_its_preconditioner",
        "krylov.c",
        ": all_moderate(sums, c->n) && apply(by, sums, c->update);",
        ": all_moderate(sums, c->n) && (memcpy(c->update, sums, sizeof(double) * "
        "(size_t)c->n), by != NULL);",
        SOLVERS,
        "the correction belongs to the preconditioned unknowns",
    ),
    PlantedError(
        "incomplete_pivots_of_any_size",
        "krylov.c",
        "fine = fine && fabs(m.value[middle]) > tolerance * scale;",
        "fine = fine && fabs(m.value[middle]) > 0.0 * tolerance * scale;",
        SOLVERS,
        "a pivot that the function refuses is accepted",
    ),
    PlantedError(
        "incomplete_roots_of_any_size",
        "krylov.c",
        "if (fine && !(pivot > least * shifted_entry)) {",
        "if (fine && !(pivot > 0.0 * least * shifted_entry)) {",
        SOLVERS,
        "a small root is accepted instead of a larger shift",
    ),
    PlantedError(
        "cycles_that_never_look",
        "krylov.c",
        "if (!go_on(&work, work_of(a) + (by == NULL ? 0.0 : work_of(by)) + vectors))",
        "if (!go_on(&work, 0.0 * vectors))",
        SOLVERS,
        "Ctrl-C waits until all steps are done",
    ),
    PlantedError(
        "columns_that_are_settled_without_a_bound",
        "exact.c",
        "if (!settled(s[l], c[l], a[l], (double)count, sums + first + l) &&",
        "if (!settled(s[l], c[l], 0.0 * a[l], (double)count, sums + first + l) &&",
        SUMS,
        "the last digits of eight sums side by side count as certain",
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
        "(uint64_t)(*exponent > 0) << 52;",
        "(uint64_t)1 << 52;",
        ORDINARY,
        "the smallest numbers get a digit that they do not have",
    ),
    PlantedError(
        "sums_that_are_never_freed",
        "moments.c",
        "    Py_XDECREF(total);\n",
        "",
        ("test_kernel_memory.NothingIsKept",),
        "every call keeps a large integer",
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
        "long_loops_that_never_look",
        "kernels.h",
        "return *work < between_looks || look(work);",
        "return *work < between_looks || work != NULL;",
        INTERRUPTS,
        "Ctrl-C waits until a large problem is solved",
    ),
    PlantedError(
        "one_long_loop_that_never_looks",
        "sparse.c",
        "if (!go_on(&done, (double)(f->operations - counted)))",
        "if (!go_on(&done, 0.0 * (double)(f->operations - counted)))",
        INTERRUPTS,
        "Ctrl-C waits until a large sparse matrix is factored",
    ),
    PlantedError(
        "checked_mode_that_does_not_check",
        "kernels.c",
        "function = now == CHECK ? self->function : NULL;",
        "function = now == OFF ? self->function : NULL;",
        ("test_kernels.Wrapper",),
        "the comparison with the Python function never happens",
    ),
    PlantedError(
        "interrupts_that_are_taken_back",
        "kernels.c",
        "    if (!PyErr_ExceptionMatches(PyExc_Exception) || "
        "PyErr_ExceptionMatches(PyExc_MemoryError))\n        return 0;\n"
        "    PyErr_Clear();\n",
        "    PyErr_Clear();\n",
        CALLED,
        "the user presses Ctrl-C, and the work starts again in Python",
    ),
    PlantedError(
        "solutions_that_go_on_after_an_interrupt",
        "flow.c",
        "                if (calls && PyErr_Occurred())\n                    return;\n",
        "",
        CALLED,
        "a function is called again although the user wants to stop",
    ),
    PlantedError(
        "operations_in_front_of_their_operands",
        "arrange.c",
        "if (--desk->waits[other] == 0 && desk->wanted[other] == part)",
        "if (--desk->waits[other] <= 1 && desk->wanted[other] == part)",
        RECORDS,
        "an operation reads a number that is not there yet",
    ),
    PlantedError(
        "calls_in_front_of_the_comparisons_that_guard_them",
        "arrange.c",
        "    return stays(o);\n",
        "    return 0;\n",
        RECORDS,
        "a function is called where its own comparison would have stopped it",
    ),
    PlantedError(
        "chains_with_a_record_that_does_not_hold",
        "chains.c",
        "    const int status = replay_at(density->paths, x, density->found);\n"
        "    if (status != 1)",
        "    const int status = replay_at(density->paths, x, density->found);\n"
        "    if (status < 0)",
        CHAINS,
        "the density of another branch is used",
    ),
    PlantedError(
        "chains_that_never_compare_with_the_function",
        "replay.c",
        "return COUNT_OF(paths->uses) + (unsigned long long)points < "
        "COUNT_OF(paths->check_at);",
        "return points > 0 && paths != NULL;",
        CHAINS,
        "a density that has changed is not noticed",
    ),
    PlantedError(
        "walks_that_learn_after_the_warm_up",
        "chains.c",
        "if (turn < plan.warmup && args[6] != Py_None)",
        "if (args[6] != Py_None)",
        CHAINS,
        "the proposals adapt for ever, and the chain has another law",
    ),
    PlantedError(
        "walks_with_an_old_factor",
        "chains.c",
        "        memcpy(lower, next, sizeof(*lower) * (size_t)size * (size_t)size);\n",
        "",
        CHAINS,
        "a new covariance is reported and the old one is used",
    ),
    PlantedError(
        "walkers_with_a_partner_that_moves",
        "chains.c",
        "const Py_ssize_t others = many - count, other = late ? 0 : middle;",
        "const Py_ssize_t others = middle, other = late ? middle : 0;",
        CHAINS,
        "a partner comes from the half that moves",
    ),
    PlantedError(
        "trees_that_turn_too_late",
        "chains.c",
        "const int going = half->going ? apart(chain, &tree->minus, &tree->plus) : 0;",
        "const int going = half->going;",
        CHAINS,
        "a trajectory goes on after it has turned",
    ),
    PlantedError(
        "trees_with_the_wrong_end",
        "chains.c",
        "!build(chain, direction < 0 ? &tree->minus : &tree->plus, "
        "direction, depth - 1, half))",
        "!build(chain, &tree->plus, direction, depth - 1, half))",
        CHAINS,
        "a trajectory backwards goes on from its first end",
    ),
    PlantedError(
        "large_sums_without_python",
        "chains.c",
        "        fine = moderate(x[i]) && moderate(y[i]);\n"
        "    if (fine && dot_rounded_once(x, y, size, value))",
        "        fine = 1;\n    if (fine && dot_rounded_once(x, y, size, value))",
        CHAINS,
        "the energy of a trajectory out of control is not a number",
    ),
    PlantedError(
        "slices_that_stay_at_their_last_try",
        "chains.c",
        "        if (!(left < right))\n            break;\n    }\n    x[k] = origin;\n",
        "        if (!(left < right))\n            break;\n    }\n",
        CHAINS,
        "a point that was refused is kept",
    ),
    PlantedError(
        "balancing_without_the_nearest_power",
        "spectra.c",
        "one > two ? 0.5 : one < two ? -0.5 : 0.0;",
        "0.0;",
        ORDINARY,
        "a scaling is rounded to the wrong power of two",
    ),
    PlantedError(
        "reflections_that_miss_a_column",
        "spectra.c",
        "!reflect_rows(form, &form->q, start, 1, share)",
        "!reflect_rows(form, &form->q, start, 8, share)",
        ORDINARY,
        "the first columns of the orthogonal matrix are not changed",
    ),
    PlantedError(
        "steps_without_the_rows_above",
        "spectra.c",
        "for (Py_ssize_t i = whole ? 0 : low; i <= last; i++) {",
        "for (Py_ssize_t i = low; i <= last; i++) {",
        ORDINARY,
        "the triangle is right only beside the active block",
    ),
    PlantedError(
        "steps_that_start_too_low",
        "spectra.c",
        "if (above <= EPSILON * fabs(a) * around)",
        "if (above <= 1e6 * EPSILON * fabs(a) * around)",
        ORDINARY,
        "an entry that is no rounding error is left out",
    ),
    PlantedError(
        "shifts_that_are_unusual_too_late",
        "spectra.c",
        "if (steps % UNUSUAL == 0) {",
        "if (steps % (UNUSUAL + 1) == 0) {",
        MATRICES,
        "a matrix with a cycle gets other steps than in Python",
    ),
    PlantedError(
        "limits_that_grow_too_early",
        "spectra.c",
        "limits[steps < 60 ? steps / 10 : 6]",
        "limits[steps < 30 ? steps / 5 : 6]",
        MATRICES,
        "eigenvalues that are equal to rounding get other steps than in Python",
    ),
    PlantedError(
        "blocks_with_the_sum_beside_them",
        "spectra.c",
        "one[k + 1] = b - c;",
        "one[k + 1] = b + c;",
        ORDINARY,
        "the entry beside two real eigenvalues is wrong",
    ),
    PlantedError(
        "vectors_behind_a_block",
        "spectra.c",
        "y[i - 1] = (s * y[i] - rest) / c;",
        "y[i - 1] = (s * y[i] + rest) / c;",
        ORDINARY,
        "a vector is wrong if a pair stands above and its first row is small",
    ),
    PlantedError(
        "vectors_that_grow_without_limit",
        "spectra.c",
        "if (top >= LARGE)",
        "if (top >= 0x1p1000)",
        MATRICES,
        "a vector with large numbers is not scaled back",
    ),
    PlantedError(
        "vectors_with_their_second_largest_part_real",
        "spectra.c",
        "        if (sizes[i] > sizes[*at])",
        "        if (sizes[i] >= sizes[*at])",
        ORDINARY,
        "of two parts of the same size the last one becomes real",
    ),
    PlantedError(
        "triangles_of_the_other_eigenvalue",
        "spectra.c",
        "rows[(k + 1) * n + j] = (Complex){by.real * y - by.sine * x, "
        "by.imaginary * y};",
        "rows[(k + 1) * n + j] = (Complex){by.real * y - by.sine * x, "
        "-by.imaginary * y};",
        ORDINARY,
        "a row beside a pair is the conjugate one",
    ),
    PlantedError(
        "equations_without_the_first_column",
        "triangles.c",
        "            if (j > 0)\n                rest = plus(",
        "            if (j > 1)\n                rest = plus(",
        ORDINARY,
        "the second column of a solution does not see the first one",
    ),
    PlantedError(
        "roots_with_a_missing_product",
        "triangles.c",
        "for (Py_ssize_t k = i + 1; nothing && k < j; k++)",
        "for (Py_ssize_t k = i + 1; nothing && k < j - 1; k++)",
        ORDINARY,
        "an entry of a root stays zero",
    ),
    PlantedError(
        "sums_without_their_factor",
        "triangles.c",
        "    if (count == 3 && real)\n        share.re = "
        "PyFloat_AS_DOUBLE(args[2]);\n    else if (!real)",
        "    if (!real)",
        ORDINARY,
        "a difference of matrices is their sum",
    ),
    PlantedError(
        "series_with_a_term_less",
        "dense.c",
        "for (Py_ssize_t k = 1; k <= terms; k++) {",
        "for (Py_ssize_t k = 1; k < terms; k++) {",
        ORDINARY,
        "the polynomial of an exponential has the wrong degree",
    ),
    PlantedError(
        "loss_of_the_last_square_alone",
        "dense.c",
        "lost = share > 1.0 ? lost * share : lost;",
        "lost = share > 1.0 ? share : lost;",
        ORDINARY,
        "an exponential forgets what earlier squares have lost",
    ),
    PlantedError(
        "units_of_an_exponential_upside_down",
        "dense.c",
        "units[i] + sign * units[j] + common",
        "sign * units[i] + units[j] + common",
        ORDINARY,
        "an exponential has the units of its transpose",
    ),
    PlantedError(
        "distance_of_the_diagonal_ignored",
        "dense.c",
        "if (fabs(s->distance[i]) < 0.5)",
        "if (fabs(s->distance[i]) < 0.0)",
        ORDINARY,
        "slow states of an exponential lose the digits of fast ones",
    ),
    PlantedError(
        "two_diagonals_that_drift",
        "dense.c",
        "s->distance[i] = s->next[i * (n + 1)] - 1.0;",
        "s->distance[i] = s->distance[i] + 0.0;",
        ORDINARY,
        "the two forms of a diagonal get errors of their own",
    ),
    PlantedError(
        "noise_from_half_of_the_product",
        "dense.c",
        "*entry = *entry + 0.5 * (moved[i * n + j] + moved[j * n + i]);",
        "*entry = *entry + moved[i * n + j];",
        ORDINARY,
        "the noise over a step is not symmetric",
    ),
    PlantedError(
        "load_for_the_whole_step",
        "dense.c",
        "-units[i] - units[j] - top - squarings",
        "-units[i] - units[j] - top",
        ORDINARY,
        "the load of a step is not divided with the time",
    ),
    PlantedError(
        "products_that_are_rounded_twice",
        "exact.c",
        "fma(a, b, -p) == rest_by_halves(p, a, b)",
        "(double)((long double)a * b - p) == rest_by_halves(p, a, b)",
        ORDINARY,
        "the function fma works like that of MinGW",
    ),
    PlantedError(
        "products_without_their_errors",
        "dense.c",
        "terms[(*count)++] = fma(a, b, -p);",
        "terms[(*count)++] = 0.0;",
        ORDINARY,
        "a residual is as wrong as with ordinary products",
    ),
    PlantedError(
        "products_too_small_for_an_error",
        "dense.c",
        "        fine &= fabs(p) > 0x1p-900 || a == 0.0 || b == 0.0;\n",
        "",
        MATRICES,
        "the error of a tiny product is not a double",
    ),
    PlantedError(
        "scores_of_the_next_rank",
        "convergence.c",
        "(Py_ssize_t)(2.0 * x[c * size + k]) - 2;",
        "(Py_ssize_t)(2.0 * x[c * size + k]) - 2 + (x[c * size + k] < 2.0);",
        DIAGNOSTICS,
        "the smallest draw has the score of another one",
    ),
    PlantedError(
        "indicators_without_their_limit",
        "convergence.c",
        "*value = *value <= limit ? 1.0 : 0.0;",
        "*value = *value < limit ? 1.0 : 0.0;",
        DIAGNOSTICS,
        "the draw at the limit counts as larger",
    ),
    PlantedError(
        "masked_arrays_that_are_read",
        "plain.c",
        'return strcmp(name, "numpy.ndarray") == 0 || '
        'strcmp(name, "array.array") == 0;',
        "return name != NULL && PyObject_CheckBuffer(object);",
        ("test_numbers_of_users.PublicFunctions",),
        "hidden numbers of a masked array become part of a result",
    ),
    PlantedError(
        "numbers_with_32_bits_in_a_list",
        "plain.c",
        "return plain_form(object, levels, "
        "numbers & IF_DOUBLE && !converted, changed);",
        "return plain_form(object, levels, 0 * converted, changed);",
        ("test_numbers_of_users.KernelsWithOtherNumbers",),
        "a kernel reads numbers that its function uses as they are",
    ),
    PlantedError(
        "first_number_without_a_look",
        "plain.c",
        "    if (numbers & BY_THE_FIRST && begins_with_float(object))",
        "    if (0 && begins_with_float(object))",
        ("test_numbers_of_users.KernelsWithOtherNumbers",),
        "a mixed list gives floats where the function returns other numbers",
    ),
    PlantedError(
        "arrays_without_their_steps",
        "plain.c",
        "entries(kind, at, view.shape[0], view.strides[0]);",
        "entries(kind, at, view.shape[0], view.itemsize);",
        ("test_numbers_of_users.PublicFunctions",),
        "every second number of an array is read as if it were every one",
    ),
    PlantedError(
        "complex_numbers_without_an_imaginary_part",
        "plain.c",
        "fine = fine && read_entry(kind, at + view.itemsize / 2, into + 1);",
        "into[1] = 0.0;",
        ("test_numbers_of_users.PublicFunctions",),
        "the transform of a complex array is that of its real part",
    ),
    PlantedError(
        "second_attempt_that_is_not_checked",
        "kernels.c",
        "    if (found != NULL && found != REFUSED && function != NULL &&\n"
        "        !confirmed(kernel->name, function, args, flags, names, found))\n"
        "        Py_CLEAR(found);\n    return found;\n}\n\n/* The same type of error",
        "    return found;\n}\n\n/* The same type of error",
        ("test_numbers_of_users.Refusals",),
        "the checked mode accepts every result for an array",
    ),
    PlantedError(
        "refusals_that_are_not_checked",
        "kernels.c",
        "raise_refusal(self, now == CHECK, args, flags, names);",
        "raise_refusal(self, 0, args, flags, names);",
        ("test_numbers_of_users.Refusals",),
        "the checked mode accepts every error",
    ),
    PlantedError(
        "matrices_that_are_refused_too_early",
        "dense.c",
        "return rest <= 0.0 ? NO_FACTOR : STOPPED;",
        "return NO_FACTOR;\n        if (rest < 1e-12)\n            return NO_FACTOR;",
        ("test_numbers_of_users.Refusals",),
        "a matrix with a small pivot counts as a matrix without a factor",
    ),
    PlantedError(
        "zeros_that_lose_their_order",
        "statistics.c",
        "                value = x[zero++];\n",
        "",
        ORDINARY,
        "a sorted sample has a zero of the other sign",
    ),
    PlantedError(
        "spread_around_the_first_mean",
        "statistics.c",
        "const double centre = first + rest / (double)n;",
        "const double centre = first + 0.0 * rest;",
        ORDINARY,
        "the variance has the error of the rounded mean",
    ),
    PlantedError(
        "comparison_that_ignores_types",
        "kernels.c",
        "    if (Py_TYPE(a) != Py_TYPE(b))\n        return 0;",
        "    if (Py_TYPE(a) != Py_TYPE(b))\n        return PyNumber_Check(b);",
        ("test_kernels.Wrapper",),
        "an integer counts as the same as a float",
    ),
    PlantedError(
        "guess_that_is_counted_from_zero",
        "elimination.c",
        ": state[i] + a * p[i] + b * q[i] + c * r[i] - start[i];",
        ": state[i] + a * p[i] + b * q[i] + c * r[i] - 0.0 * start[i];",
        ORDINARY,
        "the guess for the next step is a state and not a change",
    ),
    PlantedError(
        "comparison_with_a_list_that_has_changed",
        "kernels.c",
        "if (function == NULL)\n        return result_for(kernel, NULL, args",
        "if (1)\n        return result_for(kernel, function, args",
        THREADS,
        "the function that confirms a result reads the list later than the kernel",
    ),
    PlantedError(
        "comparison_of_an_object_with_a_changed_list",
        "kernels.h",
        "(kernel_mode() == CHECK ? copied(object, levels) : Py_NewRef(object))",
        "(kernel_mode() == OFF ? copied(object, levels) : Py_NewRef(object))",
        THREADS,
        "the same for programs, series, records and transforms",
    ),
    PlantedError(
        "kernel_that_looks_deeper_than_it_says",
        "elimination.c",
        '{"stage_round", run_stage_round, 4},',
        '{"stage_round", run_stage_round, 3},',
        THREADS,
        "lists inside of the arguments are not copied for a Python without its lock",
    ),
    PlantedError(
        "products_whose_error_lacks_a_part",
        "twofold.h",
        "                                a_low * b_low);",
        "                                0.0 * a_low * b_low);",
        ORDINARY,
        "the error of a product of two doubles is not exact",
    ),
    PlantedError(
        "logarithms_without_the_rest_of_the_table",
        "twofold.c",
        "table[1] + 2.0 * y.tail",
        "0.0 * table[1] + 2.0 * y.tail",
        ORDINARY,
        "the numbers of the table count as exact",
    ),
    PlantedError(
        "gamma_series_that_ends_early",
        "special.c",
        "#define SERIES_TOLERANCE 0x1p-56",
        "#define SERIES_TOLERANCE 0x1p-50",
        ORDINARY,
        "the last terms of a series are left out",
    ),
    PlantedError(
        "expansion_with_too_few_columns",
        "special.c",
        "if (power < 1e-22)",
        "if (power < 1e-12)",
        ORDINARY,
        "the expansion for large shapes ends too early",
    ),
    PlantedError(
        "upper_tail_as_a_difference",
        "special.c",
        "if (series && upper && a <= 0.8)",
        "if (series && upper && a <= 0.0)",
        ORDINARY,
        "a small upper tail is formed as one minus the lower one",
    ),
    PlantedError(
        "fraction_that_ends_one_step_early",
        "special.c",
        ">= 32) {\n                *value = 1.0 / fraction;",
        ">= 1) {\n                *value = 1.0 / fraction;",
        ORDINARY,
        "the continued fraction of the beta function stops too soon",
    ),
    PlantedError(
        "first_denominator_from_the_larger_part",
        "special.c",
        "const Twofold excess = x <= 0.5 ?",
        "const Twofold excess = x <= 1.0 ?",
        ORDINARY,
        "the rounded one of two complements counts as exact",
    ),
    PlantedError(
        "gamma_series_without_the_rest_of_its_argument",
        "special.c",
        "total += upper ? change : -change;",
        "total += 0.0 * change;",
        ORDINARY,
        "the rounding error of an argument stays in the exponent",
    ),
    PlantedError(
        "log_gamma_with_too_few_terms",
        "special.c",
        "(int)(sizeof log_gamma_series / sizeof *log_gamma_series) - 1;",
        "(int)(sizeof log_gamma_series / sizeof *log_gamma_series) - 9;",
        ORDINARY,
        "the series of the logarithm of the gamma function ends too early",
    ),
    PlantedError(
        "small_tail_as_a_difference_for_large_shapes",
        "special.c",
        "    if (lower > 0.5) {\n",
        "    if (lower > 2.0) {\n",
        ORDINARY,
        "the smaller tail of a law with a large shape is one minus the larger one",
    ),
    PlantedError(
        "search_with_another_tolerance",
        "laws.c",
        "const double tolerance = 2.0 * DBL_EPSILON * fabs(b) + 0.5e-30;",
        "const double tolerance = 4.0 * DBL_EPSILON * fabs(b) + 0.5e-30;",
        ORDINARY,
        "the search for a quantile ends at another point",
    ),
    PlantedError(
        "search_that_forgets_the_last_step",
        "laws.c",
        "                last = d;\n",
        "                last = step;\n",
        ORDINARY,
        "Brent's method compares with the wrong step",
    ),
    PlantedError(
        "smallest_extreme_from_the_wrong_side",
        "laws.c",
        "    case GUMBEL_MIN:\n    case EXCESS:\n",
        "    case EXCESS:\n",
        (*ORDINARY, *LAWS),
        "draws of a law for minima use the other tail",
    ),
    PlantedError(
        "short_interval_with_one_term_less",
        "laws.c",
        "k < 200 && small < 2",
        "k < 200 && small < 1",
        ORDINARY,
        "the series for the mass of a short interval ends early",
    ),
    PlantedError(
        "gauss_that_forgets_its_second_number",
        "twister.c",
        "    twister->has_spare = 1;\n    return",
        "    twister->has_spare = 0;\n    return",
        LAWS,
        "every number of gauss() uses two new uniform numbers",
    ),
    PlantedError(
        "seeds_that_are_always_long",
        "twister.c",
        "key[1] != 0 ? 2 : 1",
        "2",
        LAWS,
        "a small seed starts another sequence",
    ),
    PlantedError(
        "masses_with_a_rounded_distance",
        "counts.c",
        "dot_rounded_once(gap_terms, three, 3, &gap)",
        "dot_rounded_once(gap_terms, three, 2, &gap)",
        ORDINARY,
        "the distance of a count from the mean is rounded twice",
    ),
    PlantedError(
        "masses_with_the_other_formula",
        "counts.c",
        "if (fabs(v) < 0.25) {",
        "if (fabs(v) < 0.2) {",
        ORDINARY,
        "the deviance changes to its other formula too early",
    ),
    PlantedError(
        "inputs_without_their_correlation",
        "samples.c",
        "        latent = room;",
        "        latent = unit ? x : room;",
        ORDINARY,
        "points of the unit cube become independent inputs",
    ),
    PlantedError(
        "inputs_from_the_wrong_tail",
        "samples.c",
        "if (z > 0.0 && input->survival",
        "if (z > 2.0 && input->survival",
        ORDINARY,
        "a point above the median is found from the tail with fewer digits",
    ),
    PlantedError(
        "errors_of_a_law_that_nobody_sees",
        "samples.c",
        "    if (found == NULL)\n        return -1;\n    *value",
        "    if (found == NULL)\n        return PyErr_Clear(), 1;\n    *value",
        ORDINARY,
        "an error of a law becomes an input",
    ),
    PlantedError(
        "vectors_of_another_length",
        "samples.c",
        "PyTuple_GET_SIZE(point) != size)\n            Py_RETURN_FALSE;",
        "PyTuple_GET_SIZE(point) < size)\n            Py_RETURN_FALSE;",
        ORDINARY,
        "a point with too many coordinates counts as a vector",
    ),
    PlantedError(
        "outputs_that_are_no_numbers",
        "samples.c",
        "!isfinite(PyFloat_AS_DOUBLE(value)))\n                return 0;",
        "0.0 * PyFloat_AS_DOUBLE(value) == 1.0)\n                return 0;",
        RUNS,
        "a missing number goes into the results",
    ),
    PlantedError(
        "outputs_of_half_a_run",
        "samples.c",
        "for (int entering = 0; entering < 2; entering++)",
        "for (int entering = 1; entering < 2; entering++)",
        RUNS,
        "a run with one good output is entered twice",
    ),
    PlantedError(
        "runs_that_share_their_inputs",
        "samples.c",
        "PyObject *parameters = PyDict_Copy(pattern);",
        "PyObject *parameters = Py_NewRef(pattern);",
        RUNS,
        "a model that keeps what it got finds other numbers there later",
    ),
    PlantedError(
        "programs_that_cannot_be_stopped",
        "samples.c",
        "if (!PyErr_ExceptionMatches(PyExc_Exception))\n                break;",
        "",
        RUNS,
        "the end of the program counts as a failed run",
    ),
    PlantedError(
        "a_normal_number_that_is_lost",
        "twister.c",
        "return twister->has_spare ? Py_BuildValue",
        "return 0 ? Py_BuildValue",
        ORDINARY,
        "gauss forms two numbers, and the second one is not handed over",
    ),
    PlantedError(
        "strata_that_never_stay",
        "designs.c",
        "below(&twister, (uint32_t)k + 1)",
        "below(&twister, (uint32_t)k)",
        USED,
        "permutations without a fixed place are not all permutations",
    ),
    PlantedError(
        "nets_that_begin_at_another_point",
        "designs.c",
        "(uint64_t)net->skip ^ (uint64_t)net->skip >> 1;",
        "(uint64_t)net->skip;",
        ORDINARY,
        "the number of a point is not its Gray code",
    ),
    PlantedError(
        "points_at_the_end_of_the_interval",
        "designs.c",
        "row[i] = inside((double)((net.state[i] ^ shift[i]) + centre) * UNITS);",
        "row[i] = (double)((net.state[i] ^ shift[i]) + centre) * UNITS;",
        ORDINARY,
        "quantiles are infinite at zero",
    ),
    PlantedError(
        "digits_with_a_chance_of_their_own",
        "designs.c",
        "        if (*node == 0)\n",
        "        if (*node == 0 || k == 3)\n",
        ORDINARY,
        "two points with the same first digits lose their common stratum",
    ),
    PlantedError(
        "states_too_far_out",
        "designs.c",
        "bounded &= exponent < 709.0;",
        "bounded &= 1;",
        ORDINARY,
        "math.exp raises an error there",
    ),
    PlantedError(
        "rows_of_a_bootstrap_that_are_all_rows",
        "statistics.c",
        "right[k] = given[place[k]] - ya[k];",
        "right[k] = given[k] - ya[k];",
        ORDINARY,
        "an index mixes outputs of different rows",
    ),
    PlantedError(
        "sums_of_numbers_that_are_missing",
        "moments.c",
        "return *exponent != 0x7ff;",
        "return 1;",
        ("test_exact_spread",),
        "infinity gets a sum",
    ),
    PlantedError(
        "sums_that_begin_at_the_second_exponent",
        "moments.c",
        "first = exponent < first ? exponent : first;",
        "first = exponent < last ? exponent : first;",
        ("test_exact_spread",),
        "the numbers with the smallest exponent may stay behind",
    ),
    PlantedError(
        "remainders_with_the_sign_of_the_other_number",
        "replay.c",
        "else if ((y < 0.0) != (rest < 0.0))\n        rest += y;",
        "else if (0)\n        rest += y;",
        RECORDS,
        "the remainder of C and that of Python differ for negative numbers",
    ),
    PlantedError(
        "whole_quotients_that_are_not_corrected",
        "replay.c",
        "if (quotient - whole > 0.5)\n        whole += 1.0;",
        "",
        RECORDS,
        "a quotient below a whole number by its rounding error loses one",
    ),
    PlantedError(
        "recorded_sums_without_a_correction",
        "replay.c",
        "PLUS_TERM(total, rest, v[list[1 + k]]);",
        "total += v[list[1 + k]];",
        RECORDS,
        "the built-in sum carries the errors of its additions",
    ),
    PlantedError(
        "many_points_that_follow_the_path_of_another",
        "abreast.c",
        "case IF_LESS: KEEP_IF(x[l] < y[l]); break;",
        "case IF_LESS: break;",
        POINTS,
        "a comparison comes out in another way at one of 64 points",
    ),
    PlantedError(
        "many_points_that_divide_by_zero",
        "abreast.c",
        "            KEEP_IF(y[l] != 0.0);\n",
        "",
        POINTS,
        "an infinite number instead of an error",
    ),
    PlantedError(
        "many_points_outside_of_a_domain",
        "abreast.c",
        "fine = is_finite(x[l]) && is_finite(value);",
        "fine = is_finite(x[l]);",
        POINTS,
        "the logarithm of a negative number is a missing number and no error",
    ),
    PlantedError(
        "many_exact_sums_with_two_roundings",
        "abreast.c",
        "if (list[0] <= 2)\n                found[l] = s[l];",
        "found[l] = s[l];",
        POINTS,
        "the errors of the additions are lost",
    ),
    PlantedError(
        "many_sums_without_a_correction",
        "abreast.c",
        "EACH(PLUS_TERM(total[l], rest[l], x[l]));",
        "EACH(total[l] += x[l]);",
        POINTS,
        "the built-in sum carries the errors of its additions",
    ),
    PlantedError(
        "points_that_the_next_record_answers_again",
        "abreast.c",
        "for (int l = 0; l < count; l++)\n                    if (holds[l])",
        "for (int l = 0; l < count; l++)\n                    if (1)",
        POINTS,
        "a record writes results where it does not hold",
    ),
    PlantedError(
        "points_without_a_record_that_are_answered",
        "abreast.c",
        "            return start + l;",
        "            return size;",
        POINTS,
        "what was in the memory before is returned as a result",
    ),
    PlantedError(
        "points_that_share_what_differs",
        "abreast.c",
        "    default: found |= own[o->second];\n",
        "    default: break;\n",
        POINTS,
        "a function is not called again although its argument has changed",
    ),
    PlantedError(
        "points_that_move_only_up",
        "abreast.c",
        "        own[i] = (uint64_t)3 << (1 + 2 * p);\n",
        "        own[i] = (uint64_t)1 << (1 + 2 * p);\n",
        POINTS,
        "the functions at the lower point have the values of the centre",
    ),
    PlantedError(
        "centres_that_have_to_hold",
        "abreast.c",
        "if (!holds[l] && !(shared && l == 0))",
        "if (!holds[l])",
        POINTS,
        "points share a number that was not formed",
    ),
    PlantedError(
        "centres_that_were_needed",
        "abreast.c",
        "needless = shared && (mine & others) == others;",
        "needless = shared && (mine & others) != 0;",
        POINTS,
        "points share a zero in place of the result of a function",
    ),
    PlantedError(
        "differences_across_a_branch",
        "abreast.c",
        "        if (!holds[l])\n            return 0;\n",
        "",
        POINTS,
        "a side at which the record does not hold gives a slope",
    ),
    PlantedError(
        "one_point_more_than_there_are_places",
        "abreast.c",
        "    return count <= FEW ? FEW : ABREAST;\n",
        "    return count <= FEW + 1 ? FEW : ABREAST;\n",
        POINTS,
        "the last point writes into the numbers of the next operation",
    ),
    PlantedError(
        "outputs_that_are_not_finite",
        "replay.c",
        "if (!is_finite(batch->found[j * TOGETHER + k]))\n                return k;",
        ";",
        ("test_recorded_models",),
        "an infinite output of a model counts as a completed run",
    ),
    PlantedError(
        "fixed_parameters_in_another_place",
        "replay.c",
        "last[i * TOGETHER + k] = PyFloat_AS_DOUBLE(item);",
        "last[(batch->shared - 1 - i) * TOGETHER + k] = PyFloat_AS_DOUBLE(item);",
        ("test_recorded_models",),
        "two fixed parameters change their places",
    ),
    PlantedError(
        "bins_with_two_zeros",
        "bins.c",
        "const double number = x[k] + 0.0;",
        "const double number = x[k];",
        STUDIES,
        "minus zero is a value of its own",
    ),
    PlantedError(
        "bins_of_negative_numbers_that_go_down",
        "bins.c",
        "const Py_ssize_t place = negative ? wide - 1 - k : k;",
        "const Py_ssize_t place = k;",
        ORDINARY,
        "the keys are not in the order of the numbers",
    ),
    PlantedError(
        "sums_without_the_last_number",
        "dense.c",
        "    for (Py_ssize_t k = 0; fine && k < size; k++)\n        x[size + k] = 1.0;",
        "    for (Py_ssize_t k = 0; fine && k < size; k++)\n"
        "        x[size + k] = k + 1 < size;",
        ORDINARY,
        "the mean of a sample leaves out one observation",
    ),
    PlantedError(
        "resamples_that_are_drawn_the_other_way",
        "resampling.c",
        "    return way == CHOICES ?",
        "    return way != CHOICES ?",
        RESAMPLES,
        "a resample has other items than the methods of the generator give",
    ),
    PlantedError(
        "shuffles_that_start_again",
        "resampling.c",
        "        for (Py_ssize_t i = size - 1; i > 0; i--) {",
        "        for (Py_ssize_t i = 0; k > 0 && i < size; i++)\n"
        "            at[i] = PyTuple_GET_ITEM(order, i);\n"
        "        for (Py_ssize_t i = size - 1; i > 0; i--) {",
        RESAMPLES,
        "every shuffle starts with the given order instead of the last one",
    ),
    PlantedError(
        "shuffles_that_forget_the_last_order",
        "resampling.c",
        "        PyTuple_SET_ITEM(last, i, Py_NewRef(at[i]));",
        "        PyTuple_SET_ITEM(last, i, Py_NewRef(PyTuple_GET_ITEM(order, i)));",
        RESAMPLES,
        "the next part of a long run starts with another order",
    ),
    PlantedError(
        "pairs_of_a_point_with_itself",
        "pairs.c",
        "for (Py_ssize_t q = p + 1; q < size; q++) {",
        "for (Py_ssize_t q = p; q < size; q++) {",
        PAIRS,
        "the diagonal of the matrix enters the sum",
    ),
    PlantedError(
        "permutations_of_the_columns_only",
        "pairs.c",
        "EACH row[l] = b + place[k * LANES + l] * n;",
        "EACH row[l] = b + k * n;",
        PAIRS,
        "the rows of the matrix stay where they were",
    ),
    PlantedError(
        "gram_matrices_with_the_diagonal_added_twice",
        "pairs.c",
        "2.0 * pairs + (double)(n - 1) + 1.0;",
        "2.0 * pairs + (double)n + 1.0;",
        PAIRS,
        "the inner product is too large by one",
    ),
    PlantedError(
        "distances_with_one_square_missing",
        "pairs.c",
        "dot_rounded_once(room, ones, d, &value)",
        "dot_rounded_once(room, ones, d - 1, &value)",
        PAIRS,
        "the last coordinate does not count",
    ),
    PlantedError(
        "studies_that_go_on_with_other_numbers",
        "survey.c",
        "    if (done < size) {\n        survey->twister = before;",
        "    if (0) {\n        survey->twister = before;",
        STUDIES,
        "the point that Python has to run gets the random numbers of a later one",
    ),
    PlantedError(
        "studies_that_count_the_threshold_itself",
        "survey.c",
        "above += y[k] > limit;",
        "above += y[k] >= limit;",
        STUDIES,
        "an output equal to the threshold is not above it",
    ),
    PlantedError(
        "studies_with_an_infinite_output",
        "survey.c",
        "if (!isfinite(survey->found[j * CHUNK + k]))",
        "if (0)",
        STUDIES,
        "a run that failed enters the sums",
    ),
    PlantedError(
        "studies_without_correlations",
        "survey.c",
        "to_inputs(survey->inputs, survey->lower, own, 1,",
        "to_inputs(survey->inputs, NULL, own, 1,",
        STUDIES,
        "the inputs are independent",
    ),
    PlantedError(
        "studies_that_compare_another_point",
        "survey.c",
        "survey->last[i] = survey->x[i * CHUNK + done - 1];",
        "survey->last[i] = survey->x[i * CHUNK];",
        STUDIES,
        "the model is compared at another point than the one that is named",
    ),
    PlantedError(
        "differences_with_one_side",
        "samples.c",
        "k % 2 ? x[i] - x[size + i] : x[i] + x[size + i]",
        "k % 2 ? x[i] : x[i] + x[size + i]",
        ORDINARY,
        "the quotient is half of the derivative",
    ),
    PlantedError(
        "slopes_from_results_that_are_missing",
        "samples.c",
        "!isfinite(PyFloat_AS_DOUBLE(outcomes[k])))",
        "0)",
        ORDINARY,
        "a gradient with missing numbers instead of another method",
    ),
    PlantedError(
        "damping_that_ignores_its_lower_end",
        "fits.c",
        "        value = value + change > low ? value + change : low;\n",
        "        value = value + change;\n",
        ORDINARY,
        "a damping can fall below its lower bound",
    ),
    PlantedError(
        "steps_that_never_reach_the_radius",
        "fits.c",
        "        if (excess <= slack * radius) {\n",
        "        if (excess <= 0.0) {\n",
        ORDINARY,
        "a full step just outside of the radius is cut",
    ),
    PlantedError(
        "quotients_with_the_step_once",
        "fits.c",
        "PyFloat_FromDouble((upper - lower) / (2.0 * steps[k]))",
        "PyFloat_FromDouble((upper - lower) / steps[k])",
        ORDINARY,
        "central differences are twice as large",
    ),
    PlantedError(
        "cosines_without_their_sign",
        "fits.c",
        ("        if (fabs(found) > cosine)\n            cosine = fabs(found);\n"),
        ("        if (found > cosine)\n            cosine = found;\n"),
        ORDINARY,
        "a column that points against the residuals counts as orthogonal",
    ),
    PlantedError(
        "triangles_that_always_have_full_rank",
        "fits.c",
        (
            "            full &= fabs(upper[i * n + i]) > "
            "10.0 * (double)n * DBL_EPSILON * norms[i];\n"
        ),
        "",
        ORDINARY,
        "a step divides by the rounding error of a dependent column",
    ),
    PlantedError(
        "extrapolation_with_other_weights",
        "fits.c",
        "a.at[k] = (4.0 * b.at[k] - a.at[k]) / 3.0;",
        "a.at[k] = 2.0 * b.at[k] - a.at[k];",
        ORDINARY,
        "the leading error of a central difference is not removed",
    ),
    PlantedError(
        "rows_of_different_lengths",
        "fits.c",
        (
            "    if (length_of(object) != size)\n"
            "        return NULL;\n"
            "    PyObject *const *items = items_of(object);\n"
            "    for (Py_ssize_t k = 0; k < size; k++)\n"
            "        if (!PyFloat_CheckExact(items[k]) || !(fabs"
        ),
        (
            "    if (length_of(object) < size)\n"
            "        return NULL;\n"
            "    PyObject *const *items = items_of(object);\n"
            "    for (Py_ssize_t k = 0; k < size; k++)\n"
            "        if (!PyFloat_CheckExact(items[k]) || !(fabs"
        ),
        ORDINARY,
        "a vector that is too long is cut",
    ),
    PlantedError(
        "operations_that_look_like_other_paths",
        "replay.c",
        "Py_NewRef(status == UNSURE ? Py_True : Py_False)",
        "Py_NewRef(Py_False)",
        RECORDS,
        "a number that is too small for a kernel makes every point a new recording",
    ),
    PlantedError(
        "zeros_with_a_sign_among_the_entries",
        "stiff.c",
        "w->others[k] += 0.0;",
        "w->others[k] += -0.0;",
        STIFF,
        "the rows of Python have no zeros, so -0.0 comes back as 0.0",
    ),
    PlantedError(
        "a_guess_from_the_state_before",
        "stiff.c",
        "w->near_state, w->state, w->stages);\n}",
        "w->near_state, w->near_state, w->stages);\n}",
        STIFF,
        "the guess is counted from the begin of the last step",
    ),
    PlantedError(
        "a_rate_of_one_round",
        "stiff.c",
        "k == 1 ? quotient : sqrt(quotient * before_rate)",
        "quotient",
        STIFF,
        "the rate of the iteration is not the mean of the last two rounds",
    ),
    PlantedError(
        "a_trust_from_other_factors",
        "stiff.c",
        "        now->trust = 1.0;\n",
        "",
        STIFF,
        "new factors begin with the trust in the old ones",
    ),
    PlantedError(
        "a_second_look_after_a_refusal_only",
        "stiff.c",
        "size >= 1.0 && (now->refused || !now->has_near)",
        "size >= 1.0 && now->refused",
        STIFF,
        "the error of the first step is not looked at again",
    ),
    PlantedError(
        "steps_that_grow_after_a_refusal",
        "stiff.c",
        "    if (now->refused)\n        share = smaller(share, 1.0);\n",
        "",
        STIFF,
        "the step after a refused one is a longer one",
    ),
    PlantedError(
        "a_short_step_before_a_stop",
        "stiff.c",
        "    if (length < wanted)\n"
        "        next_length = larger(next_length, wanted);\n",
        "",
        STIFF,
        "the step that is cut at a stop also shortens the next ones",
    ),
    PlantedError(
        "a_mass_in_the_wrong_order",
        "stiff.c",
        "mass = p->mass == NULL ? 1.0 : p->mass[m];\n            const Py_ssize_t at = "
        "p->mass == NULL ? k : p->place[p->mass_column[m]];",
        "mass = p->mass == NULL ? 1.0 : p->mass[m];\n            const Py_ssize_t at = "
        "p->mass == NULL ? k : low + (m - first);",
        STIFF,
        "the entries of the mass stand side by side in the matrix",
    ),
    PlantedError(
        "factors_that_are_not_there",
        "stiff.c",
        "if (fresh || !w->ready) {",
        "if (fresh) {",
        STIFF,
        "a loop that goes on with a step length has no factors at its begin",
    ),
    PlantedError(
        "evaluations_that_count_twice",
        "stiff.c",
        "                w.now = saved;\n",
        "",
        STIFF,
        "the numbers of a try that Python repeats stay in the counts",
    ),
    PlantedError(
        "constraints_that_nobody_looks_at",
        "stiff.c",
        "look = found == MADE && pause && w.now.jacobians != derivatives;",
        "look = 0;",
        STIFF,
        "the loop goes on when the constraints have another derivative",
    ),
    PlantedError(
        "widths_of_the_first_state",
        "stiff.c",
        "larger(fabs(one[i]), fabs(two[i]))",
        "fabs(one[i])",
        STIFF,
        "the allowed error ignores the end of the step",
    ),
    PlantedError(
        "an_end_that_is_missed",
        "stiff.c",
        "const double time = length == left ? target : now->time + step;",
        "const double time = now->time + step;",
        STIFF,
        "the last step ends beside the stop by a rounding error",
    ),
    PlantedError(
        "values_that_leave_the_range",
        "stiff.c",
        "return status == 1 && all_moderate(into, paths->outputs) ? MADE : LEFT;",
        "return status == 1 ? MADE : LEFT;",
        STIFF,
        "an infinite value goes into the state",
    ),
    PlantedError(
        "half_of_what_is_left",
        "stiff.c",
        "wanted > 0.5 * left ? 0.5 * left : wanted",
        "wanted",
        STIFF,
        "a tiny last step follows",
    ),
    PlantedError(
        "a_scale_of_the_last_matrix",
        "elimination.c",
        "    row->scale = 0.0;\n",
        "",
        STIFF,
        "the pivots are compared in units of the matrix before",
    ),
    PlantedError(
        "places_that_are_lost",
        "elimination.c",
        "factor->tail, sizeof(Number) * (size_t)old_tails);",
        "factor->tail, sizeof(Number) * (size_t)(old_tails / 2));",
        STIFF,
        "more memory without all of the old entries",
    ),
    PlantedError(
        "products_of_constants_that_are_lost",
        "taylor.c",
        "if (k >= 0) /* else the product",
        "if (k > 0) /* else the product",
        TAYLOR,
        "the constant of a product is missing",
    ),
    PlantedError(
        "products_above_the_order_that_nobody_bounds",
        "taylor.c",
        "const Py_ssize_t from = order - i + 1;",
        "const Py_ssize_t from = order - i + 2;",
        TAYLOR,
        "the bound forgets the products one degree above the order",
    ),
    PlantedError(
        "rounding_errors_that_nobody_bounds",
        "taylor.c",
        "around_zero((beyond + rounding) * slack + 1e-300)",
        "around_zero(beyond * slack + 0.0 * rounding)",
        TAYLOR,
        "the bound of a product ignores the rounding of its coefficients",
    ),
    PlantedError(
        "rounding_errors_of_sums_that_nobody_bounds",
        "taylor.c",
        "const double lost = UNIT * size_from(total, rest, made);",
        "const double lost = 0.0 * size_from(total, rest, made);",
        TAYLOR,
        "the bound of a sum ignores the rounding of its coefficients",
    ),
    PlantedError(
        "vertices_that_nobody_looks_at",
        "taylor.c",
        "if (fabs(a) < 2.0 * fabs(b)) {",
        "if (fabs(a) < 0.5 * fabs(b)) {",
        TAYLOR,
        "a parabola is bounded by its ends although its vertex lies inside",
    ),
    PlantedError(
        "intervals_that_count_as_their_middle",
        "taylor.c",
        "if (fine && by.lo < by.hi) {",
        "if (fine && by.lo > by.hi) {",
        TAYLOR,
        "a model times an interval is the model times a number",
    ),
    PlantedError(
        "intervals_that_shift_by_their_middle",
        "taylor.c",
        "product(difference(by, point(middle)), point(sign)));",
        "point(0.0));",
        TAYLOR,
        "a model plus an interval is the model plus a number",
    ),
    PlantedError(
        "remainders_that_do_not_multiply",
        "taylor.c",
        "        rest = sum(rest, product(a->rest, b->rest));\n",
        "",
        TAYLOR,
        "the product of both remainders is missing",
    ),
    PlantedError(
        "sums_in_the_other_order",
        "taylor.c",
        "const int turned = a.series.count > b.series.count;",
        "const int turned = 0;",
        ORDINARY,
        "the last bits of a coefficient differ from those of Python",
    ),
    PlantedError(
        "zeros_among_the_terms",
        "taylor.c",
        "if (room[k] == 0.0 || (k > 0",
        "if ((k > 0",
        SPOILED,
        "terms with the coefficient zero vanish that Python keeps",
    ),
    PlantedError(
        "memory_of_large_bases_that_is_lost",
        "taylor.c",
        "    if (pairs != few)\n        PyMem_Free(pairs);\n    *found = total;",
        "    *found = total;",
        TAYLOR,
        "bounds with more than 16 variables lose memory",
    ),
    PlantedError(
        "gradients_that_nobody_formed",
        "chains.c",
        "density->outside += outside;",
        "density->outside += 0 * outside;",
        CHAINS,
        "points without a density count as evaluations of the gradient",
    ),
    PlantedError(
        "deviations_below_the_normal_range",
        "statistics.c",
        "isfinite(scale) ? x[k] * scale : ldexp(x[k], -*exponent);",
        "x[k] * scale;",
        ENDS,
        "the spread of numbers that differ by less than 2^-1024 is zero",
    ),
    PlantedError(
        "products_with_a_bound_that_vanishes",
        "dense.c",
        "weight[i] * largest[j] * units",
        "weight[i] * units * largest[j]",
        SUMS,
        "tiny numbers times large ones: the last digit counts as certain",
    ),
    PlantedError(
        "solves_with_a_bound_that_vanishes",
        "dense.c",
        "weight * largest[j] * units",
        "weight * units * largest[j]",
        SUMS,
        "the same in a triangular system with eight right-hand sides",
    ),
    PlantedError(
        "zeros_as_pivots",
        "sparse_lu.c",
        " && e->work[k] != 0.0 &&\n",
        " &&\n",
        ("test_sparse_lu",),
        "a zero on the diagonal is a pivot if the threshold underflows",
    ),
)
#: These change nothing as long as the interpreter has a global lock.
ERRORS_WITHOUT_LOCK: tuple[PlantedError, ...] = (
    PlantedError(
        "arguments_that_are_not_copied",
        "tables.c",
        "if (levels == 0 || (!list",
        "if (levels >= 0 || (!list",
        THREADS,
        "a list is read while another thread empties it",
    ),
    PlantedError(
        "rows_that_are_not_copied",
        "tables.c",
        "copied(item, levels - 1);",
        "copied(item, 0);",
        THREADS,
        "a row is read while another thread empties it",
    ),
    PlantedError(
        "signals_that_are_not_copied",
        "transforms.c",
        "own_copy(values, 1)",
        "own_copy(values, 0)",
        THREADS,
        "a transform reads a list while another thread empties it",
    ),
    PlantedError(
        "calls_that_are_counted_once_for_two_threads",
        "kernels.h",
        "((void)_Py_atomic_add_uint64((uint64_t *)(void *)&(counter), "
        "(uint64_t)(more)))",
        "((void)((counter) += (unsigned long long)(more)))",
        THREADS,
        "two threads count at the same time, and one call is lost",
    ),
    PlantedError(
        "records_that_two_threads_move",
        "replay.c",
        "#ifndef Py_GIL_DISABLED\n    if (paths->records == known && ",
        "#ifdef Py_GIL_DISABLED\n    if (paths->records == known || ",
        THREADS,
        "the order of the records changes while another thread goes through them",
    ),
    PlantedError(
        "module_that_brings_the_lock_back",
        "kernels.c",
        "if (PyUnstable_Module_SetGIL(module, Py_MOD_GIL_NOT_USED) < 0)",
        "if (module == NULL)",
        THREADS,
        "all threads of the program wait for each other as soon as a kernel is used",
    ),
)


class Workshop:
    """Compiles the files of ``native/`` in a temporary folder.

    Attributes:
        folder: Where everything is written.

    """

    def __init__(
        self, folder: Path, flags: Sequence[str] = ("-O1",), compiler: str = ""
    ) -> None:
        """Copy the sources and compile all of them."""
        self.folder = folder
        self.sources = folder / "native"
        shutil.copytree(NATIVE, self.sources)
        include = sysconfig.get_path("include")
        self._compiler = compiler or os.environ.get("CC", "cc")
        self._own = list(flags)
        self._flags = ["-std=c11", "-ffp-contract=off", "-fPIC", f"-I{include}", *flags]
        self._objects = {
            path.name: self._compile(path.name, folder / f"{path.stem}.o")
            for path in sorted(self.sources.glob("*.c"))
        }

    def _run(self, *command: str) -> None:
        """Run the compiler and show what it says if it fails."""
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode:
            raise RuntimeError(f"{' '.join(command)}\n{done.stderr[-2000:]}")

    def library(self, name: str) -> str:
        """Return the path of a library of the compiler."""
        command = [self._compiler, f"-print-file-name={name}"]
        return subprocess.run(
            command, capture_output=True, text=True, check=True
        ).stdout.strip()

    def _compile(self, name: str, target: Path) -> Path:
        """Compile one file of the folder."""
        source = str(self.sources / name)
        self._run(self._compiler, *self._flags, "-c", source, "-o", str(target))
        return target

    def module(self, name: str, *more: str) -> Path:
        """Link the present objects, and more of them."""
        target = self.folder / f"{name}{sysconfig.get_config_var('EXT_SUFFIX')}"
        objects = [*map(str, self._objects.values()), *more]
        self._run(
            self._compiler, *self._own, "-shared", *objects, "-o", str(target), "-lm"
        )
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

    def with_other_functions(self, names: Sequence[str]) -> Path:
        """Return a module in which functions of the C library return other numbers."""
        lines = ['#include "native/kernels.h"']
        for name in names:
            if name == "fma":  # As in the library of MinGW, which rounds twice
                lines.append(
                    "static inline double other_fma(double a, double b, double c) "
                    "{ return (double)((long double)a * b + c); }"
                )
                continue
            two = name in ("pow", "atan2")
            taken, given = ("double a, double b", "a, b") if two else ("double a", "a")
            lines.append(
                f"static inline double other_{name}({taken}) {{ "
                f"const double y = {name}({given}); "
                "return y - y == 0.0 && y != 0.0 ? nextafter(y, HUGE_VAL) : y; }"
            )
        lines += [f"#define {name} other_{name}" for name in names]
        label = f"other_{'_'.join(names)}"[:40]
        header = self.folder / f"{label}.h"
        header.write_text("\n".join(lines) + "\n", encoding="utf-8")
        used = re.compile(rf"\b({'|'.join(names)})\b")
        before, flags = dict(self._objects), self._flags
        try:
            self._flags = [*flags, "-include", str(header)]
            for path in sorted(self.sources.glob("*.c")):
                if used.search(path.read_text(encoding="utf-8")):
                    target = self.folder / f"{label}_{path.stem}.o"
                    self._objects[path.name] = self._compile(path.name, target)
            return self.module(label)
        finally:
            self._objects, self._flags = before, flags


def run_tests(
    module: Path,
    tests: Sequence[str],
    timeout: float,
    driver: str = TESTS,
    launcher: Sequence[str] = (),
    **more: str,
) -> tuple[int, str]:
    """Run tests with a compiled module; return the exit status and the main line."""
    paths = (str(ROOT / "src"), str(ROOT / "tests"))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), **more}
    env.pop("UNCERTIS_KERNELS", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        done = subprocess.run(
            [*launcher, sys.executable, "-c", LOAD + driver, str(module), *tests],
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
    # A report about addresses or undefined behaviour need not end the process.
    reports = [x for x in lines if re.match(r"==\d+==|.*runtime error", x)]
    if reports:
        return done.returncode or 4, reports[0]
    found = [x for x in lines if x.startswith(("FAIL:", "ERROR:", "REFUSED"))]
    return done.returncode, (found or lines or [""])[0]


def planted(only: str, group: bool, listed: bool, timeout: float) -> int:
    """Return 1 if a planted error is not found."""
    without_lock = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    if group and not without_lock:
        print("this Python has a global lock")
        return 1
    known = () if group else ERRORS
    if without_lock or listed:
        known = (*known, *ERRORS_WITHOUT_LOCK)
    chosen = [error for error in known if only in error.name]
    if listed:
        for error in chosen:
            print(f"{error.name:44s} {error.file:14s} {error.meaning}")
        return 0
    survived = 0
    with tempfile.TemporaryDirectory(prefix="kernels_") as folder:
        workshop = Workshop(Path(folder))
        tests = list(dict.fromkeys(t for error in chosen for t in error.tests))
        unchanged = workshop.module("unchanged")
        status, line = run_tests(unchanged, tests, timeout)
        if status:
            print(f"the tests fail without a planted error: {line}")
            return 1
        _, left = run_tests(unchanged, (), timeout, LEFT)
        for error in chosen:
            started = time.perf_counter()
            module = workshop.changed(error)
            # Two threads do not meet every time, and seldom on a busy machine.
            for _ in range(4 if error in ERRORS_WITHOUT_LOCK else 1):
                status, line = run_tests(
                    module, error.tests, timeout, LEFT_TO_PYTHON=left
                )
                if status:
                    break
            seconds = time.perf_counter() - started
            survived += status == 0
            verdict = "found   " if status else "SURVIVED"
            text = f"{verdict} {error.name:44s} {seconds:5.1f} s  {line[:90]}"
            print(text, flush=True)
    print(f"{len(chosen) - survived} of {len(chosen)} planted errors were found")
    return int(survived > 0)


def memory(timeout: float) -> int:
    """Return 1 if the checks of the compiler report anything while the tests run.

    Python takes its memory from the C library here, so that every object has borders of
    its own. Without the global lock it cannot, and only the other checks are left.
    """
    without_lock = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    checks = "address,undefined,float-cast-overflow,float-divide-by-zero"
    flags = ["-O1", "-g", "-fno-omit-frame-pointer", f"-fsanitize={checks}"]
    failed = 0
    for own in ("-DUNCERTIS_ONE_VERSION", "-march=native"):
        with tempfile.TemporaryDirectory(prefix="kernels_") as folder:
            workshop = Workshop(
                Path(folder), [*flags, "-fno-sanitize-recover=undefined", own], "gcc"
            )
            libraries = map(workshop.library, ("libasan.so", "libubsan.so"))
            status, line = run_tests(
                workshop.module("checked"),
                ALL_TESTS,
                timeout,
                LD_PRELOAD=" ".join(libraries),
                PYTHONMALLOC="default" if without_lock else "malloc",
                # Python itself keeps some memory until the end.
                ASAN_OPTIONS="detect_leaks=0",
            )
        failed += status != 0
        print(f"REPORT   {own}: {line}" if status else f"clean    {own}", flush=True)
    return int(failed > 0)


def unwritten(samples: int, timeout: float) -> int:
    """Return 1 if Valgrind sees a kernel use memory that nobody has written.

    The checks of the compiler do not see that, and a test sees it only by chance. An
    error of this kind is planted and has to be found, or the run would prove nothing.
    """
    if shutil.which("valgrind") is None:
        print("there is no valgrind")
        return 1
    launcher = ("valgrind", "-q", "--error-exitcode=9", "--num-callers=6")
    with tempfile.TemporaryDirectory(prefix="kernels_") as folder:
        workshop = Workshop(Path(folder), ("-O2", "-g"))
        runs = [
            run_tests(module, given, timeout, CALLS, launcher, PYTHONMALLOC="malloc")
            for module, given in (
                (workshop.module("unchanged"), ("", str(samples))),
                (workshop.changed(UNWRITTEN), UNWRITTEN.tests),
            )
        ]
    (status, line), (planted_status, planted_line) = runs
    print(f"{'REPORT  ' if status else 'clean   '} {line}")
    verdict = "found   " if planted_status else "SURVIVED"
    print(f"{verdict} {UNWRITTEN.name}  {planted_line}")
    return int(status != 0 or planted_status == 0)


def races(timeout: float) -> int:
    """Return 1 if two threads use the same memory of the kernels at the same time.

    Reports in which only the interpreter occurs are not about the kernels. A race is
    planted and has to be found, or the run would prove nothing.
    """
    built = sysconfig.get_config_var("CONFIG_ARGS") or ""
    if "--with-thread-sanitizer" not in built or "--disable-gil" not in built:
        print("needs a Python built with --disable-gil --with-thread-sanitizer")
        return 1
    names = {path.name for path in NATIVE.glob("*.[ch]")}
    race = next(e for e in ERRORS_WITHOUT_LOCK if e.file == "kernels.h")
    # The function that chooses a version for the processor runs before the checks do.
    flags = ("-O1", "-g", "-fsanitize=thread", "-DUNCERTIS_ONE_VERSION")
    found: list[tuple[int, str, set[str]]] = []
    with tempfile.TemporaryDirectory(prefix="kernels_") as folder:
        workshop = Workshop(Path(folder), flags)
        for name, module, tests in (
            ("unchanged", workshop.module("unchanged"), WITH_THREADS),
            (race.name, workshop.changed(race), ("test_kernel_threads.SharedObjects",)),
        ):
            log = Path(folder) / f"report_{name}"
            status, line = run_tests(
                *(module, tests, timeout),
                TSAN_OPTIONS=f"log_path={log} exitcode=0 history_size=5",
            )
            text = "".join(p.read_text() for p in Path(folder).glob(f"{log.name}.*"))
            places = {
                f"{Path(match[1]).name}:{match[2]}"
                for report in text.split("==================")
                for match in re.finditer(r"#\d+ \S+ (\S+):(\d+)", report)
                if "data race" in report and Path(match[1]).name in names
            }
            found.append((status, line, places))
    (status, line, places), (_, _, planted_places) = found
    if status or places:
        print("REPORT  ", line if status else ", ".join(sorted(places)))
    else:
        print("clean   ", len(WITH_THREADS), "groups of tests that start threads")
    print("found   " if planted_places else "SURVIVED", race.name)
    return int(status != 0 or bool(places) or not planted_places)


def careless(compiler: str, timeout: float) -> bool:
    """Return whether a build with unsafe options does harm.

    ``-ffast-math`` has to stop the compiler. It also makes the linker add a file that
    lets the processor replace small numbers by zero, for the whole process. The library
    has to take that back when it loads such a module.
    """
    with tempfile.TemporaryDirectory(prefix="kernels_") as folder:
        try:
            Workshop(Path(folder) / "unsafe", ("-O2", "-ffast-math"), compiler)
            stopped = False
        except RuntimeError as error:
            stopped = "IEEE 754" in str(error)
        workshop = Workshop(Path(folder) / "safe", ("-O2",), compiler)
        module = workshop.module("flushing", workshop.library("crtfastmath.o"))
        status, line = run_tests(module, (), timeout, STATE)
    print(f"{compiler} -ffast-math: {'refused' if stopped else 'ACCEPTED'}")
    print(f"{compiler} with the start code of -ffast-math: {line}", flush=True)
    return status != 0 or not stopped


def compilers(timeout: float) -> int:
    """Return 1 if a compiler or a level of optimization changes a result."""
    failed = built = harm = 0
    for compiler in ("gcc", "clang"):
        if shutil.which(compiler) is None:
            print(f"there is no {compiler}")
            continue
        harm += careless(compiler, timeout)
        for level in ("-O0", "-O1", "-O2", "-O3"):
            for own in ((), ("-march=native",), ("-DUNCERTIS_ONE_VERSION",)):
                with tempfile.TemporaryDirectory(prefix="kernels_") as folder:
                    flags = [level, *own, "-Wall", "-Wextra", "-Werror", *QUIET]
                    workshop = Workshop(Path(folder), flags, compiler)
                    module = workshop.module("built")
                    status, line = run_tests(module, SHORT_TESTS, timeout)
                built += 1
                failed += status != 0
                verdict = f"DIFFERENT ({line[:80]})" if status else "the same"
                print(f"{compiler} {level} {' '.join(own)}: {verdict}", flush=True)
    print(f"{built - failed} of {built} modules return the bits of Python")
    return int(failed > 0 or harm > 0 or not built)


def search(name: str, sources: tuple[str, ...], *options: float) -> int:
    """Return the exit status of a program that tries to refute a rule."""
    with tempfile.TemporaryDirectory(prefix="kernels_") as folder:
        program = str(Path(folder) / name)
        files = [NATIVE / "tests" / f"{name}.c", *(NATIVE / s for s in sources)]
        command = [os.environ.get("CC", "cc"), "-O2", "-ffp-contract=off"]
        command += [f"-I{NATIVE}", *map(str, files), "-lm", "-o", program]
        subprocess.run(command, check=True)
        return subprocess.run([program, *map(str, options)]).returncode


def functions(samples: int, timeout: float) -> int:
    """Return 1 if kernels would return other bits than Python on another system."""
    text = (NATIVE / "powers.c").read_text(encoding="utf-8")
    names = [*re.findall(r"\(\*volatile const library_(\w+)\)", text), "fma"]
    failed = 0
    with tempfile.TemporaryDirectory(prefix="kernels_") as folder:
        workshop = Workshop(Path(folder))
        runs = [((name,), (name, str(samples)), DEPENDENT) for name in names]
        everything = (*names, *OTHER_FUNCTIONS)
        runs += [(everything, (test,), TESTS) for test in WITH_FUNCTIONS]
        for changed, given, driver in runs:
            module = workshop.with_other_functions(changed)
            status, line = run_tests(module, given, timeout, driver)
            failed += status != 0
            line = line if status or driver == DEPENDENT else ""
            verdict = "REPORT  " if status else "clean   "
            print(f"{verdict} {given[0]:26s} {line}".rstrip(), flush=True)
    return int(failed > 0)


def main(arguments: list[str] | None = None) -> int:
    """Run one of the checks and return its exit status."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--timeout", type=float, default=900.0, help="seconds per run")
    checks = parser.add_subparsers(dest="check", required=True)
    of_planted = checks.add_parser("planted", help="errors in the C files")
    of_planted.add_argument("--only", default="", help="names that contain this")
    of_planted.add_argument("--list", action="store_true", help="print the names only")
    of_planted.add_argument(
        "--without-lock",
        action="store_true",
        help="only those that need a Python without the global lock",
    )
    checks.add_parser("memory", help="addresses and undefined behaviour")
    of_unwritten = checks.add_parser("unwritten", help="read before written (Valgrind)")
    of_unwritten.add_argument("--samples", type=int, default=25, help="per kernel")
    checks.add_parser("races", help="what two threads do at the same time")
    checks.add_parser("compilers", help="GCC and Clang at all levels")
    of_functions = checks.add_parser("functions", help="another C library")
    of_functions.add_argument("--samples", type=int, default=40, help="per kernel")
    of_sums = checks.add_parser("sums", help="search for a wrong rounding")
    of_sums.add_argument("--millions", type=float, default=1.0, help="random sums")
    of_sums.add_argument("--digits", type=int, default=5, help="largest small format")
    of_powers = checks.add_parser("powers", help="search for a wrong square or cube")
    of_powers.add_argument("--millions", type=float, default=20.0, help="numbers")
    options = parser.parse_args(arguments)
    if options.check == "planted":
        return planted(
            options.only, options.without_lock, options.list, options.timeout
        )
    if options.check == "memory":
        return memory(options.timeout)
    if options.check == "unwritten":
        return unwritten(options.samples, options.timeout)
    if options.check == "races":
        return races(options.timeout)
    if options.check == "compilers":
        return compilers(options.timeout)
    if options.check == "functions":
        return functions(options.samples, options.timeout)
    if options.check == "powers":
        return search("powers", (), options.millions)
    return search("verify", ("exact.c",), options.millions, options.digits)


if __name__ == "__main__":
    sys.exit(main())
