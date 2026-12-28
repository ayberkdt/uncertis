"""The benchmark cases of the computing core as tests (ADR-0699 to ADR-0710).

Times depend on the machine, so ``benchmarks/computing_core.py`` measures them, and no
test does. What can be tested is that a result does not depend on the kernels, and
that the kernels are used where they are meant to be: a caller that starts to pass
other types would make the library slower without any wrong result.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
import warnings
from pathlib import Path
from typing import Any

from uncertis.core import kernels
from uncertis.core.kernels import kernel_report, use_kernels

PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "computing_core.py"
#: What has to be used, by the first part of the name of a case or by the whole name.
EXPECTED = {
    "autodiff/recorded_value": {"program"},
    "autodiff/recorded_hessian": {"program"},
    "dense/svd/6": {"_rotated_columns"},
    "dense/householder_qr/6": {"_reflected_columns"},
    "filters/ensemble_transform": {"symmetric_eigen", "matmul"},
    "filters/particles": {"solve_lower_many"},
    "many/inverse_30": {"_lu_solve_many_with_floor"},
    "many/points_4_500": {"solve_lower_many"},
    "many/positive_30": {"cholesky_solve_many"},
    "models/gaussian_process_fit": {"_likelihood_parts", "_kernel_rows"},
    "models/gaussian_process_predict": {"_cross_covariance"},
    "models/kalman_filter": {"sandwich", "cholesky", "cholesky_solve_many"},
    "ode/taylor": {"flow"},
    "recorded/many_orbits": {"flow"},
    "recorded/orbit_fixed_steps": {"steps"},
    "recorded/fall": {"steps"},
    "recorded/regression_gradient": {"record"},
    "recorded/schools_gradient": {"record"},
    "recorded/schools_sampling": {"record"},
    "sparse/cholesky_1600": {"_cholesky_values", "_triangular_solve", "_patterns"},
    "sparse/ldl_300": {"_ldl_values"},
    "sparse/matvec_3600": {"_slice_sums", "_spread_sums"},
    "stats/exact_moments_10000": {"_exact_sums"},
    "transforms/fft_1000": {"transform"},
    "transforms/fft_prime_1009": {"transform"},
    "transforms/rfft_1024": {"transform"},
    "verified/flow": {"interval_dot", "interval_product"},
    "verified/solve": {"interval_dot", "interval_product"},
}


def load() -> Any:
    """Return the benchmark as a module, with all of its cases."""
    spec = importlib.util.spec_from_file_location("computing_core_cases", PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module._dense_cases()
    return module


@unittest.skipIf(
    kernels.compiled_module("wrap") is None, "the compiled kernels are not built"
)
class Cases(unittest.TestCase):
    """Every case once in every mode."""

    def test_results_and_kernels(self) -> None:
        """The digests agree, no kernel steps aside, the expected ones are used."""
        benchmark = load()
        excluded = set(kernel_report().excluded)
        self.assertLessEqual(set(EXPECTED), set(benchmark.CASES))
        for name, prepare in sorted(benchmark.CASES.items()):
            with self.subTest(case=name), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with use_kernels("off"):
                    expected = benchmark.digest(prepare()())
                with use_kernels("on"):
                    call = prepare()
                    before = dict(kernel_report().calls)
                    found = benchmark.digest(call())
                    after = kernel_report().calls
                self.assertEqual(found, expected)
                changed = {
                    kernel: tuple(
                        new - old
                        for new, old in zip(
                            counts, before.get(kernel, (0, 0)), strict=True
                        )
                    )
                    for kernel, counts in after.items()
                }
                aside = [kernel for kernel, (_, passed) in changed.items() if passed]
                if name == "recorded/schools_sampling":
                    # The numbers that write down what happens to them are no floats.
                    aside.remove("uncertis.core.validation.require_finite_real")
                if name != "models/gaussian_process_fit":
                    # Its optimizer tries parameters whose matrix is not definite. That
                    # is an error, and errors belong to Python.
                    self.assertEqual(aside, [])
                used = {
                    k.rsplit(".", 1)[-1] for k, (taken, _) in changed.items() if taken
                }
                expected_kernels = EXPECTED.get(name, set())
                self.assertLessEqual(expected_kernels - excluded, used)
                with use_kernels("check"):
                    self.assertEqual(benchmark.digest(prepare()()), expected)


if __name__ == "__main__":
    unittest.main()
