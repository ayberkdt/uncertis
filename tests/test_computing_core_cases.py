"""The benchmark cases of the computing core as tests (ADR-0699 to ADR-0767).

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
    "inference/langevin": {"_drift_and_noise_from_state", "record"},
    "inference/metropolis": {"_walk_from_state", "record"},
    "inference/no_u_turn": {"_stretch_from_state", "record"},
    "inference/program": {"_stretch_from_state", "record"},
    "inference/slices": {"_sweeps_from_state", "record"},
    "inference/walkers": {"_stretch_moves_from_state", "record"},
    "input/array_eigen_20": {"symmetric_eigen"},
    "input/array_sample_5000": {"_squared_spread", "_sorted_floats"},
    "input/array_solve_30": {"_lu_solve_with_floor"},
    "input/array_transform_4096": {"transform"},
    "input/smooth_process_fit": {"_likelihood_parts", "_kernel_rows"},
    "input/whole_numbers": {"matmul"},
    "laws/normal_draws": {"_law_draws"},
    "laws/probabilities": {
        *("_mass_between", "regularized_beta_pair"),
        *("regularized_gamma_p", "regularized_gamma_q"),
    },
    **{
        f"laws/{law}_quantiles": {"_law_inverse"}
        for law in ("beta", "fisher", "gamma", "large_gamma", "student", "truncated")
    },
    "loops/bandwidth": {"_gaussian_rows"},
    "loops/chaos_predict": {"_basis_row", "normal_tail"},
    "loops/curve_fit": {"_reduced_system", "_trial_step"},
    "loops/dependence": {"_gaussian_gram", "_centred_products"},
    "loops/effective_sample_size": {"_geyer_size", "_looked_up"},
    "loops/optimal_particles": {"_affine_cloud"},
    "loops/recorded_fit": {"_reduced_system", "_trial_step", "_central_rows", "record"},
    "many/inverse_30": {"_lu_solve_many_with_floor"},
    "many/points_4_500": {"solve_lower_many"},
    "many/positive_30": {"cholesky_solve_many"},
    "matrices/eigen_24": {"_prepared", "real_schur", "schur_vectors"},
    "matrices/exponential_24": {"squared_series"},
    "matrices/lyapunov_16": {"complex_triangle", "product", "triangular_sylvester"},
    "matrices/riccati_6": {"matmul", "rounded_products", "triangular_sylvester"},
    "matrices/roots_and_logarithms_16": {
        *("complex_triangle", "combined", "size", "_root_above", "_upper_solved"),
    },
    "matrices/schur_24": {"complex_triangle", "real_schur"},
    "models/calibration": {"_cross_covariance", "solve_lower_many"},
    "models/gaussian_process_fit": {"_likelihood_parts", "_kernel_rows"},
    "models/gaussian_process_predict": {"_cross_covariance"},
    "models/kalman_filter": {"sandwich", "cholesky", "cholesky_solve_many"},
    "models/sampled_process": {"_kernel_rows", "_fast_cholesky", "solve_upper"},
    "models/stochastic_kriging": {"_cross_covariance", "cholesky_solve"},
    "ode/stiff": {"_eliminated", "_round", "_solution"},
    "ode/stiff_reactions": {"record", "stiff"},
    "ode/stiff_recorded": {"record", "stiff"},
    "ode/taylor": {"flow"},
    "recorded/many_orbits": {"flow"},
    "recorded/orbit_fixed_steps": {"steps"},
    "recorded/fall": {"steps"},
    "recorded/regression_gradient": {"record"},
    "recorded/schools_gradient": {"record"},
    "recorded/schools_sampling": {"record"},
    "sparse/cholesky_1600": {"_cholesky_values", "_triangular_solve", "_patterns"},
    "sparse/conjugate_gradient_1600": {"_conjugate_steps"},
    "sparse/ldl_300": {"_ldl_values"},
    "sparse/lu_900": {
        *("_factors_solved", "_lu_columns", "_match_columns", "_minimum_degree"),
        "_ordering_pattern",
    },
    "sparse/matvec_3600": {"_slice_sums", "_spread_sums"},
    "sparse/minimal_residual_900": {"_arnoldi_steps"},
    "stats/exact_moments_10000": {"_float_sums"},
    "stats/gev_fit": {"record"},
    "studies/bootstrap_variance": {"_float_sums"},
    "studies/design_point": {"record", "_both_sides", "_central_quotients"},
    "studies/designs": {
        *("uniform_rows_from_state", "_latin_rows_from_state", "_digital_rows"),
        "_halton_rows_from_state",
    },
    "studies/importance_sampling": {
        *("_physical_points", "_normal_rows_from_state", "matvec", "record"),
    },
    "studies/propagate": {"_float_sums", "_physical_points", "uniform_rows_from_state"},
    "studies/propagate_latin": {"_latin_rows_from_state", "_physical_points"},
    "studies/propagate_recorded": {"_physical_points", "record"},
    "studies/propagate_sobol": {"_digital_rows", "_physical_points"},
    "studies/sobol_indices": {"_physical_points", "_saltelli_indices", "record"},
    "studies/streaming": {"record"},
    "studies/subset_simulation": {
        *("_physical_points", "_metropolis_moves", "record"),
        "normal_and_uniform_rows_from_state",
    },
    "transforms/fft_1000": {"transform"},
    "transforms/fft_prime_1009": {"transform"},
    "transforms/rfft_1024": {"transform"},
    "verified/flow": {"interval_dot", "interval_product"},
    "verified/solve": {"interval_dot", "interval_product"},
    "verified/taylor_products": {
        *("product_of_models", "sum_of_models", "scaled_model", "shifted_model"),
        "bound_of_polynomial",
    },
}
_ONE_NUMBER = "uncertis.core.validation.require_finite_real"
#: Kernels that may step aside in a case. The numbers that write down what happens to
#: them are no floats, counts are integers, and at a point that takes a new path the
#: function is called. The first product of a Taylor model makes the table of its basis.
ASIDE = {
    "inference/program": {_ONE_NUMBER},
    "laws/poisson_quantiles": {_ONE_NUMBER},
    "laws/probabilities": {_ONE_NUMBER},
    # Derivatives are compared once, and there an inner record gets dual numbers.
    "recorded/regression_gradient": {"record"},
    "recorded/schools_sampling": {_ONE_NUMBER},
    "stats/gev_fit": {_ONE_NUMBER, "record"},
    "stats/program_sampling": {_ONE_NUMBER},
    "verified/taylor_products": {
        "uncertis.numerics.verified._models.product_of_models",
        "uncertis.numerics.verified._models.scaled_model",
        "uncertis.numerics.differential_algebra.series.truncated_product",
    },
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
                try:
                    prepare()
                except ImportError:  # Some cases need NumPy.
                    continue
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
                allowed = set(ASIDE.get(name, ()))
                if excluded:  # A solver in Python hands dual numbers to a record.
                    allowed.add("record")
                aside = {kernel for kernel, (_, passed) in changed.items() if passed}
                self.assertEqual(aside - allowed, set())
                used = {
                    k.rsplit(".", 1)[-1] for k, (taken, _) in changed.items() if taken
                }
                wanted = EXPECTED.get(name, set())
                if excluded:  # A function without its kernel is not in the report.
                    wanted = wanted & {k.rsplit(".", 1)[-1] for k in after} - excluded
                self.assertLessEqual(wanted, used)
                with use_kernels("check"):
                    self.assertEqual(benchmark.digest(prepare()()), expected)


if __name__ == "__main__":
    unittest.main()
