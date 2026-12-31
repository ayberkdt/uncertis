"""Studies whose points nobody keeps (ADR-0722).

The reference draws the same points, keeps all of them and sorts the outputs.
"""

from __future__ import annotations

import json
import math
import random
import tracemalloc
import unittest
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from fractions import Fraction
from typing import Any
from unittest import mock

from uncertis.core import RandomStream, derive_seed, kernels
from uncertis.core.kernels import compiled_module, kernel_report, use_kernels
from uncertis.numerics import RecordingError
from uncertis.stats.descriptive import AccumulatorStateError, BinnedCounts
from uncertis.stats.distributions import (
    Gamma,
    LogNormal,
    Normal,
    Poisson,
    Uniform,
)
from uncertis.stats.inference import normal_mean_confidence_interval
from uncertis.uq import EvaluationBudgetExceeded, QuantityOfInterest
from uncertis.uq.modeling import (
    ClaytonCopula,
    EvaluationCounter,
    JointInput,
    ProbabilisticModel,
    RandomInput,
)
from uncertis.uq.propagation import StreamedPropagation, propagate_streaming

MODES = ("off", "on", "check")
WITH_KERNELS = compiled_module("record") is not None
LIMITS = {"y": (0.5, 2.0, -1.0), "z": (0.0,)}
SEED = 12


def smooth(p: Mapping[str, Any]) -> dict[str, Any]:
    """Return two outputs of three inputs."""
    return {"y": math.exp(p["a"]) * p["b"], "z": math.sin(p["c"]) + p["shift"]}


def branched(p: Mapping[str, Any]) -> dict[str, Any]:
    """Take one of several ways, and return both zeros."""
    if p["a"] > 0.0:
        return {"y": p["a"] * p["b"], "z": -0.0 if p["c"] > 1.0 else 0.0}
    return {"y": p["b"] % 0.3, "z": -p["c"]}


def zeros(p: Mapping[str, Any]) -> dict[str, Any]:
    """Return nothing but zeros, with both signs."""
    return {"y": -0.0 * abs(p["a"]), "z": 0.0 * p["a"]}


def failing(p: Mapping[str, Any]) -> dict[str, Any]:
    """Fail now and then, in three ways."""
    if p["a"] > 1.6:
        raise ValueError(f"no solution at {p['a']!r}")
    if p["b"] > 1.97:
        return {"y": math.inf, "z": 0.0}
    return {"y": p["b"] / p["a"], "z": math.log(p["c"] - 0.2)}


class Triangle:
    """A law that the compiled module does not know: ``P(X <= x) = x**2``."""

    mean, variance = 2.0 / 3.0, 1.0 / 18.0

    def pdf(self, x: float) -> float:
        """Return the density."""
        return 2.0 * x if 0.0 <= x <= 1.0 else 0.0

    def cdf(self, x: float) -> float:
        """Return the probability up to a point."""
        return min(max(x, 0.0), 1.0) ** 2

    def quantile(self, p: float) -> float:
        """Return the root."""
        return math.sqrt(p)


def model(function: Callable[..., Any], **options: Any) -> ProbabilisticModel:
    """Return a model with three inputs."""
    laws = options.pop("laws", (Normal(0.0, 1.0), Uniform(0.5, 2.0), Gamma(3.0, 0.5)))
    inputs = tuple([RandomInput(n, law) for n, law in zip("abc", laws, strict=True)])
    joint = JointInput(
        inputs, options.pop("correlation", None), options.pop("copula", None)
    )
    quantities = tuple([QuantityOfInterest(name, name) for name in "yz"])
    return ProbabilisticModel(
        joint, function, quantities, fixed={"shift": 0.25}, **options
    )


def by_hand(
    study: ProbabilisticModel, samples: int, size: int, first: int = 0
) -> tuple[dict[str, list[float]], list[tuple[int, str]]]:
    """Run the points of a study one after the other, and keep everything."""
    root = RandomStream(SEED).child("propagation", "streaming").seed
    outputs: dict[str, list[float]] = {"y": [], "z": []}
    failed = []
    for index in range(first // size, math.ceil((first + samples) / size)):
        draw = random.Random(derive_seed(root, "block", index)).random
        for k in range(min(size, first + samples - index * size)):
            row = [min(max(draw(), 2.0**-53), 1.0 - 2.0**-53) for _ in range(3)]
            point = study.inputs.from_unit(row)
            given = {**dict(zip("abc", point, strict=True)), **study.fixed}
            try:
                found = study.model(given)
                if not all(map(math.isfinite, found.values())):
                    raise ValueError("an output is not finite")
            except (ValueError, ArithmeticError) as error:
                failed.append((index * size + k, type(error).__name__))
            else:
                for name, values in outputs.items():
                    values.append(float(found[name]))
    return outputs, failed


class Quiet(unittest.TestCase):
    """Tests in which a warning is an error, unless it is expected."""

    def setUp(self) -> None:
        """Turn warnings into errors."""
        self.enterContext(warnings.catch_warnings())
        warnings.simplefilter("error")

    def check(
        self, found: StreamedPropagation, kept: Mapping[str, list[float]]
    ) -> None:
        """Compare what is left of a study with all of its outputs."""
        for name, values in kept.items():
            output, ordered = found[name], sorted(values)
            exact = sum(map(Fraction, values)) / len(values)
            squares = sum((Fraction(v) - exact) ** 2 for v in values)
            self.assertEqual(output.count, len(values))
            self.assertEqual(output.mean, float(exact))
            self.assertEqual(output.variance, float(squares / (len(values) - 1)))
            self.assertEqual(output.bins, BinnedCounts(values))
            self.assertEqual(
                (output.bins.minimum, output.bins.maximum), (ordered[0], ordered[-1])
            )
            for p in (0.05, 0.5, 0.95):
                low, high = output.quantile(p)
                middle = ordered[math.floor(p * (len(values) - 1))]
                self.assertTrue(low <= middle <= high)
                inner, outer = output.quantile_interval(p, confidence=0.9)
                self.assertTrue(inner <= low and high <= outer)
            for limit in output.thresholds:
                counter = output.exceedance(limit)
                above = sum(v > limit for v in values)
                self.assertEqual((counter.trials, counter.events), (len(values), above))


class SameStudy(Quiet):
    """Every way to run a study leads to the same integers."""

    def test_against_all_outputs(self) -> None:
        """Plain and recorded models, with and without the kernels."""
        for function in (smooth, branched, zeros):
            kept, _ = by_hand(model(function), 2500, 700)
            states = []
            for mode in MODES:
                for recorded in (False, True):
                    case = f"{function.__name__} {mode} {recorded}"
                    with self.subTest(case=case), use_kernels(mode):
                        study = model(function)
                        study = study.recorded() if recorded else study
                        found = propagate_streaming(
                            study, 2500, seed=SEED, thresholds=LIMITS, block_size=700
                        )
                        self.check(found, kept)
                        states.append(found.to_state())
                        self.assertEqual(states[-1], states[0])
                        self.assertEqual(found.samples, 2500)
                        self.assertEqual(found.model_evaluations, 2500)
                        self.assertEqual(study.evaluations, 2500)
                        self.assertEqual(found.points, ((0, 2500),))

    def test_other_random_numbers_or_quantiles(self) -> None:
        """Where the module has others than Python, no study runs in it."""
        if not WITH_KERNELS or kernel_report().excluded:
            self.skipTest("needs all kernels")
        study = model(branched).recorded()
        propagate_streaming(study, 100, seed=1)  # There is a record now.
        asked = study.inputs, random.Random(1), study.fixed, 50, ((), ()), 10
        with use_kernels("on"):
            self.assertIsNotNone(study.model.survey(*asked))
            for name in ("record", "uniform_rows", "physical_points"):
                left = mock.patch.object(kernels._layer, "excluded", {name})
                with self.subTest(left_out=name), left:
                    self.assertIsNone(study.model.survey(*asked))

    def test_other_inputs(self) -> None:
        """Correlations, copulas, counts, and laws of the user."""
        links = ((1.0, 0.5, 0.2), (0.5, 1.0, 0.0), (0.2, 0.0, 1.0))
        cases: list[dict[str, Any]] = [
            {"correlation": links},
            {"copula": ClaytonCopula(1.5, 3)},
            {"laws": (Normal(0.0, 1.0), Uniform(0.5, 2.0), Poisson(2.0))},
            {"laws": (Triangle(), Uniform(0.5, 2.0), LogNormal(0.0, 0.5))},
        ]
        for case, options in enumerate(cases):
            kept, _ = by_hand(model(smooth, **options), 1500, 1000)
            for mode in MODES:
                with self.subTest(case=case, mode=mode), use_kernels(mode):
                    for study in (
                        model(smooth, **options),
                        model(smooth, **options).recorded(),
                    ):
                        found = propagate_streaming(
                            study, 1500, seed=SEED, thresholds=LIMITS, block_size=1000
                        )
                        self.check(found, kept)

    def test_threads_and_processes(self) -> None:
        """The blocks may be ready in any order."""
        expected = propagate_streaming(
            model(smooth), 6000, seed=SEED, thresholds=LIMITS, block_size=500
        )
        pools: list[Callable[[], Executor]] = [
            lambda: ThreadPoolExecutor(max_workers=3),
            lambda: ProcessPoolExecutor(max_workers=2),
        ]
        for make in pools:
            for study in (model(smooth), model(smooth).recorded()):
                with make() as pool:
                    found = propagate_streaming(
                        study,
                        6000,
                        seed=SEED,
                        thresholds=LIMITS,
                        block_size=500,
                        executor=pool,
                    )
                self.assertEqual(found, expected)
                self.assertEqual(study.evaluations, 6000)

    def test_parts(self) -> None:
        """A study may be cut, saved, and put together in any order."""

        def part(samples: int, first: int = 0) -> StreamedPropagation:
            return propagate_streaming(
                model(branched).recorded(),
                samples,
                seed=SEED,
                thresholds=LIMITS,
                block_size=300,
                first=first,
            )

        whole = part(2000)
        parts = [part(600), part(300, 600), part(900, 900), part(200, 1800)]
        saved = [
            StreamedPropagation.from_state(json.loads(json.dumps(p.to_state())))
            for p in parts
        ]
        self.assertEqual(saved, parts)
        for order in ((0, 1, 2, 3), (3, 1, 0, 2), (2, 3, 1, 0)):
            merged = saved[order[0]]
            for k in order[1:]:
                merged = merged.merge(saved[k])
            self.assertEqual(merged, whole)
            self.assertEqual(merged.to_state(), whole.to_state())
        some = parts[0].merge(parts[2])
        self.assertEqual((some.points, some.samples), (((0, 600), (900, 1800)), 1500))
        kept, _ = by_hand(model(branched), 200, 300, 1800)
        self.check(parts[3], kept)
        with self.assertRaisesRegex(ValueError, "in common"):
            some.merge(parts[2])

    def test_models_that_take_batches(self) -> None:
        """They get many points at once, but never all of them."""
        sizes = []

        class Batched:
            """A model for lists of points."""

            def __call__(self, p: Mapping[str, Any]) -> dict[str, Any]:
                """Return the outputs at one point."""
                return smooth(p)

            def evaluate_batch(self, rows: Sequence[Any]) -> list[Any]:
                """Return the outputs at all points."""
                sizes.append(len(rows))
                return [smooth(p) for p in rows]

        options: dict[str, Any] = {"seed": SEED, "block_size": 9000}
        found = propagate_streaming(model(Batched()), 10_000, **options)
        self.assertEqual(found, propagate_streaming(model(smooth), 10_000, **options))
        self.assertEqual(sizes, [4096, 4096, 808, 1000])

    def test_memory(self) -> None:
        """It does not grow with the number of points."""
        if not WITH_KERNELS or kernel_report().excluded:
            self.skipTest("this takes minutes where kernels step aside")
        study = model(smooth).recorded()
        peaks = []
        with use_kernels("on"):
            propagate_streaming(study, 5000, seed=1)
            for samples in (200_000, 1_000_000):
                tracemalloc.start()
                propagate_streaming(study, samples, seed=1, block_size=50_000)
                peaks.append(tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()
        self.assertLess(peaks[1], 1.5 * peaks[0])
        self.assertLess(peaks[1], 20e6)


class Failures(Quiet):
    """Runs that fail, and studies that end with an error."""

    def test_failed_runs_are_left_out(self) -> None:
        """They are counted, and the first ten are kept with their numbers."""
        kept, failed = by_hand(model(failing), 3000, 400)
        types = dict(sorted(Counter(name for _, name in failed).items()))
        self.assertGreater(len(types), 0)
        expected = None
        for mode in MODES:
            for recorded in (False, True):
                for pool in (None, ThreadPoolExecutor(max_workers=3)):
                    with (
                        self.subTest(
                            mode=mode, recorded=recorded, pool=pool is not None
                        ),
                        use_kernels(mode),
                        warnings.catch_warnings(),
                    ):
                        warnings.simplefilter("ignore")
                        study = model(failing)
                        study = study.recorded(warn=False) if recorded else study
                        found = propagate_streaming(
                            study,
                            3000,
                            seed=SEED,
                            block_size=400,
                            on_failure="record",
                            executor=pool,
                        )
                        self.check(found, kept)
                        self.assertEqual(found.failed_evaluations, len(failed))
                        self.assertEqual(dict(found.failure_types), types)
                        places = [failure.index for failure in found.failures]
                        self.assertEqual(places, [k for k, _ in failed[:10]])
                        self.assertEqual(study.failed_evaluations, len(failed))
                        self.assertEqual(study.evaluations, 3000 - len(failed))
                        expected = expected or found
                        self.assertEqual(found, expected)
                    if pool is not None:
                        pool.shutdown()
        assert expected is not None
        state = json.loads(json.dumps(expected.to_state()))
        self.assertEqual(StreamedPropagation.from_state(state), expected)
        self.assertIn("a", expected.failures[0].inputs)

    def test_the_warning(self) -> None:
        """It tells how many runs failed."""
        with self.assertWarnsRegex(UserWarning, r"of 500 model runs failed \(.*%\)"):
            propagate_streaming(model(failing), 500, seed=SEED, on_failure="skip")

    def test_the_first_failure_ends_the_study(self) -> None:
        """The error is that of the first block with one, whatever is ready first."""
        _, failed = by_hand(model(failing), 6000, 100)
        first = failed[0][0]
        for workers in (0, 3):
            for recorded in (False, True):
                study = model(failing)
                study = study.recorded(warn=False) if recorded else study
                pool = ThreadPoolExecutor(max_workers=workers) if workers else None
                with self.assertRaises((ValueError, ZeroDivisionError)) as caught:
                    propagate_streaming(
                        study, 6000, seed=SEED, block_size=100, executor=pool
                    )
                if pool is not None:
                    pool.shutdown()
                self.assertNotIn("block", str(caught.exception))
                self.assertGreaterEqual(study.failed_evaluations, 1)
                self.assertEqual(study.failures.records[0].index, first)
                if not workers:
                    self.assertEqual(study.evaluations, first)

    def test_other_errors(self) -> None:
        """What is no failed run of the model comes out under every policy."""

        class Broken:
            """A model that breaks the contract of its hook."""

            def __call__(self, p: Mapping[str, Any]) -> dict[str, Any]:
                """Return the outputs at one point."""
                return smooth(p)

            def evaluate_batch(self, rows: Sequence[Any]) -> list[Any]:
                """Return too few outputs."""
                return []

        for pool in (None, ThreadPoolExecutor(max_workers=2)):
            with self.assertRaisesRegex(ValueError, "returned 0 outputs"):
                propagate_streaming(
                    model(Broken()), 100, seed=1, on_failure="skip", executor=pool
                )
            if pool is not None:
                pool.shutdown()
        if WITH_KERNELS:
            count = [0]

            def drifting(p: Mapping[str, Any]) -> dict[str, Any]:
                count[0] += 1
                return {"y": p["a"] + (count[0] > 9), "z": 0.0}

            with self.assertRaises(RecordingError), use_kernels("on"):
                study = model(drifting, on_failure="skip").recorded()
                propagate_streaming(study, 50_000, seed=1)

    def test_no_run_succeeds(self) -> None:
        """There is nothing to report then."""

        def never(p: Mapping[str, Any]) -> dict[str, Any]:
            raise ValueError("never")

        with self.assertRaisesRegex(ValueError, "none of the 50"):
            propagate_streaming(model(never), 50, seed=1, on_failure="skip")


class Arguments(Quiet):
    """What the function and its result refuse."""

    def test_arguments(self) -> None:
        """Wrong numbers and names."""
        study = model(smooth)
        wrong: list[tuple[type[Exception], str, dict[str, Any]]] = [
            (ValueError, "samples", {"samples": 0}),
            (TypeError, "samples", {"samples": 10.0}),
            (TypeError, "seed", {"seed": None}),
            (ValueError, "block_size", {"block_size": 0}),
            (ValueError, "multiple", {"first": 10, "block_size": 20}),
            (ValueError, "first", {"first": -20, "block_size": 20}),
            (ValueError, "digits", {"digits": 21}),
            (ValueError, "unknown outputs", {"thresholds": {"x": [1.0]}}),
            (ValueError, "different", {"thresholds": {"y": [1.0, 1]}}),
            (ValueError, "finite", {"thresholds": {"y": [math.nan]}}),
            (TypeError, "mapping", {"thresholds": [1.0]}),
            (ValueError, "on_failure|policy", {"on_failure": "maybe"}),
        ]
        for error, text, change in wrong:
            with self.subTest(change=change), self.assertRaisesRegex(error, text):
                options = {"samples": 10, "seed": 1, **change}
                propagate_streaming(study, options.pop("samples"), **options)
        self.assertEqual(study.evaluations, 0)

    def test_the_limit_of_the_counter(self) -> None:
        """It is checked before the first run."""
        study = model(smooth, counter=EvaluationCounter(limit=100))
        with self.assertRaises(EvaluationBudgetExceeded):
            propagate_streaming(study, 101, seed=1)
        self.assertEqual(study.evaluations, 0)
        propagate_streaming(study, 100, seed=1)
        self.assertEqual(study.evaluations, 100)

    def test_studies_that_do_not_fit(self) -> None:
        """Parts must come from the same study."""

        def part(**changes: Any) -> StreamedPropagation:
            options = {"seed": 1, "first": 0, "block_size": 50, **changes}
            study = options.pop("study", model(smooth))
            return propagate_streaming(study, 50, **options)

        whole = part()
        cases: list[tuple[str, dict[str, Any]]] = [
            ("seed", {"seed": 2, "first": 50}),
            ("block size", {"block_size": 25, "first": 50}),
            ("thresholds or digits", {"digits": 9, "first": 50}),
            ("thresholds or digits", {"thresholds": {"y": [1.0]}, "first": 50}),
            ("in common", {}),
        ]
        for text, changes in cases:
            with self.assertRaisesRegex(ValueError, text):
                whole.merge(part(**changes))
        with self.assertRaisesRegex(TypeError, "StreamedPropagation"):
            whole.merge(whole["y"])  # type: ignore[arg-type]
        with self.assertRaisesRegex(KeyError, "count_above"):
            whole["y"].exceedance(3.0)
        with self.assertRaises(KeyError):
            whole["x"]

    def test_states_that_are_not_possible(self) -> None:
        """Each of them is refused."""
        good = propagate_streaming(
            model(smooth), 60, seed=1, block_size=20, thresholds=LIMITS
        ).to_state()
        outputs: Any = good["outputs"]
        first = outputs[0]
        changes: list[tuple[str, dict[str, Any]]] = [
            ("model_name", {"model_name": 3}),
            ("seed", {"seed": 3}),
            ("seed", {"seed": "x"}),
            ("block_size", {"block_size": 0}),
            ("points", {"points": [[0, 60.0]]}),
            ("points", {"points": [[10, 70]]}),
            ("points", {"points": [[20, 40], [0, 40]]}),
            ("points", {"points": [[0, 20], [20, 60]]}),
            ("outputs", {"points": [[0, 40]]}),
            ("outputs", {"outputs": [first, first]}),
            ("outputs", {"failed_evaluations": 1}),
            ("failure_types", {"failure_types": {"ValueError": 1}}),
            ("failures", {"failures": [{"index": 1}]}),
            ("name", {"outputs": [{**first, "name": None}]}),
            ("above", {"outputs": [{**first, "above": [1, 2, 61]}]}),
            ("thresholds", {"outputs": [{**first, "above": [1, 2]}]}),
            ("bins", {"outputs": [{**first, "bins": BinnedCounts([1.0]).to_state()}]}),
        ]
        StreamedPropagation.from_state(good)
        for name, change in changes:
            with self.subTest(change=str(change)[:60]):
                with self.assertRaisesRegex(AccumulatorStateError, name):
                    StreamedPropagation.from_state({**good, **change})

    def test_intervals(self) -> None:
        """The interval of the mean is the one of ``propagate``; a constant has none."""
        kept, _ = by_hand(model(smooth), 400, 400)
        found = propagate_streaming(model(smooth), 400, seed=SEED, block_size=400)
        expected = normal_mean_confidence_interval(kept["y"], confidence=0.9)
        interval = found["y"].mean_interval(confidence=0.9)
        self.assertAlmostEqual(interval.lower, expected.lower, delta=1e-12)
        self.assertAlmostEqual(interval.upper, expected.upper, delta=1e-12)
        self.assertEqual(interval.method, expected.method)
        flat = propagate_streaming(
            model(lambda p: {"y": 1.5, "z": p["a"]}), 50, seed=1
        )["y"]
        self.assertEqual((flat.standard_deviation, flat.standard_error), (0.0, 0.0))
        interval = flat.mean_interval()
        self.assertEqual((interval.lower, interval.upper), (1.5, 1.5))
        self.assertIn("degenerate", interval.method)


if __name__ == "__main__":
    unittest.main()
