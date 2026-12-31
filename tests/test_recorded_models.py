"""Forward models that are repeated from their record (ADR-0721, EQ-UQ-001).

A recorded model must give the outputs, counts and errors of the model itself, in all
modes of the compiled kernels.
"""

from __future__ import annotations

import copy
import math
import pickle
import random
import struct
import unittest
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from types import MappingProxyType
from typing import Any

from uncertis.core.kernels import compiled_module, use_kernels
from uncertis.engineering.reliability import (
    ModelLimitState,
    form_hlrf,
    model_monte_carlo,
    subset_simulation,
)
from uncertis.numerics import RecordingError, recorded
from uncertis.stats.distributions import LogNormal, Normal, Uniform
from uncertis.uq import (
    EvaluationBudgetExceeded,
    EvaluationCache,
    ModelEvaluationError,
    QuantityOfInterest,
)
from uncertis.uq.modeling import (
    EvaluationCounter,
    JointInput,
    ProbabilisticModel,
    RandomInput,
    RecordedModel,
)
from uncertis.uq.propagation import propagate
from uncertis.uq.sensitivity import sobol_analysis

MODES = ("off", "on", "check")
WITH_KERNELS = compiled_module("record") is not None
LAWS = {"a": Normal(0.3, 0.4), "b": Uniform(0.5, 2.0), "c": LogNormal(0.0, 0.3)}
FIXED: dict[str, Any] = {"g": 9.81, "steps": 3, "kind": "steep", "scale": 0.25}


def settled(parameters: Mapping[str, Any]) -> float:
    """Return a number by a function that is not the model itself."""
    return math.exp(-parameters["a"]) + parameters["b"] ** 2


def smooth(p: Mapping[str, Any]) -> dict[str, Any]:
    """Use ``math``, another function and fixed parameters of all kinds."""
    total = 0.0
    for k in range(p["steps"]):
        total += math.sin(p["a"] * (k + 1)) * p["scale"] ** k
    if p["kind"] == "steep":
        total *= p["g"]
    return {"y": total + settled(p), "z": math.hypot(p["a"], p["b"], p["c"])}


def branched(p: Mapping[str, Any]) -> dict[str, Any]:
    """Take one of several ways, and return integers now and then."""
    if p["a"] < 0.0:
        return {"y": -p["a"] * p["b"], "z": 0}
    if p["b"] % 0.5 > 0.25:
        return {"y": math.sqrt(p["a"]), "z": max(p["b"], p["c"], 1.0)}
    return {"y": min(p["a"], p["c"]) // 0.1, "z": abs(p["a"] - p["c"]), "more": "text"}


def failing(p: Mapping[str, Any]) -> dict[str, Any]:
    """Fail at some points, in two ways."""
    if p["a"] > 0.7:
        raise ValueError(f"no solution at a = {p['a']!r}")
    return {"y": math.log(p["a"] + 0.2) * p["b"], "z": p["c"] / (p["b"] - 0.5)}


def in_order(p: Mapping[str, Any]) -> dict[str, Any]:
    """Depend on the order in which the parameters come."""
    total = 1e16
    for name, value in p.items():
        if name != "kind":
            total += value
    return {"y": total - 1e16, "z": sum(v for v in p.values() if type(v) is not str)}


def with_a_function(p: Mapping[str, Any]) -> dict[str, Any]:
    """Get a function and a table as fixed parameters."""
    table = p["table"]
    return {"y": p["law"](p["a"]) * table[1] + table[0], "z": p["b"] * p["c"]}


def power_law(x: Any) -> Any:
    """Return a power that is given as a fixed parameter of a model."""
    return math.pow(x * x + 1.0, 1.7)


def model(function: Callable[..., Any], **options: Any) -> ProbabilisticModel:
    """Return a model with three inputs and the outputs ``y`` and ``z``."""
    inputs = JointInput(tuple(RandomInput(name, law) for name, law in LAWS.items()))
    options.setdefault("fixed", FIXED)
    names = options.pop("names", ("y", "z"))
    quantities = tuple(QuantityOfInterest(name, name) for name in names)
    return ProbabilisticModel(inputs, function, quantities, **options)


def points(size: int, seed: int = 5) -> list[tuple[float, ...]]:
    """Return points of the three inputs."""
    stream = random.Random(seed)
    return [
        (
            stream.gauss(0.3, 0.4),
            stream.uniform(0.5, 2.0),
            stream.lognormvariate(0, 0.3),
        )
        for _ in range(size)
    ]


def everything(found: Any) -> Any:
    """Return outputs, positions and failures of a batch for a comparison."""
    outputs = {name: struct.pack(f"{len(v)}d", *v) for name, v in found.items()}
    failures = [
        (f.index, dict(f.inputs), f.error_type, f.message) for f in found.failures
    ]
    return outputs, tuple(found.indices), failures


def indices(found: Any) -> list[float]:
    """Return the first-order and the total indices of a study."""
    return [index.estimate for index in (*found.first_order, *found.total_effect)]


class Quiet(unittest.TestCase):
    """Tests in which a warning is an error."""

    def setUp(self) -> None:
        """Turn warnings into errors."""
        self.enterContext(warnings.catch_warnings())
        warnings.simplefilter("error")


class SameResults(Quiet):
    """The outputs, counts and errors of the model itself."""

    def test_outputs_at_many_points(self) -> None:
        """All kinds of models, with the records that they need."""
        where = points(700)
        fixed = {"law": power_law, "table": (0.1, 3.0)}
        cases: list[tuple[ProbabilisticModel, int]] = [
            (model(smooth), 1),
            (model(branched), 60),
            (model(in_order), 1),
            (model(with_a_function, fixed=fixed), 1),
            (model(with_a_function, fixed={**fixed, "law": math.cosh}), 1),
            (model(smooth, names=("z",)), 1),
        ]
        for original, most in cases:
            expected = original.evaluate_many(where)
            for mode in MODES:
                with self.subTest(mode=mode, case=original.model.__name__):
                    twin = original.recorded()
                    with use_kernels(mode):
                        found = twin.evaluate_many(where)
                        one = [dict(twin.evaluate(point)) for point in where[:20]]
                    self.assertEqual(everything(found), everything(expected))
                    self.assertEqual(
                        one, [dict(original.evaluate(point)) for point in where[:20]]
                    )
                    self.assertEqual(twin.evaluations, 720)
                    forward = twin.model
                    assert isinstance(forward, RecordedModel)
                    report = forward.report()
                    if WITH_KERNELS:
                        self.assertLessEqual(report.paths, most)
                        self.assertGreater(report.answered, 600)
                        self.assertLess(report.called, 40 + 2 * report.paths)
                    self.assertEqual(report.refusals, {})

    def test_counts_are_linked(self) -> None:
        """Runs from the record count for both models."""
        original = model(smooth)
        twin = original.recorded()
        twin.evaluate_many(points(50))
        self.assertEqual((original.evaluations, twin.evaluations), (50, 50))
        original.evaluate(points(1)[0])
        self.assertEqual((original.evaluations, twin.evaluations), (51, 50))
        self.assertIs(twin.recorded(), twin)

    def test_failures(self) -> None:
        """Errors have the same type, text and place under every policy."""
        where = points(300)
        warnings.simplefilter("ignore", RuntimeWarning)
        for policy in ("raise", "skip", "record"):
            for mode in MODES:
                with self.subTest(policy=policy, mode=mode), use_kernels(mode):
                    outcomes = []
                    for recording in (False, True):
                        study = model(failing, on_failure=policy)
                        if recording:
                            study = study.recorded()
                        try:
                            found = everything(study.evaluate_many(where))
                        except ValueError as error:
                            found = str(error)
                        single: list[Any] = []
                        for point in where[:40]:
                            try:
                                single.append(dict(study.evaluate(point)))
                            except (ValueError, ModelEvaluationError) as error:
                                single.append((type(error), str(error)))
                        counts = (study.evaluations, study.failed_evaluations)
                        outcomes.append((found, single, counts))
                    self.assertEqual(outcomes[1], outcomes[0])
                    self.assertGreater(outcomes[0][2][1], 10)

    def test_studies(self) -> None:
        """Propagation, sensitivity and reliability see no difference."""

        def state(m: ProbabilisticModel) -> ModelLimitState:
            return ModelLimitState(m, "y", 11.0, failure="above")

        studies: list[Callable[[ProbabilisticModel], Any]] = [
            lambda m: propagate(m, 500, seed=1).outputs,
            lambda m: propagate(m, 256, seed=2, design="sobol").outputs,
            lambda m: indices(sobol_analysis(m, "y", 64, seed=3)),
            lambda m: form_hlrf(state(m)).beta,
            lambda m: model_monte_carlo(state(m), 400, seed=4).probability,
            lambda m: (
                subset_simulation(state(m), samples_per_level=200, seed=5).probability
            ),
        ]
        for number, study in enumerate(studies):
            plain = model(smooth)
            expected = study(plain)
            for mode in MODES:
                with self.subTest(study=number, mode=mode), use_kernels(mode):
                    twin = model(smooth).recorded()
                    self.assertEqual(study(twin), expected)
                    self.assertEqual(twin.evaluations, plain.evaluations)

    def test_a_record_inside_of_a_model(self) -> None:
        """A model may use recorded functions of its own."""
        inner = recorded(lambda x: math.exp(x[0]) * x[1], 2)

        def outer(p: Mapping[str, Any]) -> dict[str, Any]:
            return {"y": inner((p["a"], p["b"])) + p["c"], "z": p["a"]}

        where = points(200)
        for mode in MODES:
            with use_kernels(mode):
                original = model(outer)
                self.assertEqual(
                    everything(original.recorded().evaluate_many(where)),
                    everything(original.evaluate_many(where)),
                )


class Outputs(unittest.TestCase):
    """What a model may return."""

    def compare(self, function: Callable[..., Any], paths: int) -> None:
        """Run a model with and without a record at a few points."""
        where = points(40)
        for mode in MODES:
            with (
                self.subTest(mode=mode),
                use_kernels(mode),
                warnings.catch_warnings(record=True) as seen,
            ):
                warnings.simplefilter("always")
                original = model(function, on_failure="record")
                twin = original.recorded()
                self.assertEqual(
                    everything(twin.evaluate_many(where)),
                    everything(original.evaluate_many(where)),
                )
                self.assertEqual(twin.failed_evaluations + twin.evaluations, len(where))
                report = twin.model.report()  # type: ignore[attr-defined]
                if WITH_KERNELS:
                    self.assertEqual(report.paths, paths)
                    self.assertEqual(bool(seen), paths == 0)

    def test_mappings_and_numbers(self) -> None:
        """Other mappings, integers, and subclasses of float are results."""

        class Metres(float):
            """A float with a name."""

        cases: list[Callable[[Any], Any]] = [
            lambda p: MappingProxyType({"y": p["a"], "z": 1}),
            lambda p: {"y": Metres(1.5), "z": p["a"]},
            lambda p: {"y": Metres(2.0) * p["a"], "z": 0.5},
        ]
        for function in cases:
            self.compare(function, 1)

    def test_results_that_fail(self) -> None:
        """Numbers that are not finite are recorded, and refused as before."""
        for value in (math.inf, math.nan):
            self.compare(lambda p, v=value: {"y": p["a"] * v, "z": p["b"]}, 1)

    def test_no_numbers(self) -> None:
        """Other outputs are refused as they are without a record."""
        cases: list[Callable[[Any], Any]] = [
            lambda p: {"y": p["a"]},
            lambda p: {"y": p["a"], "z": None},
            lambda p: {"y": p["a"], "z": True},
            lambda p: {"y": p["a"], "z": "1.0"},
            lambda p: [p["a"], p["b"]],
            lambda p: p["a"],
            lambda p: None,
        ]
        for function in cases:
            self.compare(function, 0)

    def test_what_cannot_be_recorded(self) -> None:
        """The model is run as it is; the warning names the model and the line."""
        table = (1.0, 4.0, 9.0, 16.0)

        def looked_up(p: Mapping[str, Any]) -> dict[str, Any]:
            return {"y": table[int(p["b"])], "z": round(p["a"], 3)}

        self.compare(looked_up, 0)
        if WITH_KERNELS:
            with self.assertWarnsRegex(RuntimeWarning, "looked_up.*test_recorded_mod"):
                model(looked_up).recorded().evaluate(points(1)[0])
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                model(looked_up).recorded(warn=False).evaluate(points(1)[0])

    def test_a_random_model(self) -> None:
        """It draws its numbers at every point as before, and has no record."""

        def noisy(stream: random.Random) -> Callable[[Any], Any]:
            return lambda p: {"y": p["a"] + stream.random(), "z": 0.0}

        for mode in MODES:
            with use_kernels(mode), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                twin = model(noisy(random.Random(1))).recorded()
                found = twin.evaluate_many([(0.0, 1.0, 1.0)] * 200)
            self.assertGreater(len(set(found["y"])), 190)
            self.assertEqual(twin.model.report().paths, 0)  # type: ignore[attr-defined]

    def test_data_that_change(self) -> None:
        """An old record is found when the number of its uses has doubled."""
        if not WITH_KERNELS:
            self.skipTest("the model is run as it is without the compiled kernels")
        data = [1.0]
        twin = model(lambda p: {"y": p["a"] * data[0], "z": 0.0}).recorded()
        with use_kernels("on"):
            twin.evaluate_many(points(100))
            data[0] = 2.0
            with self.assertRaises(RecordingError):
                twin.evaluate_many(points(200))


    def test_an_old_record_is_no_failed_run(self) -> None:
        """A study with a wrong record ends, whatever happens to failed runs."""
        if not WITH_KERNELS:
            self.skipTest("the model is run as it is without the compiled kernels")
        for policy in ("raise", "skip", "record"):
            for way in ("many", "one", "jobs"):
                data = [1.0]
                twin = model(
                    lambda p, d=data: {"y": p["a"] * d[0], "z": 0.0}, on_failure=policy
                ).recorded()
                with self.subTest(policy=policy, way=way), use_kernels("on"):
                    twin.evaluate_many(points(100))
                    data[0] = 2.0
                    with self.assertRaises(RecordingError):
                        if way == "many":
                            twin.evaluate_many(points(200))
                        elif way == "one":
                            for point in points(200):
                                twin.evaluate(point)
                        else:
                            with ThreadPoolExecutor(max_workers=2) as pool:
                                twin.evaluate_many(points(200), executor=pool)
                    self.assertEqual(twin.failed_evaluations, 0)


class Changes(Quiet):
    """Other fixed parameters, inputs and outputs, and copies of a model."""

    def test_fixed_floats_are_numbers_of_the_record(self) -> None:
        """A record serves other values; other kinds of values need a new one."""
        twin = model(smooth).recorded()
        where = points(30)
        twin.evaluate_many(where)
        warmer = replace(twin, fixed={**FIXED, "g": 1.62})
        self.assertIs(warmer.model, twin.model)
        longer = replace(twin, fixed={**FIXED, "steps": 7})
        self.assertIsNot(longer.model, twin.model)
        turned = replace(twin, fixed=dict(reversed(FIXED.items())))
        self.assertIsNot(turned.model, twin.model)
        for changed in (warmer, longer, turned):
            plain = model(smooth, fixed=dict(changed.fixed))
            self.assertEqual(
                everything(changed.evaluate_many(where)),
                everything(plain.evaluate_many(where)),
            )
            self.assertEqual(
                [dict(changed.evaluate(point)) for point in where],
                [dict(plain.evaluate(point)) for point in where],
            )

    def test_equal_values_of_other_types(self) -> None:
        """One, one as a float and true are different parameters."""

        def text(p: Mapping[str, Any]) -> dict[str, Any]:
            return {"y": p["a"] + len(str(p["n"])), "z": p["a"]}

        twin = model(text, fixed={"n": 1}).recorded()
        where = points(5)
        for value in (1, True, 1.0, "1", None, 10, -1):
            changed = replace(twin, fixed={"n": value})
            if isinstance(value, float):
                warnings.simplefilter("ignore", RuntimeWarning)  # a number as text
            self.assertEqual(
                everything(changed.evaluate_many(where)),
                everything(model(text, fixed={"n": value}).evaluate_many(where)),
                value,
            )

    def test_other_outputs_and_inputs(self) -> None:
        """The names of the record follow those of the model."""
        twin = model(branched).recorded()
        where = points(40)
        twin.evaluate_many(where)
        fewer = replace(twin, quantities=twin.quantities[1:])
        self.assertIsNot(fewer.model, twin.model)
        found = fewer.evaluate_many(where)
        self.assertEqual(set(found), {"z"})
        self.assertEqual(found["z"], twin.evaluate_many(where)["z"])
        order = JointInput(tuple(reversed(twin.inputs.inputs)))
        turned = replace(twin, inputs=order)
        self.assertEqual(
            dict(turned.evaluate_many([p[::-1] for p in where])),
            dict(twin.evaluate_many(where)),
        )

    def test_direct_calls(self) -> None:
        """The object may be called like the function, with any parameters."""
        forward = model(smooth).recorded().model
        given = {"a": 0.1, "b": 0.7, "c": 1.2, **FIXED}
        others: list[Mapping[str, Any]] = [
            given,
            dict(reversed(given.items())),
            {**given, "steps": 5},
            {**given, "a": 1},
            {**given, "extra": 2.0},
        ]
        for mode in MODES:
            with use_kernels(mode):
                for parameters in others * 3:
                    self.assertEqual(forward(parameters), smooth(parameters))
                with self.assertRaises(KeyError):
                    forward({"a": 0.1})
        self.assertIn("smooth", repr(forward))

    def test_copies(self) -> None:
        """A pickle and a copy have the same settings and begin without a record."""
        twin = model(smooth).recorded(warn=False)
        where = points(20)
        expected = everything(twin.evaluate_many(where))
        for other in (
            pickle.loads(pickle.dumps(twin)),
            copy.deepcopy(twin),
            copy.copy(twin),
        ):
            self.assertEqual(everything(other.evaluate_many(where)), expected)
        again = pickle.loads(pickle.dumps(twin.model))
        self.assertEqual(again.report().answered, 0)
        self.assertEqual(again._names, twin.model._names)  # type: ignore[attr-defined]

    def test_a_model_with_a_batch(self) -> None:
        """It works at many points already, in its own way."""

        class Batched:
            """A model with the hook for many points."""

            def __call__(self, p: Mapping[str, Any]) -> dict[str, Any]:
                """Return the outputs at one point."""
                return {"y": p["a"], "z": p["b"]}

            def evaluate_batch(self, rows: Sequence[Any]) -> list[Any]:
                """Return the outputs at all points."""
                return [self(p) for p in rows]

        with self.assertRaisesRegex(TypeError, "evaluate_batch"):
            model(Batched()).recorded()


class Settings(Quiet):
    """Limits, caches, threads and processes."""

    def test_the_limit_of_the_counter(self) -> None:
        """It is checked before the first run."""
        twin = model(smooth, counter=EvaluationCounter(limit=100)).recorded()
        twin.evaluate_many(points(60))
        with self.assertRaises(EvaluationBudgetExceeded):
            twin.evaluate_many(points(60))
        self.assertEqual(twin.evaluations, 60)

    def test_a_cache(self) -> None:
        """Answers of a cache are not runs."""
        original = model(smooth)
        twin = original.recorded()
        where = points(30) * 2
        with twin.evaluation_context(cache=EvaluationCache()):
            found = twin.evaluate_many(where)
        self.assertEqual((twin.evaluations, twin.cache_hits), (30, 30))
        self.assertEqual(everything(found), everything(original.evaluate_many(where)))

    def test_threads(self) -> None:
        """Several threads use and extend the same record."""
        where = points(400)
        expected = everything(model(branched).evaluate_many(where))
        twin = model(branched).recorded()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for found in pool.map(twin.evaluate_many, [where] * 12):
                self.assertEqual(everything(found), expected)
            by_jobs = twin.evaluate_many(where, executor=pool, batch=7)
        self.assertEqual(everything(by_jobs), expected)
        self.assertEqual(twin.evaluations, 13 * 400)

    def test_processes(self) -> None:
        """A process makes its own record."""
        where = points(60)
        twin = model(smooth).recorded()
        with ProcessPoolExecutor(max_workers=2) as pool:
            found = twin.evaluate_many(where, executor=pool, batch=20)
        self.assertEqual(
            everything(found), everything(model(smooth).evaluate_many(where))
        )


if __name__ == "__main__":
    unittest.main()
