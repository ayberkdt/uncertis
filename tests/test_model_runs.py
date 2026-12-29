"""Runs of a model at many points (ADR-0719)."""

from __future__ import annotations

import math
import pickle
import threading
import unittest
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from types import MappingProxyType
from typing import Any

from uncertis.core.kernels import use_kernels
from uncertis.stats.distributions import Gamma, Normal, Poisson, Uniform
from uncertis.uq import (
    EvaluationBudgetExceeded,
    EvaluationCache,
    ModelEvaluationError,
    QuantityOfInterest,
)
from uncertis.uq.modeling import (
    ClaytonCopula,
    EvaluationCounter,
    JointInput,
    ModelFunction,
    ProbabilisticModel,
    RandomInput,
)

NAMES = ("a", "b", "c")
INPUTS = JointInput.independent(
    RandomInput("a", Normal(0.0, 1.0)),
    RandomInput("b", Uniform(1.0, 2.0)),
    RandomInput("c", Gamma(3.0, 1.0)),
)
QUANTITIES = (QuantityOfInterest("y", "first"), QuantityOfInterest("z", "second"))
POINTS = tuple((0.1 * k - 1.0, 1.0 + 0.04 * k, 0.5 + 0.3 * k) for k in range(20))


def plain(p: Mapping[str, float]) -> dict[str, float]:
    """Return two numbers and one that nobody wants."""
    return {"z": p["a"] * p["b"], "y": p["c"] - p["a"] + p.get("k", 0.0), "w": 0.0}


def ending(p: Mapping[str, float]) -> dict[str, float]:
    """Return the same, or an error for some points."""
    if 0.25 < p["a"] < 0.35 or p["a"] > 0.85:
        raise ValueError(f"no solution at {p['a']:.1f}")
    return plain(p)


def model(
    function: Callable[..., Any], inputs: JointInput = INPUTS, **options: Any
) -> ProbabilisticModel:
    """Return a model with its own counter."""
    return ProbabilisticModel(inputs, function, QUANTITIES, **options)


def both_modes(test: Callable[[Any], None]) -> Callable[[Any], None]:
    """Run a test with the loop in compiled code and with the one in Python."""

    def run(self: Any) -> None:
        for mode in ("on", "off"):
            with self.subTest(kernels=mode), use_kernels(mode):
                test(self)

    run.__doc__ = test.__doc__
    return run


class Runs(unittest.TestCase):
    """One call for many points equals many calls."""

    def same_as_single_runs(
        self, function: Callable[..., Any], points: Sequence[Any], **options: Any
    ) -> ProbabilisticModel:
        """Compare outputs, errors, counts and records; return the model."""
        one, many = model(function, **options), model(function, **options)
        rows: list[Mapping[str, float]] = []
        error: Exception | None = None
        for point in points:
            try:
                rows.append(one.evaluate(point))
            except Exception as raised:
                error = raised
                break
        if error is None:
            found = many.evaluate_all(iter(points))
            for name in ("y", "z"):
                self.assertEqual(found[name], tuple(row[name] for row in rows))
            self.assertEqual(found.size, len(points))
            self.assertEqual(found.indices, tuple(range(len(points))))
            self.assertEqual(found.failures, ())
        else:
            with self.assertRaises(type(error)) as caught:
                many.evaluate_all(iter(points))
            self.assertEqual(str(caught.exception), str(error))
            self.assertEqual(type(caught.exception.__cause__), type(error.__cause__))
        self.assertEqual(many.evaluations, one.evaluations)
        self.assertEqual(many.failed_evaluations, one.failed_evaluations)
        self.assertEqual(many.failures.records, one.failures.records)
        return many

    @both_modes
    def test_outputs_and_counts(self) -> None:
        """Vectors, mappings, lists and integers."""
        named = [dict(zip(NAMES, point, strict=True)) for point in POINTS]
        kinds: dict[str, Sequence[Any]] = {
            "tuples": POINTS,
            "mappings": named,
            "lists": [list(point) for point in POINTS],
            "integers": [(1, 2, 3), (0, 1, 5)],
            "all of them": [*POINTS[:3], named[4], [1, 1.5, 2], *POINTS[5:7]],
            "none": [],
        }
        for name, points in kinds.items():
            with self.subTest(kind=name):
                self.same_as_single_runs(plain, points)
                self.same_as_single_runs(plain, points, fixed={"k": 2.0, "tag": "s"})

    @both_modes
    def test_outputs_of_other_kinds(self) -> None:
        """What is no dictionary of floats goes through the same checks."""

        class Number(float):
            """A float with another class."""

        def varied(p: Mapping[str, float]) -> Any:
            found = plain(p)
            kind = round(10.0 * p["a"]) % 5
            if kind == 1:
                return MappingProxyType(found)
            if kind == 2:
                return {name: Number(v) for name, v in found.items()}
            if kind == 3:
                return {name: int(v) for name, v in found.items()}
            return found

        self.same_as_single_runs(varied, POINTS)
        found = model(varied).evaluate_all(POINTS)
        self.assertEqual({type(v) for v in found["y"]}, {float})

    @both_modes
    def test_wrong_outputs(self) -> None:
        """They are errors that belong to their point."""
        wrong: dict[str, Any] = {
            "no mapping": 1.0,
            "nothing": None,
            "one is missing": {"y": 1.0},
            "not finite": {"y": 1.0, "z": math.nan},
            "infinite": {"y": math.inf, "z": 1.0},
            "text": {"y": "1.0", "z": 1.0},
            "a truth value": {"y": True, "z": 1.0},
        }
        for name, output in wrong.items():
            for place in (0, 4, 7):

                def function(
                    p: Mapping[str, float], place: int = place, output: Any = output
                ) -> Any:
                    return output if p["a"] == POINTS[place][0] else plain(p)

                with self.subTest(output=name, place=place):
                    many = self.same_as_single_runs(function, POINTS)
                    self.assertEqual(many.evaluations, place)
                    self.same_as_single_runs(function, POINTS, on_failure="skip")

    @both_modes
    def test_errors_of_the_model(self) -> None:
        """The first one is raised, and what comes before it is counted."""
        many = self.same_as_single_runs(ending, POINTS)
        self.assertEqual((many.evaluations, many.failed_evaluations), (13, 1))
        for policy in ("skip", "record"):
            many = self.same_as_single_runs(ending, POINTS, on_failure=policy)
            self.assertEqual((many.evaluations, many.failed_evaluations), (13, 1))

    @both_modes
    def test_wrong_points_are_found_before_the_first_run(self) -> None:
        """No run is made then."""
        for wrong in ((1.0, 2.0), (1.0, math.nan, 2.0), (1.0, "2", 3.0), {"a": 1.0}):
            with self.subTest(point=wrong):
                many = model(plain)
                with self.assertRaises((TypeError, ValueError)):
                    many.evaluate_all([*POINTS, wrong])  # type: ignore[list-item]
                self.assertEqual((many.evaluations, many.failed_evaluations), (0, 0))

    @both_modes
    def test_a_limit_is_checked_before_the_first_run(self) -> None:
        """All runs together must fit under it."""
        many = model(plain, counter=EvaluationCounter(limit=25))
        many.evaluate_all(POINTS)
        with self.assertRaises(EvaluationBudgetExceeded):
            many.evaluate_all(POINTS)
        self.assertEqual(many.evaluations, 20)
        many.evaluate_all(POINTS[:5])
        self.assertEqual(many.evaluations, 25)

    @both_modes
    def test_every_run_gets_its_own_mapping(self) -> None:
        """A model may keep what it gets, and cannot change it."""
        kept: list[Any] = []

        def keeping(p: Mapping[str, float]) -> dict[str, float]:
            kept.append(p)
            with self.assertRaises(TypeError):
                p["a"] = 0.0  # type: ignore[index]
            return plain(p)

        fixed = {"k": 1.0, "options": [1, 2]}
        model(keeping, fixed=fixed).evaluate_all(POINTS)
        expected = [{**dict(zip(NAMES, p, strict=True)), **fixed} for p in POINTS]
        self.assertEqual([dict(p) for p in kept], expected)
        self.assertEqual({type(p) for p in kept}, {MappingProxyType})
        self.assertEqual({tuple(p) for p in kept}, {(*NAMES, "k", "options")})

    @both_modes
    def test_the_end_of_the_program_is_no_failed_run(self) -> None:
        """Only what is an ``Exception`` belongs to the model."""

        def stopped(p: Mapping[str, float]) -> dict[str, float]:
            if p["a"] > 0.0:
                raise KeyboardInterrupt
            return plain(p)

        many = model(stopped, on_failure="skip")
        for run in (many.evaluate_all, many.evaluate_many):
            with self.assertRaises(KeyboardInterrupt):
                run(POINTS)
        self.assertEqual((many.evaluations, many.failed_evaluations), (22, 0))

    @both_modes
    def test_the_counter_follows_an_expensive_model(self) -> None:
        """Runs are counted together only if they take a few milliseconds."""
        seen: list[int] = []

        def slow(p: Mapping[str, float]) -> dict[str, float]:
            seen.append(many.evaluations)
            threading.Event().wait(0.015)
            return plain(p)

        many = model(slow)
        many.evaluate_all(POINTS[:8])
        self.assertEqual(seen, list(range(8)))

    @both_modes
    def test_a_model_that_uses_itself(self) -> None:
        """Runs inside of a run are counted as well."""

        def nested(p: Mapping[str, float]) -> dict[str, float]:
            inner = other.evaluate_all([(p["a"], p["b"], p["c"])] * 3)
            return {"y": sum(inner["y"]), "z": p["a"]}

        other = model(plain)
        many = model(nested)
        found = many.evaluate_all(POINTS)
        expected = tuple(
            3 * [plain(dict(zip(NAMES, p, strict=True)))["y"]] for p in POINTS
        )
        self.assertEqual(found["y"], tuple(map(sum, expected)))
        self.assertEqual((many.evaluations, other.evaluations), (20, 60))

    @both_modes
    def test_the_many_evaluations_of_before(self) -> None:
        """``evaluate_many`` keeps its policies, positions and records."""
        bad = [13, 19]
        for policy in ("skip", "record"):
            with self.subTest(policy=policy):
                many = model(ending, on_failure=policy)
                found = many.evaluate_many(POINTS)
                self.assertEqual([f.index for f in found.failures], bad)
                self.assertEqual(found.indices, (*range(13), *range(14, 19)))
                self.assertEqual((found.size, len(found["y"])), (20, 18))
                counts = (found.model_evaluations, found.failed_evaluations)
                self.assertEqual(counts, (18, 2))
                self.assertEqual((many.evaluations, many.failed_evaluations), counts)
                inputs = dict(zip(NAMES, POINTS[13], strict=True))
                kept = {} if policy == "skip" else inputs
                self.assertEqual(dict(found.failures[0].inputs), kept)
        with self.assertRaisesRegex(ValueError, "no solution at 0.3"):
            model(ending).evaluate_many(POINTS)


class Settings(unittest.TestCase):
    """Executors, batches and caches change the way and not the results."""

    def ways(self) -> dict[str, dict[str, Any]]:
        """Return settings for the context of a model."""
        pool = ThreadPoolExecutor(3)
        self.addCleanup(pool.shutdown)
        return {
            "threads": {"executor": pool},
            "threads with jobs": {"executor": pool, "batch": 7},
            "a cache": {"cache": EvaluationCache()},
            "both": {"executor": pool, "cache": EvaluationCache(), "batch": 3},
        }

    def test_the_same_outputs(self) -> None:
        """All ways, twice each."""
        expected = model(plain).evaluate_all(POINTS)
        for name, options in self.ways().items():
            many = model(plain)
            with self.subTest(way=name), many.evaluation_context(**options):
                for again in (0, 1):
                    found = many.evaluate_all(POINTS)
                    self.assertEqual(dict(found), dict(expected))
                    hits = 20 * again if "cache" in options else 0
                    self.assertEqual(found.cache_hits, hits)
                runs = 20 if "cache" in options else 40
                self.assertEqual(many.evaluations, runs)

    def test_the_first_error(self) -> None:
        """All runs are made with an executor; the first error is raised."""
        for name, options in self.ways().items():
            many = model(ending, on_failure="skip")
            with self.subTest(way=name), many.evaluation_context(**options):
                with self.assertRaisesRegex(ModelEvaluationError, "at 0.3") as caught:
                    many.evaluate_all(POINTS)
                self.assertIsInstance(caught.exception.__cause__, ValueError)
                parallel = "executor" in options
                counts = (many.evaluations, many.failed_evaluations)
                self.assertEqual(counts, (18, 2) if parallel else (13, 1))

    def test_a_context_ends(self) -> None:
        """All three settings are back afterwards, also behind an error."""
        many = model(plain)
        before = (None, None, None)
        for name, options in self.ways().items():
            with self.subTest(way=name):
                with self.assertRaises(ZeroDivisionError):
                    with many.evaluation_context(batch=2):
                        with many.evaluation_context(**options):
                            settings = many._settings
                            self.assertEqual(settings.batch, options.get("batch", 2))
                            1 / 0  # noqa: B018
                settings = many._settings
                after = (settings.executor, settings.batch, settings.cache)
                self.assertEqual(after, before)
        for wrong in (0, -1, True, 2.0):
            with self.subTest(batch=wrong), self.assertRaises(ValueError):
                with many.evaluation_context(batch=wrong):  # type: ignore[arg-type]
                    pass

    def test_a_model_for_whole_batches(self) -> None:
        """The hook gets all points, or jobs of the given size."""
        sizes: list[int] = []

        class Batches:
            def __call__(self, p: Mapping[str, float]) -> dict[str, float]:
                raise AssertionError("one point alone")

            def evaluate_batch(self, points: Sequence[Mapping[str, float]]) -> Any:
                sizes.append(len(points))
                return [plain(p) for p in points]

        many = model(Batches())
        expected = model(plain).evaluate_all(POINTS)
        self.assertEqual(dict(many.evaluate_all(POINTS)), dict(expected))
        with many.evaluation_context(batch=8):
            self.assertEqual(dict(many.evaluate_all(POINTS)), dict(expected))
        self.assertEqual(sizes, [20, 8, 8, 4])

    def test_a_changed_model_keeps_the_settings(self) -> None:
        """An analysis changes a model on its way; the user makes a new one."""
        many = model(plain)
        cache = EvaluationCache()
        with many.evaluation_context(cache=cache):
            changed = many._changed(fixed={"k": 1.0})
            self.assertIs(changed._settings.cache, cache)
            self.assertIsNone(replace(many, fixed={"k": 1.0})._settings.cache)
            changed.evaluate_all(POINTS)
            self.assertEqual(changed.evaluate_all(POINTS).cache_hits, 20)
        self.assertIsNone(changed._settings.cache)
        self.assertEqual((changed.evaluations, many.evaluations), (20, 20))

    def test_processes(self) -> None:
        """A model that can be pickled runs in other processes."""
        many = model(plain)
        with ProcessPoolExecutor(2) as pool:
            with many.evaluation_context(executor=pool, batch=5):
                found = many.evaluate_all(POINTS)
        self.assertEqual(dict(found), dict(model(plain).evaluate_all(POINTS)))


class Functions(unittest.TestCase):
    """A quantity as a function of a point."""

    def test_three_spaces(self) -> None:
        """Single calls and ``many`` agree for all kinds of joint laws."""
        clayton = JointInput(INPUTS.inputs, copula=ClaytonCopula(2.0, 3))
        correlation = ((1.0, 0.5, 0.0), (0.5, 1.0, -0.3), (0.0, -0.3, 1.0))
        counts = RandomInput("c", Poisson(4.0))
        laws = {
            "independent": INPUTS,
            "correlated": JointInput(INPUTS.inputs, correlation=correlation),
            "a copula": clayton,
            "counts": JointInput.independent(*INPUTS.inputs[:2], counts),
        }
        unit = [(0.02 + 0.04 * k, 0.97 - 0.04 * k, 0.3) for k in range(20)]
        normal = [(0.3 * k - 3.0, 2.0 - 0.2 * k, 9.0 - k) for k in range(20)]
        for name, inputs in laws.items():
            for mode in ("on", "off", "check"):
                with self.subTest(law=name, kernels=mode), use_kernels(mode):
                    own = model(plain, inputs)
                    for function, points in (
                        (own.scalar_function("y"), POINTS),
                        (own.unit_function("z"), unit),
                        (own.standard_space_function("y"), normal),
                    ):
                        self.assertIsInstance(function, ModelFunction)
                        single = tuple(function(point) for point in points)
                        self.assertEqual(function.many(iter(points)), single)
                        self.assertEqual(function.outcomes(iter(points)), list(single))
                    self.assertEqual(own.evaluations, 180)

    def test_errors_at_single_points(self) -> None:
        """``outcomes`` runs all points; each has a value or the error of a call."""
        for policy in ("raise", "skip"):
            with self.subTest(policy=policy):
                own = model(ending, on_failure=policy)
                function = own.scalar_function("y")
                found = function.outcomes(POINTS)
                self.assertEqual((own.evaluations, own.failed_evaluations), (18, 2))
                for point, value in zip(POINTS, found, strict=True):
                    try:
                        expected: Any = function(point)
                    except Exception as error:
                        self.assertIs(type(value), type(error))
                        self.assertEqual(str(value), str(error))
                    else:
                        self.assertEqual(value, expected)

    def test_a_point_that_does_not_exist(self) -> None:
        """A point outside of the cube is an error at this point only."""
        own = model(plain)
        function = own.unit_function("y")
        points = [(0.5, 0.5, 0.5), (0.5, 1.5, 0.5), (0.1, 0.1, 0.1)]
        with self.assertRaisesRegex(ValueError, "strictly inside"):
            function.many(points)
        self.assertEqual(own.evaluations, 0)
        first, second, third = function.outcomes(points)
        self.assertEqual([first, third], [function(points[0]), function(points[2])])
        self.assertIsInstance(second, ValueError)

    def test_a_function_can_be_sent_to_another_process(self) -> None:
        """It holds a model and two names."""
        function = model(plain).standard_space_function("z")
        copy = pickle.loads(pickle.dumps(function))
        self.assertEqual(copy((0.1, 0.2, 0.3)), function((0.1, 0.2, 0.3)))
        self.assertIn("'z', 'standard'", repr(function))


if __name__ == "__main__":
    unittest.main()
