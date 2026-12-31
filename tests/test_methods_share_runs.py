"""Every method hands over the points that it knows together (ADR-0719)."""

from __future__ import annotations

import math
import random
import threading
import unittest
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from uncertis.engineering import reliability as r
from uncertis.engineering.reliability import _levels
from uncertis.stats.distributions import Normal, Uniform
from uncertis.uq import (
    EvaluationCache,
    ModelEvaluationError,
    QuantityOfInterest,
    surrogates,
)
from uncertis.uq import propagation as p
from uncertis.uq import sensitivity as s
from uncertis.uq.modeling import (
    IntervalInput,
    JointInput,
    ProbabilisticModel,
    RandomInput,
)
from uncertis.uq.validation import predict_at_conditions
from uncertis.workflow import UQStudy

Vector = tuple[float, ...]
Method = Callable[[ProbabilisticModel], Any]


def waves(x: Mapping[str, float]) -> dict[str, float]:
    """Return the function of Ishigami and a second quantity."""
    a, b, c = x["a"], x["b"], x["c"]
    main = math.sin(a) + 7.0 * math.sin(b) ** 2 + 0.1 * c**4 * math.sin(a)
    return {"y": main + x.get("t", 0.0), "z": a * b + c}


def margin(x: Mapping[str, float]) -> dict[str, float]:
    """Return a smooth limit state that fails for large inputs."""
    a, b = x["a"], x["b"]
    return {"y": 4.0 - a - b + 0.05 * (a - b) ** 2, "z": a - b}


class Counted:
    """A model that counts its runs, perhaps for whole batches."""

    def __init__(self, function: Callable[..., Any], together: bool) -> None:
        """Keep the function; ``together`` adds the hook for batches."""
        self.function = function
        self.runs = 0
        self.requests = 0
        self._lock = threading.Lock()
        if together:
            self.evaluate_batch = self._many

    def __call__(self, x: Mapping[str, float]) -> Any:
        """Run one point."""
        with self._lock:
            self.runs += 1
            self.requests += 1
        return self.function(x)

    def _many(self, points: Sequence[Mapping[str, float]]) -> list[Any]:
        """Run many points; an error takes the place of an output."""
        self.runs += len(points)
        self.requests += 1
        found: list[Any] = []
        for x in points:
            try:
                found.append(self.function(x))
            except Exception as error:
                found.append(error)
        return found


def model(
    kind: str,
    *,
    together: bool = False,
    function: Callable[..., Any] | None = None,
    **options: Any,
) -> tuple[ProbabilisticModel, Counted]:
    """Return one of two models and what counts its runs."""
    if kind == "waves":
        laws = [RandomInput(name, Uniform(-math.pi, math.pi)) for name in "abc"]
        inputs = JointInput.independent(*laws)
    else:
        pair = (RandomInput("a", Normal(0.0, 1.0)), RandomInput("b", Normal(0.0, 1.0)))
        correlation = ((1.0, 0.3), (0.3, 1.0)) if kind == "correlated" else None
        inputs = JointInput(pair, correlation=correlation)
    own = waves if kind == "waves" else margin
    counted = Counted(function or own, together)
    quantities = (QuantityOfInterest("y", "y"), QuantityOfInterest("z", "z"))
    return ProbabilisticModel(inputs, counted, quantities, **options), counted


def state(m: ProbabilisticModel, threshold: float = 0.0) -> r.ModelLimitState:
    """Return the limit state of the second model."""
    return r.ModelLimitState(m, "y", threshold, failure="below")


def subset(sampler: str, **options: Any) -> Method:
    """Return a subset simulation with small levels."""
    return lambda m: r.subset_simulation(
        state(m), samples_per_level=100, seed=3, sampler=sampler, **options
    )


def nested(m: ProbabilisticModel) -> Any:
    """Return bounds over an interval, with a search for better ones."""
    interval = (IntervalInput("t", 0.0, 1.0),)
    return p.nested_propagation(
        m, "y", intervals=interval, outer_size=2, inner_size=16, seed=1, refine=2
    )


#: Methods by name: the model, the analysis, and the largest number of requests that a
#: model for whole batches may get.
METHODS: dict[str, tuple[str, Method, int]] = {
    "Sobol": ("waves", lambda m: s.sobol_analysis(m, "y", 32, seed=1), 5),
    "Sobol, all": ("waves", lambda m: s.sobol_analysis_all(m, 32, seed=1), 5),
    "Morris": ("waves", lambda m: s.morris_screening(m, "y", 8, seed=1), 1),
    "FAST": ("waves", lambda m: s.fast_analysis(m, "y", 257, resamples=2, seed=1), 6),
    "RBD": (
        "waves",
        lambda m: s.rbd_fast_analysis(m, "y", 101, replicates=2, seed=1),
        2,
    ),
    "Shapley": (
        "waves",
        lambda m: s.shapley_effects(
            m, "y", variance_samples=40, outer_samples=8, seed=1
        ),
        2,
    ),
    "Shapley, random": (
        "correlated",
        lambda m: s.shapley_effects(
            m, "y", method="random", permutations=9, variance_samples=40, seed=1
        ),
        2,
    ),
    "kernel indices": (
        "waves",
        lambda m: s.model_kernel_sobol_indices(m, "y", 30, seed=1),
        4,
    ),
    "HSIC": ("waves", lambda m: s.model_hsic_indices(m, "y", 30, seed=1), 1),
    "rank indices": (
        "waves",
        lambda m: s.model_rank_sobol_indices(m, "y", 30, seed=1),
        1,
    ),
    "regression": (
        "waves",
        lambda m: s.model_regression_sensitivity(m, "y", 30, seed=1),
        1,
    ),
    "tornado": ("waves", lambda m: s.tornado_analysis(m, "y"), 1),
    "Taylor": ("waves", lambda m: s.taylor_importance_factors(m, "z"), 1),
    "DGSM": (
        "waves",
        lambda m: s.dgsm(m, "y", 20, seed=1, gradient="finite-difference"),
        45,  # some coordinates need a search for their step
    ),
    "active subspace": (
        "waves",
        lambda m: s.active_subspace(m, "y", 20, seed=1, gradient="finite-difference"),
        2,
    ),
    "propagation": ("waves", lambda m: p.propagate(m, 50, seed=1), 1),
    "mixed": ("waves", nested, 20),
    "tensor train": (
        "waves",
        lambda m: surrogates.fit_tensor_train(m, "y", nodes=5, basis="legendre"),
        30,
    ),
    "conditions": (
        "waves",
        lambda m: predict_at_conditions(m, "y", {"t": 1.0}, 30, seed=1),
        1,
    ),
    "Monte Carlo": ("margin", lambda m: r.model_monte_carlo(state(m), 200, seed=1), 1),
    "FORM": ("correlated", lambda m: r.form_hlrf(state(m)), 7),
    "SORM": ("margin", lambda m: r.sorm(state(m)), 9),
    "importance sampling": (
        "margin",
        lambda m: r.design_point_importance_sampling(
            state(m), 200, center=(2, 2), seed=1
        ),
        1,
    ),
    "several design points": ("margin", lambda m: r.find_design_points(state(m)), 350),
    "mixture": (
        "margin",
        lambda m: r.mixture_importance_sampling(
            state(m), [r.form_hlrf(state(m))], samples=200, seed=1
        ),
        9,
    ),
    "cross-entropy": (
        "correlated",
        lambda m: r.cross_entropy_importance_sampling(
            state(m), samples_per_level=200, seed=1
        ),
        5,
    ),
    "improved cross-entropy": (
        "margin",
        lambda m: r.improved_cross_entropy(state(m), samples_per_level=200, seed=1),
        6,
    ),
    "directional": (
        "margin",
        lambda m: r.directional_simulation(state(m), 16, seed=1, antithetic=True),
        9,
    ),
    "Metropolis": ("margin", subset("mma"), 32),
    "conditional samples": ("correlated", subset("cs"), 22),
    "adaptive samples": ("margin", subset("acs", adaptation_chains=5), 62),
    "Hamiltonian": ("margin", subset("hmc", adaptation_chains=5), 62),
    "system": (
        "margin",
        lambda m: r.system_failure_probability(
            [state(m), state(m, 0.5)], samples=200, seed=1
        ),
        1,
    ),
    "surrogate": (
        "margin",
        lambda m: r.ak_mcs(
            state(m), 300, initial_size=12, max_added=3, seed=1, target_cov=1.0
        ),
        3,
    ),
}


def text(value: Any, depth: int = 0) -> Any:
    """Return a result as nested tuples that can be compared bit by bit."""
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, tuple | list):
        return tuple(text(v, depth + 1) for v in value)
    if isinstance(value, Mapping):
        return tuple((k, text(v, depth + 1)) for k, v in value.items())
    fields = getattr(value, "__dataclass_fields__", None)
    if fields and depth < 6:
        left_out = ("function", "inputs", "limit_state", "model", "surrogate")
        found = [(k, getattr(value, k)) for k in fields if k not in left_out]
        return tuple((k, text(v, depth + 1)) for k, v in found)
    return value if isinstance(value, int | str) else None


class Methods(unittest.TestCase):
    """The way in which the points are run does not show in the results."""

    def test_the_results_do_not_depend_on_the_way(self) -> None:
        """Alone, in threads, and by a model for whole batches."""
        with ThreadPoolExecutor(4) as pool:
            for name, (kind, method, most) in METHODS.items():
                with self.subTest(method=name):
                    alone, one = model(kind)
                    expected = text(method(alone))
                    self.assertEqual(alone.evaluations, one.runs)
                    threads, two = model(kind)
                    with threads.evaluation_context(executor=pool, batch=3):
                        self.assertEqual(text(method(threads)), expected)
                    self.assertEqual((threads.evaluations, two.runs), (one.runs,) * 2)
                    batches, three = model(kind, together=True)
                    self.assertEqual(text(method(batches)), expected)
                    self.assertEqual((batches.evaluations, three.runs), (one.runs,) * 2)
                    self.assertLessEqual(three.requests, most)
                    self.assertLess(three.requests, 0.5 * one.runs + 1)

    def test_an_error_of_the_model_ends_them(self) -> None:
        """The error of the first failing point is raised, with every policy."""

        def ending(own: Callable[..., Any]) -> Callable[..., Any]:
            def function(x: Mapping[str, float]) -> Any:
                if x["a"] > 0.9:
                    raise ValueError("no solution there")
                return own(x)

            return function

        left_out = {
            *(
                "FORM",
                "SORM",
                "Taylor",
                "several design points",
                "mixture",
            ),  # no such point
            *("propagation", "conditions", "HSIC", "rank indices"),  # follow the policy
        }
        with ThreadPoolExecutor(4) as pool:
            for name, (kind, method, _) in METHODS.items():
                if name in left_out:
                    continue
                function = ending(waves if kind == "waves" else margin)
                for policy, error in (
                    ("raise", ValueError),
                    ("skip", ModelEvaluationError),
                ):
                    for options in ({}, {"executor": pool}):
                        with self.subTest(method=name, policy=policy, way=len(options)):
                            m, own = model(kind, function=function, on_failure=policy)
                            with m.evaluation_context(**options):
                                with self.assertRaisesRegex(error, "no solution"):
                                    method(m)
                            made = m.evaluations + m.failed_evaluations
                            self.assertEqual(made, own.runs)

    def test_a_cache_serves_all_of_them(self) -> None:
        """A second analysis makes no run."""
        for name, (kind, method, _) in METHODS.items():
            with self.subTest(method=name):
                m, own = model(kind)
                with m.evaluation_context(cache=EvaluationCache()):
                    method(m)
                    runs = own.runs
                    method(m)
                self.assertEqual(own.runs, runs)

    def test_two_models_in_one_system(self) -> None:
        """Each model runs once for each point, and all components share it."""
        first, one = model("margin", together=True)
        second, two = model("margin", together=True)
        parts = [state(first), state(second, 0.4), state(first, 0.6)]
        for kind in ("series", "parallel"):
            for method in ("mc", "is"):
                with self.subTest(kind=kind, method=method):
                    before = one.requests, two.requests
                    found = r.system_failure_probability(
                        parts,
                        kind=kind,  # type: ignore[arg-type]
                        method=method,  # type: ignore[arg-type]
                        samples=100,
                        seed=1,
                        forms=[r.form_hlrf(state(model("margin")[0]))] * 3,
                    )
                    self.assertEqual(found.evaluations, 200)
                    after = one.requests, two.requests
                    self.assertEqual(after, (before[0] + 1, before[1] + 1))

    def test_limit_states_at_many_points(self) -> None:
        """Physical and standard coordinates, on both sides of a threshold."""
        m, _ = model("correlated")
        points = [(0.1 * k, 1.0 - 0.2 * k) for k in range(8)]
        for failure in ("above", "below"):
            own = r.ModelLimitState(m, "y", 1.5, failure=failure)  # type: ignore[arg-type]
            with self.subTest(failure=failure):
                physical = tuple(own.physical(x) for x in points)
                self.assertEqual(own.physical_many(iter(points)), physical)
                standard = tuple(own.standard(x) for x in points)
                self.assertEqual(own.standard_many(iter(points)), standard)

    def test_a_study_keeps_the_runs_before_an_error(self) -> None:
        """All quantities of a study share their runs, also those before an error."""

        def ending(x: Mapping[str, float]) -> dict[str, float]:
            if x["a"] > 3.0:
                raise ValueError("no solution there")
            return waves(x)

        m, own = model("waves", function=ending)
        study = UQStudy(m, seed=1)
        with self.assertRaisesRegex(ValueError, "no solution"):
            study.sensitivity("y", size=32, bootstrap=0)
        self.assertEqual(m.evaluations + m.failed_evaluations, own.runs)
        # The runs before the error are made once, the failing one by each analysis.
        self.assertLessEqual(m.failed_evaluations, 3)
        good, one = model("waves")
        study = UQStudy(good, seed=1)
        study.sensitivity("y", size=32, bootstrap=0)
        self.assertEqual(one.runs, 160)

    def test_a_study_with_another_law_keeps_its_executor(self) -> None:
        """Later stages of a study run in the same context."""
        m, own = model("waves", together=True)
        study = UQStudy(m, seed=1)
        cache = EvaluationCache()
        with m.evaluation_context(cache=cache):
            study.with_inputs(m.inputs)
            study.propagate(20)
            self.assertEqual((own.runs, len(cache)), (20, 20))


class Levels(unittest.TestCase):
    """The chains of a level that run together are the chains of before."""

    @staticmethod
    def chain(
        evaluate: Callable[[Vector], float],
        first: tuple[Vector, float],
        threshold: float,
        length: int,
        candidate: Callable[[Vector], Vector],
    ) -> tuple[list[Vector], list[float], int]:
        """Run one chain alone; a candidate that is the state costs no run."""
        (state_now, value), accepted = first, 0
        points, values = [state_now], [value]
        for _ in range(length - 1):
            new = candidate(state_now)
            if new != state_now:
                there = evaluate(new)
                if there <= threshold:
                    state_now, value = new, there
                    accepted += 1
            points.append(state_now)
            values.append(value)
        return points, values, accepted

    def one_by_one(
        self,
        sampler: str,
        evaluate: Any,
        generator: random.Random,
        seeds: Any,
        **o: Any,
    ) -> tuple[list[Vector], list[float], int, float]:
        """Return the states, values, acceptances and scale of chains in a row."""
        size, scale = len(seeds[0][0]), o["scale"]
        gauss = generator.gauss

        def metropolis(now: Vector) -> Vector:
            found = []
            for x in now:
                trial = x + scale * gauss(0.0, 1.0)
                ratio = math.exp(0.5 * (x * x - trial * trial))
                found.append(trial if generator.random() < ratio else x)
            return tuple(found)

        def conditional(now: Vector) -> Vector:
            return tuple(
                a * x + b * gauss(0.0, 1.0)
                for x, a, b in zip(now, rho, sigma, strict=True)
            )

        def rates() -> tuple[list[float], list[float]]:
            if sampler == "hmc":
                return [math.cos(scale)] * size, [math.sin(scale)] * size
            if sampler == "cs":
                return [scale] * size, [math.sqrt(1.0 - scale * scale)] * size
            spreads = [min(scale * b, 1.0) for b in base]
            return [math.sqrt(1.0 - b * b) for b in spreads], spreads

        if sampler in ("acs", "hmc"):
            generator.shuffle(seeds)
        base = _levels._seed_spreads(seeds, size) if o["by_seeds"] else [1.0] * size
        rho, sigma = rates() if sampler != "mma" else ([], [])
        points: list[Vector] = []
        values: list[float] = []
        accepted, window, updates = 0, [], 0
        for k, (first, length) in enumerate(zip(seeds, o["lengths"], strict=True)):
            step = metropolis if sampler == "mma" else conditional
            found = self.chain(evaluate, first, o["threshold"], length, step)
            points += found[0]
            values += found[1]
            accepted += found[2]
            rate = found[2] / (length - 1)
            window.append(min(rate, 1.0))
            if sampler in ("acs", "hmc") and (k + 1) % o["window"] == 0:
                mean = math.fsum(window) / len(window)
                window = []
                if sampler == "acs":
                    updates += 1
                    move = (mean - 0.44) / math.sqrt(updates)
                    scale = math.exp(math.log(scale) + move)
                elif not 0.3 <= mean <= 0.5:
                    limit = 0.3 if mean < 0.3 else 0.5
                    factor = math.exp((mean - limit) / 2.0)
                    scale = math.asin(min(1.0, math.sin(scale) * factor))
                rho, sigma = rates()
        return points, values, accepted, scale

    def test_all_samplers(self) -> None:
        """States, values, acceptances, scales, calls and the state of the generator."""
        lengths = [7, 7, 7, 6, 6, 6, 6]
        for number in range(6):
            stream = random.Random(number)
            size = 1 + number % 4

            def value(x: Vector) -> float:
                return 2.5 - sum(x) + 0.1 * x[0] ** 2

            seeds = [
                (x, value(x))
                for x in (
                    tuple(stream.gauss(1.0, 0.7) for _ in range(size)) for _ in lengths
                )
            ]
            for sampler, scale in (
                ("mma", 1.1),
                ("cs", 0.8),
                ("acs", 0.6),
                ("hmc", 1.3),
            ):
                for by_seeds in (False, True) if sampler == "acs" else (False,):
                    calls: list[Vector] = []

                    def evaluate(x: Vector, calls: list[Vector] = calls) -> float:
                        calls.append(x)
                        return value(x)

                    own = [6] * 7 if sampler == "mma" else lengths
                    one, two = random.Random(number), random.Random(number)
                    expected = self.one_by_one(
                        sampler,
                        evaluate,
                        one,
                        list(seeds),
                        scale=scale,
                        lengths=own,
                        threshold=2.0,
                        window=3,
                        by_seeds=by_seeds,
                    )
                    before = sorted(calls)
                    calls.clear()
                    given = list(seeds)
                    if sampler == "mma":
                        found = _levels.metropolis_level(
                            evaluate, two, given, 2.0, 6, 1.1
                        )
                    elif sampler == "cs":
                        found = _levels.conditional_level(
                            evaluate, two, given, 2.0, own, scale
                        )
                    elif sampler == "acs":
                        kind = "seeds" if by_seeds else "unit"
                        found = _levels.adaptive_level(
                            evaluate, two, given, 2.0, own, scale, kind, 3, 0.44
                        )
                    else:
                        found = _levels.hamiltonian_level(
                            evaluate, two, given, 2.0, own, scale, 3
                        )
                    with self.subTest(seed=number, sampler=sampler, by_seeds=by_seeds):
                        self.assertEqual(
                            (found.points, found.values, found.accepted, found.carry),
                            expected,
                        )
                        self.assertEqual(sorted(calls), before)
                        self.assertEqual(one.getstate(), two.getstate())
                        self.assertEqual(found.lengths, own)
                        self.assertEqual(found.proposed, sum(own) - 7)


if __name__ == "__main__":
    unittest.main()
