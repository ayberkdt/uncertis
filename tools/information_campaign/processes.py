"""Gaussian processes with thousands of points, and events that trigger events.

References:
    [EQ-SUR-NEAR-001], [EQ-SUR-NEAR-003], [EQ-SUR-NEAR-004],
    [EQ-PROC-TRIGGER-002], [EQ-PROC-TRIGGER-003], [EQ-PROC-TRIGGER-004],
    [EQ-PROC-TRIGGER-005].

"""

from __future__ import annotations

import math
import random
import time
from typing import Any

import numpy as np
from scipy import linalg, optimize, stats

from tools.groups_campaign._tally import Tally
from uncertis.stats.processes import TriggeredEvents, fit_triggered_events
from uncertis.uq.surrogates import fit_neighbour_process, neighbour_process


def _kernel(name: str, a: Any, b: Any) -> Any:
    """Return a table of correlations for points in units of the lengths.

    References:
        [EQ-SUR-GP-001], [EQ-SUR-GP-002], [EQ-SUR-GP-008].

    """
    squares = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    lag = np.sqrt(np.maximum(squares, 0.0))
    if name == "matern52":
        s = math.sqrt(5) * lag
        return (1 + s + s * s / 3) * np.exp(-s)
    if name == "matern32":
        s = math.sqrt(3) * lag
        return (1 + s) * np.exp(-s)
    return np.exp(-0.5 * lag * lag)


def _dense(
    points: Any,
    columns: Any,
    lengths: Any,
    variance: float,
    noise: float,
    kernel: str,
    places: Any,
    functions: Any,
) -> tuple[float, Any, Any, Any]:
    """Return likelihood, trend, means and variances with full tables.

    References:
        [REF-RASMUSSEN-WILLIAMS-2006, Section 2.7].

    """
    a, b = points / lengths, places / lengths
    table = variance * _kernel(kernel, a, a) + noise * np.eye(len(a))
    factor = linalg.cholesky(table, lower=True)
    white = linalg.solve_triangular(factor, columns, lower=True)
    y, h = white[:, 0], white[:, 1:]
    spread = np.linalg.inv(h.T @ h) if h.shape[1] else np.zeros((0, 0))
    best = spread @ (h.T @ y)
    rest = y - h @ best
    logs = 2 * np.log(np.diag(factor)).sum() + len(a) * math.log(2 * math.pi)
    links = linalg.solve_triangular(
        factor, variance * _kernel(kernel, a, b), lower=True
    )
    gaps = functions.T - h.T @ links
    means = functions @ best + links.T @ rest
    variances = variance - (links * links).sum(0) + (gaps * (spread @ gaps)).sum(0)
    return -0.5 * (logs + rest @ rest), best, means, variances


def large_processes(rng: random.Random, count: int) -> Tally:
    """Compare processes with neighbours with full tables.

    References:
        [EQ-SUR-NEAR-001], [EQ-SUR-NEAR-003], [EQ-SUR-NEAR-004].

    """
    tally = Tally()
    trends: tuple[Any, ...] = (lambda p: (1.0,), lambda p: (), lambda p: (1.0, p[0]))
    kernels = ("matern32", "matern52", "squared_exponential")
    for number in range(count):
        size, wide = rng.randint(5, 60), rng.randint(1, 4)
        points = [[3 * rng.random() for _ in range(wide)] for _ in range(size)]
        places = [[3 * rng.random() for _ in range(wide)] for _ in range(5)]
        lengths = [rng.uniform(0.3, 3.0) for _ in range(wide)]
        variance = rng.uniform(0.2, 5.0)
        noise = variance * rng.uniform(1e-4, 0.5)
        values = [rng.gauss(1, 2) for _ in range(size)]
        kernel, trend = kernels[number % 3], trends[rng.randrange(3)]
        columns = [[y, *trend(p)] for y, p in zip(values, points, strict=True)]
        functions = np.array([trend(p) for p in places]).reshape(5, -1)
        whole, best, means, variances = _dense(
            np.array(points),
            np.array(columns),
            np.array(lengths),
            variance,
            noise,
            kernel,
            np.array(places),
            functions,
        )
        found = neighbour_process(
            points,
            values,
            lengths=lengths,
            variance=variance,
            noise=noise,
            kernel=kernel,
            neighbours=size,
            trend=trend,
        )
        gaps = [abs(found.log_likelihood - whole) / (1 + abs(whole))]
        gaps += [abs(a - b) for a, b in zip(found.coefficients, best, strict=True)]
        for place, mean, spread in zip(places, means, variances, strict=True):
            value, width = found.predict_with_variance(place)
            gaps += [abs(value - mean), abs(width - spread) / variance]
        tally.note("difference to full tables", max(gaps))
        tally.expect(max(gaps) <= 1e-9, f"full tables {max(gaps):.1e}")

    for kernel, noise, size in (
        ("matern52", 0.01, 5000),
        ("matern32", 0.01, 5000),
        ("matern52", 1e-4, 5000),
        ("squared_exponential", 0.01, 3000),
    ):
        name = f"{kernel}, noise {noise:g}, {size} points"
        draw = np.random.default_rng(rng.randrange(10**9))
        cloud, lengths = draw.random((size + 1000, 2)), np.array([0.2, 0.3])
        table = _kernel(kernel, cloud / lengths, cloud / lengths)
        root = np.linalg.cholesky(table + 1e-9 * np.eye(len(cloud)))
        function = 1.5 + root @ draw.normal(size=len(cloud))
        values = function[:size] + math.sqrt(noise) * draw.normal(size=size)
        truth = function[size:]
        columns = np.column_stack([values, np.ones(size)])
        exact = _dense(
            cloud[:size], columns, lengths, 1.0, noise, kernel, cloud[size:],
            np.ones((1000, 1)),
        )  # fmt: skip
        found = neighbour_process(
            cloud[:size].tolist(),
            values.tolist(),
            lengths=lengths.tolist(),
            variance=1.0,
            noise=noise,
            kernel=kernel,
        )
        loss = (exact[0] - found.log_likelihood) / size
        tally.note(f"{name}: loss per point", loss)
        laws = [found.predict_with_variance(p) for p in cloud[size:].tolist()]
        ratio = math.sqrt(math.fsum(v for _, v in laws) / exact[3].sum())
        errors = np.array([m for m, _ in laws]) - truth
        seen = math.sqrt((errors**2).mean() / ((exact[2] - truth) ** 2).mean())
        tally.note(f"{name}: expected excess error in %", 100 * (ratio - 1))
        tally.note(f"{name}: excess error in %", 100 * (seen - 1))
        begin = time.perf_counter()
        fitted = fit_neighbour_process(
            cloud[:size].tolist(), values.tolist(), kernel=kernel
        )
        taken = time.perf_counter() - begin
        tally.note(f"{name}: seconds of the fit", taken)
        laws = [fitted.predict_with_variance(p) for p in cloud[size:].tolist()]
        inside = [
            abs(m - t) <= 1.6449 * math.sqrt(v)
            for (m, v), t in zip(laws, truth, strict=True)
        ]
        tally.note(f"{name}: share in intervals of 90 %", sum(inside) / 1000)
        if kernel == "matern52":
            tally.expect(loss <= 0.01, f"{name}: loss {loss:.4f}")
            tally.expect(seen <= 1.01, f"{name}: error {seen:.4f}")
            tally.expect(taken <= 600, f"{name}: {taken:.0f} s")
    return tally


def _double_sum(model: TriggeredEvents, times: Any, kinds: Any, end: float) -> float:
    """Return the logarithm of a likelihood by its definition.

    References:
        [EQ-PROC-TRIGGER-002].

    """
    terms = []
    for n, (time_, kind) in enumerate(zip(times, kinds, strict=True)):
        row, decay = model.followers[kind], model.decays[kind]
        rate = model.rates[kind] + math.fsum(
            row[other] * decay * math.exp(-decay * (time_ - earlier))
            for earlier, other in zip(times[:n], kinds[:n], strict=True)
        )
        terms.append(math.log(rate))
    for rate, row, decay in zip(
        model.rates, model.followers, model.decays, strict=True
    ):
        terms.append(-rate * end)
        terms += [
            row[kind] * (math.exp(-decay * (end - time_)) - 1)
            for time_, kind in zip(times, kinds, strict=True)
        ]
    return math.fsum(terms)


def triggered_events(rng: random.Random, count: int) -> Tally:
    """Check likelihood, fit, clock and forecasts of events that trigger events.

    References:
        [EQ-PROC-TRIGGER-002], [EQ-PROC-TRIGGER-003], [EQ-PROC-TRIGGER-004],
        [EQ-PROC-TRIGGER-005].

    """
    tally = Tally()
    for _ in range(count):
        size = rng.randint(1, 3)
        model = TriggeredEvents(
            tuple(rng.uniform(0.1, 1) for _ in range(size)),
            tuple(
                tuple(rng.uniform(0, 0.9 / size) for _ in range(size))
                for _ in range(size)
            ),
            tuple(rng.uniform(0.2, 5) for _ in range(size)),
        )
        times, kinds = model.sample(30.0, seed=rng.randrange(10**9))
        exact = _double_sum(model, times, kinds, 30.0)
        gap = abs(model.log_likelihood(times, kinds, end=30.0) - exact)
        tally.note("difference to the double sum", gap / (1 + abs(exact)))
        tally.expect(gap <= 1e-12 * (1 + abs(exact)), f"double sum {gap:.1e}")

    truth = TriggeredEvents((0.5,), ((0.5,),), (2.0,))
    held, refused = [0, 0, 0], 0
    for number in range(count):
        times, _ = truth.sample(400.0, seed=rng.randrange(10**9))
        fitted = fit_triggered_events(times, end=400.0)
        tally.note("proved gap of a fit", max(fitted.gaps))
        for k, value in enumerate((0.5, 0.5, 2.0)):
            low, high = fitted.interval(0, k)
            held[k] += low <= value <= high
        gaps = truth.rescaled_gaps(times, end=400.0)[0]
        refused += stats.kstest(gaps, "expon").pvalue < 0.05
        if number < 20:
            other = optimize.minimize(
                lambda p, times=times: (
                    -TriggeredEvents(
                        (math.exp(p[0]),), ((math.exp(p[1]),),), (math.exp(p[2]),)
                    ).log_likelihood(times, end=400.0)
                ),
                [math.log(0.5), math.log(0.5), math.log(2.0)],
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000},
            )
            lead = fitted.log_likelihood + other.fun
            tally.note("lead over another search", lead)
            tally.expect(lead >= -1e-7, f"another search is better by {-lead:.1e}")
    for name, number in zip(("base rate", "followers", "decay"), held, strict=True):
        tally.note(f"{name}: share of right intervals", number / count)
        tally.expect(number >= 0.9 * count, f"{name}: {number} of {count}")
    low, high = stats.binom.interval(0.99, count, 0.05)
    tally.note("true model refused at 5 %", refused / count)
    tally.expect(low <= refused <= high, f"refused {refused} of {count}")

    model = TriggeredEvents((0.3, 0.1), ((0.3, 0.5), (0.2, 0.1)), (1.0, 3.0))
    draws = [model.sample(4.0, seed=rng.randrange(10**9)) for _ in range(20_000)]
    whole = model.expected_events((), end=1e-9, horizon=4.0)
    for kind in range(2):
        numbers = [k.count(kind) for _, k in draws]
        error = float(np.mean(numbers)) - whole[kind]
        spread = float(np.std(numbers)) / math.sqrt(len(draws))
        tally.note("expected number, standard errors", abs(error) / spread)
        tally.expect(abs(error) <= 4 * spread, "expected number of events")
    calm = model.no_event((), end=1e-9, horizon=4.0)
    share = sum(not t for t, _ in draws) / len(draws)
    spread = math.sqrt(calm * (1 - calm) / len(draws))
    tally.note("no event, standard errors", abs(share - calm) / spread)
    tally.expect(abs(share - calm) <= 4 * spread, "probability of no event")
    return tally
