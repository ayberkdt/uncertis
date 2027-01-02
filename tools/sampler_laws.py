"""Compare the draws of every sampler with laws that are known exactly (ADR-0761).

Usage (from the repository root; needs NumPy)::

    python tools/sampler_laws.py --draws 10000000 --workers 2 --out laws.json
    python tools/sampler_laws.py --draws 200000 --samplers langevin --laws skewed
    python tools/sampler_laws.py --page laws.json

Every chain starts at an exact draw of its law. A sampler that leaves the law unchanged
then has an exact draw at every step, no matter how slowly it moves, and the mean of any
quantity over a chain has the exact expectation. The chains are independent, so their
spread gives the standard error of the mean over all of them, and the error in units of
it is a standard normal number. There is no warm-up that could be too short and no
estimate of an autocorrelation. Two samplers tune themselves in a warm-up. Their draws
are only nearly exact, so they run chains of 10,000 draws. The exact draws themselves
are compared as well. This shows that the reference is right.

The coordinates of a draw are turned into independent uniform numbers, the first by its
distribution function and every other one by that for given values of those before it.
For each of them nine probabilities, the mean and the square are compared, and for each
pair the product. If the law has four moments, means and squares of the coordinates
themselves are compared as well.

``--page`` writes the table of the results into the document that explains them.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "research" / "computing-core" / "samplers.md"
BEGIN, END = "<!-- table: begin -->\n", "<!-- table: end -->\n"
LEVELS = (0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)
#: A probability is only compared if so many draws are expected beyond it.
RARE = 2_000
#: An error above so many standard errors is taken as one of the sampler. Among 4,000
#: right results one exceeds it with a probability of 0.2 percent.
LIMIT = 5.0
#: Draws of one run of parallel tempering
TEMPERED = 100
#: The name of the law in this case
LADDER = "normal at four temperatures"

Array = Any
Point = Sequence[Any]


# -- Distribution functions ------------------------------------------------------------


def of_every_entry(function: Callable[[float], float], values: Array) -> Array:
    """Return an array with the values of a function of one number."""
    import numpy

    return numpy.frompyfunc(function, 1, 1)(values).astype(float)


def normal(x: Array) -> Array:
    """Return the distribution function of the standard normal law."""
    return 0.5 * of_every_entry(math.erfc, x * -math.sqrt(0.5))


def student(x: Array) -> Array:
    """Return the distribution function of Student's law for three degrees."""
    import numpy

    t = x / math.sqrt(3.0)
    return 0.5 + (t / (1.0 + t * t) + numpy.arctan(t)) / math.pi


def gammas(x: Array) -> Array:
    """Return the distribution functions of gamma variables with shapes 0.5 and 3."""
    import numpy

    one, two = x[:, 0], x[:, 1]
    first = of_every_entry(math.erf, numpy.sqrt(one))
    left_over = numpy.exp(-two) * (1.0 + two + 0.5 * two * two)
    return numpy.stack([first, 1.0 - left_over], 1)


# -- Laws ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Law:
    """A law with a density for the samplers and exact draws.

    Args:
        spread: About the standard deviation of every coordinate.
        density: Logarithm of the density up to a constant.
        draw: Returns exact draws for a generator of NumPy and a number of rows.
        uniform: Turns rows of draws into independent uniform numbers.
        moments: Mean and variance of every coordinate, or ``None``.

    """

    spread: tuple[float, ...]
    density: Callable[[Point], Any]
    draw: Callable[[Any, int], Array]
    uniform: Callable[[Array], Array]
    moments: tuple[tuple[float, float], ...] | None


def normal_law() -> Law:
    """Return three normal numbers, two of them with a correlation of 0.9."""
    import numpy

    rest = math.sqrt(0.19)

    def density(x: Point) -> Any:
        a, b, c = x[0] - 1.0, x[1] - 0.9 * x[0], x[2] / 2.0
        return -0.5 * (a * a + b * b / 0.19 + c * c)

    def draw(g: Any, count: int) -> Array:
        z = g.standard_normal((count, 3))
        first = 1.0 + z[:, 0]
        return numpy.stack([first, 0.9 * first + rest * z[:, 1], 2.0 * z[:, 2]], 1)

    def uniform(x: Array) -> Array:
        parts = [x[:, 0] - 1.0, (x[:, 1] - 0.9 * x[:, 0]) / rest, x[:, 2] / 2.0]
        return normal(numpy.stack(parts, 1))

    moments = ((1.0, 1.0), (0.9, 1.0), (0.0, 4.0))
    return Law((1.0, 1.0, 2.0), density, draw, uniform, moments)


def skewed_law() -> Law:
    """Return the logarithms of two gamma variables with shapes 0.5 and 3."""
    import numpy

    from uncertis.numerics import admath

    shapes = numpy.array([0.5, 3.0])

    def density(x: Point) -> Any:
        first = 0.5 * x[0] - admath.exp(x[0])
        return first + 3.0 * x[1] - admath.exp(x[1])

    def draw(g: Any, count: int) -> Array:
        # A gamma variable of shape a is one of shape a + 1 times U^(1/a).
        size = g.standard_gamma(shapes + 1.0, (count, 2))
        return numpy.log(size) + numpy.log(g.random((count, 2))) / shapes

    # The digamma and the trigamma function at 1/2 and at 3
    euler, square = 0.5772156649015329, math.pi * math.pi
    first = (-euler - 2.0 * math.log(2.0), square / 2.0)
    moments = (first, (1.5 - euler, square / 6.0 - 1.25))
    return Law((2.2, 0.63), density, draw, lambda x: gammas(numpy.exp(x)), moments)


def heavy_law() -> Law:
    """Return two independent numbers with Student's law for three degrees."""
    from uncertis.numerics import admath

    def density(x: Point) -> Any:
        return -2.0 * sum(admath.log(1.0 + v * v / 3.0) for v in x)

    return Law(
        (1.7, 1.7),
        density,
        lambda g, count: g.standard_t(3.0, (count, 2)),
        student,
        None,
    )


def two_humps() -> Law:
    """Return a mixture of two normal laws, beside a normal number."""
    import numpy

    from uncertis.numerics import admath

    def density(x: Point) -> Any:
        one, two = x[0] + 2.0, (x[0] - 1.5) / 0.7
        both = 0.3 * admath.exp(-0.5 * one * one) + admath.exp(-0.5 * two * two)
        return admath.log(both) - 0.5 * x[1] * x[1]

    def draw(g: Any, count: int) -> Array:
        z = g.standard_normal((count, 2))
        left = g.random(count) < 0.3
        z[:, 0] = numpy.where(left, z[:, 0] - 2.0, 1.5 + 0.7 * z[:, 0])
        return z

    def uniform(x: Array) -> Array:
        first = 0.3 * normal(x[:, 0] + 2.0) + 0.7 * normal((x[:, 0] - 1.5) / 0.7)
        return numpy.stack([first, normal(x[:, 1])], 1)

    # 0.3 : 0.7 / 0.7 is the ratio of the two heights.
    mean = -0.6 + 1.05
    square = 0.3 * 5.0 + 0.7 * (0.49 + 2.25)
    return Law(
        (1.8, 1.0),
        density,
        draw,
        uniform,
        ((mean, square - mean * mean), (0.0, 1.0)),
    )


def curved_law() -> Law:
    """Return a normal number and one that follows its square."""
    import numpy

    def density(x: Point) -> Any:
        one, two = x[0] / 1.5, 2.0 * (x[1] - 0.5 * x[0] * x[0])
        return -0.5 * (one * one + two * two)

    def draw(g: Any, count: int) -> Array:
        z = g.standard_normal((count, 2))
        first = 1.5 * z[:, 0]
        return numpy.stack([first, 0.5 * first * first + 0.5 * z[:, 1]], 1)

    def uniform(x: Array) -> Array:
        two = 2.0 * (x[:, 1] - 0.5 * x[:, 0] ** 2)
        return normal(numpy.stack([x[:, 0] / 1.5, two], 1))

    second = 0.25 * 2.0 * 1.5**4 + 0.25
    return Law((1.5, 1.7), density, draw, uniform, ((0.0, 2.25), (1.125, second)))


def walled_law() -> Law:
    """Return an exponential number and one between zero and one, inside of walls."""
    import numpy

    from uncertis.numerics import admath

    def density(x: Point) -> Any:
        if x[0] <= 0.0 or x[1] <= 0.0 or x[1] >= 1.0:
            return -math.inf
        return -x[0] + admath.log(x[1])

    def draw(g: Any, count: int) -> Array:
        first = g.standard_exponential(count)
        return numpy.stack([first, numpy.sqrt(1.0 - g.random(count))], 1)

    def uniform(x: Array) -> Array:
        return numpy.stack([-numpy.expm1(-x[:, 0]), x[:, 1] ** 2], 1)

    return Law(
        (1.0, 0.24), density, draw, uniform, ((1.0, 1.0), (2.0 / 3.0, 1.0 / 18.0))
    )


def ten_scales() -> Law:
    """Return ten normal numbers with standard deviations from 0.1 to 10."""
    import numpy

    scales = [10.0 ** (-1.0 + 2.0 * k / 9.0) for k in range(10)]
    sizes = numpy.array(scales)

    def density(x: Point) -> Any:
        return -0.5 * sum((v / s) * (v / s) for v, s in zip(x, scales, strict=True))

    return Law(
        tuple(scales),
        density,
        lambda g, count: sizes * g.standard_normal((count, 10)),
        lambda x: normal(x / sizes),
        tuple((0.0, s * s) for s in scales),
    )


LAWS: dict[str, Callable[[], Law]] = {
    "normal": normal_law,
    "skewed": skewed_law,
    "heavy tails": heavy_law,
    "two humps": two_humps,
    "curved": curved_law,
    "walls": walled_law,
    "ten scales": ten_scales,
}


# -- Samplers --------------------------------------------------------------------------

#: A function that runs chains from given points. It returns the draws in three
#: dimensions: groups of draws that depend on each other, draws, and coordinates.
Run = Callable[[list[list[float]], int, int], Array]
QUIET = {"check_convergence": False}


@dataclass(frozen=True, slots=True)
class Setting:
    """A sampler with settings that suit a law.

    Args:
        run: The sampler.
        points: Number of points that a group starts from.
        groups: Number of groups in one run.
        length: Number of draws of one chain.

    """

    run: Run
    points: int = 1
    groups: int = 20
    length: int = 100


def diagonal(values: Sequence[float]) -> list[list[float]]:
    """Return a diagonal matrix."""
    size = range(len(values))
    return [[v if i == j else 0.0 for j in size] for i, v in enumerate(values)]


def samplers(law: Law) -> dict[str, Setting]:
    """Return every sampler with settings that suit a law."""
    import numpy

    from uncertis.numerics import recorded
    from uncertis.stats.inference.mcmc import core, ensemble, hamiltonian, langevin, pcn
    from uncertis.stats.inference.mcmc import delayed_acceptance as delayed
    from uncertis.stats.inference.mcmc import slice as slices

    n = len(law.spread)
    wide = [2.0 * s for s in law.spread]

    def beside_unit(x: Point) -> Any:
        """Return the density without that of standard normal numbers."""
        total = law.density(x)
        for v in x:
            total = total + 0.5 * v * v
        return total

    def beside_wide(x: Point) -> Any:
        """Return the density without that of a wide normal law."""
        total = law.density(x)
        for v, w in zip(x, wide, strict=True):
            total = total + 0.5 * (v / w) * (v / w)
        return total

    density = recorded(law.density, (n,))
    unit = recorded(beside_unit, (n,))
    other = recorded(beside_wide, (n,))
    share = 2.4 / math.sqrt(n)
    proposal = diagonal([(share * s) ** 2 for s in law.spread])
    ellipse = diagonal([w * w for w in wide])
    recording = {"gradient": "auto-recorded"}
    fixed = {
        "adapt_step_size": False,
        "adapt_metric": False,
        "warmup": 0,
        "initial_inverse_metric": diagonal([s * s for s in law.spread]),
        "step_size": 0.9 / n**0.25,
        **recording,
    }

    def chains(function: Callable[..., Any], target: Any = density, **more: Any) -> Run:
        """Return a sampler that runs independent chains."""

        def run(start: list[list[float]], draws: int, seed: int) -> Array:
            found = function(
                *(target, start),
                **{"draws": draws, "chains": len(start), "seed": seed, **QUIET, **more},
            )
            found = getattr(found, "mcmc", found)
            return numpy.array([chain.samples for chain in found.chains])

        return run

    def exact(start: list[list[float]], draws: int, seed: int) -> Array:
        """Return exact draws instead of a chain."""
        g = numpy.random.default_rng([seed, 13])
        return law.draw(g, len(start) * draws).reshape(len(start), draws, n)

    def walkers(start: list[list[float]], draws: int, seed: int) -> Array:
        """Run one group of walkers."""
        found = ensemble.stretch_move_sampler(density, start, draws=draws, seed=seed)
        return numpy.array(found.walkers).reshape(1, -1, n)

    def two_stages(start: list[list[float]], draws: int, seed: int) -> Array:
        """Run one chain with a surrogate that is too flat."""
        found = delayed.delayed_acceptance_metropolis(
            *(density, lambda x: 0.8 * density(x), start[0]),
            step=[1.4 * share * s for s in law.spread],
            samples=draws,
            seed=seed,
        )
        return numpy.array([found.samples])

    hmc, nuts = hamiltonian.hamiltonian_monte_carlo, hamiltonian.no_u_turn_sampler
    walk = core.random_walk_metropolis
    drift = langevin.metropolis_adjusted_langevin
    crank = pcn.preconditioned_crank_nicolson
    step = 1.2 * min(law.spread) / n ** (1.0 / 6.0)
    return {
        "exact draws": Setting(exact),
        "Metropolis": Setting(chains(walk, proposal_covariance=proposal)),
        "Langevin": Setting(chains(drift, step_size=step, **recording)),
        "Hamiltonian": Setting(
            chains(hmc, leapfrog_steps=3, step_size_jitter=0.3, **fixed)
        ),
        "no U-turns": Setting(chains(nuts, **fixed)),
        "no U-turns, slices": Setting(chains(nuts, variant="slice", **fixed)),
        "Crank-Nicolson": Setting(chains(crank, unit, step=0.5, adapt=False, warmup=0)),
        "slices": Setting(chains(slices.slice_sampler, widths=wide)),
        "slices on ellipses": Setting(
            chains(slices.elliptical_slice_sampler, other, prior_covariance=ellipse)
        ),
        "walkers": Setting(walkers, points=max(20, 4 * n), groups=1),
        "two stages": Setting(two_stages, groups=1),
        # These two change their settings during a warm-up. The draws behind it are only
        # nearly exact, so the chains are long.
        "adaptive Metropolis": Setting(
            chains(core.adaptive_metropolis, warmup=1000), groups=4, length=10_000
        ),
        "no U-turns, tuned": Setting(
            chains(nuts, warmup=1000, **recording), groups=4, length=10_000
        ),
    }


def tempered(seed: int, draws: int) -> Array:
    """Return the draws of parallel tempering for a normal law as uniform numbers.

    The law at every temperature is normal as well, so all replicas start at exact
    draws. The prior is a standard normal law in two dimensions.
    """
    import numpy

    from uncertis.numerics import recorded
    from uncertis.stats.inference.mcmc.ensemble import parallel_tempering

    betas = (0.0, 0.1, 0.35, 1.0)
    g = numpy.random.default_rng([seed, 7])
    precision = numpy.array([[6.0, 4.0], [4.0, 9.0]])
    place = numpy.array([1.0, -2.0])

    def likelihood(x: Point) -> Any:
        a, b = x[0] - 1.0, x[1] + 2.0
        return -0.5 * (6.0 * a * a + 8.0 * a * b + 9.0 * b * b)

    start, factor, middle = [], None, None
    for beta in betas:
        whole = numpy.eye(2) + beta * precision
        factor = numpy.linalg.cholesky(numpy.linalg.inv(whole))
        middle = numpy.linalg.solve(whole, beta * precision @ place)
        start.append([float(v) for v in middle + factor @ g.standard_normal(2)])
    found = parallel_tempering(
        recorded(likelihood, (2,)),
        lambda x: -0.5 * (x[0] * x[0] + x[1] * x[1]),
        start,
        betas=betas,
        draws=draws,
        proposal_scale=(1.7, 1.2, 0.8, 0.5),
        seed=seed,
        check_convergence=False,
    )
    rows = numpy.array(found.cold.chains[0].samples)
    return normal(numpy.linalg.solve(factor, (rows - middle).T).T)


# -- Comparison ------------------------------------------------------------------------


def quantities(
    law: Law | None, rows: Array, uniform: Array, levels: Sequence[float]
) -> Array:
    """Return the mean over the draws of every group of everything that is compared.

    Args:
        law: The law, or ``None`` if only the uniform numbers are compared.
        rows: The draws: groups, draws, coordinates.
        uniform: The same as uniform numbers.
        levels: The probabilities that are compared.

    """
    import numpy

    n = uniform.shape[2]
    found = []
    for j in range(n):
        u = uniform[:, :, j]
        found += [(u <= p).mean(1) - p for p in levels]
        found += [u.mean(1) - 0.5, ((u - 0.5) ** 2).mean(1) - 1.0 / 12.0]
    centred = uniform - 0.5
    products = numpy.einsum("gti,gtj->gij", centred, centred) / uniform.shape[1]
    found += [products[:, i, j] for i in range(n) for j in range(i)]
    if law is not None and law.moments is not None:
        for j, (mean, variance) in enumerate(law.moments):
            away = rows[:, :, j] - mean
            found += [away.mean(1), (away * away).mean(1) - variance]
    return numpy.stack(found, 1)


def names_of(law: Law | None, n: int, levels: Sequence[float]) -> list[str]:
    """Return the names of what ``quantities`` returns."""
    found = []
    for j in range(1, n + 1):
        found += [f"P(U{j} <= {p})" for p in levels]
        found += [f"mean of U{j}", f"square of U{j}"]
    found += [f"product of U{i + 1} and U{j + 1}" for i in range(n) for j in range(i)]
    if law is not None and law.moments is not None:
        for j in range(1, n + 1):
            found += [f"mean of X{j}", f"variance of X{j}"]
    return found


Job = tuple[str, str, int, int, tuple[float, ...]]


def part(job: Job) -> tuple[Array, Array, int, int]:
    """Return sums and squares of the means of some groups, and their numbers."""
    import numpy

    sys.path.insert(0, str(ROOT / "src"))
    name, kind, runs, seed, levels = job
    law = LAWS[kind]() if kind in LAWS else None
    values, total = [], 0
    if law is None:
        uniform = numpy.array([tempered(seed + k, TEMPERED) for k in range(runs)])
        values.append(quantities(None, uniform, uniform, levels))
        total = uniform.size // uniform.shape[2]
    else:
        setting = samplers(law)[name]
        g = numpy.random.default_rng([seed, 11])
        for k in range(runs):
            start = law.draw(g, setting.points * setting.groups).tolist()
            rows = setting.run(start, setting.length, seed + k)
            flat = rows.reshape(-1, rows.shape[2])
            uniform = law.uniform(flat).reshape(rows.shape)
            values.append(quantities(law, rows, uniform, levels))
            total += len(flat)
    table = numpy.concatenate(values)
    return table.sum(0), (table * table).sum(0), len(table), total


def compare(
    apply: Callable[..., Any], name: str, kind: str, draws: int, seed: int
) -> dict[str, Any]:
    """Return the errors of one sampler for one law in standard errors.

    Args:
        apply: ``map``, or the same with several processes.
        name: The sampler.
        kind: The law.
        draws: Least number of draws.
        seed: Seed of the first run.

    """
    import numpy

    law = LAWS[kind]() if kind in LAWS else None
    size = TEMPERED
    if law is not None:
        setting = samplers(law)[name]
        size = setting.points * setting.groups * setting.length
    runs = max(8, math.ceil(draws / size))
    levels = tuple(p for p in LEVELS if min(p, 1.0 - p) * runs * size >= RARE - 1)
    step = max(1, math.ceil(runs / 64))
    jobs = [
        (name, kind, min(step, runs - k), seed + 1000 * k, levels)
        for k in range(0, runs, step)
    ]
    started = time.perf_counter()
    parts = list(apply(part, jobs))
    count = sum(p[2] for p in parts)
    mean = sum(p[0] for p in parts) / count
    square = sum(p[1] for p in parts) / count
    spread = numpy.sqrt((square - mean * mean) * count / (count - 1))
    standard = spread / math.sqrt(count)
    errors = mean / standard
    names = names_of(law, len(law.spread) if law else 2, levels)
    worst = int(numpy.argmax(numpy.abs(errors)))
    # So many independent draws give the median with the same standard error.
    middle = [k for k, text in enumerate(names) if text.endswith("<= 0.5)")]
    worth = min(0.25 / float(standard[k]) ** 2 for k in middle)
    return {
        "draws": sum(p[3] for p in parts),
        "independent": round(worth),
        "groups": count,
        "quantities": len(names),
        "largest": float(abs(errors[worst])),
        "where": names[worst],
        "difference": float(mean[worst]),
        "root_mean_square": float(numpy.sqrt(numpy.mean(errors * errors))),
        "seconds": round(time.perf_counter() - started, 1),
    }


# -- The page --------------------------------------------------------------------------


def lines(data: dict[str, Any]) -> list[str]:
    """Return two tables: the errors, and what the draws are worth."""
    found = data["samplers"]
    head = ["| Sampler | " + " | ".join(LAWS) + " |", "|---|" + "---:|" * len(LAWS)]
    errors, worth = list(head), list(head)
    for name, kinds in found.items():
        if name == "tempering":
            continue
        cells = [kinds[kind] for kind in LAWS]
        sizes = [f"{c['largest']:.1f}" for c in cells]
        bold = [
            f"**{v}**" if c["largest"] > data["limit"] else v
            for v, c in zip(sizes, cells, strict=True)
        ]
        errors.append(f"| {name} | " + " | ".join(bold) + " |")
        draws = [f"{c['independent'] / 1000:,.0f}" for c in cells]
        worth.append(f"| {name} | " + " | ".join(draws) + " |")
    other = found["tempering"][LADDER]
    return [
        "Largest error in standard errors:",
        "",
        *errors,
        "",
        f"Parallel tempering for a normal law: {other['largest']:.1f}.",
        "",
        "Independent draws with the same error of the median, in thousands:",
        "",
        *worth,
        "",
        f"Parallel tempering: {other['independent'] / 1000:,.0f}.",
    ]


def page(data: dict[str, Any], text: str) -> str:
    """Return the document with new tables."""
    head, _, rest = text.partition(BEGIN)
    _, _, tail = rest.partition(END)
    return head + BEGIN + "\n".join(lines(data)) + "\n" + END + tail


def main() -> None:
    """Run the comparison or write its table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--samplers", nargs="*", default=[])
    parser.add_argument("--laws", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--page", type=Path, help="write the tables of this JSON file")
    options = parser.parse_args()
    if options.page:
        data = json.loads(options.page.read_text(encoding="utf-8"))
        PAGE.write_text(page(data, PAGE.read_text(encoding="utf-8")), encoding="utf-8")
        return
    sys.path.insert(0, str(ROOT / "src"))
    names = list(samplers(LAWS["normal"]()))
    jobs = [(name, kind) for name in names for kind in LAWS]
    jobs.append(("tempering", LADDER))
    found: dict[str, Any] = {}
    bad = 0
    with ProcessPoolExecutor(options.workers) as pool:
        for name, kind in jobs:
            if options.samplers and name not in options.samplers:
                continue
            if options.laws and kind not in options.laws:
                continue
            result = compare(pool.map, name, kind, options.draws, options.seed)
            found.setdefault(name, {})[kind] = result
            bad += result["largest"] > LIMIT
            print(
                f"{name:22s}{kind:14s}{result['draws']:>12,d}  largest "
                f"{result['largest']:5.2f}  rms {result['root_mean_square']:.2f}  "
                f"{result['seconds']:7.1f} s  {result['where']} "
                f"{result['difference']:+.2e}",
                flush=True,
            )
            if options.out:
                data = {"schema": 1, "limit": LIMIT, "samplers": found}
                text = json.dumps(data, indent=1)
                options.out.write_text(text + "\n", encoding="utf-8")
    print(f"{bad} results beyond {LIMIT} standard errors")


if __name__ == "__main__":
    main()
