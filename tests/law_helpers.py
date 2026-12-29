"""Random laws, designs and rows, and arguments for their kernels (ADR-0718 to 0723)."""

from __future__ import annotations

import math
import random
from array import array
from collections.abc import Callable
from typing import Any

from uncertis.stats import distributions as d
from uncertis.stats.distributions import _families
from uncertis.uq.sampling import designs

Stream = random.Random


def between(stream: Stream, low: float, high: float) -> float:
    """Return a power of ten with an exponent between two numbers."""
    return float(10.0 ** stream.uniform(low, high))


def shape(stream: Stream) -> float:
    """Return a shape: a common one, one of moderate size, or a far one."""
    kind = stream.random()
    if kind < 0.3:
        common = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 50.0, 100.0, 150.0)
        return stream.choice(common)
    return between(stream, -2.0, 3.0) if kind < 0.85 else between(stream, -5.0, 5.0)


def probability(stream: Stream) -> float:
    """Return a number strictly between zero and one, often near one of them."""
    kind = stream.random()
    if kind < 0.5:
        return stream.random() or 0.5
    if kind < 0.7:
        return between(stream, -300.0, -0.01)
    if kind < 0.9:
        return 1.0 - between(stream, -15.0, -0.01)
    return stream.choice((0.5, 0.25, 0.975, 0.025, 2.0**-53, 1.0 - 2.0**-53, 1e-308))


def truncated_normal(stream: Stream) -> d.TruncatedNormal:
    """Return a normal law with one end or two, sometimes very close to each other."""
    while True:
        mu, sigma = stream.gauss(0.0, 3.0), between(stream, -1.0, 1.0)
        lower = mu  # half of the terms of the series for a short interval are zero
        if stream.random() < 0.8:
            lower += sigma * stream.gauss(0.0, 4.0)
        upper = lower + sigma * between(stream, -6.0, 1.5)
        ends = stream.choice(((lower, upper), (lower, None), (None, upper)))
        try:
            return d.TruncatedNormal(mu, sigma, *ends)
        except ValueError:  # no mass between the ends
            continue


#: Laws whose quantiles are found by inversion
INVERTED: tuple[Callable[[Stream], Any], ...] = (
    lambda s: d.Gamma(shape(s), between(s, -4.0, 4.0)),
    lambda s: d.Beta(shape(s), shape(s)),
    lambda s: d.StudentT(shape(s), s.gauss(0.0, 5.0), between(s, -3.0, 3.0)),
    lambda s: d.FisherF(shape(s), shape(s)),
    truncated_normal,
)
#: All other laws in the register
CLOSED: tuple[Callable[[Stream], Any], ...] = (
    lambda s: d.Normal(s.gauss(0.0, 5.0), between(s, -3.0, 3.0)),
    lambda s: d.LogNormal(s.gauss(0.0, 5.0), between(s, -3.0, 1.5)),
    lambda s: d.Uniform(a := s.gauss(0.0, 5.0), a + between(s, -3.0, 3.0)),
    lambda s: d.Exponential(between(s, -3.0, 3.0)),
    lambda s: d.Weibull(shape(s), between(s, -3.0, 3.0)),
    lambda s: d.Gumbel(s.gauss(0.0, 5.0), 2.0, s.choice(("max", "min"))),
    lambda s: d.Triangular(*sorted(s.gauss(0.0, 3.0) for _ in range(3))),
    lambda s: d.Triangular(-1.0, s.choice((-1.0, 2.0)), 2.0),
    lambda s: d.Logistic(s.gauss(0.0, 5.0), between(s, -3.0, 3.0)),
    lambda s: d.Laplace(s.gauss(0.0, 5.0), between(s, -3.0, 3.0)),
    lambda s: d.Cauchy(s.gauss(0.0, 5.0), between(s, -3.0, 3.0)),
    lambda s: d.Pareto(between(s, -3.0, 3.0), shape(s)),
    lambda s: d.Rayleigh(between(s, -3.0, 3.0)),
    lambda s: d.GeneralizedExtremeValue(1.0, 2.0, s.choice((0.0, s.gauss(0.0, 0.4)))),
    lambda s: d.GeneralizedPareto(1.0, 2.0, s.choice((0.0, s.gauss(0.0, 0.4)))),
    lambda s: d.PERT(0.0, s.random(), 1.0 + s.random(), between(s, -1.0, 2.0)),
    lambda s: d.ChiSquare(shape(s)),
)
LAWS = (*INVERTED, *CLOSED)


def inversion(stream: Stream) -> tuple[Any, ...]:
    """Return two tails and a law, which the tests do not spoil."""
    law = stream.choice(INVERTED)(stream)
    known = _families.known_law(law)
    assert known is not None
    first = probability(stream)
    second = min(max(1.0 - first, 1e-300), 1.0 - 2.0**-53)
    tails = (first, second) if stream.random() < 0.5 else (second, first)
    return (*tails, *known, type(law)._invert.__wrapped__, law)


def draws(stream: Stream) -> tuple[Any, ...]:
    """Return a seed, a number of draws and a law."""
    law = stream.choice(LAWS)(stream)
    known = _families.known_law(law)
    assert known is not None
    seed = stream.getrandbits(stream.choice((3, 31, 32, 33, 63, 64)))
    method = type(law).sample  # a chi-square law passes the call on to a gamma law
    method = getattr(method, "__wrapped__", method)

    def draw(size: int, *, seed: int) -> Any:
        if seed is None:  # It would mean another seed at every call.
            raise TypeError("a seed is needed")
        return method(law, size, seed=seed)

    return (seed, stream.randrange(30), *known, draw)


def gamma_point(stream: Stream) -> tuple[float, float]:
    """Return a shape and a point, often within a few standard deviations."""
    a = shape(stream)
    if stream.random() < 0.6:
        return a, max(a + stream.gauss(0.0, 4.0) * math.sqrt(a), 0.0)
    return a, between(stream, -8.0, 8.0)


def beta_point(stream: Stream) -> tuple[float, float, float, float]:
    """Return a point, its complement and two shapes."""
    a, b = shape(stream), shape(stream)
    x = probability(stream)
    if stream.random() < 0.6:
        mean = a / (a + b)
        spread = math.sqrt(mean * (1.0 - mean) / (a + b + 1.0))
        x = min(max(mean + spread * stream.gauss(0.0, 4.0), 0.0), 1.0)
    return x, 1.0 - x, a, b


def masses(stream: Stream) -> tuple[int, float, int, int]:
    """Return trials, a probability of success and two counts."""
    trials = stream.randint(1, 300)
    first = stream.randint(0, trials)
    p = min(max(probability(stream), 1e-150), 1.0 - 2.0**-53)
    return trials, p, first, stream.randint(first, trials)


class Tabled:
    """A law of a user: quantiles from a table, and no upper tail."""

    def __init__(self, values: tuple[float, ...]) -> None:
        """Keep the values."""
        self.values = values

    def quantile(self, p: float) -> float:
        """Return the value at a share of the table."""
        return self.values[int(p * len(self.values))]


class Refusing(d.Normal):
    """A law whose upper tail has no quantiles far out."""

    def isf(self, q: float) -> float:
        """Return the point, or raise an error."""
        if q < 1e-3:
            raise ArithmeticError(f"no point for {q}")
        return super().isf(q)


#: Laws that the kernel for many points does not know
FOREIGN: tuple[Callable[[Stream], Any], ...] = (
    lambda s: Tabled(tuple(sorted(s.gauss(0.0, 1.0) for _ in range(4)))),
    lambda s: Refusing(s.gauss(0.0, 1.0), 2.0),
    lambda s: d.Poisson(between(s, -1.0, 2.0)),
    lambda s: d.Binomial(s.randint(1, 30), s.random()),
)


def lower_factor(stream: Stream, size: int) -> tuple[tuple[float, ...], ...]:
    """Return the factor of a random matrix of correlations."""
    rows = []
    for i in range(size):
        row = [stream.gauss(0.0, 1.0) for _ in range(i)] + [between(stream, -1.0, 1.0)]
        length = math.sqrt(math.fsum(v * v for v in row))
        rows.append(tuple(v / length for v in row) + (0.0,) * (size - i - 1))
    return tuple(rows)


def joint_points(stream: Stream) -> tuple[Any, ...]:
    """Return points of the unit cube or normal variables, and laws of inputs."""
    size, unit = stream.randrange(1, 6), stream.random() < 0.5
    laws = [stream.choice((*LAWS, *CLOSED, *FOREIGN))(stream) for _ in range(size)]
    kinds = (d.Poisson, d.Binomial)
    pairs = [
        (law.quantile, None if isinstance(law, kinds) else getattr(law, "isf", None))
        for law in laws
    ]
    points = []
    for _ in range(stream.randrange(8)):
        spread = stream.choice((1.0, 1.0, 1.0, 12.0))
        coordinate = probability if unit else lambda s, w=spread: s.gauss(0.0, w)
        row = [coordinate(stream) for _ in range(size)]
        points.append(stream.choice((list, tuple))(row))
    lower = lower_factor(stream, size) if stream.random() < 0.5 else None
    known = tuple(map(_families.known_law, laws))
    return points, unit, lower, known, tuple(pairs)


def rows_of_floats(stream: Stream) -> tuple[Any, ...]:
    """Return points and the number of their coordinates, now and then a wrong one."""
    size = stream.randrange(1, 5)
    rows: list[Any] = [
        tuple(stream.gauss(0.0, 1.0) for _ in range(size))
        for _ in range(stream.randrange(6))
    ]
    if rows and stream.random() < 0.4:
        first = rows[0]
        wrong = (first[:-1], (*first, 1.0), (math.nan,) * size, (1,) * size, [*first])
        rows[stream.randrange(len(rows))] = stream.choice(wrong)
    return tuple(rows), size


# -- Designs and rows of random numbers (ADR-0720) -------------------------------------


def state(stream: Stream) -> tuple[Any, ...]:
    """Return the state of a generator that has drawn some numbers."""
    generator = random.Random(stream.getrandbits(64))
    for _ in range(stream.randrange(3)):
        generator.gauss(0.0, 1.0)  # Every second time a number is left over.
    for _ in range(stream.choice((0, 0, 3, 311, 700))):
        generator.random()
    return generator.getstate()


def sizes(stream: Stream) -> tuple[int, int]:
    """Return numbers of rows and columns; now and then more than the state has."""
    most = 200 if stream.random() < 0.2 else 12
    return stream.randrange(most), stream.randrange(1, 6)


def normal_table(stream: Stream) -> tuple[Any, ...]:
    """Return a state, a centre and sizes."""
    size, dimension = sizes(stream)
    centre = [stream.gauss(0.0, 2.0) for _ in range(dimension)]
    chosen = stream.choice((None, centre, tuple(centre)))
    return state(stream), chosen, size, dimension


def directions(stream: Stream) -> list[tuple[int, ...]]:
    """Return directions of a net: axes of Sobol', or any others."""
    if stream.random() < 0.5:
        return [designs._sobol_axis(axis) for axis in range(stream.randrange(1, 6))]
    return [
        tuple(((stream.getrandbits(k + 1) | 1) << (51 - k)) for k in range(52))
        for _ in range(stream.randrange(1, 4))
    ]


def net(stream: Stream) -> tuple[Any, ...]:
    """Return a net with digital shifts."""
    axes, size = directions(stream), stream.randrange(30)
    skip = stream.choice((0, 1, stream.randrange(40), 2**33 + stream.randrange(99)))
    turned = stream.random() < 0.7
    shifts = [stream.getrandbits(52) if turned else 0 for _ in axes]
    centre = 1 << stream.randrange(48) if stream.random() < 0.5 else 0
    return axes, shifts, centre, skip, size


def scrambled_net(stream: Stream) -> tuple[Any, ...]:
    """Return a net that is scrambled digit by digit."""
    axes, _, _, skip, size = net(stream)
    skip %= 64
    digits = max(1, (skip + size - 1).bit_length())
    return state(stream), axes, digits, skip, size


def halton_axes(stream: Stream) -> tuple[Any, ...]:
    """Return axes of a Halton sequence with and without scrambling."""
    bases = stream.sample((2, 3, 5, 7, 11, 13, 97), stream.randrange(1, 5))
    kind = stream.randrange(3)
    tables: list[Any] = [
        [stream.sample(range(b), b) for _ in range(designs._digit_count(b))]
        if kind == 2 or (kind == 1 and stream.random() < 0.5)
        else None
        for b in bases
    ]
    widths = [1.0 if t is None else 1e-16 for t in tables]
    shifts = [stream.choice((0.0, stream.random())) for _ in bases]
    drawn = state(stream) if any(t is not None for t in tables) else None
    skip = stream.choice((0, 1, 10**9))
    return drawn, bases, tables, widths, shifts, skip, stream.randrange(20)


def chains(stream: Stream) -> tuple[Any, ...]:
    """Return states of chains with their noise."""
    size, dimension = stream.randrange(1, 9), stream.randrange(1, 5)

    def table() -> list[tuple[float, ...]]:
        """Return a row of normal variables for each chain."""
        return [
            tuple(stream.gauss(0.0, 1.5) for _ in range(dimension)) for _ in range(size)
        ]

    angles = [stream.uniform(0.0, 1.5) for _ in range(dimension)]
    return (
        table(),
        table(),
        [math.cos(a) for a in angles],
        [math.sin(a) for a in angles],
    )


def metropolis(stream: Stream) -> tuple[Any, ...]:
    """Return states of chains, their noise, chances and a spread."""
    states, noise, _, _ = chains(stream)
    chances = [tuple(stream.random() for _ in row) for row in noise]
    if stream.random() < 0.1:
        states = [tuple(1000.0 * x for x in row) for row in states]
    return states, noise, chances, stream.uniform(0.1, 2.0)


def pick_freeze(stream: Stream) -> tuple[Any, ...]:
    """Return outputs on the matrices of a pick-freeze design, and some rows."""
    size, scale = stream.randrange(1, 40), between(stream, -9.0, 9.0)

    def column() -> tuple[float, ...]:
        """Return outputs on one matrix."""
        return tuple(scale * stream.gauss(5.0, 1.0) for _ in range(size))

    rows: Any = tuple(range(size))
    if stream.random() < 0.5:
        rows = [stream.randrange(size) for _ in range(stream.randrange(1, 60))]
    columns = tuple(column() for _ in range(stream.randrange(1, 5)))
    return column(), column(), columns, rows


def steps_around(stream: Stream) -> tuple[Any, ...]:
    """Return a point and the steps of its central differences."""
    size = stream.choice((0, 1, 2, 6, 15, 16, 17, 40))
    point = tuple(
        stream.gauss(0.0, 1.0) * 10.0 ** stream.randrange(-3, 9) for _ in range(size)
    )
    return point, tuple(1e-6 * max(1.0, abs(x)) for x in point)


def results_around(stream: Stream) -> tuple[Any, ...]:
    """Return outcomes at the points of central differences, and the steps."""
    _, steps = steps_around(stream)
    found: list[Any] = [stream.gauss(0.0, 3.0) for _ in range(2 * len(steps))]
    if found and stream.random() < 0.3:
        others = (math.nan, -math.inf, None, 1, ValueError("no solution"))
        found[stream.randrange(len(found))] = stream.choice(others)
    return found, steps


def many_magnitudes(stream: Stream) -> tuple[Any, ...]:
    """Return numbers from the whole range of floats, and digits for their bins."""
    size, wide = stream.choice((1, 2, 7, 60)), stream.random() < 0.3
    values = [
        stream.gauss(0.0, 1.0) * (10.0 ** stream.randrange(-320, 300) if wide else 1.0)
        for _ in range(size)
    ]
    if stream.random() < 0.3:
        values[stream.randrange(size)] = stream.choice((0.0, -0.0, 5e-324, -5e-324))
    return values, stream.randrange(1, 13)


def items_to_draw(stream: Stream) -> list[Any]:
    """Return some objects of several kinds, or many numbers."""
    size = stream.choice((1, 2, 3, 8, 31, 200))
    if stream.random() < 0.5:
        return [stream.gauss(0.0, 1.0) for _ in range(size)]
    return [stream.choice((0.5, 7, "name", None, 2j, True)) for _ in range(size)]


def resampled(stream: Stream) -> tuple[Any, ...]:
    """Return items, the size and the number of resamples, and the way to draw them."""
    count = stream.choice((0, 1, 2, 9))
    size = stream.choice((0, 1, 2, 9, 200))
    return state(stream), items_to_draw(stream), size, count, stream.randrange(2)


def shuffled(stream: Stream) -> tuple[Any, ...]:
    """Return items, how many of the first are wanted, and the number of shuffles."""
    items = items_to_draw(stream)
    first = stream.choice((0, 1, len(items) // 2, len(items)))
    return state(stream), items, first, stream.choice((0, 1, 2, 9))


def table(stream: Stream, rows: int, columns: int) -> tuple[tuple[float, ...], ...]:
    """Return rows of normal numbers."""
    return tuple(
        [tuple([stream.gauss(0.0, 1.0) for _ in range(columns)]) for _ in range(rows)]
    )


def orders(stream: Stream, size: int, first: int) -> tuple[tuple[int, ...], ...]:
    """Return the first indices of some permutations, also of a last group of eight."""
    count = stream.choice((1, 2, 7, 8, 9, 17))
    return tuple([tuple(stream.sample(range(size), first)) for _ in range(count)])


def parts_of_a_sample(stream: Stream) -> tuple[Any, ...]:
    """Return a matrix and rows of indices."""
    size = stream.choice((1, 2, 3, 9, 24))
    return table(stream, size, size), orders(stream, size, stream.randrange(size + 1))


def two_matrices(stream: Stream) -> tuple[Any, ...]:
    """Return two matrices and permutations for the second one."""
    size = stream.choice((2, 3, 9, 24))
    a, b = table(stream, size, size), table(stream, size, size)
    return a, b, orders(stream, size, size)


def gram_matrices(stream: Stream) -> tuple[Any, ...]:
    """Return parts above the diagonal, a full matrix, and permutations."""
    size = stream.choice((2, 3, 9, 24))
    uppers = tuple(
        [
            tuple([array("d", row[a:]) for a, row in enumerate(rows[:-1], 1)])
            for rows in (table(stream, size, size) for _ in range(stream.randint(1, 4)))
        ]
    )
    full = tuple([array("d", row) for row in table(stream, size, size)])
    return uppers, full, orders(stream, size, size)


MAKERS: dict[str, Callable[[Stream], tuple[Any, ...]]] = {
    "are_vectors": rows_of_floats,
    "binned_counts": many_magnitudes,
    "binomial_sum": masses,
    "both_sides": steps_around,
    "conditional_moves": chains,
    "digital_rows": net,
    "distance_table": lambda s: (table(s, s.randint(1, 20), s.randint(1, 5)),),
    "halton_rows": halton_axes,
    "latin_rows": lambda s: (state(s), s.random() < 0.5, *sizes(s)),
    "law_draws": draws,
    "law_inverse": inversion,
    "metropolis_moves": metropolis,
    "normal_rows": normal_table,
    "owen_rows": scrambled_net,
    "pair_sums": parts_of_a_sample,
    "paired_rows": lambda s: (state(s), *sizes(s)),
    "permuted_inners": gram_matrices,
    "permuted_products": two_matrices,
    "physical_points": joint_points,
    "pick_freeze": pick_freeze,
    "quotients": results_around,
    "regularized_beta": beta_point,
    "regularized_gamma_p": gamma_point,
    "regularized_gamma_q": gamma_point,
    "resampled_rows": resampled,
    "shuffled_rows": shuffled,
    "uniform_rows": lambda s: (state(s), *sizes(s)),
}
#: Number of the last arguments that are not spoiled: a law and its description belong
#: together, and a sum or a sample of ``2**60`` numbers would not end.
UNTOUCHED = {
    "binned_counts": 1,
    "binomial_sum": 1,
    "digital_rows": 2,
    "halton_rows": 2,
    "latin_rows": 2,
    "law_draws": 4,
    "law_inverse": 4,
    "normal_rows": 2,
    "owen_rows": 3,
    "paired_rows": 2,
    "physical_points": 2,
    "resampled_rows": 3,
    "shuffled_rows": 2,
    "uniform_rows": 2,
}
