"""Random arguments for the kernels of statistics, filters and integrators."""

from __future__ import annotations

import math
import random
from array import array
from typing import Any

from uncertis.numerics.ode import _elimination, _radau
from uncertis.numerics.optimize.least_squares import nonlinear_least_squares
from uncertis.stats.inference.mcmc import core

Rows = list[dict[int, Any]]


def gaussian(stream: random.Random, size: int) -> tuple[float, ...]:
    """Return a vector of ordinary numbers."""
    return tuple([stream.gauss(0.0, 1.0) for _ in range(size)])


def table(stream: random.Random, rows: int, columns: int) -> tuple[Any, ...]:
    """Return a matrix of ordinary numbers."""
    return tuple([gaussian(stream, columns) for _ in range(rows)])


def with_equal_values(stream: random.Random) -> tuple[Any, ...]:
    """Return a sample for ranks; many values may be equal."""
    digits = stream.choice((0, 1, 17))
    size = stream.choice((1, 2, 5, 15, 16, 17, 40, 130))
    found = [round(v, digits) for v in gaussian(stream, size)]
    if stream.random() < 0.2:
        found[stream.randrange(size)] = stream.choice((-0.0, math.inf, 5e-324))
    return (tuple(found) if stream.random() < 0.7 else found,)


def measurements(stream: random.Random) -> tuple[Any, ...]:
    """Return a sample around a large, a small or no level; it may be constant."""
    level = stream.choice((0.0, 3.0, -1e8, 1e-7))
    scale = stream.choice((1.0, 1e-9, 1e120, 0.0))
    size = stream.choice((1, 2, 3, 10, 17, 40, 200))
    return (tuple([level + scale * v for v in gaussian(stream, size)]),)


def many_values(stream: random.Random) -> tuple[Any, ...]:
    """Return enough numbers for the kernel that sorts, often with zeros and ties."""
    digits = stream.choice((0, 2, 17))
    spread = stream.choice((0, 0, 200))
    found = [
        round(v, digits) * 10.0 ** stream.randint(-spread, spread)
        for v in gaussian(stream, stream.choice((256, 257, 400, 900)))
    ]
    return (tuple(found) if stream.random() < 0.7 else found,)


def deviations(stream: random.Random) -> tuple[Any, ...]:
    """Return centred chains, slow and fast ones, and the variance of their means."""
    chains, size = stream.randint(1, 4), stream.choice((2, 5, 8, 9, 12, 15, 40, 77))
    keep = stream.choice((-0.9, 0.0, 0.5, 0.97))
    scale = stream.choice((1.0, 1e-30, 0.0))
    found = []
    for _ in range(chains):
        state, chain = 0.0, []
        for _ in range(size):
            state = keep * state + stream.gauss(0.0, 1.0)
            chain.append(scale * state)
        mean = math.fsum(chain) / size
        found.append([v - mean for v in chain])
    return found, stream.choice((0.0, 0.3 * scale * scale))


def distances(stream: random.Random) -> tuple[Any, ...]:
    """Return rows of squared distances, a factor, and whether to add a zero."""
    own = stream.random() < 0.5
    rows = [
        [v * v for v in gaussian(stream, stream.randint(0 if own else 1, 40))]
        for _ in range(stream.randint(1, 6))
    ]
    return rows, 10.0 ** stream.uniform(-3.0, 3.0), own


def validation(stream: random.Random, *root: float) -> tuple[Any, ...]:
    """Return squared distances, a factor and the largest number that counts."""
    squares = [v * v for v in gaussian(stream, stream.choice((0, 1, 5, 60)))]
    return squares, 10.0 ** stream.uniform(-2.0, 4.0), 1000.0, *root


def centred(stream: random.Random) -> tuple[Any, ...]:
    """Return two Gram matrices behind the diagonal, and the means of both."""
    size = stream.randint(1, 20)
    found = []
    for _ in range(2):
        rows = tuple(
            [array("d", gaussian(stream, size - 1 - k)) for k in range(size - 1)]
        )
        found.append((rows, list(gaussian(stream, size)), stream.gauss(0.0, 1.0)))
    (left, p, g), (right, q, h) = found
    return left, right, p, q, g, h


def tail(stream: random.Random) -> tuple[Any, ...]:
    """Return a point, the parameters of a normal law, and the side."""
    sigma = 10.0 ** stream.uniform(-3.0, 3.0)
    mu = stream.choice((0.0, stream.gauss(0.0, 100.0)))
    z = stream.choice((0.7, 1.0, 5.0, 40.0)) * stream.uniform(-1.0, 1.0)
    return mu + z * sigma, mu, sigma, stream.random() < 0.5


def cloud(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix, points, and a shift for every point or none."""
    rows, columns, points = (stream.randint(1, 5) for _ in range(3))
    shifts = table(stream, points, rows) if stream.random() < 0.7 else None
    return table(stream, rows, columns), list(table(stream, points, columns)), shifts


def polynomials(stream: random.Random) -> tuple[Any, ...]:
    """Return a point, a family of polynomials, multi-indices and the largest degree."""
    size, degree = stream.randint(1, 4), stream.randint(0, 6)
    indices = tuple(
        [
            tuple([stream.randint(0, degree) for _ in range(size)])
            for _ in range(stream.randint(0, 12))
        ]
    )
    family = stream.choice(("hermite", "legendre"))
    return gaussian(stream, size), family, indices, degree


def least_squares(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix and a right-hand side; a column may be zero."""
    columns = stream.randint(1, 6)
    rows = [list(v) for v in table(stream, columns + stream.randint(0, 30), columns)]
    if stream.random() < 0.1:
        for row in rows:
            row[-1] = 0.0
    return rows, list(gaussian(stream, len(rows)))


def state_of_a_fit(stream: random.Random) -> tuple[Any, ...]:
    """Return a Jacobian, residuals and their norm, or zero if none is wanted.

    The residuals may be orthogonal to all columns.
    """
    rows, residuals = least_squares(stream)
    if stream.random() < 0.1:
        rows[0] = [0.0] * len(rows[0])
        residuals = [1.0] + [0.0] * (len(rows) - 1)
    size = math.hypot(*residuals) if stream.random() < 0.8 else 0.0
    return tuple(map(tuple, rows)), tuple(residuals), size


def two_jacobians(stream: random.Random) -> tuple[Any, ...]:
    """Return two matrices of one shape."""
    rows, columns = stream.randint(1, 20), stream.randint(1, 6)
    return table(stream, rows, columns), table(stream, rows, columns)


def triangle(stream: random.Random) -> tuple[Any, ...]:
    """Return an upper triangle and a right-hand side; one in ten is singular."""
    size = stream.randint(1, 8)
    rows = [
        [stream.gauss(0.0, 1.0) if k >= i else 0.0 for k in range(size)]
        for i in range(size)
    ]
    if stream.random() < 0.1:
        rows[-1][-1] = 0.0
    return tuple(map(tuple, rows)), gaussian(stream, size)


def trust_region(stream: random.Random) -> tuple[Any, ...]:
    """Return what the step of a fit needs; the radius may be large or small."""
    rows, right = least_squares(stream)
    upper, projected = nonlinear_least_squares._qr_reduce(rows, right)
    size = len(projected)
    scaling = [stream.choice((1.0, 10.0 ** stream.uniform(-3, 3))) for _ in upper]
    damping = stream.choice((0.0, 10.0 ** stream.uniform(-9, 3)))
    ranks = all(abs(upper[i][i]) > 1e-12 for i in range(size))
    full = ranks and stream.random() < 0.8
    return upper, projected, scaling, 10.0 ** stream.uniform(-3, 3), damping, full


def vectors_around(stream: random.Random) -> tuple[Any, ...]:
    """Return vectors at the points of central differences, and the steps."""
    size, length = stream.randint(1, 5), stream.randint(1, 9)
    steps = tuple([10.0 ** stream.uniform(-9, 0) for _ in range(size)])
    kind = stream.choice((tuple, list))
    found: list[Any] = [kind(gaussian(stream, length)) for _ in range(2 * size)]
    if stream.random() < 0.3:
        others = (None, ValueError("no solution"), (), (math.nan,) * length, (1,), 2.0)
        longer = (0.5,) * (length + 1)
        found[stream.randrange(2 * size)] = stream.choice((*others, longer))
    return found, steps


def system(stream: random.Random, *, kinds: tuple[str, ...], size: int) -> Rows:
    """Return the rows of a matrix with a band; one in ten is singular."""
    width = stream.randint(0, size - 1)
    rows: Rows = []
    for i in range(size):
        row: dict[int, Any] = {}
        for j in range(max(0, i - width), min(size, i + width + 1)):
            if i != j and stream.random() < 0.3:
                continue
            value: Any = stream.gauss(0.0, 1.0)
            if stream.choice(kinds) == "complex":
                value = complex(value, stream.choice((0.0, -0.0, stream.gauss(0, 1))))
            row[j] = value
        rows.append(row)
    if stream.random() < 0.1:
        rows[-1] = {0: 0.0}
    return rows


def band(stream: random.Random) -> tuple[Any, ...]:
    """Return a matrix of floats, of complex numbers, or of both."""
    kinds = stream.choice((("float",), ("complex",), ("float", "complex")))
    return (system(stream, kinds=kinds, size=stream.randint(1, 9)),)


def factored(stream: random.Random) -> tuple[Any, ...]:
    """Return the factors of a matrix and a right-hand side."""
    kinds: tuple[str, ...] = ("float",)
    size = stream.randint(1, 9)
    right: list[Any] = list(gaussian(stream, size))
    if stream.random() < 0.6:
        kinds = ("float", "complex")
        right = [complex(v, stream.gauss(0.0, 1.0)) for v in right]
    while True:
        try:
            rows = system(stream, kinds=kinds, size=size)
            return _elimination._eliminated(rows)[0], right
        except _elimination.SingularMatrixError:
            continue


def round_of_stages(stream: random.Random) -> tuple[Any, ...]:
    """Return the arguments of a round of the iteration for implicit stages."""
    size = stream.randint(1, 7)
    order = stream.sample(range(size), size)
    if stream.random() < 0.1:
        order[0] = order[-1]  # No permutation; the function does not look.
    parts = []
    for kinds in (("float",), ("float", "complex")):
        while len(parts) < (1 if len(kinds) == 1 else 2):
            try:
                rows = system(stream, kinds=kinds, size=size)
                parts.append(_elimination._eliminated(rows)[0])
            except _elimination.SingularMatrixError:
                continue
    return (
        [list(gaussian(stream, size)) for _ in range(3)],
        list(table(stream, 3, size)),
        table(stream, 3, size),
        tuple(parts),
        (stream.gauss(0.0, 3.0), complex(*gaussian(stream, 2))),
        (_radau._BACK, _radau._TURN),
        [abs(v) + 1e-3 for v in gaussian(stream, size)],
        order,
    )


def rows_to_mix(stream: random.Random) -> tuple[Any, ...]:
    """Return three rows and the weights of some sums of them."""
    size = stream.randint(1, 9)
    return table(stream, 3, size), table(stream, stream.randint(1, 4), 3)


def rows_of_a_step(stream: random.Random) -> tuple[Any, ...]:
    """Return a state, the changes of a step, weights and a new start."""
    rows, weights = rows_to_mix(stream)
    size = len(rows[0])
    return gaussian(stream, size), rows, weights, list(gaussian(stream, size))


def chains(stream: random.Random) -> tuple[tuple[float, ...], ...]:
    """Return chains of equal length; draws may repeat, as they do after rejections."""
    size = stream.choice((2, 3, 7, 8, 9, 16, 41, 200))
    keep, again = stream.choice((0.0, 0.8, -0.95)), stream.choice((0.0, 0.7))
    scale = stream.choice((1.0, 1.0, 1.0, 1e-250, 1e200, 0.0))
    level = stream.choice((0.0, 5.0))
    found = []
    for _ in range(stream.randint(1, 5)):
        value, chain = 0.0, []
        for _ in range(size):
            if stream.random() >= again:
                value = keep * value + stream.gauss(0.0, 1.0)
            chain.append(scale * (value + level))
        found.append(tuple(chain))
    return tuple(found)


def sizes(stream: random.Random) -> tuple[Any, ...]:
    """Return chains, a bound of the time, and a limit for indicators or none."""
    found = chains(stream)
    limit = stream.choice((None, stream.choice(found[0])))
    return found, 1.0 / math.log10(len(found) * len(found[0]) + 1), limit


def ranked(stream: random.Random) -> tuple[Any, ...]:
    """Return chains, the scores of their ranks, and a centre or none."""
    found = chains(stream)
    scores = core._known_scores(len(found) * len(found[0]))
    return found, scores, stream.choice((None, 0.25, found[0][0]))


MAKERS = {
    "geyer_size": sizes,
    "normal_scores": ranked,
    "scale_reduction": lambda stream: (chains(stream),),
    "average_ranks": with_equal_values,
    "scaled_moments": measurements,
    "squared_spread": measurements,
    "sorted_floats": many_values,
    "positive_sequence": deviations,
    "gaussian_rows": distances,
    "unbiased_sums": lambda s: validation(s, math.sqrt(8.0)),
    "biased_sums": validation,
    "gaussian_gram": lambda s: (
        gaussian(s, s.randint(0, 20)),
        -(10.0 ** s.uniform(-2, 2)),
    ),
    "centred_products": centred,
    "normal_tail": tail,
    "affine_cloud": cloud,
    "basis_row": polynomials,
    "reduced_system": least_squares,
    "fit_system": state_of_a_fit,
    "extrapolated": two_jacobians,
    "back_substitution": triangle,
    "trial_step": trust_region,
    "quotient_rows": vectors_around,
    "eliminated": band,
    "eliminated_solution": factored,
    "stage_round": round_of_stages,
    "mixed_rows": rows_to_mix,
    "rows_ahead": rows_of_a_step,
}
