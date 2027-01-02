"""How far a fitted model is from a linear one, and what this does to its estimates.

Standard errors and confidence regions of a nonlinear fit come from the tangent plane:
the set of all predictions of the model, a curved surface in the space of the readings,
is replaced by a flat one. Whether this is good enough depends on two curvatures
([EQ-LM-NONLIN-001]). The intrinsic one says how much the surface itself bends. It
cannot be removed. The other one says how unevenly the parameters are spread over the
surface. It can often be removed by other parameters, for example by logarithms.

Both are multiplied by the radius of the confidence region. A number far below one means
that the plane is a good picture inside of the region. The same second derivatives give
the bias of the estimates ([EQ-LM-NONLIN-002]).

Main entry points:
    ``nonlinearity``: both curvatures and the bias of a fitted model.

Assumptions:
    The readings have independent normal errors with known standard deviations or with a
    common one that was estimated. The model is written with operators and
    :class:`~uncertis.numerics.admath`.

Common pitfalls:
    - The parameters must be the estimates, not first guesses.
    - A small curvature does not say that the model fits.
    - The curvature is that at the estimates. If it is not small, use profiles or
      samples instead of standard errors.

Guide: docs/foundations/model-geometry.md

References:
    [EQ-LM-NONLIN-001], [EQ-LM-NONLIN-002], [REF-BATES-WATTS-1980].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import confidence_probability, finite_entries, positive_real
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.linalg import Vector, symmetric_eigen
from uncertis.stats.distributions import ChiSquare, FisherF

__all__ = ["Nonlinearity", "nonlinearity"]


@dataclass(frozen=True, slots=True)
class Nonlinearity:
    """Curvatures of a fitted model relative to its confidence region.

    Attributes:
        intrinsic: Largest curvature of the surface of predictions times the radius of
            the confidence region, over all directions that were searched.
        intrinsic_limit: A number that the largest one cannot exceed.
        effects: The same for the part that belongs to the choice of the parameters.
        effects_limit: Its upper limit.
        intrinsic_mean: Root of the mean square of the intrinsic curvature over all
            directions, times the radius.
        effects_mean: The same for the choice of the parameters.
        intrinsic_direction: Change of the parameters in the direction that bends most.
        effects_direction: The same for the choice of the parameters.
        bias: Mean error of the estimates to second order.
        standard_errors: Standard errors from the tangent plane.

    References:
        [EQ-LM-NONLIN-001], [EQ-LM-NONLIN-002].

    """

    intrinsic: float
    intrinsic_limit: float
    effects: float
    effects_limit: float
    intrinsic_mean: float
    effects_mean: float
    intrinsic_direction: Vector
    effects_direction: Vector
    bias: Vector
    standard_errors: Vector


@_equation("EQ-LM-NONLIN-001")
@_equation("EQ-LM-NONLIN-002")
@_source("REF-BATES-WATTS-1980", where=None, relation="background")
@_scientific_method("uncertis.nonlinearity", operation="stats.regression.nonlinearity")
def nonlinearity(
    model: Callable[[Sequence[Any]], Sequence[Any]],
    estimates: Sequence[float],
    sigma: float | Sequence[float],
    *,
    degrees: int | None = None,
    confidence: float = 0.95,
) -> Nonlinearity:
    """Return the curvatures and the bias of a fitted model.

    Args:
        model: Predictions of all readings as a function of the list of parameters.
        estimates: Fitted parameters.
        sigma: Standard deviation of the errors, one number or one for every reading.
        degrees: Degrees of freedom of an estimated ``sigma``; none if it is known.
        confidence: Probability of the confidence region that sets the scale.

    Raises:
        ArithmeticError: If the readings do not determine all parameters.
        ValueError: If a number is not finite or the sizes do not fit.

    Equation:
        [EQ-LM-NONLIN-001], [EQ-LM-NONLIN-002].

    References:
        [EQ-LM-NONLIN-001], [EQ-LM-NONLIN-002], [REF-BATES-WATTS-1980].

    """
    place = list(map(float, estimates))
    finite_entries(place, "the estimates")
    p = len(place)
    program = trace_program(lambda t: list(model(t)), p)
    n = len(program.outputs)
    if p < 1 or n < p:
        raise ValueError("at least one reading is needed for every parameter")
    errors = (
        [positive_real(sigma, "sigma")] * n
        if isinstance(sigma, (int, float))
        else [positive_real(v, "sigma") for v in sigma]
    )
    if len(errors) != n:
        raise ValueError("sigma needs one number or one for every reading")
    level = confidence_probability(confidence)
    if degrees is not None and degrees < 1:
        raise ValueError("at least one degree of freedom is needed")
    slopes = program.jacobian(range(p))
    first = [float(v) for v in slopes.evaluate(place)]
    second = [float(v) for v in slopes.jacobian(range(p)).evaluate(place)]
    finite_entries((first, second), "derivatives of the model")
    columns = [[first[k * p + i] / errors[k] for k in range(n)] for i in range(p)]
    basis, inverse = _orthonormal(columns)
    pairs = list(itertools.combinations_with_replacement(range(p), 2))
    bends = {
        (i, j): [second[(k * p + i) * p + j] / errors[k] for k in range(n)]
        for i, j in pairs
    }
    # In coordinates with an orthonormal tangent basis: A = R^-T W R^-1.
    turned: dict[tuple[int, int], list[float]] = {}
    for a, b in pairs:
        total = [0.0] * n
        for (i, j), bend in bends.items():
            weight = inverse[i][a] * inverse[j][b]
            if i != j:
                weight += inverse[j][a] * inverse[i][b]
            if weight:
                total = [t + weight * v for t, v in zip(total, bend, strict=True)]
        turned[a, b] = total
    along = {
        pair: [math.fsum(map(mul, q, bend)) for q in basis]
        for pair, bend in turned.items()
    }
    across = {}
    for pair, bend in turned.items():
        rest = list(bend)
        for q, share in zip(basis, along[pair], strict=True):
            rest = [r - share * v for r, v in zip(rest, q, strict=True)]
        across[pair] = rest
    if degrees is None:
        radius = math.sqrt(ChiSquare(p).quantile(level))
    else:
        radius = math.sqrt(p * FisherF(p, degrees).quantile(level))
    found = []
    for table in (across, along):
        gram = [[math.fsum(map(mul, table[q], table[r])) for r in pairs] for q in pairs]
        largest, limit, mean, unit = _largest(gram, pairs, p)
        direction = tuple(math.fsum(map(mul, row, unit)) for row in inverse)
        found.append((radius * largest, radius * limit, radius * mean, direction))
    pull = [-0.5 * math.fsum(along[a, a][k] for a in range(p)) for k in range(p)]
    (one, one_limit, one_mean, one_way), (two, two_limit, two_mean, two_way) = found
    return Nonlinearity(
        one,
        one_limit,
        two,
        two_limit,
        one_mean,
        two_mean,
        one_way,
        two_way,
        tuple(math.fsum(map(mul, row, pull)) for row in inverse),
        tuple(math.hypot(*row) for row in inverse),
    )


@_equation("EQ-LM-NONLIN-001")
def _orthonormal(
    columns: list[list[float]],
) -> tuple[list[list[float]], list[list[float]]]:
    """Return an orthonormal basis of some vectors and the inverse of their ``R``.

    Raises:
        ArithmeticError: If the vectors are not independent.

    References:
        [EQ-LM-NONLIN-001].

    """
    p = len(columns)
    basis: list[list[float]] = []
    upper = [[0.0] * p for _ in range(p)]
    for i, column in enumerate(columns):
        rest = list(column)
        for _ in range(2):
            for a, q in enumerate(basis):
                share = math.fsum(map(mul, q, rest))
                upper[a][i] += share
                rest = [r - share * v for r, v in zip(rest, q, strict=True)]
        size = math.hypot(*rest)
        if size <= 1e-13 * math.hypot(*column) or size == 0.0:
            raise ArithmeticError("the readings do not determine all parameters")
        upper[i][i] = size
        basis.append([r / size for r in rest])
    inverse = [[0.0] * p for _ in range(p)]
    for j in range(p):
        for i in range(j, -1, -1):
            total = float(i == j) - math.fsum(
                upper[i][k] * inverse[k][j] for k in range(i + 1, j + 1)
            )
            inverse[i][j] = total / upper[i][i]
    return basis, inverse


@_equation("EQ-LM-NONLIN-001")
@_source("REF-BATES-WATTS-1980", where=None, relation="background")
def _largest(
    gram: list[list[float]], pairs: list[tuple[int, int]], size: int
) -> tuple[float, float, float, list[float]]:
    """Return the largest curvature with its direction, a limit, and the mean.

    ``gram`` holds the products of the bending vectors. The square of the curvature in
    the direction ``u`` is a form of the fourth degree in ``u``.

    References:
        [EQ-LM-NONLIN-001], [REF-BATES-WATTS-1980].

    """
    weights = [1.0 if i == j else math.sqrt(2.0) for i, j in pairs]
    scaled = tuple(
        tuple(a * v * b for b, v in zip(weights, row, strict=True))
        for a, row in zip(weights, gram, strict=True)
    )
    values = symmetric_eigen(scaled)[0]
    top = max(values[-1], 0.0)
    limit = math.sqrt(top)
    trace = math.fsum(scaled[k][k] for k in range(len(pairs)))
    middle = [k for k, (i, j) in enumerate(pairs) if i == j]
    straight = math.fsum(gram[a][b] for a in middle for b in middle)
    mean = math.sqrt(max(2.0 * trace + straight, 0.0) / (size * (size + 2.0)))

    @_equation("EQ-LM-NONLIN-001")
    def lifted(u: Sequence[float]) -> list[float]:
        """Return the scaled products of a direction with itself.

        References:
            [EQ-LM-NONLIN-001].

        """
        return [w * u[i] * u[j] for w, (i, j) in zip(weights, pairs, strict=True)]

    best, way = 0.0, [float(i == 0) for i in range(size)]
    starts = [[float(i == j) for j in range(size)] for i in range(size)]
    for i, j in itertools.combinations(range(size), 2):
        for sign in (1.0, -1.0):
            start = [0.0] * size
            start[i], start[j] = math.sqrt(0.5), sign * math.sqrt(0.5)
            starts.append(start)
    for start in starts:
        u, value = start, -1.0
        for _ in range(500):
            product = [math.fsum(map(mul, row, lifted(u))) for row in scaled]
            now = math.fsum(map(mul, product, lifted(u)))
            if now <= value * (1.0 + 1e-15):
                break
            value = now
            # The gradient, shifted so that the value cannot fall.
            ahead = [3.0 * top * v for v in u]
            for w, v, (i, j) in zip(weights, product, pairs, strict=True):
                ahead[i] += w * v * u[j] * (1.0 if i != j else 2.0)
                if i != j:
                    ahead[j] += w * v * u[i]
            length = math.hypot(*ahead)
            if length == 0.0:
                break
            u = [v / length for v in ahead]
        if value > best:
            best, way = value, u
    return min(math.sqrt(best), limit), limit, mean, way
