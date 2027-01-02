"""Random power series and Taylor models for the tests of their kernels."""

from __future__ import annotations

import math
import random
from typing import Any

from uncertis.numerics.differential_algebra.monomials import (
    MonomialBasis,
    monomial_basis,
)

Terms = tuple[tuple[int, ...], tuple[float, ...]]
#: Numbers of variables and orders. Twenty variables and the order 17 have extra memory.
SHAPES = ((1, 0), (1, 6), (1, 17), (2, 3), (2, 9), (3, 4), (4, 3), (9, 2), (20, 2))


def basis_of(stream: random.Random, *, limited: bool = True) -> MonomialBasis:
    """Return monomials, sometimes with limits for single variables, with all tables."""
    variables, order = stream.choice(SHAPES)
    limits = None
    if limited and stream.random() < 0.3:
        limits = [stream.randint(0, order) for _ in range(variables)]
    basis = monomial_basis(variables, order, limits)
    basis.pack(range(basis.size))
    assert len(basis.kinds) == basis.size
    return basis


def terms_of(stream: random.Random, basis: MonomialBasis) -> Terms:
    """Return positions that increase, and coefficients that are not zero."""
    filled = stream.choice((0.0, 0.1, 0.5, 1.0))
    places = tuple([k for k in range(basis.size) if stream.random() < filled])
    kind, scale = stream.randrange(3), 10.0 ** stream.choice((0, 0, 0, -160, 100, 3))
    if kind == 0:  # Sums of these often cancel.
        return places, tuple([float(stream.choice((-2, -1, 1, 3))) for _ in places])
    values = []
    for _ in places:
        size = scale * 10.0 ** (kind * stream.randint(-4, 4))
        values.append(size * (stream.gauss(0.0, 1.0) or 1.0))
    return places, tuple(values)


def model_of(stream: random.Random, basis: MonomialBasis) -> tuple[Any, ...]:
    """Return the numbers of a Taylor model."""
    lo, hi = sorted(stream.gauss(0.0, 10.0 ** -stream.randint(0, 14)) for _ in range(2))
    rest = stream.choice(((0.0, 0.0), (lo, hi), (lo, hi), (lo, lo), (-math.inf, hi)))
    return (*terms_of(stream, basis), *rest)


def interval_of(stream: random.Random) -> tuple[float, float]:
    """Return both bounds of a number or an interval."""
    x = stream.choice((0.0, 1.0, -1.0, stream.gauss(0.0, 2.0), 1e-170))
    if stream.random() < 0.6:
        return x, x
    return x, x + abs(stream.gauss(0.0, 0.3))


def series_product(stream: random.Random) -> tuple[Any, ...]:
    """Return two series and their basis."""
    basis = basis_of(stream)
    return (*terms_of(stream, basis), *terms_of(stream, basis), basis)


def model_bound(stream: random.Random) -> tuple[Any, ...]:
    """Return a polynomial and its basis."""
    basis = basis_of(stream, limited=False)
    return (*terms_of(stream, basis), basis)


def model_product(stream: random.Random) -> tuple[Any, ...]:
    """Return two models and their basis."""
    basis = basis_of(stream, limited=False)
    return model_of(stream, basis), model_of(stream, basis), basis


def model_sum(stream: random.Random) -> tuple[Any, ...]:
    """Return two models, often with the same monomials, and a sign."""
    left, right, basis = model_product(stream)
    if stream.random() < 0.3:
        values = [stream.choice((-v, v, 0.5 * v)) for v in left[1]]
        right = (left[0], tuple(values), *right[2:])
    return left, right, stream.choice((1.0, -1.0))


def model_scaled(stream: random.Random) -> tuple[Any, ...]:
    """Return a model, an interval and the basis."""
    basis = basis_of(stream, limited=False)
    return model_of(stream, basis), *interval_of(stream), basis


def model_shifted(stream: random.Random) -> tuple[Any, ...]:
    """Return a model, an interval that may remove its constant, and a sign."""
    model = model_of(stream, basis_of(stream, limited=False))
    lo, hi = interval_of(stream)
    if model[0] and model[0][0] == 0 and stream.random() < 0.3:
        lo = hi = model[1][0]
    return model, lo, hi, stream.choice((1.0, -1.0))


MAKERS = {
    "series_product": series_product,
    "model_bound": model_bound,
    "model_product": model_product,
    "model_sum": model_sum,
    "model_scaled": model_scaled,
    "model_shifted": model_shifted,
}
#: The last arguments that belong to the others and are not spoiled
UNTOUCHED = {
    "series_product": 1,
    "model_bound": 1,
    "model_product": 1,
    "model_scaled": 1,
}
