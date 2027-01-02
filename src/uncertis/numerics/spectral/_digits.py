"""Whether rounding errors leave digits of a function of a matrix.

The triangular form ``A = Q T Q*`` is exact for a matrix that differs from ``A`` by some
rounding errors. They matter where eigenvalues belong to chains of vectors, as for a
position and a speed: such eigenvalues move by a root of the change. A function with a
branch cut, or the side of a line on which an eigenvalue lies, can depend on nothing
else then.

- The residual ``M = Q* (A Q - Q T)``, whose entries are rounded only once, is known. As
  ``A`` is similar to ``T + M``, the derivative of a function for the change ``M`` is
  its error, to first order. A result is corrected by it, or has no digit.
- An eigenvalue moves by at most about ``d`` if ``e k(d) = d`` for a change of the size
  ``e``, where ``k(d)`` is its condition number and differences to other eigenvalues
  count as ``d`` or more.
- No change of the size ``e`` makes ``z`` an eigenvalue if ``e |(T - z)^(-1)| < 1``.

References:
    [EQ-SPEC-DIG-001], [EQ-SPEC-DIG-002], [REF-HIGHAM-2008], [REF-KATO-1995].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg._complex_rows import triangular_sylvester
from uncertis.numerics.linalg._exponential import exponential_of_triangle
from uncertis.numerics.linalg._rounded_products import rounded_products
from uncertis.numerics.spectral import _matrices as m

__all__ = [
    "change_of_logarithm",
    "change_of_power",
    "change_of_projection",
    "change_of_root",
    "condition",
    "corrected",
    "is_exposed",
    "is_inside",
    "is_worn",
    "residual",
    "rounding",
    "sides",
    "stays_away",
    "wandering",
]

Rows = list[list[complex]]
Real = tuple[tuple[float, ...], ...]

#: A root is exposed if the sum of two of its eigenvalues is a smaller share of it.
_CLOSE = 2.0**-6
#: Largest share of a change by rounding errors in a result
_MOST = 0.25
#: Eigenvalues on two sides of a border are close if they differ by a smaller share.
_APART = 2.0**-10
#: Condition number of an eigenvalue from which on a function of a matrix is corrected
_WORN = 1e3


# -- The residual ----------------------------------------------------------------------


@_equation("EQ-SPEC-DIG-001")
def rounding(t: Rows) -> float:
    """Return about the size of the rounding errors of a triangular form.

    References:
        [EQ-SPEC-DIG-001]. No other equation is evaluated.

    """
    return len(t) * m.UNIT * m.size(t)


@_equation("EQ-SPEC-DIG-001")
def residual(parts: Sequence[Rows], t: Rows, q: Rows) -> Rows:
    """Return ``Q* (A Q - Q T)`` for a matrix ``A`` that is a sum of some parts.

    The real and the imaginary part of every entry of ``A Q - Q T`` are rounded once.

    References:
        [EQ-SPEC-DIG-001]. No other equation is evaluated.

    """
    n = len(t)
    (qr, qi), (tr, ti) = _parts(q), _parts(t)
    real = [(_opposite(qr), tr), (qi, ti)]
    beside = [(_opposite(qr), ti), (_opposite(qi), tr)]
    for ar, ai in map(_parts, parts):
        real += [(ar, qr), (_opposite(ai), qi)]
        beside += [(ar, qi), (ai, qr)]
    zero = ((0.0,) * n,) * n
    one, two = (
        rounded_products(
            zero,
            tuple([(x, y) for x, y in pairs if any(map(any, x)) and any(map(any, y))]),
        )
        for pairs in (real, beside)
    )
    rest = [list(map(complex, x, y)) for x, y in zip(one, two, strict=True)]
    return m.product(m.adjoint(q), rest)


@_equation("EQ-SPEC-DIG-001")
def _parts(rows: Sequence[Sequence[complex]]) -> tuple[Real, Real]:
    """Return the real and the imaginary part.

    References:
        [EQ-SPEC-DIG-001]. No other equation is evaluated.

    """
    return (
        tuple([tuple([v.real for v in row]) for row in rows]),
        tuple([tuple([v.imag for v in row]) for row in rows]),
    )


@_equation("EQ-SPEC-DIG-001")
def _opposite(rows: Real) -> Real:
    """Return ``-A``.

    References:
        [EQ-SPEC-DIG-001]. No other equation is evaluated.

    """
    return tuple([tuple([-v for v in row]) for row in rows])


# -- Eigenvalues -----------------------------------------------------------------------


@_equation("EQ-SPEC-DIG-002")
@_source("REF-KATO-1995", where=None, relation="background")
def condition(t: Rows, i: int, least: float) -> float:
    """Return ``|x| |y| / |y* x|`` for the two vectors of an eigenvalue of a triangle.

    Args:
        t: The triangle.
        i: The place of the eigenvalue on its diagonal.
        least: Differences to other eigenvalues count as this number or more.

    References:
        [EQ-SPEC-DIG-002], [REF-KATO-1995].

    """
    if not least > 0.0:
        return math.inf
    pole = t[i][i]
    gaps = [pole - row[k] for k, row in enumerate(t)]
    gaps = [v if abs(v) > least else complex(least) for v in gaps]
    right, other = [1.0 + 0.0j], [1.0 + 0.0j]
    for k in range(i - 1, -1, -1):
        right.insert(0, sum(map(mul, t[k][k + 1 : i + 1], right)) / gaps[k])
    for k in range(i + 1, len(t)):
        other.append(sum(map(mul, other, [row[k] for row in t[i:k]])) / gaps[k])
    found = m.length(right) * m.length(other)
    return found if math.isfinite(found) else math.inf


@_equation("EQ-SPEC-DIG-002")
def wandering(t: Rows, i: int, change: float) -> float:
    """Return how far a change of a given size may move an eigenvalue of a triangle.

    For a chain of ``k`` vectors the condition number is proportional to ``d^(1-k)``.
    The length of the chain is estimated from two distances.

    References:
        [EQ-SPEC-DIG-002]. No other equation is evaluated.

    """
    if change == 0.0:
        return 0.0
    pole = t[i][i]
    gap = min([abs(pole - row[k]) for k, row in enumerate(t) if k != i], default=1.0)
    d, most = change, 2.0 * m.size(t) + change
    excess = condition(t, i, d)
    if d * excess <= max(gap, d):
        return d * excess
    length = float(len(t))
    while excess > 1.0 and d < most:
        step = max(min(excess, 1e200) ** (1.0 / length), 1.25)
        after = change * condition(t, i, d * step) / (d * step)
        if 0.0 < after < excess < math.inf:
            length = min(max(math.log(excess / after) / math.log(step), 1.0), length)
        d, excess = d * step, after
    return min(d, most)


@_equation("EQ-SPEC-DIG-002")
def stays_away(t: Rows, place: complex, change: float) -> bool:
    """Return whether no change of a given size makes a number an eigenvalue.

    References:
        [EQ-SPEC-DIG-002]. No other equation is evaluated.

    """
    n = len(t)
    moved = [list(row) for row in t]
    for i in range(n):
        moved[i][i] -= place
        if moved[i][i] == 0.0:
            return False
    none = m.scaled(m.unit(n), 0.0)
    return change * m.size(triangular_sylvester(moved, none, m.unit(n))) < 1.0


@_equation("EQ-SPEC-DIG-002")
def sides(t: Rows, inside: Callable[[complex], bool]) -> tuple[list[bool], bool]:
    """Return which eigenvalues are inside, and whether their space needs a correction.

    It does if two eigenvalues on both sides are close to each other, or if the
    condition number of one is large.

    Raises:
        ArithmeticError: If four rounding errors can move one of them over the border.

    References:
        [EQ-SPEC-DIG-002]. No other equation is evaluated.

    """
    values = [row[i] for i, row in enumerate(t)]
    found = [is_inside(t, i, inside) for i in range(len(t))]
    one, two = (
        [v for v, f in zip(values, found, strict=True) if f == s] for s in (0, 1)
    )
    gap = min([abs(v - w) for v in one for w in two], default=math.inf)
    if math.isinf(gap):
        return found, False
    return found, gap < _APART * m.size(t) or is_worn(t)


@_equation("EQ-SPEC-DIG-002")
def is_worn(t: Rows) -> bool:
    """Return whether an eigenvalue of a triangle has a large condition number.

    References:
        [EQ-SPEC-DIG-002]. No other equation is evaluated.

    """
    least = rounding(t)
    return any(condition(t, i, least) > _WORN for i in range(len(t)))


@_equation("EQ-SPEC-DIG-002")
def is_inside(t: Rows, i: int, inside: Callable[[complex], bool]) -> bool:
    """Return whether an eigenvalue is inside of a region, also after rounding errors.

    Raises:
        ArithmeticError: If four rounding errors can move it over the border.

    References:
        [EQ-SPEC-DIG-002]. No other equation is evaluated.

    """
    value = t[i][i]
    found = bool(inside(value))
    change = 4.0 * rounding(t)
    reach = wandering(t, i, change)
    for way in (1.0, -1.0, 1j, -1j):
        if value.imag == 0.0 and isinstance(way, complex) and reach <= 2.0 * change:
            continue  # A real eigenvalue of a real matrix stays real.
        if bool(inside(value + reach * way)) == found:
            continue
        near, far = 0.0, reach
        while far - near > 1e-3 * far and far > 1e-3 * change:
            middle = 0.5 * (near + far)
            if bool(inside(value + middle * way)) == found:
                near = middle
            else:
                far = middle
        if not stays_away(t, value + far * way, change):
            raise ArithmeticError("a rounding error decides which eigenvalues belong")
    return found


# -- Functions -------------------------------------------------------------------------


@_equation("EQ-SPEC-DIG-001")
def is_exposed(root: Rows) -> bool:
    """Return whether rounding errors of a triangle may matter for its root.

    Close to the branch cut or to zero two numbers on the diagonal of the root have a
    small sum. An eigenvalue zero, which comes first, is left out.

    References:
        [EQ-SPEC-DIG-001]. No other equation is evaluated.

    """
    heads = [row[i] for i, row in enumerate(root)]
    sums = [abs(v + w) for i, v in enumerate(heads) for w in heads[i:]]
    if heads[0] == 0.0:
        sums[0] = math.inf
    return min(sums) < _CLOSE * m.size(root)


@_equation("EQ-SPEC-DIG-001")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def change_of_root(root: Rows, change: Rows) -> Rows:
    """Return ``E`` with ``R E + E R = D`` for a triangular root ``R`` and a change.

    If the first eigenvalue is zero, it stays zero: ``R + E`` still has a vector that it
    makes zero, to first order, and this gives the entry that the equation leaves open.

    Raises:
        ArithmeticError: If the sum of two numbers on the diagonal of ``R`` is zero.

    References:
        [EQ-SPEC-DIG-001], [REF-HIGHAM-2008].

    """
    if root[0][0] != 0.0 or len(root) == 1:
        return triangular_sylvester(root, m.scaled(root, -1.0), change)
    none, beside = [[0.0j]], [root[0][1:]]
    inner, right = ([row[1:] for row in x[1:]] for x in (root, change))
    low = triangular_sylvester(inner, none, [row[:1] for row in change[1:]])
    corner = m.product(beside, triangular_sylvester(inner, none, low))[0][0]
    right = m.combined(right, m.product(low, beside), -1.0)
    rest = change_of_root(inner, right)
    goal = m.combined([change[0][1:]], m.product(beside, rest), -1.0)
    goal = m.combined(goal, beside, -corner)
    above = triangular_sylvester(none, m.scaled(inner, -1.0), goal)[0]
    return [
        [corner, *above],
        *([*one, *two] for one, two in zip(low, rest, strict=True)),
    ]


@_equation("EQ-SPEC-DIG-001")
@_source("REF-KATO-1995", where=None, relation="background")
def change_of_projection(t: Rows, across: Rows, change: Rows) -> Rows:
    """Return the change of the projection ``[[I, X], [0, 0]]`` by a change of ``T``.

    With ``V = [[I, -X], [0, I]]`` the triangle ``T = [[A, C], [0, B]]`` is
    ``V diag(A, B) V^(-1)``. For a change ``N`` of the middle the projection changes by
    ``[[0, Y], [Z, 0]]`` with ``A Y - Y B = N_12`` and ``B Z - Z A = -N_21``.

    Args:
        t: The triangle.
        across: The block ``X``.
        change: The change of ``T``.

    References:
        [EQ-SPEC-DIG-001], [REF-KATO-1995].

    """
    n, k = len(t), len(across)
    turn, back = m.unit(n), m.unit(n)
    for i, row in enumerate(across):
        turn[i][k:], back[i][k:] = [-v for v in row], list(row)
    inner = m.product(m.product(back, change), turn)
    a, b = [row[:k] for row in t[:k]], [row[k:] for row in t[k:]]
    above = triangular_sylvester(a, b, [row[k:] for row in inner[:k]])
    below = m.scaled([row[:k] for row in inner[k:]], -1.0)
    below = triangular_sylvester(b, a, below)
    middle = [[0.0j] * k + row for row in above]
    middle += [row + [0.0j] * (n - k) for row in below]
    return m.product(m.product(turn, middle), back)


@_equation("EQ-SPEC-DIG-001")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def change_of_logarithm(
    roots: Sequence[Rows], change: Rows, rule: Sequence[tuple[float, float]]
) -> Rows:
    """Return the derivative of the logarithm of a triangle for one change of it.

    The change goes through all the roots, and then through the integral for the
    logarithm of a matrix near the unit matrix.

    Args:
        roots: The roots ``T^(1/2)``, ``T^(1/4)``, ..., at least one.
        change: The change of ``T``.
        rule: Nodes and weights of a rule on the interval from zero to one.

    References:
        [EQ-SPEC-DIG-001], [REF-HIGHAM-2008].

    """
    for root in roots:
        change = change_of_root(root, change)
    one = m.unit(len(change))
    near = m.combined(roots[-1], one, -1.0)
    none = total = m.scaled(one, 0.0)
    for node, weight in rule:
        # The derivative of log(I + X) is the integral of (I + s X)^-1 E (I + s X)^-1.
        shifted = m.combined(one, near, node)
        half = triangular_sylvester(shifted, none, change)
        part = triangular_sylvester(none, m.scaled(shifted, -1.0), half)
        total = m.combined(total, part, weight)
    return m.scaled(total, 2.0 ** len(roots))


@_equation("EQ-SPEC-DIG-001")
@_source("REF-HIGHAM-2008", where=None, relation="background")
def change_of_power(logarithm: Rows, change: Rows, exponent: float) -> Rows:
    """Return the change of ``exp(p L)`` by a change of the triangle ``L``.

    It follows the squares of ``exp(p L / 2^k)``, whose own derivative is a short sum.

    References:
        [EQ-SPEC-DIG-001], [REF-HIGHAM-2008].

    """
    size = abs(exponent) * m.size(logarithm)
    steps = max(0, math.frexp(size)[1] + 3) if size > 0.0 else 0
    share = exponent * 2.0**-steps
    level, move = m.scaled(logarithm, share), m.scaled(change, share)
    # E + (Z E + E Z) / 2 + (Z Z E + Z E Z + E Z Z) / 6 with |Z| < 1/8
    once = m.combined(m.product(level, move), m.product(move, level))
    twice = m.combined(m.product(level, once), m.product(m.product(move, level), level))
    found = m.combined(m.combined(move, once, 0.5), twice, 1.0 / 6.0)
    power = exponential_of_triangle(level)
    for _ in range(steps):
        found = m.combined(m.product(power, found), m.product(found, power))
        power = m.product(power, power)
    return found


@_equation("EQ-SPEC-DIG-001")
def corrected(value: Rows, change: Rows, units: Sequence[float], name: str) -> Rows:
    """Return ``F + E`` in balanced units, or raise if it has no digit.

    The error that is left is of second order: about the share of ``E`` in ``F + E``
    times ``E``. It must be a small part of the result in the given units as well.

    Args:
        value: The function ``F`` of the matrix that the triangular form belongs to.
        change: Its change ``E`` by the residual of the form.
        units: The units in which the matrix is balanced.
        name: The function, for the message.

    Raises:
        ArithmeticError: If the change is larger than a quarter of the result.

    References:
        [EQ-SPEC-DIG-001]. No other equation is evaluated.

    """
    found = m.combined(value, change)
    share = m.size(change) / max(m.size(found), 1e-300)
    given = m.size(m.in_units(change, units)), m.size(m.in_units(found, units))
    if not (share <= _MOST and share * given[0] <= _MOST * given[1]):
        raise ArithmeticError(
            f"rounding errors of the matrix leave no digit of its {name}"
        )
    return found
