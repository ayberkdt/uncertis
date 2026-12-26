"""Exponential families as curved spaces with two flat ways to go straight.

The normal, gamma, beta, Poisson and Dirichlet laws, tables of probabilities and many
others have densities ``exp(natural . statistics(x) - potential(natural))``. One
function, the potential, knows everything about such a family ([EQ-INFO-FAMILY-001]):
its first derivatives are the means of the statistics, the second ones their covariance
and at the same time the metric of Fisher, the third ones the skewness.

In such a family there are two kinds of straight lines: those in the natural parameters
and those in the means. They belong to two rules for carrying directions that are dual
to each other ([EQ-GEO-CONNECT-001]). Because of them the nearest member of a subfamily
and the smallest change that fulfils conditions are convex problems with a relation
like that of Pythagoras ([EQ-INFO-FAMILY-002]).

Main entry points:
    ``ExponentialFamily``: means, covariance, divergence, metric and connections.
    ``ExponentialFamily.closest_member``, ``ExponentialFamily.adjusted``: nearest laws.
    ``ExponentialFamily.bend``: how far a curved model is from a straight one.

Assumptions:
    The potential is written with operators and :class:`~uncertis.numerics.admath`. The
    statistics are not linearly dependent, so the metric is positive definite.

Common pitfalls:
    - Natural parameters are not the usual ones. For the normal law they are
      ``mean / variance`` and ``-1 / (2 variance)``.
    - The divergence is not symmetric: the first law is the one that is true.

Guide: docs/foundations/spaces-of-laws.md

References:
    [EQ-INFO-FAMILY-001], [EQ-INFO-FAMILY-002], [EQ-INFO-FAMILY-003],
    [REF-AMARI-NAGAOKA-2000], [REF-EFRON-1975].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, finite_real, integer_at_least
from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.geometry import Chart, Connection, Curve, Metric
from uncertis.numerics.linalg import Matrix, Vector, cholesky, cholesky_solve
from uncertis.numerics.quadrature.gauss_kronrod import gauss_kronrod
from uncertis.stats.information._units import InformationUnit, unit_factor

__all__ = ["ExponentialFamily", "NearestLaw"]

_REFUSED = (ValueError, ZeroDivisionError, OverflowError)
_NOTHING = "no law of the family was found that fulfils the conditions"


@dataclass(frozen=True, slots=True)
class NearestLaw:
    """The law that is nearest to another one under some conditions.

    Attributes:
        natural: Its natural parameters.
        divergence: Divergence between both laws, in nats.
        coefficients: Coordinates in the subfamily, or multipliers of the conditions.

    References:
        [EQ-INFO-FAMILY-002].

    """

    natural: Vector
    divergence: float
    coefficients: Vector


class ExponentialFamily:
    """A family of laws that is given by its potential.

    Args:
        potential: Logarithm of the normalizing integral as a function of the list of
            natural parameters.
        member: Natural parameters of some law of the family. Searches start there.
        name: Name of the family.

    Raises:
        ValueError: If the potential or its derivatives do not exist at the member, or
            the covariance is not positive definite there.

    References:
        [EQ-INFO-FAMILY-001], [REF-AMARI-NAGAOKA-2000].

    """

    __slots__ = (
        "_means",
        "_potential",
        "_skewness",
        "_spread",
        "dimension",
        "member",
        "metric",
        "name",
    )

    @_equation("EQ-INFO-FAMILY-001")
    @_source("REF-AMARI-NAGAOKA-2000", where=None, relation="background")
    def __init__(
        self,
        potential: Callable[[Sequence[Any]], Any],
        member: Sequence[float],
        *,
        name: str = "family",
    ) -> None:
        """Record the potential and its derivatives.

        References:
            [EQ-INFO-FAMILY-001], [REF-AMARI-NAGAOKA-2000].

        """
        self.member = tuple(map(float, member))
        n = self.dimension = integer_at_least(len(self.member), "dimension")
        self.name = name
        every = range(n)
        self._potential = trace_program(lambda t: [potential(t)], n)
        self._means = self._potential.jacobian(every)
        self._spread = self._means.jacobian(every)
        self._skewness = self._spread.jacobian(every)
        self.metric = Metric(
            Chart(name, tuple(f"natural {i + 1}" for i in every)),
            lambda t: _table(self._spread.evaluate(list(t)), n, 2),
        )
        try:
            self.potential(self.member)
            cholesky(self.covariance(self.member))
        except _REFUSED as error:
            raise ValueError("the member does not belong to the family") from error

    @_equation("EQ-INFO-FAMILY-001")
    def _checked(self, natural: Sequence[float]) -> list[float]:
        """Return natural parameters as finite numbers.

        References:
            [EQ-INFO-FAMILY-001]. No equation is evaluated.

        """
        values = list(map(float, natural))
        finite_entries(values, "natural parameters")
        if len(values) != self.dimension:
            raise ValueError("one natural parameter is needed for every statistic")
        return values

    @_equation("EQ-INFO-FAMILY-001")
    def potential(self, natural: Sequence[float]) -> float:
        """Return the potential.

        References:
            [EQ-INFO-FAMILY-001].

        """
        return float(self._potential.evaluate(self._checked(natural))[0])

    @_equation("EQ-INFO-FAMILY-001")
    def means(self, natural: Sequence[float]) -> Vector:
        """Return the means of the statistics.

        References:
            [EQ-INFO-FAMILY-001].

        """
        return tuple(map(float, self._means.evaluate(self._checked(natural))))

    @_equation("EQ-INFO-FAMILY-001")
    def covariance(self, natural: Sequence[float]) -> Matrix:
        """Return the covariance of the statistics, which is the information of Fisher.

        References:
            [EQ-INFO-FAMILY-001].

        """
        values = self._spread.evaluate(self._checked(natural))
        rows: Matrix = _table(tuple(map(float, values)), self.dimension, 2)
        return rows

    @_equation("EQ-INFO-FAMILY-001")
    @_equation("EQ-GEO-CONNECT-001")
    @_source("REF-AMARI-NAGAOKA-2000", where=None, relation="background")
    def connection(self, alpha: float) -> Connection:
        """Return the rule for carrying directions with a number between -1 and 1.

        For 1 straight lines are straight in the natural parameters, for -1 in the
        means, and for 0 they are the geodesics of the metric. The rules for ``alpha``
        and ``-alpha`` are dual.

        References:
            [EQ-INFO-FAMILY-001], [EQ-GEO-CONNECT-001], [REF-AMARI-NAGAOKA-2000].

        """
        return Connection.of_statistics(
            self.metric,
            lambda t: _table(self._skewness.evaluate(list(t)), self.dimension, 3),
            alpha,
        )

    @_equation("EQ-INFO-FAMILY-001")
    def divergence(
        self,
        first: Sequence[float],
        second: Sequence[float],
        *,
        unit: InformationUnit = "nats",
    ) -> float:
        """Return the divergence of Kullback and Leibler between two laws.

        Args:
            first: Natural parameters of the law from which the data come.
            second: Natural parameters of the law that is used instead.
            unit: ``"nats"`` or ``"bits"``.

        References:
            [EQ-INFO-FAMILY-001].

        """
        p, q = self._checked(first), self._checked(second)
        step = [b - a for a, b in zip(p, q, strict=True)]
        # The direct formula is a difference of large numbers for laws that are close.
        ends = self.potential(q), self.potential(p)
        along = math.fsum(map(mul, step, self.means(p)))
        value = math.fsum((ends[0], -ends[1], -along))
        if abs(value) < 1e-6 * (abs(ends[0]) + abs(ends[1]) + abs(along)):

            @_equation("EQ-INFO-FAMILY-001")
            def change(s: float) -> float:
                """Return the weighted second derivative on the way.

                References:
                    [EQ-INFO-FAMILY-001].

                """
                rows = self.covariance(
                    [a + s * d for a, d in zip(p, step, strict=True)]
                )
                return (1.0 - s) * math.fsum(
                    d * math.fsum(map(mul, row, step))
                    for d, row in zip(step, rows, strict=True)
                )

            value = gauss_kronrod(change, 0.0, 1.0, rel_tol=1e-13).value
        return float(value * unit_factor(unit))

    @_equation("EQ-INFO-FAMILY-001")
    def natural(self, means: Sequence[float]) -> Vector:
        """Return the natural parameters of the law with given means.

        These are the maximum likelihood estimates if the means are averages of the
        statistics of a sample.

        Raises:
            ArithmeticError: If no law with these means was found. There is none if the
                means contradict each other, such as a mean square below the square of
                the mean.

        References:
            [EQ-INFO-FAMILY-001]. The convex function ``potential - natural . means`` is
            minimized.

        """
        target = self._checked(means)
        return self._minimized(self.member, _identity(self.dimension), target)[0]

    @_equation("EQ-INFO-FAMILY-002")
    @_source("REF-AMARI-NAGAOKA-2000", where=None, relation="background")
    def closest_member(
        self,
        natural: Sequence[float],
        directions: Sequence[Sequence[float]],
        *,
        origin: Sequence[float] | None = None,
    ) -> NearestLaw:
        """Return the member of a subfamily that describes a law best.

        The subfamily has the natural parameters ``origin + sum of c_i directions_i``.
        The result minimizes the divergence of the given law from the member. For the
        law of a sample it is the maximum likelihood estimate in the subfamily.

        Args:
            natural: Natural parameters of the law that is described.
            directions: Rows that span the subfamily.
            origin: A point of the subfamily; the member of the family by default.

        Raises:
            ArithmeticError: If there is no nearest member.

        Equation:
            [EQ-INFO-FAMILY-002].

        References:
            [EQ-INFO-FAMILY-002], [REF-AMARI-NAGAOKA-2000].

        """
        law, rows = self._checked(natural), [self._checked(r) for r in directions]
        start = self.member if origin is None else tuple(self._checked(origin))
        means = self.means(law)
        target = [math.fsum(map(mul, row, means)) for row in rows]
        found, coefficients = self._minimized(start, rows, target)
        return NearestLaw(found, self.divergence(law, found), coefficients)

    @_equation("EQ-INFO-FAMILY-002")
    @_source("REF-AMARI-NAGAOKA-2000", where=None, relation="background")
    def adjusted(
        self,
        natural: Sequence[float],
        rows: Sequence[Sequence[float]],
        values: Sequence[float],
    ) -> NearestLaw:
        """Return the law with conditions on its means that is nearest to a given one.

        It minimizes the divergence of the new law from the given one under the
        conditions ``rows . means = values``.

        Args:
            natural: Natural parameters of the given law.
            rows: One row of weights of the means for every condition.
            values: The values that these combinations shall have.

        Raises:
            ArithmeticError: If no law was found that fulfils the conditions. They may
                contradict each other.

        Equation:
            [EQ-INFO-FAMILY-002].

        References:
            [EQ-INFO-FAMILY-002], [REF-AMARI-NAGAOKA-2000].

        """
        law, table = self._checked(natural), [self._checked(r) for r in rows]
        target = list(map(float, values))
        finite_entries(target, "values")
        if len(target) != len(table):
            raise ValueError("one value is needed for every condition")
        found, multipliers = self._minimized(tuple(law), table, target)
        return NearestLaw(found, self.divergence(found, law), multipliers)

    @_equation("EQ-INFO-FAMILY-002")
    def _height(self, place: Sequence[float]) -> float:
        """Return the potential, infinite outside of the family.

        References:
            [EQ-INFO-FAMILY-002].

        """
        try:
            value = self.potential(place)
            # The value of a potential may exist where its derivatives do not.
            cholesky(self.covariance(place))
        except _REFUSED:
            return math.inf
        return value if math.isfinite(value) else math.inf

    @_equation("EQ-INFO-FAMILY-002")
    def _minimized(
        self, origin: Vector, rows: Sequence[Sequence[float]], target: Sequence[float]
    ) -> tuple[Vector, Vector]:
        """Minimize ``potential(origin + c . rows) - c . target``.

        Raises:
            ArithmeticError: If there is no minimum.

        References:
            [EQ-INFO-FAMILY-002].

        """
        c, place = [0.0] * len(rows), list(origin)
        height = self._height(place)
        if height == math.inf:
            raise ValueError("the search starts outside of the family")
        before, scale = math.inf, 1.0
        # From far away every step comes nearer by a factor only.
        for _ in range(3000):
            means, spread = self.means(place), self.covariance(place)
            slope = tuple(
                math.fsum(map(mul, row, means)) - t
                for row, t in zip(rows, target, strict=True)
            )
            half = [
                [math.fsum(map(mul, row, column)) for column in spread] for row in rows
            ]
            bend = tuple(
                tuple(math.fsum(map(mul, h, row)) for row in rows) for h in half
            )
            try:
                step = cholesky_solve(cholesky(bend, symmetry_tolerance=1e-6), slope)
            except ValueError:
                break
            gain = math.fsum(map(mul, step, slope))
            # The square of a step in the metric, without units.
            done = gain <= 1e-24 or 0.25 * before <= gain <= 1e-12
            pull = math.fsum(map(mul, step, target))
            # The parameters move with the steps. Computed from the start they would
            # lose their digits where they are much smaller than those of the start.
            along = [
                math.fsum(map(mul, step, column)) for column in zip(*rows, strict=True)
            ]
            before, scale = gain, min(16.0 * scale, 1.0)
            while True:
                ahead = [p - scale * a for p, a in zip(place, along, strict=True)]
                now = self._height(ahead)
                rounding = 1e-13 * (1.0 + abs(height) + abs(scale * pull))
                if now - height + scale * pull <= rounding - 1e-4 * scale * gain:
                    break
                scale *= 0.5
                if scale < 1e-300:
                    raise ArithmeticError(_NOTHING)
            c = [a - scale * b for a, b in zip(c, step, strict=True)]
            place, height = ahead, now
            if done:
                return tuple(place), tuple(c)
        raise ArithmeticError(_NOTHING)

    @_equation("EQ-INFO-FAMILY-003")
    @_source("REF-EFRON-1975", where=None, relation="background")
    def bend(self, path: Callable[[Any], Sequence[Any]], parameter: float) -> float:
        """Return the statistical curvature of a model with one parameter.

        A model whose natural parameters lie on a straight line has the curvature zero:
        one number says everything about the parameter. Otherwise the maximum
        likelihood estimate loses information that is worth the square of the curvature
        in observations, however many there are.

        Args:
            path: Natural parameters as a function of the parameter of the model.
            parameter: Its value.

        Raises:
            ArithmeticError: If the law does not change with the parameter.

        Equation:
            [EQ-INFO-FAMILY-003].

        References:
            [EQ-INFO-FAMILY-003], [REF-EFRON-1975].

        """
        if self.dimension == 1:
            return 0.0
        place, slope, bend = Curve(path, self.dimension).derivatives(
            finite_real(parameter, "the parameter"), 2
        )
        spread = self.covariance(place)

        @_equation("EQ-INFO-FAMILY-001")
        def product(a: Sequence[float], b: Sequence[float]) -> float:
            """Return the product of two directions in the metric.

            References:
                [EQ-INFO-FAMILY-001].

            """
            return math.fsum(
                u * math.fsum(map(mul, row, b))
                for u, row in zip(a, spread, strict=True)
            )

        size = product(slope, slope)
        if size <= 0.0:
            raise ArithmeticError("the law does not change with the parameter")
        share = product(slope, bend) / size
        rest = [b - share * a for a, b in zip(slope, bend, strict=True)]
        return math.sqrt(max(product(rest, rest), 0.0)) / size

    @classmethod
    @_equation("EQ-INFO-FAMILY-001")
    def normal(cls) -> ExponentialFamily:
        """Return the normal laws of one variable.

        Natural parameters ``mean / variance`` and ``-1 / (2 variance)``, statistics
        ``x`` and ``x^2``.

        References:
            [EQ-INFO-FAMILY-001].

        """
        return cls(
            lambda t: (
                -t[0] * t[0] / (4 * t[1])
                - 0.5 * admath.log(-2 * t[1])
                + 0.5 * math.log(math.tau)
            ),
            (0.0, -0.5),
            name="normal",
        )

    @classmethod
    @_equation("EQ-INFO-FAMILY-001")
    def gamma(cls) -> ExponentialFamily:
        """Return the gamma laws.

        Natural parameters ``shape`` and ``-rate``, statistics ``log x`` and ``x``.

        References:
            [EQ-INFO-FAMILY-001].

        """
        return cls(
            lambda t: admath.lgamma(t[0]) - t[0] * admath.log(-t[1]),
            (1.0, -1.0),
            name="gamma",
        )

    @classmethod
    @_equation("EQ-INFO-FAMILY-001")
    def dirichlet(cls, size: int = 2) -> ExponentialFamily:
        """Return the laws of Dirichlet; two numbers give the beta laws.

        The natural parameters are the usual ones, the statistics are the logarithms of
        the shares.

        Args:
            size: Number of shares, at least two.

        References:
            [EQ-INFO-FAMILY-001].

        """
        n = integer_at_least(size, "size", 2)
        return cls(
            lambda t: (
                admath.fsum([admath.lgamma(v) for v in t])
                - admath.lgamma(admath.fsum(list(t)))
            ),
            (1.0,) * n,
            name="Dirichlet",
        )

    @classmethod
    @_equation("EQ-INFO-FAMILY-001")
    def table(cls, size: int) -> ExponentialFamily:
        """Return the laws of a variable with finitely many values.

        Natural parameters ``log(p_i / p_0)`` and statistics that are one for the value
        ``i`` and zero otherwise, for ``i = 1, ..., size - 1``.

        Args:
            size: Number of values, at least two.

        References:
            [EQ-INFO-FAMILY-001].

        """
        n = integer_at_least(size, "size", 2) - 1

        @_equation("EQ-INFO-FAMILY-001")
        def potential(t: Sequence[Any]) -> Any:
            """Return the logarithm of the sum of the weights.

            References:
                [EQ-INFO-FAMILY-001].

            """
            return admath.log(1 + admath.fsum([admath.exp(v) for v in t]))

        return cls(potential, (0.0,) * n, name="table")


@_equation("EQ-INFO-FAMILY-001")
def _table(values: Sequence[Any], size: int, order: int) -> Any:
    """Return numbers as a nested table.

    References:
        [EQ-INFO-FAMILY-001]. No equation is evaluated.

    """
    if order == 1:
        return tuple(values)
    width = size ** (order - 1)
    return tuple(
        _table(values[i * width : (i + 1) * width], size, order - 1)
        for i in range(size)
    )


@_equation("EQ-INFO-FAMILY-001")
def _identity(size: int) -> list[list[float]]:
    """Return the unit matrix.

    References:
        [EQ-INFO-FAMILY-001]. No equation is evaluated.

    """
    return [[float(i == j) for j in range(size)] for i in range(size)]
