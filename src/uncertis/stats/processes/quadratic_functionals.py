"""The law of the energy ``integral X(t)^2 dt`` of a Gaussian process.

The energy is a sum of independent squares of normal variables, weighted with the
eigenvalues of the covariance function. Its characteristic function is a determinant of
Fredholm to the power ``-1/2``, and one integral in the complex plane gives
probabilities with a small relative error in both tails; it is the integral of
:class:`uncertis.stats.multivariate.NormalQuadraticForm`.

References:
    [REF-KAC-SIEGERT-1947], [REF-IMHOF-1961], [REF-ANDERSON-DARLING-1952].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis.core._checks import finite_entries, finite_real, positive_real
from uncertis.numerics.integral_equations import SampledKernel
from uncertis.numerics.quadrature.gauss import power_gauss_rule
from uncertis.stats.multivariate.quadratic_form import NormalQuadraticForm


class SquaredPathLaw:
    """The law of ``sum m_k Z_k^2`` with independent standard normal ``Z_k``.

    Args:
        eigenvalues: The positive weights ``m_k`` by size. An infinite sum is cut where
            the traces take over.
        trace: The sum of all weights; that of the given ones if it is left out.
        square_trace: The sum of the squares of all weights.

    Raises:
        ValueError: If a weight is not positive, or a trace is smaller than the sum of
            the given weights.

    References:
        [EQ-PROC-ENERGY-001], [REF-KAC-SIEGERT-1947], [REF-ANDERSON-DARLING-1952]. No
        other equation is evaluated.

    """

    @_equation("EQ-PROC-ENERGY-001")
    def __init__(
        self,
        eigenvalues: Sequence[float],
        *,
        trace: float | None = None,
        square_trace: float | None = None,
    ) -> None:
        """Store the weights and describe the rest of the sum by a power law.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        given = [float(v) for v in eigenvalues]
        finite_entries(given, "the eigenvalues")
        self.weights = tuple(sorted(given, reverse=True))
        if not self.weights or not self.weights[-1] > 0.0:
            raise ValueError("the eigenvalues must be positive")
        first, second = math.fsum(self.weights), math.fsum(v * v for v in self.weights)
        self.trace = first if trace is None else positive_real(trace, "trace")
        self.square_trace = (
            second
            if square_trace is None
            else positive_real(square_trace, "square_trace")
        )
        one, two = self.trace - first, self.square_trace - second
        if one < -1e-12 * first or two < -1e-12 * second:
            raise ValueError("a trace is smaller than the sum of the given eigenvalues")
        terms = [(v, 1.0) for v in self.weights]
        terms += _rest(max(one, 0.0), max(two, 0.0), len(self.weights))
        self._form = NormalQuadraticForm(
            [weight for weight, _ in terms], [count for _, count in terms]
        )
        self._coarse: SquaredPathLaw | None = None

    @classmethod
    @_equation("EQ-PROC-ENERGY-001")
    def from_covariance(
        cls,
        covariance: Callable[[float, float], float],
        interval: tuple[float, float],
        *,
        nodes: int = 60,
        smooth: bool = False,
    ) -> SquaredPathLaw:
        """Return the law of ``integral X(t)^2 dt`` for a covariance function.

        Args:
            covariance: The function ``E X(s) X(t)`` of a process with mean zero. For a
                weight ``w(t)`` in the integral multiply it by ``(w(s) w(t))^(1/2)``.
            interval: Start and end of the integral.
            nodes: Number of polynomials for the eigenfunctions.
            smooth: Whether the covariance has no kink at ``s = t``. Paths of most
                processes in use are not differentiable, and their covariance has one.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        laws = []
        for count in (nodes, (2 * nodes) // 3):
            kernel = SampledKernel(covariance, interval, nodes=count, split=not smooth)
            first, second = kernel.traces()
            pairs = kernel.eigenvalues((2 * count) // 3)
            top = pairs[0][0]
            # Rounding makes small negative numbers, a wrong covariance large ones.
            if min(v for v, _ in pairs) < -1e-9 * abs(top):
                raise ValueError("the covariance function is not positive")
            found = [v for v, _ in pairs if v > 1e-14 * top]
            laws.append(
                cls(
                    found,
                    trace=max(first, math.fsum(found)),
                    square_trace=max(second, math.fsum(v * v for v in found)),
                )
            )
        laws[0]._coarse = laws[1]
        return laws[0]

    @_equation("EQ-PROC-ENERGY-001")
    def error(self, x: float) -> float:
        """Return an estimate of the error of both probabilities at ``x``.

        It is the difference to a law with two thirds of the weights.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        if self._coarse is None:
            count = max(1, (2 * len(self.weights)) // 3)
            self._coarse = SquaredPathLaw(
                self.weights[:count], trace=self.trace, square_trace=self.square_trace
            )
        return abs(self.cdf(x) - self._coarse.cdf(x))

    @property
    @_equation("EQ-PROC-ENERGY-001")
    def mean(self) -> float:
        """Return the mean, the sum of the weights.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        return self.trace

    @property
    @_equation("EQ-PROC-ENERGY-001")
    def variance(self) -> float:
        """Return the variance, twice the sum of the squares.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        return 2.0 * self.square_trace

    @_equation("EQ-PROC-ENERGY-001")
    @_equation("EQ-MVN-QUAD-002")
    def cdf(self, x: float) -> float:
        """Return the probability of an energy up to ``x``.

        Below the mean the relative error is small, however small the probability is.

        References:
            [EQ-PROC-ENERGY-001], [EQ-MVN-QUAD-002]. No other equation is evaluated.

        """
        return self._form.cdf(finite_real(x, "x"))

    @_equation("EQ-PROC-ENERGY-001")
    @_equation("EQ-MVN-QUAD-002")
    def sf(self, x: float) -> float:
        """Return the probability of an energy above ``x``.

        Above the mean the relative error is small, however small the probability is.

        References:
            [EQ-PROC-ENERGY-001], [EQ-MVN-QUAD-002]. No other equation is evaluated.

        """
        return self._form.sf(finite_real(x, "x"))

    @_equation("EQ-PROC-ENERGY-001")
    @_equation("EQ-MVN-QUAD-004")
    def quantile(self, probability: float) -> float:
        """Return the energy that is exceeded with one minus the probability.

        Raises:
            ValueError: If the probability is not between zero and one.

        References:
            [EQ-PROC-ENERGY-001], [EQ-MVN-QUAD-004]. No other equation is evaluated.

        """
        p = finite_real(probability, "probability")
        if not 0.0 < p < 1.0:
            raise ValueError("probability must be between zero and one")
        return self._form.quantile(p)


@_equation("EQ-PROC-ENERGY-001")
def _rest(first: float, second: float, count: int) -> list[tuple[float, float]]:
    """Return a few weights with multiplicities for all weights beyond the given ones.

    For ``m_k = A k^(-v)``, ``k > n``, a sum over ``k`` is nearly an integral. In the
    variable ``y = (n/k)^(v - 1)`` it is ``S integral_0^1 g(m(y))/m(y) dy`` for the sum
    ``S`` of the weights, with ``m(y) = S (v - 1)/n y^(v/(v - 1))``. Sum and sum of the
    squares fix ``v``.

    References:
        [EQ-PROC-ENERGY-001]. No other equation is evaluated.

    """
    if first <= 0.0:
        return []
    n = count + 0.5
    # ``n second/first^2 = (v - 1)^2/(2 v - 1)`` is a quadratic equation for ``v``.
    ratio = n * second / (first * first)
    v = 1.0 + ratio + math.sqrt(ratio * ratio + ratio) if ratio > 0.0 else 2.0
    nodes, shares = power_gauss_rule(12)
    found = []
    for y, w in zip(nodes, shares, strict=True):
        m = first * (v - 1.0) / n * y ** (v / (v - 1.0))
        if m > 0.0:
            found.append((m, first * w / m))
    return found
