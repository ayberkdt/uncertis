"""The law of a quadratic function of normal variables (ADR-0726).

For a normal vector ``X`` the number ``Q = X' A X + b' X + c`` is what a second-order
expansion of a model returns, what a sum of squares of normal errors is, and what lies
behind many tests. :func:`uncertis.uq.gaussian_quadratic_moments` has its first moments.
:class:`NormalQuadraticForm` has its distribution function, both tails and their
logarithms, the density and the quantiles, for weights of both signs, any degrees of
freedom and any noncentralities, with a small relative error also far out.

After a rotation the form is

``Q = c + sum_j [w_j (chi2_(n_j - 1) + Z_j^2) + g_j Z_j]``

with independent parts. ``g_j = 2 w_j sqrt(lambda_j)`` gives a chi-square law with the
noncentrality ``lambda_j``, and ``w_j = 0`` a normal law.

References:
    [REF-IMHOF-1961], [REF-RICE-1980].

"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, resolve_stream
from uncertis.core.validation import require_finite_real, require_probability
from uncertis.numerics.linalg import symmetric_eigen
from uncertis.numerics.quadrature.double_exponential import tanh_sinh
from uncertis.stats.distributions import ContinuousDistribution
from uncertis.stats.distributions._quadratic import Part, Tail, upper_tail

Pair = tuple[float, float]

#: Logarithm of the smallest distance to an end of the support that is told from zero.
_CLOSEST = -700.0

_NOTHING = Tail(-math.inf, 0.0, 0.0, 0)


class NormalQuadraticForm(ContinuousDistribution):
    """The law of ``c + sum_j w_j chi2_(n_j)(lambda_j) + s Z``.

    Args:
        weights: The numbers ``w_j``, of any sign.
        degrees: Degrees of freedom ``n_j``, positive and not necessarily whole. One for
            each weight if left out.
        noncentralities: The numbers ``lambda_j``, not negative; zero if left out.
        normal_scale: Standard deviation ``s`` of a normal part.
        constant: The number ``c``.

    Raises:
        TypeError: If an argument is no real number.
        ValueError: If lengths differ, a number is out of range, or nothing is random.

    Notes:
        The methods raise ``ArithmeticError`` where the integral cannot be evaluated:
        for weights whose sizes differ by more than ``1e150``, and at the vertex of a
        form with weights of both signs and less than 0.2 degrees of freedom in total.

    Examples:
        The probability that a normal position error with these standard deviations lies
        within two metres of the target::

            law = NormalQuadraticForm([0.5**2, 0.8**2, 1.5**2])
            law.cdf(2.0**2)

    References:
        [EQ-MVN-QUAD-001], [REF-IMHOF-1961].

    """

    __slots__ = ("_bounds", "_mean", "_parts", "_unit", "_upper_share", "_vertex")

    @_equation("EQ-MVN-QUAD-001")
    def __init__(
        self,
        weights: Iterable[float],
        degrees: Iterable[float] | None = None,
        noncentralities: Iterable[float] | None = None,
        *,
        normal_scale: float = 0.0,
        constant: float = 0.0,
    ) -> None:
        """Check the numbers and store the parts.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        w = [require_finite_real(v, name="weights") for v in weights]
        n = _numbers(degrees, "degrees", len(w), 1.0)
        shifts = _numbers(noncentralities, "noncentralities", len(w), 0.0)
        if any(v <= 0.0 for v in n):
            raise ValueError("degrees must be positive")
        if any(v < 0.0 for v in shifts):
            raise ValueError("noncentralities must not be negative")
        scale = require_finite_real(normal_scale, name="normal_scale")
        if scale < 0.0:
            raise ValueError("normal_scale must not be negative")
        offset = Fraction(require_finite_real(constant, name="constant"))
        mean = offset + sum(
            Fraction(a) * (Fraction(k) + Fraction(m))
            for a, k, m in zip(w, n, shifts, strict=True)
        )
        parts = [
            (a, k, 2.0 * abs(a) * math.sqrt(m))
            for a, k, m in zip(w, n, shifts, strict=True)
            if a
        ]
        if scale:
            parts.append((0.0, 0.0, scale))
        self._store(parts, mean, offset if any(w) else None)

    @_equation("EQ-MVN-QUAD-001")
    def _store(
        self,
        parts: Sequence[tuple[float, float, float]],
        mean: Fraction,
        vertex: Fraction | None,
    ) -> None:
        """Store weights, degrees of freedom and slopes, with a common unit.

        Args:
            parts: The numbers ``(w_j, n_j, g_j)``.
            mean: Mean of the form.
            vertex: The value without the normal parts where the gradient vanishes; it
                is computed if it is left out.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        if not parts:
            raise ValueError("the form must have a weight or a normal part")
        merged: dict[float, tuple[float, float]] = {}
        for w, n, g in parts:
            before = merged.get(w, (0.0, 0.0))
            merged[w] = before[0] + n, math.hypot(before[1], g)
        size = max(
            math.hypot(math.sqrt(2.0 * n) * abs(w), g) for w, (n, g) in merged.items()
        )
        if not 0.0 < size < math.inf:
            raise ValueError("the variance of the form exceeds the range of floats")
        self._unit = math.ldexp(1.0, max(-1000, min(1000, math.frexp(size)[1])))
        self._parts: tuple[Part, ...] = tuple(
            (w / self._unit, n, (g / self._unit) ** 2)
            for w, (n, g) in sorted(merged.items())
        )
        self._mean = _pair(mean)
        curved = {w: v for w, v in merged.items() if w}
        if vertex is None and curved:
            vertex = mean - sum(
                Fraction(w) * Fraction(n) + Fraction(g) ** 2 / (4 * Fraction(w))
                for w, (n, g) in curved.items()
            )
        self._vertex: Pair | None = _pair(vertex) if vertex is not None else None
        # Which end of the support is the vertex: 1 the lower one, -1 the upper one.
        lowest, highest = self._parts[0][0], self._parts[-1][0]
        self._bounds = int(lowest > 0.0) - int(highest < 0.0)
        self._upper_share: float | None = None

    @classmethod
    @_equation("EQ-MVN-QUAD-001")
    def from_parts(
        cls, parts: Iterable[tuple[float, float, float]], mean: float | Fraction
    ) -> NormalQuadraticForm:
        """Return the law with given parts ``w (chi2_(n - 1) + Z^2) + g Z`` and mean.

        Args:
            parts: The numbers ``(w, n, g)`` of every part, as :attr:`parts` returns
                them. A part with ``w = 0`` is normal, and its ``n`` does not count.
            mean: Mean of the form. A fraction keeps digits that a float would lose.

        Raises:
            ValueError: If a number is not finite, degrees of freedom are not positive,
                or nothing is random.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        found = []
        for w, n, g in parts:
            weight = require_finite_real(w, name="weight")
            degrees = require_finite_real(n, name="degrees") if weight else 0.0
            slope = abs(require_finite_real(g, name="slope"))
            if weight and degrees <= 0.0:
                raise ValueError("degrees must be positive")
            if weight or slope:
                found.append((weight, degrees, slope))
        if not isinstance(mean, Fraction):
            mean = Fraction(require_finite_real(mean, name="mean"))
        law = cls.__new__(cls)
        law._store(found, mean, None)
        return law

    @classmethod
    @_equation("EQ-MVN-QUAD-001")
    @_source("REF-IMHOF-1961", where="Section 1, Eq. (1-1)", relation="background")
    @_scientific_method(
        "uncertis.normal_quadratic_form",
        operation="stats.multivariate.quadratic_form_law",
    )
    def from_normal(
        cls,
        matrix: Sequence[Sequence[float]],
        mean: Sequence[float],
        covariance: Sequence[Sequence[float]],
        *,
        linear: Sequence[float] | None = None,
        constant: float = 0.0,
    ) -> NormalQuadraticForm:
        """Return the law of ``X' A X + b' X + c`` for a normal vector ``X``.

        Args:
            matrix: The square matrix ``A``. Only its symmetric part counts.
            mean: Mean of ``X``.
            covariance: Covariance of ``X``, symmetric without negative eigenvalues. It
                may be singular.
            linear: The vector ``b``, zero if left out.
            constant: The number ``c``.

        Returns:
            The law.

        Raises:
            ValueError: If shapes differ, the covariance is not a covariance, or the
                form has only one value.

        References:
            [EQ-MVN-QUAD-001], [REF-IMHOF-1961, Section 1, Eq. (1-1)].

        """
        m = [require_finite_real(v, name="mean") for v in mean]
        size = len(m)
        if not size:
            raise ValueError("the vector must have a component")
        b = _numbers(linear, "linear", size, 0.0)
        a = _square(matrix, "matrix", size)
        a = [[0.5 * (a[i][j] + a[j][i]) for j in range(size)] for i in range(size)]
        s = _square(covariance, "covariance", size)
        largest = max((abs(v) for row in s for v in row), default=0.0)
        for i in range(size):
            for j in range(i):
                if abs(s[i][j] - s[j][i]) > 1e-12 * largest:
                    raise ValueError("covariance must be symmetric")
        variances, axes = symmetric_eigen(tuple(map(tuple, s)))
        if min(variances) < -1e-12 * max(max(variances), 0.0):
            raise ValueError("covariance must not have a negative eigenvalue")
        # X = m + F Y with independent standard normal Y
        roots = [math.sqrt(max(v, 0.0)) for v in variances]
        f = [[axes[i][k] * roots[k] for k in range(size)] for i in range(size)]
        af = [
            [math.fsum(a[i][j] * f[j][k] for j in range(size)) for k in range(size)]
            for i in range(size)
        ]
        inner = [
            [math.fsum(f[i][k] * af[i][p] for i in range(size)) for p in range(size)]
            for k in range(size)
        ]
        inner = [
            [0.5 * (inner[k][p] + inner[p][k]) for p in range(size)]
            for k in range(size)
        ]
        am = [math.fsum(a[i][j] * m[j] for j in range(size)) for i in range(size)]
        slope = [2.0 * u + v for u, v in zip(am, b, strict=True)]
        turned = [
            math.fsum(f[i][k] * slope[i] for i in range(size)) for k in range(size)
        ]
        weights, turns = symmetric_eigen(tuple(map(tuple, inner)))
        slopes = [
            math.fsum(turns[k][p] * turned[k] for k in range(size)) for p in range(size)
        ]
        # What rounding leaves of a weight or a slope of zero is no part of the law.
        noise = 16.0 * size * math.ulp(1.0)
        heaviest = max(map(abs, weights))
        steepest = math.sqrt(math.fsum(v * v for v in turned))
        weights = tuple(v if abs(v) > noise * heaviest else 0.0 for v in weights)
        slopes = [abs(v) if abs(v) > noise * steepest else 0.0 for v in slopes]
        middle = Fraction(require_finite_real(constant, name="constant"))
        middle += sum(
            Fraction(m[i]) * (Fraction(am[i]) + Fraction(b[i])) for i in range(size)
        )
        middle += sum(map(Fraction, weights), Fraction(0))
        return cls.from_parts(
            [(w, 1.0, g) for w, g in zip(weights, slopes, strict=True)], middle
        )

    # -- Description -------------------------------------------------------------------

    @property
    @_equation("EQ-MVN-QUAD-001")
    def parts(self) -> tuple[tuple[float, float, float], ...]:
        """Return the numbers ``(w_j, n_j, g_j)`` of the parts, ordered by weight.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        return tuple(
            (w * self._unit, n, math.sqrt(g) * self._unit) for w, n, g in self._parts
        )

    @property
    @_equation("EQ-MVN-QUAD-001")
    def support(self) -> tuple[float, float]:
        """Return the smallest and the largest value.

        One of them is finite if all weights have the same sign and there is no normal
        part.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        end = math.fsum(self._vertex) if self._vertex else 0.0
        return (
            end if self._bounds > 0 else -math.inf,
            end if self._bounds < 0 else math.inf,
        )

    @_equation("EQ-MVN-QUAD-001")
    def __repr__(self) -> str:
        """Return the parts as text.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        shown = ", ".join(f"({w:g}, {n:g}, {g:g})" for w, n, g in self.parts)
        return f"{type(self).__name__}(mean={self.mean:g}, parts=[{shown}])"

    @_equation("EQ-MVN-QUAD-001")
    def __eq__(self, other: object) -> bool:
        """Return whether two forms have the same mean and the same parts.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        if not isinstance(other, NormalQuadraticForm):
            return NotImplemented
        return (self._unit, self._parts, self._mean) == (
            (other._unit, other._parts, other._mean)
        )

    @_equation("EQ-MVN-QUAD-001")
    def __hash__(self) -> int:
        """Return a hash of mean and parts.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        return hash((self._unit, self._parts, self._mean))

    # -- Moments -----------------------------------------------------------------------

    @_equation("EQ-MVN-QUAD-001")
    def cumulant(self, order: int) -> float:
        """Return a cumulant of the law.

        The first is the mean, the second the variance. From the second on it is
        ``2^(r-1) (r-1)! sum_j n_j w_j^r + r! 2^(r-3) sum_j g_j^2 w_j^(r-2)``.

        Args:
            order: Order ``r``, at least one.

        Raises:
            ValueError: If the order is not positive.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise ValueError("order must be a positive integer")
        if order == 1:
            return math.fsum(self._mean)
        return self._scaled_cumulant(order) * self._unit**order

    @_equation("EQ-MVN-QUAD-001")
    def _scaled_cumulant(self, order: int) -> float:
        """Return a cumulant in the unit of the parts.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        squares = math.fsum(n * w**order for w, n, _ in self._parts)
        lines = math.fsum(g * w ** (order - 2) for w, _, g in self._parts if g)
        return math.factorial(order - 1) * (
            2.0 ** (order - 1) * squares + order * 2.0 ** (order - 3) * lines
        )

    @property
    @_equation("EQ-MVN-QUAD-001")
    def mean(self) -> float:
        """Return the mean.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        return math.fsum(self._mean)

    @property
    @_equation("EQ-MVN-QUAD-001")
    def variance(self) -> float:
        """Return the variance ``sum_j (2 n_j w_j^2 + g_j^2)``.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        return self._scaled_cumulant(2) * self._unit * self._unit

    @property
    @_equation("EQ-MVN-QUAD-001")
    def skewness(self) -> float:
        """Return the skewness.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        second = self._scaled_cumulant(2)
        return self._scaled_cumulant(3) / (second * math.sqrt(second))

    @property
    @_equation("EQ-MVN-QUAD-001")
    def kurtosis(self) -> float:
        """Return the excess kurtosis.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        return self._scaled_cumulant(4) / self._scaled_cumulant(2) ** 2

    @property
    @_equation("EQ-DIST-BASE-001")
    @_source("REF-COVER-THOMAS-2006", where="Chapter 8", relation="background")
    @_source("REF-TAKAHASI-MORI-1974", where=None, relation="background")
    def entropy(self) -> float:
        """Return the differential entropy, ``nan`` if its quadrature does not settle.

        ``-p log p`` is integrated on both sides of the vertex, or of the mean if there
        is none. The density can have a kink there or no bound, which a double
        exponential rule tolerates at the end of an interval.

        Equation:
            [EQ-DIST-BASE-001].

        References:
            [REF-COVER-THOMAS-2006, Chapter 8], [REF-TAKAHASI-MORI-1974].

        """
        middle = sum(map(Fraction, self._vertex or self._mean), Fraction(0))
        parts = []
        for sign, far in ((-1, self.quantile(1e-20)), (1, self.isf(1e-20))):
            reach = float(sign * (Fraction(far) - middle))
            if reach <= 0.0:
                continue

            @_equation("EQ-DIST-BASE-001")
            def integrand(
                share: float, rest: float, sign: int = sign, reach: float = reach
            ) -> float:
                """Return ``-p log p`` at a share of the way from the vertex.

                References:
                    [EQ-DIST-BASE-001]. No other equation is evaluated.

                """
                del rest
                point = middle + sign * Fraction(share * reach)
                _, tail = self.side(point, density=True)
                if tail.density_factor <= 0.0:
                    return 0.0
                level = tail.exponent + math.log(tail.density_factor / self._unit)
                return -reach * level * math.exp(level)

            try:
                result = tanh_sinh(
                    integrand, 0.0, 1.0, tolerance=1e-12, absolute_tolerance=1e-13
                )
            except (ArithmeticError, ValueError):
                return math.nan
            if not result.converged:
                return math.nan
            parts.append(result.value)
        return math.fsum(parts)

    # -- Probabilities -----------------------------------------------------------------

    @_equation("EQ-MVN-QUAD-002")
    @_source("REF-RICE-1980", where=None, relation="background")
    def side(self, x: float | Fraction, *, density: bool = False) -> tuple[bool, Tail]:
        """Return whether a point is above the mean, and the tail on its side.

        This is what every other method uses. The tail holds the logarithm of its size
        as ``exponent``, and the number of points of the integral.

        Args:
            x: Finite point; a fraction stands for itself.
            density: Whether the density is needed.

        Returns:
            Whether ``x`` is at or above the mean, and the probability on this side.

        References:
            [EQ-MVN-QUAD-002], [REF-RICE-1980].

        """
        point = _pair(x) if isinstance(x, Fraction) else (x, 0.0)
        excess = math.fsum((*point, -self._mean[0], -self._mean[1])) / self._unit
        above = excess >= 0.0
        sign = 1.0 if above else -1.0
        aside = -math.inf
        if self._vertex:
            aside = math.fsum((*point, -self._vertex[0], -self._vertex[1]))
            aside *= sign / self._unit
            if sign * self._bounds < 0.0 and aside >= 0.0:
                return above, _NOTHING
        if not math.isfinite(excess):
            return above, _NOTHING
        return above, upper_tail(
            self._turned(above), abs(excess), aside, density=density
        )

    @_equation("EQ-MVN-QUAD-001")
    def _turned(self, above: bool) -> Sequence[Part]:
        """Return the parts of the form, or of its negative for the lower side.

        References:
            [EQ-MVN-QUAD-001]. No other equation is evaluated.

        """
        if above:
            return self._parts
        return [(-w, n, g) for w, n, g in self._parts]

    @_equation("EQ-MVN-QUAD-002")
    @_source("REF-RICE-1980", where=None, relation="background")
    @_scientific_method(
        "uncertis.normal_quadratic_form.cdf",
        operation="stats.distribution.cumulative_probability",
    )
    def cdf(self, x: float) -> float:
        """Return ``P(Q <= x)``.

        Below the mean the relative error is small, however small the probability is.

        Args:
            x: Real point.

        Equation:
            [EQ-MVN-QUAD-002].

        References:
            [REF-RICE-1980].

        """
        above, tail = self.side(require_finite_real(x, name="x"))
        return 1.0 - tail.probability if above else tail.probability

    @_equation("EQ-MVN-QUAD-002")
    @_source("REF-RICE-1980", where=None, relation="background")
    @_scientific_method(
        "uncertis.normal_quadratic_form.sf",
        operation="stats.distribution.survival_probability",
    )
    def sf(self, x: float) -> float:
        """Return ``P(Q > x)``.

        Above the mean the relative error is small, however small the probability is.

        Args:
            x: Real point.

        Equation:
            [EQ-MVN-QUAD-002].

        References:
            [REF-RICE-1980].

        """
        above, tail = self.side(require_finite_real(x, name="x"))
        return tail.probability if above else 1.0 - tail.probability

    @_equation("EQ-MVN-QUAD-002")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return the logarithm of a lower tail below the range of floats.

        References:
            [EQ-MVN-QUAD-002]. No other equation is evaluated.

        """
        above, tail = self.side(x)
        return math.log1p(-tail.probability) if above else tail.log_probability

    @_equation("EQ-MVN-QUAD-002")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return the logarithm of an upper tail below the range of floats.

        References:
            [EQ-MVN-QUAD-002]. No other equation is evaluated.

        """
        above, tail = self.side(x)
        return tail.log_probability if above else math.log1p(-tail.probability)

    @_equation("EQ-MVN-QUAD-002")
    @_scientific_method(
        "uncertis.normal_quadratic_form.pdf", operation="stats.distribution.density"
    )
    def pdf(self, x: float) -> float:
        """Return the density.

        Args:
            x: Real point.

        Returns:
            The density; ``inf`` where it has no bound, which can happen at the end of
            the support and, with weights of both signs, at the value where the
            gradient of the form vanishes.

        Equation:
            [EQ-MVN-QUAD-002].

        References:
            [REF-RICE-1980].

        """
        return math.exp(self.log_pdf(x))

    @_equation("EQ-MVN-QUAD-002")
    @_source("REF-RICE-1980", where=None, relation="background")
    @_scientific_method(
        "uncertis.normal_quadratic_form.log_pdf",
        operation="stats.distribution.log_density",
    )
    def log_pdf(self, x: float) -> float:
        """Return the logarithm of the density.

        Args:
            x: Real point.

        Equation:
            [EQ-MVN-QUAD-002].

        References:
            [REF-RICE-1980].

        """
        point = require_finite_real(x, name="x")
        degrees = math.fsum(n for _, n, _ in self._parts)
        smooth = any(w == 0.0 for w, _, _ in self._parts)
        if self._vertex and not smooth and math.fsum((*self._vertex, -point)) == 0.0:
            if degrees < 2.0 or (degrees == 2.0 and not self._bounds):
                return math.inf
            if self._bounds and degrees > 2.0:
                return -math.inf
            if self._bounds:
                # exp(-sum lambda/2) / prod (2 |w|)^(n/2) remains of the density.
                return -math.log(self._unit) - 0.5 * math.fsum(
                    n * math.log(2.0 * abs(w)) + 0.25 * g / (w * w)
                    for w, n, g in self._parts
                )
        _, tail = self.side(point, density=True)
        if tail.density_factor <= 0.0:
            return -math.inf
        return tail.exponent + math.log(tail.density_factor / self._unit)

    # -- Quantiles ---------------------------------------------------------------------

    @_equation("EQ-MVN-QUAD-004")
    @_scientific_method(
        "uncertis.normal_quadratic_form.quantile",
        operation="stats.distribution.quantile",
    )
    def quantile(self, probability: float) -> float:
        """Return the value that is not exceeded with a probability.

        Args:
            probability: Number in ``[0, 1]``. Zero and one give the ends of the
                support.

        Raises:
            ValueError: If the probability is out of range.

        Equation:
            [EQ-MVN-QUAD-004].

        References:
            [EQ-MVN-QUAD-004]. No outside source is needed.

        """
        p = require_probability(probability, name="probability")
        if p in (0.0, 1.0):
            return self.support[int(p)]
        if 1.0 - p > self._share_above():
            return self._solved(p, above=False)
        return self._solved(1.0 - p, above=True)

    @_equation("EQ-MVN-QUAD-004")
    def isf(self, probability: float) -> float:
        """Return the value that is exceeded with a probability.

        Args:
            probability: Number in ``[0, 1]``; small ones keep their digits.

        Equation:
            [EQ-MVN-QUAD-004].

        References:
            [EQ-MVN-QUAD-004]. No outside source is needed.

        """
        q = require_probability(probability, name="probability")
        if q in (0.0, 1.0):
            return self.support[1 - int(q)]
        if q > self._share_above():
            return self._solved(1.0 - q, above=False)
        return self._solved(q, above=True)

    @_equation("EQ-MVN-QUAD-004")
    def _share_above(self) -> float:
        """Return the probability above the mean, which is computed once.

        References:
            [EQ-MVN-QUAD-004]. No other equation is evaluated.

        """
        if self._upper_share is None:
            self._upper_share = upper_tail(self._parts, 0.0).probability
        return self._upper_share

    @_equation("EQ-MVN-QUAD-004")
    def _solved(self, share: float, *, above: bool) -> float:
        """Return the point beyond which a small probability lies.

        The iteration of Newton works on the logarithm of the tail, which is nearly a
        straight line far out. Next to a finite end of the support the unknown is the
        logarithm of the distance to it, and the tail is nearly a power of it. A bracket
        holds the search where the hazard neither rises nor falls throughout.

        Args:
            share: The probability, at most that of the side of the mean.
            above: Whether the point lies above the mean.

        Raises:
            ArithmeticError: If the search does not end.

        References:
            [EQ-MVN-QUAD-004]. No other equation is evaluated.

        """
        sign = 1.0 if above else -1.0
        parts = self._turned(above)
        vertex = self._vertex or (math.inf, 0.0)
        # Distance of the vertex from the mean towards the point
        reach = math.fsum((*vertex, -self._mean[0], -self._mean[1])) / self._unit
        reach *= sign
        ends = sign * self._bounds < 0.0
        limit = reach if ends else math.inf
        goal = math.log(share)
        deviation = math.sqrt(self._scaled_cumulant(2))
        excess = deviation * math.sqrt(max(-2.0 * goal - 1.0, 0.01))
        near_end = excess > 0.5 * limit
        room = reach
        if near_end:
            degrees = math.fsum(n for _, n, _ in parts)
            other = self._share_above()
            whole = other if above else 1.0 - other
            room = reach * math.exp(
                max(-700.0, min(0.0, (goal - math.log(whole)) * 2.0 / degrees))
            )
        # The unknown is the distance from the mean, or the logarithm of the room.
        place = math.log(room) if near_end else excess
        low, high = (-math.inf, math.log(reach)) if near_end else (0.0, limit)
        for _ in range(300):
            if near_end:
                room = math.exp(max(place, _CLOSEST))
                excess = max(reach - room, 0.0)
            else:
                excess, room = place, reach - place
            tail = self._with_density(parts, excess, -room)
            miss = tail.exponent + math.log(tail.factor) - goal
            rate = tail.density_factor / tail.factor
            change = -miss / (rate * room) if near_end else miss / rate
            if abs(miss) <= 4e-16 * (4.0 + abs(goal)) or place + change == place:
                break
            if near_end and place <= _CLOSEST and miss > 0.0:
                room = 0.0
                break
            if (miss > 0.0) == near_end:
                high = min(high, place)
            else:
                low = max(low, place)
            following = place + (max(-50.0, change) if near_end else change)
            if not low < following < high:
                if math.inf in (high, -low):
                    following = 2.0 * place if high == math.inf else place - 50.0
                else:
                    following = 0.5 * (low + high)
            if following in (place, low, high):
                break
            place = following
        else:
            raise ArithmeticError("the quantile of a quadratic form was not found")
        if near_end:
            return math.fsum((*vertex, -sign * room * self._unit))
        if ends or not abs(room) < 0.5 * excess:
            return math.fsum((*self._mean, sign * excess * self._unit))
        # Close to the vertex the distance to it has more digits than that to the mean.
        for _ in range(3):
            tail = self._with_density(parts, reach - room, -room)
            miss = tail.exponent + math.log(tail.factor) - goal
            change = miss * tail.factor / tail.density_factor
            if not abs(change) < 1e-6 * excess:
                break
            room -= change
        return math.fsum((*vertex, -sign * room * self._unit))

    @staticmethod
    @_equation("EQ-MVN-QUAD-002")
    def _with_density(parts: Sequence[Part], excess: float, aside: float) -> Tail:
        """Return a tail with its density, or with ``nan`` where that has no bound.

        References:
            [EQ-MVN-QUAD-002]. No other equation is evaluated.

        """
        try:
            return upper_tail(parts, excess, aside, density=True)
        except ArithmeticError:
            return upper_tail(parts, excess, aside)

    # -- Random numbers ----------------------------------------------------------------

    @_equation("EQ-MVN-QUAD-001")
    @_scientific_method(
        "uncertis.normal_quadratic_form.sample",
        operation="stats.distributions.random_draws",
    )
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw values of the form from normal and chi-square variables.

        Args:
            size: Number of values, not negative.
            seed: Seed, stream, or ``None`` for one from the operating system.

        Returns:
            The values.

        Raises:
            ValueError: If the size is negative.

        Equation:
            [EQ-MVN-QUAD-001].

        References:
            [EQ-MVN-QUAD-001]. No outside source is needed.

        """
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError("size must be a non-negative integer")
        generator = resolve_stream(seed).generator()
        middle = math.fsum(
            (*self._mean, *(-w * n * self._unit for w, n, _ in self._parts))
        )
        return tuple(
            middle
            + self._unit
            * math.fsum(_drawn(generator, w, n, g) for w, n, g in self._parts)
            for _ in range(size)
        )


@_equation("EQ-MVN-QUAD-001")
def _drawn(generator: random.Random, w: float, n: float, g: float) -> float:
    """Return one value of a part, ``w (chi2_(n - 1) + Z^2) + sqrt(g) Z``.

    With less than one degree of freedom a noncentral law is a mixture of central ones
    with ``n + 2 K`` degrees of freedom, and ``K`` has a Poisson law.

    References:
        [EQ-MVN-QUAD-001]. No other equation is evaluated.

    """
    if n >= 1.0 or w == 0.0:
        z = generator.gauss(0.0, 1.0)
        rest = 2.0 * generator.gammavariate(0.5 * (n - 1.0), 1.0) if n > 1.0 else 0.0
        return w * (z * z + rest) + math.sqrt(g) * z
    shift = 0.25 * g / (w * w)
    count = 0
    if shift:
        threshold, product = math.exp(-0.5 * shift), generator.random()
        while product > threshold:
            count += 1
            product *= generator.random()
    drawn = 2.0 * generator.gammavariate(0.5 * n + count, 1.0)
    return w * (drawn - shift)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _numbers(
    values: Iterable[float] | None, name: str, count: int, default: float
) -> list[float]:
    """Return a list of numbers of a given length.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if values is None:
        return [default] * count
    found = [require_finite_real(v, name=name) for v in values]
    if len(found) != count:
        raise ValueError(f"{name} must have {count} numbers")
    return found


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _square(rows: Sequence[Sequence[float]], name: str, size: int) -> list[list[float]]:
    """Return a square matrix of a given size as lists.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if len(rows) != size or any(len(row) != size for row in rows):
        raise ValueError(f"{name} must be {size} x {size}")
    return [[require_finite_real(v, name=name) for v in row] for row in rows]


@_equation("EQ-NUM-DD-001")
def _pair(value: Fraction) -> Pair:
    """Return a rational number as a sum of two doubles.

    References:
        [EQ-NUM-DD-001]. No other equation is evaluated.

    """
    head = float(value)
    return head, float(value - Fraction(head))
