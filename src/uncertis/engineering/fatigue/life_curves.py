"""How many cycles a part survives, and the sum of the damage.

Tests with a constant load give the number of cycles until failure. In logarithms it
falls on a line, and the scatter around the line is large: a factor of three between
equal parts is normal ([EQ-FATIGUE-LIFE-001]). For an irregular load the shares of life
that all cycles use are added ([EQ-FATIGUE-LIFE-002]).

Main entry points:
    ``LifeCurve``: life for a range of the load, damage of cycles and of random loads.
    ``fit_life_curve``: the curve from tests, some of which were stopped early.
    ``equivalent_range``: the influence of the mean load.

Assumptions:
    Logarithms of lives are normal with the same scatter at all loads. Damage adds up
    without regard to the order of the cycles.

Common pitfalls:
    - The sum of damage is a rule of thumb. Sums between 0.3 and 3 at failure are common
      in tests with irregular loads.
    - The curve in the middle is no design curve: half of the parts fail earlier.
    - Outside of the loads that were tested the line is a guess.

Guide: docs/foundations/fatigue-and-cracks.md

References:
    [EQ-FATIGUE-LIFE-001], [EQ-FATIGUE-LIFE-002], [EQ-FATIGUE-LIFE-003],
    [EQ-FATIGUE-LIFE-004], [EQ-FATIGUE-LIFE-005], [REF-MINER-1945].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    confidence_probability,
    finite_real,
    non_negative_real,
    positive_real,
)
from uncertis.engineering.fatigue.cycles import LoadCycle
from uncertis.numerics.linalg import Matrix, Vector, inverse_spd, lu_solve
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions._special import (
    regularized_gamma_p,
    regularized_gamma_q,
)
from uncertis.stats.inference import noncentral_t_cdf
from uncertis.uq.modeling import standard_normal_quantile

__all__ = ["LifeCurve", "LifeCurveFit", "equivalent_range", "fit_life_curve"]


@_equation("EQ-FATIGUE-LIFE-003")
@_scientific_method(
    "uncertis.equivalent_range", operation="engineering.fatigue.mean_load_correction"
)
def equivalent_range(cycle: LoadCycle, rule: str, value: float = 0.5) -> float:
    """Return the range with the mean zero that does the same damage.

    Args:
        cycle: The cycle.
        rule: ``"goodman"`` or ``"gerber"`` with the strength of the material as
            ``value``, or ``"walker"`` with an exponent between zero and one. With 0.5
            this is the rule of Smith, Watson and Topper.
        value: Strength or exponent.

    Raises:
        ValueError: If the rule is unknown, or the mean load reaches the strength.

    Equation:
        [EQ-FATIGUE-LIFE-003].

    References:
        [EQ-FATIGUE-LIFE-003].

    """
    if rule == "walker":
        share = finite_real(value, "the exponent")
        if not 0.0 <= share <= 1.0:
            raise ValueError("the exponent must be between zero and one")
        if cycle.high <= 0.0:
            return 0.0
        return (
            2.0 * math.pow(cycle.high, 1.0 - share) * math.pow(cycle.range / 2, share)
        )
    if rule not in ("goodman", "gerber"):
        raise ValueError("rule must be 'goodman', 'gerber' or 'walker'")
    part = cycle.mean / positive_real(value, "the strength")
    if part >= 1.0:
        raise ValueError("the mean load reaches the strength")
    if part <= 0.0:
        # Pressure is not counted as a relief.
        return cycle.range
    return cycle.range / (1.0 - (part if rule == "goodman" else part * part))


@dataclass(frozen=True, slots=True)
class LifeCurve:
    """Cycles until failure as a function of the range of the load.

    Attributes:
        reference: A range of the load.
        cycles: The median of the life at this range.
        slope: Exponent above the reference: twice the load shortens the life by
            ``2 ** slope``.
        slope_below: Exponent below the reference, the same if missing. Infinity means
            that smaller cycles do no damage.
        scatter: Standard deviation of the natural logarithm of the life.

    References:
        [EQ-FATIGUE-LIFE-001].

    """

    reference: float
    cycles: float
    slope: float
    slope_below: float | None = None
    scatter: float = 0.0

    @_equation("EQ-FATIGUE-LIFE-001")
    def __post_init__(self) -> None:
        """Check the numbers.

        References:
            [EQ-FATIGUE-LIFE-001]. No equation is evaluated.

        """
        positive_real(self.reference, "reference")
        positive_real(self.cycles, "cycles")
        positive_real(self.slope, "slope")
        non_negative_real(self.scatter, "scatter")
        if self.slope_below is not None and not self.slope_below > 0.0:
            raise ValueError("slope_below must be positive")

    @_equation("EQ-FATIGUE-LIFE-001")
    def life(self, load_range: float, share: float = 0.5) -> float:
        """Return the number of cycles that a share of the parts survives.

        Args:
            load_range: Range of the load.
            share: Share of the parts that live longer.

        Equation:
            [EQ-FATIGUE-LIFE-001].

        References:
            [EQ-FATIGUE-LIFE-001].

        """
        size = non_negative_real(load_range, "the range")
        later = confidence_probability(share)
        if size == 0.0:
            return math.inf
        slope = self.slope
        if size < self.reference and self.slope_below is not None:
            slope = self.slope_below
            if math.isinf(slope):
                return math.inf
        return (
            self.cycles
            * math.pow(size / self.reference, -slope)
            * math.exp(self.scatter * standard_normal_quantile(1.0 - later))
        )

    @_equation("EQ-FATIGUE-LIFE-002")
    @_source("REF-MINER-1945", where=None, relation="background")
    def damage(
        self,
        cycles: Iterable[LoadCycle],
        *,
        share: float = 0.5,
        equivalent: Callable[[LoadCycle], float] | None = None,
    ) -> float:
        """Return the sum of the shares of life that some cycles use.

        Args:
            cycles: The cycles, for example of :func:`count_cycles`.
            share: Share of the parts that live longer than the curve that is used.
            equivalent: Function that turns a cycle into a range, for the influence of
                the mean load.

        Equation:
            [EQ-FATIGUE-LIFE-002].

        References:
            [EQ-FATIGUE-LIFE-002], [REF-MINER-1945].

        """
        return math.fsum(
            c.count / self.life(c.range if equivalent is None else equivalent(c), share)
            for c in cycles
            if c.range > 0.0
        )

    @_equation("EQ-FATIGUE-LIFE-004")
    def random_damage(self, deviation: float, count: float) -> float:
        """Return the mean damage of a random load with one frequency.

        The highs of such a load follow the law of Rayleigh, and every one belongs to a
        cycle around the mean zero.

        Args:
            deviation: Standard deviation of the load.
            count: Number of cycles, the frequency times the duration.

        Equation:
            [EQ-FATIGUE-LIFE-004].

        References:
            [EQ-FATIGUE-LIFE-004].

        """
        size = positive_real(deviation, "deviation")
        number = non_negative_real(count, "count")
        # A range r = 2 h with the high h; u = h^2 / (2 s^2) has the law exp(-u).
        scale = 2.0 * math.sqrt(2.0) * size / self.reference
        knee = scale**-2.0
        parts = []
        below = self.slope if self.slope_below is None else self.slope_below
        for slope, tail in ((self.slope, True), (below, False)):
            if math.isinf(slope):
                continue
            order = 1.0 + 0.5 * slope
            share = (regularized_gamma_q if tail else regularized_gamma_p)(order, knee)
            if share > 0.0:
                parts.append(
                    share * math.exp(slope * math.log(scale) + math.lgamma(order))
                )
        return number / self.cycles * math.fsum(parts)


@dataclass(frozen=True, slots=True)
class LifeCurveFit:
    """A life curve from tests.

    Attributes:
        curve: The most probable curve. Its reference is the middle of the tested loads.
        covariance: Covariance of the logarithm of the life at the reference, of the
            slope and of the logarithm of the scatter.
        log_likelihood: Logarithm of the likelihood of the lives.
        failures: Number of tests that ended with a failure.
        exact: Whether :meth:`design` holds exactly. This needs tests without a stop.

    References:
        [EQ-FATIGUE-LIFE-005].

    """

    curve: LifeCurve
    covariance: Matrix
    log_likelihood: float
    failures: int
    exact: bool

    @_equation("EQ-FATIGUE-LIFE-005")
    def design(
        self, load_range: float, *, share: float = 0.95, confidence: float = 0.95
    ) -> float:
        """Return a life that a share of all parts reaches, with a confidence.

        Args:
            load_range: Range of the load.
            share: Share of the parts that live longer.
            confidence: Probability that the statement is true, over repeated tests.

        Equation:
            [EQ-FATIGUE-LIFE-005].

        References:
            [EQ-FATIGUE-LIFE-005]. Exact for tests that all ended with a failure.
            Otherwise the same law is used with the precision of the estimates, and
            the confidence is an estimate.

        """
        x = math.log(positive_real(load_range, "the range") / self.curve.reference)
        later = standard_normal_quantile(confidence_probability(share))
        sure = confidence_probability(confidence)
        middle = math.log(self.curve.cycles) - self.curve.slope * x
        table = self.covariance
        # Without stops the variance of the logarithm of the scatter is 1 / (2 n), and
        # these are the n - 2 degrees of freedom of the exact law.
        degrees = max(0.5 / table[2][2] - 2.0, 1.0)
        scatter = self.curve.scatter * math.sqrt((degrees + 2.0) / degrees)
        variance = table[0][0] - 2.0 * x * table[0][1] + x * x * table[1][1]
        width = math.sqrt(variance) / self.curve.scatter
        shift = later / width
        high = 1.0
        while noncentral_t_cdf(high, degrees, shift) < sure:
            high *= 2.0
        factor = brent_root(
            lambda t: noncentral_t_cdf(t, degrees, shift) - sure, -high, high
        ).root
        return math.exp(middle - factor * width * scatter)


@_equation("EQ-FATIGUE-LIFE-005")
def _upper_tail(z: float) -> tuple[float, float]:
    """Return the logarithm of the probability above ``z``, and density over it.

    References:
        [EQ-FATIGUE-LIFE-005]. The standard normal law; a continued fraction far out.

    """
    density = -0.5 * z * z - 0.5 * math.log(math.tau)
    if z < 20.0:
        tail = math.log(0.5 * math.erfc(z / math.sqrt(2.0)))
        return tail, math.exp(density - tail)
    ratio = z
    for k in range(30, 0, -1):
        ratio = z + k / ratio
    return density - math.log(ratio), ratio


@_equation("EQ-FATIGUE-LIFE-005")
@_scientific_method(
    "uncertis.fit_life_curve", operation="engineering.fatigue.life_curve_fit"
)
def fit_life_curve(
    ranges: Sequence[float],
    lives: Sequence[float],
    stopped: Sequence[bool] | None = None,
) -> LifeCurveFit:
    """Return the most probable life curve for some tests.

    Args:
        ranges: Range of the load in every test.
        lives: Number of cycles at the end of every test.
        stopped: Whether a test was stopped before a failure.

    Raises:
        ArithmeticError: If the iteration does not converge.
        ValueError: If there are fewer than three failures or all at the same load.

    Equation:
        [EQ-FATIGUE-LIFE-005].

    References:
        [EQ-FATIGUE-LIFE-005]. In the inverse of the scatter and in the coefficients
        over the scatter the likelihood has one top.

    """
    logs = [math.log(positive_real(v, "ranges")) for v in ranges]
    ends = [math.log(positive_real(v, "lives")) for v in lives]
    early = [False] * len(logs) if stopped is None else [bool(v) for v in stopped]
    if not len(logs) == len(ends) == len(early):
        raise ValueError("ranges, lives and stopped need the same length")
    failed = [k for k, s in enumerate(early) if not s]
    if len(failed) < 3 or len({logs[k] for k in failed}) < 2:
        raise ValueError("at least three failures at two different loads are needed")
    centre = math.fsum(logs) / len(logs)
    rows = [(1.0, x - centre) for x in logs]
    # Start: the line of the failures alone.
    part = [rows[k] for k in failed]
    table = tuple(
        tuple(math.fsum(r[i] * r[j] for r in part) for j in range(2)) for i in range(2)
    )
    load = tuple(math.fsum(rows[k][i] * ends[k] for k in failed) for i in range(2))
    line = lu_solve(table, load)
    rest = math.fsum((ends[k] - line[0] - line[1] * rows[k][1]) ** 2 for k in failed)
    if rest <= 1e-24 * len(failed) * max(map(abs, ends)) ** 2:
        raise ValueError("the failures lie on a line without scatter")
    inverse = math.sqrt(len(failed) / rest)
    place: Vector = (line[0] * inverse, line[1] * inverse, inverse)

    @_equation("EQ-FATIGUE-LIFE-005")
    def pieces(v: Vector) -> tuple[float, Vector, Matrix]:
        """Return the logarithm of the likelihood with its derivatives.

        References:
            [EQ-FATIGUE-LIFE-005].

        """
        if v[2] <= 0.0:
            return -math.inf, (0.0,) * 3, ()
        values = []
        slope: list[list[float]] = [[], [], []]
        bend: list[list[list[float]]] = [[[], [], []] for _ in range(3)]
        for row, end, open_ in zip(rows, ends, early, strict=True):
            # z = (life - line) / scatter, linear in the three unknowns.
            along = (-row[0], -row[1], end)
            z = math.fsum(a * b for a, b in zip(along, v, strict=True))
            if open_:
                tail, ratio = _upper_tail(z)
                values.append(tail)
                first, second = -ratio, -ratio * (ratio - z)
            else:
                values.append(-0.5 * z * z - 0.5 * math.log(math.tau) + math.log(v[2]))
                first, second = -z, -1.0
                slope[2].append(1.0 / v[2])
                bend[2][2].append(-1.0 / v[2] ** 2)
            for i in range(3):
                slope[i].append(first * along[i])
                for j in range(3):
                    bend[i][j].append(second * along[i] * along[j])
        return (
            math.fsum(values),
            (math.fsum(slope[0]), math.fsum(slope[1]), math.fsum(slope[2])),
            tuple(tuple(math.fsum(c) for c in row) for row in bend),
        )

    value, slope, bend = pieces(place)
    for _ in range(100):
        step = lu_solve(tuple(tuple(-c for c in row) for row in bend), slope)
        gain = math.fsum(a * b for a, b in zip(step, slope, strict=True))
        # Close to the top the full step doubles the number of correct digits.
        last = gain <= 1e-14 * max(1.0, abs(value))
        share = 1.0
        while True:
            trial = (
                place[0] + share * step[0],
                place[1] + share * step[1],
                place[2] + share * step[2],
            )
            new = pieces(trial)
            if last or new[0] >= value + 0.1 * share * gain or share < 1e-9:
                break
            share *= 0.5
        place = trial
        value, slope, bend = new
        if last:
            break
    else:
        raise ArithmeticError("the fit of the life curve did not converge")
    scatter = 1.0 / place[2]
    inner = inverse_spd(tuple(tuple(-c for c in row) for row in bend))
    # Line, slope with its sign turned, and the logarithm of the scatter.
    turn = (
        (scatter, 0.0, -place[0] * scatter * scatter),
        (0.0, -scatter, place[1] * scatter * scatter),
        (0.0, 0.0, -scatter),
    )
    covariance = tuple(
        tuple(
            math.fsum(
                turn[i][k] * inner[k][n] * turn[j][n]
                for k in range(3)
                for n in range(3)
            )
            for j in range(3)
        )
        for i in range(3)
    )
    curve = LifeCurve(
        math.exp(centre),
        math.exp(place[0] * scatter),
        positive_real(-place[1] * scatter, "the slope of the lives"),
        scatter=scatter,
    )
    total = value - math.fsum(ends[k] for k in failed)
    return LifeCurveFit(curve, covariance, total, len(failed), not any(early))
