"""How several variables carry information together.

For two variables one number tells how much they know about each other. For three the
same information can be present twice, or only appear when two variables are read
together: neither bit of an exclusive or says anything about the result, both together
say everything. This module measures how strongly many variables depend on each other
and whether the common part or the joint part prevails ([EQ-INFO-MULTI-001]). For a
target and two sources it splits the information into four parts: shared by both
sources, only in the first, only in the second, and only in both together
([EQ-INFO-MULTI-002]).

The split is the solution of a convex problem over all laws that agree with the given
one on each pair of target and source. It comes with a lower and an upper bound
([EQ-INFO-MULTI-003]).

Main entry points:
    ``finite_information``, ``normal_information``: entropies and information of all
        groups of variables, for a table and for a normal law.
    ``information_parts``: shared, unique and joint information about a target.

Assumptions:
    The law is known. Tables from few observations show dependence that is not there;
    see ``conditional_information`` for samples.

Common pitfalls:
    - Information of three variables can be negative. That is no error: it means that
      the joint part prevails.
    - The word "information" says nothing about causes.

Guide: docs/foundations/shared-information.md

References:
    [EQ-INFO-MULTI-001], [EQ-INFO-MULTI-002], [EQ-INFO-MULTI-003],
    [REF-WATANABE-1960], [REF-ROSAS-ETAL-2019], [REF-BERTSCHINGER-ETAL-2014],
    [REF-COVER-THOMAS-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, positive_real
from uncertis.numerics.linalg import cholesky, cholesky_of_covariance
from uncertis.numerics.optimize.convex.geometric import Term, solve_geometric
from uncertis.stats.information._units import InformationUnit, unit_factor

__all__ = [
    "InformationParts",
    "JointInformation",
    "finite_information",
    "information_parts",
    "normal_information",
]

Group = tuple[int, ...]
#: Pairs below this probability do not take part in the optimization.
_RARE = 1e-15


@dataclass(frozen=True, slots=True)
class JointInformation:
    """Entropies and information of all groups of some variables.

    Groups are tuples of positions; a single position may be given as a number.

    Attributes:
        variables: Number of variables.
        unit: Unit of all results.

    References:
        [EQ-INFO-MULTI-001].

    """

    variables: int
    unit: InformationUnit
    _measure: Callable[[Group], float] = field(repr=False)
    _known: dict[Group, float] = field(repr=False, default_factory=dict)

    @_equation("EQ-INFO-MULTI-001")
    def _group(self, chosen: int | Sequence[int] | None) -> Group:
        """Return sorted positions; ``None`` means all variables.

        References:
            [EQ-INFO-MULTI-001].

        """
        if chosen is None:
            return tuple(range(self.variables))
        found = (chosen,) if isinstance(chosen, int) else tuple(chosen)
        if any(not 0 <= i < self.variables for i in found):
            raise ValueError("a position does not exist")
        return tuple(sorted(set(found)))

    @_equation("EQ-INFO-MULTI-001")
    @_source("REF-COVER-THOMAS-2006", where=None, relation="background")
    def entropy(
        self, group: int | Sequence[int] | None = None, given: int | Sequence[int] = ()
    ) -> float:
        """Return the entropy of a group, given another one.

        References:
            [EQ-INFO-MULTI-001], [REF-COVER-THOMAS-2006].

        """
        below = self._group(given)
        whole = self._group((*self._group(group), *below))
        for key in (whole, below):
            if key not in self._known:
                self._known[key] = self._measure(key) if key else 0.0
        return self._known[whole] - self._known[below]

    @_equation("EQ-INFO-MULTI-001")
    @_source("REF-COVER-THOMAS-2006", where=None, relation="background")
    def information(
        self,
        first: int | Sequence[int],
        second: int | Sequence[int],
        given: int | Sequence[int] = (),
    ) -> float:
        """Return what two groups know about each other when a third one is known.

        References:
            [EQ-INFO-MULTI-001], [REF-COVER-THOMAS-2006].

        """
        both = (*self._group(second), *self._group(given))
        return self.entropy(first, given) - self.entropy(first, both)

    @_equation("EQ-INFO-MULTI-001")
    @_source("REF-WATANABE-1960", where=None, relation="background")
    def total_correlation(self, group: Sequence[int] | None = None) -> float:
        """Return the sum of the single entropies minus the entropy of the group.

        It is zero only for independent variables.

        References:
            [EQ-INFO-MULTI-001], [REF-WATANABE-1960].

        """
        chosen = self._group(group)
        return math.fsum(self.entropy(i) for i in chosen) - self.entropy(chosen)

    @_equation("EQ-INFO-MULTI-001")
    @_source("REF-ROSAS-ETAL-2019", where=None, relation="background")
    def dual_total_correlation(self, group: Sequence[int] | None = None) -> float:
        """Return the entropy of the group minus what every variable has for itself.

        References:
            [EQ-INFO-MULTI-001], [REF-ROSAS-ETAL-2019].

        """
        chosen = self._group(group)
        own = (
            self.entropy(i, tuple(j for j in chosen if j != i))
            if len(chosen) > 1
            else self.entropy(i)
            for i in chosen
        )
        return self.entropy(chosen) - math.fsum(own)

    @_equation("EQ-INFO-MULTI-001")
    @_source("REF-ROSAS-ETAL-2019", where=None, relation="background")
    def balance(self, group: Sequence[int] | None = None) -> float:
        """Return whether common or joint information prevails in a group.

        Positive: the variables repeat each other. Negative: the dependence shows only
        when many are read together. For two variables it is zero.

        References:
            [EQ-INFO-MULTI-001], [REF-ROSAS-ETAL-2019].

        """
        return self.total_correlation(group) - self.dual_total_correlation(group)


@_equation("EQ-INFO-MULTI-001")
def _checked_table(
    table: Mapping[tuple[Hashable, ...], float],
) -> dict[tuple[Hashable, ...], float]:
    """Return the entries of a table with positive probability.

    Raises:
        ValueError: If the keys differ in length or the values are no probabilities.

    References:
        [EQ-INFO-MULTI-001].

    """
    entries = {tuple(key): float(p) for key, p in table.items()}
    if not entries or len({len(key) for key in entries}) != 1:
        raise ValueError("every entry of the table needs a state of every variable")
    finite_entries(tuple(entries.values()), "the table")
    if min(entries.values()) < 0.0 or abs(math.fsum(entries.values()) - 1.0) > 1e-9:
        raise ValueError("the table must hold probabilities with the sum one")
    total = math.fsum(entries.values())
    return {key: p / total for key, p in entries.items() if p > 0.0}


@_equation("EQ-INFO-MULTI-001")
def _margin(
    table: Mapping[tuple[Hashable, ...], float], group: Sequence[int]
) -> dict[tuple[Hashable, ...], float]:
    """Return the law of some of the variables.

    References:
        [EQ-INFO-MULTI-001].

    """
    parts: dict[tuple[Hashable, ...], list[float]] = {}
    for key, p in table.items():
        parts.setdefault(tuple(key[i] for i in group), []).append(p)
    return {key: math.fsum(values) for key, values in parts.items()}


@_equation("EQ-INFO-MULTI-001")
@_scientific_method(
    "uncertis.finite_information", operation="stats.information.joint_information"
)
def finite_information(
    table: Mapping[tuple[Hashable, ...], float], *, unit: InformationUnit = "nats"
) -> JointInformation:
    """Return entropies and information for a table of probabilities.

    Args:
        table: Probability of every combination of states, such as
            ``{(0, 0, 0): 0.25, (0, 1, 1): 0.25, ...}``. Missing ones have none.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the table holds no law.

    Equation:
        [EQ-INFO-MULTI-001].

    References:
        [EQ-INFO-MULTI-001].

    """
    entries, factor = _checked_table(table), unit_factor(unit)

    @_equation("EQ-INFO-MULTI-001")
    def measure(group: Group) -> float:
        """Return the entropy of a group.

        References:
            [EQ-INFO-MULTI-001].

        """
        parts = _margin(entries, group).values()
        return -factor * math.fsum(p * math.log(p) for p in parts)

    return JointInformation(len(next(iter(entries))), unit, measure)


@_equation("EQ-INFO-MULTI-001")
@_scientific_method(
    "uncertis.normal_information", operation="stats.information.joint_information"
)
def normal_information(
    covariance: Sequence[Sequence[float]], *, unit: InformationUnit = "nats"
) -> JointInformation:
    """Return entropies and information for a normal law.

    Raises:
        ValueError: If the matrix is not symmetric and positive definite.

    Equation:
        [EQ-INFO-MULTI-001].

    References:
        [EQ-INFO-MULTI-001].

    """
    rows = tuple(tuple(map(float, row)) for row in covariance)
    finite_entries(rows, "the covariance")
    cholesky_of_covariance(rows)
    factor = unit_factor(unit)

    @_equation("EQ-INFO-MULTI-001")
    def measure(group: Group) -> float:
        """Return the entropy of a group.

        References:
            [EQ-INFO-MULTI-001].

        """
        lower = cholesky(tuple(tuple(rows[i][j] for j in group) for i in group))
        volume = math.fsum(math.log(row[i]) for i, row in enumerate(lower))
        return factor * (volume + 0.5 * len(group) * (1.0 + math.log(2.0 * math.pi)))

    return JointInformation(len(rows), unit, measure)


@dataclass(frozen=True, slots=True)
class InformationParts:
    """The information of two sources about a target in four parts.

    Attributes:
        shared: What both sources tell.
        first: What only the first source tells.
        second: What only the second source tells.
        joint: What the sources tell only together.
        error: Largest possible error of every part, from the bounds.
        law: The law with the same pairs and the least information.
        unit: Unit of the parts.

    References:
        [EQ-INFO-MULTI-002], [EQ-INFO-MULTI-003].

    """

    shared: float
    first: float
    second: float
    joint: float
    error: float
    law: Mapping[tuple[Hashable, ...], float] = field(repr=False)
    unit: InformationUnit = "nats"


@_equation("EQ-INFO-MULTI-003")
def _repaired(
    rows: Sequence[float], columns: Sequence[float], cells: list[list[float]]
) -> list[list[float]]:
    """Return a nearby table with exactly the wanted sums.

    A few rounds of scaling bring the sums close. What is still missing is filled in as
    a product, so that no entry becomes negative.

    References:
        [EQ-INFO-MULTI-003].

    """
    for _ in range(30):
        for i, wanted in enumerate(rows):
            have = math.fsum(cells[i])
            cells[i] = [v * wanted / have if have > 0.0 else 0.0 for v in cells[i]]
        worst = 0.0
        for j, wanted in enumerate(columns):
            have = math.fsum(row[j] for row in cells)
            worst = max(worst, abs(have - wanted))
            for row in cells:
                row[j] = row[j] * wanted / have if have > 0.0 else 0.0
        if worst <= 1e-15:
            break
    keep = 1.0
    for wanted, row in zip(rows, cells, strict=True):
        keep = min(keep, wanted / max(math.fsum(row), wanted))
    for j, wanted in enumerate(columns):
        keep = min(keep, wanted / max(math.fsum(row[j] for row in cells), wanted))
    left = [
        max(w - keep * math.fsum(row), 0.0) for w, row in zip(rows, cells, strict=True)
    ]
    over = [
        max(w - keep * math.fsum(row[j] for row in cells), 0.0)
        for j, w in enumerate(columns)
    ]
    total = math.fsum(left)
    if total > 0.0:
        cells = [
            [keep * v + a * b / total for v, b in zip(row, over, strict=True)]
            for row, a in zip(cells, left, strict=True)
        ]
    return cells


Pairs = Mapping[Hashable, Mapping[Hashable, float]]


@_equation("EQ-INFO-MULTI-003")
def _by_target(
    targets: Sequence[Hashable], table: Mapping[tuple[Hashable, ...], float]
) -> dict[Hashable, dict[Hashable, float]]:
    """Return for every target the probabilities of the states of one source.

    References:
        [EQ-INFO-MULTI-003].

    """
    found: dict[Hashable, dict[Hashable, float]] = {s: {} for s in targets}
    for (s, state), p in table.items():
        found[s][state] = p
    return found


@_equation("EQ-INFO-MULTI-003")
def _least_information(
    targets: Sequence[Hashable], pairs: tuple[Pairs, Pairs], tolerance: float
) -> tuple[
    dict[tuple[int, Hashable, Hashable], float],
    dict[tuple[Hashable, Hashable, Hashable], float],
]:
    """Return prices for all pairs and nearly the law with the least information.

    Every pair of target and source has a price. The sum of the exponentials of the
    prices of one pair of sources must not exceed one. Pairs that are very rare are left
    out here and get a low price afterwards.

    References:
        [EQ-INFO-MULTI-003].

    """
    place: dict[tuple[int, Hashable, Hashable], int] = {}
    cost: list[float] = []
    for s in targets:
        for kind in (0, 1):
            seen = [x for x, p in pairs[kind][s].items() if p > _RARE]
            if kind == 1:
                # The prices of a target can be shifted against each other.
                top = max(pairs[1][s], key=pairs[1][s].__getitem__)
                seen = [x for x in seen if x != top]
            for x in seen:
                place[kind, s, x] = len(cost)
                cost.append(-pairs[kind][s][x])
    groups: dict[tuple[Hashable, Hashable], list[Hashable]] = {}
    for s in targets:
        top = max(pairs[1][s], key=pairs[1][s].__getitem__)
        for y in pairs[0][s]:
            for z in pairs[1][s]:
                if (0, s, y) in place and ((1, s, z) in place or z == top):
                    groups.setdefault((y, z), []).append(s)
    limits: list[list[Term]] = []
    for (y, z), group in groups.items():
        terms: list[Term] = []
        for s in group:
            spots = [place[0, s, y]]
            if (1, s, z) in place:
                spots.append(place[1, s, z])
            terms.append((0.0, tuple((i, 1.0) for i in spots)))
        limits.append(terms)
    # At these prices every sum is at most one half: far inside the limits.
    start = [0.0] * len(cost)
    for (kind, _, _), i in place.items():
        if kind == 0:
            start[i] = -math.log(2.0 * len(targets))
    found = solve_geometric(cost, limits, start=start, tolerance=tolerance)
    cells = {
        (s, y, z): weight * share
        for ((y, z), group), weight, shares in zip(
            groups.items(), found.multipliers, found.shares, strict=True
        )
        for s, share in zip(group, shares, strict=True)
    }
    prices = {key: found.logs[i] for key, i in place.items()}
    for s in targets:
        top = max(pairs[1][s], key=pairs[1][s].__getitem__)
        prices[1, s, top] = 0.0
        for kind in (0, 1):
            other = [
                prices[1 - kind, s, x]
                for x in pairs[1 - kind][s]
                if (1 - kind, s, x) in prices
            ]
            for x in pairs[kind][s]:
                if (kind, s, x) not in prices:
                    prices[kind, s, x] = math.log(_RARE) - max(other)
    return prices, cells


@_equation("EQ-INFO-MULTI-003")
def _cost_of_prices(
    targets: Sequence[Hashable],
    pairs: tuple[Pairs, Pairs],
    prices: Mapping[tuple[int, Hashable, Hashable], float],
) -> float:
    """Return the bound of the uncertainty about the target that prices prove.

    The prices are first lowered by the largest excess of a sum over one.

    References:
        [EQ-INFO-MULTI-003].

    """
    sums: dict[tuple[Hashable, Hashable], list[float]] = {}
    for s in targets:
        for y in pairs[0][s]:
            for z in pairs[1][s]:
                sums.setdefault((y, z), []).append(prices[0, s, y] + prices[1, s, z])
    excess = 0.0
    for powers in sums.values():
        top = max(powers)
        total = top + math.log(math.fsum(math.exp(p - top) for p in powers))
        excess = max(excess, total)
    value = math.fsum(
        p * prices[kind, s, x]
        for kind in (0, 1)
        for s in targets
        for x, p in pairs[kind][s].items()
    )
    return excess - value


@_equation("EQ-INFO-MULTI-002")
@_equation("EQ-INFO-MULTI-003")
@_source("REF-BERTSCHINGER-ETAL-2014", where=None, relation="background")
@_scientific_method(
    "uncertis.information_parts", operation="stats.information.information_parts"
)
def information_parts(
    table: Mapping[tuple[Hashable, ...], float],
    *,
    tolerance: float = 1e-9,
    unit: InformationUnit = "nats",
) -> InformationParts:
    """Split the information of two sources about a target.

    Args:
        table: Probability of every combination ``(target, first source, second
            source)``. A state may itself be a tuple.
        tolerance: Wanted distance of the bounds in nats.
        unit: ``"nats"`` or ``"bits"``.

    Raises:
        ValueError: If the table holds no law of three variables.

    Equation:
        [EQ-INFO-MULTI-002], [EQ-INFO-MULTI-003].

    References:
        [EQ-INFO-MULTI-002], [EQ-INFO-MULTI-003], [REF-BERTSCHINGER-ETAL-2014].

    """
    positive_real(tolerance, "the tolerance")
    entries = _checked_table(table)
    if len(next(iter(entries))) != 3:
        raise ValueError("the table needs a target and two sources")
    one, two, whole = (_margin(entries, g) for g in ((0, 1), (0, 2), (0,)))
    targets = [key[0] for key in whole]
    pairs = (_by_target(targets, one), _by_target(targets, two))
    prices, cells = _least_information(targets, pairs, tolerance)
    law: dict[tuple[Hashable, ...], float] = {}
    for s in targets:
        rows, columns = pairs[0][s], pairs[1][s]
        table_of_target = [[cells.get((s, y, z), 0.0) for z in columns] for y in rows]
        repaired = _repaired(
            list(rows.values()), list(columns.values()), table_of_target
        )
        for y, row in zip(rows, repaired, strict=True):
            for z, p in zip(columns, row, strict=True):
                if p > 0.0:
                    law[s, y, z] = p
    given, least = finite_information(entries), finite_information(law)
    low = given.entropy(0) - _cost_of_prices(targets, pairs, prices)
    high = least.information(0, (1, 2))
    gap = max(high - low, 0.0)
    least_information = max(high - 0.5 * gap, 0.0)
    alone = given.information(0, 1), given.information(0, 2)
    factor = unit_factor(unit)
    return InformationParts(
        max(alone[0] + alone[1] - least_information, 0.0) * factor,
        max(least_information - alone[1], 0.0) * factor,
        max(least_information - alone[0], 0.0) * factor,
        max(given.information(0, (1, 2)) - least_information, 0.0) * factor,
        (0.5 * gap + 1e-14) * factor,
        law,
        unit,
    )
