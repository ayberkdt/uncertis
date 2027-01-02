"""How far back a sequence of symbols remembers.

Wet and dry days, the states of a machine, the signs of residuals: a sequence of
symbols may depend on its past, and how far back can differ from one past to another.
A context tree says for which last symbols the next one has which law. There are more
trees than one could ever list, yet the mean of their predictions, with weights that
prefer small trees, needs one pass over the data and one sweep over the counts
([EQ-INFO-CTW-001]). The most likely tree comes from the same sweep, together with its
probability given the data ([EQ-INFO-CTW-002]).

The mean over all trees is a law that was fixed before the data. Its likelihood divided
by the largest likelihood without memory is therefore evidence against independence that
stays valid whenever one stops to look ([EQ-INFO-CTW-003]).

Main entry points:
    ``fit_context_trees``: the weighted likelihood, the most likely tree and the
        evidence.
    ``ContextTrees``: predictions, contexts with their laws, rate of the entropy.

Assumptions:
    The symbols are integers from zero on, and the law of the sequence does not change
    with time.

Common pitfalls:
    - The first ``depth`` symbols only serve as the past of the others.
    - A drift looks like a memory. Test for changes first.

Guide: docs/foundations/information-limits.md

References:
    [EQ-INFO-CTW-001], [EQ-INFO-CTW-002], [EQ-INFO-CTW-003],
    [REF-WILLEMS-SHTARKOV-TJALKENS-1995], [REF-KRICHEVSKY-TROFIMOV-1981],
    [REF-KONTOYIANNIS-ETAL-2022], [REF-WASSERMAN-RAMDAS-BALAKRISHNAN-2020].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.stats.information._units import InformationUnit, unit_factor

__all__ = ["ContextTrees", "fit_context_trees"]

Context = tuple[int, ...]


@_equation("EQ-INFO-CTW-001")
@_source("REF-KRICHEVSKY-TROFIMOV-1981", where=None, relation="background")
def _mixture(counts: Sequence[int]) -> float:
    """Return the logarithm of the mean likelihood of all laws for some counts.

    The laws have the density of Dirichlet with all parameters one half.

    References:
        [EQ-INFO-CTW-001], [REF-KRICHEVSKY-TROFIMOV-1981].

    """
    half, size = math.lgamma(0.5), len(counts)
    total = math.fsum(math.lgamma(c + 0.5) - half for c in counts if c)
    whole = 0.5 * size
    return total - math.lgamma(sum(counts) + whole) + math.lgamma(whole)


@_equation("EQ-INFO-CTW-001")
def _joined(first: float, second: float) -> float:
    """Return ``log(exp(a) + exp(b))``.

    References:
        [EQ-INFO-CTW-001].

    """
    high, low = max(first, second), min(first, second)
    return high + math.log1p(math.exp(low - high))


@dataclass(frozen=True, slots=True)
class ContextTrees:
    """What a sequence says about its memory.

    Attributes:
        symbols: Number of different symbols.
        depth: Largest memory that was considered.
        observations: Number of symbols that were predicted.
        log_likelihood: Logarithm of the likelihood of the mean over all trees.
        contexts: The contexts of the most likely tree. The last symbol stands first;
            the empty context means that there is no memory.
        counts: How often every symbol followed each of these contexts.
        posterior: Probability of the most likely tree given the data.
        evidence: Logarithm of the likelihood of the mean over all trees divided by the
            largest one without memory. For a sequence without memory the probability
            that it ever exceeds ``log(1 / a)`` is at most ``a``.

    References:
        [EQ-INFO-CTW-001], [EQ-INFO-CTW-002], [EQ-INFO-CTW-003].

    """

    symbols: int
    depth: int
    observations: int
    log_likelihood: float
    contexts: tuple[Context, ...]
    counts: tuple[tuple[int, ...], ...]
    posterior: float
    evidence: float
    _keep: float = field(repr=False)
    _nodes: dict[Context, tuple[tuple[int, ...], float]] = field(repr=False)
    _past: Context = field(repr=False)

    @property
    @_equation("EQ-INFO-CTW-002")
    def memory(self) -> int:
        """Return the length of the longest context of the most likely tree.

        References:
            [EQ-INFO-CTW-002].

        """
        return max(map(len, self.contexts))

    @_equation("EQ-INFO-CTW-002")
    def law(self, context: Sequence[int]) -> tuple[float, ...]:
        """Return the mean law of the next symbol after a context of the tree.

        Raises:
            ValueError: If the tree does not contain the context.

        References:
            [EQ-INFO-CTW-002].

        """
        wanted = tuple(context)
        if wanted not in self.contexts:
            raise ValueError("the most likely tree does not contain this context")
        numbers = self.counts[self.contexts.index(wanted)]
        total = sum(numbers) + 0.5 * self.symbols
        return tuple((c + 0.5) / total for c in numbers)

    @_equation("EQ-INFO-CTW-001")
    @_source("REF-WILLEMS-SHTARKOV-TJALKENS-1995", where=None, relation="background")
    def next_symbol(self) -> tuple[float, ...]:
        """Return the law of the symbol after the sequence, as a mean over all trees.

        References:
            [EQ-INFO-CTW-001], [REF-WILLEMS-SHTARKOV-TJALKENS-1995].

        """
        empty = ((0,) * self.symbols, 0.0)
        found = []
        for symbol in range(self.symbols):
            below, change = 0.0, 0.0
            for length in range(self.depth, -1, -1):
                node = self._past[:length]
                numbers, weighted = self._nodes.get(node, empty)
                longer = [c + (j == symbol) for j, c in enumerate(numbers)]
                own = _mixture(longer)
                if length == self.depth:
                    fresh = own
                else:
                    children = (
                        math.fsum(
                            self._nodes.get((*node, j), empty)[1]
                            for j in range(self.symbols)
                        )
                        + change
                    )
                    fresh = _joined(
                        math.log(self._keep) + own, math.log1p(-self._keep) + children
                    )
                change = fresh - weighted
            below = change
            found.append(math.exp(below))
        total = math.fsum(found)
        return tuple(p / total for p in found)

    @_equation("EQ-INFO-CTW-002")
    def entropy_rate(self, *, unit: InformationUnit = "nats") -> float:
        """Return an estimate of the new information in every symbol.

        The entropies of the contexts of the most likely tree are weighted with their
        frequencies. For short sequences the estimate is too small.

        References:
            [EQ-INFO-CTW-002].

        """
        total = 0.0
        for numbers in self.counts:
            size = sum(numbers)
            total -= math.fsum(c * math.log(c / size) for c in numbers if c)
        return total / self.observations * unit_factor(unit)


@_equation("EQ-INFO-CTW-001")
@_equation("EQ-INFO-CTW-002")
@_equation("EQ-INFO-CTW-003")
@_source("REF-WILLEMS-SHTARKOV-TJALKENS-1995", where=None, relation="background")
@_source("REF-KONTOYIANNIS-ETAL-2022", where=None, relation="background")
@_source("REF-WASSERMAN-RAMDAS-BALAKRISHNAN-2020", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_context_trees", operation="stats.information.context_trees"
)
def fit_context_trees(
    sequence: Sequence[int],
    depth: int,
    *,
    symbols: int | None = None,
    keep: float | None = None,
) -> ContextTrees:
    """Return the mean over all context trees up to a depth, and the most likely one.

    Args:
        sequence: The symbols, integers from zero on.
        depth: Length of the longest context.
        symbols: Number of different symbols; by default one more than the largest one.
        keep: Prior probability that a context is not made longer, at least one half.
            By default ``1 - 2^(1 - m)`` for ``m`` symbols.

    Raises:
        ValueError: If the sequence is not longer than the depth, a symbol is out of
            range, or ``keep`` is not between one half and one.

    Equation:
        [EQ-INFO-CTW-001], [EQ-INFO-CTW-002], [EQ-INFO-CTW-003].

    References:
        [EQ-INFO-CTW-001], [EQ-INFO-CTW-002], [EQ-INFO-CTW-003],
        [REF-WILLEMS-SHTARKOV-TJALKENS-1995], [REF-KONTOYIANNIS-ETAL-2022],
        [REF-WASSERMAN-RAMDAS-BALAKRISHNAN-2020].

    """
    data = [integer_at_least(s, "a symbol", 0) for s in sequence]
    longest = integer_at_least(depth, "depth", 0)
    if len(data) <= longest:
        raise ValueError("the sequence must be longer than the depth")
    size = max(2, max(data) + 1)
    if symbols is not None:
        if integer_at_least(symbols, "symbols", 2) < size:
            raise ValueError("a symbol is larger than the number of symbols allows")
        size = symbols
    stay = 1.0 - 2.0 ** (1 - size) if keep is None else float(keep)
    if size > 50 and keep is None:
        stay = 1.0 - 2.0**-50
    if not 0.5 <= stay < 1.0:
        raise ValueError("keep must lie between one half and one")
    numbers: dict[Context, list[int]] = {}
    for t in range(longest, len(data)):
        past = tuple(data[t - 1 - i] for i in range(longest))
        for length in range(longest + 1):
            node = past[:length]
            row = numbers.get(node)
            if row is None:
                row = numbers[node] = [0] * size
            row[data[t]] += 1
    log_stay, log_split = math.log(stay), math.log1p(-stay)
    weighted: dict[Context, float] = {}
    likely: dict[Context, float] = {}
    split: dict[Context, bool] = {}
    for node in sorted(numbers, key=len, reverse=True):
        own = _mixture(numbers[node])
        if len(node) == longest:
            weighted[node] = likely[node] = own
            split[node] = False
            continue
        children = [(*node, j) for j in range(size)]
        below = math.fsum(weighted.get(c, 0.0) for c in children)
        weighted[node] = _joined(log_stay + own, log_split + below)
        # A context without data stays short: it pays for the decision not to grow.
        unseen = 0.0 if len(node) + 1 == longest else log_stay
        best = math.fsum(likely.get(c, unseen) for c in children)
        split[node] = log_split + best > log_stay + own
        likely[node] = max(log_stay + own, log_split + best)
    contexts: list[Context] = []
    stack: list[Context] = [()]
    while stack:
        node = stack.pop()
        if split.get(node, False):
            stack.extend((*node, j) for j in reversed(range(size)))
        else:
            contexts.append(node)
    root = numbers[()]
    total = sum(root)
    alone = math.fsum(c * math.log(c / total) for c in root if c)
    nothing = (0,) * size
    return ContextTrees(
        size,
        longest,
        total,
        weighted[()],
        tuple(contexts),
        tuple(tuple(numbers.get(c, nothing)) for c in contexts),
        math.exp(min(likely[()] - weighted[()], 0.0)),
        weighted[()] - alone,
        stay,
        {node: (tuple(row), weighted[node]) for node, row in numbers.items()},
        tuple(data[len(data) - 1 - i] for i in range(longest)),
    )
