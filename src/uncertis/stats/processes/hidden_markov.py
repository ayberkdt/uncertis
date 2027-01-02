"""Hidden Markov chains: states that are seen only through noisy readings.

A bearing is healthy, worn or damaged; a satellite is in sunlight, in shadow or turning.
The state changes now and then and is not measured. Readings depend on it, but no single
reading tells it. The whole sequence does ([EQ-PROC-HMM-001], [EQ-PROC-HMM-002]).

Main entry points:
    ``HiddenMarkovModel``: probabilities of the states, the most probable sequence of
        states, forecasts, samples, and bounds of the entropy of the readings.
    ``TableReadings``, ``NormalReadings``, ``PoissonReadings``: what a state shows.
    ``fit_hidden_markov``: a model from readings alone.

Assumptions:
    The next state depends on the present one only, with the same probabilities at all
    times. Given the states the readings are independent.

Common pitfalls:
    - The most probable sequence of states and the sequence of the most probable states
      are two things. The second one may contain a change that is impossible.
    - The states of a fit have no names, and their order means nothing.
    - A fit finds a top of the likelihood, not always the highest one. It is started
      several times; compare the starts.

Guide: docs/foundations/hidden-states.md

References:
    [EQ-PROC-HMM-001], [EQ-PROC-HMM-002], [EQ-PROC-HMM-003], [EQ-PROC-HMM-004],
    [REF-RABINER-1989], [REF-BAUM-ETAL-1970], [REF-VITERBI-1967].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from operator import mul
from random import Random
from typing import Any, Protocol

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.stats.processes.markov import MarkovChain

__all__ = [
    "HiddenMarkovFit",
    "HiddenMarkovModel",
    "NormalReadings",
    "PoissonReadings",
    "StateProbabilities",
    "TableReadings",
    "fit_hidden_markov",
]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]


class Readings(Protocol):
    """What the states show.

    References:
        [EQ-PROC-HMM-001]. No equation is evaluated.

    """

    def logs(self, reading: Any) -> Sequence[float]:
        """Return the logarithm of the density of a reading for every state.

        References:
            [EQ-PROC-HMM-001].

        """
        ...

    def draw(self, state: int, rng: Random) -> Any:
        """Return a random reading of a state.

        References:
            [EQ-PROC-HMM-001].

        """
        ...

    def fitted(self, readings: Sequence[Any], shares: Sequence[Vector]) -> Readings:
        """Return the best readings of this kind for given shares of the states.

        References:
            [EQ-PROC-HMM-003].

        """
        ...


@_equation("EQ-PROC-HMM-001")
def _probabilities(values: Sequence[float], name: str) -> Vector:
    """Return checked probabilities that add up to one.

    Raises:
        ValueError: If they do not.

    References:
        [EQ-PROC-HMM-001]. No equation is evaluated.

    """
    found = tuple(float(v) for v in values)
    finite_entries(found, name)
    if min(found, default=-1.0) < 0.0 or abs(math.fsum(found) - 1.0) > 1e-9:
        raise ValueError(f"{name} must be probabilities that add up to one")
    return found


@dataclass(frozen=True, slots=True)
class TableReadings:
    """Readings with a few possible values, numbered from zero.

    Attributes:
        table: Probabilities of the values, a row for every state.

    References:
        [EQ-PROC-HMM-001], [EQ-PROC-HMM-003].

    """

    table: Matrix

    @_equation("EQ-PROC-HMM-001")
    def __post_init__(self) -> None:
        """Check the probabilities.

        References:
            [EQ-PROC-HMM-001]. No equation is evaluated.

        """
        rows = tuple(
            _probabilities(row, "every row of the table") for row in self.table
        )
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("all rows of the table need the same length")
        object.__setattr__(self, "table", rows)

    @_equation("EQ-PROC-HMM-001")
    def logs(self, reading: Any) -> list[float]:
        """Return the logarithm of the probability of a value for every state.

        References:
            [EQ-PROC-HMM-001].

        """
        if isinstance(reading, bool) or not isinstance(reading, int):
            raise TypeError("the values of a table are whole numbers")
        if not 0 <= reading < len(self.table[0]):
            raise ValueError(f"there is no value {reading} in the table")
        return [
            math.log(row[reading]) if row[reading] else -math.inf for row in self.table
        ]

    @_equation("EQ-PROC-HMM-001")
    def draw(self, state: int, rng: Random) -> int:
        """Return a random value.

        References:
            [EQ-PROC-HMM-001].

        """
        row = self.table[state]
        return rng.choices(range(len(row)), row)[0]

    @_equation("EQ-PROC-HMM-003")
    def fitted(
        self, readings: Sequence[Any], shares: Sequence[Vector]
    ) -> TableReadings:
        """Return the shares of the values in every state.

        References:
            [EQ-PROC-HMM-003].

        """
        rows = []
        for k in range(len(self.table)):
            counts: list[list[float]] = [[] for _ in self.table[0]]
            for reading, share in zip(readings, shares, strict=True):
                counts[reading].append(share[k])
            sums = list(map(math.fsum, counts))
            total = math.fsum(sums)
            rows.append(
                tuple(v / total for v in sums) if total > 0.0 else self.table[k]
            )
        return TableReadings(tuple(rows))


@dataclass(frozen=True, slots=True)
class NormalReadings:
    """Readings with a normal law in every state.

    Attributes:
        means: Means of the states.
        deviations: Standard deviations of the states.
        smallest: Lower limit of the deviations in a fit. Without it a state could hold
            on to a single reading.

    References:
        [EQ-PROC-HMM-001], [EQ-PROC-HMM-003].

    """

    means: Vector
    deviations: Vector
    smallest: float = 0.0

    @_equation("EQ-PROC-HMM-001")
    def __post_init__(self) -> None:
        """Check the numbers.

        References:
            [EQ-PROC-HMM-001]. No equation is evaluated.

        """
        finite_entries((*self.means, *self.deviations), "means and deviations")
        if len(self.means) != len(self.deviations) or min(self.deviations) <= 0.0:
            raise ValueError("every state needs a mean and a positive deviation")

    @_equation("EQ-PROC-HMM-001")
    def logs(self, reading: Any) -> list[float]:
        """Return the logarithm of the density for every state.

        References:
            [EQ-PROC-HMM-001].

        """
        y = float(reading)
        return [
            -0.5 * ((y - m) / s) ** 2 - math.log(s) - 0.5 * math.log(math.tau)
            for m, s in zip(self.means, self.deviations, strict=True)
        ]

    @_equation("EQ-PROC-HMM-001")
    def draw(self, state: int, rng: Random) -> float:
        """Return a random reading.

        References:
            [EQ-PROC-HMM-001].

        """
        return rng.gauss(self.means[state], self.deviations[state])

    @_equation("EQ-PROC-HMM-003")
    def fitted(
        self, readings: Sequence[Any], shares: Sequence[Vector]
    ) -> NormalReadings:
        """Return means and deviations, weighted with the shares of the states.

        References:
            [EQ-PROC-HMM-003].

        """
        means, widths = [], []
        for k in range(len(self.means)):
            weights = [s[k] for s in shares]
            total = math.fsum(weights)
            if total <= 1e-12:
                means.append(self.means[k])
                widths.append(self.deviations[k])
                continue
            mean = math.fsum(map(mul, weights, readings)) / total
            square = math.fsum(
                w * (y - mean) ** 2 for w, y in zip(weights, readings, strict=True)
            )
            means.append(mean)
            widths.append(max(math.sqrt(square / total), self.smallest, 1e-150))
        return NormalReadings(tuple(means), tuple(widths), self.smallest)


@dataclass(frozen=True, slots=True)
class PoissonReadings:
    """Counts with a mean for every state.

    Attributes:
        means: Mean counts of the states.

    References:
        [EQ-PROC-HMM-001], [EQ-PROC-HMM-003].

    """

    means: Vector

    @_equation("EQ-PROC-HMM-001")
    def __post_init__(self) -> None:
        """Check the numbers.

        References:
            [EQ-PROC-HMM-001]. No equation is evaluated.

        """
        finite_entries(self.means, "means")
        if min(self.means, default=0.0) <= 0.0:
            raise ValueError("every state needs a positive mean")

    @_equation("EQ-PROC-HMM-001")
    def logs(self, reading: Any) -> list[float]:
        """Return the logarithm of the probability of a count for every state.

        References:
            [EQ-PROC-HMM-001].

        """
        count = integer_at_least(reading, "a count", 0)
        rest = math.lgamma(count + 1.0)
        return [count * math.log(m) - m - rest for m in self.means]

    @_equation("EQ-PROC-HMM-001")
    def draw(self, state: int, rng: Random) -> int:
        """Return a random count, as the number of arrivals in one unit of time.

        References:
            [EQ-PROC-HMM-001].

        """
        count, time = 0, rng.expovariate(self.means[state])
        while time < 1.0:
            count += 1
            time += rng.expovariate(self.means[state])
        return count

    @_equation("EQ-PROC-HMM-003")
    def fitted(
        self, readings: Sequence[Any], shares: Sequence[Vector]
    ) -> PoissonReadings:
        """Return the mean counts, weighted with the shares of the states.

        References:
            [EQ-PROC-HMM-003].

        """
        means = []
        for k, old in enumerate(self.means):
            weights = [s[k] for s in shares]
            total = math.fsum(weights)
            mean = math.fsum(map(mul, weights, readings)) / total if total else old
            means.append(max(mean, 1e-10))
        return PoissonReadings(tuple(means))


@dataclass(frozen=True, slots=True)
class StateProbabilities:
    """What a sequence of readings says about the states.

    Attributes:
        states: Probabilities of the states at every time, given all readings.
        changes: Expected number of changes from every state to every other one.
        log_likelihood: Logarithm of the density of the readings.

    References:
        [EQ-PROC-HMM-001].

    """

    states: Matrix
    changes: Matrix
    log_likelihood: float


class HiddenMarkovModel:
    """A Markov chain that is seen through readings.

    Args:
        start: Probabilities of the first state.
        transitions: Probabilities of the next state, a row for every state.
        readings: What the states show.

    Raises:
        ValueError: If sizes do not fit or rows do not add up to one.

    References:
        [EQ-PROC-HMM-001], [REF-RABINER-1989].

    """

    @_equation("EQ-PROC-HMM-001")
    @_source("REF-RABINER-1989", where=None, relation="background")
    def __init__(
        self,
        start: Sequence[float],
        transitions: Sequence[Sequence[float]],
        readings: Readings,
    ) -> None:
        """Check and store the probabilities.

        References:
            [EQ-PROC-HMM-001], [REF-RABINER-1989].

        """
        self.start = _probabilities(start, "start")
        self.transitions = tuple(
            _probabilities(row, "every row of the transitions") for row in transitions
        )
        size = len(self.start)
        if len(self.transitions) != size or any(
            len(row) != size for row in self.transitions
        ):
            raise ValueError("the transitions need a row and a column for every state")
        self.readings = readings
        self._columns = tuple(zip(*self.transitions, strict=True))

    @_equation("EQ-PROC-HMM-001")
    def _weights(self, observations: Sequence[Any]) -> tuple[list[list[float]], float]:
        """Return the densities of all readings, scaled to a largest value of one.

        Raises:
            ValueError: If there are no readings or one is impossible in all states.

        References:
            [EQ-PROC-HMM-001].

        """
        if not observations:
            raise ValueError("at least one reading is needed")
        rows, shifts = [], []
        for time, reading in enumerate(observations):
            logs = list(self.readings.logs(reading))
            if len(logs) != len(self.start):
                raise ValueError("the readings describe another number of states")
            top = max(logs)
            if top == -math.inf or math.isnan(top):
                raise ValueError(f"reading {time} is impossible in every state")
            rows.append([math.exp(v - top) for v in logs])
            shifts.append(top)
        return rows, math.fsum(shifts)

    @_equation("EQ-PROC-HMM-001")
    @_source("REF-BAUM-ETAL-1970", where=None, relation="background")
    def _forward(
        self, weights: list[list[float]]
    ) -> tuple[list[list[float]], list[float]]:
        """Return the probabilities of the states given the readings so far.

        Raises:
            ValueError: If the readings are impossible for the model.

        References:
            [EQ-PROC-HMM-001], [REF-BAUM-ETAL-1970].

        """
        rows, sizes = [], []
        ahead: Sequence[float] = self.start
        for time, weight in enumerate(weights):
            row = list(map(mul, ahead, weight))
            size = sum(row)
            if size <= 0.0:
                raise ValueError(f"the readings are impossible from number {time} on")
            row = [v / size for v in row]
            rows.append(row)
            sizes.append(size)
            ahead = [sum(map(mul, row, column)) for column in self._columns]
        return rows, sizes

    @_equation("EQ-PROC-HMM-001")
    def log_likelihood(self, observations: Sequence[Any]) -> float:
        """Return the logarithm of the density of a sequence of readings.

        References:
            [EQ-PROC-HMM-001].

        """
        weights, shift = self._weights(observations)
        return math.fsum((shift, *map(math.log, self._forward(weights)[1])))

    @_equation("EQ-PROC-HMM-001")
    @_source("REF-BAUM-ETAL-1970", where=None, relation="background")
    def probabilities(self, observations: Sequence[Any]) -> StateProbabilities:
        """Return the probabilities of the states given all readings.

        Equation:
            [EQ-PROC-HMM-001].

        References:
            [EQ-PROC-HMM-001], [REF-BAUM-ETAL-1970].

        """
        weights, shift = self._weights(observations)
        forward, sizes = self._forward(weights)
        size = len(self.start)
        after = [1.0] * size
        states = [tuple(forward[-1])]
        changes: list[list[list[float]]] = [
            [[] for _ in range(size)] for _ in range(size)
        ]
        for time in range(len(weights) - 2, -1, -1):
            later = [
                w * b / sizes[time + 1]
                for w, b in zip(weights[time + 1], after, strict=True)
            ]
            now = forward[time]
            for i, row in enumerate(self.transitions):
                for j in range(size):
                    changes[i][j].append(now[i] * row[j] * later[j])
            after = [sum(map(mul, row, later)) for row in self.transitions]
            states.append(tuple(map(mul, now, after)))
        return StateProbabilities(
            tuple(reversed(states)),
            tuple(tuple(map(math.fsum, row)) for row in changes),
            math.fsum((shift, *map(math.log, sizes))),
        )

    @_equation("EQ-PROC-HMM-002")
    @_source("REF-VITERBI-1967", where=None, relation="background")
    def most_probable(
        self, observations: Sequence[Any]
    ) -> tuple[tuple[int, ...], float]:
        """Return the most probable states and the logarithm of their density.

        The density is that of the states together with the readings.

        Equation:
            [EQ-PROC-HMM-002].

        References:
            [EQ-PROC-HMM-002], [REF-VITERBI-1967].

        """
        if not observations:
            raise ValueError("at least one reading is needed")
        size = range(len(self.start))
        logs = [
            [math.log(v) if v > 0.0 else -math.inf for v in row]
            for row in self.transitions
        ]
        first = self.readings.logs(observations[0])
        best = [
            (math.log(p) if p > 0.0 else -math.inf) + v
            for p, v in zip(self.start, first, strict=True)
        ]
        origins: list[list[int]] = []
        for reading in observations[1:]:
            seen = self.readings.logs(reading)
            origin = []
            for j in size:
                ways = [best[i] + logs[i][j] for i in size]
                origin.append(ways.index(max(ways)))
            best = [best[origin[j]] + logs[origin[j]][j] + seen[j] for j in size]
            origins.append(origin)
        last = max(size, key=best.__getitem__)
        if best[last] == -math.inf:
            raise ValueError("the readings are impossible for the model")
        path = [last]
        for origin in reversed(origins):
            path.append(origin[path[-1]])
        return tuple(reversed(path)), best[last]

    @_equation("EQ-PROC-HMM-001")
    def forecast(self, observations: Sequence[Any], steps: int = 1) -> Vector:
        """Return the probabilities of the states some steps after the last reading.

        References:
            [EQ-PROC-HMM-001].

        """
        weights, _ = self._weights(observations)
        now = self._forward(weights)[0][-1]
        for _ in range(integer_at_least(steps, "steps", 0)):
            now = [sum(map(mul, now, column)) for column in self._columns]
        return tuple(now)

    @_equation("EQ-PROC-HMM-001")
    def sample(
        self, length: int, seed: int | RandomStream | None = None
    ) -> tuple[tuple[int, ...], tuple[Any, ...]]:
        """Return random states with their readings.

        References:
            [EQ-PROC-HMM-001].

        """
        rng = resolve_stream(seed).generator()
        names = range(len(self.start))
        totals = [list(accumulate(row)) for row in self.transitions]
        state = rng.choices(names, self.start)[0]
        states, found = [], []
        for _ in range(integer_at_least(length, "length")):
            states.append(state)
            found.append(self.readings.draw(state, rng))
            state = rng.choices(names, cum_weights=totals[state])[0]
        return tuple(states), tuple(found)

    @_equation("EQ-PROC-HMM-004")
    def entropy_rate(self, length: int) -> tuple[float, float]:
        """Return bounds of the entropy of a new reading, given the endless past.

        Args:
            length: Number of readings in a row that are taken into account. The work
                grows like the number of values to this power.

        Returns:
            Lower and upper bound in nats, for the chain in balance.

        Raises:
            TypeError: If the readings are no table.
            ValueError: If there are more than 300,000 sequences of this length.

        Equation:
            [EQ-PROC-HMM-004].

        References:
            [EQ-PROC-HMM-004]. The upper bound knows the readings before, the lower one
            also the first state.

        """
        if not isinstance(self.readings, TableReadings):
            raise TypeError("bounds of the entropy need readings from a table")
        table = self.readings.table
        count, number = integer_at_least(length, "length", 2), len(table[0])
        if number**count > 300_000:
            raise ValueError("too many sequences; use a smaller length")
        balance = MarkovChain(self.transitions).stationary_distribution()
        size = range(len(self.start))
        # Steps with a reading: probabilities of the next state and of the reading.
        columns = [
            [[self.transitions[i][j] * table[i][value] for i in size] for j in size]
            for value in range(number)
        ]
        # For every sequence one row for every first state.
        words = [[[float(i == j) for j in size] for i in size]]
        uppers, lowers = [0.0], [0.0]
        for _ in range(count):
            words = [
                [[sum(map(mul, row, column)) for column in step] for row in word]
                for word in words
                for step in columns
            ]
            whole, known = [], []
            for word in words:
                parts = [p * sum(row) for p, row in zip(balance, word, strict=True)]
                total = math.fsum(parts)
                if total > 0.0:
                    whole.append(-total * math.log(total))
                # The uncertainty of the first state is the same at every length.
                known += [-q * math.log(q) for q in parts if q > 0.0]
            uppers.append(math.fsum(whole))
            lowers.append(math.fsum(known))
        # Room for the rounding errors of the two differences.
        doubt = 1e-15 * (1.0 + uppers[-1])
        return lowers[-1] - lowers[-2] - doubt, uppers[-1] - uppers[-2] + doubt


@dataclass(frozen=True, slots=True)
class HiddenMarkovFit:
    """A model from readings.

    Attributes:
        model: The model with the highest likelihood of all starts.
        log_likelihood: Logarithm of its likelihood.
        history: This logarithm after every round of the best start.
        starts: The logarithms at the end of all starts. If the highest value appears
            once only, more starts are needed.
        parameters: Number of free parameters.
        criterion: ``-2 log L + parameters * log(readings)``, for comparing numbers of
            states. The smallest one is the best.

    References:
        [EQ-PROC-HMM-003].

    """

    model: HiddenMarkovModel
    log_likelihood: float
    history: Vector
    starts: Vector
    parameters: int
    criterion: float


@_equation("EQ-PROC-HMM-003")
@_source("REF-BAUM-ETAL-1970", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_hidden_markov", operation="stats.processes.hidden_markov_fit"
)
def fit_hidden_markov(
    sequences: Sequence[Sequence[Any]],
    first: HiddenMarkovModel,
    *,
    starts: int = 10,
    rounds: int = 1000,
    tolerance: float = 1e-9,
    seed: int | RandomStream | None = None,
) -> HiddenMarkovFit:
    """Return the model with the highest likelihood that is found from several starts.

    Args:
        sequences: One or several independent sequences of readings.
        first: A first model. It says how many states there are and what kind of
            readings; further starts use random shares of the states.
        starts: Number of starts.
        rounds: Largest number of rounds of every start.
        tolerance: A start ends when a round raises the logarithm by less than this.
        seed: Seed of the random starts.

    Raises:
        ArithmeticError: If the likelihood falls, which would be an error of the code or
            of ``fitted``.
        ValueError: If there are no readings.

    Equation:
        [EQ-PROC-HMM-003].

    References:
        [EQ-PROC-HMM-003], [REF-BAUM-ETAL-1970].

    """
    data = [list(s) for s in sequences]
    if not data or any(not s for s in data):
        raise ValueError("every sequence needs at least one reading")
    positive_real(tolerance, "tolerance")
    size = len(first.start)
    flat = [reading for s in data for reading in s]
    rng = resolve_stream(seed).generator()

    @_equation("EQ-PROC-HMM-003")
    def improved(
        old: HiddenMarkovModel, parts: Sequence[StateProbabilities]
    ) -> HiddenMarkovModel:
        """Return the best model for given probabilities of the states.

        References:
            [EQ-PROC-HMM-003].

        """
        begin = [
            math.fsum(p.states[0][k] for p in parts) / len(parts) for k in range(size)
        ]
        rows = []
        for i in range(size):
            row = [math.fsum(p.changes[i][j] for p in parts) for j in range(size)]
            total = math.fsum(row)
            rows.append([v / total for v in row] if total > 0.0 else old.transitions[i])
        shares = [state for p in parts for state in p.states]
        whole = math.fsum(begin)
        return HiddenMarkovModel(
            [v / whole for v in begin], rows, old.readings.fitted(flat, shares)
        )

    results = []
    for number in range(integer_at_least(starts, "starts")):
        model = first
        if number:
            # Random shares, the same for some readings in a row.
            guess = []
            for s in data:
                rows: list[Vector] = []
                while len(rows) < len(s):
                    raw = [rng.random() ** 8 + 1e-3 for _ in range(size)]
                    whole = sum(raw)
                    rows += [tuple(v / whole for v in raw)] * rng.randint(1, 10)
                rows = rows[: len(s)]
                table = [[1e-3] * size for _ in range(size)]
                for a, b in zip(rows, rows[1:], strict=False):
                    for i in range(size):
                        for j in range(size):
                            table[i][j] += a[i] * b[j]
                guess.append(
                    StateProbabilities(tuple(rows), tuple(map(tuple, table)), 0.0)
                )
            model = improved(first, guess)
        history: list[float] = []
        for _ in range(integer_at_least(rounds, "rounds")):
            parts = [model.probabilities(s) for s in data]
            value = math.fsum(p.log_likelihood for p in parts)
            if history and value < history[-1] - 1e-8 * (1.0 + abs(value)):
                raise ArithmeticError("the likelihood fell during the fit")
            history.append(value)
            if len(history) > 1 and value - history[-2] <= tolerance:
                break
            model = improved(model, parts)
        results.append((history[-1], number, model, history))
    best = max(results, key=lambda r: r[0])
    width = {TableReadings: 0, NormalReadings: 2, PoissonReadings: 1}
    own = width.get(type(first.readings), 0) * size
    if isinstance(first.readings, TableReadings):
        own = size * (len(first.readings.table[0]) - 1)
    free = size * size - 1 + own
    return HiddenMarkovFit(
        best[2],
        best[0],
        tuple(best[3]),
        tuple(r[0] for r in results),
        free,
        free * math.log(len(flat)) - 2.0 * best[0],
    )
