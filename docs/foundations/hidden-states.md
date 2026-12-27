# What State Is a Machine In if You Can Only Listen to It?

Nobody opens a pump every day to look at its bearing. One puts a sensor on the housing and reads a number that is a little higher when the bearing is worn, on most days. The state is hidden, and the readings are uncertain. Still they come in a sequence, and a worn bearing does not become new overnight. This guide
shows how much can be said with this knowledge:

- in which state the machine is today,
- when it changed,
- where the model comes from if nobody knows it, and
- how much a new reading says after all the others.

The tools are in `stats.processes`. The decision is recorded in [ADR-0691](../adr/ADR-0691-hidden-markov-chains.md), the derivation in the [derivations](../research/information-and-geometry/derivations.md).

## 1. Is the pump worn?

Three states: healthy, worn, failing. On a day a healthy pump becomes worn with a probability of 3 %, and a worn one begins to fail with 5 %. The vibration has a mean and a scatter in every state:

```python
from uncertis.stats.processes import HiddenMarkovModel, NormalReadings

pump = HiddenMarkovModel(
    start=(1.0, 0.0, 0.0),
    transitions=((0.97, 0.03, 0.0), (0.0, 0.95, 0.05), (0.0, 0.0, 1.0)),
    readings=NormalReadings(means=(1.0, 1.6, 2.8), deviations=(0.4, 0.5, 0.8)),
)
days = [1.1, 0.7, 1.3, 0.9, 1.5, 0.6, 1.2, 2.1, 1.0, 1.4, 0.8, 1.7, 1.9, 1.2, 2.2, 1.6, 1.4, 2.0, 1.8, 2.4]

def show(label, chances):
    print(f"{label}: healthy {chances[0]:.0%}, worn {chances[1]:.0%}, failing {chances[2]:.0%}")

show("day  8, known on day  8", pump.probabilities(days[:8]).states[-1])
show("day  8, known on day 20", pump.probabilities(days).states[7])
show("day 20                 ", pump.probabilities(days).states[-1])
show("in ten days            ", pump.forecast(days, 10))
```

```text
day  8, known on day  8: healthy 42%, worn 57%, failing 1%
day  8, known on day 20: healthy 30%, worn 70%, failing 0%
day 20                 : healthy 0%, worn 86%, failing 14%
in ten days            : healthy 0%, worn 52%, failing 48%
```

The reading 2.1 of day 8 is high for a healthy pump. An alarm at 2.0 would have gone off, and it would have been silent again on the next day. The model weighs the reading against the others: on the evening of day 8 it is a little more likely than not that the pump is worn, and twelve days later it is likely that it was.

Every number is an exact sum over all sequences of states. There are three to the power of twenty of them here, and the sums take a step per reading, because the past acts on the future only through the state of today ([EQ-PROC-HMM-001]).

## 2. When did it change?

The most probable sequence of states is a different question ([EQ-PROC-HMM-002]):

```python
states, _ = pump.most_probable(days)
print("states:", "".join("HWF"[s] for s in states))
print("worn since day", states.index(1) + 1)
```

```text
states: HHHHHHHWWWWWWWWWWWWW
worn since day 8
```

This sequence never contains an impossible step. Taking the most probable state of every single day can do that, for instance from failing back to healthy.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/a-pump-that-wears-dark.png"><img alt="Probability that a simulated pump is no longer healthy over sixty days: what was known on each day rises late, and what is known afterwards rises closer to the true day of the change" src="../images/guides/a-pump-that-wears.png"></picture>

*A simulated pump that is worn from day 21 on. With the readings of each day the probability passes 90 % on day 30. With all readings the change is dated to day 26.*

An alarm needs time to be sure, and later readings help to find the date. If an alarm must not wait, take a lower probability, and pay with more false alarms.

## 3. Where does the model come from?

Six pumps of the same kind were recorded for eighty days, and nobody wrote down their states. The model with the highest likelihood is found in rounds that alternate between the probabilities of the states and the numbers of the model ([EQ-PROC-HMM-003]):

```python
from uncertis.stats.processes import fit_hidden_markov

records = [pump.sample(80, seed=100 + k)[1] for k in range(6)]

def guess(size):
    equal = (1 / size,) * size
    shape = NormalReadings(tuple(1.0 + k for k in range(size)), (1.0,) * size, smallest=0.05)
    return HiddenMarkovModel(equal, (equal,) * size, shape)

for size in (2, 3, 4):
    fit = fit_hidden_markov(records, guess(size), starts=6, tolerance=1e-3, seed=1)
    means = ", ".join(f"{m:.2f}" for m in sorted(fit.model.readings.means))
    print(f"{size} states: criterion {fit.criterion:.0f}, means {means}")
    if size == 3:
        print("   logarithm of the likelihood after each start:", *(f"{v:.1f}" for v in fit.starts))
```

```text
2 states: criterion 990, means 1.29, 2.88
3 states: criterion 921, means 1.01, 1.62, 2.89
   logarithm of the likelihood after each start: -417.5 -417.5 -417.5 -417.5 -471.3 -417.5
4 states: criterion 967, means 1.01, 1.52, 1.63, 2.89
```

Three states have the lowest criterion, and their means are close to the true ones, 1.0, 1.6 and 2.8. The line below shows why one start is not enough: one of six ended on a lower top. If the best value appears only once in `fit.starts`, take more starts.

A round never lowers the likelihood. If it does, the code raises an error, because then the readings that a user has written are wrong.

`smallest` is not a detail. Without a smallest deviation a state can settle on a single reading with a deviation of zero, and the likelihood becomes infinite.

## 4. How much does a new reading say?

A radio link flips 0.1 % of its bits when it is clear and 25 % when it fades. Fading begins with a probability of 2 % per bit and ends with 10 %. The flips are the readings, and the state of the link is hidden:

```python
import math

from uncertis.stats.processes import TableReadings

link = HiddenMarkovModel(
    start=(1.0, 0.0),
    transitions=((0.98, 0.02), (0.10, 0.90)),
    readings=TableReadings(((0.999, 0.001), (0.75, 0.25))),
)
share = (0.10 * 0.001 + 0.02 * 0.25) / 0.12
alone = -(share * math.log2(share) + (1 - share) * math.log2(1 - share))
print(f"{share:.2%} of the bits are flipped; without a pattern the link could carry {1 - alone:.4f}")
for length in (2, 4, 8, 12):
    low, high = (h / math.log(2) for h in link.entropy_rate(length))
    print(f"{length:2d} flips in a row: between {1 - high:.4f} and {1 - low:.4f}")
```

```text
4.25% of the bits are flipped; without a pattern the link could carry 0.7464
 2 flips in a row: between 0.7600 and 0.8278
 4 flips in a row: between 0.7759 and 0.8025
 8 flips in a row: between 0.7849 and 0.7880
12 flips in a row: between 0.7858 and 0.7860
```

The entropy of a new reading, given the endless past, lies between two numbers that approach each other ([EQ-PROC-HMM-004]). The upper one knows a number of readings, the lower one also knows the state before them. For a link that adds flips, one minus this entropy is the number of bits that can be sent
with each bit. Errors in bursts carry less surprise than the same number of scattered ones, so a code that knows about bursts can carry 5 % more. Mixing the order of the bits, as many systems do, gives this advantage away.

## Common pitfalls

- **Names of the states.** A fit numbers the states as it likes. Sort them by a mean before you compare two fits.
- **Then and now.** `probabilities` uses all readings. For an alarm use only those until the day in question.
- **Durations.** The time in a state has a geometric law here, so the shortest stay is always the most probable one. If a state lasts a typical time, the model is wrong in this point.
- **Zero stays zero.** A change with the probability zero in the first model is impossible in the fitted one as well.
- **The criterion.** It is a rule for long sequences and well separated states, not a test.

## What it costs

| Task | Time |
|---|---|
| Probabilities for 1,000 readings, 3 states | 4 ms |
| Most probable sequence for 1,000 readings | 1.3 ms |
| Fit of 3 states to 480 readings, 6 starts | 0.6 s |
| Bounds of the entropy, 2 values, 12 readings in a row | 12 ms |

All times are for pure Python on one core. The last one grows exponentially with the number of readings in a row.

## What each word means

| Word | Meaning |
|---|---|
| hidden state | what the machine is in, seen only through readings |
| transition | probability of a state on the next day, given the one of today |
| forecast | probabilities of the states some steps ahead |
| likelihood | density of all readings under a model |
| criterion | minus two times the logarithm of the likelihood, plus a price for every number of the model |
| entropy rate | mean surprise of a new reading after all the others |

## Reference

- API: [`uncertis.stats.processes`](../api-reference.md)
- Equations: [EQ-PROC-HMM-001] to [EQ-PROC-HMM-004] in the [equation registry](../equation-registry.md)
- Sources: [REF-BAUM-ETAL-1970] for the sums and the fit, [REF-VITERBI-1967] for the most probable sequence, [REF-RABINER-1989] as an introduction
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [stochastic processes](stochastic-processes-and-random-fields.md), [limits of links and descriptions](information-limits.md)
