# How Much Can a Link Carry, and How Little Describes a Value?

Before one improves a method, it helps to know how far it can go. How many bits per symbol can a noisy link carry, whatever code
is used? How few bits describe a measured value up to an error that one can live with? And how much of a data set is
pattern and how much is noise? All three questions have an answer in the same unit. This guide shows how to

- compute the capacity of a link with an energy budget, with a proof,
- say how much of it is left for messages of finite length,
- choose the few levels to which a reading can be reduced,
- find the least information that a description with a given error needs,
- let the data choose the bins of a histogram, and
- find out how far back a sequence of symbols remembers.

The tools are in `stats.information`. The decision is recorded in
[ADR-0674](../adr/ADR-0674-limits-of-links-and-descriptions.md), the derivations in the
[derivations](../research/information-and-geometry/derivations.md).

## 1. The capacity of a link with an energy budget

A node sends one of five amplitudes. The noise of the receiver has a standard deviation of 0.6, and the reading falls into one of
eleven bins. A symbol costs the square of its amplitude, and on average the battery allows 2 units:

```python
from uncertis.stats.distributions import Normal
from uncertis.stats.information import channel_capacity

AMPLITUDES = (0, 1, 2, 3, 4)


def readings(amplitude):
    law = Normal(amplitude, 0.6)
    ends = [-0.75 + 0.5 * i for i in range(12)][1:-1]
    levels = [0.0, *(law.cdf(e) for e in ends), 1.0]
    return [b - a for a, b in zip(levels, levels[1:])]


link = [readings(a) for a in AMPLITUDES]
energy = [a * a for a in AMPLITUDES]
free = channel_capacity(link, unit="bits")
tight = channel_capacity(link, costs=energy, budget=2.0, unit="bits")
for name, result in (("without a budget", free), ("with a budget", tight)):
    print(f"{name}: {result.value:.4f} bits, proved to {result.upper - result.lower:.0e}")
    print("  shares of the amplitudes:", [round(p, 3) for p in result.inputs])
print(f"one more unit of energy gives {tight.price:.3f} bits")
```

```text
without a budget: 1.3337 bits, proved to 3e-11
  shares of the amplitudes: [0.337, 0.032, 0.262, 0.032, 0.337]
with a budget: 0.9420 bits, proved to 4e-11
  shares of the amplitudes: [0.577, 0.119, 0.223, 0.045, 0.036]
one more unit of energy gives 0.206 bits
```

The two bounds are computed with outward rounding. They hold for this table of probabilities, however well the solver has worked
([EQ-INFO-CAP-001]). The price tells what a larger battery is worth. Nearly every link uses its strongest symbols
rarely when energy is scarce; how rarely follows from the shares.

## 2. Messages of finite length

The capacity is reached by long codes only. For 200 symbols and one wrong message in a thousand:

```python
for length in (200, 2000):
    size = free.code_size(length, 1e-3)
    print(f"{length} symbols: at least {size.guaranteed / length:.2f}, "
          f"about {size.estimate / length:.2f}, at most {size.limit / length:.2f} bits per symbol")
```

```text
200 symbols: at least 1.14, about 1.18, at most 1.34 bits per symbol
2000 symbols: at least 1.27, about 1.28, at most 1.34 bits per symbol
```

The first number belongs to a code that exists for certain, the last one to no code at all ([EQ-INFO-CAP-002]). The number between
them is the usual approximation and no bound.

## 3. Few levels instead of many

Is the amplitude 0 or 1? To store the bin of a reading takes four bits. Three or four levels are nearly as good if their
limits are chosen well:

```python
from uncertis.stats.information import best_quantizer

joint = [[0.5 * p for p in link[0]], [0.5 * p for p in link[1]]]
for levels in (2, 3, 4):
    found = best_quantizer(joint, levels)
    print(f"{levels} levels keep {found.information / found.full:.1%} of the information")
```

```text
2 levels keep 71.4% of the information
3 levels keep 90.5% of the information
4 levels keep 95.0% of the information
```

The search is complete: no other map of the bins to levels keeps more ([EQ-INFO-CAP-003]).

## 4. The least information for a given error

A temperature is stored for a model that needs it with a mean squared error of 0.25. The sixteen possible values are not equally
frequent. How few bits per value can any code reach?

```python
import math

from uncertis.stats.information import entropy, rate_distortion

values = range(16)
weights = [math.exp(-0.5 * ((v - 6) / 2.5) ** 2) for v in values]
law = [w / sum(weights) for w in weights]
errors = [[(v - 0.5 * r) ** 2 for r in range(31)] for v in values]
found = rate_distortion(law, errors, 0.25, unit="bits")
print(f"exact values: {entropy(law, unit='bits'):.3f} bits")
print(f"mean squared error 0.25: {found.lower:.4f} to {found.upper:.4f} bits")
```

```text
exact values: 3.337 bits
mean squared error 0.25: 2.2746 to 2.2746 bits
```

The lower bound holds for every quantizer and every code ([EQ-INFO-RD-001]). An error can also be forbidden: give it an infinite
size in the table.

## 5. Bins from the data

How many bins should a histogram have? Every choice describes the data with some number of digits, and the bins themselves have to be
described too. The histogram with the shortest description balances both ([EQ-INFO-NML-002]). Its bins have
different widths: narrow where the density changes, wide where nothing happens.

```python
import random

from uncertis.stats.information import shortest_histogram

rng = random.Random(7)
delays = [rng.gauss(2.0, 0.05) if rng.random() < 0.4 else rng.expovariate(0.25)
          for _ in range(1500)]
found = shortest_histogram(delays, limits=(0.0, 40.0), cells=800)
print("edges:", [round(e, 2) for e in found.edges])
print("counts:", list(found.counts))
print(f"shorter than one bin by {found.single - found.length:.0f} nats")
```

```text
edges: [0.0, 1.9, 1.95, 2.05, 2.1, 2.15, 4.6, 6.85, 11.6, 17.2, 25.05, 40.0]
counts: [364, 68, 449, 101, 20, 240, 109, 100, 40, 9, 0]
shorter than one bin by 3458 nats
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/bins-from-the-data-dark.png"><img alt="Density of delays: a histogram with bins of different widths follows a narrow peak and a long tail, while bins of equal width flatten the peak" src="../images/guides/bins-from-the-data.png"></picture>

*The 11 bins from the data are as narrow as 0.05 ms at the peak and reach a density of 3.0 per ms there; the true one is 3.3. With
bins of width 1 the peak has a density of 0.3 only.*

The number of digits is no matter of taste: a difference of 5 nats means that the data are 150 times more likely under the fair code
of one histogram than of the other.

## 6. How far back does a sequence remember?

A pump runs normally (0) or vibrates (1). Does the next state depend on the last one, on the last two, or on more? The answer can
differ from one past to another. `fit_context_trees` takes the mean over all such memories up to a depth and names the most likely
one ([EQ-INFO-CTW-001], [EQ-INFO-CTW-002]):

```python
from uncertis.stats.information import fit_context_trees

rng = random.Random(3)
states = [0, 0]
while len(states) < 3000:
    if states[-1] == 0:
        chance = 0.05
    else:
        chance = 0.4 if states[-2] == 0 else 0.9
    states.append(int(rng.random() < chance))

memory = fit_context_trees(states, 6)
for context in memory.contexts:
    print(f"after {context}: vibrates with {memory.law(context)[1]:.2f}")
print(f"probability of this memory: {memory.posterior:.2f}")
print(f"evidence against independence: {memory.evidence:.0f} nats")
print("next state:", [round(p, 3) for p in memory.next_symbol()])
```

```text
after (0,): vibrates with 0.04
after (1, 0): vibrates with 0.41
after (1, 1): vibrates with 0.89
probability of this memory: 0.52
evidence against independence: 678 nats
next state: [0.112, 0.888]
```

The last state stands first in a context. After a vibration it matters whether there was one before, otherwise nothing more is worth
knowing. The evidence may be read at any time: for independent symbols it exceeds `log(1 / a)` with a probability of at most `a`,
however often one looks ([EQ-INFO-CTW-003]).

## Common pitfalls

- **The table is taken as exact.** The bounds hold for the given probabilities. The error of an estimated table is not in them.
- **A guaranteed size is no code.** It says that a code exists and does not construct one.
- **Long blocks are assumed for the rate.** A single value on its own can need more than the bound says.
- **The number of cells is a choice.** Lengths of histograms can be compared for one grid only.
- **A drift looks like a memory.** If the law changes during a sequence, the tree grows. Test for changes first.
- **One result is not global.** `information_bottleneck` finds a local optimum. Everything else in this guide is global.

## What each word means

| Word | Meaning |
|---|---|
| Capacity | the largest information that one use of a link can carry, over all laws of the inputs |
| Price | how much more information one more unit of the budget gives |
| Rate | the least information about a value that a description with a given error needs |
| Nat, bit | units of information; one nat is 1.44 bits |
| Context | the last symbols of a sequence, the newest one first |

## Reference

- Equations: [EQ-INFO-CAP-001] to [EQ-INFO-CAP-004], [EQ-INFO-RD-001] to [EQ-INFO-RD-004], [EQ-INFO-NML-001] to [EQ-INFO-NML-003],
  [EQ-INFO-CTW-001] to [EQ-INFO-CTW-003] in the [equation registry](../equation-registry.md).
- Sources: [REF-BLAHUT-1972] and [REF-ARIMOTO-1972] for the capacity, [REF-GALLAGER-1965] and [REF-POLYANSKIY-POOR-VERDU-2010] for
  finite length, [REF-KURKOSKI-YAGI-2014] for levels, [REF-CSISZAR-1974] for the rate, [REF-RISSANEN-1996],
  [REF-KONTKANEN-MYLLYMAKI-2007] and [REF-KONTKANEN-MYLLYMAKI-2007B] for description lengths,
  [REF-WILLEMS-SHTARKOV-TJALKENS-1995] and [REF-KONTOYIANNIS-ETAL-2022] for context trees.
- Related guides: [information theory](information-theory.md) for entropies and divergences,
  [shared information](shared-information.md) for several variables.
