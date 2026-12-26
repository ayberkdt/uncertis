# What Do Several Readings Say Together?

Two sensors can tell the same thing twice, or each a part, or nothing until both are read together. A correlation cannot tell
these cases apart. This guide shows how to

- split the information of two sources about a target into shared, unique and joint parts,
- find out from samples whether two quantities still know about each other when a third one is known,
- see in which direction information flows between two series,
- say how many observations a decision needs at least, whatever test is used, and
- change a model as little as possible so that it agrees with new facts.

The tools are in `stats.information`. The decision is recorded in
[ADR-0675](../adr/ADR-0675-information-of-several-variables.md), the derivations in the
[derivations](../research/information-and-geometry/derivations.md).

## 1. Shared, unique and joint information

A valve can be stuck. Three alarms exist: `A` reads the position, `B` reads the position with another device, and `C` compares the
flow with the command. The command itself is known. Which two sources belong together?

```python
import itertools

from uncertis.stats.information import information_parts


def law(first, second):
    table = {}
    for stuck, command in itertools.product((0, 1), repeat=2):
        weight = (0.1 if stuck else 0.9) * 0.5
        flow = command ^ stuck  # A stuck valve does the opposite of the command.
        for wrong_a, wrong_b in itertools.product((0, 1), repeat=2):
            chance = (0.05 if wrong_a else 0.95) * (0.10 if wrong_b else 0.90)
            readings = {"A": stuck ^ wrong_a, "B": stuck ^ wrong_b,
                        "flow": flow, "command": command}
            key = (stuck, readings[first], readings[second])
            table[key] = table.get(key, 0.0) + weight * chance
    return table


for pair in (("A", "B"), ("A", "flow"), ("flow", "command")):
    parts = information_parts(law(*pair), unit="bits")
    print(f"{pair[0]:>4} and {pair[1]:<7}: shared {parts.shared:.3f}, "
          f"only first {parts.first:.3f}, only second {parts.second:.3f}, joint {parts.joint:.3f}")
```

```text
   A and B      : shared 0.211, only first 0.087, only second 0.000, joint 0.079
   A and flow   : shared 0.000, only first 0.298, only second 0.000, joint 0.000
flow and command: shared 0.000, only first 0.000, only second 0.000, joint 0.469
```

`A` and `B` mostly repeat each other. Flow and command are useless alone and perfect together. The split is the solution of a
convex problem; `parts.error` is the proved distance from the exact values ([EQ-INFO-MULTI-002]). For many variables
`finite_information(...).balance()` says whether repetition or joint information prevails.

## 2. Is there something left when a third quantity is known?

Two temperatures rise together. Is that the sun, or does one part heat the other? Take the sun as known and ask what is left:

```python
import random

from uncertis.stats.information import conditional_independence_test

rng = random.Random(5)
sun = [rng.gauss(0, 1) for _ in range(250)]
panel = [s + rng.gauss(0, 0.4) for s in sun]
battery = [s**2 / 2 + rng.gauss(0, 0.4) for s in sun]
radio = [0.7 * b + 0.3 * s + rng.gauss(0, 0.3) for s, b in zip(sun, battery)]
for name, part in (("panel", panel), ("radio", radio)):
    plain = conditional_independence_test(battery, part, permutations=99, seed=1)
    known = conditional_independence_test(battery, part, sun, permutations=99, seed=1)
    print(f"battery and {name}: {plain.information:.2f} nats (p {plain.p_value:.2f}), "
          f"with the sun known {known.information:.2f} (p {known.p_value:.2f})")
```

```text
battery and panel: 0.28 nats (p 0.01), with the sun known -0.03 (p 0.86)
battery and radio: 0.53 nats (p 0.01), with the sun known 0.30 (p 0.01)
```

The panel says nothing about the battery that the sun does not say. The radio does. No model of the relation was needed, and the
bent relation to the sun does no harm ([EQ-INFO-SAMPLE-001], [EQ-INFO-SAMPLE-003]).

## 3. The direction of influence

For series the condition is their own past. What the past of the other one adds is called transfer entropy ([EQ-INFO-SAMPLE-002]):

```python
from uncertis.stats.information import transfer_entropy

rng = random.Random(8)
pressure, flow = [0.0], [0.0]
for _ in range(400):
    flow.append(0.5 * flow[-1] + 0.8 * pressure[-1] + rng.gauss(0, 1))
    pressure.append(0.6 * pressure[-1] + rng.gauss(0, 1))
for name, a, b in (("pressure to flow", pressure, flow), ("flow to pressure", flow, pressure)):
    result = transfer_entropy(a, b, permutations=99, seed=2)
    print(f"{name}: {result.information:+.3f} nats, p {result.p_value:.2f}")
```

```text
pressure to flow: +0.310 nats, p 0.01
flow to pressure: -0.018 nats, p 0.85
```

This is a statement about prediction. A hidden quantity that drives both series would look like an influence.

## 4. How many observations are needed at least?

A part fails in 2 % of all cases, and a new supplier promises 1 %. How many parts must be tested to tell the two apart with an error
of 5 %?

```python
from uncertis.stats.information import (
    bhattacharyya_coefficient, chernoff_information, observations_needed)

old, new = [0.02, 0.98], [0.01, 0.99]
affinity = bhattacharyya_coefficient(old, new)
need, enough = observations_needed(affinity, 0.05, chernoff=chernoff_information(old, new))
print(f"at least {need}, and {enough} are enough")
```

```text
at least 954, and 2636 are enough
```

With fewer than the first number no test reaches the error, however clever it is ([EQ-INFO-LIMIT-001]).

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/error-of-the-best-test-dark.png"><img alt="Error of the best test against the number of tested parts: the exact curve falls between a lower and an upper bound" src="../images/guides/error-of-the-best-test.png"></picture>

*No test lies below the band, and the best one lies in it. An error of 5 % needs at least 954 parts. The best test has it after
1,546 parts, and the simple upper bound promises it after 2,636.*

The same idea bounds estimates. A clock stops at an unknown time after the last reading that still worked; the density of the
readings jumps there, so the formula of Cramér and Rao does not apply. Two laws that the data can hardly tell apart give a bound all
the same ([EQ-INFO-LIMIT-003]):

```python
from uncertis.stats.information import two_point_bound

for n in (10, 100):
    bound = two_point_bound(lambda h: (1.0 + h) ** -0.5, n, largest=1.0)
    print(f"{n} readings: the error is at least {bound.error:.4f} of the duration")
```

```text
10 readings: the error is at least 0.0410 of the duration
100 readings: the error is at least 0.0037 of the duration
```

It falls like `1 / n` and not like `1 / sqrt(n)`.

## 5. The smallest change that agrees with new facts

A table of 1,000 cars counts by age and by kind of failure. Then the true shares of the ages in the fleet become known. The table
that agrees with them and is nearest to the old one keeps all ratios inside of the rows ([EQ-INFO-PROJECT-002]):

```python
from uncertis.stats.information import fit_margins, information_projection

counts = {("young", "brake"): 60, ("young", "engine"): 140,
          ("old", "brake"): 300, ("old", "engine"): 500}
table = {key: n / 1000 for key, n in counts.items()}
fitted = fit_margins(table, {(0,): {("young",): 0.45, ("old",): 0.55}})
print({key: round(p, 3) for key, p in fitted.table.items()}, fitted.converged)

# A model of a wear state 0 to 4, and a measured mean of 1.5.
model = [0.4, 0.3, 0.15, 0.1, 0.05]
nearest = information_projection(model, [[0, 1, 2, 3, 4]], [1.5])
print([round(p, 3) for p in nearest.law], f"divergence {nearest.divergence:.4f}")
impossible = information_projection(model, [[0, 1, 2, 3, 4]], [4.2])
print("mean 4.2 possible:", impossible.possible)
```

```text
{('young', 'brake'): 0.135, ('young', 'engine'): 0.315, ('old', 'brake'): 0.206, ('old', 'engine'): 0.344} True
[0.288, 0.278, 0.18, 0.155, 0.1] divergence 0.0528
mean 4.2 possible: False
```

If no law fulfils the conditions, the result says so and carries the proof ([EQ-INFO-PROJECT-003]).

## Common pitfalls

- **Shared information has more than one definition.** The parts of section 1 belong to one of them. Others give other numbers for
  the same law.
- **Information is no cause.** A hidden quantity that drives both sides leaves information behind, in every section of this guide.
- **Many conditions hide everything.** With more than three or four conditions a few hundred points lie far apart, and the
  estimate falls towards zero. A small value is no proof of independence.
- **Ties are refused.** The estimates need continuous readings. Rounded readings have points that coincide.
- **The test with a condition is approximate.** Without a condition it is exact.
- **A lower bound is no promise.** There may be no test and no estimator that reaches it.
- **Conditions from few data are not exact.** Do not force a law to fulfil them exactly.

## What it costs

| Task | Time |
|---|---|
| Parts of the information for a table with 4 states each | 20 ms |
| Test with 250 points, a condition and 99 exchanges | 1 s |
| The same with 1,000 points | 20 s |
| Table with 64 entries and three margins | 2 ms |

All times are for pure Python on one core.

## Reference

- Equations: [EQ-INFO-MULTI-001] to [EQ-INFO-MULTI-003], [EQ-INFO-SAMPLE-001] to [EQ-INFO-SAMPLE-004], [EQ-INFO-LIMIT-001] to
  [EQ-INFO-LIMIT-004], [EQ-INFO-PROJECT-001] to [EQ-INFO-PROJECT-003] in the [equation registry](../equation-registry.md).
- Sources: [REF-BERTSCHINGER-ETAL-2014] and [REF-ROSAS-ETAL-2019] for shared and joint information, [REF-FRENZEL-POMPE-2007],
  [REF-SCHREIBER-2000] and [REF-RUNGE-2017] for samples and series, [REF-CHERNOFF-1952], [REF-TSYBAKOV-2009] and
  [REF-GILL-LEVIT-1995] for limits, [REF-CSISZAR-1975] for nearest laws.
- Related guides: [information theory](information-theory.md), [limits of links and descriptions](information-limits.md),
  [geometric programs](geometric-programs.md), whose solver finds the parts of section 1.
