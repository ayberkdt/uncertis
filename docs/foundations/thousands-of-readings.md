# How Do You Make a Map From Thousands of Readings?

A Gaussian process turns readings at scattered points into a map that knows where it is uncertain. The exact method works with a table that has one row and one column for every reading, and its work grows with the third power of their number. A few hundred readings are fine, a few thousand are not. This guide shows the way out: predict every reading from
its neighbours and not from all others. You will see

- how a map is made from a thousand readings along the tracks of a satellite,
- what the neighbours leave out, and how to measure it,
- how questions about the whole map are answered, and
- when this is the wrong tool.

The tools are in `uq.surrogates`. The decision is recorded in [ADR-0692](../adr/ADR-0692-large-gaussian-processes.md), the derivation in the [derivations](../research/information-and-geometry/derivations.md).

## 1. A map of three craters

The landscape is made up, so the truth is known. A laser altimeter crosses it on 24 tracks and measures heights with an error of 20 m:

```python
import math
from random import Random

from uncertis.uq.surrogates import fit_neighbour_process

def height(x, y):
    total = 3 * (x - 50) + 60 * math.sin(x / 9) * math.cos(y / 11)
    for a, b, size, depth in ((45, 55, 22, 900), (78, 25, 11, 500), (20, 18, 8, 350)):
        r = math.dist((x, y), (a, b)) / size
        total -= depth * math.exp(-((r / 0.75) ** 4))
        total += 0.45 * depth * math.exp(-(((r - 1) / 0.22) ** 2))
    return total

rng, places = Random(1), []
for track in range(24):
    start, end = rng.uniform(-10, 110), rng.uniform(-10, 110)
    points = [(start + (end - start) * k / 49, 100 * k / 49) for k in range(50)]
    places += [p for p in points if 0 <= p[0] <= 100]
readings = [height(*p) + rng.gauss(0, 20) for p in places]

terrain = fit_neighbour_process(places, readings)
print(f"{len(places)} readings, lengths {terrain.lengths[0]:.1f} km and {terrain.lengths[1]:.1f} km")
print(f"error of a reading: {math.sqrt(terrain.noise):.1f} m")
for place in ((45, 55), (97, 60)):
    value, variance = terrain.predict_with_variance(place)
    print(f"at {place}: {value:.0f} m, give or take {math.sqrt(variance):.0f} m; the truth is {height(*place):.0f} m")
```

```text
1082 readings, lengths 9.1 km and 8.1 km
error of a reading: 19.6 m
at (45, 55): -903 m, give or take 18 m; the truth is -931 m
at (97, 60): 86 m, give or take 79 m; the truth is 101 m
```

The lengths say over which distance heights are alike. They and the noise were found from the readings alone ([EQ-SUR-NEAR-003]). Between the tracks the map becomes uncertain, and it says so.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/three-craters-dark.png"><img alt="Map of three craters from readings along straight tracks: heights as filled contours, and dashed lines around the gaps between the tracks where the error is large" src="../images/guides/three-craters.png"></picture>

*Heights from 1082 readings. The dots are the readings. Within the dashed lines the standard deviation is above 60 m.*

## 2. What do the neighbours leave out?

The points are put into an order from coarse to fine: every point is the one farthest from all before it. Then each reading is predicted from 30 points that come before it ([EQ-SUR-NEAR-001]). The product of these small predictions is a proper law of all readings, close to the exact one.

Close is not a proof. But the effect of more neighbours can be measured, because the parameters stay the same:

```python
for count in (10, 30, 60, 120):
    change = terrain.with_neighbours(count).log_likelihood - terrain.log_likelihood
    print(f"{count:3d} neighbours: logarithm of the likelihood {change:+.1f}")
```

```text
 10 neighbours: logarithm of the likelihood -40.7
 30 neighbours: logarithm of the likelihood +0.0
 60 neighbours: logarithm of the likelihood +2.2
120 neighbours: logarithm of the likelihood +2.7
```

From 60 on nothing changes any more. So 30 neighbours lose about two units for all readings together, and ten lose far more.

Three quarters of the neighbours are the nearest points. The last quarter comes from the first tenth of the order, which lies wider. This matters when readings have noise: thirty readings in one spot say little about the slope of the land ([EQ-SUR-NEAR-002]). For a prediction 120 neighbours are used, because it is made only once.

## 3. How high is the rim?

A map answers questions about single points. The highest point of a rim is a question about many points at once, and the highest point of the map is not the answer:

```python
rim = [(45 + 22 * math.cos(math.tau * k / 90), 55 + 22 * math.sin(math.tau * k / 90)) for k in range(90)]
on_the_map = max(terrain.predict(p) for p in rim)
tops = sorted(max(heights) for heights in terrain.sample(rim, draws=400, seed=1))
print(f"highest point of the map: {on_the_map:.0f} m, of the truth: {max(height(*p) for p in rim):.0f} m")
print(f"highest point of 400 random landscapes: {tops[200]:.0f} m, 90 % between {tops[20]:.0f} m and {tops[380]:.0f} m")
```

```text
highest point of the map: 454 m, of the truth: 456 m
highest point of 400 random landscapes: 461 m, 90 % between 443 m and 483 m
```

Every random landscape agrees with the readings and with the law of the heights ([EQ-SUR-NEAR-004]). Its highest point lies where it happens to be high, so it is higher than that of the smooth map. The same landscapes answer other questions of this kind: the volume of the crater, or the steepest slope on a way through it.

## 4. When is it the wrong tool?

- **A few hundred readings.** Take [`fit_gaussian_process`](surrogate-models.md), which is exact.
- **Very smooth functions.** With the kernel `squared_exponential` all points matter, also the far ones. With noise the expected error of predictions was 21 % above the exact one, and with `matern52` 2 %.
- **Many inputs.** With ten inputs nothing is near. Polynomials in few of them do better.
- **Jumps.** One length for the whole map cannot describe a plain with a cliff.

## Common pitfalls

- **Lengths without a unit.** They have the units of the coordinates, each its own.
- **The error of a new reading.** `predict_with_variance` gives the variance of the height. A new reading has `noise` in addition.
- **Repeated points without noise.** With `noise=0` two readings at one place contradict each other or say the same twice. An error is raised.
- **Far from all readings.** There the map returns to its trend. A slope of the land as `trend=lambda p: (1, p[0], p[1])` changes what this means.
- **Uncertain lengths.** The variances do not contain the uncertainty of the lengths. With a thousand readings this is small, with fifty it is not.

## What it costs

| Task | Time |
|---|---|
| Fit with 1,082 readings | 4 s |
| Fit with 5,000 readings | 20 s |
| One prediction with its variance | 6 ms |
| 400 random functions at 90 points | 1 s |

All times are for pure Python on one core. The exact method with NumPy took 48 s for 800 readings.

## What each word means

| Word | Meaning |
|---|---|
| Gaussian process | a law of functions; any few values have a normal law together |
| kernel | how alike two values are, by their distance |
| length | distance over which values are alike |
| noise | error of a single reading |
| trend | what the map returns to far from all readings |
| likelihood | density of the readings under the law |

## Reference

- API: [`uncertis.uq.surrogates`](../api-reference.md)
- Equations: [EQ-SUR-NEAR-001] to [EQ-SUR-NEAR-004] in the [equation registry](../equation-registry.md)
- Sources: [REF-VECCHIA-1988] for the idea, [REF-STEIN-CHI-WELTY-2004] for wider neighbours, [REF-DATTA-ETAL-2016] for the law of functions, [REF-GUINNESS-2018] for the order, [REF-GUINNESS-2021] for the fit
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [surrogate models](surrogate-models.md), [maps on curved surfaces](triangle-surfaces.md)
