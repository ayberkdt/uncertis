# How Long Will a Part Live Under Repeated Loads?

A bracket that carries 300 MPa with ease on the test bench breaks after some hundred thousand flights at 200 MPa. Repeated loads open and close every small flaw until one of them is a crack. This guide follows a part through the four questions
that decide about its life:

- which cycles are in an irregular load,
- how many of them the part survives, and what tests say about that,
- how fast a crack grows that is there from the begin, and
- how often one has to look for it.

The tools are in `engineering.fatigue`. The decision is recorded in [ADR-0688](../adr/ADR-0688-fatigue-and-cracks.md), the derivations in the
[derivations](../research/information-and-geometry/derivations.md).

## 1. Which cycles are in this load?

One flight in a few numbers, the stress in MPa at a point of a wing: taxiing, gusts, a manoeuvre, landing:

```python
from uncertis.engineering.fatigue import count_cycles

flight = [0, -20, -5, -25, 60, 95, 70, 110, 55, 90, 80, 150, 60, 85, 65, 100, -30, 10, -20, 0]
found = count_cycles(flight, rest="repeat")
for cycle in sorted(found.cycles, key=lambda c: -c.range):
    print(f"{cycle.low:6.0f} to {cycle.high:4.0f}: range {cycle.range:4.0f}, mean {cycle.mean:6.1f}")
```

```text
   -30 to  150: range  180, mean   60.0
    55 to  110: range   55, mean   82.5
    60 to  100: range   40, mean   80.0
   -25 to   10: range   35, mean   -7.5
    70 to   95: range   25, mean   82.5
    65 to   85: range   20, mean   75.0
   -20 to    0: range   20, mean  -10.0
   -20 to   -5: range   15, mean  -12.5
    80 to   90: range   10, mean   85.0
```

A small up and down on the way to a higher load is a cycle of its own, and the way to the higher load goes on as if nothing had happened ([EQ-FATIGUE-CYCLE-001]). So loops come out from the inside. The largest one joins the lowest and the highest load of the
flight. It is closed only because the next flight follows, and this is what `rest="repeat"` says.

## 2. A life curve from tests

Nine tests with the mean load zero were run until failure, three were stopped at two million cycles:

```python
from uncertis.engineering.fatigue import equivalent_range, fit_life_curve

ranges = [420, 420, 420, 340, 340, 340, 280, 280, 280, 240, 240, 240]
lives = [6.1e4, 1.1e5, 8.3e4, 3.0e5, 1.9e5, 4.4e5, 9.2e5, 2.0e6, 1.3e6, 2.0e6, 1.7e6, 2.0e6]
stopped = [life == 2.0e6 for life in lives]
fit = fit_life_curve(ranges, lives, stopped)
wrong = fit_life_curve(ranges, lives)
print(f"slope {fit.curve.slope:.2f}, scatter of the logarithm {fit.curve.scatter:.2f}")
print(f"median life at 240 MPa: {fit.curve.life(240):.2e}, "
      f"with the stops taken for failures {wrong.curve.life(240):.2e}")
print(f"life that 95 % of the parts reach at 240 MPa: {fit.curve.life(240, 0.95):.2e}, "
      f"with 95 % confidence {fit.design(240):.2e}")
```

```text
slope 6.44, scatter of the logarithm 0.38
median life at 240 MPa: 3.04e+06, with the stops taken for failures 2.38e+06
life that 95 % of the parts reach at 240 MPa: 1.63e+06, with 95 % confidence 6.63e+05
```

A stopped test says "longer than this", and the likelihood takes it at its word ([EQ-FATIGUE-LIFE-005]). The last line shows the price of twelve tests: the life that can be promised is far below the one in the middle.

Now the flight. Its cycles have a mean load, which shortens the life; the rule of Goodman with a strength of 550 MPa turns them into cycles around zero:

```python
flights = 1 / fit.curve.damage(found.cycles, share=0.95, equivalent=lambda c: equivalent_range(c, "goodman", 550))
plain = 1 / fit.curve.damage(found.cycles, share=0.95)
print(f"{flights:.2e} flights, without the mean load {plain:.2e}")
```

```text
4.92e+06 flights, without the mean load 1.04e+07
```

Shares of life add up ([EQ-FATIGUE-LIFE-002]). This rule is old, simple, and wrong by a factor of two or three now and then, because it ignores the order of the loads. That is why the result is divided by a factor in practice.

## 3. A crack that is there from the begin

The other view assumes the worst: there is a crack at an edge, 0.5 mm deep. Its growth depends on the stress intensity ([EQ-FATIGUE-GROWTH-001]). Sizes are in metres and stresses in MPa here, and the coefficient belongs to these units:

```python
from uncertis.engineering.fatigue import Crack, GrowthLaw, LoadCycle
from uncertis.numerics import derivative

law = GrowthLaw.with_closure(2e-11, 2.9, threshold=2.0, toughness=36.0)
edge = Crack(law, lambda a: 1.12)
limit = edge.critical(150.0, 36.0, 0.05)
life = edge.life(0.0005, limit, found.cycles)
print(f"breaks at {1000 * limit:.1f} mm, after {life:.0f} flights")
print(f"at half of this size {edge.life(0.0005, 0.5 * limit, found.cycles) / life:.0%} of the life are over")
for first in (0.0003, 0.001):
    print(f"begin with {1000 * first:.1f} mm: {edge.life(first, limit, found.cycles):.0f} flights")
slope = derivative(lambda s: edge.life(0.0005, limit, found.cycles, scale=s), 1.0)
print(f"one percent more stress costs {-0.01 * slope / life:.1%} of the life")
```

```text
breaks at 14.6 mm, after 321720 flights
at half of this size 95% of the life are over
begin with 0.3 mm: 470380 flights
begin with 1.0 mm: 186524 flights
one percent more stress costs 3.5% of the life
```

The life is an integral over the size, because every flight adds a little ([EQ-FATIGUE-GROWTH-002]). Nearly all of it is spent while the crack is small, so the size at the begin matters and the size at the end does not.

## 4. How often must one look?

Nobody knows the size at the begin. An inspection finds large cracks and misses small ones. The risk between inspections combines both ([EQ-FATIGUE-INSPECT-001]):

```python
import math

from uncertis.engineering.fatigue import DetectionCurve, inspection_risk
from uncertis.stats.distributions import LogNormal

begin = LogNormal(math.log(0.0002), 0.5)
finder = DetectionCurve(median=0.002, width=0.4, ceiling=0.98)
for plan in ((), (200_000,), (200_000, 300_000)):
    risk = inspection_risk(edge, found.cycles, begin.quantile, limit, finder, plan, 400_000, scatter=0.25)
    print(f"{len(plan)} inspections: failure {risk.total:.1%}, crack found {sum(risk.found):.1%}")
```

```text
0 inspections: failure 15.1%, crack found 0.0%
1 inspections: failure 11.6%, crack found 3.7%
2 inspections: failure 4.7%, crack found 12.6%
```

The size at the begin has the median 0.2 mm, cracks of 2 mm are found in half of all inspections, and the factor of the growth differs from part to part by 25 %. One look in the middle of the service hardly helps: most cracks are still too small to be seen,
and they have enough time left to grow. The second look comes when the cracks are visible and not yet dangerous.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/looking-for-cracks-dark.png"><img alt="Probability of a failure against the number of inspections on a logarithmic scale: with a method that finds small cracks it falls much faster than with the naked eye" src="../images/guides/looking-for-cracks.png"></picture>

*Failures within 400 000 flights. Without an inspection it is 15 % of the parts. Five looks with a device that finds a crack of 2 mm in half of all cases leave 0.74 %; five looks with the eye, which needs 6 mm for that, leave 8 %.*

Probabilities are computed and not simulated. A risk of 1e-7 takes no longer than one of 10 %.

## Common pitfalls

- **Units.** A coefficient for MPa and millimetres is wrong by orders of magnitude for metres.
- **The middle of the scatter.** Half of the parts fail before the median life. Use `share` and `design`.
- **Too few samples per wave.** The highs between two samples are lost, and with them most of the damage.
- **Beyond the tests.** The line of the life curve is a guess outside of the tested loads.
- **Independent inspections.** Two looks with the same method at a crack in an awkward place are not independent. The real risk is larger than the computed one.
- **Resting cracks.** Below the threshold the laws say that nothing grows. Very small cracks and changing loads do not know this.

## What it costs

| Task | Time |
|---|---|
| Cycles in 100,000 readings | 60 ms |
| Life curve from twelve tests, with a design value | 3 ms |
| Life of a crack under a block of nine cycles | 20 ms |
| Risk with two inspections, a law with closure and nine cycles | 0.8 s |

All times are for pure Python on one core.

## What each word means

| Word | Meaning |
|---|---|
| cycle | a load that goes from a low to a high and back |
| damage | sum of the shares of life that the cycles use |
| stopped test | a test that ended before the part failed |
| stress intensity | size of the stress near the tip of a crack |
| closure | the faces of a crack touch each other during a part of the cycle |
| threshold | range of the stress intensity below which a crack rests |

## Reference

- API: [`uncertis.engineering.fatigue`](../api-reference.md)
- Equations: [EQ-FATIGUE-CYCLE-001], [EQ-FATIGUE-LIFE-001] to [EQ-FATIGUE-LIFE-005], [EQ-FATIGUE-GROWTH-001], [EQ-FATIGUE-GROWTH-002], [EQ-FATIGUE-INSPECT-001] in the [equation registry](../equation-registry.md)
- Sources: [REF-DOWNING-SOCIE-1982] for counting, [REF-MINER-1945] for the sum, [REF-PARIS-ERDOGAN-1963], [REF-FORMAN-KEARNEY-ENGLE-1967] and [REF-NEWMAN-1984] for growth
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [advanced reliability](advanced-reliability.md), [survival analysis](survival-analysis.md)
