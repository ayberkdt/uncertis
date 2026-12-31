# How Far Apart Are Two Laws?

Two normal laws with the standard deviation 1 and the means 0 and 1 are hard to tell apart. With the standard deviation 0.01 the same two means are
worlds apart. So laws are points of a space whose ruler depends on the place. This guide shows how to

- describe a family of laws by one function and get means, fits and divergences from it,
- find the nearest law of a simpler kind, and the smallest change that fits new facts,
- go straight from one normal law to another one, with any number of variables, and
- see how far a model with one parameter is from the ideal case in which one number says everything.

The tools are in `stats.information`. The decisions are recorded in
[ADR-0682](../adr/ADR-0682-families-of-laws-as-spaces.md) and
[ADR-0681](../adr/ADR-0681-derivatives-of-the-gamma-function.md), the derivations in the
[derivations](../research/information-and-geometry/derivations.md).

## 1. A family from one function

The densities of the gamma laws are `exp(a log x - b x - potential)`. The potential `log Gamma(a) - a log b` knows everything: its slopes are the means
of `log x` and `x`, its second derivatives their covariance ([EQ-INFO-FAMILY-001]). A fit by maximum likelihood is the way back from the means:

```python
import math
import random

from uncertis.stats.information import ExponentialFamily

gamma = ExponentialFamily.gamma()  # Natural parameters: shape and minus rate.
rng = random.Random(4)
lives = [rng.gammavariate(3.0, 200.0) for _ in range(50)]
means = (sum(math.log(x) for x in lives) / 50, sum(lives) / 50)
fitted = gamma.natural(means)
print(f"shape {fitted[0]:.3f}, scale {-1 / fitted[1]:.1f} h")
spread = gamma.covariance(fitted)
print(f"standard error of the shape {math.sqrt(spread[1][1] / (spread[0][0] * spread[1][1] - spread[0][1] ** 2) / 50):.3f}")
```

```text
shape 2.310, scale 265.3 h
standard error of the shape 0.433
```

Any family can be used: `ExponentialFamily(potential, member)` needs the potential, written with functions of `math` or `admath`, and one member to start from.

## 2. The nearest simpler law

Is a constant failure rate good enough? The exponential laws are the gamma laws with the shape one. The nearest one loses this much information per
failure ([EQ-INFO-FAMILY-002]):

```python
nearest = gamma.closest_member(fitted, [(0.0, 1.0)], origin=(1.0, -1.0))
print(f"nearest exponential law: mean {-1 / nearest.natural[1]:.1f} h, divergence {nearest.divergence:.3f} nats")
print(f"failures that show the difference with odds of 100 to 1: about {math.log(100) / nearest.divergence:.0f}")
```

```text
nearest exponential law: mean 612.9 h, divergence 0.160 nats
failures that show the difference with odds of 100 to 1: about 29
```

The other direction: a handbook gives the shares of four causes of failure. A new fact says that cause 3 is half as likely as cause 1. Change as little as
possible:

```python
causes = ExponentialFamily.table(4)
handbook = [0.40, 0.10, 0.35, 0.15]  # Causes 0, 1, 2, 3.
natural = [math.log(p / handbook[0]) for p in handbook[1:]]
# The mean of (cause 3) - (cause 1) / 2 must be zero.
changed = causes.adjusted(natural, [(-0.5, 0.0, 1.0)], [0.0])
shares = causes.means(changed.natural)
print("new shares: " + ", ".join(f"{p:.4f}" for p in (1 - sum(shares), *shares)))
print(f"divergence from the handbook: {changed.divergence:.4f} nats")
```

```text
new shares: 0.4139, 0.1492, 0.3622, 0.0746
divergence from the handbook: 0.0342 nats
```

Causes 0 and 2 keep their ratio, because nothing was said about them.

## 3. The way between two normal laws

An estimate before a maneuver is a long flat ellipse, the estimate after it another one that lies across. What is in the middle? The mean of both covariances is a
large round ellipse that neither of them suggests. The straight way in the space of laws goes through other places ([EQ-INFO-NORMAL-001]):

```python
from uncertis.stats.information import normal_geodesic

before = ([0.0, 0.0], [[4.0, 0.0], [0.0, 0.04]])
after = ([3.0, 1.0], [[0.04, 0.0], [0.0, 4.0]])
way = normal_geodesic(*before, *after)
print(f"distance {way.distance:.4f}, proved to be at least {way.lower:.4f}")
for share in (0.25, 0.5, 0.75):
    (x, y), ((a, b), (_, d)) = way.at(share)
    print(f"after {share:.0%}: mean ({x:.2f}, {y:.2f}), standard deviations {math.sqrt(a):.2f} and "
          f"{math.sqrt(d):.2f}, correlation {b / math.sqrt(a * d):+.2f}")
```

```text
distance 5.5132, proved to be at least 5.3738
after 25%: mean (1.89, 0.03), standard deviations 1.59 and 0.37, correlation +0.05
after 50%: mean (2.72, 0.11), standard deviations 0.88 and 0.66, correlation +0.05
after 75%: mean (2.95, 0.34), standard deviations 0.43 and 1.18, correlation +0.03
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/way-between-laws-dark.png"><img alt="Two long ellipses that lie across each other, with smaller ones between them along a bent line; the ellipse of the mean covariance is much larger" src="../images/guides/way-between-laws.png"></picture>

*The way has the length 5.51. In its middle both standard deviations are below one, 0.88 and 0.66, because the uncertain direction of the first law is exact in the second one and the other way
round. The mean of both covariances has 1.42 in every direction.*

The distance does not change if the variables get other units or are mixed. For one variable it agrees with `fisher_rao_normal`. For more variables the way is a solution of the equation of
geodesics. Whether another one is shorter is not known in general, therefore the result has a lower bound ([EQ-INFO-NORMAL-002]).

## 4. Curved families

The space of the normal laws of one variable has the curvature -1/2 everywhere, a table of shares is a piece of a ball with the curvature 1/4, and the gamma laws lie between the
normal ones and flat space:

```python
for name, family, place in (("normal", ExponentialFamily.normal(), (0.0, -0.5)),
                            ("gamma, shape 0.5", gamma, (0.5, -1.0)),
                            ("gamma, shape 50", gamma, (50.0, -1.0)),
                            ("table with 3 values", ExponentialFamily.table(3), (0.0, 0.0))):
    bent = float(family.metric.scalar_curvature.at(place).nested()) / 2
    flat = max(abs(float(v)) for v in family.connection(1.0).curvature.at(place).components)
    print(f"{name:<20} curvature {bent:+.4f}, in the natural parameters {flat:.0e}")
```

```text
normal               curvature -0.5000, in the natural parameters 0e+00
gamma, shape 0.5     curvature -0.4040, in the natural parameters 0e+00
gamma, shape 50      curvature -0.5000, in the natural parameters 0e+00
table with 3 values  curvature +0.2500, in the natural parameters 0e+00
```

The last column belongs to another rule for going straight, the one that keeps the natural parameters on a line. For this rule every family is flat. That is why the searches of section 2 are
convex problems. Its partner, `connection(-1.0)`, is flat in the means. More about such pairs is in [round trips](round-trips.md).

## 5. How curved is a model with one parameter?

A sensor has a noise that grows with its signal: mean `m`, standard deviation `c m`. This is a curve in the space of the normal laws. If it were straight, one number
computed from the readings would say everything about `m`. The curvature tells how much is lost ([EQ-INFO-FAMILY-003]):

```python
normal = ExponentialFamily.normal()
for c in (0.05, 0.3, 1.0):
    bend = normal.bend(lambda m: (1 / (c * c * m), -1 / (2 * (c * m) ** 2)), 10.0)
    print(f"noise {c:.0%} of the signal: curvature {bend:.4f}, loss worth {bend**2:.4f} readings")
```

```text
noise 5% of the signal: curvature 0.0035, loss worth 0.0000 readings
noise 30% of the signal: curvature 0.0993, loss worth 0.0099 readings
noise 100% of the signal: curvature 0.2722, loss worth 0.0741 readings
```

The loss is counted in readings and does not grow with their number, so with many readings it does not matter.

## Common pitfalls

- **Natural parameters are not the usual ones.** For a normal law they are `mean / variance` and `-1 / (2 variance)`. The docstrings of the ready-made families say what they
  are.
- **The divergence has a direction.** `divergence(first, second)` belongs to data that come from the first law. `closest_member` keeps the given law first,
  `adjusted` puts it second.
- **Conditions that cannot be met.** A mean of `log x` above the logarithm of the mean of `x` does not exist. The methods raise an error instead of running away.
- **A way is not a mixture.** The laws along the way are normal laws, not mixtures of both ends.

## What it costs

| Task | Time |
|---|---|
| Fit of a gamma law from its means | 0.5 ms |
| Curvature of a family with two parameters | 0.2 ms |
| Way between normal laws of two / five / twelve variables | 1 ms / 10 ms / 2 s |

All times are for pure Python on one core.

## What each word means

| Word | Meaning |
|---|---|
| natural parameters | the numbers that stand in front of the statistics in the exponent of a density |
| potential | the logarithm of the factor that makes the density integrate to one |
| divergence | mean of the logarithm of the ratio of two densities, in nats or bits |
| information metric | the ruler of the space of laws: the covariance of the statistics |
| statistical curvature | how much a model with one parameter bends inside of its family |

## Reference

- API: [`uncertis.stats.information`](../api-reference.md)
- Equations: [EQ-INFO-FAMILY-001], [EQ-INFO-FAMILY-002], [EQ-INFO-FAMILY-003], [EQ-INFO-NORMAL-001], [EQ-INFO-NORMAL-002], [EQ-NUM-POLYGAMMA-001] in the
  [equation registry](../equation-registry.md)
- Sources: [REF-AMARI-NAGAOKA-2000] for families and their connections, [REF-EFRON-1975] for the curvature of a model, [REF-KOBAYASHI-2023] and [REF-CALVO-OLLER-1990] for normal
  laws
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [the geometry of fitted models](model-geometry.md), [information theory](information-theory.md), [shared information](shared-information.md)
