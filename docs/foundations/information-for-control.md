# How Much Information Does a Controller Need?

A drone is steered over a weak radio link, a telescope by a star camera with few pixels, a reactor by one probe. In each case the controller
sees the plant through a narrow opening, and the question is how narrow it may be. This guide shows how to

- find the rate below which no controller can keep an unstable plant upright,
- find the least information for a cost that one accepts, and the sensor, filter and feedback that need no more, and
- see which combination of the states is worth measuring.

The tools are in `dynamics.control`. The decision is recorded in
[ADR-0677](../adr/ADR-0677-information-for-control.md), the derivations in section 11 of the
[derivations](../research/information-and-geometry/derivations.md).

## 1. The price of instability

A rod of 0.98 m stands on a cart and falls over within a second if nobody reacts. The controller acts 20 times per second:

```python
import math

from uncertis.dynamics.control import least_data_rate

PERIOD = 0.05
SPEED = math.sqrt(9.81 / 0.98)  # A small angle grows like exp(SPEED t).
c, s = math.cosh(SPEED * PERIOD), math.sinh(SPEED * PERIOD)
rod = [[c, s / SPEED], [SPEED * s, c]]
rate = least_data_rate(rod)
print(f"{rate:.4f} bits per step, {rate / PERIOD:.2f} bits per second")
```

```text
0.2282 bits per step, 4.56 bits per second
```

This holds for every controller, linear or not, and for every code ([EQ-CTL-INFO-001]). The number does not depend on the period: it is the sum of
the growth rates of the plant. Half the length of the rod needs 1.4 times as many bits.

## 2. The least information for a cost

To stand is not enough; the rod shall stay near the vertical. Gusts push it, and the cost counts the squared angle and a little of the force:

```python
from uncertis.dynamics.control import information_for_control

push = [[0.5 * PERIOD**2], [PERIOD]]
gusts = [[2e-7, 5e-6], [5e-6, 2e-4]]
angle, force = [[1.0, 0.0], [0.0, 0.0]], [[1e-4]]
least = information_for_control(rod, push, gusts, angle, force, 1.0).least_cost
print(f"root of the least cost: {math.degrees(math.sqrt(least)):.2f} degrees")
for factor in (1.01, 1.1, 1.5, 3.0, 10.0):
    found = information_for_control(rod, push, gusts, angle, force, factor * least)
    print(f"cost {factor:5.2f} times the least one: {found.information / PERIOD:6.2f} bits per second, "
          f"at least {found.lower / PERIOD:6.2f}")
```

```text
with the exact state the angle varies by 0.17 degrees
cost  1.01 times the least one:  66.35 bits per second, at least  66.35
cost  1.10 times the least one:  35.17 bits per second, at least  35.17
cost  1.50 times the least one:  18.39 bits per second, at least  18.39
cost  3.00 times the least one:  10.19 bits per second, at least  10.19
cost 10.00 times the least one:   6.33 bits per second, at least   6.33
```

The last column is a proof: no controller with this cost needs less ([EQ-CTL-INFO-003]). The first column comes with a design that needs
exactly this much. The relation is steep near the least cost and flat far from it, where only the falling itself has to be watched.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/information-for-a-rod-dark.png"><img alt="Bits per second against the cost: the curve of the best sensor falls to the rate that stability needs, the curve for a camera that sees only the angle lies above it" src="../images/guides/information-for-a-rod.png"></picture>

*Stability needs 4.6 bits per second. For 1.5 times the least cost the best reading needs 18.4 bits per second, and a camera that sees
only the angle needs 34.5.*

## 3. What to measure

The design names the readings. Each row of `sensor` is a combination of the states that is read with a noise of the variance one:

```python
found = information_for_control(rod, push, gusts, angle, force, 1.5 * least)
for row in found.sensor:
    size = math.hypot(*row)
    print(f"weight {size:9.4f}: angle {row[0] / size:+.3f}, speed {row[1] / size:+.3f}")
print("feedback:", [round(k, 2) for k in found.feedback[0]])
```

```text
weight  429.4252: angle +0.985, speed +0.172
weight    0.0292: angle -1.000, speed +0.027
feedback: [79.52, 12.42]
```

The second reading has a weight of nearly zero: one number per step is enough. It is a mixture of angle and speed, and mainly the part that grows. A
sensor for the angle alone needs nearly twice the information for this cost.

`filter_gain` and `feedback` complete the loop: predict `p = A z - B K z`, read `y = C x + v`, and correct `z = p + G (y - C p)`.

## Common pitfalls

- **Information is a limit for a link, not its size.** A code for single readings needs somewhat more.
- **The noise must act on all states.** Otherwise a state is known for ever after one exact reading, and the problem has no solution of this
  kind. Add a small covariance.
- **The cost has a least value.** It is paid even with the exact state, because the gusts act first. A lower cost is refused.
- **The plant is linear here.** For a nonlinear plant the numbers hold near the point at which it was linearized.

## What it costs

| States | Time |
|---|---|
| 2 | 0.05 s |
| 4 | 0.1 s |
| 8 | 0.3 s to 1 s |

## Reference

- Equations: [EQ-CTL-INFO-001] to [EQ-CTL-INFO-003] in the [equation registry](../equation-registry.md).
- Sources: [REF-TATIKONDA-MITTER-2004] and [REF-NAIR-EVANS-2004] for the rate of stability,
  [REF-TANAKA-MOHAJERIN-ESFAHANI-MITTER-2018] for the design, [REF-KOSTINA-HASSIBI-2019] for a bound in closed form.
- Related guides: [optimal control](optimal-control.md) for the regulator, [filtering](filtering-and-data-assimilation.md) for the filter,
  [limits of links](information-limits.md) for the capacity of the link itself.
