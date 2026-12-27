# Why Does a Round Trip Change a Direction?

Carry an arrow around a closed path on a ball and never turn it on the way. It comes back with another direction. The plane of a long
pendulum shows this every day, robots and satellites use it, and in statistics two ways of carrying a direction belong together as a pair.
This guide shows how to

- compute the angle of a round trip, and read the curvature inside of the path from it,
- work with other rules for carrying directions than that of lengths and angles,
- see how a body turns itself without any torque, only by moving its parts, and
- plan the motion of the joints for a wanted turn.

The rules are in `numerics.geometry`, the turning bodies in `dynamics.geometric`. The decision is recorded in
[ADR-0679](../adr/ADR-0679-round-trips.md), the derivations in the
[derivations](../research/information-and-geometry/derivations.md).

## 1. The pendulum that turns

The earth carries a pendulum around a circle of latitude in one day. Nothing turns its plane. What does someone on the ground see?

```python
import math

from uncertis.numerics import admath
from uncertis.numerics.geometry import Chart, Metric, holonomy_angles

ball = Metric(Chart("ball", ("angle from the pole", "longitude")),
              lambda x: [[1.0, 0.0], [0.0, admath.sin(x[0]) ** 2]])
for name, latitude in (("equator", 0.0), ("Paris", 48.85), ("near the pole", 85.0)):
    angle = math.radians(90.0 - latitude)
    (turn,) = holonomy_angles(ball, lambda t: (angle + 0 * t, t), math.tau)
    seen = math.degrees((math.tau - turn) % math.tau)
    print(f"{name:<14} {seen:7.2f} degrees per day against the ground")
```

```text
equator           0.00 degrees per day against the ground
Paris           271.08 degrees per day against the ground
near the pole   358.63 degrees per day against the ground
```

The rule of Foucault says `360 sin(latitude)` ([EQ-GEO-CONNECT-003]). The angle is the integral of the curvature over the enclosed area. So a small round trip
measures the curvature:

```python
for name, table in (
    ("ball with the radius 2", lambda x: [[4.0, 0.0], [0.0, 4 * admath.sin(x[0]) ** 2]]),
    ("tube", lambda x: [[1.0, 0.0], [0.0, 1.0]]),
    ("inside of a ring", lambda x: [[1.0, 0.0], [0.0, (3 - admath.cos(x[0])) ** 2]]),
):
    r = 0.01
    surface = Metric(Chart("surface", ("x", "y")), table)
    (turn,) = holonomy_angles(
        surface, lambda t: (r * admath.cos(t) + (1.0 if "ball" in name else 0.0),
                            r * admath.sin(t)), math.tau)
    middle = (1.0 if "ball" in name else 0.0, 0.0)
    rows = surface.tensor.at(middle).nested()
    area = math.pi * r * r * math.sqrt(float(rows[0][0]) * float(rows[1][1]))
    print(f"{name:<24} turn per area {turn / area:+.4f}")
```

```text
ball with the radius 2   turn per area +0.2500
tube                     turn per area +0.0000
inside of a ring         turn per area -0.5000
```

## 2. Other rules

A navigator keeps the angle to the north and does not care about straight lines. This is a rule too, with other components
([EQ-GEO-CONNECT-001]):

```python
from uncertis.numerics.geometry import Connection

compass = Connection(ball.chart, lambda x: [
    [[0.0, 0.0], [0.0, 0.0]],
    [[0.0, admath.cos(x[0]) / admath.sin(x[0])], [0.0, 0.0]],
])
straight = Connection.of_metric(ball)
path = lambda t: (1.0 + 0.3 * admath.sin(t), 0.5 * admath.cos(t))
for name, rule in (("straight on", straight), ("compass", compass)):
    (a, b), (c, d) = rule.holonomy(path, math.tau)
    bent = max(abs(float(v)) for v in rule.curvature.at((1.0, 0.0)).components)
    open_ = max(abs(float(v)) for v in rule.torsion.at((1.0, 0.0)).components)
    print(f"{name:<12} round trip [{a:.3f} {b:+.3f}; {c:+.3f} {d:.3f}], "
          f"curvature {bent:.3f}, torsion {open_:.3f}")
```

```text
straight on  round trip [0.924 +0.322; -0.454 0.924], curvature 1.000, torsion 0.000
compass      round trip [1.000 +0.000; +0.000 1.000], curvature 0.000, torsion 0.642
```

With the compass every round trip returns the same arrow, so the rule has no curvature. The price is a torsion: small parallelograms do not
close ([EQ-GEO-CONNECT-002]). Two rules are dual if the product of two arrows stays the same when each one is carried by its own rule.
`dual` returns the partner of a rule. In statistics the rules of exponential families and of mixtures are such a pair.

## 3. A body that turns itself

A satellite has two booms of 1 m and no thrusters. The booms swing around a loop, one after the other, and end where they began. The angular momentum
is zero all the time. Still the satellite has turned ([EQ-GEO-TURN-001]):

```python
from uncertis.dynamics.geometric import BodyPart, JointedBody, rotation_logarithm


def boom(side, joint):
    def attitude(q):
        c, s = admath.cos(q[joint]), admath.sin(q[joint])
        return ((c, -s, 0 * c), (s, c, 0 * c), (0 * c, 0 * c, 1 + 0 * c))

    def middle(q):
        return (side * (0.5 + 0.5 * admath.cos(q[joint])),
                side * 0.5 * admath.sin(q[joint]), 0 * q[joint])

    return BodyPart(5.0, ((0.01, 0, 0), (0, 0.42, 0), (0, 0, 0.42)), middle, attitude)


box = BodyPart(20.0, ((2, 0, 0), (0, 2, 0), (0, 0, 3)), (0, 0, 0))
satellite = JointedBody([box, boom(+1, 0), boom(-1, 1)], 2)
rest = (-0.6, 1.0)
swing = lambda t: (rest[0] + 0.8 * admath.sin(t), rest[1] + 0.8 * (1 - admath.cos(t)))
for seconds, name in ((1, "slow"), (5, "five times faster")):
    end = satellite.attitude_after(lambda t: swing(seconds * t), math.tau / seconds)
    print(f"{name:<18} turn {math.degrees(rotation_logarithm(end)[2]):.4f} degrees")
```

```text
slow               turn 6.5355 degrees
five times faster  turn 6.5355 degrees
```

The speed does not matter: only the path of the joints counts. For small loops the turn is the area of the loop times a number that depends on the
posture ([EQ-GEO-TURN-002]). A map of this number shows where to swing:

```python
for first in (-1.0, 0.0, 1.0):
    row = [satellite.turn_per_area((first, second))[0, 1][2] for second in (-1.0, 0.0, 1.0)]
    print(f"first boom at {first:+.0f}: " + "  ".join(f"{v:+.4f}" for v in row))
```

```text
first boom at -1: +0.0000  +0.0214  +0.0503
first boom at +0: -0.0214  +0.0000  +0.0214
first boom at +1: -0.0503  -0.0214  +0.0000
```

## 4. Planning a turn

The satellite shall turn by 30 degrees. `plan_turn` looks for the smallest ellipse of the joints that does it ([EQ-GEO-TURN-003]):

```python
for loops in (6, 12):
    plan = satellite.plan_turn(rest, (0, 0, math.radians(30)), loops=loops)
    print(f"{loops:>2} loops: joints move by at most "
          f"{math.degrees(max(plan.reach)):.1f} degrees, turn "
          f"{math.degrees(rotation_logarithm(plan.attitude)[2]):.6f} degrees")
```

```text
 6 loops: joints move by at most 68.1 degrees, turn 30.000000 degrees
12 loops: joints move by at most 50.7 degrees, turn 30.000000 degrees
```

`plan.path(t)` gives the joints as functions of the time. It may be traversed at any speed.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/turn-per-area-dark.png"><img alt="Lines of equal turn per area over the angles of two booms, with an ellipse that starts at rest and lies where the values are largest" src="../images/guides/turn-per-area.png"></picture>

*Each point is a posture of the booms, and the lines show how much a small loop there turns the body per area; the largest value in the figure is 0.151.
The planned loop is run through 6 times and moves the joints by at most 68 degrees. It lies where the values are large, although the search was only
told to keep the loop small.*

## Common pitfalls

- **Angles are known up to full turns.** `holonomy_angles` returns a value between minus and plus a half turn. For the pendulum above a full
  turn of the ground was added by hand.
- **Closed in the coordinates.** The path must end where it began. For angles a difference of full turns is allowed.
- **One joint is not enough.** A single joint goes back the way it came, and nothing turns. Two joints turn the body mainly about one axis.
- **No momentum at the start.** A body that already turns goes on turning. This is not part of `JointedBody`.
- **The center of mass stays at rest, not the box.** Positions are given relative to the base; the base moves a little while the booms swing.
- **The smallest ellipse nearby.** The plan is a local minimum. Another posture at the start may need much smaller motions.

## What it costs

| Task | Time |
|---|---|
| Angle of a round trip on a surface | 10 ms |
| Turn after one loop of two or three joints | 0.1 s |
| Turn per area at a posture | 0.3 ms |
| Plan for three joints | 2 to 10 s |

All times are for pure Python on one core.

## What each word means

| Word | Meaning |
|---|---|
| connection | a rule that carries directions along a path |
| parallel transport | carrying a direction by such a rule |
| holonomy | the change of a direction after a round trip |
| torsion | how far a small parallelogram stays open |
| dual rules | two rules that together keep the product of two directions |

## Reference

- API: [`uncertis.numerics.geometry`](../api-reference.md), [`uncertis.dynamics.geometric`](../api-reference.md)
- Equations: [EQ-GEO-CONNECT-001], [EQ-GEO-CONNECT-002], [EQ-GEO-CONNECT-003], [EQ-GEO-TURN-001], [EQ-GEO-TURN-002], [EQ-GEO-TURN-003] in the
  [equation registry](../equation-registry.md)
- Sources: [REF-LEE-2018] for transport and curvature, [REF-AMARI-NAGAOKA-2000] for dual rules, [REF-MONTGOMERY-1990] for turning bodies
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [curves and surfaces](curves-and-surfaces.md), [geometric integration](geometric-integration.md), [Lie groups](lie-groups.md)
