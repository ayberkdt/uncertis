# How Does a Curve or a Surface Bend?

A radius says how a road bends. For a wire in space, a shell or the border between safe and failed designs one number is not enough. The
curvatures of this guide do not depend on the coordinates, and they decide practical things: where a pipe breaks, which formula for a
failure probability is good enough, and when a straight way stops being the shortest one. This guide shows how to

- compute curvature and torsion of a curve, and build a curve from them,
- carry a frame along a path without unnecessary turns,
- read the principal curvatures of a surface from its parameters or from its equation,
- find the point behind which a geodesic is no longer the shortest way, and
- draw a band that contains a whole regression curve.

The tools are in `numerics.geometry`, the band is in `stats.inference`. The decisions are recorded in
[ADR-0678](../adr/ADR-0678-geometry-of-curves-and-surfaces.md) and [ADR-0680](../adr/ADR-0680-band-for-a-curve.md), the derivations in the
[derivations](../research/information-and-geometry/derivations.md).

## 1. The wire of a spring

A spring has the radius 20 mm and rises 12 mm per turn. How strongly is its wire bent and twisted, and how long is it?

```python
import math

from uncertis.numerics import admath
from uncertis.numerics.geometry import Curve

rise = 12.0 / math.tau
wire = Curve(lambda t: (20 * admath.cos(t), 20 * admath.sin(t), rise * t), 3)
frame = wire.frame(1.0)
bend, twist = frame.curvatures
print(f"radius of the wire {1 / bend:.2f} mm, twist {math.degrees(twist):.3f} degrees per mm")
print(f"length of eight turns {wire.length(0, 8 * math.tau):.1f} mm")
```

```text
radius of the wire 20.18 mm, twist 0.271 degrees per mm
length of eight turns 1009.9 mm
```

The curve is a function of any parameter; the numbers belong to the curve and not to the parameter ([EQ-GEO-CURVE-001]). The
torsion has a sign: this is a right screw. In `n` dimensions there are `n - 1` such numbers.

## 2. A road from its curvature

A driver cannot turn the wheel in no time. So a road between a straight part and a circle has a curvature that grows evenly. Where does it
end if it reaches the radius 400 m after 120 m?

```python
from uncertis.numerics.geometry import curve_from_curvatures

road = curve_from_curvatures([lambda s: s / (400.0 * 120.0)], 120.0)
place, (ahead, _) = road.at(120.0)
print(f"end at {place[0]:.3f} m along and {place[1]:.3f} m aside, "
      f"direction {math.degrees(math.atan2(ahead[1], ahead[0])):.3f} degrees")
```

```text
end at 119.730 m along and 5.990 m aside, direction 8.594 degrees
```

The curvatures determine a curve up to its position and attitude ([EQ-GEO-CURVE-002]). In space one gives curvature and torsion.

## 3. A frame that does not turn without need

A camera flies along the wire of the spring. The frame of the curvatures turns with the torsion, which a film shows as a rolling horizon.
Another frame turns only as much as the direction requires:

```python
start, end = wire.frame(0.0), wire.frame(math.tau)
quiet = wire.quiet_frame(0.0, math.tau, frame=start.vectors)
cosine = sum(a * b for a, b in zip(quiet[1], end.vectors[1]))
sine = sum(a * b for a, b in zip(quiet[1], end.vectors[2]))
print(f"after one turn the two frames differ by {math.degrees(math.atan2(sine, cosine)):.2f} degrees")
print(f"torsion times length: {math.degrees(twist * wire.length(0, math.tau)):.2f} degrees")
```

```text
after one turn the two frames differ by -34.22 degrees
torsion times length: 34.22 degrees
```

`quiet_frame` also works where a curve is straight and the frame of the curvatures does not exist ([EQ-GEO-CURVE-003]).

## 4. How strongly does the border of failure bend?

A structure fails when `g < 0`. At the most likely failure point the border is replaced by a plane, and the failure probability is
that of the plane. Whether this is good enough depends on the curvature of the border ([EQ-GEO-SHAPE-004]):

```python
from uncertis.numerics.geometry import level_set_shape

for name, a, b in (("nearly flat", 0.01, 0.02), ("bent", 0.10, -0.08)):
    border = lambda u, a=a, b=b: 3.0 - u[0] - a * u[1] ** 2 - b * u[2] ** 2
    shape = level_set_shape(border, (3.0, 0.0, 0.0))
    # The normal points to the safe side, so a positive value bends away from failure.
    curvatures, directions = shape.principal()
    factor = math.prod((1 - 3.0 * k) ** -0.5 for k in curvatures)
    print(f"{name:<12} curvatures {curvatures[0]:+.2f} {curvatures[1]:+.2f}: "
          f"the plane is off by a factor of {factor:.2f}")
```

```text
nearly flat  curvatures +0.02 +0.04: the plane is off by a factor of 1.10
bent         curvatures -0.16 +0.20: the plane is off by a factor of 1.30
```

For a complete analysis use `sorm` from `engineering.reliability`, which computes the failure point and the second-order probability. It
uses the same shape object.

## 5. Bending and inner measure

A sheet of paper can be rolled into a tube but not wrapped around a ball. The reason is one number that someone who lives in the surface
can measure, and that does not change when the surface is bent without a stretch ([EQ-GEO-SHAPE-003]):

```python
from uncertis.numerics.geometry import Submanifold

tube = Submanifold(lambda u: (3 * admath.cos(u[0]), 3 * admath.sin(u[0]), u[1]), 2, 3)
ball = Submanifold(lambda u: (3 * admath.sin(u[0]) * admath.cos(u[1]),
                              3 * admath.sin(u[0]) * admath.sin(u[1]),
                              3 * admath.cos(u[0])), 2, 3)
for name, surface in (("tube", tube), ("ball", ball)):
    shape = surface.shape((1.0, 0.4))
    values = shape.principal()[0]
    print(f"{name}: bends {abs(values[0]):.4f} and {abs(values[1]):.4f}, "
          f"inner curvature {abs(shape.riemann(0, 1, 1, 0)):.4f}")
```

```text
tube: bends 0.3333 and 0.0000, inner curvature 0.0000
ball: bends 0.3333 and 0.3333, inner curvature 0.1111
```

## 6. When straight on is not the shortest way

Fly straight on from a place on the earth. At first this is the shortest way to every point ahead. Behind the first point where neighbouring
straight ways meet again it is not ([EQ-GEO-JACOBI-002]). On a ball this is the opposite point. The earth is slightly flat:

```python
from uncertis.numerics.geometry import GeodesicFlow, GeodesicSpread, Metric, tensor

a, b = 6378.137, 6356.752  # Half axes in km.
earth = Submanifold(lambda u: (a * admath.cos(u[0]) * admath.cos(u[1]),
                               a * admath.cos(u[0]) * admath.sin(u[1]),
                               b * admath.sin(u[0])), 2, 3)
metric = Metric.induced(earth.map)
flow = GeodesicFlow(metric)
for name, north, east in (("north-east", 1.0, 1.0), ("east", 0.0, 1.0)):
    raw = tensor(metric.chart, (math.radians(30), 0.0), "u", (north, east))
    size = float(metric.size(raw))
    speed = tensor(metric.chart, raw.point, "u", (north / size, east / size))
    spread = GeodesicSpread(flow, speed, 21000.0)
    (meeting,) = spread.conjugate_points()
    print(f"{name:<10}: straight ways meet again after {meeting.time:,.0f} km; "
          f"halfway they spread by {spread.spread(10000.0)[0]:.3f}")
```

```text
north-east: straight ways meet again after 20,022 km; halfway they spread by 0.638
east      : straight ways meet again after 19,979 km; halfway they spread by 0.636
```

A spread of one would mean flat space. `conjugate_points` finds double points too, for example on spheres of more dimensions.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/where-straight-ways-meet-dark.png"><img alt="Straight ways on a flattened ball come together near the opposite point; the points where neighbouring ways meet form a star with four tips" src="../images/guides/where-straight-ways-meet.png"></picture>

*On a ball the ways from one point all meet at the opposite point. If the ball is flattened, this point becomes a star. The figure shows
48 ways on a ball with the radius 1 that is flattened by 10 %. The star is 18 degrees wide to each side and 19 degrees high, and the ways reach it after a
length between 2.83 and 3.28. Behind its meeting point no way is the shortest one.*

## 7. A band for a whole curve

Eight readings of a thrust curve were fitted with a parabola. Which curves are possible? The usual interval holds for one place that was chosen
before. The band holds for the whole course ([EQ-LM-BAND-001]):

```python
from uncertis.stats.inference import fit_linear_model, regression_band

times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
thrust = [10.3, 14.1, 17.2, 18.6, 19.6, 18.9, 17.5, 14.9]
fit = fit_linear_model([[1.0, t, t * t] for t in times], thrust)
band = regression_band(lambda t: (1, t, t * t), fit.coefficients, fit.covariance,
                       (0.0, 3.5), degrees=fit.df_residual)
print(f"half width in standard errors: one place {band.pointwise:.2f}, "
      f"whole curve {band.factor:.2f}, all combinations {band.scheffe:.2f}")
best = max(band.at(3.5 * k / 700)[0] for k in range(701))
places = [3.5 * k / 700 for k in range(701) if band.at(3.5 * k / 700)[2] >= best]
print(f"the maximum lies between {places[0]:.2f} s and {places[-1]:.2f} s")
```

```text
half width in standard errors: one place 2.57, whole curve 3.84, all combinations 4.03
the maximum lies between 1.53 s and 2.56 s
```

The last line uses the band at many places at once, which the interval for one place does not allow.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/band-for-a-curve-dark.png"><img alt="Thrust over time with a fitted parabola: the band for the whole curve is wider than the intervals for single places" src="../images/guides/band-for-a-curve.png"></picture>

*The intervals for single places have the factor 2.57. If the experiment is repeated, all of them together contain the true curve in only
84 of 100 cases. The band with the factor 3.84 contains it in at least 95.*

## Common pitfalls

- **A sign without its normal.** A curvature of a surface is positive or negative only relative to a normal. Turn the normal, and the sign changes. Here a
  surface bends towards the normal if the curvature is positive.
- **Poles of the coordinates.** The parametrization of a ball by two angles has no tangents at the poles. The methods raise an error there. Turn the
  coordinates, or use an equation with `level_set_shape`.
- **No conjugate point is no proof.** A geodesic that has none may still be longer than another way around an obstacle or around a ring.
- **A band for places outside of its interval.** It holds for the interval that was given. For every place at once use the factor of Scheffé.
- **A band around a wrong model.** The band contains the true curve only if the true curve has the form of the model.

## What it costs

| Task | Time |
|---|---|
| Frame and curvatures of a curve in space | 0.1 ms |
| A frame without unnecessary turns, one turn of a spring | 20 ms |
| Shape of a surface at a point | 0.3 ms |
| Shape of a border in ten dimensions | 5 ms |
| Conjugate points of a geodesic on a surface | 0.2 s |
| Band for a parabola | 10 ms |

All times are for pure Python on one core.

## What each word means

| Word | Meaning |
|---|---|
| curvature | one over the radius of the circle that fits best |
| torsion | how fast a curve leaves the plane of this circle, per length |
| principal curvatures | the smallest and largest curvature of a surface at a point, with their directions |
| inner curvature | what can be measured inside of a surface; for a surface in space the product of both principal curvatures |
| geodesic | a curve that goes straight on inside of a space |
| conjugate point | a point where neighbouring geodesics from the start meet again |

## Reference

- API: [`uncertis.numerics.geometry`](../api-reference.md), [`uncertis.stats.inference`](../api-reference.md)
- Equations: [EQ-GEO-CURVE-001], [EQ-GEO-CURVE-002], [EQ-GEO-CURVE-003], [EQ-GEO-SHAPE-001], [EQ-GEO-SHAPE-002], [EQ-GEO-SHAPE-003],
  [EQ-GEO-SHAPE-004], [EQ-GEO-JACOBI-001], [EQ-GEO-JACOBI-002], [EQ-GEO-JACOBI-003], [EQ-LM-BAND-001] in the
  [equation registry](../equation-registry.md)
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [round trips](round-trips.md), [tensor calculus](tensor-calculus.md), [reliability analysis](reliability-analysis.md)
