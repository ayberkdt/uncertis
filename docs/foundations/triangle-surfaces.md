# What Is True on the Surface of a Real Part?

A drawing program or a scanner describes a part by a list of triangles. Many questions live on such a surface: how far is it from one flange to the other if a crack or a cable must follow the wall? Where is
the wall thin, if it was measured at sixteen places only? This guide shows how to

- read a file and find out whether it is a surface at all,
- measure curvature and exact distances on it,
- solve an equation on it,
- turn a few readings into a map with its uncertainty, and
- split a flow into its parts.

The tools are in `numerics.surfaces` and `stats.processes`. The decisions are recorded in [ADR-0684](../adr/ADR-0684-surfaces-made-of-triangles.md) and
[ADR-0685](../adr/ADR-0685-fields-on-surfaces.md), the derivations in the [derivations](../research/information-and-geometry/derivations.md).

## 1. Is it a surface?

The part is a pipe with a radius of 40 mm that turns by a right angle, with a bending radius of 100 mm:

```python
import math
import tempfile
from pathlib import Path

from uncertis.numerics.surfaces import TriangleSurface, read_surface, write_surface


def elbow(bend, turn):
    away = 100 + 40 * math.cos(turn)
    return away * math.cos(bend), away * math.sin(bend), 40 * math.sin(turn)


drawing = TriangleSurface.grid(elbow, [math.radians(4.5 * k) for k in range(21)],
                               [math.radians(11.25 * k) for k in range(32)], closed=(False, True))
with tempfile.TemporaryDirectory() as folder:
    write_surface(Path(folder) / "elbow.stl", drawing, text=True)
    pipe = read_surface(Path(folder) / "elbow.stl")
print(f"{len(pipe.points)} points, {len(pipe.triangles)} triangles, {len(pipe.parts)} part, "
      f"{len(pipe.borders)} borders, {pipe.handles} handles")
print(f"area {pipe.area:.0f} mm2, of the smooth pipe {2 * math.pi * 40 * 100 * math.pi / 2:.0f} mm2")
```

```text
672 points, 1280 triangles, 1 part, 2 borders, 0 handles
area 39390 mm2, of the smooth pipe 39478 mm2
```

An STL file does not say which triangles are neighbours. The reader joins equal points and then checks every edge and every point ([EQ-NUM-SURFACE-001]). If one triangle is turned around, the surface has no clear outside any
more, and that is an error and not a warning:

```python
damaged = list(pipe.triangles)
damaged[7] = damaged[7][::-1]
try:
    TriangleSurface(pipe.points, damaged)
except ValueError as error:
    print(error)
```

```text
the edge (7, 8) runs in the same direction in the triangles 6 and 7: the orientation is not consistent or more than two triangles meet
```

## 2. Where is it curved?

Lay the triangles at a point flat on a table. If an angle is missing to the full turn, the surface is curved there like a ball; if there is too much, like a saddle. The missing angle over the area of the point is
the curvature ([EQ-NUM-SURFACE-003]):

```python
def nearest(bend, turn):
    """Number of the point next to two angles in degrees."""
    place = elbow(math.radians(bend), math.radians(turn))
    return min(range(len(pipe.points)), key=lambda k: math.dist(pipe.points[k], place))


for name, turn in (("outside of the bend", 0), ("inside of the bend", 180)):
    c = math.cos(math.radians(turn))
    exact = c / (40 * (100 + 40 * c))
    print(f"{name:<20} {1e6 * pipe.curvatures[nearest(45, turn)]:7.1f} per m2, smooth pipe {1e6 * exact:7.1f}")
print(f"sum of all missing angles: {round(math.fsum(pipe.missing_angles), 9) + 0.0}")
```

```text
outside of the bend    178.8 per m2, smooth pipe   178.6
inside of the bend    -413.5 per m2, smooth pipe  -416.7
sum of all missing angles: 0.0
```

The sum over all points does not depend on the shape at all. It is `2 pi` times points minus edges plus triangles ([EQ-NUM-SURFACE-002]): zero for a pipe or a ring, `4 pi` for everything that can be blown up
to a ball. This holds for every mesh, also for a coarse one, and is a good check of a file.

## 3. How far is it along the wall?

```python
import heapq

from uncertis.numerics.surfaces import surface_distances

start, end = nearest(0, 0), nearest(90, 180)
found = surface_distances(pipe, start)
through = math.dist(pipe.points[start], pipe.points[end])

# For comparison: the shortest way along the edges of the triangles.
beside = {k: [] for k in range(len(pipe.points))}
for a, b in pipe.edges:
    step = math.dist(pipe.points[a], pipe.points[b])
    beside[a].append((b, step))
    beside[b].append((a, step))
best, waiting = {start: 0.0}, [(0.0, start)]
while waiting:
    length, here = heapq.heappop(waiting)
    for other, step in beside[here]:
        if length + step < best.get(other, math.inf):
            best[other] = length + step
            heapq.heappush(waiting, (best[other], other))
print(f"through the air {through:.1f} mm, along the wall {found.distances[end]:.1f} mm, "
      f"along the edges {best[end]:.1f} mm")
way = found.path(end)
turns = [math.degrees(math.atan2(z, math.hypot(x, y) - 100)) for x, y, z in way]
print(f"the way has {len(way)} corners; half way it is at {turns[len(turns) // 2]:.0f} degrees around the pipe")
```

```text
through the air 152.3 mm, along the wall 181.9 mm, along the edges 203.3 mm
the way has 56 corners; half way it is at 130 degrees around the pipe
```

The way along the wall is exact for these triangles ([EQ-NUM-SURFDIST-001]). Inside of a triangle a shortest way is a straight line, and it stays straight when it crosses an edge, if both triangles are laid flat. The
way along the edges is a different thing. Here it is 12 % too long, and a finer mesh of the same kind does not help, because the edges still have only a few directions.

## 4. An equation on the surface

A weld heats the outside of the bend with 60 W, and both ends of the pipe are cooled. In a steel wall of 5 mm the product of conductivity and thickness is 0.25 W/K. The state of balance solves the equation of
Poisson on the surface ([EQ-NUM-SURFLAP-003]):

```python
from uncertis.numerics.surfaces import balanced

heat = [0.0] * len(pipe.points)
heat[nearest(45, 0)] = 60 / 0.25
rim = [p for loop in pipe.borders for p in loop]
for p in rim:
    heat[p] -= 60 / 0.25 / len(rim)
warm = balanced(pipe, heat)
cold = sum(warm[p] for p in rim) / len(rim)
for name, bend, turn in (("outside, 9 degrees away", 54, 0), ("side", 45, 90), ("inside", 45, 180)):
    print(f"{name:<24} {warm[nearest(bend, turn)] - cold:5.0f} K above the ends")
```

```text
outside, 9 degrees away     72 K above the ends
side                        30 K above the ends
inside                       8 K above the ends
```

The temperature at the weld itself is not printed, because for heat that enters in one point it has no limit: it grows with every refinement of the mesh. The same operator gives the tones of a surface
([EQ-NUM-SURFLAP-002]). On a ball they are known, so they show the error:

```python
from uncertis.numerics.surfaces import surface_spectrum

for level in (1, 2, 3):
    ball = TriangleSurface.sphere(level)
    tones = surface_spectrum(ball, 9).values
    print(f"{len(ball.points):4d} points: {tones[1]:.4f} (exact 2), {tones[4]:.4f} (exact 6)")
```

```text
  42 points: 2.0887 (exact 2), 6.2119 (exact 6)
 162 points: 2.0228 (exact 2), 6.0661 (exact 6)
 642 points: 2.0058 (exact 2), 6.0174 (exact 6)
```

The error falls by a factor of four when the triangles have half the size.

## 5. A map from sixteen readings

The thickness of the wall was measured at sixteen places, each with an error of 0.05 mm. Between the readings the wall is unknown. The usual tool is a random field, but which distance should decide how strongly two places belong
together? The straight line through the pipe is wrong. The distance along the wall may give a matrix that is no covariance. A field that is defined by an equation on the surface has neither problem
([EQ-PROC-SURFFIELD-001]):

```python
from uncertis.stats.processes import SurfaceField

readings = {(5, 0): 5.81, (5, 120): 5.91, (5, -120): 5.89, (20, 60): 5.79, (25, -60): 5.79, (30, 0): 5.04,
            (35, 180): 5.89, (45, -30): 4.84, (50, 30): 4.69, (55, 90): 5.94, (60, -90): 5.93, (70, 0): 5.01,
            (85, 150): 6.03, (85, -150): 6.04, (85, 60): 5.94, (80, -45): 5.79}
places = [nearest(bend, turn) for bend, turn in readings]
for length in (30, 60, 120, 240):
    field = SurfaceField(pipe, length, 0.6)
    result = field.predict(places, list(readings.values()), 0.05, mean=None)
    print(f"length {length:3d} mm: logarithm of the evidence {result.log_evidence:6.1f}")
```

```text
length  30 mm: logarithm of the evidence  -11.6
length  60 mm: logarithm of the evidence  -11.5
length 120 mm: logarithm of the evidence  -10.5
length 240 mm: logarithm of the evidence  -13.4
```

Sixteen readings say little about the length: from 30 to 120 mm the evidence is nearly the same. Only 240 mm is clearly worse, by a factor of about 20. Here is the map with 120 mm:

```python
field = SurfaceField(pipe, 120, 0.6)
wall = field.predict(places, list(readings.values()), 0.05, mean=None)
spread = wall.deviations()


def angles(k):
    x, y, z = pipe.points[k]
    bend, turn = math.atan2(y, x), math.atan2(z, math.hypot(x, y) - 100)
    return f"{math.degrees(bend):.0f} degrees along, {math.degrees(turn) + 0.0:.0f} around"


thin = min(range(len(spread)), key=wall.values.__getitem__)
blind = max(range(len(spread)), key=spread.__getitem__)
print(f"thinnest: {wall.values[thin]:.2f} +- {spread[thin]:.2f} mm at {angles(thin)}")
print(f"least known: {wall.values[blind]:.2f} +- {spread[blind]:.2f} mm at {angles(blind)}")
```

```text
thinnest: 4.57 +- 0.22 mm at 50 degrees along, 11 around
least known: 5.92 +- 0.52 mm at 0 degrees along, -67 around
```

"Is the wall thinner than 4.3 mm somewhere?" is not a question about one place. Random fields that agree with the readings answer it:

```python
count = 1000
below = sum(min(wall.sample(seed)) < 4.3 for seed in range(count)) / count
at_place = 0.5 * math.erfc((wall.values[thin] - 4.3) / spread[thin] / math.sqrt(2))
print(f"at the thinnest place of the map {at_place:.0%}, somewhere {below:.0%}")
```

```text
at the thinnest place of the map 11%, somewhere 40%
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/wall-of-an-elbow-dark.png"><img alt="Unrolled wall of a pipe elbow as a map: the thickness falls towards the middle of the outside, sixteen readings are spread over the surface" src="../images/guides/wall-of-an-elbow.png"></picture>

*The wall of the elbow, unrolled, with its thickness in mm from 16 readings (dots). It is thinnest at the cross: 4.57 mm with a standard deviation of 0.22 mm. Inside of the dashed lines at both ends the
standard deviation is larger than 0.4 mm; the largest one is 0.52 mm.*

## 6. The parts of a flow

A flow along the edges, like a current that was measured in a wall, has three parts ([EQ-NUM-SURFHODGE-001]): the slope of a potential, which runs from sources to sinks; whirls; and circulation around a handle or between
two borders, which has neither sources nor whirls and is still not zero.

```python
from uncertis.numerics.surfaces import circulations, edge_flow, flow_parts

speeds = []
for x, y, z in pipe.points:
    away = math.hypot(x, y)
    turn = math.atan2(z, away - 100)
    out = (x / away, y / away)
    # One part along the bend, one around the pipe.
    round_ = (-math.sin(turn) * out[0], -math.sin(turn) * out[1], math.cos(turn))
    speeds.append((-2.0 * out[1] + round_[0], 2.0 * out[0] + round_[1], round_[2]))
parts = flow_parts(pipe, edge_flow(pipe, speeds))
print("slope {:.1%}, whirls {:.1%}, circulation {:.1%}".format(*parts.shares))
print(f"independent circulations: pipe {len(circulations(pipe))}, "
      f"ball {len(circulations(TriangleSurface.sphere(1)))}, "
      f"ring {len(circulations(TriangleSurface.torus(2.0, 0.5, 9, 6)))}")
```

```text
slope 78.5%, whirls 3.2%, circulation 18.2%
independent circulations: pipe 1, ball 0, ring 2
```

The number of circulations is not found with a tolerance. It follows from the numbers of handles and borders ([EQ-NUM-SURFHODGE-002]).

## Common pitfalls

- **The triangles are not the part.** All results belong to the triangles. Refine the mesh and look how far they move.
- **Thin triangles.** Angles near a half turn make the operator inaccurate and slow. Distances and missing angles do not suffer.
- **A surface may cross itself.** This is not checked.
- **Units.** STL files have none. The length of a field has the unit of the file.
- **A length that is shorter than the triangles.** The field cannot show it. The largest edge should be at most a third of the length.
- **Borders.** Near a border the standard deviation of a field is larger than the given one. If this is wrong for the part, use `even=True`.

## What it costs

| Task | Time |
|---|---|
| Read and check a file with 1,280 triangles | 7 ms |
| Distances from one point, 672 points | 0.13 s |
| Distances from one point, 2,562 points | 1 s |
| Nine tones of 642 points | 3 s |
| Map from 16 readings with all deviations, 672 points | 1 s |
| 1,000 fields that agree with the readings | 4 s |

All times are for pure Python on one core.

## What each word means

| Word | Meaning |
|---|---|
| border | an edge with a triangle on one side only |
| handle | a hole that a ring has and a ball has not |
| missing angle | what the angles at a point lack to a full turn |
| tone | a function that the Laplace operator multiplies by a number |
| random field | a random number at every point, with a rule how neighbours belong together |
| evidence | how probable the readings are under a model |
| circulation | a flow without sources and whirls that runs around a handle or between two borders |

## Reference

- API: [`uncertis.numerics.surfaces`](../api-reference.md), [`uncertis.stats.processes`](../api-reference.md)
- Equations: [EQ-NUM-SURFACE-001] to [EQ-NUM-SURFACE-003], [EQ-NUM-SURFLAP-001] to [EQ-NUM-SURFLAP-003], [EQ-NUM-SURFDIST-001], [EQ-NUM-SURFHODGE-001], [EQ-NUM-SURFHODGE-002],
  [EQ-PROC-SURFFIELD-001], [EQ-PROC-SURFFIELD-002] in the [equation registry](../equation-registry.md)
- Sources: [REF-MEYER-ETAL-2003] for curvature, [REF-DZIUK-1988] for the operator, [REF-MITCHELL-MOUNT-PAPADIMITRIOU-1987] and [REF-XIN-WANG-2009] for distances, [REF-LINDGREN-RUE-LINDSTROM-2011] for fields
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [curves and surfaces](curves-and-surfaces.md) with a formula, [shape of sets](shape-of-sets.md), [random processes and fields](stochastic-processes-and-random-fields.md)
