# How Do You Choose Among Many Designs?

A minimizer answers one question about one smooth function. Choices in practice are often different. An instrument flies or stays on the ground, and half of it is of no use. A beam shall be light and stiff, and nothing is both. A simulation returns numbers with kinks, and nobody has its derivatives. This guide shows
what to do in each of these cases, and which of the answers are proved:

- which parts are chosen when they cannot be split,
- what "best" means for two goals that conflict,
- how designs with limits are found along the whole front of compromises, and
- how a function is minimized that has nothing but values.

The tools are in `numerics.optimize`. The decisions are recorded in [ADR-0689](../adr/ADR-0689-whole-numbers.md) and [ADR-0690](../adr/ADR-0690-several-goals-and-rough-functions.md), the derivations in the
[derivations](../research/information-and-geometry/derivations.md).

## 1. Which instruments fly?

Eight instruments want to go on a satellite that can carry 50 kg of them and has 110 W. Each has a worth that the scientists agreed upon, and the spectrometer is useless without the camera:

```python
from uncertis.numerics.optimize import solve_integer_program

names = ["camera", "spectrometer", "radar", "radiometer", "magnetometer", "receiver", "lidar", "counter"]
mass = [12.0, 8.5, 21.0, 6.0, 2.5, 3.0, 16.0, 4.5]
power = [18, 22, 65, 10, 3, 8, 50, 6]
worth = [9, 7, 13, 5, 2, 4, 10, 3]
needs = [-1, 1, 0, 0, 0, 0, 0, 0]
problem = {
    "cost": [-w for w in worth],
    "bounds": [(0, 1)] * 8,
    "less": ([mass, power, needs], [50, 110, 0]),
}
split = solve_integer_program(**problem, whole=[])
best = solve_integer_program(**problem)
print(f"if parts could be split: worth {-split.value:.1f}, with {split.x[6]:.2f} of a lidar")
print(f"whole instruments: worth {-best.value:.0f}, {best.status}, {best.cases} linear programs")
print("on board:", ", ".join(n for n, x in zip(names, best.x) if x))
```

```text
if parts could be split: worth 38.4, with 0.84 of a lidar
whole instruments: worth 36, optimal, 7 linear programs
on board: camera, radar, radiometer, magnetometer, receiver, counter
```

Leaving out the lidar that does not fit completely gives a worth of 30. The best choice is a different one: it takes the radar and drops the spectrometer. That is why rounding is no method.

The answer is proved. Every case is a linear program, and its prices give a bound that holds for all whole numbers in this case, rounding errors included ([EQ-OPT-INT-001]). A case whose bound is worse than a known choice is dropped, and in the end none is left. If the search is stopped early, `bound` says how much better
an unknown choice could be.

Unknowns that are not in the list `whole` may have any value. Fixed costs are written with both kinds: `hours <= 300 * open`, with `open` equal to zero or one.

## 2. Is there one best choice?

The limit of 50 kg came from somewhere. Every kilogram costs money, so the question has two goals. One can look at all packages here, because there are few:

```python
from itertools import product

from uncertis.numerics.optimize import front

packages = [
    p for p in product((0, 1), repeat=8)
    if p[1] <= p[0] and sum(a * b for a, b in zip(power, p)) <= 110
]
goals = [(sum(a * b for a, b in zip(mass, p)), -sum(a * b for a, b in zip(worth, p))) for p in packages]
sensible = sorted({goals[i] for i in front(goals)})
weighted = {min(goals, key=lambda g: price * g[0] + g[1]) for price in [k / 1000 for k in range(1, 3000)]}
print(f"{len(packages)} packages, {len(sensible)} of them sensible, {len(weighted)} found by weights")
```

```text
127 packages, 26 of them sensible, 8 found by weights
```

A package is sensible if no other one is as light and worth more, or lighter and worth as much ([EQ-OPT-GOALS-001]). The usual way out is one goal with a price per kilogram. It finds only the corners of the front, whatever the price is, and misses most of the sensible choices.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/packages-of-instruments-dark.png"><img alt="Worth of all packages of instruments against their mass: the sensible ones form a staircase, and only a few of its steps can be found with a price per kilogram" src="../images/guides/packages-of-instruments.png"></picture>

*All 127 packages that the power allows. 26 of them are sensible, and only 8 of these are the best for some price per kilogram.*

## 3. A front that cannot be listed

A box beam, two metres long, carries 5 kN at its tip. Its height, width and wall can have any value within the bounds. It must not yield, and its walls must not buckle:

```python
from uncertis.numerics.optimize import dominated_volume, minimize_goals

def stiffness(x):
    h, b, t = (v / 1000 for v in x)
    return (b * h**3 - (b - 2 * t) * (h - 2 * t) ** 3) / 12

def beam(x):
    h, b, t = (v / 1000 for v in x)
    area = b * h - (b - 2 * t) * (h - 2 * t)
    return 2700 * 2 * area, 1000 * 5000 * 2**3 / (3 * 70e9 * stiffness(x))

def limits(x):
    stress = 5000 * 2 * x[0] / 2000 / stiffness(x)
    return stress / 150e6 - 1, x[1] / x[2] - 40, x[0] / x[2] - 80

box = [(50, 250), (30, 200), (1.5, 10)]
found = minimize_goals(beam, box, limits=limits, seed=1)
for design, (kilograms, sag) in list(zip(found.designs, found.goals))[::12]:
    print(f"{kilograms:5.1f} kg, {sag:4.1f} mm: " + " x ".join(f"{v:.1f}" for v in design))
again = [minimize_goals(beam, box, limits=limits, seed=s) for s in (2, 3)]
print("volumes:", ", ".join(f"{dominated_volume(f.goals, (60, 60)):.0f}" for f in [found, *again]))
```

```text
  7.2 kg, 29.5 mm: 193.3 x 84.4 x 2.4
  9.4 kg, 16.9 mm: 224.3 x 91.8 x 2.8
 12.6 kg,  9.7 mm: 250.0 x 126.0 x 3.2
 19.6 kg,  5.8 mm: 250.0 x 174.2 x 4.4
 30.1 kg,  3.7 mm: 250.0 x 200.0 x 6.4
volumes: 2894, 2884, 2886
```

Every line is a different answer to "what is the best beam", and the choice between them belongs to the person who pays for the kilograms. Light beams are as high as the walls allow, heavy ones become wide.

The population spreads over the front because the member goes that contributes the smallest volume of its own ([EQ-OPT-GOALS-003]). Designs beyond a limit go first. Nothing here is proved. The last line is the check that one can do: two more seeds reach the same volume within 0.4 %.

## 4. Nothing but values

Twelve waves are fitted to sixty readings, and some of these are wrong by far. The sum of the absolute errors forgives them, but it has kinks. A cloud of points needs no derivatives. It moves to where the good points are and learns the shape of the valley from them ([EQ-OPT-EVO-001], [EQ-OPT-EVO-002]):

```python
import math
from random import Random

from uncertis.numerics.optimize import evolve, minimize_nelder_mead

def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))

def problem_with(size):
    rng = Random(3)
    rows = [[math.cos(math.pi * k * j / 60) for k in range(size)] for j in range(60)]
    truth = [rng.uniform(-2, 2) for _ in range(size)]
    readings = [
        dot(r, truth) + rng.gauss(0, 0.05) + (rng.uniform(1, 3) if j % 9 == 4 else 0)
        for j, r in enumerate(rows)
    ]
    return rows, readings

def proved(rows, readings):
    count, size = len(rows), len(rows[0])
    less, right = [], []
    for j, (row, y) in enumerate(zip(rows, readings)):
        error = [-1.0 if i == j else 0.0 for i in range(count)]
        less += [[*row, *error], [*(-v for v in row), *error]]
        right += [y, -y]
    bounds = [(-10, 10)] * size + [(0, 50)] * count
    return solve_integer_program([0] * size + [1] * count, bounds=bounds, whole=[], less=(less, right)).bound

for size in (3, 12):
    rows, readings = problem_with(size)
    total = lambda x: math.fsum(abs(dot(r, x) - y) for r, y in zip(rows, readings))
    cloud = evolve(total, [0] * size, 1.0, seed=1)
    simplex = minimize_nelder_mead(total, [0] * size, max_evaluations=100_000)
    print(f"{size:2d} waves: least possible {proved(rows, readings):.5f}, "
          f"cloud {cloud.value:.5f} ({cloud.evaluations} evaluations), "
          f"simplex {simplex.value:.5f} ({simplex.evaluations})")
```

```text
 3 waves: least possible 17.94629, cloud 17.94629 (1659 evaluations), simplex 17.94629 (1083)
12 waves: least possible 17.94652, cloud 17.94652 (6831 evaluations), simplex 17.94830 (13049)
```

For three unknowns the search with a simplex is cheaper. For twelve it stops before the bottom of the valley, and the cloud reaches it with fewer evaluations.

The first number of every line is worth a second look. This function hides a linear program, and the linear program proves in a tenth of a second what both searches can only suggest. So look for structure first:

| The problem | The tool | The answer |
|---|---|---|
| linear, some unknowns whole | `solve_integer_program` | proved |
| sums of products of powers | `minimize_posynomial` | proved |
| smooth, with or without limits | `minimize_bfgs`, `minimize_interior_point` | a valley near the start |
| two or three goals | `minimize_goals` | compromises, not proved |
| kinks, noise, many valleys | `evolve`, with `restarts` | the best valley that was found |

## Common pitfalls

- **Large numbers as switches.** `hours <= 1e6 * open` makes the bounds useless. Take the largest number of hours that makes sense.
- **Bounds that are far too wide.** Integer programs need finite bounds, and tight ones save cases.
- **Volumes with different references.** They cannot be compared.
- **One run.** Populations and clouds depend on the seed. Run them again.
- **Unknowns with different units.** The cloud starts round. Scale the unknowns so that a third of the distance to the answer is about the same for all.
- **Many goals.** With five goals nearly every design is sensible, and the front helps nobody.

## What it costs

| Task | Time |
|---|---|
| 30 yes-or-no questions, 5 limits | 0.04 s |
| 50 yes-or-no questions, 20 limits, 2,869 linear programs | 1.5 s |
| Two goals, 60 designs, 10,000 evaluations | 0.5 s and the evaluations |
| Three goals, 60 designs, 20,000 evaluations | 4 s and the evaluations |
| Cloud with 12 unknowns, 7,000 evaluations | 0.2 s and the evaluations |

All times are for pure Python on one core. The number of linear programs can grow exponentially with the number of questions, and with every goal beyond the third the population becomes much slower.

## What each word means

| Word | Meaning |
|---|---|
| integer program | a linear program in which some unknowns must be whole numbers |
| bound | no answer is better than this |
| case | a part of the problem with narrower bounds |
| front | all choices that no other one beats |
| dominated volume | the volume of all goals that are worse than some point of the front |
| population | designs that are kept and improved together |
| covariance | here: size and direction of the cloud |

## Reference

- API: [`uncertis.numerics.optimize`](../api-reference.md)
- Equations: [EQ-OPT-INT-001], [EQ-OPT-INT-002], [EQ-OPT-GOALS-001] to [EQ-OPT-GOALS-003], [EQ-OPT-EVO-001], [EQ-OPT-EVO-002] in the [equation registry](../equation-registry.md)
- Sources: [REF-LAND-DOIG-1960] for the cases, [REF-DEB-ETAL-2002] and [REF-BEUME-NAUJOKS-EMMERICH-2007] for the front, [REF-HANSEN-OSTERMEIER-2001] for the cloud
- Measurements: [verification](../research/information-and-geometry/verification.md)
- Next: [geometric programs](geometric-programs.md), [optimization](../prerequisites/optimization.md)
