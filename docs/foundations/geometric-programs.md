# The Best Design When Costs Are Products of Powers

The mass of a beam is a product of its sides. Its stress and its deflection are products of powers of the sides, the load and the
modulus. The same holds for the pressure drop in a pipe, the drag of a wing and the time constant of a circuit. Problems of this kind have a
gift that ordinary nonlinear optimization has not: in the logarithms of the quantities they are convex. A design that cannot be improved
nearby cannot be improved at all. This guide shows how to

- write a design with its limits as formulas and find the best one, with a proof,
- read from the multipliers which limit costs most, and
- find the requirements that contradict each other.

The tools are in `numerics.optimize`. The decision is recorded in
[ADR-0676](../adr/ADR-0676-geometric-programs.md).

## 1. A bracket

A bracket of the length 0.5 m carries 2 kN at its end. Its section has the width `w` and the height `h`. It should be light, must not
yield, may bend by 1 mm, and the height is at most eight times the width, so that it does not tip:

```python
from uncertis.numerics.optimize import minimize_posynomial, positive_variables

LOAD, LENGTH = 2000.0, 0.5
STRENGTH, MODULUS, DENSITY = 160e6, 200e9, 7850.0


def bracket(bend=1e-3, slender=8.0):
    w, h = positive_variables("w", "h")
    return minimize_posynomial(
        DENSITY * LENGTH * w * h,
        [
            6 * LOAD * LENGTH / (w * h**2) <= STRENGTH,
            4 * LOAD * LENGTH**3 / (MODULUS * w * h**3) <= bend,
            h / w <= slender,
        ],
    )


design = bracket()
print(design.status, {name: f"{1000 * v:.1f} mm" for name, v in design.values.items()})
print(f"mass {design.value:.3f} kg, no design is lighter than {design.bound:.3f} kg")
for name, value in zip(("strength", "bending", "slenderness"), design.sensitivities):
    print(f"{name:>12}: {value:.3f}")
```

```text
optimal {'h': '79.5 mm', 'w': '9.9 mm'}
mass 3.103 kg, no design is lighter than 3.103 kg
    strength: 0.000
     bending: 0.500
 slenderness: 0.500
```

Formulas are written with `+`, `*`, `/` and `**`, limits with `<=` and `>=`. A limit has a sum of products on its smaller side and one
product on the larger side ([EQ-OPT-GP-001]).

## 2. What the limits cost

The last three numbers are the most useful part of the result. If a limit is loosened by one percent, the mass falls by as many percent as
its number says ([EQ-OPT-GP-002]). Here a better steel changes nothing. Twice the allowed bending saves much, until the strength
decides:

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/mass-of-a-bracket-dark.png"><img alt="Mass of the lightest bracket against the allowed bending: a falling line that becomes flat where the strength decides" src="../images/guides/mass-of-a-bracket.png"></picture>

*At 1 mm the bracket weighs 3.10 kg, at 2 mm it weighs 2.20 kg. From 1.99 mm on the bending does not matter any more.*

## 3. Requirements that contradict each other

Suppose the space allows a height of 30 mm only, and the mass must stay below 1.5 kg:

```python
w, h = positive_variables("w", "h")
limits = {
    "strength": 6 * LOAD * LENGTH / (w * h**2) <= STRENGTH,
    "bending": 4 * LOAD * LENGTH**3 / (MODULUS * w * h**3) <= 1e-3,
    "slenderness": h / w <= 8.0,
    "space": h <= 0.03,
    "mass": DENSITY * LENGTH * w * h <= 1.5,
}
design = minimize_posynomial(w * h, list(limits.values()))
print(design.status)
print("contradiction:", [name for name, v in zip(limits, design.sensitivities) if v > 0.0])
```

```text
infeasible
contradiction: ['bending', 'space', 'mass']
```

The product of the named limits, each to the power of its number, contains no quantity any more and is false. This is the proof. It
also says what to talk about: strength and slenderness play no part in the conflict.

## Common pitfalls

- **Everything is positive.** Quantities and factors must be larger than zero. A difference is no sum of products, but it can often
  be moved to the other side of a limit.
- **Sums belong to the smaller side.** `x + y <= 1` is of this kind, `x + y >= 1` is not.
- **A quantity that nothing limits runs away.** It is stopped at a factor of `1e108`, and the status is `"unbounded"`.
- **Whole numbers are not possible.** For a number of bolts solve without this condition and then try the neighbours.
- **`equals` sets two single products equal.** A sum cannot be set equal to anything here.

## What it costs

| Problem | Time |
|---|---|
| The bracket: 2 quantities, 3 limits | 2 ms |
| 8 quantities, 26 limits | 5 ms |
| 40 quantities, 140 limits with 4 products each | 0.15 s |

## Reference

- Equations: [EQ-OPT-GP-001], [EQ-OPT-GP-002] in the [equation registry](../equation-registry.md).
- Sources: [REF-BOYD-ETAL-2007] for the method and many examples, [REF-CHIANG-BOYD-2004] for the second problem.
- Related guides: [optimization](../prerequisites/optimization.md), [certified optimization](certified-optimization.md) for polynomials.
