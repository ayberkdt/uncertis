# ADR-0741: Recorded functions with math, with many paths and with tiny powers

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0715, ADR-0721

## Context

Three kinds of recorded functions were slower than they should be, or slower than without a record:

- A function that is written with `math.exp` is recorded, because a copy with `admath` is followed. But dual numbers went to the function itself, which refuses them. So `integrate_stiff` had no exact derivative of it
  and fell back on differences.
- At most 64 paths are kept. A point on another path was recorded all the same, and the record was thrown away. This costs a hundred times as much as the call of the function.
- The compiled module leaves some operations to Python, for example a power that is too small to be a double. It returned the same answer as for a path that is not known. So the point was recorded again, every
  time.

## Decision

1. **Numbers that a function refuses go to its copy.** If the function raises a `TypeError` for dual numbers, the copy with `admath` is called, now and from then on. Functions that take dual numbers are called as
   before.
2. **If there is no room for another path, the function is called and nothing is recorded.**
3. **The compiled module says whether a record may hold.** `False` still means that no path fits. `True` means that Python has to perform an operation. Then the translation of the record to Python gives the result.

## Evidence

| Task | Before | Now | Without a record |
|---|---:|---:|---:|
| Stiff reaction whose speed is `math.exp` of the temperature | 14.8 ms | 1.0 ms | 14.8 ms |
| Diffusion between 20 cells whose speed depends on the direction of the flow | 331 ms | 101 ms | 102 ms |
| A decay with a twelfth power near 10⁻³⁶⁰ | 0.84 ms | 0.24 ms | 0.23 ms |

The first line contains the gain of ADR-0743. The functions of the user are called 11 times instead of 904 times in a system with a power that vanishes. Three planted errors in Python and one in C are
found.

## Consequences

- The solution of a stiff system with a recorded function that uses `math` has other last digits than before, because its derivative is exact now. `exact_jacobian` says so.
- Recorded functions with `math` can be used wherever dual numbers are formed, for example with `jacobian`.
