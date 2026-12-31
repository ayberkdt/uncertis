# ADR-0713: Squares and cubes without the power function

- Status: Accepted
- Date: 2026-12-28
- Builds on: ADR-0701, ADR-0706

## Context

`x**2` is the most common power in right-hand sides, densities and kernels. Python hands it to the
function `pow` of the system, and so did the kernels. An evaluation of the three-body problem contains
five squares and cubes.

The product is not a substitute. `pow` does not round correctly: among 3 billion random numbers its
square differs from the rounded product 2,022,207 times. The kernels promise the bits of Python.

## Decision

1. **Form the power and its error.** For a moderate `x` the module computes `p`, the exact square or
   cube rounded once, and the distance `e` of the exact power from `p`, in units in the last place.
2. **If `e` is at most 0.45, the result is `p`, and `pow` is not called.** Take a function whose error
   is below 0.55 units. `p` is not a power of two, so all doubles near the exact power are multiples of
   one unit. Every double other than `p` is at least `1 - e`, that is 0.55 units, away from the exact
   power. So the function returns `p`.
3. **Only where the error of `pow` is documented.** The source of the GNU C library gives 0.54 units
   as the worst case, unchanged from version 2.29 to 2.42 [REF-GLIBC-POW]. The module looks at the
   version of the library when it is loaded. With another library or another processor it calls `pow`,
   and so it does for the rest of the numbers: about one in ten.
4. **A sample is compared when the module is loaded.** If one square or cube differs from Python's, the
   quick way is switched off.

The promise rests on what the library says about itself, not on a proof about its code.

## Evidence

`python tools/kernel_checks.py powers --millions 3000` compared 6 billion results on glibc 2.39:

| | Answered without `pow` | Wrong | Rounded product differs from `pow` | Largest error of `pow` |
|---|---:|---:|---:|---:|
| squares | 91.0 % | 0 | 2,022,207 | 0.5085 units |
| cubes | 90.9 % | 0 | 2,068,246 | 0.5087 units |

The third number shows that the comparison can find a difference. The tests also use squares and
cubes of integers that lie exactly between two doubles.

## Alternatives

- **`x * x`.** Other bits at every 1,500th number.
- **A power function of our own.** The library in use would still decide what Python returns.
- **A limit of 0.4.** It leaves more room, but one number in five needs `pow` then, and the processor
  guesses wrong more often which way it goes. A square took 8.4 instead of 5.7 ns.

## Consequences

- In a loop over random numbers a square takes 5.7 ns instead of 11.5 ns, a cube 8.4 ns.
- 500 steps of the classical method for three bodies take 1.6 times as long with the quick way switched
  off.
- The quick way is not used on macOS and Windows and with musl, whose documentation gives no such
  bound. The results there are right as well.
