# ADR-0767: Numbers with derivatives are no keys of a cache

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0065, ADR-0069, ADR-0721, ADR-0766

## Context

Dual numbers, variables of the reverse mode and truncated series were equal if their values were, and had the hash of the value. `functools.lru_cache` therefore took one for another. The gradient of `area(x[0]) + x[1]`, with a cached function `area`, was `(3.14, 1)` at `(2, 1)` and then `(0, 1)` at `(2, 5)`: the cache returned the number of the first call, whose derivatives belong to another differentiation. After that the function also returned a dual number for plain floats. A cache is common in models that share a slow part between several outputs.

## Decision

1. **`hash()` of these numbers raises `AutodiffUnsupportedError`.** So they cannot be keys of a cache, a dictionary or a set. Methods with a fallback take differences, all others raise the error, which says what to do. Followed numbers of a recording have refused this since ADR-0715.
2. **A copy by `with_admath` has caches of its own.** A function behind `lru_cache` or `cache` gets a new cache for every use of the copy. Floats are found there by their value, and numbers with derivatives by their identity, also inside of tuples. So a recursion that is only possible with a cache stays possible.

## Evidence

- A basis spline of degree 40 by the recursion of de Boor takes 861 calls with derivatives, as many as for floats, and 2^40 without a cache.
- A function with a cache is recorded now. Until now its record was refused.
- Two mutants are found: one gives the numbers their old hash, the other lets a copy share the cache of the function.

## Consequences

- `x in {0.0, 1.0}` raises an error for these numbers. `x in (0.0, 1.0)` compares and works.
- A method of an object with a cache is not reached by a copy and is refused.
