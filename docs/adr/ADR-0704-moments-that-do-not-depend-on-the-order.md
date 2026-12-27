# ADR-0704: Sum, mean and variance that do not depend on order or blocks

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0350
- Experimental: `stats.descriptive.ExactMoments`

## Context

`run_blocks` returns the same results for every number of workers, because the blocks have fixed
seeds and a fixed tree adds them up. That holds as long as the blocks are the same. If the same
data are cut in another way, or arrive in another order, `RunningMoments.merge` rounds
differently, and the last digits change. The error is tiny, but the result cannot be compared
by equality any more, and nobody can tell rounding from a mistake.

## Decision

1. `ExactMoments` keeps the number of values, their exact sum and the exact sum of their squares
   [EQ-STAT-EXACT-001]. All three are integers of Python: every finite double is a multiple of
   `2^-1074`.
2. `merge` adds integers. So two states are equal whenever they come from the same values, and
   `==` compares them exactly.
3. Sum, mean, variance, standard deviation and standard error are formed from the integers and
   rounded once.
4. A list is converted in portions. The smallest value of a portion decides by which power of two
   all of them become integers, and the rest is done by functions of Python that run in C. A list
   that spans nearly the whole range of doubles takes a slower way.
5. The state can be written as JSON and read again. When it is read, `n sum x^2 >= (sum x)^2` is
   tested exactly.

It does not replace `RunningMoments`, which also has skewness, kurtosis and extremes and takes one
value at a time faster.

## Consequences

- 1,000 random divisions and orders of the same 2,000 values give one state. `RunningMoments` gives
  21 different variances for them.
- Time per value for a list of 200,000: 276 ns (Python 3.13) and 267 ns (3.11). `RunningMoments`
  needs 609 and 596 ns.
- With the compiled kernels (ADR-0701) 25 ns, on both versions. The kernel keeps the sums in
  pieces of 32 binary places, as the small superaccumulator of [REF-NEAL-2015] does, and returns
  the same integers.
- The state has a few hundred bytes for ordinary data and at most about 1 kB.
- The mean is the exact one, rounded once. `math.fsum(x) / len(x)` rounds twice and can differ in
  the last digit.
