# ADR-0700: Recorded programs become straight code when they are used often

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0619

## Context

`trace_program` records the operations of a function. The library evaluates such recordings
in optimal control, in the search for equilibria and periodic orbits, in geometric
integrators, in regression models and in many tests of derivatives. `Program.evaluate` goes
through the list of operations and compares the name of each one with the known names. For
plain numbers this takes 180 ns per operation, about ten times as long as the operation.

For intervals the translation of a program into one function exists already
(`numerics.verified.compiled`, ADR-0669).

## Decision

1. `Program.evaluate` counts its evaluations with plain floats. After 30 of them the program
   is translated into one Python function, one line per operation. An operation whose result
   is used once, by the operation right after it, is written into that line.
2. The function performs the same operations in the same order. So its results have the same
   bits and types, and the same operation raises the same error. Integers, dual numbers,
   series and intervals keep going through the list.
3. Why 30: the translation takes about as long as 30 evaluations by the list. With this rule
   a program never costs more than twice as much as with the better of the two ways, however
   often it is evaluated [EQ-AD-GRAPH-002].
4. Programs with more than 50,000 operations are not translated. The compiler of Python needs
   about 2 kB of memory per operation.
5. The function is not part of a pickle or a copy.

## Consequences

Times per evaluation in microseconds, Python 3.13:

| Program | Operations | By the list | Straight code | |
|---|---:|---:|---:|---:|
| A coupled function of 12 variables | 178 | 32 | 2.3 | 14 |
| The Hessian of the same for 8 variables | 397 | 44 | 7.3 | 6 |

The Hessian gains less because it has 64 results and more intermediate values that are used
several times.

5,542 random programs with every operation, also at zeros, infinities and missing numbers,
gave the same bits, types and error messages both ways, on Python 3.13; 5,526 others on 3.11.
