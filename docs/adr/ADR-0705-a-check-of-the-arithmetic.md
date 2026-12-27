# ADR-0705: Proofs refuse to start on an arithmetic that is not as assumed

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0619, ADR-0701
- Experimental: `core.check_arithmetic`, `core.require_arithmetic`

## Context

The bounds of `numerics.verified` are proved for IEEE 754 arithmetic: 53 digits, rounding to
nearest, and numbers below `2^-1022` that lose digits but do not vanish. A processor can also
work otherwise. It has switches for the direction of rounding and for replacing very small
numbers by zero. They hold for a thread, and any compiled library can turn them.

This happens in practice. Until version 12, GCC added start code to every shared library that was
linked with `-ffast-math`. The code turned the two switches for small numbers as soon as the
library was loaded, for the program that loaded it. The
[release notes of GCC 13](https://gcc.gnu.org/gcc-13/changes.html) say that it no longer does so.
Libraries built before are still in use.

No error appears. With results below `2^-1022` replaced by zero, the product of the interval
`[1e-160, 1e-160]` with itself gets bounds that do not contain `1e-320`. That is a proof of
something false.

## Decision

1. `core.check_arithmetic()` does a dozen operations with known results and returns a report with
   everything that differs [EQ-NUM-ARITH-001]. It needs half a microsecond.
   `core.require_arithmetic()` raises `UnsoundArithmeticError` instead.
2. The functions of `numerics.verified` that return a proof call it first. The constructor of
   `Interval` does three of the operations. All other packages that prove bounds start from one of
   the two.
3. The compiled kernels make the same test when they are loaded, plus one for fused operations, and
   are not used if it fails (ADR-0701).
4. Ordinary functions do not check. Their results change in the last digits only, except for very
   small numbers, and the check would cost more than many of them.

## Consequences

- Each of the switches is turned in a test, by the functions that the C library has for it: three
  directions of rounding and both kinds of lost small numbers. Every one is found, and no function
  returns a proof.
- Creating an interval takes 0.1 microseconds more. Operations on intervals do not check.
- A switch that is turned in the middle of a proof is not found.
- The check looks at one thread. It says nothing about others.
