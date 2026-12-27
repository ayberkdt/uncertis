# ADR-0681: The gamma function has derivatives of every order in all tools

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0065, ADR-0069, ADR-0620

## Context

`lgamma` and `digamma` could be differentiated once or twice. `trigamma` of a dual number raised an error, recorded programs and truncated series refused all
three functions, and differential equations with them could not be integrated by Taylor series. So everything with gamma, beta, Dirichlet or negative
binomial laws was cut off from second and higher derivatives, from recorded programs and from geometry.

## Decision

1. `polygamma(order, x)` is a public function for `x > 0`. The argument is raised until twelve terms of the asymptotic series are exact.
2. `admath.polygamma` has rules for dual numbers and reverse mode. The refusals of `trigamma` are gone.
3. Recorded programs keep `lgamma` and one operation `polygamma` with the order as data. `digamma` and `trigamma` are recorded as its orders zero and one.
4. Truncated series are composed with the Taylor series of the function. Taylor recurrences carry the powers of the change of the argument, because the slopes of these functions
   never close.
5. Interval and affine arithmetic still refuse these functions. A proved enclosure is another task, and a wrong one would be worse than none.

## Consequences

- Three tests that expected the refusals now check the values.
- The cost of a recurrence of order `k` grows with `k^2` per step instead of `k`. For the usual order of 20 this is not noticed next to the rest.
