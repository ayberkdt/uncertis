# ADR-0744: Taylor models of different orders

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0619

## Context

A Taylor model is a polynomial up to some order with an interval for everything else, and its bounds are proved. Series of different orders can be combined: the result has the smaller order, because nothing is
known about the terms above it. For a model this is not enough. The terms of the other operand above this order are known, and they were dropped without going to the interval.

The square of a variable between -1 and 1 as a model of order six, times the same square as a model of order two, is `s⁴`. The result was a model that claimed values between -2·10⁻¹⁵ and
2·10⁻¹⁵. At the end of the box the product is one. Sums and differences had the same error; divisions had it through the product. Whoever used one order for all models was not affected.

## Decision

Before two models are combined, both get the smaller order. The bound of the terms above it goes to the remainder of the model that had them.

## Evidence

- 150 random pairs of models with orders from zero to six: sums, differences and products contain the exact values, which are formed in rational arithmetic, at 750 points. The code before this change fails at once.
- No function of the library combines models of different orders: in 115 modules of tests, all 1,460,433 operations with two models had the same order on both sides. So no other result was wrong.

## Consequences

- The remainder of such an operation is as large as the terms that the smaller order cannot hold. Models with the same order are sharper.
- A model does not know its box. The documentation says now that models of different boxes must not be combined.
