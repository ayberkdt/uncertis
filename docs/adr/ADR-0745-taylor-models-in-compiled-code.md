# ADR-0745: Taylor models and power series in compiled code

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0619, ADR-0701, ADR-0744

## Context

Certified means, verified flow maps and expansions of flows consist of thousands of products of truncated power series. For a Taylor model every product also needs a proved bound for what it leaves out: the terms above the
order, the rounding errors, and the products with the old bounds. All of this ran in Python, about 0.4 ms for 23 operations with polynomials of degree six in three variables.

## Decision

1. **The arithmetic works on numbers, not on objects.** Here a model is a tuple: the places of its monomials, their coefficients, and both ends of its remainder. `numerics/verified/_models.py` has one function each for the
   bound of a polynomial, products, sums, and products and sums with an interval. They are the definition, and each has a kernel with the same bits. The class `TaylorModel` only calls them.
2. **The product of two series has a kernel of its own**, for models and for all other series with floating coefficients. Series with exact fractions stay in Python.
3. **The table of a basis is made for the kernels when one of them misses it.** It says for each pair of monomials which one is their product. So the first product with a new monomial runs in Python.
4. The interval arithmetic of the kernels is in one place, `native/enclosures.h`.
5. A basis is copied and stored without its tables. The copy, also one in another process, is the shared basis of the same size.
6. The bound of a polynomial takes the variables in their order. Until now it took them in the order of a Python set, which is another one if there are more than eight.

## Evidence

Shortest times of the state before this change and the present one, measured in turn on CPython 3.13:

| Work | Before | Now | Gain |
|---|---:|---:|---:|
| `verified/taylor_products`, the case of the plan | 0.378 ms | 0.064 ms | 5.9 |
| The same without kernels | 0.608 ms | 0.433 ms | 1.4 |
| Flow map of a pendulum, degree four, with proved errors | 45.5 ms | 6.4 ms | 7.1 |
| Certified mean with 5,001 models | 7.0 s | 3.2 s | 2.2 |
| Expansion of a function of three variables to order eight | 0.334 ms | 0.168 ms | 2.0 |
| Flow of a pendulum to order five, 20 steps | 7.4 ms | 4.4 ms | 1.7 |

- 2,600 random calculations with models and series, and 360 results of flows, expansions, certified bounds, normal forms, manifolds and safety proofs have the same bits with the kernels, without them, in the checked mode, and
  in the code before. The only difference are last bits of bounds with nine variables.
- All operations with 300 random pairs of models contain the exact values, which are formed in rational arithmetic, at 1,200 points of the box and at the ends of both remainders. Many of the points are corners.
- Eleven planted errors in C and nine in Python are found.
- A stored series in four variables of order ten takes 2.7 kilobytes instead of 119.

## Consequences

- Nothing has to be changed to get the gain. A calculation with few products and many different bases gets less of it.
- For a basis with more than 4,096 monomials, series with few terms are multiplied in Python, which is faster there.
