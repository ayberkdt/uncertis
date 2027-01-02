# ADR-0739: Sparse factors without symmetry, and orderings, in compiled code

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0707, ADR-0712

## Context

`sparse_lu_factor` ran in Python except for the loops over patterns that sparse Cholesky factors have in common with it. One matrix with 900 rows took 98 ms: 40 for the
elimination and most of the rest for the order of the columns, which is found by minimum degree on the pattern of `A'A`. The order was looked for with sets of Python, in a copy of the code
that symmetric matrices use.

The kernel for minimum degree kept a sorted list of neighbours for every node. In the graph of `A'A` most nodes have many neighbours soon, and every elimination merged long lists.

## Decision

1. **Four functions are the definition, and a kernel stands behind each of them**: the matching that finds a structurally singular matrix, the pattern of `A + A'` or `A'A`, the elimination with
   its choice of pivots, and the solution with both factors or their transposes. They take arrays and return arrays. The object `SparseLUFactorization` is made from
   these as before.
2. **One implementation of every ordering.** The orders `"rcm"` and `"min_degree"` are those of `sparse_factorization`, which already have kernels. The copies in `sparse_lu` are gone. The orders are the
   same.
3. **Minimum degree has one bit for every pair of nodes, up to 8,192 nodes** (8 MB). Joining the neighbours of a node is then an operation on whole words, and its degree is a count
   of bits. Larger graphs keep the lists.
4. The reach of a column, which says in which order the earlier columns are used, is found by the same search in both languages. So the sums are formed in the same order and have the same bits.

## Evidence

| Case | Before | Now | Gain | Before, no kernels | Now, no kernels | Gain |
|---|---:|---:|---:|---:|---:|---:|
| `sparse/lu_900` | 89.0 ms | 3.54 ms | 25 | 135 ms | 80 ms | 1.7 |

- 3,000 random matrices, among them singular ones, with all orders, both patterns and several thresholds: factors, permutations, reports and refusals are the same as before, bit for bit.
- 1,500 random graphs: the same orders as before.
- For 60 random matrices the residual of the solution is formed in rational arithmetic; it is below `1e-14`.
- Nine planted errors in C are found: in the choice of pivots, the order of the columns, the matching, the pattern and the degrees.

## Consequences

- The last digits of factors and solutions stay as they are.
- Eliminations with numbers that leave the range of floats are repeated in Python, which then raises the same error.
