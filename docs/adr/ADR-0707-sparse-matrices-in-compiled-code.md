# ADR-0707: Sparse matrices in compiled code

- Status: Accepted
- Date: 2026-12-27
- Builds on: ADR-0427, ADR-0459, ADR-0701

## Context

The sparse solvers carry fields on surfaces, pose graphs, weak forms of differential equations and
the interior-point method for sparse problems. The factor of a grid with 1,600 points and one
solution take 73 ms, one product of a matrix with 3,600 unknowns and a vector 1.6 ms. Most of
that is spent on finding the next index, not on the sums.

The sums themselves are sequential by contract [EQ-LINALG-SPARSE-002]: terms are added in the
order of the entries, starting from 0.0. The result of another order would have other bits.

## Decision

1. **Functions of plain arrays.** The loops were inside methods and between the fields of result
   classes. They are now private functions of pointers, indices and values, and each of them has
   one kernel: the two products, the change between rows and columns, the upper triangle of a
   permuted matrix, the reverse Cuthill-McKee ordering, the elimination tree, the pattern and the
   layout of the factor, the values of `L L'` and of `L D L'`, and the triangular solves.
2. **Every place is checked before it is used.** A wrong index in Python raises an error or
   reads another element. In C it would read foreign memory. So the kernels load all pointers and
   indices first and step aside if one lies outside, if pointers shrink, if a tree leads past the
   row, if a node is reached twice or never, or if a column has no room.
3. **No sum changes its order.** The kernels do one operation after the other, as Python does.
4. **The minimum-degree ordering stays in Python.** It works with sets and a heap; its result
   depends only on the pattern, and it is meant for matrices of moderate size.
5. **Two shortcuts for everybody.** A matrix whose transpose has the same arrays is symmetric
   without a comparison entry by entry, and the ordering inside a factorization does not check the
   matrix a second time.
6. **The check of vectors in `linalg.operators` has a kernel**, because every product with an
   operator passes it twice.

## Consequences

Microseconds on the machine of ADR-0701, Python 3.13, for the five-point grid with n points:

| Work | n = 100 | 1,600 | 6,400 |
|---|---:|---:|---:|
| Product with a vector, Python | 32.4 | 623 | 2,708 |
| with the kernel | 4.4 | 86.0 | 407 |
| Factor with its ordering, Python | 931 | 63,080 | 747,419 |
| with kernels | 99.2 | 5,116 | 53,822 |
| Factor with a known pattern, Python | 603 | 54,527 | 701,770 |
| with kernels | 66.4 | 3,558 | 39,120 |
| Solution, Python | 103 | 5,242 | 40,330 |
| with the kernel | 14.3 | 458 | 4,226 |

- The gain is 7 for products and 9 to 18 for factors. A good part of the rest is the creation of
  Python numbers for the 350,000 entries of the factor.
- Random campaigns, ordinary and with one spoiled argument, found four cases in which a kernel
  answered and Python did not, or answered something else: a place that occurs twice in a row, a
  search in a graph without symmetry that ends at a numbered node or leaves a node out, and a
  negative tolerance. None of them can come from the public functions, which check their input.
  The kernels step aside there now, `tests/test_kernel_sparse.py` keeps the cases, and 3.5 million
  further calls showed no difference.
