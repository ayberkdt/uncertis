# ADR-0738: Sums that cancel, and lengths of vectors, with twice the digits

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0701, ADR-0730

## Context

A kernel adds the products of an inner product in eight lanes, keeps the errors of the additions, and tests whether the last digit is certain
([EQ-LINALG-EXACT-001](../equation-registry.md#eq-linalg-exact-001--an-inner-product-rounded-once-and-the-test-of-its-last-digit)). Where it is not, the sum was
formed without any error by the algorithm of `math.fsum`. For ordinary products this practically never happens. For vectors that are nearly orthogonal it
happens every time: the terms cancel to the last digits, and the exact sum takes 17 times as long as the test.

GMRES asks for such products all the time. For a matrix that is nearly symmetric most entries of its triangular matrix are rounding errors. The same holds for every
method that makes vectors orthogonal twice.

The length of a vector was formed as `math.hypot` does it, one square after the other. For 1,600 numbers this took 7 microseconds, half the time of a compiled step of the
method of conjugate gradients.

## Decision

1. **A second test with twice the digits.** The errors of the additions are added like the products, and the errors of these additions in plain arithmetic. This is again a rounded sum
   with a list of errors, so the same theorem and the same bound hold. Only what it leaves open, which are ties, zeros and sums that nearly are zero, is formed without any
   error. With fewer than 16 terms the first test is followed by the sum without any error at once, which takes less time there.
2. **Lengths in lanes, with a test.** The kernel knows the sum of the squares to about 32 digits, and so does the loop of Python. If all numbers within the errors of both round to
   the same double, it is the one that Python returns
   ([EQ-LINALG-EXACT-002](../equation-registry.md#eq-linalg-exact-002--the-length-of-a-vector-with-the-digits-of-the-interpreter)). Otherwise the loop of Python runs. Its
   two versions, for 3.11 and for 3.12 and later, stand in `native/exact.c`.
3. `numerics.linalg.norm` and the function that the iterative methods use have this kernel.

## Evidence

Time for one sum of products of nearly orthogonal vectors, and for one length, in nanoseconds:

| Terms | Sum without any error | With twice the digits | Length in one loop | Length in lanes |
|---:|---:|---:|---:|---:|
| 17 | 80 | 56 | 47 | 58 |
| 105 | 615 | 98 | 256 | 105 |
| 655 | 3,970 | 413 | 1,640 | 348 |
| 1,637 | 9,935 | 963 | 4,133 | 764 |

The last column contains the search for the largest number, which the loop needs as well. In Python `norm` takes 64 instead of 84 nanoseconds for two numbers and 1.5 instead of 5.9 microseconds for 1,000.

- `native/tests/verify.c` tries to refute both tests. Every sum of three numbers with 4 to 6 digits was tried: no wrong result, also with the smallest bound
  that the proof allows, and more than 50,000 wrong ones without a bound. Among three million random sums none is wrong. Of those that the first test leaves open, all are decided by
  the second one if their terms cancel up to the errors of the additions.
- A million lengths of whole numbers, for half of which the root is a tie or lies beside one, are compared with both loops and with the exact sum of the squares: none is wrong. The two loops of
  Python differ from each other in 2 percent of these cases. The test accepted none of them.
- Five new planted errors, such as a missing bound or a lost error, are found.

## Consequences

- Everything that forms lengths or makes vectors orthogonal in compiled code is faster, with the same digits.
- A sum of 16 or more terms that is exactly zero, or a tie, takes a little longer than before, because both tests are made in vain. For six terms the attempt with twice the
  digits takes 20 to 32 nanoseconds, and the sum without any error 11 to 19. With this attempt for all sums, products and factors of matrices with 6 to 30 rows were 5 to 13 percent slower.
- The bound for lengths grows with the square of the number of terms. For a million terms one length in a hundred is formed twice.
