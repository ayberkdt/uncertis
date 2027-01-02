# Errors of general matrices

How far are the eigenvalues, exponentials, roots and logarithms of the library from the exact ones? This page has the
answer for 10,000 matrices of each of ten kinds. The decision behind it is
[ADR-0765](../../adr/ADR-0765-matrices-against-ball-arithmetic.md).

## How it was measured

`tools/matrix_errors.py` draws the matrices, rounds them to doubles, and forms the reference for exactly these doubles.
Eigenvalues and exponentials are balls of the library Arb ([REF-JOHANSSON-2017](../../references.md#ref-johansson-2017)),
numbers with a bound that is proved to hold the exact value. Roots and logarithms are formed with 500 bits or more by
another method than that of the library, and then the square of the root and the exponential of the logarithm are compared
with the matrix.

```bash
python tools/matrix_errors.py --matrices 10000 --workers 2 --out errors.json   # needs python-flint, NumPy and SciPy
python tools/matrix_errors.py --page errors.json                               # writes the tables below
```

| Kind | What it is |
|---|---|
| random entries | independent normal numbers |
| different units | the same, with states whose units are up to ten powers of ten apart |
| equal eigenvalues | blocks of Jordan with a change of `1e-16` to `1e-4`, half of them turned |
| far from normal | triangles with entries of up to 1,000 beside eigenvalues near one, half of them turned |
| polynomials | matrices whose eigenvalues are the roots of a polynomial, often in a narrow group |
| rates of jumps | rates of a process that jumps between states |
| small whole numbers | entries of at most 1, 3 or 9; many of them are singular |
| springs and dampers | masses on a line, with periods that differ by powers of ten |
| rotations | products of rotations, times a number near one |
| nearly of rank one | a product of two columns with a small change |

The matrices have 2 to 10 rows. An error is counted in units of `n 2^-53` for `n` rows, relative to what a change of the
matrix by one such unit can cause:

- **`A = Q T Q'` and an eigenvalue** by the smallest change of `A` for which they are exact.
- **A simple eigenvalue** also by its distance from the exact one, divided by its condition number.
- **A function of the matrix** by its distance from the exact one, divided by one plus its condition number. The condition
  number is formed from the reference and not by the library.
- **Long times and high powers** in the units in which the matrix is balanced. Every fifth matrix was scaled so that its
  exponential for a time of up to 100,000, or a power up to 2,048, neither grows nor vanishes. Three random changes of the
  matrix take the place of the condition number.
- **The noise of a step**, the covariance `int exp(s A) W exp(s A') ds`, entry by entry and relative to the deviations of
  the two states. This is the strictest measure, because a state with little noise counts as much as one with much.

A result with an error of one unit is as good as the rounded matrix allows. Many units mean that the method lost digits.

A change of the matrix by a few units can also put an eigenvalue on the branch cut of the root and the logarithm, or on the
imaginary axis, where the sign of a matrix jumps. For such matrices no error in units exists. They were measured on their own:
a function may refuse them, and if it answers, its relative error counts. Every tenth matrix was also moved beside the
imaginary axis on purpose.

## Results

<!-- table: begin -->
Largest errors in units:

|  | random entries | different units | equal eigenvalues | far from normal | polynomials | rates of jumps | small whole numbers | springs and dampers | rotations | nearly of rank one |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A = Q T Q'` | 8.8 | 12.7 | 16.0 | 11.4 | 9.3 | 10.6 | 10.0 | 6.8 | 7.6 | 6.8 |
| `Q Q' = I` | 8.8 | 11.3 | 13.0 | 12.6 | 10.6 | 7.8 | 12.6 | 8.3 | 9.8 | 7.6 |
| eigenvalues, as a change of `A` | 3.8 | 5.2 | 4.7 | 2.3 | 3.1 | 6.1 | 4.0 | 3.6 | 4.2 | 4.0 |
| sum of the eigenvalues | 5.4 | 5.9 | 19.6 | 4.0 | 4.4 | 6.2 | 5.2 | 4.0 | 5.3 | 4.1 |
| simple eigenvalues | 3.8 | 5.2 | 14.1 | 2.3 | 3.1 | 6.1 | 4.0 | 3.6 | 4.2 | 4.0 |
| eigenvectors | 4.4 | 5.3 | 5.0 | 3.6 | 3.7 | 6.2 | 4.1 | 3.7 | 4.2 | 4.8 |
| exponential | 1.5 | 1.4 | 1.6 | 1.2 | 1.6 | 0.3 | 1.9 | 0.8 | 2.7 | 1.8 |
| square root | 3.9 | 1.6 | 22.3 | 3.0 | 3.3 | 15.1 | 7.4 | 2.0 | 3.2 | 2.3 |
| logarithm | 3.0 | 0.8 | 6.8 | 2.2 | 1.4 | 2.2 | 2.5 | 1.7 | 2.6 | 2.0 |
| power 1/3 | 3.9 | 1.5 | 6.9 | 2.9 | 3.6 | 6.4 | 3.9 | 2.1 | 3.4 | 2.2 |
| logarithm with an estimate | 3.1 | 1.0 | 3.6 | 3.0 | 11.8 | 2.6 | 2.5 | 1.7 | 2.6 | 2.0 |
| error over the estimate | 1.9 | 0.8 | 3.1 | 1.7 | 1.0 | 1.4 | 1.9 | 1.4 | 2.6 | 1.6 |
| condition number, exact over estimated | 1.1 | 1.2 | 1.3 | 1.1 | 1.1 | 1.2 | 1.1 | 1.2 | 1.1 | 1.2 |
| sign | 2.0 | 2.0 | 13.9 | 1.7 | 5.8 |  | 2.2 | 0.0 | 2.5 | 5.4 |
| `A X + X B = C` | 0.3 | 0.1 | 0.3 | 0.2 | 0.1 |  | 0.2 | 0.1 | 0.2 | 0.1 |
| `F P + P F' + Q = 0` | 0.2 | 0.2 | 0.3 | 0.4 | 0.1 |  | 0.2 | 0.1 | 0.2 | 0.1 |
| exponential for a long time | 1.6 | 1.0 | 2.5 | 1.5 | 2.3 | 1.1 | 2.1 | 1.8 | 1.2 | 3.9 |
| power with a whole exponent | 1.7 | 1.7 | 4.4 | 2.2 | 3.6 | 3.3 | 1.3 | 4.1 | 0.4 | 5.0 |
| noise of a step | 25.8 | 2.4 | 246 | 6.1 | 559 | 1.1 | 6,795 | 11.9 | 7.1 | 1.6 |

Mean errors in units:

|  | random entries | different units | equal eigenvalues | far from normal | polynomials | rates of jumps | small whole numbers | springs and dampers | rotations | nearly of rank one |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A = Q T Q'` | 2.06 | 1.52 | 1.46 | 1.10 | 1.89 | 1.70 | 1.97 | 1.15 | 1.82 | 1.33 |
| `Q Q' = I` | 3.35 | 3.30 | 2.26 | 1.93 | 3.71 | 2.68 | 3.22 | 2.19 | 3.03 | 2.82 |
| eigenvalues, as a change of `A` | 0.18 | 0.17 | 0.05 | 0.02 | 0.05 | 0.15 | 0.17 | 0.15 | 0.26 | 0.06 |
| sum of the eigenvalues | 0.65 | 0.64 | 0.56 | 0.16 | 0.54 | 0.76 | 0.61 | 0.27 | 0.62 | 0.33 |
| simple eigenvalues | 0.18 | 0.17 | 0.09 | 0.02 | 0.06 | 0.15 | 0.17 | 0.15 | 0.26 | 0.08 |
| eigenvectors | 0.57 | 0.56 | 0.35 | 0.19 | 0.40 | 0.37 | 0.56 | 0.36 | 0.54 | 0.29 |
| exponential | 0.09 | 0.07 | 0.10 | 0.08 | 0.07 | 0.05 | 0.09 | 0.06 | 0.10 | 0.09 |
| square root | 0.34 | 0.02 | 0.34 | 0.03 | 0.11 | 0.34 | 0.35 | 0.06 | 0.69 | 0.13 |
| logarithm | 0.23 | 0.01 | 0.20 | 0.02 | 0.06 | 0.17 | 0.21 | 0.04 | 0.46 | 0.07 |
| power 1/3 | 0.33 | 0.02 | 0.33 | 0.03 | 0.11 | 0.29 | 0.33 | 0.06 | 0.72 | 0.12 |
| logarithm with an estimate | 0.24 | 0.01 | 0.14 | 0.02 | 0.06 | 0.17 | 0.21 | 0.05 | 0.46 | 0.08 |
| error over the estimate | 0.15 | 0.01 | 0.11 | 0.02 | 0.04 | 0.12 | 0.15 | 0.04 | 0.43 | 0.07 |
| condition number, exact over estimated | 1.01 | 0.88 | 1.01 | 1.01 | 1.00 | 1.02 | 1.01 | 1.01 | 1.01 | 1.01 |
| sign | 0.25 | 0.01 | 0.12 | 0.02 | 0.02 |  | 0.27 | 0.00 | 0.52 | 0.04 |
| `A X + X B = C` | 0.03 | 0.00 | 0.03 | 0.01 | 0.01 |  | 0.02 | 0.00 | 0.04 | 0.01 |
| `F P + P F' + Q = 0` | 0.02 | 0.01 | 0.03 | 0.01 | 0.01 |  | 0.02 | 0.00 | 0.04 | 0.01 |
| exponential for a long time | 0.11 | 0.08 | 0.09 | 0.09 | 0.16 | 0.03 | 0.12 | 0.12 | 0.14 | 0.14 |
| power with a whole exponent | 0.09 | 0.10 | 0.11 | 0.08 | 0.17 | 0.11 | 0.07 | 0.13 | 0.08 | 0.15 |
| noise of a step | 0.15 | 0.25 | 0.23 | 0.13 | 0.51 | 0.04 | 3.55 | 0.15 | 0.16 | 0.13 |

Results that were compared:

|  | random entries | different units | equal eigenvalues | far from normal | polynomials | rates of jumps | small whole numbers | springs and dampers | rotations | nearly of rank one |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A = Q T Q'` | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 |
| `Q Q' = I` | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 |
| eigenvalues, as a change of `A` | 56,608 | 56,361 | 56,364 | 56,546 | 56,120 | 55,983 | 56,010 | 52,444 | 56,481 | 56,076 |
| sum of the eigenvalues | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 9,810 | 9,991 | 10,000 | 10,000 | 10,000 |
| simple eigenvalues | 56,608 | 56,361 | 16,996 | 43,475 | 40,719 | 55,122 | 54,111 | 52,442 | 55,832 | 40,829 |
| eigenvectors | 56,608 | 56,361 | 56,364 | 56,546 | 56,120 | 55,793 | 56,001 | 52,444 | 56,481 | 56,076 |
| exponential | 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | 9,810 | 9,991 | 10,000 | 10,000 | 10,000 |
| square root | 10,000 | 3,583 | 9,865 | 6,653 | 9,602 | 4,969 | 9,309 | 10,000 | 10,000 | 6,708 |
| logarithm | 10,000 | 3,583 | 9,865 | 6,653 | 9,602 | 4,969 | 9,309 | 10,000 | 10,000 | 6,708 |
| power 1/3 | 10,000 | 3,583 | 9,865 | 6,653 | 9,602 | 4,969 | 9,309 | 10,000 | 10,000 | 6,708 |
| logarithm with an estimate | 10,000 | 3,583 | 9,865 | 6,642 | 9,581 | 4,969 | 9,309 | 10,000 | 10,000 | 6,708 |
| error over the estimate | 10,000 | 3,583 | 9,865 | 6,642 | 9,581 | 4,969 | 9,309 | 10,000 | 10,000 | 6,708 |
| condition number, exact over estimated | 447 | 490 | 482 | 512 | 508 | 469 | 492 | 509 | 499 | 462 |
| sign | 10,000 | 3,760 | 9,998 | 7,028 | 9,976 | 0 | 8,658 | 10,000 | 10,000 | 7,656 |
| `A X + X B = C` | 4,920 | 220 | 3,052 | 1,232 | 4,534 | 0 | 4,624 | 5,032 | 4,924 | 2,325 |
| `F P + P F' + Q = 0` | 4,920 | 653 | 4,297 | 1,911 | 4,857 | 0 | 3,671 | 4,524 | 4,924 | 1,426 |
| exponential for a long time | 2,000 | 2,000 | 1,998 | 1,983 | 1,994 | 1,967 | 1,999 | 2,000 | 2,000 | 2,000 |
| power with a whole exponent | 2,000 | 848 | 1,998 | 1,917 | 1,963 | 1,967 | 1,985 | 2,000 | 2,000 | 2,000 |
| noise of a step | 2,000 | 2,000 | 1,995 | 1,975 | 1,993 | 1,967 | 1,999 | 2,000 | 2,000 | 2,000 |

Matrices that were refused, and in parentheses those of them without need:

|  | random entries | different units | equal eigenvalues | far from normal | polynomials | rates of jumps | small whole numbers | springs and dampers | rotations | nearly of rank one |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logarithm with an estimate | 0 | 0 | 0 | 11 (11) | 21 (21) | 0 | 0 | 0 | 0 | 0 |
| `A X + X B = C` | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| exponential for a long time | 0 | 0 | 2 | 17 | 6 | 0 | 0 | 0 | 0 | 0 |
| power with a whole exponent | 0 | 0 | 2 | 80 | 36 | 0 | 0 | 0 | 0 | 0 |
| noise of a step | 0 | 0 | 0 | 4 | 4 | 0 | 0 | 0 | 0 | 0 |

Left out of these measures: eigenvalues in groups, matrices beside a border, and equations whose condition doubles do not show:

|  | random entries | different units | equal eigenvalues | far from normal | polynomials | rates of jumps | small whole numbers | springs and dampers | rotations | nearly of rank one |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| simple eigenvalues | 0 | 0 | 39,368 | 13,071 | 15,401 | 671 | 1,890 | 2 | 649 | 15,247 |
| square root | 0 | 6,417 | 135 | 3,347 | 398 | 4,934 | 660 | 0 | 0 | 3,292 |
| logarithm | 0 | 6,417 | 135 | 3,347 | 398 | 4,934 | 660 | 0 | 0 | 3,292 |
| power 1/3 | 0 | 6,417 | 135 | 3,347 | 398 | 4,934 | 660 | 0 | 0 | 3,292 |
| logarithm with an estimate | 0 | 6,417 | 135 | 3,347 | 398 | 4,934 | 660 | 0 | 0 | 3,292 |
| sign | 0 | 6,240 | 2 | 2,972 | 24 | 9,810 | 1,333 | 0 | 0 | 2,344 |
| `A X + X B = C` | 1 | 4,766 | 1,946 | 3,700 | 490 | 5,042 | 444 | 2 | 0 | 2,725 |
| `F P + P F' + Q = 0` | 1 | 4,333 | 702 | 3,021 | 167 | 5,042 | 1,397 | 510 | 0 | 3,624 |
| power with a whole exponent | 0 | 0 | 0 | 3 | 0 | 0 | 1 | 0 | 0 | 0 |
| noise of a step | 0 | 0 | 5 | 21 | 3 | 0 | 0 | 0 | 0 | 0 |

Largest relative errors of the answers for matrices beside a border:

|  | random entries | different units | equal eigenvalues | far from normal | polynomials | rates of jumps | small whole numbers | springs and dampers | rotations | nearly of rank one |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| roots, logarithms and powers beside the cut |  | 6e-11 | 2e-06 | 5e-03 | 2e-04 | 1e-10 | 2e-15 |  |  | 2e-12 |
| signs beside the imaginary axis | 1e-14 | 7e-14 | 9e-04 | 8e-12 | 3e-11 | 2e-06 | 3e-06 | 2e-13 | 4e-15 | 2e-11 |

Such matrices that were answered, and refused:

|  | random entries | different units | equal eigenvalues | far from normal | polynomials | rates of jumps | small whole numbers | springs and dampers | rotations | nearly of rank one |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| roots, logarithms and powers beside the cut | 0, 0 | 19,251, 0 | 341, 64 | 6,769, 3,272 | 850, 344 | 6,483, 8,319 | 492, 1,488 | 0, 0 | 0, 0 | 4,416, 5,460 |
| signs beside the imaginary axis | 760, 240 | 769, 231 | 600, 400 | 467, 533 | 425, 575 | 607, 380 | 726, 272 | 601, 399 | 807, 193 | 328, 672 |
<!-- table: end -->

## What stands behind the largest errors

- **The triangular form.** The rounding errors of its many steps add up to 16 units at most. Eigenvalues, their sums and the
  vectors inherit them.
- **Units.** Before the triangular form the states get units that make rows and columns alike. A tiny coupling between two
  states can make these units differ by a factor of 1,000 to 65,000, and the way back multiplies the rounding errors of some
  entries. This is behind the errors of 22 and 15 units of roots and of 14 units of a sign. In the balanced units these results
  have relative errors of about `1e-15`.
- **A group of close eigenvalues.** `matrix_function` forms one power series for a group. For a group of ten eigenvalues the error
  is 12 units. The estimate that comes with the result covers it: no error is larger than 3.1 times its estimate.
- **The noise of a step.** It is formed by doubling a short step, and measured entry by entry. In the three hardest cases the deviation
  of one state is 57,000 to 126,000 times smaller than that of another. The whole covariance has a relative error of at most `2e-12` there,
  and the variance of the quiet state one of up to `3e-7`.
- **Matrices beside a border.** The largest relative error of an answer is 0.5 percent. Beside the imaginary axis it is 0.09 percent.
- **Refusals without need.** For 32 of 80,689 matrices the group of close eigenvalues was so wide that the power series does not converge,
  and `matrix_function` said so. `matrix_logarithm` had an answer for them.

## Before this part of the work

The same measures for the library before the sixth part of the computing core (`326995ad`), with the first 1,000 matrices of every kind
instead of 10,000. A few functions did not exist then, so the triangular form is missing.

| Largest error | Before | Now |
|---|---:|---:|
| exponential, units | 7.9 | 2.7 |
| square root, units | 2.2 | 22.3 |
| logarithm, units | 2.1 | 6.8 |
| power 1/3, units | `4e14` | 6.9 |
| logarithm with an estimate, units | `4e14` | 11.8 |
| sign, units | 4.1 | 13.9 |
| exponential for a long time, units | infinite | 3.9 |
| power with a whole exponent, units | `3e120` | 5.0 |
| noise of a step, units | `2e290` | 6,795 |
| roots, logarithms and powers beside the cut, relative | 7.3 | 0.005 |
| signs beside the imaginary axis, relative | `1e15` | 0.0009 |
| answers for matrices with an eigenvalue on the cut | 514 | 0 |
| eigenvalues that were refused | 20 of 10,000 matrices | 0 of 100,000 |
| noise that was refused without need | 503 of 2,000 | 0 of 20,000 |

Ten times as many matrices have larger extremes, so the lines for roots, logarithms and signs do not compare the two versions. The mean errors
for the same 1,000 matrices of three kinds (random entries, equal eigenvalues and rates of jumps) do: 0.31 to 0.32 units instead of 0.24 to 0.29 for
roots, 0.17 to 0.22 instead of 0.16 to 0.21 for logarithms, and 0.11 to 0.24 instead of 0.29 to 0.53 for signs. Roots became a little less accurate,
because they are formed in balanced units now. In the given units 188 of 360 roots of matrices with very different units had errors above 20 units
([ADR-0756](../../adr/ADR-0756-functions-of-matrices-in-mixed-units.md)).

## What this does not show

- The matrices are random, of ten kinds, and small. They are no proof, and a structure that none of the kinds has may be harder.
- The references of eigenvalues and exponentials are proved bounds. Those of roots and logarithms are checked by the square and the
  exponential, which is no proof.
- For different units hardly any equation `A X + X B = C` could be compared, because its condition is not known from doubles there.
- Complex matrices, functions that a user writes, and the bounds of growth and gain have tests of their own, not these.
- The C library decides the last digits of exponentials and logarithms of numbers, and from Python 3.14 on sums of complex numbers have other
  last digits than before. On another system the errors can differ by about a unit.
