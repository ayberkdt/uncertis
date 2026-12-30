# ADR-0735: A basis that stays orthonormal in balanced truncation

- Status: Accepted
- Date: 2026-12-30
- Builds on: ADR-0650, ADR-0652 (corrected here)

## Context

`balanced_truncation` takes the singular values of Hankel from the product of two factors, `N' M L`. These values often fall by ten powers of ten within
twenty states. The product is therefore written in a basis of its leading columns first, which Gram and Schmidt find one after the other, the largest
remaining column first.

The last of these columns are rounding errors of the first ones. Divided by its length, such a column points anywhere, also along the columns that were found
before. One pass took these parts away. For a column that is mostly such parts, the pass leaves again a rounding error, which was divided by its length once
more. So the basis had columns that were nearly contained in others, and whatever they share was counted twice.

For a rod with 24 cells, one input and two outputs the first singular value was 0.0149 instead of 0.0107, 40 percent too large. The error bound is twice the
sum of the values that are left out. For one of the four rods the model of order one had an error of 0.00660 and the bound 0.00650, with `proved=True`.
The models with more states had errors below their bounds, but they were not those of the method. Systems with up to nine states, as in the tests of ADR-0652, do not show
the error: their values do not fall far enough.

The error was found when the eigenvalues of another computation changed in their last digits (ADR-0736) and a test compared two reduced models that must be equal.

## Decision

A column is made orthogonal to those before it until a pass leaves at least half of its length. If a pass leaves only a rounding error, the
search ends: the column is contained in the others, and what is left counts for the bound as before.

## Evidence

- The sums of the second and the fourth powers of the singular values are the traces of `P Q` and `(P Q)^2` for the two Gramians, which the test forms
  without the product of the factors. For rods with 13 ratios of conductivity they agree to `1e-10`. Before, the relative difference was up to 2.95.
- The errors of the models of order 1, 2, 4 and 6 at nine frequencies are below their bounds.
- The values agree with those that SciPy forms from its own Gramians, for four rods and for twelve random systems with 16 states. This comparison
  is not part of the tests.
- All other places in the library that make columns orthonormal were read. They make two or three passes, and those that meet dependent columns leave a column out
  if less than `1e-8` to `1e-14` of its length remains. After two passes such a column is orthogonal to rounding errors.

## Consequences

- Results of `balanced_truncation`, `truncated_projection` and `reduce_family` change for systems whose singular values fall fast. Reduced models of such systems
  should be formed again.
- The guides show the same numbers as before. Of the recorded results in `benchmarks/results/groups_and_operators.json` one changes: the error of the plate with two
  states is `7.127e-4` instead of `7.155e-4`, with the bound `8.844e-4`.
- The time does not change: a second or third pass is made for the last columns only.
