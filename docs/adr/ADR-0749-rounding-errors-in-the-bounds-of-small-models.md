# ADR-0749: Rounding errors in the bounds of small models

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0652, ADR-0735, ADR-0736

## Context

`balanced_truncation` returns `error`, a bound of the difference between a system and its model at all frequencies, and says with `proved` whether it is one. The bound was twice the sum of the singular values that are left out, with
an allowance of 64 rounding errors of the largest one. This allowance belongs to the singular value decomposition alone. The triangular form of the matrix, the factors of both Gramians and the entries of the model have rounding errors
as well, and their effect grows with the sensitivity of the system.

A comparison with exact arithmetic for random systems and random numbers of states showed the consequences:

- The error was above its bound for 115 of 971 ordinary systems, for 214 of 972 systems whose rates or numbers differ by many powers of ten, and for 36 of 173 modes with memory. Mostly the difference was tiny. If only little was left
  out, the error was up to 500 times the bound, and for models that keep all states up to `2e8` times.
- `noise_error` was too small for 71 outputs of 1,373 models. The same holds for the bounds of `LinearSystem.noise_deviation`.
- The states kept their units. For metres beside nanometres singular values above `1e-9` of the first one were wrong by up to 79 percent, and stable systems were refused as unstable.
- A mass matrix with the condition `c` cost the digits of `c`.
- If the states of the model already spanned the whole space, the search for the next one did not end. This came with ADR-0735 and happened for 2 of 3,000 systems.

## Decision

1. **The triangular form gets units** in which the numbers of the states are comparable, powers of two from balancing, and states with large numbers come first. `StableForm`, `lyapunov_factor` and all that use them gain from it.
2. **What rounding changes is part of the bound.** `Motion` bounds the response of every single state of the triangular form with two equations of Lyapunov and with the triangular equations. The difference between the matrix and its triangular
   form, and that of the coordinates from orthogonal ones, are computed. Relative errors of the later steps are taken as `8 n 2^-53` for every entry. Together they give the change of the response (EQ-MATEQ-LYAP-002).
3. **The entries of a model are formed with sums that are rounded once**, and the errors of the balanced states enter the bound (EQ-REDUCE-BT-003).
4. **If rounding errors could make the system or the model unstable, there is no bound.** `proved` is false, `noise_error` is `None`, and the upper bound of `noise_deviation` is infinite.
5. A model that is unstable because of rounding errors is refused with this reason. The search for a tolerance goes on with the next number of states.
6. **Solutions with a mass matrix are corrected** with residuals that are rounded once, until the corrections are small. A matrix for which they do not get small is refused.
7. The search for a new direction ends after four passes. Then the space is complete.

A first version used the product of three norms: that of the matrix, of its response to the inputs and of the outputs to all states. For a mode with 31 memories, whose rates lie between `7e-6` and `7e5`, it gave an allowance of `3e-3` where the
errors are about `1e-10`. The sum over single entries gives `2e-8`.

## Evidence

- Interval arithmetic with 180 digits for 5,182 models of systems with 2 to 8 states: 2,912 of ordinary systems, 1,939 of difficult ones and 331 of modes with memory. The error was compared at more than 30 frequencies each, and for
  3,388 models the deviations of the outputs under noise as well. Nothing is above its bound. At most a third of the allowance is used, and less than one percent by nearly all models. For 37 models there is no proof.
- Rational arithmetic in the tests: 60 systems with one input and output, 26 deviations and those of the differences, matrices of Hilbert as mass matrices, and random errors in all columns of both bases. Sixteen mutants are found.
- With the code before this change, 7 of the 60 errors and 7 of the first 25 deviations are outside of their bounds.

| Rod with `n` temperatures, four states | Before | Now | Before, no kernels | Now, no kernels |
|---|---:|---:|---:|---:|
| 6 | 0.6 ms | 1.0 ms | 1.1 ms | 2.3 ms |
| 20 | 5.3 ms | 7.5 ms | 12.7 ms | 20.2 ms |
| 50 | 42 ms | 57 ms | 89 ms | 154 ms |
| 100 | 306 ms | 361 ms | 644 ms | 964 ms |

## Consequences

- `error` is larger than before by the rounding errors, usually `1e-12` to `1e-9` of the largest gain. A tolerance below them is refused, as before one below the allowance.
- The assumption about the later steps is not proved. `proved` means that the theorem holds and that rounding errors are covered by an estimate of first order with this assumption.
- Errors that mix balanced states with nearly equal singular values are not counted. Every such mixture is balanced as well, up to rounding errors.
- Small models take 1.2 to 2.1 times as long as before.
- Last digits of all models change.
