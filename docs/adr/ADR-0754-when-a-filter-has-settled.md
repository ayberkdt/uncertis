# ADR-0754: When a filter has settled

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0093, ADR-0622

## Context

`steady_state_kalman` repeated the Riccati recursion until no entry of the covariance changed by more than `tolerance` times the largest entry. ADR-0093 had replaced an absolute limit by this one, "so the criterion does not depend on the units of the state". This is true for one common factor, but states have units of their own:

- For a noisy state with the variance 1 and a slow one with the variance `1e-14`, the changes of the second one were below the limit after ten steps. The function returned `converged=True` with 909 times the variance, and a gain to match.
- With equal units the function noticed the slow state, but the recursion needs 260,000 steps and ended at the limit of 10,000.

A small change per step does not mean that little is left to change.

## Decision

1. **The steps are doubled.** The covariance after 1, 2, 4, 8, ... steps comes from the doubling that `solve_discrete_riccati` uses. Both share it now, in `numerics.matrix_equations`.
2. **A filter has settled when its start does not matter.** The recursions from the given covariance and from zero have the same limit. The function compares them, every entry relative to the deviations of its two states.
3. `max_iterations` still counts steps of the recursion. The default is `10^15`, which are fifty doublings.
4. A constant without process noise has the limit zero, which is approached like `1/k`. It does not settle, and the result says so.

## Evidence

- 200 random filters with one to four states, units over twelve powers of ten and radii of the transition up to 1.05, against 180 digits: all settle, and the largest error is `2e-12` relative to the deviations. Before, 184 settled with errors up to `2e-7`. They take 0.09 s instead of 5.9.
- The filter above: `5e-13` instead of a factor of 909, in the same number of steps for all units.
- Eight steps at once agree with eight single steps to `1e-11`. A random walk with the noise `1e-18` settles after `1.7e10` steps with an error of `8e-9`. Four mutants are found.

## Consequences

- `iterations` is a power of two, and a limit of 50 steps ends at 32.
- Covariances change in their last digits, and by more where the old test ended too early.
- `steady_state_attitude_riccati(method="iteration")` uses the same steps. Its other method starts from zero, so the two still differ.
