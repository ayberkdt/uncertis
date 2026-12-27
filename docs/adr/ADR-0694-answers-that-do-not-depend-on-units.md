# ADR-0694: Answers do not depend on the units of the numbers

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0686, ADR-0689, ADR-0692

## Context

A capacity in farads is `1e-10`, the same one in picofarads is `100`. A calculation must give the same answer for both. It does not if the code compares a quantity with a fixed number such as `1e-9`: in one unit this is a rounding error, in
another one it is larger than the quantity.

The attack was simple. Take a question, multiply its numbers by a power of two, and divide the answer by it again. Powers of two change no digit, so the answers must agree. For the parts of this round it found:

| Part | Units | What happened |
|---|---|---|
| Whole numbers | costs of `1e-12` and less | wrong answers that were called optimal |
| Whole numbers | limits of `1e-12` and less | an error for problems without any difficulty |
| Starting values with constraints | unknowns of `1e-16` and less | an error of 25 % and more, without a word |
| Curve from its curvatures | lengths of `1e30` | an error of 0.008 %, of 4 % for `1e60` |
| Expected number of triggered events | times of `1e12`, `1e30` | an error of 0.01 %, a factor of two |
| Regulator in continuous time | a state in units of `1e18` | wrong gains or the message that there is no solution |
| Checks of covariances | large numbers | tables that were not symmetric were accepted |
| Normal law with a deviation of `1e6` | | the message that no such law exists |
| Stiff equations | a clock of `1e30` | the message that the solution may end there |
| Large Gaussian processes | any | other neighbours, a likelihood that differs in the fourth digit |

Most of these came without a warning, so a user could not have noticed them. The search for the front of several goals also took another way in very small units.

## Decision

1. A small number in the code is compared with a quantity of the same unit that belongs to the problem: the largest term of a limit, the size of an unknown, the range of the points, the whole time.
2. Where a method needs numbers near one, the problem is scaled first. The units are powers of two. So nothing is rounded, and proofs for the scaled numbers are proofs for the given ones.
3. Several unknowns get units of their own. A state in volts next to one in coulombs is a usual case.
4. `cholesky_of_covariance` compares the entries `a_ij` and `a_ji` in units of `sqrt(a_ii a_jj)`. It is used where a covariance is an input.
5. Lengths of vectors are found with `math.hypot`, which does not overflow.
6. `tests/test_change_of_units.py` holds a table of questions that are asked in units from `2^-100` to `2^100`. A new method gets an entry.

## Alternatives

- Ask the user to scale: the error is silent, so nobody would know that it is needed.
- Tolerances as arguments everywhere: they move the problem to the user. Where they exist, for example in `integrate_stiff`, the absolute one has the unit of the unknowns, and its default is a choice for numbers near one.

## Consequences

- Numbers beyond about `1e±150` can still overflow in squares. Then there is an error or an infinite number, and no wrong ordinary one was seen.
- In the guides, three numbers of steps changed, and the likelihoods and heights in the guide on thousands of readings, whose neighbours are now chosen in the unit of the data.
