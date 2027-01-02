# ADR-0768: Contracts that say when a method may be used

- Status: Accepted
- Date: 2027-01-01
- Builds on: ADR-0614

## Context

A method contract should tell a reader, or an agent that asks YKN for a method, three things: what the result is, when it may be used, and how well this has been tested. `science/ykn/depth.py` counted on 1 January 2027 what the 3,955 contracts of the register say:

| Measure | Count |
|---|---|
| exported functions without a contract (drawing functions left out) | 605 |
| of these, functions that no test calls by name | 47 |
| contracts that name no assumption | 3,576 |
| contracts that name no limitation | 3,595 |
| contracts without a test against an independent reference | 1,198 |
| names of assumptions, for 507 uses | 375 |
| names that are an empirical assumption in one contract and an analytic one in another | 3 |
| independent claims that do not say which code they share with the method | 4,320 |
| contracts whose code, tests or wording changed since they were read | 727 |

So most contracts described the ports and the checks of a function. What a check cannot see was missing, for example that observations must be independent. Assumptions that mean the same had up to twelve names, and no query could find the methods that rest on one of them.

## Targets

They were written before the older contracts were changed. The contracts of the first row were drafted at that time, but not in the register.

| Measure | Before | Target |
|---|---|---|
| exported functions without a contract | 605 | 0 |
| exported functions that no test calls by name | 47 | 0 |
| contracts that name no assumption | 3,576 of 3,955 | at most 2,500 |
| contracts that name no limitation | 3,595 of 3,955 | at most 2,500 |
| contracts without an independent test | 1,198 | at most 1,000 |
| names with two kinds | 3 | 0 |
| independent claims without a statement about shared code | 4,320 | 0 |
| cited tests that do not run the function of their contract | not known | 0, or named with the reason |
| contracts that wait for a reader | 727 | 0 |

Two programs came later on the same day, `bounds.py` and `shared_code.py`. What they measured, and the targets set before any contract was changed for them:

| Measure | Before | Target |
|---|---|---|
| executable conditions with a bound in numbers | 1,968 of 15,551 | at least 4,000 |
| stated bounds that the quoted line does not show | 47 of 1,968 | 0, or named with the reason |
| bounds that every call checks and no condition names | 616 | 0 |
| sentences that call an input valid or accepted and leave out the bound of the check | about 390 | 0 |

## Decision

1. **Assumptions have one register.** `science/ykn/assumptions.json` holds the name, the kind, the statement and what happens when it does not hold. A contract uses such a name whenever one fits, with a description of its own if that says more.
2. **Every assumption and limitation has a place.** `x_assumption_basis` and `x_limitation_basis` quote the sentence of the docstring or of the equation registry from which it was taken. A test finds the sentence there.
3. **Two facts of every new contract can be queried.** `accuracy` says what kind of number the result is, and `random_numbers` whether it depends on random numbers and who gives them.
4. **A contract says who has read it.** Contracts that one model wrote and nobody else has read have `x_review: model_drafted` and the reviewer `drafter` in their stamp. `review_queue.py --drafted` lists them.
5. **A program runs the cited tests** and watches whether each one starts the function of its contract.
6. **A bound is what the code refuses.** `bounds.py` reads the numeric bound of a condition from the line that the condition quotes: a test that raises from its syntax tree, a checking function by calling it with numbers on both sides of every boundary, and a call that hands an input on unchanged by reading the called function or class in the same way. The condition states this bound as `constraints`, which YKN compares when it joins two methods. A sentence that only says "is valid" names the bound instead, and a bound that every call checks has a condition.
7. **A reference says what it shares with the method.** `shared_code.py` runs the cited tests and finds the functions that run on both sides of a comparison. The claim names them in `shared_dependencies`, which YKN asks for. A claim that compares a method only with itself is a code test.
8. **A reference is written out where it can be.** The tests `tests/test_references_*.py` compute the value with fractions, a list of all outcomes, a closed form or a quadrature rule of their own.

## Results

Measured on 1 January 2027 with `depth.py`, `bounds.py`, `shared_code.py`, `cited_tests.py` and `review_queue.py`. The third and the fourth row count the 3,955 older contracts.

| Measure | Before | Target | Result |
|---|---|---|---|
| exported functions without a contract | 605 | 0 | 0 |
| exported functions that no test calls by name | 47 | 0 | 0 |
| contracts that name no assumption | 3,576 | at most 2,500 | 2,479 |
| contracts that name no limitation | 3,595 | at most 2,500 | **2,779, missed** |
| older contracts without an independent test | 1,198 | at most 1,000 | 676 |
| names with two kinds | 3 | 0 | 0 |
| independent claims without a statement about shared code | 4,320 | 0 | **58, all of them on station keeping** |
| cited tests that do not run the function of their contract | not known | 0, or named | 3, named in the README |
| contracts that wait for a reader | 727 | 0 | **2, both on station keeping** |
| executable conditions with a bound in numbers | 1,968 | at least 4,000 | 6,921 |
| stated bounds that the quoted line does not show | 47 | 0, or named | 2, named in the README; the lines of 27 others cannot be read |
| bounds that every call checks and no condition names | 616 | 0 | 0 |
| sentences that leave out the bound of the check | about 390 | 0 | 0 |

The limitations were missed because neither the docstrings nor the registry state one for the other functions. Nothing was written only to reach the number. The contracts of the station-keeping functions were left as they were.

The work found errors in the library, and each one is corrected and has a test:

- The global risks with an error relative to the reading ignored readings above the largest true value (0.002408 instead of 0.002496 in one case).
- 23 functions returned a number or divided by zero outside of their documented range, and five docstrings gave too narrow a range.
- `shift_sample_size` raised an error for 478 of 790 ordinary shifts, because its iteration can alternate between two sizes.
- `simulate_fragment` did not resolve the heating of thin plates. With the largest step set to 4 s it let a plate of 0.1 mm survive that melts in about two seconds, and with the default step a foil of 0.05 mm ended with an overflow.
- `simulate_entry` used one step for the whole flight. With the default step a vehicle of 0.3 kg/m^2 was 9 % too fast at 10 km.
- `correlated_consensus` and `consensus_value` accepted correlations of three or more laboratories that no joint law has, and gave too small an uncertainty.

## Consequences

- A contract takes longer to write: every claim names the code it shares, every assumption its place, and every bound the line that checks it. The programs check all of this, and `add_contracts.py` refuses an entry that does not pass.
- Nobody but the model that wrote them has read the 605 new contracts and the additions to the older ones. Their stamps say so.
- `shared_code.py` and `cited_tests.py` need Python 3.12 or later, because they watch the functions that start. They are not part of CI; their own tests are.
