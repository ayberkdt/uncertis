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

## Decision

1. **Assumptions have one register.** `science/ykn/assumptions.json` holds the name, the kind, the statement and what happens when it does not hold. A contract uses such a name whenever one fits, with a description of its own if that says more.
2. **Every assumption and limitation has a place.** `x_assumption_basis` and `x_limitation_basis` quote the sentence of the docstring or of the equation registry from which it was taken. A test finds the sentence there.
3. **Two facts of every new contract can be queried.** `accuracy` says what kind of number the result is, and `random_numbers` whether it depends on random numbers and who gives them.
4. **A contract says who has read it.** Contracts that one model wrote and nobody else has read have `x_review: model_drafted` and the reviewer `drafter` in their stamp. `review_queue.py --drafted` lists them.
5. **A program runs the cited tests** and watches whether each one starts the function of its contract.
