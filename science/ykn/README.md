# YKN integration

This directory connects Uncertis to YKN. It turns the Uncertis registers into
YKN inputs: method contracts, claims, citations, equation roles and an
equation dependency graph. It also records test results as YKN evidence and
runs blind evaluations of the catalog.

YKN is needed only for the development commands below. The library itself
does not import it.

## Setup

- Python 3.12, run from the Uncertis checkout.
- YKN revision `3e4a72816fee47b3458de456dca9790657d9d127`, without patches. The
  blind evaluation below was run with an older, patched revision and was not
  repeated.
- `PYTHONPATH` holding the YKN checkout, Uncertis and its `src` directory:

  ```powershell
  $env:PYTHONPATH = "<YKN checkout>/src;src;."
  ```

- For `test_sma_formal.py` only: the Lean toolchain and mathlib, with `lean`
  and `git` on `PATH` and `MATHLIB_PACKAGES` pointing to the built package
  directory.

## Workflow

```powershell
# 1. Render the registers into YKN inputs and build the catalog
python -X utf8 -B science/ykn/prepare.py
python -X utf8 -B -m ykn catalog build --json
python -X utf8 -B -m ykn check --offline

# 2. Run the claim tests and record evidence
python -X utf8 -B -m pytest -q tests/test_measurement_directional_cubature.py tests/test_measurement_positive_cubature.py tests/test_aerospace_orbit_uncertainty.py science/ykn/test_orbital_reference.py science/ykn/test_sma_formal.py -p science.ykn.pytest_claims -p ykn.evidence.pytest_plugin --ykn-evidence

# 3. Audit the evidence and query the catalog
python -X utf8 -B -m ykn evidence audit --json
python -X utf8 -B -m ykn method find --operation orbit.state.moments --include-conditional --json
python -X utf8 -B science/ykn/equation_links.py uncertis.orbital_cubature_transform --audit
python -X utf8 -B -m ykn bundle uncertis.orbit.collision_question --store .science/uncertis-pilot/notes --budget 1800 --json
```

Run `prepare.py` again after any change to a register or to the decorators
in `src`. Keep the evidence directory: the audit reads its append-only
history.

## Files

The registers in this directory are the source of truth. Generated files,
the catalog and recorded evidence live under `.science/uncertis-pilot/`,
which is gitignored.

| File | Content |
|---|---|
| `contracts.json` | method contracts, keyed by method ID |
| `cases.json` | the claims the contracts require, with their test cases, scope and oracle |
| `equation_roles.json` | reviewed equation roles of definitions |
| `notes.json` | research notes for the memory query |
| `add_contracts.py` | checks new contracts, adds them to the registers and declares them in the source |
| `assumptions.json` | the shared assumptions: name, kind, statement and what fails without them |
| `depth.py` | measures how much the contracts say and lists those that say little |
| `prepare.py` | renders the registers into the generated files below |
| `pytest_claims.py` | registers the existing tests with YKN's evidence recorder |
| `equation_links.py` | queries attributions, equation roles, call chains and audits |
| `trust.py` | grades how far an equation is supported, and what it rests on |
| `review_stamps.json` | one review stamp per contract |
| `review_queue.py` | lists what needs a review and records stamps |
| `reading_queue.py` | ranks the cited works by what reading them would settle |

`prepare.py` writes these files under `.science/uncertis-pilot/`:

| Generated file | Content |
|---|---|
| `contracts/*.method.json`, `claims/*.claims.json` | one sidecar per contract and per claim |
| `references.json` | the bibliography as YKN references, from `literature/manifest.json` |
| `notes/*.md` | research notes |
| `equations.json` | equation locations |
| `attributions.json` | citations of every function definition under `src/uncertis` |
| `relationships.json` | equation roles and the call graph |
| `equation_graph.json`, `equation_graph.evidence.json` | the dependency graph and the reasons for each edge |

It also updates the tracked `docs/equation-dependencies.json`. After that
file changes, regenerate the reference pages with
`tools/generate_math_reference.py`.

## Method contracts

A contract states what a method computes, the conditions it checks, and the
claims that tests must support. `@scientific_method(id, operation=...)` in
the source attaches it to its function. The operation names the shared
task, so `ykn method find --operation` returns every method that performs
it.

`contracts.json` holds 4,560 contracts and `cases.json` the 11,324 claims they
require:

| Source | Contracts | `x_review` | Reviewed by |
|---|---|---|---|
| pilot | 7 | — | a person: conditions, claims and evidence |
| drafted | 3,948 | `model_reviewed` | a second model, against the source and the tests |
| drafted | 605 | `model_drafted` | nobody but the model that wrote them; programs compared the quotes |

Every drafted contract has `lifecycle: experimental`. Of the claims, 5,874
are `independent_numerical_test`, 5,423 `code_test`, 4
`convergence_study` and 23 `formal_proof`. The audit does not count a passing Lean test until
a person has confirmed that the theorem says what the claim says; none of the 23 has that yet.

### How the drafts were made

Each round drafted contracts with a small model and then reviewed every
draft with a stronger one:

| Round | Candidates | Drafted | Confirmed | Corrected | Withdrawn |
|---|---|---|---|---|---|
| 1 | 1,841 | 1,780 | 1,576 | 202 | 2 |
| 2 and 3 | 2,415 | 2,140 | 1,940 | 198 | 2 |

The first round took the public module-level functions that compute an
equation in the equation graph and that a test calls. The later rounds took
the remaining public functions with tests. They put methods that compute an
equation first, and skipped plotting, formatting and file-writing helpers.

The drafting model read a function's source and its direct tests. A draft
entered the register only if it passed YKN's `validate_method` and these
checks:

- each executable condition quotes one line of the function's source, or of a
  private function of its module that it calls;
- each claim quotes an assertion line of a cited test, with the numbers
  copied from that test;
- each limitation is a whole sentence of the docstring or of the registry entry;
- each constraint bound is an integer, because YKN refuses floats in hashed
  records. A decimal bound is scaled to integer coefficients, so `p < 0.5`
  becomes `2p < 1`. An irrational bound such as π/2 stays only in the
  condition text;
- in rounds 2 and 3, an operation name does not repeat the function's own
  name.

`contracts.json` keeps each condition's quoted line in
`x_condition_basis`. `cases.json` keeps each claim's assertion line in
`basis`.

### The contracts of January 2027

The other 605 contracts are of the functions that the rounds left out: most are
newer, some have no equation, and 47 had no test that called them. They state
more than the older ones:

| Field | What it holds |
|---|---|
| `x_assumption_basis` | for each assumption the place (`docstring` or an equation ID) and the sentence it rests on |
| `x_limitation_basis` | the place of each limitation; one without a place is in the contract's own words |
| `capabilities.accuracy` | what bounds the error: `exact`, `rounding`, `enclosure`, `bound`, `converged`, `limit`, `sampled`, `search` or `none` |
| `capabilities.random_numbers` | `none`, `seeded` or `caller` (the caller hands over the stream) |

```powershell
python -X utf8 -B science/ykn/add_contracts.py <entries.json>
```

`add_contracts.py` writes nothing unless every entry passes its checks: the
method ID is free, the function exists and declares no other method, each
assumption is a shared one, and claims and records match. It then adds the
declarations to the source.

The older contracts were read again with the same rule: 1,195 took 1,465
assumptions from the sentences of the registry and of their docstrings, and 815
took 869 limitations. 2,479 older contracts are still without an assumption and
2,779 without a limitation, because neither their docstring nor their registry entry
states one. That is right for a Latin square, and a gap in the text for others;
`depth.py` cannot tell the two apart.

`random_numbers` is set for every contract outside of station keeping: 3,303 of the
older functions draw nothing, 612 take a seed, and 8 get the stream from the caller.

### How they were reviewed

The reviewing model read the function body and every cited test, and in the
last round also the assertion helpers those tests use. A recorder took one
verdict per contract and one per claim, condition and limitation, each with
the line it rests on:

| Verdict | Effect |
|---|---|
| keep | unchanged |
| `to_code_test` | an independent claim becomes a `code_test`; the old label stays in `x_oracle` |
| drop | the claim, condition or limitation is removed |
| wrong | the contract is withdrawn and its `@scientific_method` decorator removed |

Across the three rounds the reviews changed:

| Change | Count | Typical reason |
|---|---|---|
| claims moved to `code_test` | 246 | the reference was computed with another Uncertis function the method also calls, or from the method's own output |
| claims dropped | 121 | the proposition named a wider fixture, a different tolerance or a different function than the assertion checks |
| contracts withdrawn | 4 | the only claim did not hold, or its test called another function |

Two contracts that a reviewer called wrong only because every claim was
worded too broadly were kept instead. Their propositions were rewritten to
match the assertions. Summaries that reviewers found loose were rewritten
from the source.

### How far to trust them

A model-reviewed contract was drafted by one model and read by a second
against the code and the tests. No person has reviewed it. Read it as an
index into the tests:

- a condition shows a line where the function checks its input, not that
  the check is complete;
- a claim shows an assertion that supports it, not that the test is strong;
- a `code_test` claim checks consistency within Uncertis, not correctness
  against an outside reference.

Keep `x_review` at `model_reviewed` until a person has checked the
contract. A `model_drafted` contract had one reader fewer: the quotes, the
tests and the numbers in the claims were compared by programs, and a second
reading has not been made.

### References of January 2027

`depth.py` found 1,198 older contracts without an independent test. They were
not weak for one reason:

| Evidence they had | Contracts | With a reference now |
|---|---|---|
| only messages of errors or stored values | 199 | 114; most others build, check or store objects |
| a reference computed with another Uncertis function that the method calls | 130 | 80 |
| a property, such as a symmetry or a bound | 869 | 294, beginning with the functions that others call most |

The references are in `tests/test_references_*.py`, with 23 more for contracts of
January 2027. Each test writes its reference out: exact fractions, a list of all
outcomes, a closed form, or quadrature with its own rule. Its claim names the
functions of the library that the reference uses, and nearly all use none
(`shared_dependencies: []`). One of the 511 functions did not agree: the risks
with an error relative to the reading lost the readings above the largest true
value. The others did.

35 more numeric functions have a reference in `tests/test_references_of_the_rest.py`,
and all of them agreed. 732 contracts are left without an independent test; about 150
of them return numbers, the others build, check or store objects.

### Running the cited tests

```powershell
python -X utf8 -B -m science.ykn.cited_tests --workers 2
python -X utf8 -B -m science.ykn.cited_tests --method uncertis.dft
```

`tests/test_ykn_contracts.py` compares the quotes. `cited_tests.py` runs the tests
that the claims cite and watches whether each one starts the function of its
contract. It needs Python 3.12 or later and about fifteen minutes with two workers.
On 1 January 2027, 8,021 cited tests passed and none failed. 33 were skipped: they
need the slow tier, SciPy, the compiled kernels, Windows or a file that is not in the
repository. Three do not start the function of their contract; they check the formula
behind its claim with other functions:

- `test_residual_risk_does_not_depend_on_the_time` for `avoidance_decision_time`;
- `test_displacement_rate_of_a_circular_orbit` for `avoidance_correction`;
- `test_damping_alone_never_holds_a_vacuum_point` for `hover_gain_budget`.

### Code shared by a method and its reference

```powershell
python -X utf8 -B -m science.ykn.shared_code --method uncertis.dft
python -X utf8 -B -m science.ykn.shared_code --workers 2 --write
```

An independent test compares a method with a reference. When both run the same
function, an error in it is on both sides and the test passes. YKN asks every such
claim to name what is shared (`oracle.shared_dependencies`) and since `3e4a7281` does
not count a claim for a release that leaves it out (SE4017). 4,261 older claims left
it out.

`shared_code.py` finds it by running the cited tests. Python reports every function of
the library that starts, with the call in the test that led to it, and the text of the
test says on which of these calls the quoted assertion rests. It needs Python 3.12 or
later and about 45 minutes with two workers for all claims. The result of January 2027:

| Independent claims | Number |
|---|---|
| the reference shares no code with the method | 5,026 |
| the reference shares functions, which the claim names | 881 |
| claims on station keeping that do not say it yet | 58 |

The shared functions are mostly the Cholesky factorization (98 claims), the error
function of Python and the quantile of its normal law. 400 of 3,797 contracts have only
claims that share code, and 147 of these share a function of their own module. A
reference without common code is missing there. There were 456 and 192 before
`tests/test_references_of_their_own.py` gave 58 methods a reference that is written out
in the test. One of the 58 did not agree: `shift_sample_size` refused 478 of 790 ordinary
shifts, and its old tests had used the one shift of the published example.

23 claims rest on no call of the method in the test, for example on a counter or a file,
and were filled in by hand. An input of the method that the reference uses too counts
as shared, so a claim can name too much.

The program also lists assertions that call the method more than once and nothing else
of the library. 139 were read. 16 compared the method with itself, such as a value in
bits with that in nats. They are code tests now, and the six functions that had no
other reference have one in `tests/test_references_written_out.py`.

### Assumptions

An assumption is a condition that no code checks: the observations are
independent, the model is correct, the chain has converged. Its id starts with
`A.`, its kind is `analytic`, `empirical` or `intended_use`, and a name has one
kind everywhere. `assumptions.json` holds the names that methods share, each with
a sentence that states it and a sentence that says what fails when it does not
hold. YKN compares conditions by name, so two methods with the same assumption
are found together only when both use the shared name. A name of its own is for
an assumption of one method.

```powershell
python -X utf8 -B science/ykn/depth.py
python -X utf8 -B science/ykn/depth.py --list "without an independent test"
```

`depth.py` counts the contracts without an assumption, without a limitation and
without an independent test, and the exported functions without a contract. It
measures how much is said, not whether it is right.

### Bounds in numbers

An executable condition can state a bound as `constraints`, such as
`{"terms": {"n": 1}, "op": ">=", "value": 2}`. YKN compares them when it joins
methods: `ykn method assumptions A B` reports a conflict if one input cannot meet
both. Of 17,812 executable conditions 6,921 state one; before January 2027 there
were 1,968.

```powershell
python -X utf8 -B science/ykn/bounds.py
python -X utf8 -B science/ykn/bounds.py --words
```

`bounds.py` reads the bound from the line that the condition quotes, so a stated bound
is what the code refuses, not what a reader took from the docstring:

- a test that raises is read from its syntax tree;
- a checking function such as `_positive(x, "x")` is called with numbers on both sides
  of every boundary;
- a call that hands an input on unchanged, such as `_run_chain(..., beta=beta)`, has
  the bounds that the called function or class checks on every call.

The program compares all stated bounds with the code:

- 6,892 agree with the line that they quote;
- 2 differ on purpose: the code takes a fraction one rounding error above 1 for 1;
- the lines of the other 27 cannot be read, mostly because they check the entries of a
  list, and the program says why.

What the reading changed in the contracts:

| Change | Conditions |
|---|---|
| bound added to a condition that said it in words only | 2,718 |
| sentence rewritten, mostly because it said "is valid" or "passes the check" and the check has a bound | 353 |
| condition added for a bound that the function checks itself and no condition named | 651 |
| condition added for a bound that a called function or class checks on every call | 1,591 |
| line quoted anew, because it stood beside the check | 13 |
| two inputs of a contract that were one quantity to YKN | 22 contracts |

The bounds of called functions were also tried from outside. The cited tests were
replayed with numbers just outside of 1,575 of them, in 4,414 calls, and the code
refused every one. The docstrings give a range for 3,070 single numbers; 2,529 of these ranges
are bounds in the contracts now, before 945. The others are mostly checked in one
branch only, by the method of an object, or hold for one option of the function.

A bound on the number of entries is written on the axis of the input (`n` of a list
of shape `["n"]`). Comparisons of two inputs, such as `lower < upper`, stay in words:
YKN cannot decide them without a solver. So do bounds with irrational numbers.

### Review queue

```powershell
python -X utf8 -B science/ykn/review_queue.py
python -X utf8 -B science/ykn/review_queue.py --json
python -X utf8 -B science/ykn/review_queue.py --stamp <method-id> ... --round <name>
python -X utf8 -B science/ykn/review_queue.py --stamp <method-id> ... --part summary --round <name>
python -X utf8 -B science/ykn/review_queue.py --accept-unflagged --round <name>
python -X utf8 -B science/ykn/review_queue.py --drafted
```

A review is never repeated on what it already covered. `review_stamps.json`
records each review as a stamp: the reviewer (`person`, `model`, `drafter` or
the risk rule), the round, the git revision and a fingerprint of what the
reviewer read. `drafter` is the model that wrote the text: programs compared
every quote with the code and the tests, and nobody else has read it.
`--drafted` lists what has only this reader. The fingerprint has one digest each for the function's source, the
summary with the limitations, the conditions, and every claim's wording and
tests. Each digest is taken over the syntax tree. Layout, comments and
citation decorators such as `@source(review=...)` therefore leave it
unchanged. The digest does not use `ast.dump`, whose text depends on the
Python version; stamps made on 3.12 hold on 3.11 and 3.13 (ADR-0614).

With `--part` a stamp renews the fingerprint of one part (`source`, `summary`,
`conditions` or `claims`) and names its reader under `parts`. The other parts
keep their reader and stay in the queue if they changed.

The queue lists a contract only for what is new since its stamp:

| Reason | What the reviewer reads |
|---|---|
| `not_reviewed` | the risky claims |
| `source_changed` | the summary and the risky claims |
| `summary_changed` | the summary |
| `conditions_changed` | nothing; the basis checks cover conditions |
| `claims_changed` | each claim that is new, reworded or whose test changed |

Within a queued contract only risky claims go to a reviewer. The rule
`risk-v1` was measured on the three review rounds above (3,920 contracts,
9,231 claims, 378 claims changed by a reviewer). It flags a claim for one
of three reasons:

| Flag | Claim | Changed when flagged | Changed otherwise |
|---|---|---|---|
| `external_reference` | an independent test against an external implementation or a published value | 12.1% and 8.3% | — |
| `shared_code_reference` | an independent test whose body calls other Uncertis code | 7.3% | 2.6% |
| `quantifier` | the proposition says each, every, all or any | 6.6% | 3.7% |

The flags mark 44% of the claims and held 78% of the changes. Unflagged
claims changed in 1.6% of cases. They are accepted without a model review,
and their stamp names the rule as reviewer. Conditions changed in 0.4% of
cases and are not sent to a reviewer; the rule is named for that part only.

The register was seeded from history. Each contract is stamped as of the
commit that applied its review. The pilot is stamped as of `6ddbe96d`, the
last commit before drafting began. On this seed the queue is empty.

In January 2027 the source of 712 functions had changed since their last review,
mostly by the added checks. For 559 of them, with at most eight changed lines, the
change was read and nothing else, because it only adds a check or writes the same
formula in another way; where it touches the text of the contract, the text was read
too. For 151 others the code was read next to the summary. Five summaries described an
earlier way of computing, such as the Hessenberg iteration that `eigen_general` no
longer uses, and were corrected. The stamps have the round `change-2027-01`. The reader
was a model each time. Two functions of station keeping still wait.

A new contract enters the register with a stamp, which
`tests/test_ykn_contracts.py` requires. After a review round, stamp the
reviewed contracts. Then accept the queued contracts that have no risky
claim with `--accept-unflagged`.

### Checks that keep them tied to the code

`tests/test_ykn_contracts.py` fails when the code and a contract drift
apart:

- every contract's symbol exists and declares that method ID;
- every quoted condition line is still in its function;
- every claim's tests exist and one of them contains its quoted assertion;
- every required claim has cases;
- every claim's oracle is one of YKN's kinds, and an independent test has
  one;
- every quoted sentence of an assumption or a limitation stands in the place the
  contract names;
- an assumption has one kind everywhere, and a shared one the kind in
  `assumptions.json`;
- every contract has a review stamp, and every stamp a contract.

`prepare.py` removes method and claim inputs that no register entry
produces, so a withdrawn contract or a dropped claim leaves no stale input.
The catalog build refuses a summary over 200 characters and a float bound.

### Trust query

```powershell
python -X utf8 -B science/ykn/trust.py EQ-INF-CI-WILSON-001 --depth 3 --summary
```

The query grades one equation on two independent scales:

| Scale | Levels, weakest first | Read from |
|---|---|---|
| source | `none`, `pending`, `locator_checked`, `equation_read`, `mapping_reviewed` | the `review` state of the implementations' `@source` declarations |
| tests | `none`, `code_test`, `independent`, `independent_passing` | the contracts of the implementations, their claims and the recorded evidence |

It then follows the equation dependency graph upstream. The report names
the weakest equation that the subject certainly rests on. Uncertain edges
are listed apart and do not lower the grade. Grades are ordinal summaries
of recorded facts, not probabilities, and each grade lists the records
behind it. The `tests` grade reads the evidence recorded locally, so run
the claim tests first.

### Reading queue

```powershell
python -X utf8 -B science/ykn/reading_queue.py --limit 20
python -X utf8 -B science/ykn/reading_queue.py --readable
python -X utf8 -B science/ykn/reading_queue.py --json
```

`trust.py` grades one equation; this query ranks the works that would settle
the most. An equation waits for a work while its best source link is `none` or
`pending`. `reach` counts the waiting equations of a work and every equation
that certainly rests on one of them. `--readable` keeps the works with a known
open or archived copy. On 22 December 2026, 2,627 of 3,499 equations waited,
and 569 of them name no external work.

The rank says where reading pays, not what the reading will find. Only a
checked locator or equation changes `review`.

### Limits of the encoding

The drafts labelled each claim's reference in finer terms than YKN's oracle
kinds. `cases.json` keeps that label in `x_oracle` and maps it as follows:

| `x_oracle` | YKN `oracle.kind` |
|---|---|
| `hand_derivation`, `closed_form` | `hand_derivation` |
| `independent_implementation`, `published_value` | `independent_implementation` |
| `mathematical_property`, `regression_value`, `specification` | `none` |

A claim mapped to `none` is a `code_test`. A convergence study whose test
records no refinement data is also a `code_test`.

Executable conditions use the pilot's `summary.constraint` checker. YKN's
main branch does not register that checker.

## Source attribution

```powershell
python -X utf8 -B science/ykn/equation_links.py --attributions uncertis.core._checks.confidence_probability
python -X utf8 -B science/ykn/equation_links.py --attributions 'uncertis.core.batch.batch_from_pointwise.<locals>.evaluate'
```

`@source` links a definition to a work in the bibliography. `@equation`
links it to an equation in the Uncertis registry. `where` holds the
chapter, section or equation number. For a project contract, `where` can
point to the matching entry in `docs/references.md`, which links to the
governing ADRs. Local functions and overload signatures can also cite
sources in their docstrings.

`review` records how far the link between definition and source was
checked. No state tests the code:

| `review` | What was checked | What it does not show |
|---|---|---|
| `pending` | nothing yet | that the locator is right |
| `locator_checked` | the locator was found in an archived copy of the work, the passage describes what the definition does, and a quote is kept | that the code computes what the passage states |
| `equation_read` | the equation or algorithm at the locator was compared with the code, which agrees up to the conventions in the docstring | numerical correctness, or that every branch and default follows the equation |
| `mapping_reviewed` | a person reviewed the whole mapping from work to code | numerical correctness |
| `disputed` | code and passage disagree; `note` says how | — |

Numerical correctness rests on the tests, oracles and benchmarks.

A docstring is what `help()` shows, so its locator has to agree with the one
that was looked up. `test_attributions.py` fails when a docstring names a part
of a work that no checked `@source` of the same function names (ADR-0614).
Correct whichever of the two is wrong: a checked declaration can carry a wrong
label too.

Model readers can set `locator_checked` and `equation_read` only through a
checker. The checker must find the reader's quote and equation label on the
cited page of the archived text. An independent reader audits a sample of
each round.

The attribution query reports code declarations, docstring citations and
bibliography locations. Citations that reach the bibliography through an
equation appear in that equation's `source_citations`. `prepare.py` reports
definitions without a citation and IDs without a registry entry. Paired
property accessors share a qualified name, so the native scanner reports
them as `unsupported`.

### Bibliography in YKN

`prepare.py` turns every entry of `docs/references.md` into a YKN reference and
every `@source` of a method into a citation of its contract. `ykn check
--offline` then finds a missing work, a repeated DOI and a link without a
locator. An entry without a title of its own, such as a source file, keeps its
description as the title.

```powershell
python -X utf8 -B -m ykn export --format bibtex --all-references --output <new directory>
```

After editing an entry, run `python tools/literature.py resolve --only <key>`.
`tests/test_literature_archive.py` fails while the manifest is out of step.

## Equation roles and call chains

```powershell
python -X utf8 -B science/ykn/equation_links.py --equation EQ-INF-CI-WILSON-001
python -X utf8 -B science/ykn/equation_links.py --calls uncertis.uq.propagation.study.OutputDistribution.exceedance_interval --depth 3
```

The equation query lists the definitions linked to an equation ID with
their roles. A definition can have several roles:

| Role | Meaning |
|---|---|
| `computes` | the definition evaluates the equation |
| `uses` | it relies on the result |
| `displays` | it renders the equation |

Each role carries its basis. Reviewed roles come from `equation_roles.json`.
The others are inferred from four sources: the registry, operations in the
function body, rendering, and delegation.

- `formula_lines` marks the expressions that repeat a documented formula.
  `registry_delegate` marks a registered entry point that returns a
  helper's result.
- A registered entry point often checks inputs and leaves the arithmetic to
  helpers that cite the same equation. The index follows calls and lexical
  nesting from the entry point. A helper that does arithmetic and cites no
  other equation `computes` with basis `registry_call_tree`; its
  `registry_entry` names the entry point. The entry point itself computes
  only if no such helper does arithmetic. If no linked definition does
  arithmetic, the entry point stays unclassified.
- A function that encloses a computing local function `uses` the equation
  with basis `lexical_scope`.
- `classification: context_only` marks overload signatures and docstrings
  that describe the equation only as background, for example "No equation
  is evaluated.".
- A link with no role and no classification is still to be reviewed.

The call query walks callers and callees to the requested depth. Each edge
records the caller, the callee and the call-site lines. `resolution` says
how each call site was resolved:

| Resolution | Basis |
|---|---|
| direct | a named function, an import or a re-export |
| receiver type | an annotation or compatible assignment, followed through fields, return values and iterable items, and narrowed by `isinstance` |
| property | the individual getter, setter or deleter |
| `dataclass_post_init` | constructing a dataclass runs its own or inherited `__post_init__` |
| callback | a forwarded argument or captured parameter, with the binding parameter and the sites that supplied it |
| protocol | operators, comparisons, indexing, iteration and built-ins such as `len` on a known receiver type; reflected operators are listed as candidates |
| dispatch | literal dictionaries and observed `getattr` strings, including methods of known subclasses |

Method calls follow the C3 order of resolvable bases. External and
unresolved calls are counted in `other_call_sites`. The graph lists possible
source paths, so overrides and callbacks supplied at run time can leave gaps.

## Equation dependency graph

`equation_graph.json` follows YKN's
`schemas/revalidation_graph.schema.json`. An edge `from -> to` says that `to`
rests on `from`:

| Relation | From | To | Basis |
|---|---|---|---|
| `source` | `reference:REF-X` | `equation:EQ-Y` | the register's `Source` line names the reference |
| `registry_reference` | `equation:EQ-A` | `equation:EQ-B` | the formula, `Domain` or `Source` of EQ-B names EQ-A |
| `registry_mention` | `equation:EQ-A` | `equation:EQ-B` | only `Meaning`, `Code` or `Status` of EQ-B names EQ-A; always `certain: false` |
| `uses_result` | `equation:EQ-A` | `equation:EQ-B` | code computing EQ-B calls code computing EQ-A |
| `computes` | `equation:EQ-Y` | `implementation:<symbol>` | the definition's `computes` role |
| `calls` | `implementation:<callee>` | `implementation:<caller>` | the caller runs the callee directly or through at most three definitions that compute no equation |

The schema allows one edge per ordered pair. When both the register and the
code link a pair, the edge takes the stronger relation, `uses_result`, and
the evidence file keeps both reasons.

An edge is `certain: false` in these cases:

- it rests only on `lexical_scope` or a documented use;
- it is a `calls` edge with a callback, dispatch or protocol step;
- it is the doubtful half of a two-way pair, which the evidence file records
  as `{"relation": "doubt", "basis": ...}`:
  - `register_states_the_reverse`: a `uses_result` edge runs against the
    register's own `registry_reference`;
  - `register_names_both_ways`: two records name each other in formula,
    `Domain` or `Source`;
  - `code_links_both_ways`: the code links the pair in both directions.

A cycle of `calls` edges is recursion and stays certain. A change to an
equation therefore reaches every implementation that runs code computing it.
No node claims a complete dependency list, because derivations and
assumptions are not encoded. `ykn.experimental.graph.graph_problems`
accepts the graph.

`docs/equation-dependencies.json` summarises the equation-to-equation edges.
The math reference renders them as `Builds on` and `Used by` lines, and a
`registry_mention` as `See also`. `equation_links.py --equation` lists them
as `rests_on` and `supports`.

## Evidence and validity queries

```powershell
python -m ykn method find --operation uq.gaussian.rule --fact degree=5 --fact dimension=32 --include-conditional --include-incompatible --json
python -m ykn method questions uncertis.directional_gaussian_rule --fact line_points=5 --fact complement_degree=7 --json
python -m ykn method show uncertis.orbital_cubature_transform --fact dimension=6 --memory --json
```

Locally recorded evidence is `self_declared`. A passing record limited to a
fixture supports the matching claim only within that fixture. The
collision-validation claim is still open, so the audit reports it.

`method find` reports static suitability with placeholder claim statuses. Use
the live audit for support. In a validity result, read `validity.controls`
together with its condition and method ID. `by` selects the inclusive
integer interval that applies. A summary check can reject an input, but
analytic assumptions still need assessment. The memory query adds the
declared signature, source documentation and pinned research records with
their dependencies and attempts; `memory.missing` lists unresolved pins.

## Blind evaluation

```powershell
python -X utf8 -B science/ykn/blind_contexts.py <frozen-contexts.json>
python -X utf8 -B science/ykn/verify_memory.py <frozen-contexts.json>
python -X utf8 -B science/ykn/blind_replay.py <frozen-contexts.json> <run-directory>
```

Generate both prompt views after recording evidence. Use a fresh output
directory whenever the questions, models, prompt views or protocol change.

The questions and routes are in `blind_questions.py`. Each route retrieves
the same methods, either from the repository's declarations or from the YKN
catalog, and both arms see the relevant registers. The protocol:

1. The scoring key is generated before the candidate runs.
2. The candidate model gets one prompt, with no tools and no access to the
   key.
3. A separate grading session sees only the question, the response, an
   opaque ID and the key.

`results.json` holds paired quality and token summaries. Token counts come
from the provider and cover input, cached input and output. Session time
includes the model request and Codex startup, not repository discovery or
the catalog build.

### Three-way replay

```powershell
python -X utf8 -B science/ykn/three_way.py <previous-contexts.json> <current-contexts.json> <original-run-directory> <output-directory> --workers 8
```

Inputs are the original run directory, its frozen contexts, and a second
snapshot from the updated catalog. Use an empty output directory, or reuse
one to resume an interrupted run.

| Stage | Effect |
|---|---|
| `--stage prepare` | checks the question set, context and rubric digests, repository excerpts, candidate IDs and audits offline |
| default | generates 72 answers, then 72 individual blind reviews |
| `--stage report` | recomputes `results.json` and `paired-breakdown.json` from saved sessions, without calling a model |

Totals count cached input once and report grading separately. The
repository arm uses frozen excerpts. All three arms use the same known
regression questions, so a study of generalisation needs a new holdout
set.

## Tests

The regression tests of the call graph, the role index and the equation
graph build small source trees. They run without YKN or Uncertis on
`PYTHONPATH`. Without YKN, the check against
`ykn.experimental.graph.graph_problems` is skipped:

```powershell
python -X utf8 -B -m pytest -q science/ykn/test_relationships.py science/ykn/test_equation_graph.py
```
