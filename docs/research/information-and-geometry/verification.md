# Information theory, geometry and gaps of the core: verification

What was measured, against the targets of section 4 of the [audit](README.md). The targets were fixed before the code and have not
been changed. A reference shares no code with the method. "Statistical" means that a statement holds for the random problems that
were drawn.

Run it again with `PYTHONPATH=src:. python -m tools.information_campaign --seed 1` (needs NumPy, SciPy, mpmath and Clarabel).
`--part` selects one row, another `--seed` draws other problems.

## Information theory

| Class of problem | Part | Problems | Worst result | Target |
|---|---|---|---|---|
| Capacity of finite channels | `channels` | 500 channels with 2 to 12 inputs and outputs; 8 closed forms in the tests | bounds `4.9e-11` apart; reference outside by `1.2e-9` | met |
| Capacity with a cost | `costs` | 200 | bounds `5.2e-11` apart; reference outside by `1.4e-9` | met |
| Rate and distortion | `rates` | 300 sources | bounds `5.1e-11` apart; reference outside by `2.7e-7` | met |
| Error of codes | `codes` | 41 sets of codes enumerated, 19 simulated | bound 1.35 to 6 times the mean error, never below | met |
| Best quantizer | `quantizers` | 200 | difference `3.4e-16` | met |
| Description length | `descriptions`, `trees` | 60 prices in rational numbers, 60 sums over all trees up to the depth 3 | `1.6e-15`, `1.5e-14` | met |
| Shortest histogram | `descriptions` | 100 | difference `1.5e-14` | met |
| Several variables | `several`, `parts` | 400 chain rules, 200 splits, 8 gates in the tests | `8.9e-16`; proved error `4.6e-11`; reference `2.6e-10` | met |
| Conditional information | `samples` | 5 normal laws with 1,000 points; 500 tests with and without a condition | 0.1 to 0.9 standard errors; 18 and 20 alarms, allowed are 13 to 38 | met |
| Limits | `tests`, `estimators` | 300 pairs of laws by enumeration, 8 estimators at 2 sizes | no exact error outside; every risk at least 1.13 times the bound | met |
| Projections | `projections` | 300 laws, 300 tables, 100 contradictions | means `8.3e-14`, bounds `9.4e-13` apart; all contradictions proved | met, see below |
| Information for control | `control` | 100 plants with 1 to 5 states, 12 of them with one state | cost off by `1.2e-13`, information by `3.8e-13`, `1.1e-9` above the lower bound; the formula for one state within `1e-12` | met |
| Geometric programs | `programs` | 300 programs, 100 contradictions | bounds `2.5e-10` apart, reference `1.1e-7`; all contradictions proved | none was fixed |

- The reference for capacities, rates, splits and geometric programs is the conic solver Clarabel 0.11.1 with exponential cones. Where it
  lies outside of the bounds, the error is its own: both bounds are evaluated with outward rounding. The largest value belongs to a
  source whose error limit is the smallest possible one, where no point lies inside the limits.
- Projections: with the seeds 2 to 6 one of 1,500 laws had bounds `1.1e-12` apart, just above the target of `1e-12`. Its multipliers are
  so large that the rounding errors of the means count.
- The evidence of context trees for a memory crossed the limit of 5 % in 1 of 2,000 sequences without memory, looked at 13 times each. The
  bound is careful: a mean over many trees pays for all of them.
- The limits of entropies from counts contained the exact value in all of 2,000 samples at 95 %. They are wide. The estimate was nearer
  to the exact entropy than the entropy of the shares in 1,443 of 2,000 samples, not in all.
- The bound for the end of a uniform law is 13 times below the risk of the best of four estimators over the range from 1 to 2. It has the right
  power of the number of readings and a poor factor.
