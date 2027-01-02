# ADR-0761: Samplers against exact laws

- Status: Accepted
- Date: 2026-12-31
- Builds on: ADR-0734, ADR-0743

## Context

The Markov chains run in compiled code since ADR-0734, which returns the bits of the Python functions. So both could be wrong in the same way. The tests of the samplers compare means of some thousand draws with exact numbers and allow several percent. A sampler with a small error in its acceptance would pass them.

More draws alone do not help. A chain that starts somewhere needs an unknown number of steps to reach its law, and the standard error of its mean is an estimate as well.

## Decision

1. Every chain of the comparison starts at an exact draw of its law. A right sampler leaves the law unchanged, so all states are exact draws, and independent chains give a standard error without an estimate of the autocorrelation. Gandy and Scott describe tests of samplers that rest on the same fact ([REF-GANDY-SCOTT-2020](../references.md#ref-gandy-scott-2020)).
2. `tools/sampler_laws.py` compares ten million draws of twelve samplers with seven laws, and parallel tempering with one. The laws are normal, skewed, with heavy tails, with two humps, curved, with walls, and with ten scales. The results are in `benchmarks/results/sampler_laws.json` and on the page [samplers.md](../research/computing-core/samplers.md).
3. `tests/test_sampler_laws.py` makes the same comparison with 20,000 to 200,000 draws, in Python and in compiled code.
4. Twelve planted errors, one or two for each sampler, show that this test finds a wrong acceptance, a wrong weight or a wrong interval.

## Evidence

- 84 of 85 comparisons are within four standard errors, where five were allowed. The mean square of all errors is one, as it must be.
- The sampler without U-turns with its own settings misses the end of the curved law by 5.8 standard errors. Sixteen more numbers from eight repeated runs have the right mean. Few chains reach this end and stay there for long, so the standard error is too small if fewer of them do. The library warns in all of these runs.
- All planted errors are found, with 6.4 to 492 standard errors.

## Consequences

- The test takes about ten seconds and needs NumPy.
- The comparison says nothing about how long a chain needs from another starting point.
- No sampler had to be changed.
