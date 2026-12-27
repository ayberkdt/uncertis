# ADR-0691: Hidden Markov chains have exact sums, several starts and bounds of their entropy

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0023

## Context

Markov chains whose states are seen were complete. Chains that are seen through readings could only be written as a probabilistic program, whose exact sums work for a few states and short sequences and which cannot be fitted by maximum likelihood.

## Decision

1. `HiddenMarkovModel` computes likelihood, probabilities of the states, expected changes, the most probable sequence, forecasts and samples in time proportional to the length.
2. Readings are objects with three methods. Tables, normal laws and counts are ready-made, and a user can add others.
3. A fit starts several times and returns the ends of all starts. If the best one appears only once, the reader sees it.
4. A round that lowers the likelihood raises an error. This cannot happen with correct code, so it guards readings that a user writes.
5. For tables the entropy of the readings has a lower and an upper bound. It says how much a new reading tells and is the limit for compressing them.

## Alternatives

- A Bayesian treatment with unknown numbers of states: the probabilistic programs remain for that.
- Derivatives of the likelihood instead of rounds: faster near the end, and in need of a good start.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- Durations of the states are geometric. States with a typical duration need the semi-Markov processes, which cannot be hidden yet.
- The criterion for the number of states is a rule for long sequences and no test.
