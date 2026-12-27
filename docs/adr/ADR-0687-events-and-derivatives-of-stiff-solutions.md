# ADR-0687: Events lie at the end of a step, and derivatives belong to the steps that were made

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0686

## Context

Usual programs search events on the polynomial within a step. This polynomial is less accurate than the ends of the steps, so the times of events were worse than the tolerance promised. And derivatives by parameters were missing for stiff
equations.

## Decision

1. The polynomial only gives a first guess. Then the step is repeated with other lengths until the event lies at its end.
2. An event can stop the integration or change the state. After a jump the unknowns without a derivative follow from the constraints again.
3. Derivatives by parameters come from the differentiated equations of the stages, solved directly. They are exact derivatives of the steps that were made.
4. Their error takes part in the choice of the steps. This makes steps shorter after jumps and is the price for derivatives that can be trusted.
5. The derivative of the time of an event is returned, and derivatives are carried through jumps.

## Alternatives

- The same iteration for the derivatives as for the solution: cheaper for many unknowns, with one more tolerance.
- Derivatives backwards in time: better for many parameters and one result. They need all steps to be stored and are left for later.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- Two zeros between two of the nine places that are looked at in a step are missed. `longest_step` is the remedy.
- The cost of the derivatives grows with the third power of three times the number of unknowns, unless the matrix is narrow.
