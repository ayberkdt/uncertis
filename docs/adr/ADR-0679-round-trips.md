# ADR-0679: Rules for carrying vectors are objects, and a turning body uses one

- Status: Accepted
- Date: 2026-12-26
- Builds on: ADR-0615, ADR-0678

## Context

Parallel transport existed for the rule of a metric only. Statistics needs a pair of other rules, and the most useful result about transport,
the change after a round trip, was missing. The same mathematics turns a satellite without a torque: its parts move around a loop,
and the body returns with another attitude.

## Decision

1. `Connection` holds the components as functions. Rules from a metric, from a cubic tensor of statistics and the dual of a rule are
   constructors, not classes of their own. The first lower index is the direction of the way, and this is written where the components are given.
2. `holonomy` checks that the curve is closed, also for coordinates that are angles, and refuses other curves.
3. `holonomy_angles` returns a signed angle for surfaces and angles without a sign for more dimensions, where the sign has no meaning.
4. `JointedBody` belongs to `dynamics.geometric`. It takes positions and attitudes of the parts as functions of the joints and needs no equations of
   motion: without a torque the attitude follows from the momentum alone.
5. `plan_turn` looks for the smallest ellipse of the joints with the wanted turn. The derivative of the turn is an integral of the
   curvature along the way, so no differences are taken.

## Alternatives

- The first version learned the derivative from its steps, with the area as the unknown. For the body of the tests it worked. For five random bodies out of five it
  gave up, although loops with small motions exist. The campaign found this, and the version was replaced.
- Loops with corners in the space of the joints: rejected. The joints would stop at every corner.

## Measurements

The numbers are in the [verification](../research/information-and-geometry/verification.md), the targets were fixed before the code.

## Consequences

- The plan is a local minimum. The docstring says so.
- An ellipse of two joints turns mainly about one axis. Other axes are refused with an error and not approximated.
- Planning takes seconds, not milliseconds. It is a design tool and no controller.
