# ADR-0666: Inputs that reach a goal

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0620, ADR-0622, ADR-0642

## Context

`accessibility` says that a car or a satellite with two wheels can reach every state, and names the brackets that give the missing
directions. It does not say with which inputs. Collocation starts from rest or from a straight line, where the derivative of the end
point does not contain the brackets, and fails for exactly the systems for which they matter.

## Decision

1. `steer` searches inputs that are sums of a few waves. It starts from random loops, for which the derivative of the end point has full
   rank, and moves the end point to the goal with damped Newton steps of smallest size.
2. The derivatives come from the Taylor integrator with sensitivities for all coefficients. The last corrections use the integrator with
   its smallest error, so the reported distance is that of the plan and not of a coarse model.
3. The effort is lowered afterwards. The result is a local minimum, and the documentation says so.
4. A failure is a normal result: `reached` is false, and the message names the number of directions if brackets do not give all of them. No
   exception is raised, because a search that fails proves nothing.
5. `rates` accepts any arithmetic. The end point of a plan can be proved with `verified_flow`; no second function is needed.
6. No obstacles and no limits. Collocation with the plan as first guess is the way to add them.

## Measurements

- 600 random pairs of states for six systems with three to five states: see the part `steering` in
  [verification](../research/groups-and-operators/verification.md).
- Known optimum of the smallest system of this kind: effort 6.317 after 15 steps against `2 pi = 6.283`.
- Parking a car one length sideways: 104 integrations, 3 seconds; six of six seeds reach the goal, and five of them have an effort within
  8 % of the best one. The end point is proved within `1e-9` in another 3 seconds.
- An order of 16 with a tolerance of `1e-8` takes half of the time of order 12 with `1e-10` for the same result.

## Consequences

- The search depends on the seed. Another seed can give another way with less effort, and for systems with poles, such as the tangent of a
  steering angle, some seeds lead to large angles. `typical` controls this.
- With one wave systems that need brackets of three fields are often not reached. Two waves are the default.
- Plans are open loops. With disturbances a new plan has to be made on the way, or a feedback added around the path.
