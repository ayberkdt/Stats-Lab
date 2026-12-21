# ADR-0603: Time of an avoidance manoeuvre

- Status: Accepted
- Date: 2026-12-21

## Context

Before a predicted close approach an operator can move early, when a small
velocity change is enough, or wait until better tracking shows that no
manoeuvre is needed. A common practice is to decide 24 hours before closest
approach [REF-FERRARA-ETAL-2025]. The sources read find other times by
simulation or by learning; none gives a formula.

## Decision

`uncertis.engineering.aerospace.avoidance_timing` works with the time left `t`,
the required distance `D(t) = n s(t) + R` and the expected velocity change as
the only cost. It provides

- the expected manoeuvre of one decision, proportional to `D² / t`
  ([EQ-AERO-AVOID-001]);
- the time at which it is smallest, where `t D' / D = 1 / 2`
  ([EQ-AERO-AVOID-002]), proved in
  `formal/StatsLabFormal/AvoidanceTiming.lean` for the error model used here;
- the cheapest rule for decisions repeated after each prediction, by dynamic
  programming ([EQ-AERO-AVOID-003]).

The rule says when to decide. It is not a threshold for the miss distance: at
the chosen time the manoeuvre is made if the predicted miss is below `D(t)`.

## Status of the result

The trade is well known. The condition of slope one half and its consequences
are potentially novel; literature verification is incomplete.

## Consequences

`benchmarks/avoidance_policies.py` compares four policies on 1000 synthetic
close approaches, each tuned to leave 1 % of the collision probability. The
expected velocity change relative to a decision at 24 hours is on average

- 0.55 for the best single time (95 % interval 0.54 to 0.57);
- 0.44 for the repeated rule (0.43 to 0.45);
- 2.3 for restoring the full distance at every update (2.2 to 2.4).

The repeated rule costs 0.85 times the best single decision on average (0.847
to 0.860) and is dearer in 5 % of the cases. An execution error of 5 % changes
these means by less than 1 %. The numbers depend on the error ranges, which
were chosen by hand and are not fitted to conjunction messages.

## Not decided here

- The delay between decision and manoeuvre, a smallest impulse, the return to
  the original orbit and the cost of an interrupted mission.
- The second axis of the encounter plane.
- Times below about one revolution, where the displacement is not
  proportional to the time left.
