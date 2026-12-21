# ADR-0607: Return with velocity measurements alone

- Status: Accepted
- Date: 2026-12-21

## Context

ADR-0605 shows that no constant velocity gain holds a collinear libration point:
the determinant of the stiffness has the wrong sign. The proof needs a gain that does
not change with time. Whether a rule that changes with time can do it was open.
Velocity can be measured without position, for example from the aberration of
starlight [REF-CHRISTIAN-2019].

## Decision

`uncertis.engineering.aerospace.velocity_targeting` adds two functions.

- `velocity_only_correction` takes the transition matrices of two coasts and
  returns the matrix of the impulse between them ([EQ-AERO-VTARGET-001]). The
  rule is: stop, coast, throw, coast, stop. It works for a fixed point and
  along an orbit. It also returns the effect of the measurement errors.
- `velocity_only_hold_error` returns the position error along one unstable axis
  for two equal coasts, and the coast with the least one, `3.264 s / k`
  ([EQ-AERO-VTARGET-002]). Unequal coasts can leave less at the stops and more in
  between.

The rule exists for short coasts exactly when `det H != 0`. Otherwise no feedback
on velocity works, with or without memory. The proofs are in
`formal/StatsLabFormal/VelocityTargeting.lean`. That `C x = 0` for all coasts if
`H x = 0` enters `holdable_iff` as a hypothesis; it follows from
`constant_deviation` and the uniqueness of solutions.

## Status of the result

Known: periodic feedback on an output can place the poles of a linear system
[REF-CHAMMAS-LEONDES-1979]. The existence of some rule for `det H != 0` follows
from such theory. The explicit rule, the condition for the hold of a point near a
rotating body and the least error for equal coasts are potentially novel; literature
verification is incomplete.

## Evidence

`benchmarks/velocity_targeting.py`, full circular restricted three-body problem
of the Earth and the Moon:

- L1, L2: a start 1000 km away ends 20 and 27 km away after one cycle and 4
  and 11 m after two. With velocity errors of 1 cm/s the position error at the
  stops is 5.0 and 6.7 km, for 21 and 17 m/s a year. None of 200
  random force gradient errors of 3 % caused a failure.
- L3, L4: the field is nearly singular (`det H` 0.03 and -0.08). An error of 1 %
  of the force gradient made the hold unstable in 94 % and 80 % of 200 cases.
- Halo orbit about L2 with a period of 6.57 days: one cycle per orbit brings a
  start 1000 km away to 14 km in two orbits. With errors of 1 mm/s the
  position error is 0.5 km at the stop and at most 2.2 km along the orbit,
  for 12 m/s a year.

A first version of the error law was wrong. It ignored that the impulse is
computed from the measured velocity. The first simulation of one axis shared the
mistake; the simulation of the three-body problem showed it.

## Consequences

- The limit of ADR-0605 is a limit of constant gains.
- There is no limit on the rate, but coasts shorter than the best one raise the error.
- The cost grows in proportion to the velocity error. At 0.15 m/s, the value
  given in [REF-CHRISTIAN-2019] for 0.1 mas, the hold of L1 would cost about 310 m/s
  a year, so the rule is a fallback for a loss of position data and not a routine
  method at that accuracy.

## Not decided here

- The best pair of unequal coasts. For the largest error over a whole cycle a
  numerical search along one axis tends to `sqrt(7) / k` with a very short second
  coast and `sinh(k t) = 1` for the first; this is not proved, and short coasts
  need large impulses.
- Filters that use all velocity measurements (answered in ADR-0608), and errors of
  the impulses.
- Attraction of the Sun and an eccentric orbit of the Moon.
