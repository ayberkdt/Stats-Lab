# ADR-0605: Velocity feedback near a rotating body

- Status: Accepted
- Date: 2026-12-21

## Context

The bound of ADR-0604 on the position gain holds for velocity gains that only
take energy out. A counterexample at the Earth-Moon triangular point showed
that a velocity gain which adds energy in one direction needs no position gain
at all. Where that is possible, and how fast the errors can then decay, was
open. A hold on velocity alone needs no knowledge of the position, for example
with Doppler or optical-flow measurements.

## Decision

`uncertis.engineering.aerospace.velocity_hold` adds three functions, for the
motion `x'' + 2 w x x' = H x - K x - C x'` with any real velocity gain `C`.

- `velocity_hold_limit` returns the fastest possible decay rate,
  `det(K - H)^(1/6)`, or zero if the determinant is not positive
  ([EQ-AERO-VHOLD-001]).
- `velocity_hold_feedback` returns a velocity gain for any slower rate.
- `one_axis_position_gain` returns a gain along one axis that makes velocity
  feedback possible where it is not. No gain with a norm up to the smallest
  eigenvalue of `H` in size does, and the gain returned approaches that bound
  as the rate asked for tends to zero ([EQ-AERO-VHOLD-002]).

The proofs are in `formal/StatsLabFormal/VelocityHold.lean`.

## Status of the result

Classical: an odd number of unstable directions cannot be held by velocity
terms. Kelvin, Tait and Chetaev treat gyroscopic stabilisation without damping and
its loss when damping is added; here the velocity term is unrestricted. Known
for generic systems: an even number can be held [REF-UDWADIA-2020]. For
symmetric matrices the best rate of decay and its attainment are due to Freitas
and Lancaster [REF-FREITAS-LANCASTER-1999], of whom only the abstract was read;
the first version of this record missed that. The assignment of all modes for a
given stiffness and the bound on the position gain are potentially novel;
literature verification is incomplete.

## Consequences

- Triangular libration points can be held without a position gain, at most at
  the rate `(6.75 m (1 - m))^(1/6)`, 0.658 times the orbital rate for the Earth
  and the Moon. Collinear points cannot.
- Over the equator of a rotating sphere every height above the synchronous
  radius can be held and none below it.
- At a collinear point the smallest useful position gain pushes away from the
  point along the track. With two unstable directions the velocity terms can
  hold both.
- The feedback is active and may add energy. Friction alone holds no point
  outside the body (ADR-0604).
- At the fastest rate the six modes coincide and react to a relative error `d` of
  the field like `d^(1/6)`. A clearly slower rate is much less sensitive.
- The Sun is not in the model. At L4 its tide leaves a motion of up to about 3000 km
  and costs about 80 m/s a month if the reference point ignores it
  (`benchmarks/velocity_hold.py`).
- The margin is small where an eigenvalue of `K - H` is small. At the
  triangular point an error of the force gradient of 0.9 % of its largest
  eigenvalue can already defeat every velocity gain. A position gain buys margin.

## Not decided here

- The velocity gain of least size or of largest margin.
- Delay, thrust limits, measurement noise and changes of the field in time.
