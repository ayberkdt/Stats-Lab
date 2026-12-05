# ADR-0307: Squad interpolation of sampled attitudes with a four-sample covariance

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.frames.attitude_interpolation` interpolates sampled unit quaternions by
the spherical linear rule and propagates the sample errors to first order
(ADR-0286). The angular velocity of that curve jumps at every interior
sample, which is a poor model of a moving body observed at a few instants.
Work package 02 of the measurement roadmap lists an interpolation by
quaternion splines as not started.

## Decision

1. **New module `measurement.frames.attitude_squad` (layer 5)**, standard library
   only, reusing `slerp`, `rotation_vector_of`, `SampledAttitude` and the left
   Jacobians of `measurement.frames.attitude_interpolation`:
   - `squad` and `squad_control_point` (pure values) and
     `squad_control_points` for a record [EQ-MEAS-TIME-090];
   - `squad_attitude` returning a `SquadAttitude` with the quaternion, the
     window of up to four samples it depends on, the `3 x 3 m` Jacobian of
     its error and the first-order covariance [EQ-MEAS-TIME-092];
   - `rotate_squad`, the rotated vector with that covariance.
2. **Classical parts are labelled.** The squad curve and the inner control
   point are classical and were not read; every property is tested against a
   route written in the test file.
3. **End rule.** The control point of the first and of the last sample is the
   sample itself, so the end intervals start (end) with the tangent of the
   spherical linear arc. This is a choice made here.
4. **Continuity is stated for the interval fraction.** The angular velocity
   at an interior sample is `(D_i - B_i) / 2` per unit of the interval
   fraction on both sides [EQ-MEAS-TIME-091]. For equally spaced samples this
   is continuity in time; for unequal spacing the velocity in time jumps by
   the ratio of the interval lengths. No time-scaled variant is provided.
5. **Covariance.** The error is propagated through every intermediate
   attitude as a left perturbation; the Jacobian has up to four blocks and
   includes the error of the control points. Second-order moments of an
   interpolated attitude are not provided.

## Consequences

- Equal spacing is required for the reduction to `slerp` of a constant-rate
  rotation and for continuity in time; with unequal spacing the control point
  of a constant-rate record is displaced by `|Delta_i - Delta_(i-1)| |w| / 4`.
- A relative rotation of angle `pi` between neighbours is outside the domain
  (the logarithm on the shorter arc is not smooth there).
- Other splines of quaternions (cubic, B-spline, time-scaled squad) and a
  second-order covariance of an interpolated attitude remain open.

## Verification evidence

`tests/test_measurement_attitude_squad.py` (no roadmap fixture, so no `FX-`
identifier; numbers from the run of this work package):

- control point against its right-sided form 1.1e-16, curve against a nested
  sine formula 1.1e-16, interpolation of the samples 1.1e-16, unit norm
  4.4e-16;
- constant-rate record with equal spacing: control points equal the samples
  and the curve equals `exp(t w) q_0` and `slerp` at 2.2e-16; with unequal
  spacing the control-point displacement equals `|Delta_i - Delta_(i-1)| |w|
  / 4` to 4.7e-16;
- angular velocity by one-sided differences with a Richardson step: equal
  spacing, closed form `(D_i - B_i) / (2 Delta)` on both sides to 7.5e-9,
  sides differ by at most 1.4e-8, while `slerp` jumps by 0.57 to 0.77 rad per
  unit time (equal to its closed form to 1.8e-11); unequal spacing, velocity
  times interval length equals the closed form to 3.0e-9; end tangents equal
  those of the spherical linear arcs to 6.2e-9;
- Jacobian against central differences of the exact curve of perturbed
  samples, both frames: 2.7e-10 (six samples), 2.0e-10 (three), 1.1e-10
  (two); two samples equal `interpolate_attitude` to 3.3e-16; covariance at a
  sample time equals the sample covariance to 3.7e-16;
- 6000 seeded draws of correlated errors of six samples: largest absolute
  z-score of three means and six covariances 1.53 (target) and 1.55
  (source).
