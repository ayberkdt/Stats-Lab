# ADR-0286: Attitude interpolated from sampled quaternions and second-order moments of a moving attitude

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0272 gave a frame whose Z-Y-X angles are polynomials in time, with the
first-order covariance of the rotated vector, and ADR-0251 gave the second
order of one static rotation and of a chain of links. Three items were left
open: an attitude that is not a polynomial in time (quaternions known at
sample times), the covariance of the attitude between the samples, and a
second-order covariance when the errors of a moving attitude or of a composed
attitude are not small.

No source was read for this change. The spherical linear interpolation, the
left and right Jacobians of the rotation group, the series of Baker, Campbell
and Hausdorff for the rotation group and Isserlis' theorem are classical and
are labelled as not read; the first-order Jacobians of the interpolated
attitude and the second-order moments are derived here, and every one is
checked by an independent route in the tests (the sine formula, finite
differences, the polynomial trajectory, exact quadrature, a closed form, the
exact quaternion product and seeded simulations).

## Decision

1. **A new module `measurement.frames.attitude_interpolation` (layer 5)**, standard
   library only, importing `measurement.frames.rotations`,
   `measurement.frames.attitude_trajectory`, `measurement.frames.rotation_uncertainty` and
   `measurement.frames.time_frames` without changing them:
   - `SampledAttitude`: unit quaternions at strictly increasing times with a
     joint covariance of the small-angle errors of all samples, in the target
     or the source frame, so that errors of different samples may be
     correlated; `SampledAttitude.independent` builds the block-diagonal case;
   - `slerp`, `rotation_vector_of`: the interpolation `exp(s log(q_2 q_1^-1))
     q_1` on the shorter arc and the logarithm [EQ-MEAS-TIME-080];
   - `interpolate_attitude`, `InterpolatedAttitude`, `rotate_interpolated`:
     the interpolated quaternion, the Jacobian `[A_1 | A_2]` with respect to
     the errors of the two neighbouring samples, the first-order covariance in
     both frames and the rotated vector [EQ-MEAS-TIME-081];
   - `rotate_at_time_second_order`: the rotated vector of a polynomial
     attitude with Gaussian errors of the coefficients that are not small, as
     a `PropagatedPoint` of order two [EQ-MEAS-TIME-082];
   - `compose_attitude_uncertainty`, `ComposedAttitude`: the mean and the
     covariance of the rotation-vector error of a composition of two uncertain
     rotations, correlated or not [EQ-MEAS-TIME-083].
2. **The interpolation error is first order.** The covariance of the
   interpolated attitude is `[A_1 | A_2] Sigma_pair [A_1 | A_2]^T`, equal to the
   sample covariance at a sample time and equal to the polynomial result for a
   constant-rate rotation.
3. **The second order is a truncated polynomial.** The rotated vector and the
   composed rotation vector are written as polynomials of total degree three in
   the Gaussian errors; the mean keeps the terms of degree two and the
   covariance those up to degree four, with the Gaussian fourth moments. The
   order is counted as in `measurement.frames.rotation_uncertainty`: the neglected
   terms are of degree six.
4. **The angle errors of the polynomial attitude are Euler-angle errors.**
   `rotate_at_time_second_order` expands in the errors of the Z-Y-X angles, not
   in a small rotation vector, so it is not the same function as
   `rotate_with_attitude_uncertainty_second_order` of ADR-0251, whose errors
   are Gaussian rotation vectors. The two agree in the first-order part.

## Consequences

- The Jacobians of the interpolation are first order in the sample errors.
  No second-order covariance of the interpolated attitude is provided, and the
  interpolation does not extrapolate: a time outside the sampled interval is
  refused.
- For a constant-rate rotation the interpolated covariance equals the
  polynomial one only for errors that keep the motion a constant-rate rotation
  (an error of the yaw, of the yaw rate and constant offsets of the pitch and
  roll). An uncertain pitch or roll rate bends the path, and the interpolation
  between the samples then differs from the polynomial result (relative 3.4e-3
  in the tested case); this is a property of the two models, not an error.
- The interpolation follows the shorter arc between consecutive samples; two
  samples a half turn apart (`|delta| = pi`) have an ambiguous arc, and a
  sequence that turns by more than a half turn between samples is
  interpolated through the shorter way round.
- The sample errors are small-angle errors with a Gaussian law; a covariance
  of a quaternion and the second-order covariance of an interpolated vector
  are not provided.
- `compose_attitude_uncertainty` gives the moments of the rotation vector of
  the combined error, not of a vector rotated through the composition; for a
  vector the chain function of ADR-0251 is the existing route.
- Near `|phi| = pi` the rotation-vector error of a composition is not defined
  uniquely, and the series is only meant for errors well below that.

## Verification evidence

`tests/test_measurement_attitude_interpolation.py` (no roadmap fixture; oracles
recomputed in the tests; 29 tests, about 20 s including the package import):

- Interpolation: the exponential form equals the sine formula (largest
  `1 - |q . q'|` 2.2e-16 over three pairs and five fractions), the relative
  angle grows linearly with the fraction (1e-14), the ends are reproduced and a
  flipped sign of the second sample gives the same curve, the logarithm
  inverts `from_rotation_vector` (1e-14), and a fraction outside `[0, 1]` or a
  quaternion that is not a unit one is refused.
- Jacobians of the group: `J_l J_l^-1 = I` on both sides of the series switch
  (1.8e-14) and `exp(v + e) = exp(J_l e) exp(v)` by differences (1e-11).
- First order: the Jacobian of the interpolated error equals dense central
  differences of the exact curve (sine formula) in both error frames at five
  fractions (largest difference 1.6e-10); the covariance at a sample time is
  the sample covariance for three correlated samples in both frames (largest
  relative difference 1.1e-15); a constant source-frame offset is interpolated
  exactly (1.0e-17); the target and source covariances are related by the
  matrix of the interpolated attitude (1e-12); the rotated vector equals
  `rotate_with_attitude_uncertainty` (1e-14).
- Polynomial trajectory: for a yaw-rate rotation with errors in the yaw, the
  yaw rate and constant pitch and roll the interpolated covariance equals
  `attitude_error_covariance` in both frames at six times (largest relative
  difference 4.6e-16); with an uncertain pitch rate the relative difference is
  3.4e-3.
- Simulation of the interpolation: 12000 seeded draws (scale 0.002) give a
  largest absolute z-score of 2.24 (target) and 2.05 (source) over three means
  and six covariances.
- Second order of a moving attitude: the first-order part equals
  `rotate_at_time` (1e-12, with and without a vector covariance); one yaw
  error of variance 0.09 on `e_1` gives `E[y_1] = 1 - v / 2` and
  `diag(v^2 / 2, v - v^2, 0)` (1e-15) and the missing terms of the exact
  moments are `v^2 / 8 - v^3 / 48` and `2 v^3 / 3 - v^4 / 3`; against exact
  quadrature (5 nodes, 15625 points) for scales 0.08, 0.04 and 0.02 the
  relative covariance error is 3.79e-2, 9.44e-3, 2.36e-3 at first order (ratios
  4.01 and 4.00) and 1.18e-3, 7.34e-5, 4.58e-6 at second order (ratios 16.1 and
  16.0), and the mean error 2.9e-4, 1.8e-5, 1.2e-6; in 25000 seeded draws
  (scale 0.11, vector covariance) the largest absolute z-score is 2.74 at
  second order and 72.1 for the nominal vector with the first-order covariance.
- Second order of a composition: the series equals the exact quaternion
  product to 2.2e-5, 1.3e-6 and 8.2e-8 for scales 0.2, 0.1 and 0.05 (ratios
  16.4 and 16.2); the first-order covariance is `R_2 S_1 R_2^T + S_2` (target)
  and `S_1 + R_1^T S_2 R_1` (source) at 1e-12; an exact second link gives
  `R_2 S_1 R_2^T` (1e-12); the mean for correlated links equals `1/2 E[a x b]`
  (1e-14); against quadrature (4 nodes, scales 0.16, 0.08, 0.04) the
  covariance error is 4.31e-3, 1.07e-3, 2.67e-4 at first order and 3.02e-5,
  1.87e-6, 1.17e-7 at second order (target frame), 3.12e-3, 7.76e-4, 1.94e-4
  and 2.01e-5, 1.25e-6, 7.78e-8 (source frame); in 25000 seeded draws (scale
  0.35) the largest absolute z-score is 2.68 at second order and 9.48 at first
  order.
- Refusals: a constructor with equal or empty frames, fewer than two samples,
  repeated times, a quaternion count that differs, a quaternion that is not a
  unit one, a covariance of the wrong size or an unknown error frame; a time
  outside the sampled interval; a vector in another frame; a composition with
  an asymmetric 6 x 6 covariance, a short matrix, an unknown error frame or a
  non-unit quaternion.
