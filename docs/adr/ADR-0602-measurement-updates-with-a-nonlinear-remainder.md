# ADR-0602: Measurement updates with a nonlinear remainder

- Status: Accepted
- Date: 2026-12-21

## Context

The extended Kalman filter drops the nonlinear part of a measurement. With a
large prior error and an accurate sensor the filter then reports a variance
far below its true error and may diverge. Flight filters inflate the residual
covariance by a factor chosen by experience, called underweighting
[REF-ZANETTI-DEMARS-BISHOP-2010]. The library had no update that remains
valid when the neglected part depends on the state error.

## Decision

`uncertis.inverse.filtering.remainder_robust` takes a bound `b` on the mean
square of the neglected part and nothing else about it. It gives the condition
under which the measurement can be guaranteed to help ([EQ-FILT-REM-001]), the
gain of smallest guaranteed error ([EQ-FILT-REM-002]) and a state update with a
covariance bound ([EQ-FILT-REM-003]). A measurement that cannot be guaranteed
to help is refused and the prior is returned.

The scalar statements are proved in
`formal/StatsLabFormal/NonlinearMeasurement.lean`.

`extended_kalman_filter` is unchanged. The bound `b` needs knowledge of the
curvature that the filter does not have.

## Status of the result

Not new as theory. The scalar law was derived here and then found to be the
one-state case of split covariance intersection, whose optimality is proved in
[REF-CROS-ETAL-2023]; the two agree to 2e-12 on 2000 random cases. What is added
is the use for a neglected remainder, the closed form with its threshold, and
a machine-checked proof of the scalar case. Whether others have used split
covariance intersection for this purpose was not settled.

A first version of the state update took the scalar gain along `P h'`. It was
replaced because its bound could have a larger trace and determinant than the
prior. The split is chosen by the determinant, which does not depend on units.

## Consequences

- For a range of 1000 with a cross-range deviation of 50, a radial deviation
  of 1 and noise variance 0.01, the ordinary update claims a variance of 0.0099
  and has a true one of 4.6, worse than the prior value 1. The new one
  refuses the measurement.
- The guarantee is a worst case over the dependence, so an update by the
  exact conditional distribution can be much better.
- With `n` states the update refuses a measurement when `n b >= q`, a
  stricter condition than the scalar `b >= q`, because it asks for a smaller
  determinant and not only for a smaller variance of the measured quantity.
- Only scalar measurements are handled. Independent components can be used one
  after another, with a new `b` each time.
