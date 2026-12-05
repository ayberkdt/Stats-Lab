# ADR-0272: Time-dependent attitude polynomials and daylight-saving rules from POSIX time-zone strings

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0183 and ADR-0198 gave frame rotations, quaternions and the first-order
covariance of a rotated vector for one static attitude, ADR-0251 added its
second order and chains of uncertain links, and ADR-0242 added ISO 8601 time
stamps with a fixed UTC offset. Two items were left open: a frame whose
attitude changes with time, with uncertain parameters of that change, and a
named time zone whose offset changes with daylight-saving rules.

No source was read for this change. The Z-Y-X rotation matrix, the grammar of
the POSIX `TZ` string, the three date forms of a rule, its defaults and the
Gregorian day count are classical and are labelled as not read; the kinematic
matrix of the Z-Y-X angles, the first-order covariance and the angular
velocity with their Jacobians, the transition instants, the offset in force
and the resolution of a local reading are derived here and checked by
independent routes in the tests.

## Decision

1. **A new module `measurement.frames.attitude_trajectory` (layer 5)**, standard
   library only, importing `measurement.frames.rotations` and `measurement.frames.time_frames`
   without changing them:
   - `AttitudePolynomial`: a frame `source -> target` whose yaw, pitch and
     roll are polynomials in `t - epoch` with a joint covariance of the
     `3 (degree + 1)` coefficients [EQ-MEAS-TIME-070];
   - `rotate_at_time`, `TimedRotation`, `attitude_error_covariance`: the
     rotated vector with `J Sigma J^T + R S_x R^T`, `J = -[y]x E T`, and the
     equivalent small-angle covariance in the target or the source frame
     [EQ-MEAS-TIME-071];
   - `angular_velocity_at`, `AngularVelocity`: `omega = E a'` in the target or
     the source frame with its first-order covariance [EQ-MEAS-TIME-072];
   - `rotation_zyx`, `euler_rate_matrix`: the closed-form matrix and the
     kinematic matrix.
2. **A new module `measurement.frames.posix_time_zone` (layer 5)**, standard library
   only:
   - `parse_posix_tz`, `PosixTimeZone`, `TransitionRule`: the grammar `std
     offset [dst [offset],start[/time],end[/time]]` with the `Mm.w.d`, `Jn` and
     `n` date forms [EQ-MEAS-TIME-073];
   - `PosixTimeZone.transitions`, `utc_offset`, `is_dst`, `abbreviation`,
     `Transition`: the instants of the transitions and the offset in force
     [EQ-MEAS-TIME-074];
   - `local_to_utc`, `PosixTimeZone.resolve`, `to_local`, `LocalResolution`,
     `LocalInstant`: the local reading to UTC with the ambiguous and the
     nonexistent readings flagged and the fold of a UTC instant
     [EQ-MEAS-TIME-075];
   - `days_from_civil`, `unix_seconds_from_civil`, `civil_from_unix_seconds`:
     the day arithmetic.
3. **The static result is the special case.** At any time, and at a
   degree-zero polynomial, `rotate_at_time` equals
   `rotate_with_attitude_uncertainty` with the covariance of
   `attitude_error_covariance` in both angle conventions.
4. **The angles are Z-Y-X angles.** The coefficient covariance is a covariance
   of angles, not of a small rotation vector; the kinematic matrix `E` maps one
   to the other and is singular at a pitch of plus or minus `pi / 2`. The module
   reports `|cos(pitch)|` as `gimbal_margin` and does not refuse.
5. **POSIX seconds, no leap seconds.** The time-zone code works on POSIX
   seconds (every day has 86400 seconds). The leap-second tables of
   `measurement.frames.leap_seconds` are not used, and the second 60 of a UTC reading
   is refused.
6. **Restrictions of the grammar are the library's own choice**, not read from
   the standard: a daylight name without rules is refused (the default rules
   are implementation defined), offsets are limited to 24 hours, transition
   times to plus or minus 167 hours, names to three or more letters or a
   quoted name of letters, digits, plus and minus.

## Consequences

- The covariance is first order in the coefficient errors. Against exact
  quadrature its relative error falls with the square of the coefficient
  standard deviations (a factor 4.00 per halving), so it is usable for small
  errors only; no second-order result is provided for time-dependent angles.
- The angle covariance depends on the parameterisation. The same physical
  uncertainty is a different `Sigma` for another Euler sequence, and near a
  pitch of plus or minus `pi / 2` a small physical error is a large angle
  error.
- A polynomial attitude is a model of the motion, not an estimate of it; the
  coefficients and their covariance are supplied by the caller (for example
  from a fit). A rate that is not polynomial, a quaternion-valued motion and a
  correlation between the vector and the coefficients are not provided.
- The offset in force is that of the rule for every year, also before the rule
  existed and after it changes. History is not represented: a zone whose rule
  changed (the United States before 2007, Australia before 2008) agrees with
  the tz database only from the year the rule began, as the tests state.
- A string that sets a daylight name without rules, a rule time of more than
  167 hours, a zone name below three characters, a leading colon or any text
  after the rules is refused.
- A nonexistent local reading has no UTC instant. The two instants returned
  are the readings with the offset before and the offset after the
  transition, as `zoneinfo` does for `fold = 0` and `fold = 1`; the choice is
  the caller's.
- Zones without a POSIX string (more than one rule in force over the years),
  the abbreviation tables of the tz database, a leap-second-aware local time
  and the conversion of an ISO 8601 stamp through a named zone are not
  provided.

## Verification evidence

`tests/test_measurement_attitude_trajectory.py` (no roadmap fixture; oracles
recomputed in the tests; 15 tests, about 19 s):

- Kinematics: the closed-form matrix equals `Quaternion.from_euler_zyx` and a
  product of three elementary rotations (2.8e-16), the columns of the
  kinematic matrix equal the vectors of `dR/da_j R^T` by central differences
  (1e-9) and `det E = -cos pitch`. The angular velocity equals the Richardson
  difference of the exact rotation matrix, `R' R^T` and `R^T R'`, at three
  times (3.0e-13); a constant attitude has zero angular velocity and
  covariance.
- Static equality: at four times of a degree-one attitude and at a
  degree-zero one, in both angle conventions and with a vector covariance, the
  rotated vector and its covariance equal `rotate_with_attitude_uncertainty`
  (largest relative covariance difference 6.7e-16).
- Jacobians: the Jacobian of the rotated vector equals dense central
  differences of the quaternion route (3.1e-10) and that of the angular
  velocity those of the exact one in both frames (1.2e-7, the noise of the
  nested differences).
- Quadrature: over the six coefficients of a degree-one attitude (4 nodes per
  dimension, 5 nodes agree to 5.0e-9) the relative error of the first-order
  covariance of the rotated vector is 9.44e-3, 2.36e-3 and 5.90e-4 for
  coefficient scales 0.04, 0.02 and 0.01 (ratios 4.00 and 4.00), the mean shift
  of the exact law 8.1e-3, 2.0e-3 and 5.1e-4, and that of the angular velocity
  3.34e-3 and 8.36e-4 (target frame) and 5.70e-3 and 1.43e-3 (source frame)
  for the scales 0.04 and 0.02.
- Simulation: 12000 seeded draws (scale 0.004, with a vector covariance) give
  a largest absolute z-score of 1.58 for the rotated vector and 1.67 for the
  angular velocity over three means and six covariances each.

`tests/test_measurement_posix_time_zone.py` (no roadmap fixture; oracles
recomputed in the tests; 18 tests, about 23 s on a loaded machine):

- Day arithmetic: the day count equals `date.toordinal` for every day of 1900
  to 2100 and for 3000 seeded days of years 1 to 9999, and civil fields round
  trip for 5000 seeded instants between 1906 and 2160.
- Rule dates: all 420 `Mm.w.d` rules in each year of 1990 to 2030, `Jn` for
  1 to 365 and `n` for 0 to 365 in the years 1900, 1999, 2000, 2001, 2023, 2024
  and 2100 equal a day-by-day walk of the calendar; 20 strings parse, write and
  parse again to equal zones; 20 malformed strings and the out-of-range rule
  fields are refused.
- Hand-worked 2024 instants: New York 2024-03-10T07:00Z and 2024-11-03T06:00Z,
  Berlin 2024-03-31T01:00Z and 2024-10-27T01:00Z, Sydney 2024-04-06T16:00Z and
  2024-10-05T16:00Z; the US rule has one ambiguous and one nonexistent local
  hour among the 8784 of 2024, and the instants of the two local readings are
  `start + 1800` and `start - 1800` (02:30 on 10 March) and `end - 1800` and
  `end + 1800` (01:30 on 3 November).
- Reference rule: eight rules with the three date forms, negative times, times
  beyond a day, a southern pair and a daylight offset below the standard one
  equal an interval-based evaluation with `datetime` arithmetic at every hour
  of 2004 to 2006 and at one second before, at and after each transition of
  1999 to 2031; every instant of a 90-minute grid of 2005 returns to itself
  through local time and the fold, and the skipped or repeated span of each
  transition equals its jump.
- `zoneinfo`: the offset agrees at every hour for Berlin, Dublin, London and
  Athens from 2000, New York from 2007, Sydney and Auckland from 2008 and Nuuk
  from 2024, all to 2030, and every sixth hour for Kolkata and Tokyo from 2000
  to 2030 (1852592 comparisons, 0 differences); 3950 local readings within
  three hours of the transitions (3318 unique, 316 ambiguous, 316
  nonexistent) agree in status and in both instants with the folds of PEP 495;
  every local hour of 2024 in New York, Dublin and Sydney and the fold of every
  UTC half hour agree. The tests skip, with the reason, when `zoneinfo` has no
  data for a zone.
