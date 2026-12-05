# ADR-0198: Shipped leap-second table, calendar strings and rotations

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`measurement.frames.time_frames` converts UTC only through a leap-second table the
caller supplies, refuses negative leap seconds, and parses no calendar
strings; its frame labels carry a caller-supplied rotation matrix and no
parameterisation, path composition or uncertain attitude (ADR-0183). Work
package 02 of the measurement roadmap asks for the shipped table, calendar
parsing with the second 60, the handling of a negative leap second, and
quaternion, Euler-angle and frame-graph support with attitude uncertainty.

## Decision

1. **New module `measurement.frames.leap_seconds` (layer 5)**, standard library
   only:
   - `IANA_LEAP_SECOND_TABLE` and `IANA_LEAP_SECOND_ROWS`: the 28 rows of
     the IANA copy of the IERS list (NTP seconds, `TAI - UTC`, date), the
     last-update stamp, the expiry (2027-06-28) and the hash line as printed.
     Dates before 1972 and on or after the expiry are refused; no leap
     second is extrapolated [EQ-MEAS-TIME-010].
   - `leap_list_hash` recomputes the five-group SHA-1 of the list. The recipe
     was not read from the readme of the list (it was not available); it is
     used because it reproduces the printed line.
   - `parse_iso8601_utc`, `utc_calendar_to_tai`, `utc_text_to_tai`,
     `tai_to_utc_calendar` and `UtcCalendar` for the extended format with the
     designator `Z` or a zero offset. The second `60` is accepted only as
     23:59:60 on a day before a one-second step of the table; a local time
     without an offset and a non-zero offset are refused with explicit
     messages [EQ-MEAS-TIME-012].
2. **Negative leap seconds.** `LeapSecondTable` gains `allow_negative`
   (default false, so a decreasing offset is still refused). With it, the
   UTC readings removed by a decrease are refused and TAI stays continuous
   [EQ-MEAS-TIME-011]. No negative leap second has occurred; only synthetic
   tables are tested.
3. **New module `measurement.frames.rotations` (layer 5)**: `Quaternion`
   (product, conjugate, inverse, rotation of a vector, matrix, axis-angle,
   rotation vector, Z-Y-X Euler angles with a gimbal-lock refusal),
   `rotation_to_quaternion`, `FrameGraph` (composition along a path, inverse
   links, refusal of a loop that does not close and of missing links) and
   `rotate_with_attitude_uncertainty` (first-order covariance of a rotated
   vector with a small-angle attitude error in the source or target frame)
   [EQ-MEAS-TIME-013] to [EQ-MEAS-TIME-016]. All are derived here.
4. **Epoch.** The shipped table has the epoch label of NTP seconds since
   1900-01-01; a stamp converts only when its epoch label is equal.

## Consequences

- The table expires: it must be replaced when a newer list is published, and
  the module refuses dates after the expiry instead of guessing. Whether the
  instant of expiry is covered is not stated in the file; it is excluded.
- Fractions of a second are floats and resolve about a microsecond at
  present dates.
- The standard that defines the calendar format and the readme of the list
  hash were not read; the accepted format and the hash recipe are stated as
  the library's own restriction and observation.
- Not started: time zones with an offset other than zero, basic-format and
  week or ordinal dates, TDB and UT1, an update path for the table, time-
  dependent rotations, rotation uncertainty beyond first order, and the
  covariance of a composed path of uncertain links.

## Verification evidence

No roadmap fixture exists for these functions; the oracle is the printed
list. `tests/test_measurement_leap_rotations.py`:

- all 28 rows: the NTP seconds equal the days since 1900-01-01 times 86400,
  `TAI - UTC` rises from 10 s (1972-01-01) to 37 s (2017-01-01) and equals
  the previous value one second before each step; 37 s holds up to
  2027-06-27; 2027-06-28 and 1971-12-31 are refused;
- the recomputed hash equals `a9bad145 84c31c70 758402aa b37bfd54 5923836a`;
  a changed last-update stamp gives another value; a hand-built table gives
  the same conversions as the shipped one;
- 23:59:59, 23:59:60 and 00:00:00 around 2017-01-01 are consecutive TAI
  seconds; all 27 leap-second days accept the second 60 and the other days,
  times and a missing table refuse it; local times, non-zero offsets and
  malformed strings are refused;
- a synthetic table with `d = 10, 9, 10`: UTC 998.999 s and 1000 s map to TAI
  1008.999 s and 1009 s, UTC 999 to 999.999 s are refused, and the round trip
  holds;
- `q q* = 1`, orthonormal `R(q)` with `det R = 1` at 1e-12 for 50 seeded
  quaternions, `R(p q) = R(p) R(q)`, `q v q* = R v`, matrix round trip over
  all four branches, Euler angles against `R_z R_y R_x` built from sines
  and cosines, gimbal-lock refusal at `+-pi/2`;
- frame graph composition order, inverse, loop closure and refusals;
- attitude covariance: `diag(0, c, b)` for the first axis, equal results for
  the two conventions at 1e-12, and a seeded simulation of 20000 exact
  rotations whose six covariance entries lie within two standard errors of
  the first-order values (largest deviation 1.9 standard errors).

References: [REF-IANA-LEAP-SECONDS-LIST], [REF-BIPM-TIME-METROLOGY],
[REF-JCGM-100-2008].
