# ADR-0210: TDB, UT1, the Earth rotation angle and Greenwich mean sidereal time

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.frames.time_frames` converts between TAI, GPS, TT and UTC through a
leap-second table, and `measurement.frames.leap_seconds` ships the IANA copy of that
list. Work package 02 of the measurement roadmap still lacked the time
arguments that Earth-orientation formulas need: `TDB - TT`, UT1 from UTC with
a published `UT1 - UTC` table, the Earth rotation angle, sidereal time, and
the carry of the uncertainty of `UT1 - UTC` into the angle.

## Decision

1. **New module `measurement.frames.earth_time` (layer 5)**, standard library only,
   importing `measurement.frames.time_frames` and `measurement.frames.leap_seconds` without
   changing them:
   - `tdb_minus_tt`, `tdb_minus_tt_at`, `julian_centuries_tt`: the seven-term
     series of eq. (2.6) of USNO Circular 179 [EQ-MEAS-TIME-020];
   - `Ut1UtcTable`, `ut1_epoch`, `delta_t_seconds`, `mjd_of_utc`: UT1 from UTC
     by linear interpolation between daily values of a caller-supplied
     table, refusing readings outside the table, between rows further apart
     than allowed, across a leap second (also at 23:59:60) and on dates the
     leap-second list does not cover; eqs. (2.7) to (2.9)
     [EQ-MEAS-TIME-021];
   - `bulletin_a_ut1_minus_utc`, `ut2_minus_ut1`, `besselian_year`,
     `BulletinAPrediction`: the prediction formula printed in IERS Bulletin A
     of 26 November 2026 [EQ-MEAS-TIME-022];
   - `earth_rotation_angle` (both printed forms), `earth_rotation_period_seconds`,
     `earth_angular_velocity`: eqs. (2.10) and (2.11) [EQ-MEAS-TIME-023];
   - `greenwich_mean_sidereal_time`: eq. (2.12) [EQ-MEAS-TIME-024];
   - `Ut1UtcTable.ut1_minus_utc_uncertainty`: variance of the interpolated
     value, derived here [EQ-MEAS-TIME-025];
   - `utc_to_earth_time`, `EarthTimeChain`,
     `earth_rotation_angle_uncertainty`: the chain UTC to TAI, TT, TDB and
     UT1, with `u(theta) = omega u(UT1 - UTC)`, derived here
     [EQ-MEAS-TIME-026].
2. **UT1 is a split day count.** `Ut1Epoch` keeps whole days and a fraction
   since J2000.0 UT1, so the angle keeps double precision (about 3e-14 rad)
   where one Julian date would lose about 40 microseconds.
3. **The prediction formula is not presented as a model of the table.** The
   bulletin states that its formula does not reproduce its printed
   predictions; the function is documented as an extension rule beyond the
   table. The conversion of an MJD to Besselian years is not printed in the
   bulletin; the function uses the conventional definition, from general
   knowledge and not read here, and says so.
4. **No TDB scale object.** The time-scale enumeration has no TDB, so the
   chain carries `TDB - TT` and the TDB reading as plain seconds.

## Consequences

- The equation of the equinoxes (eqs. 2.13 and 2.14), apparent and local
  sidereal time, polar-motion corrections to the longitude (eq. 2.16), the
  longer Fairhead and Bretagnon series for `TDB - TT` (and so the claimed
  10 microsecond accuracy of the truncated series), clock models between a
  relative clock and an absolute scale and an update path for the leap-second
  list remain open.
- The printed errors of the bulletin are used as standard uncertainties of
  the rows and the default correlation between neighbouring rows is 0; the
  text read does not define the column or state a correlation, so both are
  assumptions of the caller, exposed as parameters.
- The circular prints no worked numerical value of the Earth rotation angle
  or of sidereal time; only its constants and bounds are reproduced as
  printed numbers, and the formulas are checked by exact rational arithmetic.
- Interpolation refuses an interval that contains a leap second instead of
  interpolating on either side; a reading on the day of a leap second
  therefore has no `UT1 - UTC` unless a row falls at its own midnight.

## Verification evidence

No roadmap fixture exists for these functions; the oracles are the printed
numbers, the bulletin rows and exact arithmetic.
`tests/test_measurement_earth_time.py`:

- Circular 179: 1977-01-01 00:00:00 TAI is 00:00:32.184 TT, JD
  2443144.5003725 (to half a unit of 1e-7); `AT = 32 s` on the first of each
  month from 1999 through 2005, 31 s on 1998-12-31 and 33 s on 2006-01-01;
  `86400 / 1.00273781191135448 = 86164.09890369035107` s against the printed
  86164.0989036903511 at half a unit; `2 pi 1.00273781191135448 / 86400 =
  7.29211514670698e-5` rad/s against the printed 7.292115e-5, difference
  1.47e-12 against half a unit of 5e-12; the printed ratio 1.002738 against
  the rate; `max |TDB - TT| = 1.6412e-3` s on `T` from -4 to 2, below the
  printed 2 ms (the printed 10 microsecond accuracy of the truncation is not
  checked).
- Eq. (2.6): seven terms typed from the page image give the same sum to
  1e-15 at six epochs; the value at `T = 0` is -9.575743e-5 s.
- Bulletin A of 26 November 2026: the seven rows MJD 61364 to 61370 and their
  errors are returned exactly at their own dates; linear interpolation
  equals the exact rational formula to 1e-14 at five times of day on each of
  six intervals; noon of MJD 61369 gives -0.08449 s; `DUT1 = -0.1` is the
  rounding of every row; `TAI - UTC = 37` on MJD 61371; refusals outside the
  table, past the last row, across the 2016-12-31 to 2017-01-01 leap second
  (and at 23:59:60), at a gap of two days and after the expiry of the list.
- Prediction formula, not reproduced: at MJD 61371, 61377, 61400, 61500,
  61600 and 61700 the formula minus the printed value is -0.0310, -0.0281,
  -0.0248, +0.0122, +0.0251 and -0.0209 s (the bulletin says the formula "will not
  reproduce" the predictions); for MJD 61371 the printed -0.08587 s would
  need `UT2 - UT1 = -0.04511` s while the series stays above -0.0343 s, so no
  Besselian year convention reproduces it.
- Earth rotation angle: 0.7790572732640 at J2000.0 UT1; eqs. (2.11) and
  (2.10) agree with exact rational arithmetic to 2e-13 and 2e-11 rotations
  over 300 seeded epochs; a UT1 day adds 0.00273781191135448 rotations to
  1e-13.
- Sidereal time: 67310.54937707 s at `T = 0` and `theta = 0.7790572732640`;
  agreement with exact rational evaluation of eq. (2.12) to 1e-7 s at 100
  seeded epochs; a UT1 day adds 236.546949 s at fixed `T` (derived here).
- Uncertainty: the interpolation variance equals the closed form to 1e-18
  and, with correlation 0.6, a simulation of 200 000 pairs within four
  standard errors; `u(theta) = omega u(UT1 - UTC)` against central
  differences to 1e-6 and a simulation of 20 000 draws within four standard
  errors.
- Chain at 2026-11-25 12:00:00 UTC: TAI +37 s, TT +32.184 s, `TDB - TT =
  -1.0355e-3` s, `UT1 - UTC = -0.08449` s, `dT = 69.26849` s,
  `theta = 0.678058321750957` rotations and `u(theta) = 7.3827e-10` rad; `UT1`
  by `TT - dT` equals `UTC + (UT1 - UTC)` within 1e-6 s.

References: [REF-KAPLAN-USNO-C179-2005], [REF-IERS-BULLETIN-A-2026-11-26],
[REF-IANA-LEAP-SECONDS-LIST], [REF-JCGM-100-2008].
