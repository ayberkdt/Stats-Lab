# ADR-0223: Equation of the equinoxes, apparent and local sidereal time, polar motion in longitude

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`measurement.frames.earth_time` (ADR-0210) carries the Earth rotation angle and
Greenwich mean sidereal time (eqs. 2.10 to 2.12 of USNO Circular 179) and
stated that the equation of the equinoxes, apparent and local sidereal time
and the polar-motion correction of the longitude were not implemented. Row 02
of the measurement roadmap lists them as open. Section 2.6.2 of the circular
(eqs. 2.13 to 2.16) and section 6.5 (eqs. 6.12 to 6.15, 6.20, 6.21) print the
formulas; the equation of the equinoxes needs the nutation in longitude and the
mean obliquity, which the circular gives in chapter 5 (eqs. 5.12, 5.15, 5.16,
5.19 and the table of the IAU 2000A series).

## Decision

1. **New module `measurement.frames.sidereal_time` (layer 5)**, standard library
   only, built on `measurement.frames.earth_time`, which is not edited:
   - `lunisolar_arguments`, `LunisolarArguments` and `mean_obliquity_arcsec`
     (eqs. 5.19 and 5.12) [EQ-MEAS-TIME-030];
   - `nutation_in_longitude_arcsec` with `NUTATION_LONGITUDE_TERMS_1_TO_30`,
     the first 30 of the 1365 printed terms (eqs. 5.15 and 5.16)
     [EQ-MEAS-TIME-031];
   - `equation_of_equinoxes_arcsec`, `equation_of_equinoxes_seconds` and
     `equation_of_equinoxes_complementary_arcsec` with the nine printed
     complementary terms (eq. 2.14) [EQ-MEAS-TIME-032];
   - `greenwich_apparent_sidereal_time`, `local_sidereal_time`,
     `sidereal_times` and `SiderealTimes` (eqs. 2.13 and 2.15)
     [EQ-MEAS-TIME-033];
   - `polar_motion_longitude_degrees`,
     `polar_motion_longitude_correction_arcsec` and
     `polar_motion_latitude_degrees` (eqs. 2.16, 6.20, 6.21)
     [EQ-MEAS-TIME-034];
   - `wobble_matrix` (closed and first-order forms) and `tio_locator_arcsec`
     (eqs. 6.12 to 6.15 and `s' = -47 microarcseconds T`)
     [EQ-MEAS-TIME-035].
2. **The nutation series is a partial sum and says so.** Only terms 1 to 30
   of the printed series are included; terms 31 to 1365 are not. The
   equation of the equinoxes takes the caller's own `Delta psi` (for example
   from the full series) through `dpsi_arcsec`, and the circular's series for
   `E` itself ends in "..." for terms it does not print; those are not
   included either. No truncation error is claimed, because the circular
   states none.
3. **Polar-motion formulas are first order and refuse the poles.** The
   circular says eq. (2.16) must not be used at polar latitudes without a
   bound, so latitudes with `|phi| >= 90` degrees are refused.
4. **Source reading is stated.** The equations were read from rendered page
   images of the circular (PDF pages 31, 59, 60, 78, 79 and 102); eqs. (5.12)
   and (6.2) were read from the text extraction only.

## Consequences

- LAST needs the polar-motion longitude; `sidereal_times` applies it, and
  `local_sidereal_time` takes whatever longitude the caller gives.
- The 30-term `Delta psi` is not a substitute for the full series at the
  milliarcsecond level; callers that need it supply `dpsi_arcsec`.
- The remaining items of row 02 (clock models, time-dependent rotations, the
  uncertainty of rotations beyond first order, time zones with a non-zero
  offset, basic-format and week dates, updating the shipped leap-second list,
  the longer `TDB - TT` series and a read source for the Besselian-year
  conversion) stay open.

## Verification evidence

`tests/test_measurement_sidereal_time.py` (34 tests, about 8 s). The roadmap
fixture catalogue has no entry for these functions, so no `FX-` identifier is
cited.

- The circular's worked term 6 of the nutation series: at `T = 0.25` the
  table row gives 0.016532474878505 arcsecond and the printed expression
  0.016532474878516 arcsecond (difference 1.1e-14).
- Equation (2.14) against an explicit-sine evaluation with exactly reduced
  arguments: differences at most 1.8e-15 arcsecond at `T = 0, 0.25, -0.3, 0.9`;
  `E(T = 0) = -12.780702212878` arcseconds with `Delta psi(T = 0) =
  -13.932486863682` arcseconds (30 terms).
- Equation (6.2): `Eo = theta - GAST` in arcseconds agrees with the printed
  equation of the origins within 1.4e-10 arcsecond at four epochs (limit set by
  cancellation of numbers near 1e5 s).
- `GAST - GMST - E / 15` below 7e-12 s; `LAST - GAST = 240 lambda` s modulo one
  day; one UT1 day advances GAST by 236.546949 s at fixed `T`.
- Fundamental arguments against exact rational evaluation: within 7.2e-13 rad
  at `T = 1`; mean obliquity at rel 1e-12.
- Polar motion: eq. (2.16) against the longitude of `W r` with the full matrix:
  differences 1.1e-10, 1.0e-10, 6.8e-12, 6.1e-11 degrees at four places,
  quartered when `xp`, `yp` are halved (ratios 4.00 to 4.05); the wobble matrix
  of eq. (6.15) equals `R3(-s') R2(xp) R1(yp)` to 1e-15, and the first-order
  matrix differs by 1.5e-12.
- Symmetry and periodicity: complementary sum odd in the arguments and periodic
  under `2 pi` in each; the correction odd in `(xp, yp)`, in latitude and under
  a half turn of longitude; refusals at the poles and for non-finite input.
