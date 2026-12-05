# ADR-0242: Week dates, the basic format, time stamps with an offset and a clock model

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.frames.leap_seconds` reads and writes only the extended calendar format
in UTC (`YYYY-MM-DDThh:mm:ss[.f]Z`) and refuses every other offset;
`measurement.data.quality.fit_clock` aligns a local clock to a reference with a
straight line and equal noise. Work package 02 of the measurement roadmap kept
four things open: week dates, the basic format without separators, time
stamps with a non-zero UTC offset, and a clock model that relates a relative
clock to an absolute scale with the uncertainty of a converted time.

No source was read for this change. The calendar rules of the week date are
classical and were not read from the standard; they are verified against the
standard library. The clock model is derived here from the linear
least-squares model and checked by independent routes in the tests.

## Decision

1. **New module `measurement.frames.time_calendar` (layer 5)**, standard library only:
   - `iso_week_date`, `date_from_week`, `weeks_in_iso_year`, `WeekDate`
     [EQ-MEAS-TIME-040];
   - `parse_iso8601_date`, `format_iso8601_date` and `parse_iso8601` for the
     extended and the basic layout, never mixed in one string
     [EQ-MEAS-TIME-041];
   - `OffsetReading`, `offset_text_to_tai`, `tai_to_offset_text`: the offset is
     a whole number of minutes, only the minute is shifted, the second `60`
     keeps its label in every zone and is accepted exactly when it is the
     inserted second of a day in the leap-second table (the shipped IANA
     table by default) [EQ-MEAS-TIME-042].
2. **New module `measurement.frames.clock_model` (layer 5)**, standard library and
   `uncertis.numerics.linalg` only:
   - `fit_clock_model` fits `T - r = a + rho x + c x^2 / 2`, `x = r - r_0`,
     by weighted (standard uncertainties) or generalised (dense covariance)
     least squares, `degree` 1 or 2 [EQ-MEAS-TIME-043];
   - `ClockModel.to_absolute` converts a relative reading with the propagated
     uncertainty and flags extrapolation [EQ-MEAS-TIME-044];
   - `ClockModel.to_relative` inverts the conversion in closed form and
     `ClockModel.elapsed_absolute` gives the absolute time between two
     readings with the shared parameters taken into account
     [EQ-MEAS-TIME-045].
3. **Restrictions stay explicit.** Layouts the standard might allow but that
   were not read (reduced precision, ordinal dates, offset `-00:00`,
   mixed layouts, a time without an offset) are refused with a message, never
   guessed. A converted time outside the span of the comparisons is flagged,
   not refused, and its uncertainty covers the fitted parameters only.

## Consequences

- `parse_iso8601_utc` and `UtcCalendar` are unchanged. `UtcCalendar.isoformat`
  writes a fraction of 0.9999996 or more as `.000000` (it formats with
  `.6f` and drops the integer digit); `OffsetReading.isoformat` rounds to six
  digits and caps at `.999999` instead. The first is left as it is here.
- The converted absolute time is a float in seconds: for a TAI reading counted
  from 1900 (about 4e9 s) the spacing of floats is about 5e-7 s, so a round
  trip through such a stamp returns a relative reading with an error of that
  order. A model fitted to an absolute scale with a small epoch does not have
  the limit.
- Not started: a model with a rate that changes in steps (clock adjustments),
  comparisons with an uncertainty in the reading `r_i` itself, a model
  error for extrapolation, time zones by name or with daylight saving rules
  (only fixed offsets are read), ordinal dates and reduced precision.

## Verification evidence

`tests/test_measurement_time_calendar.py` (19 tests; no roadmap fixture, the
standard library as oracle):

- Week dates for all 73414 days from 1900-01-01 to 2100-12-31 equal
  `date.isocalendar()` (year, week, weekday), the inverse equals
  `date.fromisocalendar`, and the four text layouts equal the standard
  library's text and parse back; the 36 years of 53 weeks in 1901 to 2100
  equal the set from the rule on the weekday of 1 January.
- 20000 seeded instants at ten offsets: the UTC fields equal
  `datetime.astimezone`, the four layouts write back to the same text;
  2000 instants round trip through TAI in all four layouts.
- The 27 leap-second days of the printed list (all steps +1 s): 23:59:60Z is
  exactly one TAI second after 23:59:59Z and before midnight, and the same
  stamp is written and read at +05:30, -05:00, -03:30 and +14:00 in the
  extended and the basic week layout; 2016-12-31T23:59:60Z is
  2017-01-01T05:29:60+05:30; a local second 60 elsewhere is refused.

`tests/test_measurement_clock_model.py` (16 tests; no roadmap fixture):

- The fit equals an exact rational (`Fraction`) generalised least-squares
  solution with a dense covariance at relative 1e-12: parameters 4.8e-16,
  2.8e-16, 1.3e-16, covariance 4.3e-15, `chi^2` 4.4e-14 (2.8272327159816655
  against 2.827232715981791); also for the diagonal case and for `degree` 1;
  `degree` 1 with equal uncertainties and `r_0 = 0` equals
  `measurement.data.quality.fit_clock` at 1e-12.
- The converted time and its uncertainty, with and without a reading
  uncertainty, equal the exact evaluation at relative 1e-12; the inverse
  uncertainty equals a finite-difference delta method at relative 1e-6; the
  elapsed time uses the shared parameters (differs from the root of the sum
  of the variances by more than 1e-5 s).
- Seeded coverage, 4000 refits: z-scores inside the span, outside the span
  and of an elapsed time have means -0.0003, -0.0098, 0.0021, variances 1.020,
  0.996, 0.983 and 0.9485, 0.9485, 0.9478 inside +-1.96; the mean `chi^2` is
  3.99 for 4 degrees of freedom; all within four Monte Carlo standard errors.
