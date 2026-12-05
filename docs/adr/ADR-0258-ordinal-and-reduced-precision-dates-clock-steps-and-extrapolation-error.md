# ADR-0258: Ordinal and reduced-precision dates, clock steps and the extrapolation error of a clock model

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0242 added ISO 8601 week dates, the basic layout, offsets and a clock
model with one quadratic offset function. Three items were left open: the
ordinal date (`YYYY-DDD`) and the dates of reduced precision (`YYYY-MM`,
`YYYY`, `YY`) were refused, a clock that was set at a known reading could only
be fitted by dropping the data before the step, and a time extrapolated beyond
the comparisons carried the uncertainty of the fitted parameters only.

No source was read for this change. The calendar rules are classical and are
labelled as not read; they are checked against the standard library over every
day of 1900 to 2100. The stepped clock model and the model error of an
extrapolation are derived here and checked by an exact rational solution, by
the existing clock model and by a seeded simulation.

## Decision

1. **A new module `measurement.frames.date_forms` (layer 5)**, standard library only:
   - `ordinal_date`, `date_from_ordinal_date`, `parse_ordinal_date`,
     `format_ordinal_date`, `days_in_year`, `OrdinalDate`: the day of the year
     in the extended and the basic layout [EQ-MEAS-TIME-060];
   - `DayInterval`, `parse_reduced_date`, `format_reduced_date`,
     `month_interval`, `year_interval`: a month, a year or a century read as a
     closed interval of days and written back only when the interval is
     exactly one of them [EQ-MEAS-TIME-061].
2. **A new module `measurement.frames.clock_steps` (layer 5)**, standard library only,
   that imports `core.timescales` and `numerics.linalg` without changing
   `measurement.frames.clock_model`:
   - `fit_stepped_clock_model`, `SteppedClockModel`: a separate offset after
     each step epoch with a shared rate and drift, by weighted or generalised
     least squares, and the size of a step with its uncertainty
     [EQ-MEAS-TIME-062];
   - `SteppedClockModel.to_absolute`, `ExtrapolatedTime`: the converted time
     with the parameter part, the model error `sqrt(q h^3 / 3)` of a frequency
     random walk of intensity `q` at the distance `h` from the span of the
     comparisons, and the reading error [EQ-MEAS-TIME-063].
3. **Refused, not guessed.** `YYYYMM`, the century 00, the year 0000, signs,
   spaces and non-ASCII digits are refused when reading a date; a step epoch
   that leaves a segment without a comparison, step epochs that do not
   increase and a negative `q` are refused by the clock model.
4. **A comparison at a step epoch belongs to the new segment**, and a reading
   after the last step lies in the last segment.
5. **The walk is an assumption, not an estimate.** The model error is added
   for a given `q`; the library does not fit `q` from the comparisons.

## Consequences

- The calendar rules were not read from the standard; the accepted layouts
  are a restriction the library chose and the standard may allow others.
- With no step epoch `fit_stepped_clock_model` equals `fit_clock_model`
  (difference 0), so existing results are not changed.
- The model error assumes the polynomial holds on the whole span and departs
  from it only beyond the nearest comparison; a clock that wanders inside the
  span makes the parameter uncertainty too small and is not covered.
- The steps are known epochs. Unknown change points, steps in the rate and a
  fitted walk intensity are not provided.
- The coverage of the extrapolation interval is checked at one setting
  (`q = 3e-18` 1/s, 40000 s beyond the span); a very different ratio of the
  two parts was not simulated.

## Verification evidence

`tests/test_measurement_date_clock_steps.py` (no roadmap fixture; oracles
recomputed in the tests; 26 tests, about 12 s):

- Ordinal dates: for each of the 73414 days of 1900 to 2100 the year and day
  equal `tm_yday` and the text equals `strftime('%j')` in both layouts, and
  both layouts read back to the day. The year length equals the distance of
  two 1 January dates for the years 1 to 9998, and day 365 or 366 is 31
  December for the years 1 to 9999 while one more day is refused. Sixteen
  malformed texts are refused (day 366 of 2023, 000, 367, year 0000, short and
  long fields, signs, spaces, full-width digits, other layouts).
- Reduced dates: the 2412 months of 1900 to 2100 equal `calendar.monthrange`
  (first day, last day, length) and write back to their text; each of the 201
  years has the days of its twelve months; the centuries 19, 20 and 21 have
  36524, 36525 and 36524 days and together the distance of their end dates;
  sampled days lie in exactly one month, year and century; fifteen malformed
  texts and six intervals without a reduced form are refused.
- Stepped fit (two steps, 14 comparisons): the parameters equal an exact
  rational GLS solution with explicit indicator columns to relative 5.9e-15
  and 6.9e-15 (degree 1), 5.9e-15 and 2.6e-15 (degree 2), for diagonal and for
  dense covariance, the covariance to 3.0e-15 (degree 1) and 1.4e-14 (degree 2),
  chi-squared to 2.9e-16 and 5.6e-14. Exact data give the offsets, rate and drift to 1e-9 and
  the step sizes 0.45 and -0.28 s, the step-size uncertainty equals the exact
  difference variance at 1e-12, a permutation of the comparisons changes the
  parameters by under 1e-10 relative, and with no step epoch the fit equals
  `fit_clock_model` (parameters, covariance, chi-squared, degrees of freedom
  and span; difference 0).
- Extrapolation: the parameter part equals `g' C g` of the exact dense
  covariance at 1e-12 at six readings inside and beyond the span in each
  segment; the model error equals `sqrt(q h^3 / 3)` at 1e-12 for five readings
  (h = 0, 3600, 10000, 33600 s); the three parts add in quadrature to the
  total; the exact rational variance of a trapezoid random-walk integral is
  `q h^3 / 3 (1 - 1 / (4 n^2))` for `n = 8, 32, 128`. In 3000 seeded refits
  the z-score of the extrapolated time has mean 0.0095, variance 1.016 and
  0.9453 inside +-1.96 (Monte Carlo standard error 0.0040), whereas the
  parameter uncertainty alone gives variance 5.33 and coverage 0.598; the
  z-score of the first step size has mean 0.0078, variance 1.017 and coverage
  0.9483.
