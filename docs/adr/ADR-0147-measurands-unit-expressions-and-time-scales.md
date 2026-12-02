# ADR-0147: Measurands, unit expressions and time scales

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

The measurement slice (ADR-0146) gives units as registered metadata, scale
types and scoped uncertainty sources. Work package 02 of the measurement
roadmap asks for three more things before a value can be called a
measurement result: a definition of the measurand that the library can
check, a unit grammar that reads compound units without ambiguity, and
timestamps that cannot be mixed across time scales. Method-defined
quantities such as Rockwell hardness also need their definitional
uncertainty kept as a named component.

## Decision

1. **`foundations.parse_unit` (layer 0)** reads SI prefixes on prefixable
   units, products with `*`, integer powers with `^` and at most one `/`; a
   product after `/` must be parenthesized [EQ-MEAS-UNIT-003]. It refuses
   ambiguous strings (`J/kg*K`), logarithmic units, affine units in a
   compound or with a prefix, prefixes on `kg`, and a compound without a
   declared kind. A registered expression (`N*m`, `rad/s`) returns its
   registered unit. Prefix symbols and factors were read from the BIPM
   prefix page; the remaining restrictions are this library's own.
2. **Levels are functions, not units.** `power_level_db` and
   `amplitude_level_db` take a ratio [EQ-MEAS-UNIT-004].
3. **`foundations.timescales`**: `TimeStamp(seconds, scale, epoch)` with a
   required epoch; `elapsed_seconds` only within one scale and epoch;
   `convert_timestamp` supports only the identity and otherwise raises,
   because UTC differs from TAI by leap seconds [EQ-MEAS-TIME-001].
4. **`measurement.measurand` (layer 5)**: `Measurand` refuses an empty
   definition with a diagnostic, requires a `MeasurementProcedure` with a
   version when `method_defined` is true, and marks nominal properties as
   examined rather than measured. `variance_shares` returns the share of
   each independent component, the dominant one, the definitional share and
   the components that repetition does not reduce [EQ-MEAS-MND-001].

## Consequences

- No conversion between time scales is implemented; a leap-second table and
  clock models remain open, together with reference frames and frame
  compatibility checks.
- `parse_unit` does not accept the micro sign; `u` stands for micro.
- The definitional component is whatever the procedure names. GUM H.6 does
  not split the national-machine term from the definitional uncertainty, and
  neither does this library.

## Verification evidence

`tests/test_measurement_measurand.py`, with fixture IDs in the test names:

- FX-02-GUM-H6: the six variance terms of GUM H.6, `u_c^2 = 0.30717`,
  `u_c = 0.5542`, 0.00111 mm, 64.0 HRC and the share 0.814 of the national
  standard, which is the dominant and the only irreducible component.
- FX-02-TN1900-E1: 50.284 g, single-weighing uncertainty 0.00501498 g,
  reference difference 0.000547723 g, `u = 0.0071134 g`, the interval
  50.2701 to 50.2979 g, and 0.01003 g when the two reference weighings are
  given separate containers.
- Parser acceptance and refusal cases, decibel levels, and timestamp and
  measurand refusals.
