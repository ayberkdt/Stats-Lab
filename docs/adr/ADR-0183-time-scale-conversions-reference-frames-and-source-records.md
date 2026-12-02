# ADR-0183: Time-scale conversions, reference frames and versioned source records

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`foundations.timescales.TimeStamp` carries a scale and an epoch and refuses to
subtract stamps of different scales or epochs, but every conversion request
fails, even those that are exact by definition (EQ-MEAS-TIME-001). The
compatibility rule of work package 02 asks for the same discipline for
coordinate frames, and says that unsupported leap-second conversions fail
explicitly. Work packages 01 and 02 ask for a versioned canonical record of
a measurement source, as the evidence records already have for observation
batches.

## Decision

1. **New module `measurement.time_frames` (layer 5)**, standard library
   only, extending `foundations.timescales` without duplicating it:
   - `convert_scale` converts between TAI, GPS and TT by fixed offsets
     [EQ-MEAS-TIME-002]; the offsets are the documented parameters of
     `ScaleOffsets` (defaults `GPS - TAI = -19 s`, `TT - TAI = 32.184 s`).
     The roadmap files and the reference list do not state them, so they
     were not re-read from a source here and the caller can override them.
   - UTC converts only through a caller-supplied `LeapSecondTable`
     (thresholds, offsets `TAI - UTC`, `valid_until`, epoch); the library
     ships no table. Without a table, with another epoch, outside the
     validity, inside an inserted second, or for a relative experiment clock,
     the call raises `ValueError` [EQ-MEAS-TIME-003].
   - `elapsed_converted` subtracts after converting both stamps to a named
     scale; `foundations.timescales.elapsed_seconds` keeps refusing mixed
     scales.
   - `FramedVector` (values, frame label, unit, optional covariance),
     `add_framed` and `subtract_framed` refuse a different frame, unit or
     dimension; `FrameRotation` is the only way to change frame, checks
     `R R^T = I` and `det R = 1` within a stated tolerance, refuses a vector
     of another frame, and maps the covariance to `R S R^T`
     [EQ-MEAS-TIME-004].
2. **Source record.** `uq.measurement_sources.MeasurementSource` gains
   `canonical_json`, `digest` and `from_json`, reusing
   `foundations.canonical_json`, `sha256_digest` and `RECORD_SCHEMA_VERSION`;
   `from_json` refuses another kind, an unknown schema version, an unknown or
   a missing field [EQ-MEAS-SRC-002].
3. **Epoch semantics.** The epoch label names the same calendar reading on
   whichever scale the stamp carries, so a conversion changes the number of
   seconds by the offset at that instant and keeps the label.

## Consequences

- Not started: parsing of calendar strings, a shipped leap-second table or
  an IERS download, negative leap seconds, conversion of a relative clock
  through a clock model (`fit_clock` gives an offset and drift between two
  clocks separately), a TDB or UT1 scale, frame graphs with automatic path
  search, time-dependent rotations, rotation parameterisations (quaternion,
  Euler angles) and the propagation of an uncertain rotation.
- The sum of two framed vectors adds their covariances and so assumes
  independent errors; correlated vectors need a joint covariance.
- A UTC stamp counts seconds with an inserted second not represented; a TAI
  reading inside that second is refused instead of mapped to a neighbour.

## Verification evidence

`tests/test_measurement_time_frames.py` (20 tests). The roadmap fixtures hold
no entry for these functions, so no fixture ID is cited; expected values are
definitions or formulas recomputed in the test:

- GPS 100 s is TAI 119 s and TT 151.184 s, the round trip returns the stamp,
  a stated offset replaces the default, a relative clock is refused, and
  `elapsed_converted` gives 0 for GPS 100 s and TAI 119 s and 31 s for TAI
  150 s against GPS 100 s.
- A synthetic table (10, 11, 12 s from 0, 1000, 5000 s): UTC 1000 s is TAI
  1011 s and GPS 992 s, the round trip is exact, TAI 1010 s and 1010.5 s are
  refused as inside an inserted second, and a missing table, another epoch, a
  reading before the first entry or after `valid_until` and an unordered or
  decreasing table raise.
- A rotation of 0.3 rad about the third axis of `diag(1, 4, 9)` gives the
  covariance entries `cos^2 + 4 sin^2`, `sin^2 + 4 cos^2` and `cs - 4 cs` at
  relative 1e-12 and trace 14; the inverse restores value and covariance; a
  different frame, a wrong-frame rotation, a different unit, a non-orthonormal
  matrix and a reflection (unless allowed) are refused.
- The source record text equals sorted compact JSON recomputed with `json`,
  its digest equals `hashlib.sha256` of that text, infinite degrees of freedom
  round trip, and schema version 2, another kind, an extra and a missing
  field raise.

References: [REF-BIPM-TIME-METROLOGY], [REF-JCGM-100-2008],
[REF-NIST-FIPS-180-4].
