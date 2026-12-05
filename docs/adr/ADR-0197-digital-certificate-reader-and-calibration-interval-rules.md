# ADR-0197: Digital certificate reader and calibration-interval rules from ILAC-G24 / OIML D 10

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 15 of the measurement roadmap asks for digital calibration
certificate (DCC) input and output and for the recalibration-interval
methods that a laboratory can apply to an inspection history. The library
already models certificates, drift and a risk-based interval
([EQ-MEAS-TRC-003], [EQ-MEAS-TRC-006]), but it has no reader for a
certificate file, and benchmark row M13 of Table 17.1 (digital certificate)
was not run because no pinned public sample existed.

Two sources were read for this record, both as text:

- a public example certificate of a two-piece mass set (DCC schema version
  3.2.1, example version V2.1 of 2024-01-15) from PTB and the DKD technical
  committee, SHA-256
  `dbb0db2a61586db263e5c63f6dc4771c0a0f23a8f9d1e731dedece84aa1ad226`, 20934
  bytes. The file has no licence statement and is not copied into the
  repository. The schema files were not read.
- the English text of ILAC-G24:2007 / OIML D 10:2007 (eleven pages). A 2022
  edition of ILAC G24 exists and was not read, so nothing here claims to
  follow it.

## Decision

1. **New module `measurement.traceability.dcc_io` (layer 5)**, standard library only:
   - `read_dcc` and `read_dcc_file` read `dcc:measurementResults`: every
     `dcc:quantity` with an `si:real` under `dcc:results` and
     `dcc:influenceConditions` becomes a `DccQuantity` (name or reference
     type, value, unit text, expanded uncertainty, coverage factor, coverage
     probability, enclosing result or condition, subject `refId`)
     [EQ-MEAS-TRC-008];
   - quantities without an `si:real` are counted in `DccDocument.skipped`,
     not interpreted;
   - any DOCTYPE or entity declaration is refused (an expat pre-pass with
     handlers that raise), so entities are never defined or expanded; the
     size is limited (8 MiB by default); unit text is kept and never
     converted;
   - `write_dcc` emits the same subset with `repr` numbers, so a write and
     read round trip is exact. The output has no administrative data and is
     explicitly not a complete certificate.
2. **New module `measurement.traceability.calibration_intervals` (layer 5)**, standard
   library only, implementing the methods of section 3 of the guide that
   state a rule, and nothing else:
   - Method 1, staircase: extend the interval when the as-found error is
     within a fraction (default 0.8, "e.g. 80 %") of the maximum permissible
     error, shorten it when it is outside, keep it in between, clip to
     required bounds [EQ-MEAS-TRC-009];
   - Method 3, in-use time: the same rule in hours, and the return when the
     elapsed-time indicator reaches the specified value [EQ-MEAS-TRC-010];
   - Method 4, in-service check: a check outside the maximum permissible
     error triggers a full calibration [EQ-MEAS-TRC-010].
3. **What the guide does not state is not invented.** The guide gives no
   extension or reduction factor and says nothing about the band between 80 %
   and 100 % of the error: the factors and the minimum and maximum interval
   are required arguments, and the band keeps the interval (documented as a
   reading of the text). Method 2 (control chart) and Method 5 (other
   statistical approaches) are described only as principles, so they are
   listed in `OIML_D10_METHODS` as not implemented, with the reason. The
   guide names cost as a factor and gives no cost rule, so no cost-based
   plan exists.
4. **Benchmark row M13** in `benchmarks/measurement.py`: the case reads the
   sample named by `UNCERTIS_DCC_SAMPLE` when its SHA-256 equals the pinned
   digest and scores twelve quantities against the numbers printed in the
   file; with no variable it records `not run: sample not supplied` (status
   `not_run`, exit status 0); a file with another digest is a failure.

## Consequences

- Non-linear and hierarchical drift and survival models, cost-based plans,
  the control-chart and other statistical methods of the guide (no rule
  stated), signature verification of a certificate and the full schema (for
  example `si:list`, hybrid values, constants, `dcc:administrativeData`)
  remain open. A certificate whose numbers use elements other than
  `si:real` is read for its `si:real` quantities only.
- The staircase rule compares the as-found error with the error limit and
  does not use the uncertainty of the calibration; the guide does not say how
  it should enter. The result is a recommendation for review.
- The sample certificate is not available to a plain checkout, so row M13 and
  the optional test run only where a copy is supplied.

## Verification evidence

`tests/test_measurement_dcc_intervals.py` (the roadmap catalogue has no
fixture for these parts; the numbers are the printed ones of the sample or
are worked by hand from the rules):

- Hand-written fragment: 3 quantities read and 1 skipped; `U = 0.0006`,
  `k = 2`, `u = 0.0003`; refusal of a DOCTYPE with an internal and with an
  external entity, a wrong root, missing results, a non-numeric and a
  non-finite value, an oversize document.
- Round trip of a synthetic certificate written by `write_dcc`: equal
  quantities, byte-identical second write, floats exact (`0.1 + 0.2`).
- Staircase with `L = 1`, factors 1.5 and 0.5, bounds 3 and 24: `e = 0.5`
  gives 18; `e = 0.8` extends; `e = 0.9` and `e = 1` keep 12; `e = 1.2` gives
  6; history `[0.3, 0.5, 0.7, 1.3, 0.9]` from 12 gives 18, 24, 24, 12, 12
  with the two upper clips flagged.
- Usage: 450 of 500 h leaves 50 h, 500 h is due, 520 h is 20 h overdue.
  Check trigger on `[0.2, -0.5, 1.1, 0.4, -1.2]` with `L = 1`: first index 2,
  time 30, largest ratio 1.2; a check exactly at the limit does not trigger.
- Optional test with `UNCERTIS_DCC_SAMPLE` set to the PTB file: schema
  3.2.1, 14 quantities, 0 skipped; 2 kg piece 2.0000002 kg,
  `U = 5.3e-07` kg, `k = 2`, `p = 0.95`, error 2e-07 kg; 1 kg piece
  1.00000012 kg, `U = 3e-07` kg, error 1e-07 kg; density 8010
  kg m^-3 with `U = 30`; round trip of what was read is equal.
- `tests/test_measurement_benchmark.py`: row M13 reports `not_run` without
  the variable, fails on a wrong digest, and with the sample scores all
  twelve quantities with error 0.
