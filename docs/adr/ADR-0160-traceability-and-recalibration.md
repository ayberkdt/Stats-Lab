# ADR-0160: Traceability chains, certificate records and recalibration risk

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 15 of the measurement roadmap asks for a record of the
calibration chain behind a measurement result, certificate metadata with
dates and validity, and a recalibration plan based on the probability of
being out of tolerance. Software can record and check this evidence; it
cannot confer traceability. The library already has scoped measurement
sources whose graph gives the covariance of observations that share a latent
source (`uq.sources.graph`, [EQ-MEAS-SRC-001]), so the shared standard
of the roadmap's acceptance case should be expressed through it, not through
a second covariance code path.

## Decision

1. **New module `measurement.traceability.traceability` (layer 5)**, standard library
   only, importing `uq` (layer 2) and the foundations:
   - `TraceabilityNode` and `TraceabilityGraph`: a tree of standards and
     instruments, each traced to at most one parent. Duplicate IDs, cycles,
     a unit that differs between a node and its parent, and a certificate
     whose instrument, reference or unit contradicts the nodes are refused
     at construction; a missing upstream link is kept and flagged;
   - `TraceabilityGraph.source_graph` exports the chains as a
     `uq.SourceGraph` in which every node is one campaign-scoped source and
     an instrument has unit sensitivity to every node on its path, so a
     shared standard is one latent variable [EQ-MEAS-TRC-001]. It refuses a
     chain with a missing link instead of dropping the upstream uncertainty;
   - `CalibrationCertificate`: metadata only (issuer, dates, range, stated
     standard uncertainty, a required coverage factor that is never assumed
     to be 2, status, raw digest, as-found and as-left values). Several
     certificates per instrument are kept; `select_certificate` picks the
     one in force at a date and value, and a withdrawn certificate never
     applies. A missing `valid_until` means no stated limit: an interval is
     not an expiry date;
   - `TraceabilityGraph.assess` returns `chain incomplete`, `metadata
     verified` or `external evidence required`, with the problems and a
     standing note that no physical traceability is confirmed;
   - `LinearDriftModel` and `recalibration_interval`: the out-of-tolerance
     probability of a deviation `b_0 + d t` with a normal bias and drift
     rate [EQ-MEAS-TRC-002], and the longest candidate interval whose risk
     stays within a limit, scanned in increasing order and stopped at the
     first violation, never beyond the policy maximum, always flagged for
     review [EQ-MEAS-TRC-003].
2. **No parsing of external certificates.** Part B of the roadmap (internal
   versioned JSON, a pinned DCC XML adapter, signature verification) is not
   implemented, so no schema coverage is claimed.

## Consequences

- The roadmap type names `ReferenceStandard`, `InstrumentIdentity`,
  `CalibrationEvent` and `TraceabilityLink` are folded into
  `TraceabilityNode` and `CalibrationCertificate` for now; a node with two
  parents (a calibration against several references) and a cross-covariance
  of calibration coefficients are not modelled.
- The recalibration part covers the analytic drift model only. Brownian,
  survival and hierarchical models, censored inspection history, held-out
  epochs, cost-based plans, usage-based plans and check-standard triggers
  remain open in work package 15.
- Dates are calendar dates; time zones and measurement times within a day
  are not handled.

## Verification evidence

`tests/test_measurement_traceability_labs.py`, with fixture IDs in the test
names:

- FX-15-SHARED-STANDARD: laboratory-reference u 0.0180278, correlation
  0.391609, `u(y_A - y_B)` 0.0320156 against 0.0409268 if independent,
  `u` of the mean 0.0241091 against 0.0204634; analytic recomputation at
  relative 1e-12 and a simulation of the graph within `6 / sqrt(M)`.
- FX-15-DRIFT-OOT: probabilities 1.92784e-05, 0.0105927, 0.121901, 0.322223
  and 0.626166 at 3, 6, 9, 12 and 18 months; the longest interval with risk
  at most 0.05 is 7 months and 8 months is over; a simulation at 12 months
  within four standard errors; a policy maximum of 5 months caps the
  recommendation; a scan that meets a violation first returns no interval.
- Cycles, duplicates, unit mismatches, certificate and reference mismatches,
  unsupported status and coverage factor below 1 are refused; a missing
  upstream link, an expired or out-of-range certificate and a certificate
  uncertainty that differs from the node give `chain incomplete`; a missing
  digest gives `external evidence required`; historical certificates are
  selected by date and range.

References: [REF-JCGM-200-2012], [REF-JCGM-100-2008], [REF-ILAC-G24-2022],
[REF-EHRLICH-RASBERRY-1998], [REF-HACKEL-2021-DCC],
[REF-ISO-IEC-17025-2017].
