# ADR-0179: Interpretation records and reports

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 13 of the measurement roadmap asks that every statistical
statement be linked to the protocol, the estimand, the analysis model and the
data, and that an interpretation record hold the exact numerical result,
interval semantics, assumptions, validity, decision relation, warnings,
alternative analyses and provenance, with Markdown and JSON reports generated
from results and no automatic confirmation phrase. Regression dilution, SIMEX,
TOST, simultaneous bands, the noninferiority test of a difference of means and
the random-effects report exist (ADR-0165 and earlier). The record, the
report, and a place for the exploratory label were missing.

## Decision

1. **New module `measurement.data.interpretation_reports` (layer 5)**, standard
   library only:
   - `ScientificObjective`: estimand, population, response and contrast,
     units, design with the experimental unit (randomized) or the causal
     assumptions (observational), minimum meaningful effect, hypothesis
     family, endpoint role, margin, prospective plan, post-hoc flag;
   - `InterpretationRecord`: effect, interval (open ends for a one-sided
     bound) with kind, level, sides and reach, decision rule and decision
     (`supported`, `not-supported`, `inconclusive`), evidential status,
     further exact numbers, p-value, validation label, run-level leakage
     report and alternative analyses; assumptions, valid scope, warnings, data
     identifiers and hash and references are carried by the existing
     `core.ResultEvidence`, not duplicated. Canonical JSON with a
     schema version, SHA-256 digest, `from_json` refusing unknown kinds and
     versions [EQ-MEAS-INT-009];
   - `interpretation_from_equivalence` and
     `interpretation_from_noninferiority`: the decision is derived from the
     result (interval inside the margins; one-sided bound inside the margin);
   - `interpretation_report`: Markdown generated from the record.
2. **Rules refused with `ValueError`:** no data identifiers or assumptions, an
   interval that does not contain the effect or whose open ends do not match
   the sides, a randomized design without an experimental unit, an
   observational design without causal assumptions, a post-hoc or exploratory
   objective with confirmatory status, and the label `validated` without a
   clean `check_run_leakage` report.
3. **A failed noninferiority test is `inconclusive`**, and a two-sided
   p-value above `alpha` is stored with a warning that it is not evidence of
   equivalence.

## Consequences

- Not started, because work package 13 gives no formula for them:
  noninferiority and equivalence for a ratio of means (log scale or Fieller)
  and for a difference of proportions (Wald, score-type intervals);
  meta-regression with moderators and the Knapp-Hartung adjustment (the
  intercept-only report of EQ-MEAS-INT-008 exists); a
  calibration-versus-validation leakage test beyond the run-level check of
  `measurement.data.run_leakage`, which the record uses as the gate for
  `validated`. Functional analysis and Kenward-Roger degrees of freedom stay
  open.
- The decision mapping, including `not-supported` for an interval wholly
  outside the margins, is defined here; it is not taken from a published
  rule. The record does not check that its effect and interval came from the
  analysis it names; it stores what it is given and derives only the helper
  records.

## Verification evidence

`tests/test_measurement_interpretation_ext.py`, with fixture IDs in the test
names:

- FX-13-NOT-EQUIVALENT: two-sided p 0.7388826804, interval -0.3934560881 to
  0.5934560881 at level 0.9, decision `inconclusive`, warning that the large
  p-value is not evidence of equivalence; the noninferiority record for the
  same numbers has bound -0.3934560881 and decision `supported`; the
  lower-is-better record carries an upper bound.
- Record rules (behavioural, no stored numbers): canonical JSON round trip
  and SHA-256 digest, refusal of unknown schema versions and kinds, digest
  change with the data hash, exploratory label, design requirements,
  `validated` gated by a clean leakage report, malformed intervals and
  unknown categories, report content without a confirmation phrase.
