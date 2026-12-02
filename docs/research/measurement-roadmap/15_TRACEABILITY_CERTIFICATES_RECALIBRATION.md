# 15 — Metrological traceability, digital calibration records and recalibration [P1; section B DCC XML and signatures P2]

## Scope and rationale

Traceability is a property of a measurement result. It rests on a documented, unbroken calibration chain, with the uncertainty contributions of each link and stated references (R01). Software can record and check this evidence, but cannot confer traceability or accreditation.

Use these sources:

- the VIM (R01);
- ISO/IEC 17025 (R14c) for the laboratory context;
- the PTB digital calibration certificate and its specification (R20);
- ILAC G24:2022 on recalibration intervals (R21b).

Ehrlich and Rasberry (R148) discuss how traceability changes over time, which is why a calibration chain needs dates and validity, not only links. Read licensed standards where needed. Do not reproduce protected tables or claim full compliance from public metadata.

## A. Registry and graph

**Types.** `ReferenceStandard`, `InstrumentIdentity`, `CalibrationEvent`, `CalibrationCertificate`, `TraceabilityLink`, `TraceabilityGraph`, `ValidityAssessment`.

**Fields:**

- issuer, instrument and reference IDs;
- date and validity policy;
- measured quantity and range, environment and procedure;
- raw certificate digest;
- uncertainty and coverage semantics;
- calibration coefficients and covariance;
- reference chain, evidence status and version.

**History and selection.**

- Preserve as-found and as-left values, with adjustment as a separate event.
- Keep multiple certificates for the same instrument historically. Select the applicable one by measurement time and domain.

**Graph rules.**

- The reference chain is a DAG with unique latent sources. Handle shared standards and the cross-covariance of 02.
- Acceptance case: two instruments calibrated against one laboratory reference, itself traced to a national standard, correlate at 0.39 when the reference error enters both additively with unit sensitivity (a scale error would leave u_L |x_A - x_B|). The chain cancels in their difference (u = 0.0320 against 0.0409 if treated as independent) but not in their mean (0.0241 against 0.0205) (FX-15-SHARED-STANDARD: 0.391609, 0.0320156, 0.0409268, 0.0241091, 0.0204634).
- Reject cycles, missing links, inconsistent units or IDs, invalid dates or ranges, and unsupported certificate status.
- Distinguish the states "chain incomplete", "metadata verified" and "external evidence required" from confirmed physical traceability.
- A calibration interval is not inherently an expiry date. Use the documented laboratory policy.

## B. Digital certificate I/O [P2]

- Implement an internal versioned JSON first.
- The PTB DCC XML adapter targets an explicitly pinned schema revision and namespace, with listed supported fields. Preserve unknown extension data where feasible, and report unsupported values.
- **Parsing:** parse safely, with no external entities, network access or unbounded payloads. Optional XSD validation goes through an explicit extra or externally validated fixtures. Do not claim schema validation if a standard-library parser only checks structure.
- **Fields:** validate unit, uncertainty, coverage factor and result fields. Never assume k = 2.
- **Signatures:** verify only with an appropriate external trust chain and an optional dependency; otherwise mark them unverified.
- **Examples:** export a sample certificate that is clearly synthetic, not an actual laboratory certificate. Use versioned public examples with licence and hash, never confidential certificates.
- Do not issue accreditation marks or impersonate authorities.

## C. Recalibration planning

**Estimating out-of-tolerance probability.** Use historical as-found deviations, drift and usage to estimate the probability that an instrument is out of tolerance at a future time.

- Model options: Brownian or linear drift, survival, or hierarchical models.
- Inspections are observations and are often censored. Preventive replacement and adjustment change the trajectory.
- Model the uncertainty and the censoring. Validate on held-out epochs, and report nonidentifiability from a sparse history.

**Interval selection.**

- Estimate risk versus interval, against the costs of calibration, downtime, out-of-tolerance exposure and failure consequences.
- Use a candidate interval grid constrained by policy and environment.
- Compare fixed-calendar, usage-based and risk- or cost-based plans under explicit assumptions. ILAC G24 (R21b) describes the method families.
- Never extend an interval automatically beyond the mandated maximum. The user reviews the recommendations.
- Include check-standard control charts (06 C1) and trigger conditions, not merely calendar reminders.

**Fixture FX-15-DRIFT-OOT.** Linear drift with an uncertain rate: initial bias standard deviation 0.05, drift mean 0.02 and standard deviation 0.01 per month, tolerance 0.3. The out-of-tolerance probability is:

- 1.92784e-05 at 3 months;
- 0.0105927 at 6 months;
- 0.121901 at 9 months;
- 0.322223 at 12 months.

The longest interval with probability at most 0.05 is 7 months. This is the analytic oracle for the interval search, confirmed by simulation at 12 months.

## D. Verification

- **Graph.**
  - Two instruments share one reference: their covariance exactly matches the source graph, with no duplication (FX-02-SHARED-REF, FX-15-SHARED-STANDARD).
  - A missing upstream link is flagged, cycles are rejected, and the historical calibration is selected correctly.
- **Certificates.**
  - Round-trip the internal schema and a pinned DCC sample, with field and uncertainty checks.
  - Malformed XML, unsupported schemas, unknown extensions and external-entity input are rejected or flagged.
- **Recalibration.**
  - A simulated drift model against the analytic normal out-of-tolerance probability (FX-15-DRIFT-OOT).
  - Compare the risk schedule with an exhaustive cost grid, including censored history and uncertain drift.
  - The policy maximum cannot be exceeded.
- **Reporting.** Report the actual schema coverage and limitations.

Deliver:

- a traceability graph report;
- a calibration registry;
- an interval recommendation example linked to a physical campaign.

**Sources:** R01, R14c, R20, R21b, R148.
