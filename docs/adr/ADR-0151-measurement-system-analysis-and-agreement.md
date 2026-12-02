# ADR-0151: Measurement system analysis and method agreement

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

A measurement result is only as useful as the process that produced it.
Work package 06 of the measurement roadmap asks how much of the observed
variation comes from the measurement system, whether two methods agree, and
how both should enter an uncertainty budget. `probstat.inference` already
fits general mixed models, but the balanced designs that laboratories run
have closed-form estimators whose behaviour, including negative estimates,
should be visible rather than hidden inside an optimizer.

## Decision

1. **`measurement.msa` (layer 5)** provides the balanced ANOVA
   (method-of-moments) estimators:
   - the crossed part x operator x replicate study with the gauge ratios
     [EQ-MEAS-MSA-001], [EQ-MEAS-MSA-002];
   - the one-way nested layout with both evaluations of the uncertainty of
     the mean and the F test [EQ-MEAS-MSA-003];
   - the two-way layout without replication [EQ-MEAS-MSA-004];
   - pooled standard deviations per level of a run / item / day study and
     gauge biases [EQ-MEAS-MSA-005].
2. **Negative components are reported raw.** Ratios that need a
   non-negative variance truncate at zero and the result names the
   truncated components. Percent contribution and percent study variation
   are separate properties; no 10 % / 30 % rule or other threshold is
   applied, and the AIAG multiplier of the number of distinct categories is
   an argument with its convention documented.
3. **Two evaluations, one decision left to the user.** For a nested layout
   the uncertainty of the mean with and without the group effect are both
   returned, with the F statistic, its p-value and critical values, as the
   GUM's Zener example requires.
4. **`measurement.agreement`** gives the Bland-Altman analysis with the
   multiplier recorded (1.96 or 2), an interval for the bias, the paired t
   test, the trend of the difference with the level and the conversion
   solved from it [EQ-MEAS-AGR-001], and Lin's concordance correlation
   [EQ-MEAS-AGR-002].

## Consequences

- Unbalanced and general models (REML), interval estimates for variance
  components (Satterthwaite, modified large-sample, bootstrap), control
  charts, repeated-measures agreement and the Bayesian homogeneity model of
  GUM-5 Example 12 remain open in work package 06, as do proficiency
  testing, attribute agreement and generalizability theory (sections E-G).
- The printed level-1 standard deviations of the NIST resistivity case are
  not reproduced from its data file and are recorded as an open
  discrepancy, not an expected value.

## Verification evidence

`tests/test_measurement_msa_agreement.py`, with fixture IDs in the test
names:

- FX-06-GRR-BALANCED: ANOVA table, raw components with the negative
  interaction, truncated gauge variance, percent contribution, percent study
  variation and ndc; sums of squares recomputed from explicit projection
  matrices; invariance to label order; an operator offset that leaves
  repeatability unchanged.
- FX-06-GUM-H5, FX-06-GUM5-EX12, FX-06-TN1900-E28 and FX-06-NIST-NESTED
  (with the SHA-256 digest of `MPC61.DAT` checked).
- FX-06-CCC-BIAS and FX-06-TN1900-E31.

References: [REF-SEARLE-CASELLA-MCCULLOCH-1992], [REF-NIST-SEMATECH-MPC],
[REF-JCGM-100-2008, Annex H.5], [REF-BLAND-ALTMAN-1986], [REF-LIN-1989].
