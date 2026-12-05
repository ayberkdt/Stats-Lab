# ADR-0195: Noninferiority for proportions and mixed-effects meta-regression

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 13 of the measurement roadmap asks that a noninferiority claim
and an effect pooled over studies carry the rule that produced them.
`measurement.quality_control.unbalanced_studies` already tests a difference of means against a margin
(EQ-MEAS-INT-007) and pools study effects without moderators
(EQ-MEAS-INT-008), but a binary outcome had no noninferiority test, and a
set of studies with moderators had no model. The roadmap gives no formula for
either; three texts were read for this work package instead: the exact
likelihood-score paper (arXiv:2207.04372), the note on the Farrington-Manning
method in the extreme case (arXiv:2205.03460) and the metafor paper
(Viechtbauer 2010). All three were read from text extractions; pages whose
equations lost symbols in the extraction were rendered and read as images
(Farrington-Manning note pages 2 to 7, exact likelihood-score paper pages 6
and 9, metafor paper pages 17 to 20).

## Decision

1. **New module `measurement.comparison.noninferiority` (layer 5)**, standard
   library only:
   - `restricted_proportions`: the maximum-likelihood proportions under
     `p_1 - p_2 = s_0`, from the cubic of the note with the closed forms of
     the four corner tables; the valid root with the largest likelihood is
     taken, and a likelihood-slope bisection is the fallback
     [EQ-MEAS-INT-019].
   - `score_difference_test`: the Farrington-Manning score test against a
     margin (higher or lower is better), its inverted interval and the
     closed form for the both-proportions-one table [EQ-MEAS-INT-019].
   - `difference_interval`: Wald, Agresti-Caffo, Hauck-Anderson, Newcombe
     and continuity-corrected Newcombe intervals, and the score interval;
     `exact_likelihood_score_test`: the exact p-value and interval over all
     tables with the constrained estimates [EQ-MEAS-INT-020].
2. **New module `measurement.meta_regression` (layer 5)**: `meta_regression`
   with `FE`, DerSimonian-Laird type, ML and REML estimates of `tau^2`, Wald
   tests, `QE`, the omnibus `QM`, the Knapp-Hartung adjustment, optional
   fixed `tau^2`, `MetaRegression.predict` with the interval of the average
   effect and the interval of a new study, and `log_risk_ratio_effects`
   [EQ-MEAS-INT-021].
3. **A failed noninferiority test is inconclusive.** The decision is the
   interval bound against `-M` (or `M`); the score test and its interval
   agree by construction, the exact test and its interval agree about `-M`
   up to the asymptotic anchoring of the critical regions.
4. **Printed discrepancies are kept visible.** The source prints `n` where
   its own Table 4 needs `n - 1` in the Hauck-Anderson variance; the code
   uses `n - 1` and a test documents the printed formula's miss. The
   Miettinen-Nurminen factor is described in the paper only by a garbled
   fraction and is not implemented.

## Consequences

- A test-versus-control analysis of two proportions with a margin, with
  the asymptotic and the exact answer side by side, and a meta-regression of
  study effects on moderators, are available without a new dependency.
- The exact likelihood-score test visits all `(n_T + 1)(n_C + 1)` tables in
  pure Python: about 5 s for 329 x 318 tables for the p-value, a further
  couple of passes for the interval, and about 4 s for the p-value alone at
  436 x 442. Larger designs are slow; no vectorized path exists.
- The score test of a ratio of proportions, the Miettinen-Nurminen bias
  factor, the exact unconditional score test with a maximization over the
  nuisance proportion, sample-size formulas, stratified analyses, other
  `tau^2` estimators (Sidik-Jonkman, Hunter-Schmidt, Hedges, empirical
  Bayes), permutation tests, multilevel meta-analysis, an interval for
  `tau^2` and a floor on the Knapp-Hartung factor are not implemented;
  neither source prints a ratio test.
- The formulas of the `tau^2` estimators are derived here: the metafor paper
  names them and prints results, not their formulas, and the original
  DerSimonian-Laird and Knapp-Hartung papers were not read.

## Verification evidence

`tests/test_measurement_noninferiority_meta.py` (41 tests). The fixture
identifiers below name the printed values of the three sources; they are not
entries of `fixtures.json`.

- ANDERSON2022-FM: corner tables (6), (9), (11) with `theta = 2`,
  `s_0 = 0.5` (`p_1 = 5/6`, `p_2 = 1/3`) and (12), the pooled proportion at
  `s_0 = 0`, the irreducible cubic `20 x^3 - 44 x^2 + 25 x - 3` for 1/3
  against 1/2 (residual below `1e-12`), `z = sqrt(-n_1 s_0 / (1 + s_0))` and
  the limits `-z^2 / (n_1 + z^2)`, `z^2 / (n_2 + z^2)` at relative `1e-9`.
- LAKKIS2022-T4: Wald, Agresti-Caffo, Hauck-Anderson, Newcombe and
  Newcombe continuity-corrected limits for all three examples within half a
  unit; asymptotic score `p = 0.0238, 0.0246, 0.0260` and limits within half
  a unit except the lower limit of example 1 (computed `-9.9347`, printed
  `-9.94`, `0.0003` point beyond half a unit); exact likelihood-score
  `p = 0.0239, 0.0281, 0.0246` and intervals `(-9.94, 1.84)`,
  `(-10.14, 2.91)` within half a unit (example 3 interval not run in the
  test for time; computed `(-4.99, 0.66)` in a separate run).
- VIECHTBAUER2010-BCG: the 13 `yi` and `vi` from the 2x2 tables to the
  printed digits; random-effects REML `tau^2 = 0.3132` (SE 0.1664), mean
  `-0.7145` (SE 0.1798), `Q = 152.2330`; latitude and year `tau^2 = 0.1108`
  (SE 0.0845), `QE = 28.3251`, latitude coefficient and its test; allocation
  factor `QM = 1.7675`, `p = 0.4132`; separate allocation effects; the
  Knapp-Hartung model `tau^2 = 0.1446`, `QE = 26.2034`, `F = 3.4471`
  on `(3, 9)`, `p = 0.0650` and its coefficient table; the six predicted
  relative risks with intervals. Three printed numbers of the latitude and
  year model (`QM = 12.2043`, intercept `-3.5455` with SE `29.0959`) differ
  from the converged REML optimum (`12.2045`, `-3.5454`, `29.0956`) because
  the printed `tau^2` corresponds to a looser iteration threshold (about
  `1.5e-6` apart); they are compared with an allowance of `2.5e-4`,
  `1.5e-4` and `3.5e-4`, and a separate test shows the restricted
  log-likelihood is maximal at the converged value.
- Intercept-only fits agree with `measurement.random_effects_meta` (DL
  `tau^2`, mean, standard error and Knapp-Hartung interval to relative
  `1e-9` to `1e-12`; REML `tau^2` to `1e-6`).

References: [REF-LAKKIS-LAKKIS-2022], [REF-ANDERSON-2022-FM],
[REF-VIECHTBAUER-2010], [REF-NEWCOMBE-1998], [REF-SCHUIRMANN-1987].
