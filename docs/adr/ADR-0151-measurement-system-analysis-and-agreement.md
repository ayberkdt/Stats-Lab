# ADR-0151: Measurement system analysis and method agreement

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

A measurement result is only as useful as the process that produced it.
Work package 06 of the measurement roadmap asks how much of the observed
variation comes from the measurement system, whether two methods agree, and
how both should enter an uncertainty budget. `uncertis.stats.inference` already
fits general mixed models, but the balanced designs that laboratories run
have closed-form estimators whose behaviour, including negative estimates,
should be visible rather than hidden inside an optimizer.

## Decision

1. **`measurement.quality_control.msa` (layer 5)** provides the balanced ANOVA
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
4. **`measurement.comparison.agreement`** gives the Bland-Altman analysis with the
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

## Amendment: reliability coefficients and interlaboratory consensus

- Date: 2026-12-02
- Status: Accepted (experimental APIs)

### Context

The Consequences above left proficiency testing, attribute agreement and
generalizability theory (sections E-G of work package 06) open. They share
one rule with the gauge study: a coefficient or a consensus value is not a
result until it carries its name, because `ICC(2,1)` and `ICC(3,1)`, or the
DerSimonian-Laird and the REML consensus, answer different questions and
disagree numerically.

### Decision

1. **`measurement.comparison.reliability` (layer 5)** provides the six Shrout-Fleiss
   intraclass correlations from the two-way mean squares with F-distribution
   intervals [EQ-MEAS-REL-001], [EQ-MEAS-REL-002]; the Spearman-Brown
   projection, the standard error of measurement and Cronbach's alpha
   [EQ-MEAS-REL-003]; Cohen's kappa (nominal, linear and quadratic weights)
   with a delta-method standard error, raw agreement and the prevalence and
   bias indices [EQ-MEAS-REL-004]; Fleiss' kappa [EQ-MEAS-REL-005];
   Krippendorff's alpha with missing ratings and the four difference
   functions [EQ-MEAS-REL-006]; a one-facet generalizability study and
   decision study, crossed or nested, with any facet as the object of
   measurement [EQ-MEAS-REL-007]; and the uncertainty of fixed-total
   classification counts by constrained simulation [EQ-MEAS-REL-008].
2. **`measurement.quality_control.interlaboratory` (layer 5)** provides the random-effects
   consensus by DerSimonian-Laird, Paule-Mandel, maximum likelihood and
   restricted maximum likelihood, with correlated laboratory effects,
   `Q`, `I^2`, the Birge ratio and the Knapp-Hartung standard uncertainty
   [EQ-MEAS-ILC-001], [EQ-MEAS-ILC-002], [EQ-MEAS-ILC-003]; the scores `z`,
   `zeta` and `E_n` with the covariance of an own-result assigned value
   [EQ-MEAS-ILC-004]; the effective degrees of freedom of the stated
   uncertainties and a parametric Monte Carlo of the consensus
   [EQ-MEAS-ILC-005]; and the average, weighted average and GUM interval of
   a few results [EQ-MEAS-ILC-006].
3. **The estimator travels with the number.** Every `ConsensusFit` and
   `ConsensusInterval` carries its method; the interval is a method of the
   fit, so the standard uncertainty of one estimator is not printed with the
   interval of another. A moment estimate cut at zero keeps its raw value;
   two results carry a note that `tau` is essentially unidentified. The
   Knapp-Hartung factor is not clipped at one.
4. **Monte Carlo results are estimates.** The count simulation and the
   consensus Monte Carlo take a seed or stream, report no more than their
   standard error supports, and are compared with tolerances, never used as
   expected values. A zero residual mean square (exact agreement) is
   refused by the interval code instead of dividing by zero.

### Consequences

- Open in work package 06: the robust Algorithm A of ISO 13528 and its
  other statistics, the hierarchical Bayes consensus, general unbalanced
  variance-component models by REML, interval estimates for variance
  components (Satterthwaite, modified large-sample, bootstrap), control
  charts, the Bayesian homogeneity model of GUM-5 Example 12, repeated
  measures agreement, Lin's concordance interval, McDonald's omega, the
  sample size of a reliability study, agreement with a known standard and
  Gwet's AC1. Coverage of the Knapp-Hartung interval for few laboratories
  is not yet shown by simulation.
- The stored values of FX-06-ICC-SF1979, FX-06-FLEISS and FX-06-KRIPPENDORFF
  are recalled teaching examples, so these tests establish internal
  consistency and not agreement with the printed tables.
- Four printed details of the TN 1900 examples do not reproduce and are
  recorded, not used as expected values: the weighted-average uncertainty
  0.011 of Example E12 (computed 0.0073), its degrees of freedom 51.76
  (computed 51.98), its bootstrap 0.01283 (0.0113 from the described
  construction), and the label of the correlated laboratory in Example E21
  (HUST-07, which is HUST-09 in the data). Example E30 labels
  `tau-hat` as `tau-hat^2`.

### Verification evidence

`tests/test_measurement_reliability.py`, with fixture IDs in the test names
(stored values within half a unit of the last digit):

- FX-06-ICC-SF1979: mean squares 11.24166667, 32.48611111, 1.019444444 and
  6.263888889; the six forms 0.1657417684, 0.2897637795, 0.7148407148,
  0.4427971337, 0.6200505476 and 0.9093155424; ICC(2,1) as the
  variance-component ratio; Cronbach alpha equal to ICC(3,k); k-forms as
  Spearman-Brown projections; simulated coverage of the F intervals.
- FX-06-KAPPA: p_o 0.72, p_e 0.3331555556, kappa 0.5801119701, linear
  0.6568529938 and quadratic 0.7328143555 (equal to the concordance
  correlation of the scores); the standard error against the closed
  Fleiss-Cohen-Everitt expression and a finite-difference delta method.
- FX-06-FLEISS: P_bar 0.378021978, P_e 0.212755102, kappa 0.2099307044, with
  agreement from explicit rater pairs.
- FX-06-KRIPPENDORFF: 0.7434210526, 0.8153875038, 0.8491071429 and
  0.7974027747; interval alpha of complete data from explicit pair sums.
- FX-06-GTHEORY: E rho^2 0.7142857143 and 0.9090909091, Phi 0.6666666667
  and 0.8888888889 for one and four raters, four raters needed for 0.9,
  Spearman-Brown curve, equality with ICC(3,k) and ICC(2,k) at n' = k.
- FX-06-PT-CONSENSUS: weighted mean 10.15581079, Q 57.58350369, Birge ratio
  3.393626488, tau^2 0.04568831717 (DL), 0.06190607542 (PM, root of the
  generalized Q equation to 1e-9) and 0.0612155 (REML, stationary point),
  consensus 10.24341556 and 10.24617279, z 1.4, zeta 2.599734734, E_n
  1.299867367; the covariance correction against the direct variance.
- FX-06-TN1900-E21: ML 6.673812, tau 0.0010215, u 0.000307 with the two
  correlated pairs; 6.67378, 0.00102009 and 0.000299782 without; DL
  6.67379, 0.000946691, 0.00027933; weighted mean 6.674077 with u 4.94e-5
  and Birge ratio 4.96.
- FX-06-TN1900-E23: DL 4497.301, tau 9.687, Q 18.55, I^2 0.3531, u 4.79,
  Knapp-Hartung u 4.851, effective dof 8.33; Monte Carlo u near 5.0 (dof 8)
  and 6.1 (dof 1) within Monte Carlo error.
- FX-06-TN1900-E24: u_BE, U95 within one count of 14.0, 12.5, 8.5, 5.0,
  3.0, 2.0, 6.5, the intervals within one count, and P(count <= 29) near
  0.9749.
- FX-06-TN1900-E12: average 10.01123 (u 0.007278), weighted average
  10.01062 (u 0.007267), nu* 51.98, interval 9.99663 to 10.0258; DL
  10.01097, tau^2 0.0001431618, u_KH 0.01116, interval 9.86921 to 10.1527;
  scaled-t Monte Carlo and the bootstrap as described (0.0113).
- FX-06-TN1900-E10: DL 33.6, tau 1.711, u 0.745, interval 32.14 to 35.061;
  REML 33.589, tau 1.468, u 0.6514, interval 32.312 to 34.866.
- FX-06-TN1900-E30: DL 80.37842, tau 0.01903, u_KH 0.01758, interval
  80.3332 to 80.4236, dof 5.643; Monte Carlo u 0.0177 and interval within
  0.003 of 80.3435 to 80.4136; 0.061 when 0.019 is read as the variance.

References: [REF-SHROUT-FLEISS-1979], [REF-MCGRAW-WONG-1996],
[REF-COHEN-1960], [REF-COHEN-1968], [REF-FLEISS-1971],
[REF-KRIPPENDORFF-2018], [REF-CRONBACH-1951],
[REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972], [REF-DERSIMONIAN-LAIRD-1986],
[REF-PAULE-MANDEL-1982], [REF-KNAPP-HARTUNG-2003], [REF-POSSOLO-2015],
[REF-ISO-13528-2022].

## Amendment: Algorithm A, proficiency scores, concordance interval, AC1, omega and repeated-measures limits

### Context

Work package 06 left open the robust consensus of ISO 13528, the score `z'`
and the decision bands of the scores, an interval for Lin's concordance
correlation, Gwet's `AC1`, McDonald's omega and the limits of agreement with
several readings per individual. The roadmap names the sources but does not
print the constants of Algorithm A and asks that they be taken from the
licensed text. The standard, Lin's corrections note, Gwet's paper, McDonald's
book and the Bland-Altman paper on multiple observations were not read in this
work; the ledger lists them as catalogue records or abstracts only.

### Decision

1. **New module `measurement.comparison.proficiency` (layer 5)**, standard library only:
   - `robust_algorithm_a` [EQ-MEAS-PT-001];
   - `z_score`, `z_prime_score`, `zeta_score` and `classify_score`
     [EQ-MEAS-PT-002];
   - `concordance_interval` [EQ-MEAS-PT-003];
   - `gwet_ac1` [EQ-MEAS-PT-004];
   - `mcdonald_omega` [EQ-MEAS-PT-005];
   - `repeated_bland_altman` [EQ-MEAS-PT-006].
2. **Unverified constants are arguments.** The factor 1.5, the consistency
   constant 1.134, the initial factor 1.483 and the decision bands 2 and 3 are
   recalled from the standard and not checked against its text. They are
   keyword arguments, recorded in `AlgorithmAResult` and `PerformanceScore`,
   and the equation records and the reference entry say so. The stopping rule
   is a relative change of `1e-9` in units of `s*`, stricter than the
   standard's.
3. **Formulas that were not read are verified another way.** The variance of
   Lin's coefficient is checked against the delta-method variance of the
   moment estimator under bivariate normality; the standard error of `AC1`
   is a linearization derived here and compared with a jackknife; the moment
   estimators of the repeated-measures model are derived for the stated model
   and checked by simulation.
4. **Scope of the repeated-measures limits.** Only the case of a true value
   constant within an individual is implemented, with unequal numbers of
   readings allowed. The case where the true value varies within an
   individual, and confidence intervals for the limits themselves, are not.
5. **The existing scores stay.** `interlaboratory.proficiency_scores`
   (`z`, `zeta`, `E_n` with a covariance term) is unchanged; the new module
   adds `z'`, the bands and a separate score object.

### Consequences

- Still open in work package 06: verification of the Algorithm A constants,
  the uncertainty formula of the robust value and the bands against the
  licensed text; the other statistics of ISO 13528; the hierarchical Bayes
  consensus; general unbalanced variance-component models by REML; interval
  estimates for variance components; control charts; the Bayesian homogeneity
  model of GUM-5 Example 12; the true-value-varying repeated-measures case;
  the sample size of a reliability study; agreement with a known standard.
- `AC1` has a small finite-sample bias of order `1 / n`; at `n = 80` with
  independent ratings the mean over 1500 replications was 0.0075 (Monte Carlo
  standard error 0.0021).
- The interval of the concordance correlation assumes bivariate normality and
  a positive Pearson correlation.
- No published numerical example of Algorithm A was available here, so its
  tests establish the defining equations (fixed point, an independent
  iteration, hand cases, invariances) and not agreement with the standard's
  worked example.

### Verification evidence

`tests/test_measurement_proficiency.py`, fixture IDs in the test names:

- FX-06-PT-CONSENSUS: `z` = 1.4 and `zeta` = 2.599734734 for
  x = 10.48, u = 0.10, x_pt = 10.20, u_pt = 0.04, sigma_pt = 0.20, equal to
  the values of `proficiency_scores`; `z'` = 1.37281 against the closed form;
  satisfactory by `z`, questionable by `zeta`.
- FX-06-CCC-BIAS: Pearson 1 and concordance 0.7391304348 (closed form
  `2 s^2 / (2 s^2 + 1)`); interval 0.344818 to 0.911711 at 95 %.
- No fixture: Algorithm A on 1..5 gives 3 and `1.134 sqrt(2.5)` in two steps;
  on the seven results with one outlier 10.1232 and 0.292833, equal to a
  separate 3000-step loop to 1e-9; on 3000 normal draws (seed 20261202) within
  four standard errors of the mean and 4 % of the standard deviation.
- No fixture: `(n - 2) se^2` of the concordance correlation equals the
  delta-method variance to relative 1e-9; coverage 0.947 over 2000
  replications at `n = 60` (Monte Carlo standard error 0.0049); the
  coefficient never exceeds the absolute Pearson correlation.
- No fixture: `AC1` of the table [[40, 5], [10, 45]] is 0.700748 (hand
  computation), 1 for perfect agreement, the linearization standard error is
  within 10 % of a jackknife, and independent ratings give coverage 0.947
  over 1500 replications.
- No fixture: omega equals alpha for equal loadings; the roadmap case of four
  loadings 0.7 with two error pairs of covariance 0.3 gives alpha 0.852 and
  omega 0.708 (7.84 / 11.08), recomputed from the implied covariance matrix.
- No fixture: the repeated-measures limits on a three-individual hand case give
  bias 13/3, within variances 4/3 and 2, raw interaction variance 32/3 and
  single-reading difference variance 14; a negative raw estimate is kept raw;
  simulation shows unbiased components, bias-interval coverage within four
  standard errors of 0.95, and undercoverage of the naive pooled interval.

References: [REF-ISO-13528-2022], [REF-LIN-1989], [REF-LIN-2000],
[REF-GWET-2008], [REF-MCDONALD-1999], [REF-BLAND-ALTMAN-2007],
[REF-FISHER-1921].
