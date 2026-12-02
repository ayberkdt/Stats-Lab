# 13 — Statistical interpretation, scientific claims and validation [P1]

## Goal

Turn calibrated observations into a defensible answer to a scientific question. Reuse the existing inference, causal, methodlab, conformal, validation and uncertainty modules. Add the missing capabilities and an interpretation layer, not generic natural-language claims.

Every statistical statement is linked to:

- the protocol;
- the population or estimand;
- the analysis model;
- the data and evidence.

Sources:

- the NIST DOE handbook (R15);
- equivalence testing (R27a);
- measurement-error models (R58, R59, R60);
- model calibration with discrepancy (R131);
- validation practice: ASME PTC 19.1 (R34), ASME V&V 20 (R34b) and the NASA measurement-quality handbook (R10);
- certified regression datasets (R22).

## A. Estimands and effect inference

`ScientificObjective` fields:

- estimand, and population or domain;
- response and contrast, with units;
- minimum meaningful effect;
- hypothesis family, and primary, secondary and exploratory endpoints;
- decision margin and prospective plan.

**Randomized versus observational data.** For randomized designs, infer effects at the correct experimental-unit level and with the correct blocking. For observational data, state the causal assumptions explicitly. Do not equate association with a causal effect.

### A1. Measurement error in exposures and covariates

Error in a regressor attenuates the slope by the reliability ratio `var(x) / (var(x) + var(u))` under the classical additive model (Fuller, R58; Carroll et al., R59). The fixture FX-13-ATTENUATION (true slope 2.0, var(x) = 1.0, var(u) = 0.25: reliability ratio 0.8, naive slope 1.6) is confirmed by simulation.

**Corrections:**

- errors-in-variables methods (05 B);
- regression calibration;
- SIMEX (Cook and Stefanski, R60).

The SIMEX extrapolant is a modelling choice. On this fixture a quadratic extrapolant recovers 1.94126 rather than the exact 2.0, because the exact curve is rational (FX-13-ATTENUATION: 1.94126). Report the extrapolant and show its sensitivity. Differential measurement error needs its own model. Run a sensitivity analysis for unknown error variance.

### A2. Effects, tests and multiplicity

**Effect sizes.** Report both physical and standardized effect sizes with uncertainty. A standardized effect names its denominator.

**p-values.** A p-value is not the probability that a hypothesis is true.

**A significant difference, recomputed.** NIST TN 1900 E33 (R160, read) asks whether hydrogen in orange juice and in tap water has a different atomic weight, given delta-2H values of +16.2 and -16.8 per mille with u = 1.7 per mille.

- From the stated inputs the atomic weights are 1.0079843 and 1.0079791, each with u = 0.0000003. The difference, 5.2e-6, is about 14 standard uncertainties (FX-13-TN1900-E33: 5.17e-06, 13.7).
- The printed estimates, 1.0079837 and 1.0079813 (z = 5.7), are not reproduced. The procedure as printed labels the 1H fraction of VSMOW as the 2H fraction; step 9 pairs each fraction with the other isotope's mass, which compensates that label, but step 4 then applies delta to the 1H/2H ratio. Followed literally, the procedure mirrors each value about the VSMOW value and reverses the two materials.
- The conclusion, a highly significant difference, stands.

A library implementing isotope-ratio models tests the direction of the effect, not only its size.

**Priors that dominate.** NIST TN 1900 E19 (R160, read) re-analyses a thrombolysis trial stopped early.

- The log odds ratio is -0.753 with u = 0.37, a 53 % reduction in the odds of death (z = -2.05).
- A cardiologist's prior, centred on a 23 % reduction with 95 % of its mass between 0 and 40 %, has standard deviation 0.13. It therefore carries about eight times the weight of the data.
- The posterior reduction is 27 %, with a 95 % credible interval from 7 % to 42 % (FX-13-TN1900-E19: -0.7529, 0.3675, 0.267, 0.0678, 0.424).

A report of such an analysis shows prior, likelihood and posterior side by side, and states the prior's weight relative to the data.

**Equivalence and noninferiority.** Use TOST and noninferiority with predeclared margins and correct one-sided intervals (R27a). Failing to reject a difference is not equivalence. The fixture FX-13-NOT-EQUIVALENT (difference 0.1, standard error 0.3, margin 0.5: two-sided p = 0.738883, yet the 90 % interval reaches 0.593456, beyond the margin) is the canonical counterexample.

**Multiple testing.** Use the existing Holm and Benjamini-Hochberg procedures according to the family and the dependence assumptions. Distinguish familywise error from false discovery rate.

**Stopping.** Adaptive and optional stopping are handled by 08.

## B. Functional and hierarchical analysis

**Functional observations** (temperature histories, strain fields, vibration responses):

- common domain or basis, with alignment uncertainty and covariance;
- integrated metrics, and peak or trend with simultaneous bands;
- functional PCA with stated weighting and uncertainty;
- functional regression and contrasts only where verified.

Avoid an independent test at every time sample unless multiplicity and dependence are addressed. For a smooth Gaussian curve sampled at 50 points, pointwise 95 % bands contain the whole curve only 57.24 % of the time. A band built on the 95 % quantile of the maximum standardized deviation needs the constant 2.894 instead of 1.96, and covers 94.85 % of independent curves (FX-13-SIMULTANEOUS-BAND: 0.5724, 2.894, 0.9485). That is 2.2 Monte Carlo standard errors below 0.95 once the noise of the calibrated constant is counted with that of the validation sample; counting only the second would understate the error by a factor of sqrt(2).

**Hierarchical analysis.**

- Mixed models for runs, units, laboratories and repeated measurements, with Kenward-Roger degrees of freedom for fixed effects in small unbalanced designs (R99).
- Meta-analysis with fixed or random effects only with the appropriate estimand and heterogeneity. Report I² (R76), and warn about small studies and dependence. The consensus estimators of 06 E are the same machinery.
- Hold out an entire independent run or regime, not adjacent points.
- Distinguish model discrepancy from aleatory scatter and measurement error.

## C. Validation and prediction

**Context.** Specify the context of use, the quantity of interest, the required accuracy and the validation domain. Distinguish code and solution verification from model validation.

**Comparison.** Compare predictions with observations using the combined measurement, input and numerical uncertainty, with explicit dependence.

**Calibration versus validation.** If a model was tuned on the data, label it calibrated. Independent validation requires untouched evidence. When the Kennedy-O'Hagan discrepancy is in the model (R131, 11), the validation report shows the discrepancy posterior separately from the parameter posterior.

**Diagnostics.**

- Whitened residuals, temporal and spatial patterns, and residuals against condition.
- Predictive scores, and coverage with MCSE or an interval.
- Reliability and calibration diagnostics.

**Claims.**

- One pass does not make a model globally validated.
- For ASME V&V 20 style comparisons (R34b), use the exact source method and definitions. No blanket compliance.
- Posterior predictive checks can reveal mismatch, but their p-values are not standard frequentist tests.
- Model evidence is sensitive to priors and to likelihood normalization.
- Group cross-validation by physical units, and avoid calibration leakage.
- Distinguish confidence, credible, prediction, tolerance and GUM coverage intervals, and pointwise, joint and simultaneous results.
- Scope inference to the observed conditions and flag extrapolation.

## D. Verification and reports

- **Tests and equivalence.**
  - Normal-mean two-sided test versus equivalence: a large p-value does not imply TOST success (FX-13-NOT-EQUIVALENT).
  - Check analytic intervals and simulated rejection rates.
  - Unequal-variance and repeated-unit examples.
  - Compare grouped and naive permutation type I behaviour on fixed seeds.
  - Verify multiplicity corrections with hand calculations and an independent reference.
- **Measurement error.**
  - The attenuation fixture is reproduced (FX-13-ATTENUATION).
  - Regression calibration and SIMEX recover the slope within their stated approximations, and the extrapolant sensitivity is shown.
- **Functional data.**
  - Gaussian curve: pointwise versus simultaneous maximum-band coverage over independent datasets, with the full time covariance.
  - Peak-estimate uncertainty compared with Monte Carlo.
  - Show that a missing segment and timing uncertainty affect the inference.
- **Model validation.**
  - A holdout model with known bias: residual and calibration diagnostics detect the mismatch without conflating it with measurement uncertainty.
  - A calibration-versus-validation leakage test.
  - Compare against NIST StRD certified regressions (R22) and the existing R parity fixtures, with justified precision and tolerances. The ill-conditioned Longley case (FX-13-STRD-LONGLEY: 16 observations, 7 parameters) is the numerical-accuracy test: two least-squares routes on a column-scaled design reach about 10.8 correct digits, and a normal-equations solve must not be used.
  - Show one model with poor coverage and one underidentified model in the example, with no cherry-picking.
- **Interpretation record.**
  - It holds the exact numerical result, interval semantics, assumptions, validity, decision relation, warnings, alternative analyses and provenance.
  - Markdown and JSON reports are generated from results, never with an automatic "confirmed theory" phrase.
  - Post-hoc hypotheses carry an exploratory label.
  - Document how to interpret negative or inconclusive findings, and when more data will not resolve a structural ambiguity.

**Sources:** R10, R15, R22, R27a, R34, R34b, R58, R59, R60, R76, R99, R131, R160.
