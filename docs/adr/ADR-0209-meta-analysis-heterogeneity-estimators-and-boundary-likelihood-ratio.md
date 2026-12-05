# ADR-0209: Heterogeneity estimators for the random-effects model, permutation tests and the boundary likelihood ratio for dark uncertainty

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.meta_regression` fits the mixed-effects model with the moment
estimator of DerSimonian and Laird, maximum likelihood and restricted maximum
likelihood, and `measurement.quality_control.msa_intervals.tau2_q_profile_interval` gives a
Q-profile interval of a between-laboratory variance. The metafor paper
(Viechtbauer 2010) lists more estimators of `tau^2`, prints the BCG vaccine
results for the REML estimator, an interval for `tau^2`, a leave-one-out
table and permutation tests. Work package 13 still lacked the Hedges and
Sidik-Jonkman estimators, a place that holds all six estimators beside each
other, the link of the Q-profile interval to the model, and permutation tests.
Work package 05 reported the likelihood-ratio statistic of a dark variance
(`dark_uncertainty_fit`) but said that its reference law is not the ordinary
chi-square and gave none, and had no treatment of reference values that are
themselves uncertain.

## Decision

1. **New module `measurement.comparison.meta_heterogeneity` (layer 5)**, standard library
   only:
   - `tau2_estimate`, `tau2_estimates`, `Tau2Estimate`: the Hedges (HE),
     DerSimonian-Laird (DL), Sidik-Jonkman (SJ), Paule-Mandel (PM), maximum
     likelihood (ML) and restricted maximum likelihood (REML) estimators for
     the intercept-only model, with the pooled mean, `Q`, `I^2`, `H^2` and the
     standard error of `tau^2` for ML and REML [EQ-MEAS-INT-030];
   - `random_effects_log_likelihood`, `tau2_boundary_lr`: the profile
     likelihood and the likelihood-ratio statistic of `tau^2 = 0`;
   - `heterogeneity_interval`, `HeterogeneityInterval`: the Q-profile
     interval of `tau2_q_profile_interval` applied to the model with the
     matching limits of `I^2` and `H^2` [EQ-MEAS-INT-031];
   - `sign_permutation_test`, `moderator_permutation_test`,
     `PermutationTest`: exact enumeration (half of the sign vectors suffice;
     all orders of the design rows) or seeded sampling [EQ-MEAS-INT-032].
2. **New module `measurement.calibration.dark_uncertainty_tests` (layer 5)**:
   - `boundary_lr_p_value`, `boundary_lr_critical_value`: the reference law
     `(1/2) chi^2_0 + (1/2) chi^2_1` of the statistic for a variance
     component on the boundary [EQ-MEAS-CAL-040], derived here;
   - `dark_uncertainty_lr_test`, `boundary_lr_null_study`,
     `line_dark_uncertainty_p_value`: the test for a consensus of
     laboratories (restricted likelihood by default), a seeded simulation of
     the null distribution with its Monte Carlo standard error, and the
     p-value of the `lr_statistic` of `dark_uncertainty_fit`;
   - `effective_uncertainties`, `consensus_with_reference_uncertainty`: the
     reference uncertainty added to the variance of each laboratory,
     `u^2 + s^2`, with exactly the existing fit at `s = 0`
     [EQ-MEAS-CAL-041], derived here.
3. **Formulas are derived here or taken from the R source, and say so.** The source names the
   estimators and prints no formula for HE, DL, SJ or PM and no value for them
   on the BCG data; HE, DL, PM, ML and REML are derived and checked by
   independent routes (trace identities, closed forms for equal variances,
   brute-force maximization, other code in the library, simulation). SJ is
   taken from the metafor 5.2-1 R source (`rma.uni.R`, lines 1654-1672:
   `tau2.0 = var(y) (k - 1) / k`, weights `1 / (v + tau2.0)`,
   `tau2 = tau2.0 RSS / (k - p)`; `p = 1` here, so the divisor is `k - 1` as
   in the code); it has no printed BCG value, and is checked against that
   definition and the equal-variance form. The same file confirms HE
   (lines 1487-1494), DL (1499-1509), PM (1725-1740, root of `Q = k - p`, zero
   when `Q(0)` is below the target) and the ML and REML scoring steps (1785-1817).
4. **The statistic is restricted by default.** The exact null level of the
   ordinary maximum-likelihood statistic is 0.032 at 30 laboratories and
   0.0435 at 300, that of the restricted statistic 0.042 and 0.047; the
   boundary law is an asymptotic result and the test says so in a note for
   fewer than ten laboratories.
5. **Existing code is not edited.** `meta_regression`, `interlaboratory`,
   `msa_intervals` and `calibration_bayes` are imported. The docstring of
   `calibration_bayes` still says that dark uncertainty with uncertain
   references is not implemented; it concerns the line, whereas the new
   treatment is for the consensus of laboratories, and the line keeps its
   `lr_statistic` with the p-value of the new helper.

## Consequences

- A single reference value shared by all laboratories (correlated
  differences), uncertain reference values of a calibration line (whose
  variance depends on the slope), the Hunter-Schmidt and empirical-Bayes
  estimators, multilevel and multivariate meta-analysis, the Knapp-Hartung
  adjustment inside the permutation statistic, and a profile-likelihood
  interval of `tau^2` remain open.
- The moderator permutation test refits `meta_regression` for every order;
  1000 orders of the 13-trial, two-moderator BCG model take a few seconds,
  and the exact test is refused above 50000 orders.
- The boundary law is asymptotic; at 30 laboratories the true size of a 5 %
  test is 4.2 % (equal uncertainties, exact), which `boundary_lr_null_study`
  lets the user check for their own stated uncertainties.

## Verification evidence

`tests/test_measurement_meta_heterogeneity.py`. The printed oracle is named
VIECHTBAUER2010-BCG (it is not in `fixtures.json`); every other oracle is an
independent route and carries no `FX-` prefix:

- VIECHTBAUER2010-BCG, REML random-effects model: `tau^2` 0.313243 (printed
  0.3132), SE 0.166426 (0.1664), `tau` 0.5597, `I^2` 92.2214 %, `H^2` 12.8558,
  `Q` 152.2330, pooled mean -0.714532 (-0.7145), SE 0.179782 (0.1798), interval
  -1.0669 to -0.3622, all within half a unit of the last printed digit.
- VIECHTBAUER2010-BCG, `confint(res)`: `tau^2` 0.119718 to 1.111479 (printed
  0.1197 and 1.1115), `tau` 0.346003 to 1.054267 (0.3460, 1.0543), `I^2` upper
  97.6781 and `H^2` upper 43.0677 exact to the printed digits. Discrepancy:
  the printed lower limits of `I^2` (81.9177) and `H^2` (5.5303) differ from
  the values 81.9206 and 5.5311 that the exact root 0.119718 gives; they imply
  `tau^2 = 0.11970`, a relative difference of 1.5e-4 that an own bisection on
  `Q` does not reproduce. They are compared with allowances 3e-3 and 1e-3.
- VIECHTBAUER2010-BCG, `leave1out`: all 13 rows, eight columns each (estimate,
  z, limits, `Q`, `tau^2`, `I^2`, `H^2`), within half a unit of three decimals.
- VIECHTBAUER2010-BCG, exact permutation test: 8192 arrangements, 12 at least
  as extreme, `p = 0.001465` (printed 0.0015), `z = -3.9744`; moderator test
  `QM = 12.2043` (printed 12.2043 within 2.5e-4) with a seeded 600-order run,
  `p = 0.0250` against the printed 0.0232 (itself a 10000-order estimate).
- Estimators on the BCG data, with no printed value: HE 0.328564, DL
  0.308760, SJ 0.345516, PM 0.318068, ML 0.280028, REML 0.313243. HE and DL
  equal their formulas (1e-12), the trace identities give `E` of each equal to
  `tau^2` (1e-12), the seeded simulations of 4000 sets average `tau^2` within
  3.5 standard errors; PM satisfies `Q(tau^2) = k - 1` (1e-9) and equals the
  consensus code (1e-10); ML and REML equal a grid plus golden-section search
  (1e-6), `meta_regression` (1e-8) and `consensus_value` (1e-6); equal
  variances give the closed forms (1e-8 or better).
- Permutation tests: the exact sign test equals a refit of all 64 sign vectors
  with `meta_regression` (p equal to 1e-12); the exact moderator test equals
  an enumeration of 120 orders with an own weighted least squares (1e-12);
  sampled tests lie within 3.5 standard errors of the exact ones.
- Boundary law: `P(LR >= c)` equals `1 - Phi(sqrt c)` (1e-13); the 5 % value is
  2.705543; the exact equal-variance null level is 0.04187 at 30 results and
  0.04952 at 10000 with zero shares 0.5349 and 0.5019; the restricted and
  ordinary statistics equal their closed forms (1e-9) and a brute-force grid
  maximum (2e-5); 800 seeded null replications at 100 results give a share
  above 2.7055 of 0.0475 (MCSE 0.0077, nominal 0.05) and a zero share of
  0.5613 against the exact equal-variance value 0.5189 (MCSE 0.0177); the
  REML `lr_statistic` of a line equals `(n - 2)(r - 1 - log r)` (1e-6) and 250
  seeded lines give 0.032 above the critical value against the exact 0.0408.
- Reference uncertainty: at `s = 0` every field of the fit equals the existing
  `consensus_value` for DL, PM, ML, REML and FE (exact equality); the
  untruncated DL estimate falls by `s^2` (1e-12) and a seeded simulation of
  3000 sets shows the effective-uncertainty estimate unbiased within 3.5
  standard errors while the estimate that ignores the references is biased by
  `s^2`.

References: [REF-VIECHTBAUER-2010], [REF-DERSIMONIAN-LAIRD-1986],
[REF-PAULE-MANDEL-1982], [REF-HIGGINS-THOMPSON-2002], [REF-METAFOR-SOURCE-5-2-1].
