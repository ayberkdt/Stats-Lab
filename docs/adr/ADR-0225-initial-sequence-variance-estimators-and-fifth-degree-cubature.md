# ADR-0225: Initial sequence variance estimators for thinning and a fifth-degree cubature rule

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 11 of the measurement roadmap lists, among the open items of
its ledger row, the Geyer truncation rules for thinning and higher-order
cubature rules. `measurement.inference.sbc_thinning` (ADR-0208) thins the draws of a
Markov chain by an effective sample size taken from a split-chain estimate
and says that the more conservative truncation rules of Geyer were not
provided. `measurement.estimation.cubature_smoother` (ADR-0208) implements the
third-degree cubature rule, exact up to degree three.

## Decision

1. **New module `measurement.inference.initial_sequence` (layer 5)**, standard library
   only:
   - `initial_sequence_estimates` returns the initial positive, monotone and
     convex sequence estimates of the asymptotic variance of a scalar chain,
     with the pair sums, their running minimum and their greatest convex
     minorant [EQ-MEAS-FUS-050]. The convex estimator is the one printed in
     Section 1.10.2, Equations (1.18) and (1.19), page 16, of Geyer's chapter
     in the Handbook of Markov Chain Monte Carlo; the positive and monotone
     ones are only named there and are defined here by the same recipe.
   - `greatest_convex_minorant` is the lower convex hull evaluated at the
     integers.
   - `initial_sequence_thinning_rule` and `initial_sequence_thinned_sampler`
     use the estimates as the truncation rule of the effective sample size in
     the thinning rule of `sbc_thinning`, which is not changed
     [EQ-MEAS-FUS-051].
2. **New module `measurement.estimation.cubature_fifth_degree` (layer 5)**:
   `fifth_degree_rule` with `2 n^2 + 1` points, derived here by moment
   matching from a one-parameter family (the member with `r^2 = n + 2`),
   `cubature5_expectation`, and the additive-noise filter and
   Rauch-Tung-Striebel smoother `cubature5_kalman_filter` and
   `cubature5_rts_smoother` with the results of `cubature_smoother`
   [EQ-MEAS-FUS-052], [EQ-MEAS-FUS-053].
3. **Source discipline.** Equations (1.18) and (1.19) were read from the page
   image of page 16 (the text extraction garbles the Greek letters);
   Equations (1.9) and (1.10) from the text extraction only. Geyer (1992),
   quoted by the chapter for the properties of the pair sums, was not read.
   The cubature rule is not attributed to any source.

## Consequences

- The estimators are overestimates and carry a finite-sample upward bias
  (largest for the positive estimator); the effective size and the thinning
  step are therefore on the conservative side. Nothing is claimed for chains
  that are not reversible.
- At 64 draws the convex truncation gives a smaller mean thinning step (8.93)
  than the existing rule (17.64, 400 replicates in ADR-0208), because the
  autocovariance sum is cut early in a short chain; the calibration is still
  not rejected (p = 0.4976).
- The fifth-degree weight `w_1` is negative for `n >= 5`; covariances computed
  from the rule can then lose positive definiteness and are refused, as in the
  third-degree filter. No accuracy gain over the third-degree rule is claimed
  in general; it is exact for more polynomials only.
- Not provided: batch-means preprocessing, estimators for several chains,
  non-additive noise and rules of degree seven or more.

## Verification evidence

`tests/test_measurement_initial_sequence_cubature5.py` (no roadmap fixture; 21
tests, about 18 s):

- AR(1) with unit innovation variance has `sigma^2 = 1 / (1 - phi)^2`, equal
  to the sum of its exact autocovariances at 1e-12.
- Estimates equal a direct computation from the empirical pair sums and a
  brute-force lower hull at 1e-12 on four chains.
- The greatest convex minorant equals the minimum over all chords on 300
  random sequences (worst difference 1.8e-15).
- Convex <= monotone <= positive on all 144 chains tested.
- Mean over 100 chains of length 3000 against the exact variance (Monte Carlo
  standard error, z): `phi = 0.5` (truth 4): positive 4.1789 (0.0564, +3.17),
  monotone 4.0929 (0.0450, +2.06), convex 4.0496 (0.0412, +1.20); `phi = 0.9`
  (truth 100): positive 107.87 (2.73, +2.88), monotone 104.52 (2.31, +1.96),
  convex 101.90 (2.13, +0.89). The test accepts `|z| < 5` and `z > -3`; the
  positive estimator is above the truth by about three standard errors.
- Thinning of an AR(1) chain (0.9, 3000 draws): `N_eff` 204.3, 200.1, 199.8
  (convex, monotone, positive), step 15 for all, equal to the existing rule;
  conjugate normal simulation-based calibration (300 replicates, 64 draws):
  p = 5.1e-13 without thinning, 0.4976 with it, and a shifted target still
  rejected.
- All 209 monomials of degree at most five in `n = 1 .. 4` and all 56 of a
  correlated three-dimensional normal are exact (worst error 8.9e-16 and
  3.6e-15, the latter against a polynomial expansion); the third-degree rule
  misses 30 of the degree 4 and 5 monomials; at degree six `E z_1^6` is 15 and
  the rule gives 9, 10, 10, 9, 7 for `n = 1 .. 5`, as `(n + 2)(7 - n) / 2`.
- Filter and smoother: on a linear model equal to the third-degree smoother
  (1.8e-15) and to the linear Rauch-Tung-Striebel smoother (4.4e-16); the
  predicted variance for `f(x) = x + x^2 / 2` is exact (1.667) while the
  third-degree one gives 1.422.
