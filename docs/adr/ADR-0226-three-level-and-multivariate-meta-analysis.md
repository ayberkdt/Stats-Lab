# ADR-0226: Three-level and multivariate random-effects meta-analysis

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`measurement.comparison.meta_heterogeneity` (ADR-0209) and `measurement.comparison.meta_heterogeneity_eb`
(ADR-0216) hold the two-level random-effects model with one effect per study.
Work package 13 listed multilevel and multivariate meta-analysis as not
started: estimates nested in studies (two variance components), and studies
that report several effects with known within-study covariance matrices.

## Decision

1. **New module `measurement.comparison.meta_multilevel` (layer 5)**, standard library
   only; the two heterogeneity modules are not changed.
2. **Three levels** [EQ-MEAS-INT-050]: `y_ij = mu + u_i + w_ij + e_ij` with
   variance components `tau_b^2` (studies) and `tau_w^2` (estimates within a
   study). The covariance of a study is `diag(v_i + tau_w^2) + tau_b^2 1 1'`;
   its determinant and inverse are closed forms, so the likelihood costs
   `O(n)`. `three_level_log_likelihood`, `three_level_gls`,
   `three_level_score` (analytic derivatives in both components) and
   `three_level_fit` (ML or REML, optionally with `tau_w^2` held fixed, for
   example at zero) are derived here. Estimation scans one component with the
   other at its profile maximizer and refines every sign change of the score
   by Brent's method, including the boundary zero; it does not assume a single
   maximum. A data set in which no study has two estimates is refused, because
   the likelihood then depends on `tau_w^2 + tau_b^2` only.
3. **Several outcomes** [EQ-MEAS-INT-051], [EQ-MEAS-INT-052]:
   `y_i ~ N(mu, S_i + T)` with known `S_i` and an unstructured or diagonal
   `T`. `multivariate_gls` and `multivariate_log_likelihood` work on `p x p`
   blocks; `multivariate_between_moment` solves the linear moment equation
   `sum_ij P_ij T P_ij' = sum r_i r_i' - sum_ij P_ij S_j P_ij'`
   (`P_ij = delta_ij I - (sum W)^-1 W_j`, `W = S^-1`), exactly unbiased before
   the eigenvalue truncation; `multivariate_meta` offers `MM`, `ML` and `REML`
   (Nelder-Mead on the Cholesky factor of `T` from three starts).
4. **No source is cited for the formulas.** ML and REML are named in
   Viechtbauer (2010, Section 2.4) [REF-VIECHTBAUER-2010]; the multilevel and
   multivariate forms are derived here and checked by independent routes. The
   interval of the mean is a normal Wald interval; no Knapp-Hartung adjustment.

## Consequences

- Missing outcomes within a study, moderators, more than two levels and
  intervals for the variance components are not implemented.
- The multivariate ML and REML fits are local maxima from three starts; the
  tests compare them with dense grids and perturbations, nothing certifies a
  global maximum for large `p`.
- Wald intervals with estimated components undercover with few studies; the
  seeded simulations below report the shortfall instead of hiding it.

## Verification evidence

`tests/test_measurement_meta_multilevel.py`, no roadmap fixture (no source read
prints a value; every oracle is an independent route):

- Three levels, seeded data of 9 studies: the `O(n)` criterion, mean and
  standard error equal the dense `n x n` Gaussian solution (relative 8e-15,
  five pairs of components, ML and REML); the analytic scores equal central
  differences of the dense likelihood (relative 8.2e-8). Fits on two data sets
  of 8 studies are maxima of the dense criterion on a 14 x 14 grid and against
  60 perturbations (seed 21: ML `(0.107895, 0.169501)`, REML
  `(0.109003, 0.201935)`, scores below 1e-13); `tau_w^2 = 0` reduces to the
  two-level model of the study summaries with a constant offset (1e-12) and
  the estimates of `tau2_estimate` (1e-9); one estimate per study depends on
  the sum of the components (1e-12) and is refused for fitting; a boundary
  case gives `tau_w^2 = 0` equal to the fixed-zero fit. Simulation (12
  studies): with the true components bias -0.00135 (MCSE 0.00384) and
  coverage 0.946 (MCSE 0.0049) over 2000 replications; with REML-estimated
  components bias 0.0263 (MCSE 0.0242) and coverage 0.883 (MCSE 0.041) over 60
  replications.
- Several outcomes: GLS, covariance and both criteria equal the dense
  `kp x kp` solution (2.7e-15, 3 outcomes, 6 studies, three matrices `T`);
  diagonal `S_i` and `T` give the sums of univariate results (1e-11) and the
  diagonal-structure fits equal the univariate ML and REML fits (1e-5); one
  outcome equals `tau2_estimate` (ML 0.381277, REML 0.434488, relative 1e-8)
  and the closed form of the moment estimate (1e-12); the exact expectation
  of the moment statistic (dense `P C P'`) returns the true `T` through the
  linear map (1e-10); over 1000 draws the untruncated moment estimate has
  means 0.30163, 0.11979 and 0.19411 against 0.3, 0.12 and 0.2 (MCSE 0.0070,
  0.0047, 0.0052); ML and REML fits (seed 91) are dense-grid maxima (ML
  `[[0.129156, 0.004545], [0.004545, 0.068871]]`, REML
  `[[0.163106, 0.011183], [0.011183, 0.096379]]`); simulation with the true `T`
  (1200 replications) bias 0.00138 and 0.00268 (MCSE 0.0064, 0.0058),
  coverage 0.9575 and 0.9383 (MCSE 0.0063); with REML-estimated `T` (12
  replications) coverage 0.833 and 0.750, small-sample evidence only.

References: [REF-VIECHTBAUER-2010].
