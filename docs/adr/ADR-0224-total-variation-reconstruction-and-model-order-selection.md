# ADR-0224: Total-variation reconstruction and model order selection

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 10 of the measurement roadmap lists total-variation
reconstruction among the deconvolution methods of the dynamic-metrology slice,
beside the Tikhonov, Wiener and uncertain-operator routines of
`measurement.dynamics.dynamic_calibration` and `measurement.dynamics.deconvolution_regularized`
(ADR-0173, ADR-0206). The package `inverse` already has a general
total-variation solver (`inverse.linear.proximal`), but the measurement slice had no
estimate of a sampled signal that reports its own optimality certificate, is
checked against an exact solution, and states how it differs from the Tikhonov
path. The slice also fits ARX (ADR-0187) and ARMAX (ADR-0201) models without
any rule to choose their orders.

## Decision

1. **`measurement.tv_reconstruction`** (EQ-MEAS-SIG-070 to -072), dense and
   standard library only:
   - `tv_reconstruction` minimizes `(1/2) ||y - H x||^2 + lambda ||D x||_1`
     with `D` the forward difference and `H` the identity, the causal
     convolution matrix of an impulse response or a given matrix, by a scaled
     alternating-direction iteration derived here (one Cholesky factor, soft
     threshold, primal and dual residual stopping rule) followed by an exact
     solve on the found sign pattern that is kept only when its certificate is
     not worse. Non-convergence and an operator that annihilates constants are
     refused; `lambda = 0` returns the least-squares solution.
   - `tv_certificate` is the subgradient (KKT) check: the dual vector is the
     negative cumulative sum of `H'(y - H x) / lambda`, and three violations
     are reported in units of the dual variable (total sum, sign at the jumps,
     bound at the flat steps). It depends on `x` only.
   - `tv_piecewise_constant_solution` is the closed form for noiseless
     piecewise-constant data (`x_k = c_k - lambda (s_(k-1) - s_k) / L_k`).
   - Difference from Tikhonov: no weight makes the Tikhonov estimate of
     `dynamic_calibration` equal to this one (a squared penalty versus an
     `l1` penalty); both tend to the least-squares solution as the weight
     tends to zero, and only the total-variation estimate has exactly flat
     steps. The limit is tested, the difference is stated.
2. **`measurement.dynamics.model_order`** (EQ-MEAS-SIG-073, -074): `select_arx_order`
   and `select_armax_order` fit every order of a box with the existing
   `arx_fit` and `armax_fit` on one common set of residuals and score them by
   the classical criteria `AIC = n ln(RSS/n) + 2p`, `BIC = n ln(RSS/n) + p ln
   n` and `FPE = (RSS/n)(n+p)/(n-p)` (Gaussian errors, a constant common to
   all candidates dropped). Refused candidates are listed with their message
   and the search fails when none remains. `order_criteria` gives the values
   from a residual sum of squares.
3. The names `order_criteria` and `OrderCriteria` avoid the existing
   `information_criteria` and `InformationCriteria` of the calibration-model
   comparison, which have a different argument list.

## Consequences

- The criteria definitions are the standard textbook ones, stated here; the
  papers after which the criteria are named were not read for this change.
  AIC and FPE overfit with positive probability, BIC does not asymptotically;
  the criteria do not test whiteness of the residuals of the chosen model.
- A common sample costs the smaller models their leading rows; for ARMAX the
  zero start of the innovation recursion moves with the first row.
- The total-variation solver is dense (`O(N^3)` once, `O(N^2)` per
  iteration) and the weight is the caller's choice; no uncertainty of the
  estimate and no correction of the contrast loss `lambda / L` of a segment is
  computed.
- The ADMM penalty parameter is fixed (default 1); a record whose scale is far
  from one may need a different `rho` or more iterations, and the refusal for
  non-convergence says so.
- Not started: choice of the weight (discrepancy or cross-validation) for
  total variation, isotropic or higher-order total variation, a Bayesian
  interpretation, and order selection for output-error and state-space models.

## Verification evidence

`tests/test_measurement_tv_order_selection.py` (23 tests; no roadmap fixture
prints values for these methods, so the oracles are exact rational
enumeration, optimality conditions, closed forms and independent
recomputation, not fixtures):

- Exhaustive rational optimum (all `3^(N-1)` sign patterns, exact Gauss-Jordan,
  true `l1` objective): `H = I`, `N = 6`, `lambda = 1/5, 1/2, 1, 3/2`:
  maximal differences `2.2e-16`, `1.1e-16`, `0`, `1.7e-16`; `h = (1, 1/2)`,
  `N = 5`, `lambda = 1/10, 3/10, 1`: `1.1e-16` each; objectives within
  `2.2e-16`.
- Certificate: the raw iteration (50 samples, noise 0.25, `lambda = 1.5`, 608
  iterations, tolerance `1e-12`) has a violation of `2.1e-13`, the polished
  point `8.9e-16`, the two estimates differing by `7.9e-12`; the polished
  exact-enumeration cases at most `2.6e-15`; a perturbed point is detected
  (violation above `0.05`); the hand case `N = 3` gives `w = (1, 1)`.
- Noiseless piecewise-constant data: iteration equals the closed form to
  `5.6e-17`, `5.6e-17`, `2.2e-16` for `lambda = 0.01, 0.05, 0.2`, jumps
  recovered at `(5, 10, 14)`; the closed form equals the rational enumeration
  (`y = (0, 0, 3, 3, 3, 1)`, `lambda = 1/4`) to `0`; the error of a
  deconvolution is linear in `lambda` (ratios differ from one half by `3.3e-14`
  and `1.3e-13`); a weight that would remove a jump is refused.
- Zero-weight limit and Tikhonov: the `lambda = 0` estimate equals the
  generating signal to `6.7e-16` and the first-difference Tikhonov estimate
  with a regularization of `1e-10` to `7.8e-16`; at `lambda = 0.2` (Tikhonov
  `0.5`) the total-variation estimate has 9 exactly flat steps of 13 and the
  Tikhonov estimate 0.
- Agreement with `inverse.linear.proximal.total_variation_regularized_least_squares`
  (method `admm`, tolerance `1e-9`, 24 samples): estimate within `7.6e-9`,
  objective higher by `1.05e-8`.
- Criteria: the formulas at `1e-12` for `RSS = 12.5`, `n = 100`, `p = 4`; for
  an ARX(2, 2) record of 120 samples (117 common rows) the residual sum of
  squares of all eight candidates equals the exact rational normal-equation
  solution (relative difference `0`), the criteria equal their formulas, and
  AIC, BIC and FPE select `(2, 2)`; `n ln FPE - AIC` matches its series to
  `2 x^6 + 1e-9`; for ARMAX(1, 1, 1) records of 200 samples the residual sum
  of squares equals an independent innovation recursion to `1e-12`.
- Selection rates (seeded; reference `erfc(sqrt(c / 2))`, a chi-square limit
  used only as a reference, within 3.5 MCSE): 400 ARX(2, 1) records of 250
  samples, true order against one extra coefficient: AIC and FPE `0.1425`
  against 0.1573 (`-0.81` MCSE), BIC `0.0200` against 0.01891 (`+0.16` MCSE);
  32 ARMAX(1, 1, 1) records of 150 samples over `nc = 0..2`: AIC and FPE
  `0.1875` (`+0.47` MCSE), BIC `0.03125` (`+0.21` MCSE), no under-fit; on the
  full ARX grid (60 records of 250 samples) the true order is chosen 58 times
  by BIC and 40 times by AIC.
- Refusals: negative weight, one sample, a non-finite value, both operator
  arguments, an operator that annihilates constants, non-convergence, a zero
  weight in the certificate, a constant input (the rank-deficient candidates
  are listed in `failures`), an all-zero input, an empty bound range and
  unequal series lengths.
