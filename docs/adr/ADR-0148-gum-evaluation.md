# ADR-0148: GUM evaluation, vector and implicit propagation, second order

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`probstat.uq` already had an uncertainty budget, Monte Carlo propagation and
a comparison of the two. Work package 03 of the measurement roadmap asks for
the GUM itself as a checked toolkit: Type A and Type B evaluations, the
Welch-Satterthwaite degrees of freedom, a vector law of propagation with the
full output covariance, implicit models, the second-order terms the GUM gives
for nonlinear models, and joint statements about several outputs. Published
examples where first order fails (a stationary point, a mass calibration
whose first-order uncertainty is 30 % low) must be reproduced, not avoided.

## Decision

1. **New module `uq.gum` (layer 2)**, using `numerics` for forward-mode
   derivatives and `linalg` for QR solves:
   - `type_a_evaluation` (with the state-of-knowledge t value only for
     `n > 3`) and `type_b_standard_uncertainty` [EQ-MEAS-GUM-001];
   - `welch_satterthwaite` with fractional degrees of freedom
     [EQ-MEAS-GUM-002];
   - `propagate_gum` for vector models: covariance, correlation, Jacobian,
     signed contributions and cross terms, with the derivative method named
     (`"autodiff"`, `"symmetric"`, `"kragten"`) [EQ-MEAS-GUM-003];
   - `order=2`: the mean correction and the quadratic variance terms for a
     scalar output with uncorrelated normal inputs; the estimate and the
     variance are of the same order and correlated inputs are refused
     [EQ-MEAS-GUM-004];
   - `implicit_propagation`: Newton's method with QR solves; a failed solve
     returns an unresolved result with its residual, not an exception
     [EQ-MEAS-GUM-005];
   - `joint_box_coverage`, `joint_box_halfwidth`, `chi_square_radius` and
     `gaussian_quadratic_moments` [EQ-MEAS-GUM-006].
2. **Named `propagate_gum`**, not `propagate`, because
   `probstat.propagation.propagate` already exists with another contract.

## Consequences

- Third derivatives for the linear-cubic term are central differences of
  the exact Hessian, so the second-order terms carry a truncation error of
  that step; the published examples reproduce to their printed digits.
- Monte Carlo validation of the GUM result, adaptive Monte Carlo, the
  multivariate t of JCGM 102, coverage regions for non-Gaussian outputs,
  Bayesian Type A evaluation and the reporting of results with no moments
  remain open in work package 03, or are covered by the existing budget
  module.

## Verification evidence

`tests/test_uq_gum.py`, with fixture IDs in the test names:

- FX-03-TYPEB, FX-03-TYPEA-T (including `n = 3`), FX-03-WS and FX-03-JOINT
  against their closed forms and stored values.
- FX-03-KRAGTEN: exact 0.03375, one-sided 0.03374896221 (relative gap
  `-3.07e-05`), symmetric 0.0337500026.
- FX-03-GUM-H2: approach 1 with the observed input covariance and the
  zero-correlation variant, estimates, uncertainties and correlations.
- FX-03-SQUARE, FX-03-GUM5-EX16 (first order 0 at the origin, second order
  50/50, 150/111.8, 2550/502.49, exact moments 67.268, 120.52 and 504.5 for
  `r = 0.9`, a simulation check), FX-03-JCGM101-MASS (0.0538516, 0.0749635
  and the terms 0.05208 and 0.002604) and FX-03-GUM5-EX7 (0.05385, 0.07492).
- FX-03-IMPLICIT and FX-05-GUM5-EX13: ten temperatures, their uncertainties
  and all 45 correlations, and the single temperature of JCGM 102 9.5.2.

References: [REF-JCGM-100-2008], [REF-JCGM-101-2008], [REF-JCGM-102-2011],
[REF-JCGM-GUM-5-2026], [REF-KRAGTEN-1994].
