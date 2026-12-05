# ADR-0280: Jointly correlated reference errors and a quadratic term in the multichannel gain model

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.calibration.calibration_gain_eiv` fits the multichannel matrix-gain model
when the reference vectors of the standards are measured, with one reference
covariance for each standard and independent errors between standards. A
reference material shared by several standards, or a common systematic error
of the reference instrument, makes the errors of different standards
correlated, and no module let the likelihood see that. `measurement.calibration.calibration_matrix_gain`
and `measurement.calibration.calibration_nonlinear` fit a linear gain matrix or a scalar
response curve; a multichannel response with a quadratic term in each channel
was not covered.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The Woodbury identity used to eliminate
the true vectors, the Schur complement of a Hessian, ordinary least squares
on an augmented design, Newton's method and the implicit-function theorem are
classical and were not read for this change.

## Decision

1. **New module `measurement.calibration.calibration_gain_quadratic` (layer 5)**, standard
   library only, using `measurement.calibration.calibration_gain_eiv` and
   `measurement.calibration.calibration_matrix_gain` and the matrix helpers of
   `uncertis.numerics.linalg`. It changes no existing module; the public names are
   exported from `uncertis.measurement`.
2. **Reference errors with a joint covariance.**
   - `joint_reference_covariance` assembles the `n q` by `n q` covariance of
     the stacked reference errors from a scalar, one variance or matrix per
     standard, a common block, a full matrix, and an optional shared
     component [EQ-MEAS-CAL-080].
   - `joint_eiv_negative_log_likelihood`: the profile `(1/2) r' S^-1 r` with
     `S = I kron Se + A Sx A'`, the true vectors eliminated exactly; it needs
     no inverse of `Sx`, so exact references are allowed [EQ-MEAS-CAL-080].
   - `joint_eiv_gradient`, `joint_eiv_expected_information`,
     `joint_eiv_observed_information` and `joint_eiv_gain_fit` with
     `JointEivGainFit`: dense stacked forms of the score and of both
     informations, an alternating start and Newton steps with a line search
     [EQ-MEAS-CAL-081].
   - `joint_eiv_inverse_prediction` and `joint_eiv_coverage_study` with
     `JointEivCoverageStudy`: first-order inverse prediction with the
     covariance of the joint-model coefficients and a seeded coverage study
     against the fit that ignores the correlation and the naive fit
     [EQ-MEAS-CAL-082].
3. **A quadratic term per channel.**
   - `quadratic_gain_fit` and `QuadraticGainFit` for
     `y = G x + Q(x) + b + e` with a stated list of products `x_k x_l`
     (`full_quadratic_terms`, `square_terms`) and per-channel coefficients,
     by least squares on the augmented design with column scaling
     [EQ-MEAS-CAL-083].
   - `quadratic_gain_inverse_prediction` and `QuadraticGainInverse`: Newton
     iteration on the weighted least-squares condition with the first-order
     covariance by the implicit-function theorem [EQ-MEAS-CAL-084].
   - `quadratic_gain_coverage_study` and `QuadraticGainCoverageStudy`: seeded
     coverage and the bias of the linear fit that omits the term
     [EQ-MEAS-CAL-085].
4. **Reductions are exact.** Block-diagonal reference covariances give
   `eiv_gain_fit`, no quadratic terms give `matrix_gain_fit` and
   `matrix_gain_inverse_prediction`, each to rounding.
5. **One quantity, one common structure.** The reading covariance `Se` stays
   common to all standards, and the quadratic structure is the same for every
   channel (the coefficients differ by channel); with a different structure
   per channel the problem becomes a seemingly unrelated regression and is
   not covered.

## Consequences

- The joint fit works with a dense matrix of order `n p` in every iteration
  (an inverse costs `O((n p)^3)`); a record of a few dozen standards and a
  few channels is comfortable, hundreds are not. For block-diagonal
  covariances `eiv_gain_fit` is faster and gives the same result.
- A shared reference error is not identifiable beyond what it does to the
  covariance: for one quantity it moves every reference by the same amount
  and is indistinguishable from a change of the offset. The fit includes it
  in the uncertainty of the coefficients and does not remove it.
- The covariance of the coefficients is first order and asymptotic in the
  number of standards, as for the independent case; observed and expected
  information differ by 1.9 percent in the test record.
- The quadratic inverse can have several roots. The iteration starts from the
  linear inverse and converges to a root near it; the root is not proved to be
  the intended one, and a start can be given. For `p > q` the first-order
  covariance ran 6 to 9 percent above the sample variance in the first
  component in runs of 1000 replications, so the region is mildly
  conservative there.
- The convergence flag of the Newton inverse treats a step that stops
  shrinking below `1e-7` for three iterations as converged, the rounding floor
  of an ill-conditioned problem; one replication in 3000 hit it at `4.4e-11`.
- Not covered: a different `Se` for each standard, errors correlated between
  the reading errors of different standards, a different quadratic structure
  per channel, cubic or higher terms, errors in the reference vectors of a
  quadratic model, a stated covariance between the new reading and the
  standards, and an interval for the inverse prediction beyond the first-order
  ellipsoid.

## Verification evidence

`tests/test_measurement_calibration_gain_extended.py`:

- FX-05-DEMING: a full diagonal 8 by 8 reference matrix (variance 1) and
  reading variance 1 give slope 0.9730548324 within 2.5e-11 and intercept
  0.1594268835 within 4.9e-12 of the stored values.
- FX-05-STRD-PONTIUS: the square term of one channel and one quantity
  reproduces the certified estimates to 11.8, 14.0 and 12.2 correct digits,
  the certified standard deviations to 13.5, 13.5 and 13.5 and the residual
  standard deviation to 13.5 (fixture requirement: 9).
- Dense joint objective with the explicit inverse of `Sx` (six standards, two
  channels, two quantities; a different block for each standard, a shared
  component and an autoregressive coupling): profile against joint minimum
  1.9e-16 relative at four coefficient vectors, adjusted vectors against the
  dense minimiser 6.7e-16.
- Score against central differences 6.6e-10, observed information against the
  central-difference Hessian of the profile 2.0e-8 and the Schur complement of
  the dense central-difference Hessian of the joint objective 4.3e-11,
  expected information against the Schur complement of the dense
  Gauss-Newton matrix 9.5e-11; gradient at the estimate 6.2e-15 after 14
  alternations and 4 Newton steps.
- Reduction to `eiv_gain_fit` for a common block (gain 0.0, adjusted vectors
  1.0e-16, covariance 4.9e-16, expected information 1.8e-16, observed
  information 1.3e-14, objective 2.2e-16) and for a different block for each
  standard (gain 3.6e-17, covariance 6.6e-16, information 7.2e-17); standards
  reordered with the permuted joint matrix (gain 0.0, covariance 3.9e-16).
- Coverage with a shared reference variance 0.09 beside 0.04 (two channels,
  one quantity, nine standards, 120 replications, seed 7): 0.958 (Monte Carlo
  standard error 0.018) for the joint fit, 0.700 (0.042) when the correlation
  is ignored, 0.425 (0.045) for the naive fit; predicted variance 0.1060
  against a sample variance 0.0973.
- Quadratic fit: normal equations solved by elimination 5.3e-16 on the
  coefficients and 1.4e-17 on the covariance; noise-free readings recovered to
  4.4e-16; no terms equal `matrix_gain_fit` (gain 2.2e-16, covariance 2.0e-16
  stated and 3.5e-16 estimated).
- Quadratic inverse: closed root of a scalar quadratic 4.4e-16, 5.6e-17 and
  4.4e-16; parameter and reading Jacobians against central differences of the
  Newton solution 1.8e-10 and 1.8e-10 (`p = 3`, `q = 2`, non-zero residual)
  and 1.3e-10 (`p = q = 2`); covariance sandwich 4.1e-17; no terms equal
  `matrix_gain_inverse_prediction` (estimate 2.3e-16, covariance 4.4e-16);
  noise-free data with zero quadratic coefficients equal the linear estimate to
  4.9e-16 and the gain and offset columns of the Jacobian to 9.8e-16.
- Coverage of the quadratic inverse (`p = q = 2`, 14 standards, 300
  replications, seed 3): 0.947 (0.013) against 0.943 (0.013) for the linear
  fit, whose bias (-0.0301, -0.0473) is more than five standard errors from
  zero against (-0.0049, -0.0091) for the quadratic fit; with a third channel
  0.973 (0.009) against 0.903 (0.017).
