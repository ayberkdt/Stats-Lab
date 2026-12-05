# ADR-0164: Errors-in-variables, multichannel and chain-response calibration

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 05 of the measurement roadmap asks for orthogonal distance
regression with latent reference values, calibration of several instruments
against the same standards, and an adapter from a calibration result to the
measurement chain. The library already has the York, Deming and ordinary
least-squares lines (`measurement.calibration.calibration`), a generalised least-squares
line with a full covariance of the standards and a nonlinear curve with a
fixed reference (`measurement.calibration.calibration_nonlinear`), and the observation
chain `measurement.signal.instrument_chain.MeasurementChain`. What is missing is a
fit in which the reference values of a general model are unknown too, a
joint fit in which the reference uncertainty is shared between channels
instead of being repeated in each, and a way to give a chain the calibrated
response and its covariance instead of the specification uncertainty.

## Decision

1. **New module `measurement.calibration.calibration_eiv` (layer 5)**, standard library
   plus `numerics.linalg` and `numerics.optimize.least_squares`; no new optimizer:
   - `orthogonal_distance_regression` with `RegressionModel` (a value and,
     optionally, exact derivatives; central differences otherwise) and
     `polynomial_model`: the functional errors-in-variables model with a
     2 by 2 covariance per point (given as `u_x`, `u_y` and a correlation,
     or as covariances) [EQ-MEAS-CAL-019];
   - the coefficient covariance from the reduced normal equations, the
     Schur complement of the Gauss-Newton matrix over the latent values,
     returned in the known-variance (York) convention and in the
     `S / (n - p)` scaled (Cantrell) convention [EQ-MEAS-CAL-020];
   - `multichannel_line_fit` and `MultichannelCalibrationFit`: several
     channels, one common reference covariance (diagonal or dense,
     possibly singular), missing readings allowed, joint `2K` by `2K`
     covariance [EQ-MEAS-CAL-021];
   - `multichannel_inverse_prediction` (one channel, through
     `inverse_prediction`) and `joint_inverse_prediction` (several
     channels, with the covariance the shared standards create)
     [EQ-MEAS-CAL-022];
   - `calibrate_chain_response`, `ChainCalibration` and
     `CalibratedResponseStage`: a new chain whose response stage carries
     the fitted coefficients and their covariance [EQ-MEAS-CAL-023].
2. **Solver.** The augmented parameters `(beta, xi)` are fitted by the
   library Levenberg-Marquardt, then polished by undamped Gauss-Newton
   steps accepted only when the cost does not increase. The first stage
   stops on a relative cost reduction, which leaves the parameters
   accurate to about the square root of the tolerance; the polish brings
   them to rounding level, which the York comparison needs.
3. **Exact references are a limiting case, not an error.** A point with a
   zero reference variance keeps its observed reference value; all points
   exact gives weighted nonlinear least squares. In the multichannel fit
   the references enter through `xi = x + F e` with a standard-normal `e`
   and `F F' = Sx`, so a singular `Sx` (a shared offset, exact standards)
   needs no inverse.
4. **Both covariance conventions are returned and named.** The default
   for the adapter is the known-variance one, as the uncertainties of the
   standards are stated; `scaled=True` records the other.
5. **The adapter does not mutate.** The original chain and its other
   stages are untouched and shared; the calibrated stage subclasses
   `ResponseStage`, so every chain method works on it, and the
   calibrated range defaults to the span of the reference values.
6. **Not implemented: the exact Lieberman, Miller and Hamilton interval.**
   The roadmap (05, C4) states the property of their intervals (at least a
   proportion `P` of an unlimited number of future intervals cover, with
   confidence `1 - alpha`) but gives no formula, and the paper was not
   read. `calibration_nonlinear.calibration_inverse_interval` remains the
   multiple-use interval, a conservative construction of the same family
   [EQ-MEAS-CAL-017].

## Consequences

- Structural errors-in-variables (a distribution on the latent values),
  profile or posterior treatment of the nuisance values, nonlinear
  multichannel terms (matrix gain, cross-axis, temperature dependence,
  hysteresis), a reference covariance with cross-point terms in the
  general nonlinear fit, an adapter into the source graph, and a
  calibration coverage study with binomial MCSE remain open in work
  package 05.
- The covariance is first order. It equals the York variances for a
  straight line; for a strongly curved model or large reference errors it
  is a linearisation, and the Monte Carlo spread should be consulted.
- The multichannel model is a straight line per channel. The latent
  reference estimate shrinks towards the observed reference by the
  prior `e ~ N(0, I)`, so with a large shared reference variance and few
  standards the shared offset is weakly identified; the covariance then
  reports a large intercept variance rather than hiding it.
- The Monte Carlo checks in the tests use 200 and 300 replications; they
  detect a wrong covariance of a few tens of percent, not a few percent.

## Verification evidence

`tests/test_measurement_calibration_eiv.py`, with fixture IDs in the test
names:

- FX-05-YORK-PEARSON: intercept 5.479910224 (stored 5.4799102), slope
  -0.480533407 (stored -0.48053341), standard errors 0.294971 and 0.057985,
  S = 11.866353, reduced chi-square 1.48329, scaled standard errors
  0.0706203 (slope) and 0.359247 (intercept), and equality with
  `york_line` (slope difference 5.6e-17, intercept and S identical) for
  the fit and, to 1e-8, the covariance; the same with correlated errors,
  and the covariance-matrix input equal to the `u_x`, `u_y` input.
- FX-05-DEMING: with equal error variances slope 0.9730548324 and
  intercept 0.1594268835 (computed 0.97305483237 and 0.15942688350);
  exact references give the OLS slope 0.967332451 (computed
  0.96733245097) and a tiny `u_x` gives it to 1e-8.
- Exact references against the closed-form weighted least-squares line
  and covariance (relative 1e-11), and a quadratic against the normal
  equations (1e-10).
- A nonlinear exponential model against the profile objective recomputed
  by a one-dimensional search (relative 1e-9), against moved
  coefficients and a vanishing profile gradient; central-difference and
  exact derivatives agreeing to 1e-8; noise-free data recovering the
  curve; a seeded Monte Carlo of 200 fits with the mean within 4 MCSE of
  the truth and the spread within 4 standard errors of the reported
  standard deviations.
- Multichannel: exact standards equal to independent weighted lines with
  zero cross-covariance; missing readings equal to the subset fit; one
  channel equal to the York line; a dense diagonal `Sx` equal to
  `u_reference`; a fully shared offset on noise-free data equal to the
  effective-variance covariance `(X' Omega^-1 X)^-1` recomputed from
  `Omega = S + A Sx A'` (1e-8) with intercept cross-covariance above
  `0.9 a_1 a_2 u^2`; a seeded Monte Carlo of 300 joint fits whose
  intercept variance and cross-covariance agree with the model within 4
  MCSE.
- FX-05-INVERSE: x = 3, first-order standard uncertainty 0.1368393218
  (computed 0.13683932183), gradient (0.5, -0.5, -1.5), and a Monte Carlo
  of 40000 draws (0.13775, MCSE 0.00049) agreeing with the stored full-size
  0.13824 within 4 MCSE, through a channel block of a joint fit; the joint
  inverse covariance equals the gradient sandwich recomputed in the test.
- FX-05-GUM-H3 through `calibrate_chain_response` with exact references
  and the scaled convention: intercept -0.171204 (computed
  -0.1712038), slope 0.0021827 (0.00218270), standard uncertainties
  0.002878 and 0.0006679, correlation -0.9304 (computed -0.93043), s =
  0.003498, 9 degrees of freedom; the new chain keeps the other stages,
  the original is unchanged, the polynomial case gives three
  coefficients, and a chain without a unique response stage is refused.

References: [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004], [REF-CANTRELL-2008],
[REF-FULLER-1987], [REF-CARROLL-ET-AL-2006], [REF-JCGM-100-2008],
[REF-MORE-1978], [REF-LIEBERMAN-MILLER-HAMILTON-1967].
