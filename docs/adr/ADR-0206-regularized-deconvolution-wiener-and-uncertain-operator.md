# ADR-0206: Regularized deconvolution from an impulse response, the Wiener filter and an uncertain operator

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.dynamics.dynamic_calibration` holds the Tikhonov deconvolution of a known
linear sensor with its sampling covariance, resolution matrix and bias, and
the discrepancy principle and generalized cross-validation. Work package 10
of the measurement roadmap still lacked a deconvolution built directly from
an impulse response with the mean squared error for a known signal, a
frequency-domain Wiener filter with declared signal and noise spectra, and
any treatment of an uncertain operator.

## Decision

1. **New module `measurement.dynamics.deconvolution_regularized` (layer 5)**, standard
   library only, importing `measurement.dynamics.dynamic_calibration` and
   `measurement.signal.signal` without changing them:
   - `regularized_deconvolution`: the causal convolution matrix of an impulse
     response, the existing Tikhonov routine, and for a known true signal the
     bias `(R - I) x` and `E ||x_hat - x||^2 = trace(G S G') + ||(R - I) x||^2`
     [EQ-MEAS-SIG-060];
   - `wiener_deconvolution`, `circulant_matrix`: the filter
     `conj(H) S_x / (|H|^2 S_x + S_n)` of a circular convolution with stated
     spectra, its response, sampling and posterior spectra, equal to the
     Tikhonov estimate with `lambda = 1 / sigma_x` for white priors
     [EQ-MEAS-SIG-061], derived here;
   - `uncertain_operator_deconvolution`: the sensitivity
     `d x_hat / d h_k = A^-1 (T_k' W r - H' W T_k x_hat)`
     [EQ-MEAS-SIG-062], the total covariance `G S G' + J U J'` and the
     cross-covariance `J U` between the signal estimate and the coefficients
     [EQ-MEAS-SIG-063], derived here.
2. **The regularization parameter is held fixed in the propagation.** A
   parameter chosen by the discrepancy principle or by cross-validation
   depends on the data and on the operator; that dependence is not
   propagated and the result carries the flag `regularization_held_fixed`.
3. **The Jacobian is a plug-in.** It is evaluated at the measured data and
   the nominal coefficients, so the operator covariance is a plug-in value
   and first order in the coefficient error.
4. **Nothing from the existing code is hidden.** The generalized
   cross-validation flag `gcv_minimum_at_grid_boundary` of the existing
   routine is passed through; the test records a case where it fires.
5. **No source was read for the Wiener filter.** The filter and the Tikhonov
   equivalence are derived here (diagonalization of a circulant operator,
   Bayesian linear estimation with Gaussian priors); the registry says so and
   no reference key was added.

## Consequences

- Total-variation reconstruction, the deconvolution-filter design of
  Eichstaedt et al., a non-circulant (causal, zero-boundary) Wiener filter,
  an operator that is itself estimated from the same record (correlated with
  the data) and the propagation of the uncertainty of the regularization
  parameter remain open in work package 10.
- The dense solves cost `O(N^3)`; the record length is capped by the
  `max_samples` of the existing routine (default 400). The Wiener filter
  uses the radix-2 transform for powers of two and the direct `O(N^2)` sum
  otherwise.
- The first-order covariance understates the effect of a coefficient
  uncertainty that is large against the distance to singularity of the
  operator; the test uses a standard deviation of 0.02 on coefficients of 0.4 to 1.

## Verification evidence

`tests/test_measurement_deconvolution_regularized.py` (17 tests, about 15 s).
No roadmap fixture prints values for these methods, so no `FX-` identifier
is used; the oracles are exact arithmetic, a dense Bayesian posterior,
central differences and seeded Monte Carlo.

- Closed form, `N = 3`, `h = (1, 1/2, 1/4)`, `sigma = 1/2`, `lambda = 7/10`
  (exact rational Gauss-Jordan): estimate to a relative 2.2e-16, covariance
  and resolution matrix to 6.7e-16 (required 1e-12); bias
  (-0.125275, 0.204150, -0.281297), total variance 0.635027, squared bias
  0.136499, mean squared error 0.771526.
- Simulation, `N = 6`, `sigma = 0.3`, `lambda = 1.2`, 2500 seeded draws:
  largest mean deviation 1.34 MCSE, largest variance deviation 1.05 MCSE,
  simulated squared error 0.67354 against 0.67414.
- Parameter choice, first-order smoothing operator `0.1 * 0.9^k`, `N = 20`,
  `sigma = 0.2`: generalized cross-validation `lambda = 0.321214` with the
  independently computed function value 0.0366061 against a grid minimum
  0.0366068; discrepancy principle residual norm 4.47214 = sqrt(20) to 1e-6
  (`lambda = 2.25224`). At `sigma = 0.05` the cross-validation minimum lies
  below the grid and the flag `gcv_minimum_at_grid_boundary` is returned.
- Wiener, white priors (`h = (1, 0.7, 0.3)`, `sigma_x = 1.7`, `sigma = 0.4`):
  equal to the Tikhonov estimate to 8.9e-16 at `N = 8` and 1.8e-15 at
  `N = 12` (required 1e-10); sampling and posterior variances equal the
  diagonals of `G S G'` and of the inverse normal matrix to 1e-10. Coloured
  spectra, `N = 10`: equal to the dense posterior-mean route to 1e-10,
  variances and bias to 1e-12. 3000 seeded prior draws: mean squared error
  2.3477 against 2.3743 (-0.92 MCSE).
- Uncertain operator, `h = (1, 0.7, 0.4)`, `N = 8`, `sigma = 0.05`,
  `lambda = 0.4`: the Jacobian equals central differences (step 1e-6) to a
  relative 3.9e-10 (required 1e-7); with a correlated noise covariance and a
  first-difference penalty to the required 1e-6; `U = 0` gives the noise
  covariance exactly; 6000 seeded draws with `U = 0.02^2 (1 | 0.5)`: variances
  of the eight components within 1.68 MCSE (largest) of `G S G' + J U J'`, the
  24 cross-covariances within 1.65 standard errors of `J U`, operator part
  11.4 % of the total variance.
