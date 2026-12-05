# ADR-0173: Dynamic calibration, filter covariance and deconvolution

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 10 of the measurement roadmap has the second-order sensor
(`measurement.signal.spectral`), the exact first-order discretization
(`measurement.signal.signal`) and the uncertainty of a mean of an autocorrelated
record, but three items were not started: the propagation of a full input
covariance through a digital filter (with uncertain coefficients), the
calibration of a second-order sensor from a dynamic record, and the
reconstruction of the input of a known sensor from its sampled output with the
regularization bias kept apart from the sampling covariance. The inverse
package already has Tikhonov regularization with the discrepancy principle and
generalized cross-validation, and the optimization package has
Levenberg-Marquardt; measurement (layer 5) may import both.

The sources named in the work-package text (Elster and Link 2008, Link and
Elster 2009, Eichstaedt et al. 2010) were not read beyond the abstracts in the
roadmap ledger; the formulas of the code are derived here and checked against
independent forms.

## Decision

1. **New module `measurement.dynamics.dynamic_calibration` (layer 5)**, standard
   library only:
   - `fir_filter_covariance` and `iir_filter_covariance`: the output of a
     causal filter with zero boundary and its exact covariance
     `H S_x H'` for a full signal covariance, plus `J S_theta J'` for
     uncertain coefficients to first order (independent of the signal) and
     `Phi P_0 Phi'` for an uncertain initial state. The IIR filter has a
     monic denominator of order one or two and is evaluated as the
     state-space recursion in transposed direct form; each state carries its
     row of dependence on the whole input, which gives `H` without the
     impulse response, and forward-mode differentiation of the recursion
     gives the coefficient Jacobian. Poles and a `stable` flag are returned;
     an unstable filter is never changed. A `max_samples` guard bounds the
     `O(N^2)` memory [EQ-MEAS-SIG-021], [EQ-MEAS-SIG-022];
   - `calibrate_second_order_step` and `calibrate_second_order_frequency`:
     Levenberg-Marquardt over `(ln omega_n, ln zeta, K)` so that positivity is
     kept, whitened by a known `sigma`, a known covariance or (step fit) an
     estimated variance, with the Gauss-Newton covariance mapped back to
     `(omega_n, zeta, K)`; the frequency fit wraps the phase residual and
     weights gain and phase by their own standard deviations
     [EQ-MEAS-SIG-023];
   - `tikhonov_deconvolution`: the estimate by the stacked QR of
     `inverse.linear.regularization.tikhonov` in whitened units, the parameter by the
     discrepancy principle (`tau sqrt(m)`) or generalized cross-validation of
     the same package, and three separately reported quantities: the sampling
     covariance `G S G'`, the resolution matrix `R = G H` with `bias_at`
     (known reference) and the plug-in `bias_estimate`, and the diagnostics
     `trace R`, residual norm and flags. `first_order_exact_inverse` is the
     closed-form reference, the difference equation of the first-order sensor
     [EQ-MEAS-SIG-024], [EQ-MEAS-SIG-025].
2. **Sample indexing.** The sampled output of a held-input sensor is taken at
   the end of the interval, so `y_n` contains `x_n` and the operator is square
   with a non-zero diagonal. The one-sample delay form of
   `FirstOrderSensor.run` (`z_(k+1)` from `x_k`) is the same sequence shifted
   by one and is not invertible on its last sample; the docstrings state the
   convention.
3. **Covariance of the coefficients is first order.** The signal-by-coefficient
   product terms are omitted; the tests compare against joint simulations at
   small coefficient uncertainty only, and the docstrings name the
   approximation.

## Consequences

- Not started: uncertain reference level, timing and delay in the dynamic
  calibration, sine-sweep fitting with amplitude and phase correlated, ARX,
  ARMAX and output-error identification, the deconvolution-filter design of
  Eichstaedt et al., Wiener and total-variation reconstruction, an uncertain
  `H` in the deconvolution, effective-bandwidth and resolution-width reports,
  interval coverage studies over independent trials, third- and higher-order
  IIR filters, cross-covariance between signal and coefficients, and the
  `DynamicMeasurementStudy` object.
- The filter matrix and the gain matrix are dense: `O(N^2)` memory and
  `O(N^3)` work for the deconvolution covariance, so records of a few hundred
  samples are the intended size (`max_samples` 2000 for the filters and 400
  for the deconvolution). No performance claim is made.
- The discrepancy principle oversmooths a well-conditioned problem: for the
  first-order sensor at `sigma = 0.01` it lowers the total variance but not
  the expected squared error (the test records the trade). The gain from
  regularization appears where the operator is ill conditioned (the
  underdamped second-order sensor).
- The Gauss-Newton covariance of the calibration is valid near the solution;
  a poor start can end in a local minimum and `converged` must be read.
  Phase is wrapped, not unwrapped, so data with a lag beyond `pi` need an
  external unwrapping.
- `bias_estimate` uses the estimate in place of the unknown input and
  understates the bias; `bias_at` with a reference is the honest form for a
  design study.

## Verification evidence

`tests/test_measurement_dynamic_calibration.py` (27 tests):

- FX-10-ZOH-FIRST-ORDER: `a = 0.8187307531` and the unit-step output after
  ten samples 0.8646647168 equal the stored values within half a unit of the
  last digit and equal `1 - exp(-2)` to 1e-12; the IIR white-noise variance
  `sigma^2 b^2 sum a^(2k)` agrees to 1e-12; the unregularized deconvolution
  equals the difference equation `x_n = (y_n - a y_(n-1)) / b` to 1e-9, its
  variances `sigma^2 (1 + a^2) / b^2` to 1e-8.
- FX-10-TN1900-E20: the generalized-least-squares taps from the ARMA(1,2)
  covariance (phi 0.8574, theta -0.5114 and 0.3369, profiled sigma 0.0017450)
  applied by `fir_filter_covariance` give mean 50.10535 (stored 50.10535),
  `u = 0.00095274` (stored 0.000953), naive 0.00028988 (stored 0.00029) and
  ratio 3.2866 (stored 3.29), each within half a unit of the stored digit.
- FIR covariance against the explicit triple sum and the tap-Jacobian term to
  1e-12; joint Monte Carlo of signal and taps within four MCSE (4000 draws).
- IIR second-order covariance against the impulse-response matrix to 1e-11,
  Jacobian against central differences to 1e-7, initial-state covariance
  against `Phi` from unit states to 1e-12, an unstable pole 1.2 flagged and
  not altered, joint Monte Carlo of an uncertain first-order filter within
  four MCSE.
- Dynamic calibration: noise-free step (omega_n = 31.4159, zeta = 0.35,
  K = 2) and frequency data recovered to 1e-8; covariance against an
  independent finite-difference Jacobian to 1e-5 (u = 0.073319, 0.0021678,
  0.0019272); one seeded record at -1.39, -0.46, 0.68 standard errors; 100
  refits reproduce the variances within four MCSE; estimated sigma within the
  chi-square band; `2 pi` phase offsets leave the fit unchanged.
- Deconvolution: noise-free `x_hat - x = (R - I) x` to 1e-9 at lambda = 3;
  500 draws reproduce `G S G'` and `R x` within four MCSE; the discrepancy
  principle gives lambda = 9.318, residual norm 4.898979 = sqrt(24) to 1e-6,
  `trace R = 17.525`, largest standard uncertainty 0.04722 against 0.07130;
  the underdamped second-order sensor is reconstructed with a smaller squared
  error than the unregularized inverse; pure noise is refused.
