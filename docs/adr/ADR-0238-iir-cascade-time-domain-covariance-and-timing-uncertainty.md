# ADR-0238: Time-domain covariance of an uncertain IIR cascade and timing uncertainty in a dynamic calibration

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Work package 10 had the exact output covariance of an FIR filter and of a
first- or second-order IIR filter with uncertain coefficients
(`measurement.dynamics.dynamic_calibration`, ADR-0173) and, separately, the frequency
response of a cascade of second-order sections with first-order magnitude and
phase uncertainty (`measurement.dynamics.armax`, EQ-MEAS-SIG-054). Two parts stayed open:
the time-domain covariance of the output of a cascade of several sections
whose coefficients are uncertain, with the cross-covariance between the output
and the coefficients; and the effect of an uncertain time delay or of timing
jitter on the samples of a dynamic calibration (`measurement.signal.noise_models`
has only the first-order jitter variance and the phase-averaged mean-square
error of a sinusoid, EQ-MEAS-NOISE-004).

No source was read for this change. The state-space recursion of the section
is the one already in the repository (EQ-MEAS-SIG-022); every other formula is
derived here and checked by an independent route in the tests.

## Decision

1. **A new module `measurement.dynamics.iir_cascade_covariance` (layer 5)**, standard
   library only:
   - `cascade_sensitivity(sections, x)` returns the output and the Jacobian
     `J = d y / d theta` of the whole cascade in the coefficients of every
     section. Section `s` is run with the tangent recursion for its own
     coefficients and the derivatives with respect to all earlier
     coefficients are passed through its linear filter [EQ-MEAS-SIG-080];
   - `cascade_covariance(sections, x, U, signal_covariance=S_x)` returns
     `J U J'` (first order), the optional `H S_x H'` of an independent input
     covariance (computed by filtering the columns and rows of `S_x`, without
     forming `H`), the cross-covariance `Cov(y, theta) = J U` and the joint
     covariance of `(y, theta)` [EQ-MEAS-SIG-081]. The result is the frozen
     record `CascadeCovariance`.
2. **A new module `measurement.dynamics.timing_uncertainty` (layer 5)**:
   - `timing_error_moments` gives the bias, covariance and covariance with
     the error of `x(t + e)` from derivatives of `x`, at first order (the
     covariance `s^2 x' x'^T` of a common delay, its diagonal for independent
     jitter, zero bias) or at second order (bias `s^2 x'' / 2` and the `s^4`
     terms) [EQ-MEAS-SIG-082];
   - `sinusoid_timing_moments` gives the exact moments of a sum of sinusoids
     for a Gaussian error, in a form with `expm1` that does not cancel at small
     `s`, with `jitter_amplitude_factor` (`exp(-omega^2 s^2 / 2)`) and
     `delay_phase_uncertainty` (`omega s`) [EQ-MEAS-SIG-083];
   - `spectral_derivative` and `periodic_shift` differentiate and shift a
     periodic band-limited record exactly through its discrete Fourier
     transform and refuse content at the Nyquist bin [EQ-MEAS-SIG-084].
3. **Scope.** The statements are first order in the coefficient error; the
   signal and the coefficients are independent; the cascade starts from rest;
   nothing is stabilized. The timing error has mean zero; the delay is the
   error of an estimated or compensated delay and is not estimated here; a
   non-periodic record is not interpolated.

## Consequences

- The uncertainty of a filtered signal in a dynamic calibration can be
  stated for a high-order filter built from sections, in the time domain and
  jointly with its coefficients, so that a downstream fit can use the
  correlation between the output and the filter.
- The covariance of a cascade output is dense in `N` (`O(N^2)` memory,
  `max_samples` 2000 by default); the Jacobian costs `O(5 S^2 N)`.
- The second-order timing formulas are accurate for `omega s` well below one
  (the truncation error falls with `s^6` in the covariance); the exact
  sinusoid moments cover large `omega s`, where the first-order result
  overstates the variance.
- Not done: a timing error that is correlated but not common (a coloured
  clock error), a delay estimated from the data, the effect of timing error
  on a fitted second-order sensor, the covariance of the input signal
  correlated with the coefficients (a coefficient estimated from the same
  record), and first-order output covariance for sections of order above two
  in direct form.

## Verification evidence

`tests/test_measurement_iir_cascade_timing.py` (no roadmap fixture; the
oracles are named without the `FX-` prefix). The test file runs in about
11 s.

- Cascade of three sections (`b = (0.3, 0.5, 0.2)`, `a = (-0.9, 0.5)`;
  `b = (1, 0.4, -0.3)`, `a = (-0.5, 0.3)`; `b = (0.7, 0.2, 0)`, `a = (-0.4,
  0)`), seeded 40-sample record: the output equals an independent direct-form I
  recursion to `1.8e-15` (scale 4.68) and `cascade_filter` at 1e-12 (EQ-MEAS-SIG-080).
- The 15 columns of the Jacobian equal central differences of that recursion
  (step `1e-6`): largest difference `1.5e-9`, Jacobian scale 8.34.
- One section equals `iir_filter_covariance` (EQ-MEAS-SIG-022): coefficient
  part difference 0.0, input part (a correlated covariance of 25 samples)
  `2.96e-16` relative to the scale 0.117.
- Three sections: `H S_x H'` (18 samples) equals the dense product of the
  `filter_matrix` matrices to a relative `3.9e-16`; `J U J'`, `J U` and the
  joint covariance equal dense matrix products at 1e-12 and the joint matrix
  is symmetric with the block `U` and has a Cholesky factor after a ridge of
  `1e-10` of its scale.
- Zero uncertainty (`U` absent or zero): covariance, coefficient part and
  cross-covariance are exactly 0.0.
- Steady state at `fs / 8` against the response covariance of
  `cascade_frequency_response` (EQ-MEAS-SIG-054): the variance of the last 16
  samples of 300 equals `sin^2 var|H| + |H|^2 cos^2 var(arg H) + 2 |H| sin
  cos cov` to a relative `2.6e-14`, and the output equals `|H| sin(omega t +
  arg H)` to `1e-9` (the variance at the last sample is 0.0943, `|H| = 4.83`).
- Seeded Monte Carlo of the coefficients (standard uncertainties `1e-3 (1 +
  |theta_i|)`, correlation `0.4^|i-j|`, 8000 draws, seed 20261203): the
  variances of `y_5`, `y_20`, `y_39` are 0.974, 1.015 and 1.028 times the
  formula (z-values -1.69, 0.94, 1.71 with the standard error from the fourth
  moment) and the 15 cross-covariances with the coefficients lie within 3.54
  standard errors (the test allows 4). A longer run (24000 draws, seed 99)
  gives variance ratios 1.010, 0.992, 1.001 and cross-covariances within 2.14
  standard errors, so the 3.54 of the test seed is a chance deviation.
- Refusals: no section, a wrong shape, an asymmetric or negative-variance
  covariance, a record above `max_samples`, an empty record and a wrong
  signal covariance size; an unstable section is flagged and still computed.
- Exact sinusoid moments (EQ-MEAS-SIG-083): signal `(A, omega, phi) = (1, 2,
  0.3), (0.5, 5, -1.1), (0.8, 0.7, 2)` at four times, `s = 0.15`: mean effect,
  covariance with the error and common covariance equal trapezoid quadrature
  over the normal density (4801 nodes on `+-12 s`) to `1.4e-15`, `1.0e-16` and
  `1.6e-14` (covariance scale 0.168); the single-component variance equals
  the hand-expanded exact form and keeps its digits at `s = 1e-3`; the phase
  average of variance plus squared bias equals `sinusoid_jitter_mse`
  (0.476069) at 1e-12.
- Second- and first-order formulas against the exact moments (`s = 0.04`
  against `s = 0.02`): the errors fall by 3.98 (bias, order 1), 15.9 (bias,
  order 2), 16.1 (variance, order 1) and 63.1 (variance, order 2), and those
  of the common covariance matrix at order 2 by 63.1, each within 12 % of the
  expected 4, 16, 16, 64, 64; the hand-expanded series `s^2 cos^2 t + s^4 (1.5
  sin^2 t - 1)` of one unit sinusoid equals the order-2 variance to `1e-18`;
  a delay with the first-order covariance gives a fitted phase standard
  deviation `omega s` to a relative `1e-12`.
- Exact shifting (EQ-MEAS-SIG-084): a signal with 1, 3 and 7 cycles in 32
  and in 30 samples shifted by `0.37, -1.6, 5, 12.25` samples equals the
  analytic signal at the shifted times to `5.3e-15` and `3.7e-15`;
  spectral derivatives of orders 1 to 3 equal the analytic ones to a relative
  `2.1e-14` at worst; shifts compose; the exact shift differs from the
  second-order Taylor polynomial by at most `e^3 sum A omega^3 / 6` (0.0113
  against the bound 0.0125 at `e = 0.02`), the first-order error falling by
  4.14 and the second-order error by 8.14 on halving `e`; a record with
  content at the Nyquist bin is refused.
- Simulation with exact shifts: 3000 delays (`s = 0.01`, 16 samples): mean,
  covariance with the delay and nine covariances within 2.25 standard errors
  of the exact moments, and the derivative-based second-order covariance
  within `4.9e-7` of the exact one (0.2 % of its scale tolerated); 2000
  per-sample jitters (`s = 0.06`): mean, variance and covariance with the
  error within 1.82 standard errors; least-squares sine coefficients under
  jitter of `s = 0.25` samples (2000 draws) within 0.28 and 0.55 standard
  errors of the attenuated values, the unattenuated in-phase value being
  rejected at more than 4.

References: [REF-JCGM-100-2008], [REF-LINK-ELSTER-2009].
