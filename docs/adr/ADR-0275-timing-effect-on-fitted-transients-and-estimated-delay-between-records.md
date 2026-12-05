# ADR-0275: Timing effect on fitted transients and the estimated delay between two records

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.dynamics.timing_uncertainty` gives the bias and covariance of the samples
of a signal whose time base carries a delay or jitter, and
`measurement.dynamics.timing_calibration` carries them through a sine fit to a
first-order calibration at steady state. Two questions remained: what a
timing error does to the parameters fitted from a sampled *transient* (the
step response of a first- or second-order system), and how a delay between a
reference record and a delayed noisy copy is estimated, with its uncertainty
and its effect on a fitted gain. The existing module states that nothing in it
estimates the delay.

No source was read for this change. The step responses are the classical
closed forms, the cross-correlation method of delay estimation is classical
and not read, and every other formula is derived here. Each is checked by
independent routes in the tests.

## Decision

1. **A new module `measurement.dynamics.timing_transient`** (layer 5, standard library
   only) that imports `measurement.signal.signal` and the foundations without
   changing any existing module.
   - `step_response`, `step_response_sensitivities`, `fit_step_response`: the
     first-order response `u g (1 - exp(-t / tau))` and the underdamped
     second-order response with the Jacobian in the parameters and the first
     two time derivatives, and a Gauss-Newton fit with step halving
     [EQ-MEAS-SIG-110];
   - `step_timing_effect`, `StepTimingEffect`: the covariance `L C L'` of the
     fitted parameters for a delay common to all samples and independent
     jitter, and the order-two bias that adds the mean of the second-order
     sample effect, the curvature of the model and the movement of the
     Jacobian [EQ-MEAS-SIG-111];
   - `estimate_delay`, `DelayEstimate`, `band_limited_correlation`: the
     delay that maximizes the band-limited cross-correlation (a grid start
     and Newton iteration on its derivative), the gain and the residual
     noise level [EQ-MEAS-SIG-112];
   - the Fisher and curvature standard uncertainties of the delay
     [EQ-MEAS-SIG-113];
   - `fitted_gain`, `delay_gain_effect`, `DelayGainEffect`: the gain at a
     given delay, its first-order variance, the order-two bias when the delay
     is estimated from the same copy and the loss factor of a delay with an
     independent Gaussian error [EQ-MEAS-SIG-114].
2. **The covariance is first order only.** The terms of order `s^4` are not
   derived; the bias is the order-two correction. Measurement noise is not
   part of the timing effect and adds `sigma^2 I` to the sample covariance.
3. **The delay estimate assumes a periodic band-limited reference** (a whole
   number of cycles, no content at the Nyquist bin, no noise in the
   reference), white noise and a positive gain. The delay is defined modulo
   the record length and a single dominant maximum is assumed.
4. **Only the underdamped second-order response is supported**
   (`0 < zeta < 1`); the step starts at `t = 0` and the sampling times must
   lie well after it.
5. **No change to existing modules.**

## Consequences

- A timing error of a few milliseconds is not negligible for a transient with
  a time constant of 50 ms: with `g = 2`, `tau = 0.05`, `u = 1.5`, 30 samples
  at 10 ms and `s_d = s_j = 3 ms` the standard deviations are 0.0126 for `g`
  (0.63 %) and 0.0040 for `tau` (8 %).
- For the second-order response the bias of the damping ratio is larger than
  its standard error over a few hundred records (7.2 standard errors in the
  seeded check), so the order-two bias should be reported with it.
- The delay does not enter the first-order variance of the gain, only the
  order-two bias `sigma^2 / (2 a sum x^2)`; a delay from independent data
  lowers the gain by `(sum x'^2 / sum x^2) s^2 / 2` of its value.
- Overdamped and critically damped responses, a noisy reference (an
  errors-in-variables delay), unknown periodicity (a non-periodic record with
  windowing and interpolation) and colored noise in the copy are not
  provided.

## Verification evidence

`tests/test_timing_transient.py` (no roadmap fixture; oracles recomputed in
the tests; 20 tests, about 17 s):

- Responses: the second-order response equals an independent fourth-order
  Runge-Kutta integration of the differential equation to `4.9e-12`; the
  Jacobian and the time derivatives equal central differences within the
  asserted `2e-7` and `1e-6`; a noiseless record is fitted back from a start
  10 % off to relative `0` (first order, 5 iterations) and `1.9e-16` (second
  order, 6 iterations).
- Covariance: for a delay the first-order covariance equals `s^2 (L f')(L f')'`
  with `L` from an independently coded 2x2 inverse to `1e-10`; for a delay
  with jitter `L diag(f')` equals the dense central-difference Jacobian of the
  refit of exactly shifted samples to a relative `5.5e-6` (first order) and
  `1.1e-6` (second order) and the covariance built from it agrees to `3.3e-7`
  and `1.2e-7`.
- Bias: the order-two bias equals half the dense second differences of the
  refit in the sampling errors to a relative `1.1e-4`, `9.8e-5` (first order)
  and `7.1e-6`, `1.6e-4`, `5.0e-5` (second order); for a delay alone it
  equals `E theta_hat(d) - theta` by 15-point Gauss-Hermite quadrature up to a
  relative `0.41 %`, `0.32 %` (first order) and `2.5 %`, `0.65 %`, `1.2 %`
  (second order) at `s = 2 ms`, and the difference falls by `16.05`, `16.05`
  (first order) and `15.43`, `14.84`, `15.43` (second order) when `s` is
  halved; order one has zero bias and no timing error gives no effect.
- Simulation: 400 first-order and 250 second-order seeded records
  (`s_d = s_j = 3 ms`) have every variance within `2.4` standard errors of the
  first-order value (the largest, for `zeta`, is 1.28 times it) and every mean
  within `1.6` standard errors of `theta + bias`; the unbiased value is rejected
  for `zeta` at `7.2` standard errors.
- Delay: for `N = 64`, `dt = 10 ms`, harmonics 3, 7 and 12 and gain 1.7, exact
  copies delayed by 0.0137, -0.2, 0.31, -0.3, 0, 0.0049 and 0.4 s are
  recovered to `5.6e-17` s (modulo the record) and the gain to `1.6e-15` in one
  to three iterations; a copy from the exact Fourier shift gives the same
  delay to `1.7e-18`; the correlation at the integer lags equals the
  brute-force circular sum to `5.0e-14` absolute; its derivatives equal
  central differences to `1.1e-9` and `1.0e-9`.
- Uncertainty: `sum x'^2 = 122136` equals the energy of the spectral
  derivative to `3.3e-16` and `sum x x'` is `2.8e-15` of `sum x^2`; the Fisher
  and curvature standard uncertainties (`4.2079e-4 s` for `sigma = 0.25`)
  agree to `2.5e-16` without noise; 260 seeded noisy copies give a delay mean
  `-1.98` standard errors from the truth, a variance `0.916` times the Fisher
  value (`-1.06` standard errors) and coverage `0.946` and `0.950` of the
  `+-1.96 u` interval (Monte Carlo standard error `0.0135`).
- Gain: the gain at delay errors of 1, -4 and 20 ms equals the brute-force sum
  over exact Fourier shifts to `4.4e-16`; the loss factor equals 25-point
  Gauss-Hermite quadrature to `1.1e-16`, and its difference from the
  first-order form falls by `15.67` when `s` is halved; in the 260 copies the
  gain at the estimated minus the gain at the true delay has the mean
  `3.66e-4` against the joint bias `3.96e-4` (`-0.92` standard errors,
  `11.3` standard errors above zero) and the gain variance is `0.843` times
  `sigma^2 / sum x^2` (`-2.27` standard errors).
