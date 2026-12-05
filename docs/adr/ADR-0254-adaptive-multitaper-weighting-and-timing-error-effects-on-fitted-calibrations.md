# ADR-0254: Adaptive multitaper weighting and the effect of a timing error on a fitted calibration

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.signal.multitaper` gives the Slepian tapers and a multitaper density
whose weights are fixed (equal or proportional to the concentration
eigenvalue). The higher tapers leak, so at a frequency far below the level of
the rest of the record their eigenspectra are biased upward; the adaptive
weighting that lets the weights follow the local level was not available.
`measurement.dynamics.timing_uncertainty` gives the bias and covariance of the samples
of a signal whose time base carries a delay or jitter, but not what that does
to the parameters fitted from the records: the amplitude and phase of a sine
fit and the gain, phase, static gain and time constant of a first-order
system calibrated from an input and an output record.

No source was read for this change. The adaptive weights are the classical
form of Thomson (1982), of which only the abstract was consulted, and are
stated here as classical and not read; every other formula is derived here.
Each is checked by independent routes in the tests.

## Decision

1. **A new module `measurement.signal.spectral_adaptive`** (layer 5, standard library
   only). It changes no existing module.
   - `adaptive_weight_squares`, `adaptive_combine`: the squared weights
     `d_k^2 = lambda_k S^2 / (lambda_k S + (1 - lambda_k) sigma^2)^2` and the
     fixed point `S = sum d_k^2 y_k / sum d_k^2` of one frequency, with the
     effective degrees of freedom `2 (sum d^2)^2 / sum d^4` [EQ-MEAS-SIG-090],
     [EQ-MEAS-SIG-091];
   - `adaptive_multitaper_psd`: the one-sided density of a record from the
     tapered eigenspectra of the existing module, with the weights, the
     degrees of freedom and the iteration counts per bin;
   - `eigenspectrum_expectation`, `ar_autocovariance`, `ar_spectrum`: the
     exact expected eigenspectrum of a stationary process and the
     autocovariance and spectrum of an autoregression, which give the
     population value of the iteration without simulation [EQ-MEAS-SIG-092].
2. **A new module `measurement.dynamics.timing_calibration`** (layer 5, standard
   library only), built on `timing_uncertainty`.
   - `sine_fit`, `sine_fit_gain`, `sine_fit_timing_effect`: least-squares fit
     of sines with known frequencies, and the bias and covariance of the
     coefficients, amplitudes and phases caused by a delay or jitter, at order
     one (covariance) or two (bias with the curvature term of the delta
     method) [EQ-MEAS-SIG-093];
   - `first_order_response`, `first_order_parameters`,
     `fit_first_order_calibration`, `dynamic_calibration_timing_effect`: gain,
     phase and `(g, tau)` of `g / (1 + j omega tau)` from two fitted records,
     and the effect of independent timing errors of the output and the input
     record on them [EQ-MEAS-SIG-094].
3. **The adaptive weights use the process variance `sigma^2` as the broadband
   level.** By default it is the mean square of the detrended record; the
   caller may pass the known value.
4. **The order-two bias uses the first-order covariance in its curvature
   term**, so that the bias is consistent to order `s^2`; with the full
   order-two covariance the amplitude bias of an exact delay would not vanish
   (it was `-(omega s)^4 R / 2`, the neglected fourth-order term of the
   mean).
5. Exports: all public names are exported from `uncertis.measurement`.
   `docs/references.md` records that the adaptive weighting is now implemented
   from memory of the classical form.

## Consequences

- The adaptive estimate is a data-dependent weighted average and so is not
  unbiased; it removes much of the leakage bias at a spectral floor but not
  the resolution bias at a narrow peak (bin 8 of the sharp-peak process below
  is 79 % under the truth).
- The effective degrees of freedom are a label for smooth spectra: they treat
  the weights as fixed and the eigenspectra as independent, and at low bins of
  a steep spectrum the simulated variance is larger than `2 / nu`.
- The first-order covariance of the calibration parameters is a delta-method
  result. It fails when the phase approaches `-pi / 2` (tan is steep there);
  in pilot runs, not kept as tests, variances of `g` and `tau` at a phase near
  `-1.0 rad` were 1.1 to 2.7 times the first-order value for delays of 1 to
  2 ms. The records are modelled as steady-state sines of known frequency; a
  transient, an unknown frequency and an estimated delay are not covered.
- `spectral_ext`'s module docstring still says that Thomson's adaptive
  weighting is not implemented; that module was not edited here.
- Cost: `O(K)` per iteration per bin for the weights, `O(N^2 m)` for the
  dense sample covariance of the timing effect. No performance claim beyond
  the timings of the tests (about 19 s and 12 s for the two files).

## Verification evidence

`tests/test_spectral_adaptive.py` (15 tests) and
`tests/test_timing_calibration.py` (17 tests). FX-10-PSD-WHITE is the only
roadmap fixture used; the other oracles are named in the test modules.

- FX-10-PSD-WHITE: for white noise of `sigma = 0.3`, `fs = 100`, `N = 128`,
  `NW = 4` the expected eigenspectra equal 0.09 (`1.4e-17`), the weights equal
  the normalized eigenvalues exactly and the level `2 sigma^2 / fs` is 0.0018
  within half the last stored digit. Simulated white records (100 of 256
  samples) give a mean level 0.00179313 with standard error 1.69e-5 (z = -0.41).
- Fixed point and existing multitaper: eigenvalue-weighting the stored
  eigenspectra equals `slepian_multitaper_psd` with eigenvalue weights to
  `3.3e-16`; every bin satisfies the fixed-point equation recomputed with its
  own formula to `1e-10`; a plain iteration on a direct-sum transform equals
  the estimate to `1e-9`.
- AR spectra: Yule-Walker equals `stats.timeseries.arma_autocovariance` to
  `2.0e-16`, `1.5e-16` and `1.4e-14` for `(0.9)`, `(0.75, -0.5)` and
  `(1.8, -0.95)`; the AR spectrum integrates to `gamma(0)` to `4.8e-16`; the
  expected eigenspectrum equals the explicit double sum to `2.1e-16`.
- Leakage at a floor: for the AR(2) process `(1.8, -0.95)` the population
  estimate is 1.5 % and 1.0 % above the truth at bins 48 and 64 of 128 against
  52 % and 60 % for the eigenvalue-weighted average.
- Seeded simulation, 300 records per process (no detrending, known variance,
  bins 8, 16, 24, 32, 48, 60 of 128): means within 1.4 standard errors of the
  population fixed point for AR(1) with 0.9, AR(2) with `(0.75, -0.5)` and the
  sharp-peak AR(2); squared coefficients of variation at bins 24 to 60 within
  1.8 standard errors of `2 / nu`.
- Sine fit under a timing error (`N = 40`, whole cycles): gain matrix equals
  the closed form to `2.8e-17`; an exact shift moves the phase by `omega d` to
  `2.8e-15` and keeps the amplitude to `4.4e-16`; the delay covariance has phase
  block `s^2 omega_i omega_j` to `3.5e-18`; order-two amplitude and phase bias
  of a delay is `4.6e-18`; jitter covariance equals direct sums to `4.7e-16`;
  the order-two coefficient bias error falls by 15.97 per halving of `s`.
  3000 jittered records: amplitude variance within 1.2, phase variance within
  0.3, amplitude mean within 1.0 standard errors of the formulas.
- First-order calibration (`g = 2`, `tau = 0.01`): closed-form variances of
  `Phi`, `tau`, `g` and their covariances for output, input and both delays to
  `1e-14` (relative `1e-12` for `g`); exact shifting gives `Phi` to `1e-12` and
  a first-order `tau` error that falls by 3.86 per halving; the order-two bias
  of `g` and `tau` equals quadrature over the delay density to 0.17 % to 1.3 %
  with the difference falling by 4.00 to 4.03 per halving; 2500 seeded records
  in each of two configurations have means within 1.04 and variances within
  1.45 standard errors.
- Seed note: a pilot of the dynamic simulation with seed 11 and 2000 records
  gave one mean 4.2 standard errors from its prediction; with 12000 records
  on the same stream the difference was 1.4 standard errors. The committed
  seeds (12 and 13) were fixed after that pilot, so a check at four standard
  errors that they pass is weaker evidence than a seed fixed in advance.
