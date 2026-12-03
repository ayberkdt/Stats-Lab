# ADR-0327: Least-squares design of an FIR deconvolution filter with the uncertainty of the sensor parameters

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0173 gave the exact output covariance of an FIR filter with uncertain taps
and a Tikhonov deconvolution of a known operator on a record. What was missing
is the other route to the same end: a digital filter, designed once from the
frequency response of a sensor, that is applied to any record and whose taps
carry the uncertainty of the sensor parameters. The reference
`REF-EICHSTAEDT-2010` is in the references but its filter-design equations were
not read, so nothing here is attributed to it and its own procedure stays not
started.

No source was read for this change. The least-squares fit of a real filter to a
complex target, the derivative of its solution with respect to the sensor
parameters, the logarithmic derivatives of the response of a rational and of a
second-order sensor and the error budget are derived here and are checked by
independent routes. The Butterworth magnitude used as the low-pass is classical
and was not read.

## Decision

1. **A new module `measurement.deconvolution_filter_design` (layer 5)**, standard
   library only, importing `measurement.dynamic_calibration` and
   `measurement.spectral` without changing them:
   - `design_deconvolution_filter` and `DeconvolutionFilterDesign`: the real taps
     `g_0 .. g_N` minimizing `sum q_i |G(w_i) - D(w_i)|^2` with the target
     `D = L e^{-j w d} / H`, from the normal equations
     `M g = r`; the weighted residual is computed directly and the minimum is read
     off the normal equations, and both are stored [EQ-MEAS-SIG-160];
   - `frequency_grid` (midpoints of `(0, pi)`) and `butterworth_lowpass`;
   - `rational_sensor_response` and `second_order_sensor_response` with the
     logarithmic derivatives of the response with respect to the parameters
     `(b_0 .., a_1 ..)` and `(omega_n, zeta, gain)`, and
     `filter_coefficient_uncertainty` with the Jacobian `M^-1 dr / d theta` and
     the covariance `J S J'` of the taps [EQ-MEAS-SIG-161];
   - `aligned_reference` and `input_error_budget`: the estimated input of a
     record through the existing `fir_filter_covariance`, with the mean squared
     error split into the bias, the data-noise part and the coefficient part
     [EQ-MEAS-SIG-162];
   - the noise gain `sum g^2` and the relative residual of the design as the
     diagnostics of an ill-posed inverse [EQ-MEAS-SIG-163].
2. **The inverse is a delayed, low-passed target and the fit is on a grid.** The
   delay `d` (samples, possibly fractional) and the real low-pass `L` are part of
   the target; the sensor can be given as numerator and denominator
   coefficients, as a second-order sensor at a sampling rate (the continuous
   response at `W = w f_s`, so the input is taken band-limited) or as a sampled
   response. The fit is the best one on the grid only; nothing is claimed
   between grid points.
3. **One rule decides a singular normal matrix everywhere.** A Cholesky pivot
   whose square does not exceed `1e-12` times the diagonal entry of the matrix
   raises `ValueError`, in the design and in the propagation alike. A separate
   rule refuses a target: a sensor response whose modulus at a grid point where
   the low-pass is not zero is at most `1e-9` times its largest modulus, and a
   rational numerator that vanishes at a grid frequency in the same sense.
4. **The covariance of the taps is first order.** `M` and the weights do not
   depend on the sensor, so only the right-hand side does, and
   `dD / d theta = -D dlnH / d theta`. Nothing bounds the linearization error and
   the parameter errors are taken independent of the data errors.
5. **The error budget is that of the expected estimate.** It filters the record
   supplied (the noise-free record for a budget) in valid mode, so the bias is
   `estimate - reference` of that record, the data-noise part is the diagonal of
   `G S G'` and the coefficient part that of `J S_g J'` with `J` taken at the
   same record; the three squared root-mean-square parts add up to the squared
   root-mean-square error.

## Consequences

- The design is an ordinary weighted least-squares fit and does not constrain the
  response between grid points; a grid much coarser than the filter leaves the
  taps ill-determined and is refused only when the normal matrix is singular to
  the rule above.
- A sensor with a zero near the unit circle is not refused. Without a low-pass a
  filter of fixed order cannot follow the sharp peak of the target (relative
  residual 0.0596, 0.760 and 0.891 for zero radii 0.9, 0.99 and 0.999 in the
  case below) and with a low-pass that is small there the residual stays near
  0.0015 to 0.0018, at the price of a bias outside the passband. The noise gain
  is reported but is not monotone in the zero radius for a fixed order.
- The coefficient covariance is exact only as the parameter covariance tends to
  zero. The tests compare it with seeded redesigns at small parameter
  uncertainties (0.1 % to 1 %); they do not examine larger ones.
- The second-order sensor is read at its continuous response, so the sampled
  output of a record is only as good as the band-limitation of the input.
- The Eichstaedt filter-design procedure is not implemented; no docstring in the
  repository stated that it was provided.
- The cost is `O(G N)` for the right-hand side per design and `O(N^3)` for the
  factorization, and `O(M^3)` for the covariance of a record of `M` samples
  through the existing routine; the pure-Python code makes no performance claim.
  The tests take about 11 s after the package import (the sum of the test durations reported by pytest).

## Verification evidence

`tests/test_deconvolution_filter_design.py` (no roadmap fixture; oracles
recomputed in the tests; 24 tests, all passing on Python 3.12 and 3.11):

- Exact inverse: for `1 / (1 - 0.6 z^-1 + 0.25 z^-2)` on 64 midpoints the order-6
  design at delay 0 gives `(1, -0.6, 0.25, 0, 0, 0, 0)` within 5.8e-17 (weighted
  residual 1.0e-30), and the order-8 design at delay 3 the same taps shifted by
  three within 8.3e-17 (8.0e-30); order 1 leaves a relative residual 0.0439. The
  coefficient route and an independent polynomial evaluation give the same
  response within 1e-14.
- Normal equations: for 30 random frequencies with random weights, order 7,
  delay 2.5 and a Butterworth low-pass (cutoff 1.5, exponent 3) the taps equal an
  exact rational solve of the real stacked normal equations within 4.2e-17 (the
  largest tap is 0.506); the weighted residual 0.475827 equals the direct sum and
  the minimum `sum q |D|^2 - r' g` within 3.0e-16 of the target energy 10.4704; a
  move of one tap by 1e-3 raises the residual by `e^2 M_kk` within a relative
  4.5e-12 for every tap and both signs.
- Second-order sensor (100 Hz, damping 0.25, gain 1.5, 1000 Hz sampling, 100
  midpoints, order 24, delay 12, Butterworth exponent 4 with cutoff 130 Hz): the
  noise gain is 0.111742 and the relative residual 3.602e-05. For sinusoids of
  15, 45 and 90 Hz and white noise of standard deviation 0.01 on 100 samples
  the budget gives `rms_bias = 0.00538478`, `rms_noise = 0.00334278` (equal to
  `0.01 sqrt(sum g^2)` at every output within 1e-12 relative), `rms_error =
  0.00633798`; adding a 200 Hz sinusoid of amplitude 0.4, which the low-pass
  removes, gives `rms_bias = 0.234774`. The time-domain bias equals
  `Im[a e^{j(wn+p)} (G H - e^{-j w d})]` within 6.7e-15. 500 seeded noise records
  give a mean squared error within 0.9 Monte Carlo standard errors of
  `rms_error^2 = 4.017e-5`; a noise variance 1.5 times larger would be 24
  standard errors away.
- Coefficient uncertainty: the logarithmic derivatives equal central differences
  of `ln H` within 1e-7 and the Jacobian equals central differences of the
  redesign within 1e-6 of its largest entry. For a rational sensor with
  parameters `(0.8, 0.3, -0.5, 0.2)` and standard deviations 1e-3 (correlation 0.6
  in each pair), 700 seeded redesigns of an 11-tap filter give a sample
  covariance whose 121 entries lie within 1.91 Monte Carlo standard errors of the
  linearized one (root mean square 1.09); a covariance without the two
  denominator parameters is outside the same 4-standard-error window on 9 of the
  11 variances. For the second-order sensor with relative standard deviations
  0.2 %, 0.5 % and 0.3 %, 300 redesigns of a 21-tap filter give 441 entries
  within 0.80 standard errors (root mean square 0.45). With relative standard
  deviations 0.5 %, 1 % and 0.5 % the budget has `rms_coefficient = 0.00587755`
  against `rms_noise = 0.00334278` and `rms_error = 0.00864382`; 150 seeded
  redesigns applied to noisy records give a mean squared error within 0.7
  standard errors of `rms_error^2`, and 10.7 standard errors from it without the
  coefficient part. The coefficient variance of every output equals the explicit
  double sum over the taps within a relative 1e-10.
- Ill-posed inverse: for `B / (1 - 0.3 z^-1)` with a zero pair at angle 2.2 and
  radius 0.5, 0.9, 0.99 and 0.999 (120 midpoints, order 24, delay 12) the
  relative residual without a low-pass is 8.5e-9, 0.0596, 0.760 and 0.891 and the
  largest target modulus 2.05, 7.81, 47.8 and 61.1; with a Butterworth cutoff of
  0.8 (exponent 8) the residual is between 0.0015 and 0.0018 and the largest
  target modulus at most 0.47. The noise gain is 1.88, 5.99, 11.3 and 7.26
  without and 0.048, 0.0205, 0.0171 and 0.0168 with the low-pass. A zero on a
  grid frequency is refused (coefficient route and sampled route), accepted where
  the low-pass is zero, and a grid of three points for 11 taps or of one repeated
  frequency is refused as singular.
