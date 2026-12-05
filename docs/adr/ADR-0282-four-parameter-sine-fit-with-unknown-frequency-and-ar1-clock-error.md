# ADR-0282: Four-parameter sine fit with an unknown frequency and an AR(1) clock error

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.dynamics.timing_calibration` fits sines of known frequencies by linear
least squares and carries a white or common timing error through the fit.
Two cases were open: a record whose frequency is not known exactly (the
four-parameter fit, with its covariance and the price of not knowing the
frequency), and a clock error that is neither independent from sample to
sample nor one delay shared by all samples but an autocorrelated sequence of
instants. The documentation of the timing modules lists an unknown frequency
and a coloured clock error among the cases not covered.

No source was read for this change. Least squares in four parameters is a
classical method that was not read. The Gauss-Newton iteration, its start
from the three-parameter fit, the Fisher covariance and the first-order
covariance of the fit under an AR(1) error of the instants are derived here
and checked in the tests by independent routes.

## Decision

1. **A new module `measurement.dynamics.sine_fit_frequency`** (layer 5, standard
   library only) that imports `measurement.dynamics.timing_calibration` and the
   foundations without changing any existing module.
   - `fit_sine_unknown_frequency`, `FourParameterFit`,
     `sine_fit_frequency_jacobian`: the fit of `c + p sin(w t) + q cos(w t)`
     by Gauss-Newton with step halving, started from the linear fit at a
     first guess of `w`, with the covariance from the residual variance
     [EQ-MEAS-SIG-120];
   - `sine_fit_frequency_covariance`, `FourParameterUncertainty`: Fisher
     information and covariance `s^2 (J' J)^-1` at given parameters, the
     known-frequency covariance, the inflation caused by the unknown
     frequency and the covariance of `(R, phi, w)` [EQ-MEAS-SIG-121];
   - `ar1_covariance`, `sine_fit_ar1_clock_effect`, `ClockErrorEffect`: the
     covariance `L D C D L'` of the three- or four-parameter fit when the
     instants carry a stationary AR(1) error, plus independent white noise
     [EQ-MEAS-SIG-122];
   - the exact limits of a constant delay and of a linear drift of the
     instants [EQ-MEAS-SIG-123].
2. **The clock-error covariance is first order only.** The bias of order
   `s_d^2` and the terms of order `s_d^4` are not derived. The AR(1) sequence
   is at its stationary start and its index is the sample number.
3. **The first guess of the frequency must be in the basin.** The iteration
   does not search for a frequency; a guess a good fraction of the resolution
   `2 pi / (N dt)` away can converge to another local minimum. The result
   reports `converged`.
4. **No change to existing modules.**

## Consequences

- Not knowing the frequency costs precision in every parameter: for 40
  samples at 10 ms and 3.3 cycles the variances of the offset, sine and cosine
  terms grow by 1.0137, 1.4860 and 3.5349 against the known-frequency fit.
- An autocorrelated clock error is not mimicked by white jitter of the same
  marginal standard deviation: for `s_d = 1 ms` the phase standard deviation
  of the four-parameter fit is 0.0200, 0.0290 and 0.0509 at `rho` = 0, 0.5
  and 0.9, while the relative frequency error rises from 0.00174 to 0.00405.
- A constant delay never changes the fitted frequency and a linear drift of
  the instants is absorbed exactly by the four-parameter fit as a frequency
  change, so a frequency fitted from a record with a drifting clock estimates
  the clock's rate as well as the signal's.
- Several sines, a fit without an offset, a search for the frequency
  (periodogram start), the second-order bias and a non-stationary start of
  the AR(1) error are not provided.

## Verification evidence

`tests/test_sine_fit_frequency.py` (no roadmap fixture; oracles recomputed in
the tests; 17 tests, about 13 s):

- Fit: a noise-free record is recovered from starts 3 % and 8 % off in 5 and
  6 iterations, frequency exact to a relative 0, residual sum of squares
  `2.8e-31` and `1.7e-31`; a start at the true frequency takes one iteration;
  irregular instants are recovered to `1e-12`; for noisy records the
  coefficients equal the linear fit at the fitted frequency to `1e-10`.
- Jacobian and covariance: the analytic Jacobian equals central differences
  to a relative `1.1e-10`; the covariance equals an independently coded
  Gauss-Jordan inverse of the finite-difference information to `9.0e-11`;
  the leading block equals the Schur complement identity and the
  known-frequency block equals `s^2 (X' X)^-1`; the covariance of
  `(R, phi, w)` equals a numerical delta method; 800 seeded noisy records
  give variance ratios within `4 sqrt(2 / 799)` of one for all four
  parameters, means within 4 standard errors, coverage of `w` within 4
  Monte Carlo standard errors of 0.95 and a mean residual variance within
  its Monte Carlo error.
- Clock error: at `rho = 0` and `rho = 1` the known-frequency covariance and
  the polar covariance equal `sine_fit_timing_effect` (independent and
  common) to `5.3e-16`; the map `L D` equals the dense central-difference
  Jacobian of the fit of exactly shifted samples to `4.7e-10` (known
  frequency) and `4.7e-7` (unknown frequency); a constant delay moves only
  the phase (variance `w^2 s_d^2`, other entries below `1e-12` of it) and the
  exact fit of a delayed record gives phase `w d` to `9.6e-16`; a drift gives
  `w (1 + r)` to a relative 0; 1200 seeded AR(1) records (`rho = 0.8`) give
  variances of both fits within `4 sqrt(2 / 1199)` of the prediction and a
  correlation within `4 / sqrt(1200)`.
