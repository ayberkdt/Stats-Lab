# ADR-0290: A cubature filter and smoother on the degree-seven rule and an estimated reversion time of a sensor bias

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.estimation.cubature_seventh_degree` provides a fully symmetric rule that is
exact for every polynomial of total degree at most seven, but the additive-noise
cubature filter and Rauch-Tung-Striebel smoother of `measurement.estimation.cubature_smoother`
(third degree) and `measurement.estimation.cubature_fifth_degree` (fifth degree) had no
counterpart on it; "a filter and smoother on the degree-seven rule" was listed as
not started.

`measurement.estimation.bias_dynamics` fuses a fast sensor with a mean-reverting bias, but
the reversion time is an input. Its estimation from readings of a known reference
was listed as not started.

No source was read for this change. Both parts are derived here and checked by
independent routes in the tests. The Gaussian-filter recursion, the scalar Kalman
filter, forward-mode differentiation, maximum likelihood and Wald intervals are
classical and were not read for this change; the filter recursion is the one of
the course booklet already cited in the repository.

## Decision

1. **New module `measurement.estimation.cubature_seventh_filter` (layer 5)**, standard
   library only, using `measurement.estimation.cubature_seventh_degree`,
   `measurement.estimation.cubature_smoother` (its result types and validation) and
   `measurement.estimation.unscented_smoother` (moment helpers). It changes no existing
   module. The public names are exported from `uncertis.measurement`:
   - `cubature7_kalman_filter`: the moment-matching prediction and update with
     the points and weights of the degree-seven rule [EQ-MEAS-FUS-100];
   - `cubature7_rts_smoother`: the backward pass with the same rule
     [EQ-MEAS-FUS-101].
   The result types are those of the third-degree filter, so the three rules are
   interchangeable. The rule exists with real nodes in one to six dimensions;
   from six dimensions the pair weight is negative and a computed covariance
   that loses positive semidefiniteness is refused by the Cholesky factorization,
   as for the fifth-degree filter.
2. **New module `measurement.estimation.bias_reversion_estimate` (layer 5)**, standard
   library only, using `measurement.estimation.bias_dynamics` for the comparison model:
   - `reversion_log_likelihood`: the log density of readings minus a known
     reference when the bias is a stationary Ornstein-Uhlenbeck process, by the
     scalar Kalman recursion on an irregular time grid [EQ-MEAS-FUS-102];
   - `reversion_score`: the exact gradient with respect to
     `(mu, log tau, log sigma)` by forward-mode dual numbers [EQ-MEAS-FUS-103];
   - `fit_bias_reversion` and `ReversionFit`: BFGS from a grid start, the
     observed information as the Jacobian of the exact score, Wald intervals
     (level on the linear scale, reversion time, stationary standard deviation
     and diffusion rate on the log scale), and a held reversion time or level
     [EQ-MEAS-FUS-104];
   - `reversion_model`: the `MeanRevertingBiasModel` with the same likelihood;
   - `simulate_bias_readings`, `bias_reversion_study` and `ReversionStudy`:
     exact-transition simulation and the bias and coverage over seeded records.
3. **The parameters are the level, the reversion time and the stationary
   standard deviation** (not the diffusion rate of the fusion model): with the
   noise variance known and the start in the stationary law they are the
   quantities the data speak about, and the diffusion rate `2 sigma^2 / tau` is
   reported with its own interval. The noise variance is an input.
4. **The score is exact.** Every operation of the Kalman recursion carries a
   value and a three-component gradient; the tests compare the result with
   central differences of the plain log-likelihood and with a Nelder-Mead
   maximum of the dense likelihood.
5. **Flat likelihoods are reported, not repaired.** When the information is not
   positive definite the fit has `identified = False` and `nan` intervals; when
   it is positive definite but the data carry no information about `tau` the
   interval is wide (0 to infinity in the short-record test), which is the
   correct statement.

## Consequences

- On a linear model the degree-seven filter equals the Kalman filter, so it adds
  cost (4, 12, 32, 72, 100 and 244 points for one to six states against `2 n`
  for the third-degree rule) and no accuracy there. Its benefit is for maps whose
  products have degree up to seven; on the mildly nonlinear pendulum the three
  rules differ by 6.5e-4 in the smoothed means and the smoothing errors are
  0.07725 and 0.07737, so no gain is claimed for that model.
- The Wald interval of the reversion time is poor when the record is short
  against the reversion time; the profile likelihood interval is not provided.
  The interval of the stationary standard deviation covered 0.887 in 80 seeded
  records (nominal 0.95, standard error about 0.035).
- The noise variance is assumed known; estimating it together with `tau` and
  `sigma` needs a record long enough to separate the three, and is not provided.
  A trending bias, several sensors, an unknown reference and a non-stationary
  start are also not provided.
- Rules of degree nine or more and a free choice of the family parameter of the
  degree-seven rule are not provided.

## Verification evidence

`tests/test_measurement_cubature7_filter_reversion.py` (no roadmap fixture;
16 tests, about 20 s with the package import):

- Linear model, three states and two readings, 30 steps: the filter equals the
  linear Kalman filter to 4.4e-16 (means and covariances), the smoother and the
  gains equal the linear smoother to 1.0e-15, the third-degree smoother and the
  fifth-degree filter to 6.7e-16, and the log density of the readings (from the
  Kalman innovations) to 1e-12. Six states (negative pair weight), 8 steps:
  5.6e-16 and 4.4e-16.
- One state, cubic maps `0.7 x + 0.15 x^3` and `x + 0.2 x^3`: every filtered and
  smoothed moment and the log density equal the Gaussian filter with trapezoidal
  quadrature (step 0.005 on `[-10, 10]` standard deviations) to 2.7e-16; the
  third-degree smoother is off by 0.082.
- One state, `x + 0.6 sin x` and `exp(0.4 x)`: errors against the dense recursion
  9.5e-5 (smoothed mean), 3.7e-5 (smoothed variance) and 2.8e-4 (log density) for
  the degree-seven rule against 1.5e-2, 4.8e-3 and 1.8e-1 for degree three.
- Pendulum, 40 seeded runs of 30 steps: smoothing error 0.07725 (degree seven)
  against 0.07737 (degree three), coverage 0.958 and 0.958 of 2400 components.
- Bias likelihood: equal to the dense Gaussian log density to 9.0e-16 (12
  irregular times, three parameter sets) and to the log-likelihood of
  `MeanRevertingBiasModel.fuse` to 1e-10. Score against central differences:
  8.3e-11. With the reversion time held at 3.5: level 0.009034 and standard
  deviation 1.085592, equal to a Nelder-Mead maximum of the existing model's
  likelihood (-17.45454216 for both).
- Free fit, 60 unit-spaced readings: 0.84071, 16.35466, 2.10066, log-likelihood
  -82.42604413, equal to a Nelder-Mead maximum of the dense likelihood (parameters
  within 1e-4, value 1e-10 relative), largest score 7.2e-9. Information against
  finite-difference second differences: 3.3e-7 (80 readings), intervals equal to
  `exp(log estimate +- z se)` from its inverse to 1e-10.
- Eighty seeded records of 150 readings (`tau` 6): error of `log tau` -0.0551
  (standard error 0.0351), coverage 0.938 (level), 0.950 (`tau`), 0.887
  (`sigma`), all fits identified. Eight readings from a bias with `tau` 200: the
  interval of `tau` runs from 0 to infinity.
