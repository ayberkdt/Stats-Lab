# ADR-0302: A sensor bias that reverts to a linear trend and a Gibbs-type Matern correlation

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.estimation.bias_dynamics` has a bias that reverts to a constant level
(`MeanRevertingBiasModel`) and a bias that drifts along a line with a random
slope (`TrendingBiasModel`); a bias that is both was listed as not started. The
Gibbs construction of `measurement.inference.nonstationary_correlation` covers the
squared-exponential correlation only, and a Gibbs kernel for the Matern family
was listed as not started.

No source was read for this change. The reverting-trend model and its filter are
derived here and checked against dense Gaussian conditioning. The Gibbs and
Paciorek-Schervish construction of the Matern correlation is classical and was
not read; the code does not rely on it (a Cholesky check refuses a covariance
that is not positive definite) and the tests check it independently.

## Decision

1. **New module `measurement.estimation.reverting_trend_bias` (layer 5)**, standard library
   only, using `measurement.estimation.bias_dynamics` and `measurement.estimation.multirate_fusion`. It
   changes no existing module except the exports of `uncertis.measurement`.
   - `RevertingTrendBiasModel`: the bias `b(t) = mu + c (t - t0) + d(t)` with
     `d` an Ornstein-Uhlenbeck deviation (diffusion rate `q_b`, reversion time
     `tau`) and `c` a constant rate with a Gaussian prior [EQ-MEAS-FUS-110].
     The state is `(x, d, c)` with the exact transition `diag(1, phi, 1)` and
     process covariance `diag(q_x dt, Var w, 0)`; the trend enters through the
     observation row `(1, 1, t - t0)` of the fast sensor. `fuse` runs the
     filter and smoother of `fusion_ext.async_fusion` and returns the moments
     of `x`, `d`, `c` and `b`, the full covariance and the log-likelihood
     [EQ-MEAS-FUS-111]; `simulate` draws a record by the exact transition.
   - Two limits are exact and stated. With the rate held (prior variance zero)
     the fusion is that of `MeanRevertingBiasModel` on the readings minus the
     known line (`to_mean_reverting`), and with a held rate of zero it is that
     model exactly. With `tau = inf` and a constant rate it is
     `TrendingBiasModel` with `level_rate = q_b` and `slope_rate = 0`
     (`to_trending`).
2. **A held rate is not filtered.** A zero prior variance makes the state
   covariance singular, and the smoother refuses a singular predicted
   covariance. `fuse` therefore subtracts the known line and fuses the
   two-state model, and reports a rate of zero variance. A variance of 1e-12
   gives the same fusion to 3.5e-10 in the log-likelihood.
3. **New module `measurement.inference.gibbs_matern` (layer 5)**:
   `gibbs_matern_correlation` and `gibbs_matern_covariance` for smoothness 1/2,
   3/2 and 5/2 [EQ-MEAS-FUS-112]. The correlation is the Matern profile of the
   length-scaled distance `r^2 = sum_d 2 (x_id - x_kd)^2 / (l_d(x_i)^2 +
   l_d(x_k)^2)` times the prefactor `prod_d sqrt(2 l_d(x_i) l_d(x_k) /
   (l_d(x_i)^2 + l_d(x_k)^2))` of the squared-exponential form. For a constant
   length it is the stationary Matern correlation. Other smoothness values are
   refused rather than interpolated.

## Consequences

- The rate is one constant for the whole record: a rate that wanders is the
  trending model, and a record in which the rate changes is not described by
  this model. The prior of the rate is an assumption.
- Ignoring the rate has a cost: the mean-reverting model fused with the same
  seeded records covers the bias at the last time in 0.7133 of 150 records
  against the nominal 0.95.
- Unknown noise variances, several sensors, estimation of `tau` with a rate
  (the maximum-likelihood fit in `measurement.estimation.bias_reversion_estimate` has no
  trend), a length scale that is itself random, other smoothness values and a
  fitted length function are not covered.
- The Gibbs-Matern matrices are positive definite in the cases tried, and the
  covariance builder refuses a matrix that is not (two readings at one
  position need an independent variance).

## Verification evidence

`tests/test_measurement_reverting_trend_gibbs_matern.py` (no roadmap fixture,
so no `FX-` identifier; 19 tests, about 17 s including the import):

- Dense Gaussian conditioning of the stacked readings (12 fast and 4
  reference readings at irregular times, prior covariance written from the
  continuous-time laws) gives the same log-likelihood to 6.2e-16 relative
  (-10.55213058 for `tau = 1.7`, -11.34578683 for `tau = 6`, -11.50845455 for
  `tau = inf`, -12.86125084 for a held rate 0.2 at `tau = 4`) and the same
  smoothed means and variances of `x`, `d` and `c` at every time to 3.4e-15; a
  shifted initial time changes nothing.
- Rate held at zero: the log-likelihood equals that of `MeanRevertingBiasModel`
  (-17.52435203 for both) and the bias means are equal; a held rate 0.31
  equals the mean-reverting model of the corrected readings (-10.43901939 for
  both); a rate variance of 1e-12 differs from the held rate by 3.5e-10 in the
  log-likelihood and 4.1e-11 in the bias mean.
- `tau = inf`: the log-likelihood is -11.50845455 for both this model and
  `TrendingBiasModel`, the quantity, bias and rate means and variances agree
  to 3.2e-16 or better; at `tau = 1e4` and `1e5` the log-likelihood differs
  from the limit by 2.4237885e-05 and 2.4193950e-06 (ratio 10.018).
- A seeded record of 400 ticks gives the rate 0.790710 with standard deviation
  0.001581 against the simulated 0.789469. Over 150 seeded records of 48 ticks
  the 95 % interval covers the simulated rate in 0.9533 and the bias at the
  last time in 0.9800 (standard error about 0.018), and the model without the
  rate covers the bias in 0.7133.
- Gibbs-Matern with a constant length equals `stats.processes.CovarianceKernel`
  (three smoothness values, one to three dimensions, three lengths) to 2.8e-16
  and `exponential_correlation` for 1/2 to 1e-12; a pair with lengths 0.35 and
  0.80 at distance 0.9 has 0.1995022, 0.2419100 and 0.2567991, equal to the
  written formula to 1e-14, also in two dimensions; the local expansions of
  the three profiles hold to 1e-3 relative.
- On 54 random layouts (one to three dimensions, scalar or per-coordinate
  lengths, 16 to 22 points) the smallest eigenvalue is 3.1e-3 for smoothness
  1/2, 1.3e-6 for 3/2 and 1.9e-9 for 5/2, none below -1e-12; entries lie in
  (0, 1] and the matrix is symmetric with a unit diagonal.
